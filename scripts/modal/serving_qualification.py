"""Model-specific full-server qualification and reproducible benchmark protocols.

Author: Winston Cai.

From the repository root, use this module for the original qualification protocols.
Select the matching REMNANT_INTEGRATION and REMNANT_MODEL_FAMILY before import.
For example, with v0.5.22 selected:

    modal run scripts/modal/serving_qualification.py::inspect_model_cache
    modal run scripts/modal/serving_qualification.py::benchmark_serving --mode baseline
    modal run scripts/modal/serving_qualification.py::prepare_serving_smoke
    modal run scripts/modal/serving_qualification.py::smoke_serving --run-id <id> --mode baseline

The V4.1 H200 capacity protocol uses prepare_lswb followed by benchmark_lswb.
Each remote command requires budget authorization. For download, serving and evaluation
commands, run python -m scripts.modal.serve --help.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import modal

from scripts.modal.serving_runtime import running_server
from scripts.modal import serving_images
from scripts.modal.serving_images import REMOTE_REPO, SGLANG_ROOT, kernel_extensions_ready
from scripts.model_profiles import check_model_cache, model_profile
from scripts.sources import check_sources, integration_profile

INTEGRATION = integration_profile()
SERVING_MODES = ("baseline", "remnant") if INTEGRATION["version"] == "v0.5.22" else ("native", "direct")

MODEL_FAMILY = os.environ.get("REMNANT_MODEL_FAMILY", "dsv4")
if MODEL_FAMILY not in ("dsv4", "dsv41", "glm53") or (MODEL_FAMILY in ("glm53", "dsv41") and INTEGRATION["version"] != "v0.5.22"):
    raise ValueError("GLM/V4.1 launchers require REMNANT_INTEGRATION=v0.5.22")
MODEL_PROFILE = model_profile(MODEL_FAMILY, INTEGRATION["version"])
MODEL_REVISION = MODEL_PROFILE.revision
MODEL_ROOT = Path("/models")
LSWB_ROOT = Path("/lswb")
MODEL_DIR = MODEL_ROOT / MODEL_PROFILE.directory
RESULTS_ROOT = Path("/results")


REPO_ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else REMOTE_REPO
if modal.is_local():
    from scripts.build_lock import acquire_for_modal_cli

    acquire_for_modal_cli(REPO_ROOT)
    source_override = os.environ.get("REMNANT_SGLANG_SOURCE_OVERRIDE")
    SOURCE_IDENTITIES = check_sources(
        REPO_ROOT, {"sglang": Path(source_override)} if source_override else None
    )
else:
    SOURCE_IDENTITIES = json.loads(os.environ["REMNANT_SOURCE_IDENTITIES"])


def _source_revision(identity: str) -> str:
    """Images receive source identities explicitly; no Git checkout is needed remotely."""
    if not modal.is_local():
        revision = os.environ.get(f"REMNANT_{identity.upper()}_SHA", "")
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise RuntimeError(f"missing submitted source identity: {identity}")
        return revision
    return SOURCE_IDENTITIES[identity]["commit"]


SOURCE_REVISIONS = {
    identity: _source_revision(identity)
    for identity in ("parent", "sglang", "flashmla")
}
SOURCE_ENV = serving_images.source_env(INTEGRATION, SOURCE_IDENTITIES, MODEL_FAMILY)
app = modal.App("remnant")
checkpoint_app = modal.App("remnant-checkpoint")
model_volume = modal.Volume.from_name(MODEL_PROFILE.volume, create_if_missing=True)
lswb_volume = modal.Volume.from_name("lswb-replay", create_if_missing=True)
# Keep the existing volume name: renaming the public modes must not orphan results.
results_volume = modal.Volume.from_name(
    "remnant-stage2a-results", create_if_missing=True
)
# Modal's file-based entry point mounts the defining module. Its split helpers
# must also be available to CPU-only checkpoint inspection and replay preparation.
download_image = serving_images.download_image(
    REPO_ROOT,
    extra_modules=(
        "scripts/modal/serving_images.py",
        "scripts/modal/serving_runtime.py",
        "scripts/modal/serving_evals.py",
    ),
).env(SOURCE_ENV)
compiled_image_id = SOURCE_ENV["REMNANT_COMPILED_IMAGE"]
server_image = (
    serving_images.server_image(REPO_ROOT, INTEGRATION, SOURCE_IDENTITIES, MODEL_FAMILY)
    if modal.is_local() else download_image
)


@checkpoint_app.function(
    image=download_image,
    cpu=1,
    memory=1024,
    timeout=180,
    retries=0,
    volumes={str(MODEL_ROOT): model_volume},
)
def inspect_model_cache() -> dict:
    """CPU-only revision/size gate; no downloads or GPU allocation."""
    return check_model_cache(MODEL_PROFILE, MODEL_DIR)


@app.function(
    image=server_image,
    gpu="H100!:8" if MODEL_FAMILY == "glm53" else "H100!:4",
    cpu=32,
    memory=262144,
    timeout=4 * 3600 + 60,
    retries=0,
    volumes={str(MODEL_ROOT): model_volume, str(RESULTS_ROOT): results_volume},
)
def benchmark_serving(
    mode: str = SERVING_MODES[0],
    input_tokens: int = 32768,
    output_tokens: int = 2048,
    concurrency: int = 8,
    timeout_minutes: int = 60,
) -> str:
    """Own one server boot and call the shared client against it."""
    if mode not in SERVING_MODES:
        raise ValueError(f"mode must be one of {SERVING_MODES}")
    if not 1 <= timeout_minutes <= 240:
        raise ValueError("timeout_minutes must be 1–240")
    if min(input_tokens, output_tokens, concurrency) < 1:
        raise ValueError("input_tokens, output_tokens and concurrency must be positive")
    if not kernel_extensions_ready(INTEGRATION["version"]):
        raise RuntimeError(
            "Required Remnant extensions are missing. Build the serving image "
            "on CPU before launching; GPU compilation is disabled."
        )
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=f"{mode}-", dir=RESULTS_ROOT))
    deadline = time.monotonic() + timeout_minutes * 60
    env = {
        **os.environ,
        "PYTHON": sys.executable,
        "MODEL_PATH": str(MODEL_DIR),
        "MODEL_FAMILY": MODEL_FAMILY,
        **({"TP": "8", "MODEL_NAME": "glm53-flash"} if MODEL_FAMILY == "glm53" else {}),
        "SGLANG_ROOT": str(SGLANG_ROOT),
        "RESULTS_HOST": str(run),
        "BENCH_EXECUTION": "direct",
        "SERVING_MODE": mode,
        "PORT": os.environ.get("PORT", "30211"),
        "DECODE_CFG": os.environ.get("DECODE_CFG")
        or (
            REMOTE_REPO / "scripts/local/config/decode-graphs-extended.json"
        ).read_text(),
        **SOURCE_ENV,
    }
    (run / "source-revisions.json").write_text(
        json.dumps(SOURCE_REVISIONS, indent=2) + "\n"
    )
    (run / "source-identities.json").write_text(
        json.dumps(SOURCE_IDENTITIES, indent=2) + "\n"
    )
    try:
        with running_server(env, run / "server.log", deadline, repo=REMOTE_REPO):
            remaining = int(deadline - time.monotonic())
            if remaining <= 0:
                raise TimeoutError("server startup exhausted the benchmark budget")
            env["BENCH_TIMEOUT_S"] = str(remaining)
            subprocess.run(
                [
                    "bash",
                    str(REMOTE_REPO / "scripts/local/bench-serving.sh"),
                    mode,
                    env["PORT"],
                    str(input_tokens),
                    str(output_tokens),
                    str(concurrency),
                ],
                env=env,
                cwd=REMOTE_REPO,
                check=True,
                timeout=remaining,
            )
    finally:
        results_volume.commit()
    return str(run)


GLM_SMOKE_TIMEOUT_SECONDS = 1140
GLM_SMOKE_PYTHON = "/opt/sglang/bin/python"


@dataclass(frozen=True)
class ServingSmokeProfile:
    """Functional-smoke settings; resources and workload belong to this runner."""

    model_name: str
    chunk_size: int
    mode_seconds: int
    cpus: int
    memory_mib: int
    memory_fraction: float


_SERVING_SMOKES = {
    "glm53": ServingSmokeProfile(
        model_name="glm53-flash", chunk_size=2048, mode_seconds=540,
        cpus=24, memory_mib=196608, memory_fraction=0.86,
    ),
    # Page256 is also the minimum legal prefill chunk. It bounds MHC prewarm
    # while retaining the production arithmetic for this short text workload.
    # The pinned V4.1 weights occupy 119.12 GiB per rank. The measured minimum
    # static fraction is 0.864, so GLM's 0.86 cannot reach KV allocation.
    "dsv41": ServingSmokeProfile(
        model_name="deepseek-v4-1-flash", chunk_size=256, mode_seconds=660,
        cpus=8, memory_mib=65536, memory_fraction=0.90,
    ),
}


def _serving_smoke_profile(family: str) -> ServingSmokeProfile:
    if family not in _SERVING_SMOKES:
        raise ValueError("Serving smoke requires model family glm53 or dsv41")
    return _SERVING_SMOKES[family]


def _check_serving_build() -> dict:
    """Recheck CPU artifact admission; GPU workers never repair a broken image."""
    if not compiled_image_id or not Path(GLM_SMOKE_PYTHON).is_file():
        raise RuntimeError("Serving smoke requires a CPU-verified compiled runtime")
    if "stubs" in os.environ.get("LD_LIBRARY_PATH", ""):
        raise RuntimeError("CPU-only driver stubs must not enter the GPU runtime")
    return serving_images.verify_prepared_model(MODEL_FAMILY, INTEGRATION["version"], SOURCE_IDENTITIES)


def _check_serving_smoke_image() -> dict:
    if MODEL_FAMILY == "glm53":
        return _check_glm_serving_image()
    _serving_smoke_profile(MODEL_FAMILY)
    manifest = _check_serving_build()
    if (
        manifest.get("validation_suite") != "v41-fp4"
        or not kernel_extensions_ready(INTEGRATION["version"])
    ):
        raise RuntimeError("V4.1 requires a CPU-verified compiled serving image")
    # V4.1 model-free compilation deliberately uses the old dsv4 config fixture.
    # Its identity is separate from the selected serving checkpoint.
    return {"revision": MODEL_REVISION, "sha256": MODEL_PROFILE.config_sha256}


def _check_glm_serving_image() -> dict:
    if MODEL_FAMILY != "glm53" or not compiled_image_id:
        raise ValueError("GLM serving smoke requires glm53 and a verified REMNANT_COMPILED_IMAGE")
    return _check_serving_build()["model_config"]


def _check_serving_checkpoint(compiled_config: dict) -> dict:
    checkpoint = check_model_cache(MODEL_PROFILE, MODEL_DIR)
    if checkpoint["config_sha256"] != compiled_config["sha256"]:
        raise RuntimeError(
            "Mounted model config does not match the verified profile/image"
        )
    return checkpoint


@app.function(
    image=server_image,
    cpu=2,
    memory=4096,
    timeout=180,
    retries=0,
    volumes={str(MODEL_ROOT): model_volume.read_only()},
)
def prepare_glm_serving(check_checkpoint: bool = True) -> dict:
    """Check the serving imports and optionally verify the pinned weights on CPU."""
    compiled_config = _check_glm_serving_image()
    checkpoint = _check_serving_checkpoint(compiled_config) if check_checkpoint else None
    subprocess.run(
        [GLM_SMOKE_PYTHON, str(Path(GLM_SMOKE_PYTHON).with_name("sglang")),
         "serve", "--model-type", "llm", "--help"],
        check=True,
        timeout=90,
        stdout=subprocess.DEVNULL,
    )
    return {"checkpoint": checkpoint, "compiled_image": compiled_image_id}


@app.function(
    image=server_image, cpu=2, memory=4096, timeout=180, retries=0,
    volumes={str(MODEL_ROOT): model_volume.read_only()},
)
def prepare_serving_smoke() -> dict:
    """Verify selected pinned weights and runtime imports on CPU before GPUs."""
    config = _check_serving_smoke_image()
    checkpoint = _check_serving_checkpoint(config)
    subprocess.run(
        [
            GLM_SMOKE_PYTHON,
            str(Path(GLM_SMOKE_PYTHON).with_name("sglang")),
            "serve",
            "--model-type",
            "llm",
            "--help",
        ],
        check=True,
        timeout=90,
        stdout=subprocess.DEVNULL,
    )
    return {
        "checkpoint": checkpoint,
        "compiled_image": compiled_image_id,
        "model_family": MODEL_FAMILY,
    }


def _smoke_chat_request(port: str, deadline: float, family: str) -> dict:
    payload = {
        "model": _serving_smoke_profile(family).model_name,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Write the numbers one to five in order."
                    if family == "glm53"
                    else "Reply with exactly: 1, 2, 3, 4, 5"
                ),
            }
        ],
        "chat_template_kwargs": {"reasoning_effort": "low"},
        "temperature": 0,
        "max_tokens": 256,
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("No time remaining for GLM chat completion")
    with urllib.request.urlopen(request, timeout=min(120, remaining)) as response:
        status = response.status
        body = json.load(response)
    choices = body.get("choices") or []
    choice = choices[0] if choices else {}
    content = choice.get("message", {}).get("content")
    if (
        status != 200
        or body.get("model") != payload["model"]
        or not isinstance(content, str)
        or content.strip() != "1, 2, 3, 4, 5"
        or choice.get("finish_reason") != "stop"
        or body.get("usage", {}).get("completion_tokens", 0) < 2
    ):
        raise RuntimeError(
            f"Invalid {'GLM' if family == 'glm53' else 'V4.1'} chat completion: {body!r}"
        )
    return {"http_status": status, "request": payload, "response": body}


def _smoke_settings(port: str, mode: str, deadline: float, family: str) -> dict:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("No time remaining for GLM startup settings")
    with urllib.request.urlopen(
        f"http://127.0.0.1:{port}/server_info", timeout=min(10, remaining)
    ) as response:
        settings = json.load(response)
    expected = {
        "kv_cache_format": mode,
        "tp_size": 4,
        "ep_size": 4,
        "language_model_only": True,
        "context_length": 8192,
        "max_running_requests": 4,
        "chunked_prefill_size": _serving_smoke_profile(family).chunk_size,
        "max_total_num_tokens": 16384,
    }
    if family == "glm53":
        if mode == "remnant":
            expected.update(kv_cache_dtype="fp8_e4m3", dsa_prefill_backend="tilelang", dsa_decode_backend="tilelang")
        else:
            expected.update(kv_cache_dtype="bfloat16", dsa_prefill_backend="flashmla_sparse", dsa_decode_backend="fa3")
    else:
        expected.update(
            disable_flashinfer_autotune=True,
            reasoning_parser="deepseek-v41",
            tool_call_parser="deepseekv41",
        )
    for name, value in expected.items():
        if settings.get(name) != value:
            raise RuntimeError(
                f"{family} startup {name}: expected {value!r}, got {settings.get(name)!r}"
            )
    graph = settings.get("cuda_graph_config", {}).get("decode", {})
    if graph.get("backend") != "full" or graph.get("bs") != [1, 2, 4]:
        raise RuntimeError(f"{family} decode graph settings changed: {graph}")
    return settings


def _glm_smoke_stages(log: str) -> list[dict]:
    """Retain per-rank log timestamps; stage intervals overlap, never sum them."""
    stages = []
    events = (
        ("weight_load_start", "Load weight begin"),
        ("weight_load_complete", "Load weight end."),
        ("pool_allocation", "KV Cache is allocated."),
        ("graph_capture_start", "Capture target decode CUDA graph begin."),
        ("graph_capture_complete", "Capture target decode CUDA graph end."),
    )
    for line in log.splitlines():
        rank = re.search(r"\[([^\]]+) TP(\d+)(?: EP\d+)?\]", line)
        if rank is None:
            continue
        for event, marker in events:
            if marker in line:
                stages.append(
                    dict(
                        event=event, rank=int(rank[2]), timestamp=rank[1], log_line=line
                    )
                )
    return stages


@app.function(
    image=server_image,
    gpu="H200:4",
    cpu=24,
    memory=196608,
    timeout=GLM_SMOKE_TIMEOUT_SECONDS,
    retries=0,
    max_containers=1,
    scaledown_window=2,
    volumes={
        str(MODEL_ROOT): model_volume.read_only(),
        str(RESULTS_ROOT): results_volume,
    },
)
def smoke_glm_serving(run_id: str, modes: str = "baseline,remnant") -> dict:
    """Retain the historical sequential GLM entry point and result ownership."""
    if MODEL_FAMILY != "glm53":
        raise ValueError("smoke_glm_serving requires glm53")
    return _run_serving_smoke(run_id, modes, allocation_seconds=GLM_SMOKE_TIMEOUT_SECONDS)


@app.function(
    image=server_image, gpu="H200:4",
    cpu=_SERVING_SMOKES.get(MODEL_FAMILY, _SERVING_SMOKES["glm53"]).cpus,
    memory=_SERVING_SMOKES.get(MODEL_FAMILY, _SERVING_SMOKES["glm53"]).memory_mib,
    timeout=_SERVING_SMOKES.get(MODEL_FAMILY, _SERVING_SMOKES["glm53"]).mode_seconds + 60,
    retries=0, max_containers=2, scaledown_window=2,
    volumes={str(MODEL_ROOT): model_volume.read_only(), str(RESULTS_ROOT): results_volume},
)
def _smoke_serving_worker(run_id: str, mode: str) -> dict:
    """One owned mode per allocation; two modes may run concurrently per account."""
    profile = _serving_smoke_profile(MODEL_FAMILY)
    if mode not in ("baseline", "remnant"):
        raise ValueError("mode must be baseline or remnant")
    return _run_serving_smoke(
        run_id, mode, allocation_seconds=profile.mode_seconds + 60, artifact_mode=mode
    )


@app.local_entrypoint()
def smoke_serving(run_id: str, mode: str) -> None:
    """Validate family/mode/weights on CPU, then schedule one bounded worker."""
    _serving_smoke_profile(MODEL_FAMILY)
    if mode not in ("baseline", "remnant"):
        raise ValueError("mode must be baseline or remnant")
    from scripts.modal.qualification import validate_run_id

    validate_run_id(run_id, max_length=101)
    prepare_serving_smoke.remote()
    print(json.dumps(_smoke_serving_worker.remote(run_id=run_id, mode=mode)))


def _run_serving_smoke(
    run_id: str,
    modes: str,
    *,
    allocation_seconds: int,
    artifact_mode: str | None = None,
) -> dict:
    """Shared health/chat/progress/cleanup contract for sequential or parallel runs."""
    profile = _serving_smoke_profile(MODEL_FAMILY)
    selected = modes.split(",")
    if modes not in ("baseline,remnant", "baseline", "remnant"):
        raise ValueError("modes must be baseline,remnant, baseline, or remnant")
    from scripts.modal.qualification import validate_run_id

    validate_run_id(run_id, max_length=101)
    checkpoint = _check_serving_checkpoint(_check_serving_smoke_image())
    devices = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        text=True,
        timeout=10,
    ).splitlines()
    if len(devices) != 4 or any("H200" not in device for device in devices):
        raise RuntimeError(f"Expected four H200 devices, got {devices!r}")
    root = RESULTS_ROOT / f"{MODEL_FAMILY}-serving" / run_id
    if artifact_mode is not None:
        if artifact_mode not in ("baseline", "remnant") or modes != artifact_mode:
            raise ValueError(
                "Single-worker artifact mode must match its requested mode"
            )
        root /= artifact_mode
    root.mkdir(parents=True, exist_ok=False)
    record = {
        "checkpoint": checkpoint,
        "sources": SOURCE_IDENTITIES,
        "launcher": str(REMOTE_REPO / "scripts/local/run-server.sh"),
        "model_path": str(MODEL_DIR),
        "compiled_image": compiled_image_id,
        "model_family": MODEL_FAMILY,
        "gpus": devices,
        "mode_results": {},
    }
    settings = {
        "MODEL_FAMILY": MODEL_FAMILY,
        "MODEL_NAME": profile.model_name,
        "TP": "4",
        "EP": "4",
        "PORT": "30211",
        "CTX_LEN": "8192",
        "MAX_RUN": "4",
        "CHUNK": str(profile.chunk_size),
        "MAX_TOTAL_TOKENS": "16384",
        # Build only the DeepGEMM shapes used by this small smoke workload.
        "SGLANG_JIT_DEEPGEMM_PRECOMPILE": "0",
        "MEM_FRAC": str(profile.memory_fraction),
        # Readiness probes must not queue work during first-use JIT.
        "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "0",
        # The verified kernel image does not bundle the optional Rust tree.
        "SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND": "python",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "GLM_REASONING_PARSER": "auto",
        "DECODE_CFG": json.dumps(
            {
                "decode": {"backend": "full", "max_bs": 4, "bs": [1, 2, 4]},
                "prefill": {"backend": "disabled"},
            }
        ),
    }
    if MODEL_FAMILY == "dsv41":
        settings["DISABLE_FLASHINFER_AUTOTUNE"] = "1"
    record["settings"] = settings
    allocation_started = time.monotonic()
    worker_deadline = allocation_started + allocation_seconds - 30
    record["started_at"] = time.time()
    for mode in selected:
        if worker_deadline - time.monotonic() < profile.mode_seconds:
            record["mode_results"][mode] = {
                "status": "pending",
                "error": "Insufficient time for full mode allowance and cleanup",
            }
            (root / "result.json").write_text(json.dumps(record, indent=2) + "\n")
            results_volume.commit()
            break
        start = time.monotonic()
        deadline = start + profile.mode_seconds
        log = root / f"{mode}.log"
        result = record["mode_results"][mode] = {
            "status": "failed",
            "started_at": time.time(),
        }
        env = {
            **os.environ,
            **settings,
            "MODEL_PATH": str(MODEL_DIR),
            "PATH": f"{Path(GLM_SMOKE_PYTHON).parent}:{os.environ['PATH']}",
            "SERVING_MODE": mode,
        }
        try:
            print(f"Starting {MODEL_FAMILY} {mode} on four H200s", flush=True)
            with running_server(env, log, deadline, repo=REMOTE_REPO):
                result["health_http_status"] = 200
                result["healthy_at"] = time.time()
                result["ready_seconds"] = time.monotonic() - start
                result["resolved_settings"] = _smoke_settings(
                    env["PORT"], mode, deadline, MODEL_FAMILY
                )
                result["chat_started_at"] = time.time()
                result["chat"] = _smoke_chat_request(
                    env["PORT"], deadline, MODEL_FAMILY
                )
                result["chat_completed_at"] = time.time()
            result["stages"] = _glm_smoke_stages(log.read_text(errors="replace"))
            for event in ("weight_load_complete", "graph_capture_complete"):
                ranks = {
                    item["rank"] for item in result["stages"] if item["event"] == event
                }
                if ranks != {0, 1, 2, 3}:
                    raise RuntimeError(f"Missing per-rank GLM {event}: {sorted(ranks)}")
            result["status"] = "passed"
        except (OSError, RuntimeError, ValueError) as exc:
            result["error"] = str(exc)
            if log.exists():
                print(
                    "\n".join(log.read_text(errors="replace").splitlines()[-40:]),
                    flush=True,
                )
        finally:
            if log.is_file():
                result["stages"] = _glm_smoke_stages(log.read_text(errors="replace"))
            result["terminated_at"] = time.time()
            result["worker_seconds"] = time.monotonic() - start
            (root / "result.json").write_text(json.dumps(record, indent=2) + "\n")
            results_volume.commit()
    print(json.dumps(record), flush=True)
    if any(item["status"] != "passed" for item in record["mode_results"].values()):
        raise RuntimeError(f"GLM serving smoke failed. See {root}/result.json")
    return record


LSWB_SERVER_MODES = {"baseline": "baseline", "remnant": "remnant"}
LSWB_SEED = 20260919
LSWB_FATAL_MARKERS = ("CUDA out of memory", "NCCL error", "CUDA error", "Segmentation fault")
LSWB_GPU = os.environ.get("REMNANT_LSWB_GPU", "H200:4")
LSWB_TP = 4
LSWB_EP = 4  # TP4 alone gives 576-wide MoE shards, which the MXFP4 kernels reject.
LSWB_MEM_FRAC = "0.92"
LSWB_MAX_RUN = 48
LSWB_MODEL_NAME = "deepseek-v4-1-flash"


@app.function(
    image=download_image.add_local_dir(
        REPO_ROOT / "scripts/local",
        REMOTE_REPO / "scripts/local",
        ignore=("**/__pycache__/**", "**/*.pyc"),
    ),
    cpu=2,
    memory=8192,
    timeout=1800,
    retries=0,
    volumes={str(LSWB_ROOT): lswb_volume},
)
def prepare_lswb() -> dict:
    """CPU-only: convert the uploaded raw LSWB JSONL once and record its identity."""
    from scripts.modal.serving_evals import prepare_replay

    receipt = prepare_replay(REMOTE_REPO, LSWB_ROOT)
    lswb_volume.commit()
    return receipt


def _check_devices() -> list[str]:
    names = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True, timeout=30
    ).splitlines()
    if len(names) != LSWB_TP or not all("H200" in name for name in names):
        raise RuntimeError(f"expected {LSWB_TP} H200 devices, found {names}")
    return names


@app.function(
    image=server_image,
    gpu=LSWB_GPU,
    cpu=8.0,
    memory=65536,
    timeout=3900,
    retries=0,
    volumes={
        str(MODEL_ROOT): model_volume,
        str(RESULTS_ROOT): results_volume,
        str(LSWB_ROOT): lswb_volume,
    },
)
def benchmark_lswb(
    mode: str,
    c_low: int = 0,
    c_high: int = 0,
    duration_s: int = 900,
    startup_minutes: int = 25,
    timeout_minutes: int = 62,
) -> str:
    """One server boot, then matched C_low and C_high replays on that server.

    C is derived from the booted pool unless both values are given (the second
    arm passes the first arm's c-plan.json values, so the pair stays matched).
    """
    from scripts.modal.serving_evals import read_replay_receipt, run_longswe_replay

    if mode not in LSWB_SERVER_MODES:
        raise ValueError(f"mode must be one of {sorted(LSWB_SERVER_MODES)}")
    if MODEL_FAMILY != "dsv41":
        raise ValueError("benchmark_lswb serves V4.1; set REMNANT_MODEL_FAMILY=dsv41")
    if (c_low or c_high) and not 0 < c_low < c_high <= LSWB_MAX_RUN:
        raise ValueError(f"give both 0 < c_low < c_high <= {LSWB_MAX_RUN}, or neither")
    if not kernel_extensions_ready(INTEGRATION["version"]):
        raise RuntimeError("Required Remnant extensions are missing; build the image on CPU first.")
    read_replay_receipt(LSWB_ROOT)
    prepared = LSWB_ROOT / "replay"
    devices = _check_devices()
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=f"{mode}-", dir=RESULTS_ROOT))
    started = time.monotonic()
    env = {
        **os.environ,
        "PYTHON": sys.executable,
        "HOST_REPO": str(REMOTE_REPO),
        "MODEL_PATH": str(MODEL_DIR),
        "SGLANG_ROOT": str(SGLANG_ROOT),
        "RESULTS_HOST": str(run),
        "LOG_HOST": str(run),
        "LSWB_EXECUTION": "direct",
        "REPLAY_DATASET": str(prepared / "records"),
        "REPLAY_MANIFEST": str(prepared / "manifest.json"),
        "SERVING_MODE": mode,
        "PORT": os.environ.get("PORT", "30211"),
        "TP": str(LSWB_TP),
        "EP": str(LSWB_EP),
        "MODEL_FAMILY": "dsv41",
        # The installed fork has neither the Rust radix-tree extension nor its
        # sources, so the default Rust TreeCore fails after CUDA graph capture.
        "SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND": "python",
        "MEM_FRAC": LSWB_MEM_FRAC,
        "MAX_RUN": str(LSWB_MAX_RUN),
        "MODEL_NAME": LSWB_MODEL_NAME,
        "SERVER_SEED": str(LSWB_SEED),
        "DECODE_CFG": (REMOTE_REPO / "scripts/local/config/decode-graphs-extended.json").read_text(),
        **SOURCE_ENV,
    }
    (run / "source-revisions.json").write_text(json.dumps(SOURCE_REVISIONS, indent=2) + "\n")
    (run / "source-identities.json").write_text(json.dumps(SOURCE_IDENTITIES, indent=2) + "\n")
    (run / "devices.json").write_text(json.dumps(devices) + "\n")
    try:
        with running_server(
            env, run / f"serve_{mode}.log", started + startup_minutes * 60,
            repo=REMOTE_REPO, fatal_markers=LSWB_FATAL_MARKERS,
        ):
            run_longswe_replay(
                REMOTE_REPO, env, run, LSWB_ROOT, c_low=c_low, c_high=c_high,
                duration_s=duration_s, timeout_s=int(started + timeout_minutes * 60 - time.monotonic()),
                commit_results=results_volume.commit,
            )
    finally:
        results_volume.commit()
    return str(run)
