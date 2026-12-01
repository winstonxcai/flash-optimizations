"""Full-model serving benchmarks and pinned checkpoint management.

Author: Winston Cai.

Commands (each remote run requires budget authorization):
    modal run scripts/modal/serve.py::inspect_model_cache
    modal run scripts/modal/serve.py::download_model
    REMNANT_INTEGRATION=v0.5.22 modal run scripts/modal/serve.py::benchmark_serving --mode baseline
    modal run scripts/modal/serve.py::prepare_lswb
    modal run scripts/modal/serve.py::benchmark_lswb --mode baseline
    modal run scripts/modal/serve.py::prepare_glm_serving
    modal run scripts/modal/serve.py::smoke_glm_serving --run-id <unique-id>

Default benchmark uses TP4/4xH100, the selected integration's baseline cache,
32k input, 2048 output, and concurrency 8. The work limit is 60 minutes.
The benchmark uses the same Bash launcher as local H100s.
Images use Dockerfile.v0.5.18 or Dockerfile.v0.5.22, selected by
REMNANT_INTEGRATION. REMNANT_COMPILED_IMAGE reuses a known
image only after CPU source verification, before overlaying Python updates.
Model-free work: kernels.py. Capture: scripts/local/capture-latent.sh.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import gzip
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import modal

from scripts.model_profiles import model_profile
from scripts.sources import check_sources
from scripts.sources import compiled_source_digest as _compiled_source_digest
from scripts.sources import integration_profile, verify_compiled_image_sources

INTEGRATION = integration_profile()
SERVING_MODES = ("baseline", "remnant") if INTEGRATION["version"] == "v0.5.22" else ("native", "direct")

MODEL_FAMILY = os.environ.get("REMNANT_MODEL_FAMILY", "dsv4")
if MODEL_FAMILY not in ("dsv4", "dsv41", "glm53") or (MODEL_FAMILY in ("glm53", "dsv41") and INTEGRATION["version"] != "v0.5.22"):
    raise ValueError("GLM/V4.1 launchers require REMNANT_INTEGRATION=v0.5.22")
MODEL_PROFILE = model_profile(MODEL_FAMILY, INTEGRATION["version"])
MODEL_REPO = MODEL_PROFILE.repository
MODEL_REVISION = MODEL_PROFILE.revision
MODEL_ROOT = Path("/models")
LSWB_ROOT = Path("/lswb")
MODEL_DIR = MODEL_ROOT / MODEL_PROFILE.directory
RESULTS_ROOT = Path("/results")
SGLANG_ROOT = Path("/sgl-workspace/sglang-remnant")
REMOTE_REPO = Path("/opt/flash-optimizations")


REPO_ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else REMOTE_REPO
if modal.is_local():
    from scripts.build_lock import acquire_for_modal_cli
    from scripts.sources import check_sources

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




def _verify_compiled_sources(expected: str) -> None:
    """CPU-only gate: never overlay Python onto mismatched compiled kernel sources."""
    verify_compiled_image_sources(
        expected,
        [str(SGLANG_ROOT / "python/sglang/kernels"), "/opt/flashmla-remnant/csrc"],
        INTEGRATION["version"],
    )


SOURCE_REVISIONS = {
    identity: _source_revision(identity)
    for identity in ("parent", "sglang", "flashmla")
}
SOURCE_ENV = {
    f"REMNANT_{name.upper()}_SHA": revision
    for name, revision in SOURCE_REVISIONS.items()
}
SOURCE_ENV["REMNANT_SOURCE_IDENTITIES"] = json.dumps(SOURCE_IDENTITIES)
SOURCE_ENV["REMNANT_INTEGRATION"] = INTEGRATION["version"]
SOURCE_ENV["REMNANT_MODEL_FAMILY"] = MODEL_FAMILY
SOURCE_ENV["REMNANT_COMPILED_IMAGE"] = os.environ.get("REMNANT_COMPILED_IMAGE", "")
app = modal.App("remnant")
checkpoint_app = modal.App("remnant-checkpoint")
SGLANG_SOURCE = Path(SOURCE_IDENTITIES["sglang"]["path"])
model_volume = modal.Volume.from_name(MODEL_PROFILE.volume, create_if_missing=True)
lswb_volume = modal.Volume.from_name("lswb-replay", create_if_missing=True)
# Keep the existing volume name: renaming the public modes must not orphan results.
results_volume = modal.Volume.from_name(
    "remnant-stage2a-results", create_if_missing=True
)
download_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "huggingface-hub[hf-xet]==0.34.4",
    )
    .env({**SOURCE_ENV, "PYTHONPATH": str(REMOTE_REPO)})
    .add_local_file(
        REPO_ROOT / "scripts/model_profiles.py",
        str(REMOTE_REPO / "scripts/model_profiles.py"), copy=True,
    )
    .add_local_file(
        REPO_ROOT / "scripts/sources.py",
        str(REMOTE_REPO / "scripts/sources.py"),
        copy=True,
    )
)


compiled_image_id = os.environ.get("REMNANT_COMPILED_IMAGE")
if modal.is_local() and SOURCE_IDENTITIES["sglang"]["override"] and not compiled_image_id:
    raise ValueError("Serving from a source override requires a verified compiled image")
if modal.is_local():
    if compiled_image_id:
        # Explicit CPU-checked reuse for Python-only iteration. Never refresh CUDA
        # source over old binaries: reject mismatches before mounting Python files.
        expected = _compiled_source_digest(
            [
                SGLANG_SOURCE / "python/sglang/kernels",
                REPO_ROOT / INTEGRATION["flashmla"] / "csrc",
            ]
        )
        fork_image = (
            modal.Image.from_id(compiled_image_id)
            .pip_install(f"modal=={modal.__version__}")
            .env(SOURCE_ENV)
            # Bake the verifier's helpers into the cache key; execute ordinary Python.
            .add_local_file(
                REPO_ROOT / "scripts/modal/serve.py", "/opt/remnant-serve.py", copy=True
            )
            .add_local_file(
                REPO_ROOT / "scripts/sources.py",
                str(REMOTE_REPO / "scripts/sources.py"),
                copy=True,
            )
            .add_local_file(
                REPO_ROOT / "scripts/model_profiles.py",
                str(REMOTE_REPO / "scripts/model_profiles.py"), copy=True,
            )
            .run_function(
                _verify_compiled_sources, kwargs={"expected": expected}, timeout=180
            )
            .add_local_dir(
                SGLANG_SOURCE,
                str(SGLANG_ROOT),
                copy=True,
                ignore=(
                    "python/sglang/kernels/**",
                    ".git",
                    "**/__pycache__/**",
                    "**/*.pyc",
                ),
            )
        )
    else:
        fork_image = modal.Image.from_dockerfile(
            str(REPO_ROOT / INTEGRATION["dockerfile"]),
            context_dir=str(REPO_ROOT),
            build_args={
                "REMNANT_BASE_IMAGE": INTEGRATION["base_image"],
                "REMNANT_INTEGRATION": INTEGRATION["version"],
                "REMNANT_SGLANG_SOURCE": INTEGRATION["sglang"],
                "REMNANT_FLASHMLA_SOURCE": INTEGRATION["flashmla"],
                "REMNANT_SGLANG_SHA": SOURCE_REVISIONS["sglang"],
                "REMNANT_FLASHMLA_SHA": SOURCE_REVISIONS["flashmla"],
            },
            ignore=modal.FilePatternMatcher.from_file(REPO_ROOT / ".dockerignore"),
        )
    server_image = (
        fork_image.env(SOURCE_ENV)
        .pip_install(f"modal=={modal.__version__}")
        .add_local_file(
            REPO_ROOT / "scripts/model_profiles.py",
            str(REMOTE_REPO / "scripts/model_profiles.py"), copy=True,
        )
        .add_local_file(
            REPO_ROOT / "scripts/sources.py",
            str(REMOTE_REPO / "scripts/sources.py"),
            copy=True,
        )
        .add_local_file(
            REPO_ROOT / "scripts/modal/qualification.py",
            str(REMOTE_REPO / "scripts/modal/qualification.py"), copy=True,
        )
        .apt_install("curl", "jq", "util-linux", "coreutils")
        .add_local_dir(
            REPO_ROOT / "scripts/local",
            REMOTE_REPO / "scripts/local",
            ignore=("**/__pycache__/**", "**/*.pyc"),
        )
    )
else:
    server_image = download_image


@checkpoint_app.function(
    image=download_image,
    cpu=8,
    memory=32768,
    timeout=3600 if MODEL_FAMILY == "glm53" else 6 * 3600,
    retries=0,
    volumes={str(MODEL_ROOT): model_volume},
)
def download_model() -> str:
    """CPU-only pinned checkpoint download; existing shards are reused."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        repo_id=MODEL_REPO,
        revision=MODEL_REVISION,
        local_dir=str(MODEL_DIR),
        max_workers={"glm53": 8, "dsv41": 16}.get(MODEL_FAMILY, 4),
    )
    model_volume.commit()
    _check_model_cache()
    return path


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
    return _check_model_cache()


def _check_model_cache() -> dict:
    config = json.loads((MODEL_DIR / "config.json").read_text())
    index = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text())
    names = sorted(set(index["weight_map"].values()))
    expected_shards = MODEL_PROFILE.shards
    if len(names) != expected_shards:
        raise RuntimeError(
            f"Expected {expected_shards} pinned checkpoint shards, got {len(names)}"
        )
    metadata_files = list(MODEL_PROFILE.metadata_files)
    for name in names + metadata_files:
        path = MODEL_DIR / name
        receipt = MODEL_DIR / ".cache/huggingface/download" / (name + ".metadata")
        if (
            not path.is_file()
            or path.stat().st_size == 0
            or not receipt.is_file()
            or receipt.read_text().splitlines()[:1] != [MODEL_REVISION]
        ):
            raise RuntimeError(f"missing or unpinned checkpoint file: {name}")
    size = sum((MODEL_DIR / name).stat().st_size for name in names)
    if (
        MODEL_PROFILE.checkpoint_bytes is not None
        and size != MODEL_PROFILE.checkpoint_bytes
    ):
        raise RuntimeError(
            f"Expected {MODEL_PROFILE.checkpoint_bytes} checkpoint bytes, got {size}"
        )
    result = {
        "revision": MODEL_REVISION,
        "shards": len(names),
        "bytes": size,
        "heads": config.get("text_config", config)["num_attention_heads"],
        "layers": config.get("text_config", config).get(
            "num_hidden_layers", len(config.get("compress_ratios", ()))
        ),
    }
    print(json.dumps(result), flush=True)
    return result


def _stop_serving_server(process: subprocess.Popen) -> None:
    """Stop only our session, including workers left after their leader exits."""
    for sig, grace in ((signal.SIGTERM, 10), (signal.SIGKILL, 5)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            process.wait(timeout=1)
            return
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            rows = subprocess.check_output(
                ["ps", "-eo", "pgid=,stat="],
                text=True,
                timeout=3,
            )
            # Container PID 1 may leave zombies; they cannot retain GPUs.
            live = any(
                int(group) == process.pid and state[0] not in "ZX"
                for group, state in (row.split() for row in rows.splitlines())
            )
            if not live:
                process.wait(timeout=1)
                return
            time.sleep(0.2)
    raise RuntimeError(f"serving process group {process.pid} survived SIGKILL")


@contextmanager
def _running_serving_server(
    env: dict[str, str],
    log: Path,
    deadline: float,
    fatal_markers: tuple[str, ...] = (),
) -> Iterator[None]:
    """The Modal caller owns server lifetime; the benchmark is only a client."""
    # Refuse an existing listener rather than accepting its health response.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", int(env["PORT"])))
        except OSError as exc:
            raise RuntimeError(f"serving port {env['PORT']} is already in use") from exc
    with log.open("w") as stream:
        process = subprocess.Popen(
            [
                "bash",
                str(REMOTE_REPO / "scripts/local/run-server.sh"),
                env["SERVING_MODE"],
                str(MODEL_DIR),
                "127.0.0.1",
                env["PORT"],
            ],
            env=env,
            cwd=REMOTE_REPO,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        scanned = 0
        try:
            while True:
                if process.poll() is not None:
                    raise RuntimeError(
                        f"serving process exited during startup; see {log}"
                    )
                if fatal_markers:
                    # A wedged worker can log its failure and keep the port closed.
                    with log.open("rb") as written:
                        written.seek(scanned)
                        fresh = written.read().decode(errors="replace")
                        scanned = written.tell()
                    for marker in fatal_markers:
                        if marker in fresh:
                            raise RuntimeError(f"startup log reports {marker!r}; see {log}")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"server startup exhausted job budget; see {log}"
                    )
                try:
                    with urllib.request.urlopen(
                        f"http://127.0.0.1:{env['PORT']}/health",
                        timeout=min(3, remaining),
                    ) as response:
                        if response.status == 200:
                            break
                except (urllib.error.URLError, TimeoutError):
                    pass  # Readiness failures are retried only within the job budget.
                time.sleep(min(1, remaining))
            yield
        finally:
            _stop_serving_server(process)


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
    if not _kernel_extensions_ready():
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
        with _running_serving_server(env, run / "server.log", deadline):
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


GLM_SMOKE_MODE_SECONDS = 540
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
    manifest = json.loads(Path("/opt/remnant-build.json").read_text())
    for family in ("sglang", "flashmla"):
        if (
            manifest["source_identities"][family]["commit"]
            != SOURCE_IDENTITIES[family]["commit"]
        ):
            raise RuntimeError(f"Serving build source mismatch: {family}")
    if not manifest.get("binaries"):
        raise RuntimeError("Serving build has no compiled binary identities")
    for name, expected in {
        **manifest["binaries"],
        **manifest.get("fp4_precompile_artifacts", {}),
    }.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Serving binary identity changed: {name}")
    return manifest


def _check_serving_smoke_image() -> dict:
    if MODEL_FAMILY == "glm53":
        return _check_glm_serving_image()
    _serving_smoke_profile(MODEL_FAMILY)
    manifest = _check_serving_build()
    if (
        manifest.get("validation_suite") != "v41-fp4"
        or not manifest.get("fp4_precompile_artifacts")
        or not _kernel_extensions_ready()
    ):
        raise RuntimeError("V4.1 requires a CPU-verified compiled serving image")
    if "stubs" in os.environ.get("LD_LIBRARY_PATH", ""):
        raise RuntimeError("CPU-only driver stubs must not enter the GPU runtime")
    # V4.1 model-free compilation deliberately uses the old dsv4 config fixture.
    # Its identity is separate from the selected serving checkpoint.
    return {"revision": MODEL_REVISION, "sha256": MODEL_PROFILE.config_sha256}


def _check_glm_serving_image() -> dict:
    if MODEL_FAMILY != "glm53" or not compiled_image_id:
        raise ValueError("GLM serving smoke requires glm53 and a verified REMNANT_COMPILED_IMAGE")
    build = Path("/opt/remnant-build.json")
    if not build.is_file() or not Path(GLM_SMOKE_PYTHON).is_file():
        raise RuntimeError("The verified GLM runtime or its build manifest is missing")
    if "stubs" in os.environ.get("LD_LIBRARY_PATH", ""):
        raise RuntimeError("CPU-only driver stubs must not enter the GPU runtime")
    config = _check_serving_build()["model_config"]
    if config["revision"] != MODEL_REVISION or config["sha256"] != MODEL_PROFILE.config_sha256:
        raise RuntimeError("The compiled image and serving checkpoint revisions differ")
    return config


def _check_glm_serving_checkpoint(compiled_config: dict) -> dict:
    return _check_serving_checkpoint(compiled_config)


def _check_serving_checkpoint(compiled_config: dict) -> dict:
    checkpoint = _check_model_cache()
    digest = hashlib.sha256((MODEL_DIR / "config.json").read_bytes()).hexdigest()
    if digest != compiled_config["sha256"] or digest != MODEL_PROFILE.config_sha256:
        raise RuntimeError(
            "Mounted model config does not match the verified profile/image"
        )
    return {**checkpoint, "config_sha256": digest}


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
    checkpoint = _check_glm_serving_checkpoint(compiled_config) if check_checkpoint else None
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


def _glm_chat_request(port: str, deadline: float) -> dict:
    return _smoke_chat_request(port, deadline, "glm53")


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


def _glm_smoke_settings(port: str, mode: str, deadline: float) -> dict:
    return _smoke_settings(port, mode, deadline, "glm53")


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
            "PATH": f"{Path(GLM_SMOKE_PYTHON).parent}:{os.environ['PATH']}",
            "SERVING_MODE": mode,
        }
        try:
            print(f"Starting {MODEL_FAMILY} {mode} on four H200s", flush=True)
            with _running_serving_server(env, log, deadline):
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


# Installed extension checks (never compile inside a GPU function).


LSWB_SERVER_MODES = {"baseline": "baseline", "remnant": "remnant"}
LSWB_REQUESTS, LSWB_USERS = 4916, 92  # The frozen business-user-replay-v2 corpus.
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
    packed = LSWB_ROOT / "longswebench.jsonl.gz"
    prepared = LSWB_ROOT / "replay"
    if not packed.is_file():
        raise FileNotFoundError(
            f"{packed} is missing; upload it with: modal volume put lswb-replay "
            "transfer/longswebench.jsonl.gz /longswebench.jsonl.gz"
        )
    if not prepared.exists():
        # The converter reads a plain file; keep the expansion off the volume.
        with tempfile.TemporaryDirectory() as scratch:
            raw = Path(scratch) / "longswebench.jsonl"
            with gzip.open(packed, "rb") as source, raw.open("wb") as target:
                shutil.copyfileobj(source, target, 1 << 20)
            subprocess.run(
                [
                    sys.executable,
                    str(REMOTE_REPO / "scripts/local/convert_lswb.py"),
                    "--format",
                    "replay",
                    "--input",
                    str(raw),
                    "--output-dir",
                    str(prepared),
                ],
                check=True,
                timeout=1500,
            )
    manifest = json.loads((prepared / "manifest.json").read_text())
    if (manifest["selected_requests"], manifest["selected_users"]) != (
        LSWB_REQUESTS,
        LSWB_USERS,
    ):
        raise RuntimeError(
            f"expected {LSWB_REQUESTS} requests from {LSWB_USERS} users, got "
            f"{manifest['selected_requests']} from {manifest['selected_users']}"
        )
    receipt = {
        key: manifest[key]
        for key in (
            "source_dataset_sha256",
            "dataset_sha256",
            "selected_requests",
            "selected_users",
        )
    }
    (LSWB_ROOT / "prepare-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    lswb_volume.commit()
    print(json.dumps(receipt), flush=True)
    return receipt


def _http_json(url: str, payload: dict | None = None, timeout: float = 60) -> dict:
    request = urllib.request.Request(
        url,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def _check_server_info(info: dict, fmt: str) -> None:
    """Fail before the replay if the booted server is not the requested arm."""
    expected = {
        "tp_size": LSWB_TP,
        "ep_size": LSWB_EP,
        "kv_cache_format": fmt,
        "random_seed": LSWB_SEED,
        "max_running_requests": LSWB_MAX_RUN,
        "mem_fraction_static": float(LSWB_MEM_FRAC),
    }
    wrong = {k: info.get(k) for k, v in expected.items() if info.get(k) != v}
    if wrong:
        raise RuntimeError(f"server_info differs from the request: {wrong}; expected {expected}")
    sizes = info.get("cuda_graph_config", {}).get("decode", {}).get("bs") or []
    if max(sizes, default=0) < LSWB_MAX_RUN:
        raise RuntimeError(f"decode graphs {sizes} do not cover max_running_requests={LSWB_MAX_RUN}")


def _check_devices() -> list[str]:
    names = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True, timeout=30
    ).splitlines()
    if len(names) != LSWB_TP or not all("H200" in name for name in names):
        raise RuntimeError(f"expected {LSWB_TP} H200 devices, found {names}")
    return names


def _sanity_check(port: str) -> list[str]:
    """Greedy short prompts: non-degenerate text, so a bad layout fails before the replay."""
    replies = []
    for prompt in (
        "Name the capital of France in one sentence.",
        "Write a Python function that reverses a string.",
        "List three prime numbers greater than 100.",
    ):
        message = _http_json(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            {
                "model": LSWB_MODEL_NAME,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": 128,
            },
        )["choices"][0]["message"]
        text = (message.get("content") or "") + (message.get("reasoning_content") or "")
        if len(set(text)) < 8:
            raise RuntimeError(f"degenerate sanity reply for {prompt!r}: {text!r}")
        replies.append(text)
    return replies


def _replay_stalled(responses: Path, elapsed: float) -> str | None:
    """Reason to stop a replay early: nothing completes, or too many requests fail."""
    rows = [json.loads(line) for line in responses.read_text().splitlines()] if responses.is_file() else []
    if elapsed > 300 and not rows:
        return "no request completed in the first 300 s"
    failed = sum(not row.get("valid", False) for row in rows)
    if len(rows) >= 50 and failed / len(rows) > 0.05:
        return f"{failed}/{len(rows)} requests failed"
    return None


def _run_replay_point(env: dict[str, str], run: Path, tag: str, concurrency: int, duration: int) -> Path:
    root = run / "lswb-replay" / tag
    process = subprocess.Popen(
        [
            "bash",
            str(REMOTE_REPO / "scripts/local/bench-lswb.sh"),
            tag,
            env["PORT"],
            str(concurrency),
            str(duration),
        ],
        env={**env, "LSWB_RUN_ROOT": str(root)},
        cwd=REMOTE_REPO,
        start_new_session=True,
    )
    started = time.monotonic()
    limit = started + duration + 900
    try:
        while process.poll() is None:
            reason = None
            if time.monotonic() > limit:
                reason = "replay exceeded its duration plus drain allowance"
            else:
                reason = _replay_stalled(root / "client/responses.jsonl", time.monotonic() - started)
            if reason:
                raise RuntimeError(f"{tag}: {reason}")
            time.sleep(10)
        if process.returncode != 0:
            raise RuntimeError(f"{tag}: bench-lswb.sh exited {process.returncode}")
    except BaseException:
        _stop_serving_server(process)
        raise
    return root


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
    from scripts.local.business_replay import capacity_plan

    if mode not in LSWB_SERVER_MODES:
        raise ValueError(f"mode must be one of {sorted(LSWB_SERVER_MODES)}")
    if MODEL_FAMILY != "dsv41":
        raise ValueError("benchmark_lswb serves V4.1; set REMNANT_MODEL_FAMILY=dsv41")
    if (c_low or c_high) and not 0 < c_low < c_high <= LSWB_MAX_RUN:
        raise ValueError(f"give both 0 < c_low < c_high <= {LSWB_MAX_RUN}, or neither")
    if not _kernel_extensions_ready():
        raise RuntimeError("Required Remnant extensions are missing; build the image on CPU first.")
    prepared = LSWB_ROOT / "replay"
    receipt = json.loads((LSWB_ROOT / "prepare-receipt.json").read_text())
    sessions = capacity_plan.session_sizes(json.loads((prepared / "manifest.json").read_text()))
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
    (run / "prepare-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    (run / "devices.json").write_text(json.dumps(devices) + "\n")
    try:
        with _running_serving_server(
            env, run / f"serve_{mode}.log", started + startup_minutes * 60, LSWB_FATAL_MARKERS
        ):
            info = _http_json(f"http://127.0.0.1:{env['PORT']}/server_info", timeout=30)
            (run / "server-info.json").write_text(json.dumps(info, indent=2) + "\n")
            _check_server_info(info, LSWB_SERVER_MODES[mode])
            pool = int(info["max_total_num_tokens"])
            plan = capacity_plan.plan_concurrency(sessions, pool, LSWB_MAX_RUN)
            if c_high:
                # Explicit C from the first arm: only require that it fits this pool.
                peak = capacity_plan.peak_working_set(sessions, c_high)
                if peak > pool:
                    raise RuntimeError(f"C={c_high} peaks at {peak} tokens, above the {pool}-token pool")
                plan = {**plan, "c_low": c_low, "c_high": c_high, "given": True}
            (run / "c-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
            (run / "sanity.json").write_text(json.dumps(_sanity_check(env["PORT"]), indent=2) + "\n")
            for concurrency in (plan["c_low"], plan["c_high"]):
                if time.monotonic() - started + duration_s + 900 > timeout_minutes * 60:
                    raise TimeoutError("remaining budget cannot cover another replay point")
                _run_replay_point(env, run, f"{mode}-c{concurrency}", concurrency, duration_s)
                results_volume.commit()
    finally:
        results_volume.commit()
    return str(run)



def _kernel_package_dir() -> Path:
    spec = importlib.util.find_spec("sgl_kernel")
    if spec is None or not spec.submodule_search_locations:
        raise FileNotFoundError(
            "CPU-built sgl_kernel package is missing from the image"
        )
    return Path(next(iter(spec.submodule_search_locations)))


def _kernel_extensions_ready() -> bool:
    try:
        package_dir = _kernel_package_dir()
        flash_mla = package_dir / "flash_mla.py"
        flash_mla_source = flash_mla.read_text()
        if INTEGRATION["version"] == "v0.5.22":
            return any(package_dir.glob("flashmla_ops*.so")) and all(
                name in flash_mla_source for name in ("remnant_store_c4", "remnant_store_fp4", "remnant_attention")
            )
        return (
            any(package_dir.glob("flashmla_ops*.so"))
            and any(package_dir.glob("remnant_ops*.so"))
            and "remnant_buffers" in flash_mla_source
            and "remnant_sparse_decode_fwd" in flash_mla_source
        )
    except (OSError, ImportError):
        return False
