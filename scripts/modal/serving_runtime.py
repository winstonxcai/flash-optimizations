"""Model selection and SGLang process ownership for full-model workers.

The shell launcher is the source of the SGLang defaults. All commands run in
their own process group and receive arguments as individual values.
Author: Winston Cai.
"""

from __future__ import annotations

import os
import shlex
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from scripts.model_profiles import model_profile


@dataclass(frozen=True)
class _ServingProfile:
    name: str
    gpu: str
    tp: int


_PROFILES = {
    "dsv4": _ServingProfile("deepseek-v4-flash", "H100", 4),
    # The 510 GB V4.1 checkpoint needs more than 80 GB per TP4 rank.
    "dsv41": _ServingProfile("deepseek-v4-1-flash", "H200", 4),
    "glm53": _ServingProfile("glm53-flash", "H100", 8),
}


def server_resources(model: str) -> str:
    if model not in _PROFILES:
        raise ValueError(f"Unknown model {model!r}; choose from {', '.join(_PROFILES)}")
    profile = _PROFILES[model]
    return f"{profile.gpu}!:{profile.tp}"


def resolve_cache_format(model: str, integration: str, cache_format: str) -> str:
    """Validate the model and mode locally before selecting a worker."""
    model_profile(model, integration)
    choices = ("baseline", "remnant") if integration == "v0.5.22" else ("native", "direct")
    if cache_format and cache_format not in choices:
        raise ValueError(f"{integration} cache format must be one of {choices}")
    return cache_format or choices[0]


def server_environment(
    model: str, integration: str, cache_format: str, model_dir: Path, repo: Path, *,
    port: int = 30211,
) -> dict[str, str]:
    mode = resolve_cache_format(model, integration, cache_format)
    if not 1 <= port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    profile = _PROFILES[model]
    env = {
        **os.environ,
        "REMNANT_INTEGRATION": integration,
        "REMNANT_MODEL_FAMILY": model,
        "MODEL_FAMILY": model,
        "MODEL_NAME": profile.name,
        "MODEL_PATH": str(model_dir),
        "SERVING_MODE": mode,
        "TP": str(profile.tp),
        "PORT": str(port),
        "DECODE_CFG": (repo / "scripts/local/config/decode-graphs-extended.json").read_text(),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "0",
    }
    if integration == "v0.5.22":
        # The optional Rust radix tree is absent from the pinned serving image.
        env["SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND"] = "python"
    if model in ("dsv41", "glm53"):
        env["EP"] = str(profile.tp)
    if os.environ.get("REMNANT_COMPILED_IMAGE") or model in ("dsv41", "glm53"):
        # The serving interpreter may differ from the Modal worker interpreter.
        env["PATH"] = f"/opt/sglang/bin:{env['PATH']}"
    if model == "dsv41":
        env["MEM_FRAC"] = "0.90"
        env["DISABLE_FLASHINFER_AUTOTUNE"] = "1"
    if model == "glm53":
        env["GLM_REASONING_PARSER"] = "auto"
    return env


# The worker owns its pinned checkpoint, private port, process topology and
# selected cache format. Also guard argparse abbreviations and config-file
# expansion, which could otherwise override these same fields.
_MANAGED_FLAGS = frozenset("""
    --config --help --model --model-path --served-model-name --model-type
    --tokenizer-path --revision --language-model-only --encoder-only
    --host --port --grpc-mode --smg-grpc-mode --api-key --admin-api-key
    --ssl-keyfile --ssl-keyfile-password --ssl-certfile --ssl-ca-certs --enable-ssl-refresh
    --tp --tp-size --tensor-parallel-size --ep --ep-size --expert-parallel-size
    --dp --dp-size --data-parallel-size --pp --pp-size --pipeline-parallel-size
    --nnodes --node-rank --dist-init-addr --nccl-init-addr --base-gpu-id
    --gpu-id-step --gated-launch-port --kv-cache-format
    --dsv4-c4-cache-format --dsv4-c4-cache-implementation
""".split())


def server_flags(sglang_args: str) -> tuple[str, ...]:
    """Parse quoted tuning flags once. No shell evaluates the resulting values."""
    args = tuple(shlex.split(sglang_args))
    if args and not args[0].startswith("--"):
        raise ValueError("sglang_args must start with a full SGLang option name")
    for arg in args:
        if "\0" in arg:
            raise ValueError("SGLang arguments cannot contain NUL")
        flag = arg.partition("=")[0]
        if flag.startswith("--") and any(name.startswith(flag) for name in _MANAGED_FLAGS):
            raise ValueError(f"{flag} is managed by the serving worker")
        if flag in ("-h", "-m", "-p", "-c"):
            raise ValueError(f"Use full SGLang option names instead of {flag}")
    return args


def stop_process_group(process: subprocess.Popen) -> None:
    """Reap this worker's subprocess and kill any descendants left in its session."""
    for sig, grace in ((signal.SIGTERM, 10), (signal.SIGKILL, 5)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            process.wait(timeout=1)
            return
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            rows = subprocess.check_output(
                ["ps", "-eo", "pgid=,stat="], text=True, timeout=3,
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
def running_server(
    env: dict[str, str], log: Path, deadline: float, *, repo: Path,
    host: str = "127.0.0.1", extra_args: tuple[str, ...] = (),
    fatal_markers: tuple[str, ...] = (), command: list[str] | None = None,
) -> Iterator[subprocess.Popen]:
    """Wait for HTTP health and stop the entire owned group on every exit."""
    port = int(env["PORT"])
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
        except OSError as exc:
            raise RuntimeError(f"cannot bind serving address {host}:{port}: {exc}") from exc
    command = command or [
        "bash", str(repo / "scripts/local/run-server.sh"), env["SERVING_MODE"],
        env["MODEL_PATH"], host, str(port), *extra_args,
    ]
    with log.open("w") as stream:
        process = subprocess.Popen(
            command, env=env, cwd=repo, stdout=stream,
            stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            with log.open("rb") as reader:
                markers = tuple(marker.encode() for marker in fatal_markers)
                overlap = max((len(marker) for marker in markers), default=1) - 1
                tail = b""
                while True:
                    status = process.poll()
                    if status is not None:
                        raise RuntimeError(f"SGLang exited with status {status} during startup; see {log}")
                    if markers:
                        fresh = tail + reader.read()
                        for marker in markers:
                            if marker in fresh:
                                raise RuntimeError(f"startup log reports {marker.decode()!r}; see {log}")
                        tail = fresh[-overlap:] if overlap else b""
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(f"server startup exhausted job budget; see {log}")
                    try:
                        with urllib.request.urlopen(
                            f"http://127.0.0.1:{port}/health", timeout=min(3, remaining),
                        ) as response:
                            if response.status == 200:
                                break
                    except (urllib.error.URLError, TimeoutError):
                        pass
                    time.sleep(max(0.0, min(1.0, deadline - time.monotonic())))
            yield process
        finally:
            stop_process_group(process)


def wait_for_server(process: subprocess.Popen, deadline: float, log: Path) -> None:
    """Keep a healthy server available until the deadline and report early exits."""
    try:
        status = process.wait(timeout=max(0.0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        return
    raise RuntimeError(f"SGLang exited with status {status} while serving; see {log}")
