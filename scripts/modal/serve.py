"""Download, serve and evaluate pinned model checkpoints on Modal.

Run `python -m scripts.modal.serve --help` for the four commands. Argument
parsing, model selection and source validation run locally, before app startup.
Author: Winston Cai.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shlex
import subprocess
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

from scripts.model_profiles import check_model_cache, model_profile
from scripts.sources import check_sources, integration_profile

MODELS = ("dsv4", "dsv41", "glm53")
MODELS_ROOT = Path("/models")
RESULTS_ROOT = Path("/results")
REPLAY_ROOT = Path("/lswb")
RESULTS_VOLUME = "remnant-stage2a-results"


@dataclass(frozen=True)
class Request:
    command: str
    model: str
    integration: str
    cache_format: str = ""
    timeout_minutes: int = 60
    sglang_args: tuple[str, ...] = ()
    c_low: int = 0
    c_high: int = 0
    duration_s: int = 900

    @property
    def checkpoint(self) -> Path:
        return MODELS_ROOT / model_profile(self.model, self.integration).directory


def parse_args(argv: list[str] | None = None) -> Request:
    from scripts.modal.serving_runtime import resolve_cache_format, server_flags

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, description in (
        ("download_model", "download and verify the selected checkpoint on its CPU worker"),
        ("serve_model", "start a bounded SGLang server with an authenticated HTTPS endpoint"),
        ("longbenchv2", "run the official LongBench v2 task on a private SGLang server"),
        ("longswe_replay", "replay LongSWE sessions at two matched concurrency levels"),
    ):
        cmd = commands.add_parser(name, help=description, description=description, allow_abbrev=False)
        cmd.add_argument("--model", choices=MODELS, default="dsv4", help="checkpoint family (default: dsv4)")
        cmd.add_argument(
            "--integration", choices=("v0.5.18", "v0.5.22"),
            default=os.environ.get("REMNANT_INTEGRATION", "v0.5.22"),
            help="fork pair (default: REMNANT_INTEGRATION, otherwise v0.5.22)",
        )
        if name == "download_model":
            continue
        cmd.add_argument("--cache-format", default="", help="v0.5.22: baseline (default) or remnant")
        cmd.add_argument(
            "--timeout-minutes", type=int, default=62 if name == "longswe_replay" else 60,
            help="total GPU work time, including server startup (1–240 minutes)",
        )
        if name == "serve_model":
            cmd.add_argument("--sglang-args", default="", help="quoted SGLang tuning flags appended to defaults")
        if name == "longswe_replay":
            cmd.add_argument("--c-low", type=int, default=0, help="first concurrency (default: derive both from KV capacity)")
            cmd.add_argument("--c-high", type=int, default=0, help="second concurrency")
            cmd.add_argument("--duration-s", type=int, default=900, help="seconds per replay point (default: 900)")
    args = parser.parse_args(argv)
    try:
        model_profile(args.model, args.integration)
        if args.command == "download_model":
            return Request(args.command, args.model, args.integration)
        if not 1 <= args.timeout_minutes <= 240:
            raise ValueError("--timeout-minutes must be between 1 and 240")
        if args.command == "longswe_replay":
            from scripts.modal.serving_evals import REPLAY_DRAIN_ALLOWANCE, validate_replay_options

            validate_replay_options(args.c_low, args.c_high, args.duration_s, 48)
            if 2 * args.duration_s + REPLAY_DRAIN_ALLOWANCE >= args.timeout_minutes * 60:
                raise ValueError("the work budget must cover startup, both replay points and the final drain allowance")
        args.sglang_args = server_flags(getattr(args, "sglang_args", ""))
        args.cache_format = resolve_cache_format(args.model, args.integration, args.cache_format)
        return Request(**vars(args))
    except ValueError as exc:
        parser.error(str(exc))


def _download(request: Request, volume) -> dict:
    from huggingface_hub import snapshot_download

    profile = model_profile(request.model, request.integration)
    snapshot_download(
        repo_id=profile.repository, revision=profile.revision, local_dir=str(request.checkpoint),
        max_workers={"dsv4": 4, "dsv41": 16, "glm53": 8}[request.model],
    )
    verified = check_model_cache(profile, request.checkpoint)
    volume.commit()
    return {"checkpoint": str(request.checkpoint), **verified}


def _check_runtime(
    request: Request, repo: Path, env: dict[str, str], *, loaded: bool, timeout_s: float = 240,
) -> None:
    # Inspect artifacts on the CPU. Check the registered operators with the
    # actual serving interpreter/driver before starting the server on its GPU.
    if loaded:
        function, args = "check_loaded_serving_kernels", [request.integration, request.cache_format]
    else:
        function, args = "check_serving_artifacts", [request.model, request.integration, request.cache_format]
    program = f"import sys; from scripts.modal.serving_images import {function}; {function}(*sys.argv[1:])"
    subprocess.run(["python3", "-c", program, *args], cwd=repo, env=env, check=True, timeout=timeout_s)


def _prepare(request: Request, replay_volume) -> None:
    """Check the mounted checkpoint, selected runtime and replay data on CPU."""
    from scripts.modal.serving_images import REMOTE_REPO
    from scripts.modal.serving_runtime import server_environment

    check_model_cache(model_profile(request.model, request.integration), request.checkpoint)
    env = server_environment(request.model, request.integration, request.cache_format, request.checkpoint, REMOTE_REPO)
    _check_runtime(request, REMOTE_REPO, env, loaded=False)
    if request.command == "longbenchv2":
        subprocess.run(
            ["/opt/remnant-longbench/bin/python", "-c",
             "import sys; from transformers import AutoTokenizer; "
             "AutoTokenizer.from_pretrained(sys.argv[1], local_files_only=True, trust_remote_code=True)",
             str(request.checkpoint)],
            env=env, cwd=REMOTE_REPO, check=True, timeout=180,
        )
    if request.command == "longswe_replay":
        from scripts.modal.serving_evals import prepare_replay

        prepare_replay(REMOTE_REPO, REPLAY_ROOT)
        replay_volume.commit()


@contextmanager
def _server_log(run: Path, api_key: str | None):
    log = run / "server.log"
    if api_key is None:
        yield log
        return
    # SGLang logs its resolved flags. Keep the live key off the results volume.
    with tempfile.TemporaryDirectory() as scratch:
        private = Path(scratch) / "server.log"
        try:
            yield private
        finally:
            if private.exists():
                with private.open("rb") as raw, log.open("wb") as redacted:
                    for line in raw:
                        redacted.write(line.replace(api_key.encode(), b"[redacted]"))


def _run_model(request: Request, results_volume):
    """Stream readiness to the local caller and persist logs even on failure."""
    import modal
    from scripts.modal.serving_evals import run_longbenchv2, run_longswe_replay
    from scripts.modal.serving_images import REMOTE_REPO
    from scripts.modal.serving_runtime import running_server, server_environment, wait_for_server

    deadline = time.monotonic() + request.timeout_minutes * 60
    env = server_environment(request.model, request.integration, request.cache_format, request.checkpoint, REMOTE_REPO)
    run = Path(tempfile.mkdtemp(prefix=f"{request.command}-{request.model}-{request.cache_format}-", dir=RESULTS_ROOT))
    env.update(RESULTS_HOST=str(run), LOG_HOST=str(run), HOST_REPO=str(REMOTE_REPO))
    (run / "request.json").write_text(json.dumps(asdict(request), indent=2) + "\n")
    (run / "source-identities.json").write_text(env["REMNANT_SOURCE_IDENTITIES"] + "\n")
    api_key = secrets.token_urlsafe(32) if request.command == "serve_model" else None
    flags = request.sglang_args
    if api_key:
        flags += ("--api-key", api_key)
    if request.command == "longswe_replay":
        env.update(MAX_RUN="48", SERVER_SEED="20260919")
        if request.model == "dsv41":
            env["MEM_FRAC"] = "0.92"
    print(f"Writing {request.command} artifacts to {RESULTS_VOLUME}/{run.name}", flush=True)
    try:
        with _server_log(run, api_key) as log:
            _check_runtime(request, REMOTE_REPO, env, loaded=True, timeout_s=min(240, deadline - time.monotonic()))
            with running_server(
                env, log, deadline, repo=REMOTE_REPO, host="0.0.0.0" if api_key else "127.0.0.1",
                extra_args=flags, fatal_markers=("CUDA out of memory", "NCCL error", "Segmentation fault"),
            ) as process:
                if api_key:
                    with modal.forward(int(env["PORT"])) as tunnel:
                        yield {"base_url": tunnel.url + "/v1", "model": env["MODEL_NAME"], "api_key": api_key}
                        wait_for_server(process, deadline, log)
                else:
                    remaining = int(deadline - time.monotonic())
                    if remaining <= 0:
                        raise TimeoutError("server startup exhausted the evaluation budget")
                    if request.command == "longbenchv2":
                        run_longbenchv2(REMOTE_REPO, env, run, remaining)
                    else:
                        run_longswe_replay(
                            REMOTE_REPO, env, run, REPLAY_ROOT, c_low=request.c_low,
                            c_high=request.c_high, duration_s=request.duration_s,
                            timeout_s=remaining, commit_results=results_volume.commit,
                        )
    finally:
        results_volume.commit()
    yield {"results_volume": RESULTS_VOLUME, "directory": str(run.relative_to(RESULTS_ROOT))}


def _submit(request: Request, repo: Path) -> None:
    import modal
    from scripts.modal.serving_images import REMOTE_REPO, download_image, server_image
    from scripts.modal.serving_runtime import server_resources

    profile = model_profile(request.model, request.integration)
    app = modal.App(f"remnant-{request.command.replace('_', '-')}-{request.model}", include_source=False)
    checkpoint = modal.Volume.from_name(profile.volume, create_if_missing=request.command == "download_model")
    if request.command == "download_model":
        download = app.function(
            image=download_image(repo).add_local_file(__file__, str(REMOTE_REPO / "scripts/modal/serve.py"), copy=True),
            volumes={str(MODELS_ROOT): checkpoint}, cpu=8,
            memory=32768, timeout=3600 if request.model == "glm53" else 6 * 3600, retries=0,
        )(_download)
        with modal.enable_output(), app.run():
            print(json.dumps(download.remote(request, checkpoint)), flush=True)
        return

    override = os.environ.get("REMNANT_SGLANG_SOURCE_OVERRIDE")
    identities = check_sources(repo, {"sglang": Path(override)} if override else None, integration=request.integration)
    image = server_image(repo, integration_profile(request.integration), identities, request.model)
    image = image.add_local_file(__file__, str(REMOTE_REPO / "scripts/modal/serve.py"), copy=True)
    if request.command == "longbenchv2":
        # Keep the scoring client's dependencies out of the SGLang runtime.
        serving_python = "/opt/sglang/bin/python" if os.environ.get("REMNANT_COMPILED_IMAGE") else "python3"
        install = (
            "from importlib.metadata import version; import subprocess; "
            "subprocess.run(['/opt/remnant-longbench/bin/pip', 'install', "
            "'lm-eval[api,longbench]==0.4.13', 'transformers==' + version('transformers'), "
            "'sentencepiece==' + version('sentencepiece')], check=True)"
        )
        image = image.run_commands(
            f"{serving_python} -m venv /opt/remnant-longbench",
            f"{serving_python} -c {shlex.quote(install)}",
            "/opt/remnant-longbench/bin/lm-eval run --help >/dev/null",
        ).env({"LM_EVAL_BIN": "/opt/remnant-longbench/bin/lm-eval"})
    results = modal.Volume.from_name(RESULTS_VOLUME, create_if_missing=True)
    checks = {str(MODELS_ROOT): checkpoint.read_only()}
    mounts = {**checks, str(RESULTS_ROOT): results}
    replay = None
    if request.command == "longswe_replay":
        replay = modal.Volume.from_name("lswb-replay")
        checks[str(REPLAY_ROOT)] = replay
        mounts[str(REPLAY_ROOT)] = replay.read_only()
    prepare = app.function(image=image, volumes=checks, cpu=4, memory=8192, timeout=1800, retries=0)(_prepare)
    worker = app.function(
        image=image, volumes=mounts, gpu=server_resources(request.model), cpu=24, memory=262144,
        timeout=request.timeout_minutes * 60 + 60, max_containers=1,
    )(_run_model)
    with modal.enable_output(), app.run():
        prepare.remote(request, replay)
        for event in worker.remote_gen(request, results):
            print(json.dumps(event), flush=True)


def main(argv: list[str] | None = None) -> None:
    from scripts.build_lock import acquire, release

    request = parse_args(argv)
    repo = Path(__file__).resolve().parents[2]
    acquire(repo)
    try:
        _submit(request, repo)
    finally:
        release(repo)


if __name__ == "__main__":
    # Submit importable worker functions and request types to remote containers.
    from scripts.modal.serve import main

    main()
