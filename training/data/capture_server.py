"""Preflight and launch the pinned stock capture runtime in a GPU environment.

Author: Winston Cai.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

from scripts.model_profiles import model_profile

REPO = Path(__file__).resolve().parents[2]
UPSTREAM = "baa9befa381511cd4d56f83980951e5a45fffc6d"
FLASHMLA = "3620b63fc4ebe33950c50e1b7701b6607f44150e"
IMAGE_MANIFEST = "capture-image.json"


def git(root, *args):
    return subprocess.check_output(["git", "-C", root, *args], text=True).strip()


def source_pins():
    manifest = REPO / IMAGE_MANIFEST
    if not (REPO / ".git").exists() and manifest.is_file():
        return image_source_pins(manifest)
    pins = {}
    for name in ("sglang", "flashmla"):
        relative = f"third_party/{name}-v0.5.22"
        root = REPO / relative
        if Path(git(root, "rev-parse", "--show-toplevel")).resolve() != root:
            raise ValueError(f"uninitialized {name} checkout")
        commit = git(root, "rev-parse", "HEAD")
        expected = git(REPO, "rev-parse", f"HEAD:{relative}")
        if commit != expected or git(root, "status", "--porcelain"):
            raise ValueError(f"{name} must be clean and pinned to {expected}, found {commit}")
        pins[name] = commit
    if pins["flashmla"] != FLASHMLA:
        raise ValueError("incorrect stock FlashMLA revision")
    runtime = REPO / "third_party/sglang-v0.5.22"
    git(runtime, "merge-base", "--is-ancestor", UPSTREAM, pins["sglang"])
    if not (runtime / "python/sglang/srt/latent_capture.py").is_file():
        raise ValueError("missing native capture hooks in pinned SGLang fork")
    return pins


def image_source_pins(manifest):
    """Validate the source bundle constructed from verified Git objects."""
    bundle = json.loads(manifest.read_bytes())
    pins = bundle["pins"]
    if bundle["upstream"] != UPSTREAM or pins["flashmla"] != FLASHMLA:
        raise ValueError("incorrect capture image source pins")
    for name, digest in bundle["files"].items():
        path = manifest.parent / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"capture image source mismatch: {name}")
    return pins


def prepare(args):
    import torch

    if Path.cwd().resolve() != REPO:
        raise ValueError("launch from the parent checkout root")
    pins = source_pins()
    if torch.cuda.device_count() != 4:
        raise ValueError("expose exactly four allocated GPUs with CUDA_VISIBLE_DEVICES")
    devices = []
    for device in range(4):
        if torch.cuda.get_device_capability(device) != (9, 0):
            raise ValueError("the first capture implementation requires SM90 GPUs")
        free, total = torch.cuda.mem_get_info(device)
        name = torch.cuda.get_device_name(device)
        expected = args.gpu or ("h100" if args.family == "dsv4" else None)
        if expected is None and not (REPO / ".git").exists():
            expected = "h200"
        if expected and (expected.upper() not in name
                         or total < (75 if expected == "h100" else 130) * 2**30):
            raise ValueError(f"expected {expected.upper()} capture hardware, found {name}, {total} bytes")
        devices.append(dict(name=name, free_bytes=free, capacity_bytes=total))
    # Conservative bound for the audited all-rank path. Default capacity grows
    # with active requests only and is reserved by lowering the serving pool.
    layer_count = 21 if args.family == "dsv4" else 11
    shadow_rows = (args.context + 3) // 4 if args.family == "dsv4" else args.context
    raw_width = 512 * (4 if args.family == "dsv4" else 2)
    layers_per_rank = layer_count if args.audit or args.all_ranks else (layer_count + 3) // 4
    shadow = args.concurrency * shadow_rows * raw_width * layers_per_rank
    if args.prefix_reuse == "native":
        # The Native page shadow lives on the host. Decode candidates still use GPU memory.
        shadow = args.concurrency * (1 << 27)
    if any(f["free_bytes"] - f["capacity_bytes"] * args.memory_fraction <
           shadow + (2 << 30) for f in devices):
        raise ValueError("lower the memory fraction or concurrency to reserve capture HBM")
    if args.family == "glm53" and any(
        f["free_bytes"] - shadow < 78 * 2**30 for f in devices
    ):
        raise ValueError("GLM TP4 capture requires room beyond the historical weight load")
    profile = model_profile(args.family, "v0.5.22")
    config = args.checkpoint / "config.json"
    if hashlib.sha256(config.read_bytes()).hexdigest() != profile.config_sha256:
        raise ValueError("checkpoint config hash does not match the pinned model")
    index = args.checkpoint / "model.safetensors.index.json"
    shards = set(json.loads(index.read_bytes())["weight_map"].values())
    if len(shards) != profile.shards:
        raise ValueError("missing or additional checkpoint shards")
    for name in shards | set(profile.metadata_files):
        path = args.checkpoint / name
        receipt = args.checkpoint / ".cache/huggingface/download" / (name + ".metadata")
        snapshot = args.checkpoint.resolve().name == profile.revision
        if not path.is_file() or (not snapshot and (
            not receipt.is_file() or receipt.read_text().splitlines()[0] != profile.revision
        )):
            raise ValueError(f"missing checkpoint file or revision receipt: {name}")
    if importlib.util.find_spec("sgl_kernel") is None:
        raise ValueError("stock SGLang GPU environment is missing sgl_kernel")
    if args.family == "dsv4":
        from sgl_kernel import flashmla_ops
        from sgl_kernel.flash_mla import flash_mla_with_kvcache

        if flashmla_ops is None or not callable(flash_mla_with_kvcache):
            raise ValueError("stock FlashMLA sparse attention binding is unavailable")
    if args.scratch.exists():
        raise ValueError("use a fresh scratch directory")
    if shutil.disk_usage(args.scratch.parent).free < 8 * 2**30:
        raise ValueError("fewer than 8 GiB free for bounded staging and diagnostics")
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", args.port))
    return {"pins": pins, "devices": devices, "shadow_bytes_per_rank_bound": shadow,
            "model_revision": profile.revision}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=("dsv4", "glm53"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--context", type=int, default=163840)
    parser.add_argument("--memory-fraction", type=float, default=0.86)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--gpu", choices=("h100", "h200"))
    parser.add_argument("--measure-capture", action="store_true")
    parser.add_argument("--prefix-reuse", choices=("off", "trajectory", "native"), default="off")
    parser.add_argument("--all-ranks", action="store_true",
                        help="capture row evidence from all four ranks during a trajectory probe")
    parser.add_argument("--port", type=int, default=30312)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--audit", action="store_true")
    modes.add_argument("--ordinary", action="store_true",
                       help="capture-off reference with stock graph, overlap and radix defaults")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.context < 1 or args.concurrency < 1 or not 0 < args.memory_fraction < 1:
        parser.error("positive context/concurrency and 0 < memory fraction < 1 required")
    if args.prefix_reuse != "off" and args.family != "dsv4":
        parser.error("trajectory reuse requires the V4 capture backend")
    if args.all_ranks and (args.prefix_reuse == "off" or args.ordinary):
        parser.error("--all-ranks requires a trajectory capture boot")
    details = prepare(args)
    print(json.dumps(details), flush=True)
    if args.check:
        return
    args.scratch.mkdir()
    revision = details["model_revision"]
    env = os.environ.copy()
    runtime = str(REPO / "third_party/sglang-v0.5.22/python")
    env.update(
        PYTHONPATH=runtime + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""),
        REMNANT_NATIVE_CAPTURE_DIR=str(args.scratch.resolve()),
        REMNANT_NATIVE_CAPTURE_MODEL=args.family,
        REMNANT_NATIVE_CAPTURE_AUDIT=str(int(args.audit or args.all_ranks)),
        REMNANT_NATIVE_CAPTURE_CONTEXT=str(args.context),
        REMNANT_NATIVE_CAPTURE_CONCURRENCY=str(args.concurrency),
        REMNANT_NATIVE_CAPTURE_PREFIX=args.prefix_reuse,
        REMNANT_NATIVE_CAPTURE_MEASURE=str(int(args.measure_capture)),
        SGLANG_JIT_DEEPGEMM_PRECOMPILE="0",
    )
    if args.prefix_reuse == "native":
        # The readiness probe must not send unobserved model requests into the cache.
        env["SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION"] = "0"
    command = [
        sys.executable, "-m", "sglang.launch_server", "--model-path", str(args.checkpoint.resolve()),
        "--served-model-name", args.family, "--host", "127.0.0.1", "--port", str(args.port),
        "--tp", "4", "--context-length", str(args.context),
        "--mem-fraction-static", str(args.memory_fraction), "--max-running-requests", str(args.concurrency),
        "--disable-radix-cache", "--disable-overlap-schedule", "--skip-server-warmup",
        "--cuda-graph-config", '{"decode":{"backend":"disabled"},"prefill":{"backend":"disabled"}}',
        "--random-seed", "42", "--trust-remote-code",
    ]
    if args.family == "dsv4":
        command += ["--chunked-prefill-size", "8192", "--reasoning-parser", "deepseek-v4",
                    "--tool-call-parser", "deepseekv4"]
    else:
        command += ["--ep-size", "4", "--chunked-prefill-size", "2048", "--language-model-only",
                    "--dtype", "bfloat16", "--kv-cache-dtype", "fp8_e4m3",
                    "--dsa-decode-backend", "tilelang", "--dsa-prefill-backend", "tilelang",
                    "--reasoning-parser", "glm45", "--tool-call-parser", "glm47"]
    if args.prefix_reuse in ("trajectory", "native"):
        command.remove("--disable-radix-cache")
        command.append("--enable-cache-report")
    if args.ordinary:
        env.pop("REMNANT_NATIVE_CAPTURE_DIR", None)
        if args.prefix_reuse == "off":
            command.remove("--disable-radix-cache")
        command.remove("--disable-overlap-schedule")
        graph = command.index("--cuda-graph-config")
        del command[graph:graph + 2]
    details.update(
        command=command, phase="audit" if args.audit else "ordinary" if args.ordinary else "capture",
        family=args.family, concurrency=args.concurrency, model_revision=revision,
        measure_capture=args.measure_capture, prefix_reuse=args.prefix_reuse, all_ranks=args.all_ranks,
    )
    (args.scratch / "boot.json").write_text(json.dumps(details, indent=2) + "\n")
    os.execve(command[0], command, env)


if __name__ == "__main__":
    main()
