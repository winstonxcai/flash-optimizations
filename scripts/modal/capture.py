"""Collect and qualify Native latent captures on Modal.

Author: Winston Cai.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from scripts.model_profiles import check_model_cache, model_profile
from scripts.modal.serving_runtime import running_server
from training.data.capture_cohort import DATASET_REVISION, DATASET_SHA256, check_native_pilot
from training.data.capture_server import IMAGE_MANIFEST, UPSTREAM, git, source_pins

REPO = Path(__file__).resolve().parents[2]
RUNTIME = Path("third_party/sglang-v0.5.22")
REFERENCE = "e8d248a2037ce566e6f9e2dbd1cd45f5885de784"
CONTEXT = 163840
# All-rank V4 audits reserve more HBM than the regular capture path. The
# first C2 boot at 0.86 fell to 30 MiB free while loading decode kernels.
MEMORY_FRACTION = {"dsv4": 0.82, "glm53": 0.86}
ORACLE = Path("reference/python/sglang/benchmark/remnant/calibrate.py")
BASE_DIGEST = "sha256:5fc09edb6a0bb1d5b6992b543723c66d08f86d7a507e951e87e0d05db4ac766e"
COHORT = "fff996910c7c52b039304d8d02dde2d29bb8dd3a7147a33e66c5ac932848b89b"
DATASET_URL = (
    "https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories"
    f"/resolve/{DATASET_REVISION}/trajectories.parquet"
)
MODELS, INPUTS, RESULTS = map(Path, ("/models", "/inputs", "/results"))
INPUT_VOLUME = "remnant-capture-inputs"
RESULT_VOLUME = "remnant-capture-results"
RUN_LOCKS = "remnant-capture-run-locks"
GPUS = {"dsv4": "H100!:4", "glm53": "H200:4"}
CONCURRENCY = 2
CPU_CORES = 24
MEMORY_MIB = 262144
PORT = 30312
PILOT_CAP = Decimal("30")
PILOT_PREP = Decimal("1")
PILOT_MARGIN = Decimal("2.32")
PILOT_WALL = 75 * 60
PILOT_DRAIN = 3 * 60
SHA256 = re.compile(r"[0-9a-f]{64}")
RUN_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def export_git(repo, commit, target, paths):
    target.mkdir(parents=True, exist_ok=True)
    # Use Git objects to avoid including local caches or worktree metadata.
    archive = subprocess.check_output(["git", "-C", repo, "archive", commit, *paths], timeout=60)
    import io
    import tarfile

    def shipped_member(member, destination):
        if {".claude", ".agents"}.intersection(Path(member.name).parts):
            return None
        return tarfile.data_filter(member, destination)

    with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
        bundle.extractall(target, filter=shipped_member)


def build_context(root, modal_version):
    pins = source_pins()
    parent = git(REPO, "rev-parse", "HEAD")
    paths = (
        "Dockerfile.capture", "scripts/model_profiles.py", "scripts/local/capture-latent.sh",
        "scripts/modal/capture.py", "scripts/modal/serving_runtime.py", "training",
    )
    if git(REPO, "status", "--porcelain", "--untracked-files=all", "--", *paths):
        raise ValueError("commit the capture image inputs before preparing the Modal image")
    source = root / "source"
    export_git(REPO, parent, source, paths)
    (source / "Dockerfile.capture").rename(root / "Dockerfile.capture")
    if BASE_DIGEST not in (root / "Dockerfile.capture").read_text():
        raise ValueError("capture image base digest differs from the planned source identity")
    export_git(REPO / RUNTIME, pins["sglang"], source / RUNTIME, ("LICENSE", "python/sglang"))
    export_git(
        REPO / RUNTIME, REFERENCE, source / "reference",
        ("LICENSE", "python/sglang/benchmark/remnant", "python/sglang/srt/remnant"),
    )
    # A symlink's target would otherwise be outside the file manifest contract.
    files = {}
    for path in sorted(source.rglob("*")):
        if path.is_symlink():
            if not path.resolve().is_relative_to(source) or not path.is_file():
                raise ValueError(f"unsupported source symlink: {path.relative_to(source)}")
            contents = path.read_bytes()
            path.unlink()
            path.write_bytes(contents)
        if path.is_file():
            files[path.relative_to(source).as_posix()] = digest(path)
    manifest = dict(
        pins={**pins, "parent": parent}, upstream=UPSTREAM, oracle=REFERENCE,
        base_image=BASE_DIGEST, dockerfile=digest(root / "Dockerfile.capture"),
        modal_version=modal_version, files=files,
    )
    path = source / IMAGE_MANIFEST
    write_json(path, manifest)
    return digest(path)


def check_image():
    import platform
    import torch
    import sglang
    from sglang.srt import latent_capture
    from training.data.capture_replay import v4_reference

    manifest = read_json(REPO / IMAGE_MANIFEST)
    source_pins()
    if platform.machine() != "x86_64" or manifest["base_image"] != BASE_DIGEST:
        raise ValueError("unexpected architecture or base image")
    package = REPO / RUNTIME / "python/sglang"
    if Path(sglang.__file__).resolve() != package / "__init__.py" or (
        Path(latent_capture.__file__).resolve() != package / "srt/latent_capture.py"
    ):
        raise ValueError("SGLang or its capture hook resolved outside the pinned bundle")
    # The stock sgl_kernel initializer loads device-specific ops. Check the
    # shipped binding and binaries on CPU, then import it in GPU preflight.
    spec = importlib.util.find_spec("sgl_kernel")
    if spec is None or not spec.submodule_search_locations:
        raise ValueError("missing stock sgl_kernel")
    stock = Path(next(iter(spec.submodule_search_locations))).resolve()
    binding = stock / "flash_mla.py"
    if (stock.is_relative_to(REPO) or not binding.is_file()
            or "def flash_mla_with_kvcache(" not in binding.read_text()
            or not list(stock.rglob("flashmla_ops*.so"))):
        raise ValueError(f"missing stock FlashMLA binding or extension under {stock}")
    if not shutil.which("bash") or not shutil.which("ps") or not torch.version.cuda:
        raise ValueError("capture image requires bash, ps and vendor CUDA PyTorch")
    if manifest["oracle"] != REFERENCE:
        raise ValueError("incorrect V4 replay reference")
    v4_reference(REPO / ORACLE)


def concurrency_ladder(value):
    try:
        points = tuple(map(int, value.split(",")))
    except ValueError as error:
        raise argparse.ArgumentTypeError("use a comma-separated concurrency ladder") from error
    if not points or points != tuple(sorted(set(points))) or not 1 <= points[0] <= points[-1] <= 32:
        raise argparse.ArgumentTypeError("concurrency ladder must increase within 1..32")
    return points


def engineering_groups(manifest, group_size, group_count):
    groups = sorted(
        (g for g in manifest["splits"]["train"]["main"] if len(g) == group_size),
        key=lambda g: (max(p["tokens"] for p in g), g[0]["trajectory"], g[0]["turn"]),
    )
    if not 2 <= group_count <= len(groups):
        raise ValueError("insufficient distinct frozen training trajectories")
    # Evenly spaced ranks include both endpoints and sample all length quartiles.
    return [groups[i * (len(groups) - 1) // (group_count - 1)] for i in range(group_count)]


def screen_point(summary, concurrency, expected_prompts=64):
    ranks = summary["device_measurements"]
    if summary.get("measurement_error") or len(ranks) != 4 or any(r["rank"] != i for i, r in enumerate(ranks)):
        return dict(concurrency=concurrency, passed=False,
                    measurement_error=summary.get("measurement_error") or "missing TP ranks")
    peak = min(r["peak_active_requests"] for r in ranks)
    headroom = min(r["minimum_sampled_free_bytes"] for r in ranks)
    rate = summary["prompts_per_second"]
    completed = (summary["completed"] == summary["requested"] == summary["measured"] == expected_prompts
                 and math.isfinite(rate) and rate > 0)
    passed = completed and peak >= concurrency and headroom >= 2 << 30
    passed = passed and not any(r["retractions"] for r in ranks)
    return dict(
        concurrency=concurrency, peak_active_requests=peak, minimum_sampled_free_bytes=headroom,
        verified_prompts_per_hour=3600 * summary["prompts_per_second"] if completed else None,
        passed=passed,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    stages = parser.add_subparsers(dest="stage", required=True)
    compare = stages.add_parser("compare-hardware", allow_abbrev=False)
    for gpu in ("h100", "h200"):
        compare.add_argument(f"--{gpu}", type=Path, required=True)
        compare.add_argument(f"--{gpu}-performance", type=Path, required=True)
        compare.add_argument(f"--{gpu}-usd-per-hour", type=float, required=True,
                             help="Measured or quoted allocation rate including CPU and RAM")
    for stage in ("prepare", "audit", "performance", "full", "screen", "prefix-check", "interaction", "native-pilot"):
        cmd = stages.add_parser(stage, allow_abbrev=False)
        cmd.add_argument("--model", choices=GPUS, default="dsv4")
        if stage == "native-pilot":
            cmd.add_argument("--parquet", type=Path, required=True)
            cmd.add_argument("--cohort", type=Path, required=True)
            cmd.add_argument("--run-id", type=checked_id, required=True)
            cmd.add_argument("--cached-image-id", required=True)
            cmd.add_argument("--profile", required=True, type=checked_id)
            cmd.add_argument("--compute-baseline-usd", type=Decimal, required=True,
                             help="workspace ephemeral compute before the first pilot attempt")
            cmd.add_argument("--spent-floor-usd", type=Decimal, default=Decimal(0),
                             help="conservative lower bound for prior spend in this workspace during billing lag")
            cmd.add_argument("--prior-workspaces-usd", type=Decimal, default=Decimal(0),
                             help="total pilot spend in previously used workspaces")
            continue
        if stage == "prepare":
            source = cmd.add_mutually_exclusive_group(required=True)
            source.add_argument("--parquet", type=Path)
            source.add_argument("--download-parquet", action="store_true")
            cmd.add_argument("--cohort", type=Path, required=True)
            continue
        cmd.add_argument("--gpu", choices=("h100", "h200"))
        cmd.add_argument("--concurrency", type=int, default=CONCURRENCY)
        if stage == "screen":
            cmd.add_argument("--ladder", type=concurrency_ladder)
        if stage == "prefix-check":
            cmd.add_argument("--match-prefill-boundary", type=int,
                             help="compare the same final prefill chunk using a truncated warm seed")
        if stage in ("audit", "performance", "full"):
            cmd.add_argument("--prefix-reuse", choices=("off", "trajectory"), default="off")
        if stage == "interaction":
            cmd.add_argument("--common-concurrency", type=int, choices=(4, 8), default=8)
            cmd.add_argument("--screen-id", required=True, type=checked_id)
            cmd.add_argument("--prefix-check-id", required=True, type=checked_id)
        if stage in ("audit", "performance", "full"):
            cmd.add_argument("--interaction-id", type=checked_id)
        cmd.add_argument("--cohort-sha256", default=COHORT, type=checked_hash)
        cmd.add_argument("--run-id", required=True, type=checked_id)
        cmd.add_argument("--timeout-minutes", type=int, default=30 if stage == "audit" else None,
                         required=stage != "audit")
        if stage in ("performance", "full"):
            cmd.add_argument("--audit-id", required=True, type=checked_id)
        if stage == "full":
            cmd.add_argument("--performance-id", required=True, type=checked_id)
            cmd.add_argument("--resume", action="store_true")
            cmd.add_argument("--replace-trajectory", action="append", default=[],
                             metavar="MAIN=RESERVE", help="Apply the same frozen reserve swap to both models")
    args = parser.parse_args(argv)
    if args.stage == "compare-hardware":
        if any(not math.isfinite(rate) or rate <= 0 for rate in (args.h100_usd_per_hour, args.h200_usd_per_hour)):
            parser.error("allocation rates must be finite and positive")
        return args
    if args.stage == "native-pilot":
        if args.model != "dsv4" or not re.fullmatch(r"im-[A-Za-z0-9]+", args.cached_image_id):
            parser.error("native-pilot requires dsv4 and a prepared Modal image ID")
        args.gpu, args.concurrency, args.prefix_reuse = "h200", 8, "native"
        args.download_parquet = False
        args.cohort_sha256 = digest(args.cohort)
        args.timeout_minutes = PILOT_WALL // 60
        return args
    if args.stage != "prepare":
        args.prefix_reuse = ("trajectory" if args.stage in ("interaction", "prefix-check")
                             else getattr(args, "prefix_reuse", "off"))
        if args.prefix_reuse == "trajectory" and args.stage in ("audit", "performance", "full") and not args.interaction_id:
            parser.error("trajectory qualification needs --interaction-id")
        if args.stage == "prefix-check":
            if args.gpu == "h200" or args.concurrency != 2:
                parser.error("prefix-check uses H100 at C2")
            boundary = args.match_prefill_boundary
            if boundary is not None and (not 0 < boundary < CONTEXT or boundary % 8192):
                parser.error("--match-prefill-boundary must be a positive multiple of the V4 8192-token chunk size")
        if args.stage == "interaction" and args.concurrency < args.common_concurrency:
            parser.error("--concurrency must cover --common-concurrency")
        if not 1 <= args.concurrency <= 32:
            parser.error("--concurrency must be between 1 and 32")
        if args.model == "glm53" and (args.gpu or args.concurrency != CONCURRENCY or args.stage in ("screen", "prefix-check", "interaction")
                                      or args.prefix_reuse != "off"):
            parser.error("custom hardware and concurrency are qualified separately for V4")
        args.gpu = args.gpu or ("h100" if args.model == "dsv4" else "h200")
        if args.stage == "screen":
            args.ladder = args.ladder or ((4, 8) if args.gpu == "h100" else (8, 16, 24, 32))
            args.concurrency = args.ladder[-1]
        maximum = 30 if args.stage in ("audit", "prefix-check") else 24 * 60
        if not 2 <= args.timeout_minutes <= maximum:
            parser.error(f"{args.stage} requires 2–{maximum} minutes")
    return args


def checked_id(value):
    if not RUN_ID.fullmatch(value):
        raise ValueError(f"invalid capture run ID: {value}")
    return value


def checked_hash(value):
    if not SHA256.fullmatch(value):
        raise ValueError(f"invalid capture SHA-256: {value}")
    return value


def validate_inputs(parquet, cohort, cohort_hash):
    manifest = read_json(cohort)
    if (digest(cohort) != cohort_hash or manifest["dataset_revision"] != DATASET_REVISION
            or manifest["dataset_sha256"] != DATASET_SHA256 or digest(parquet) != DATASET_SHA256):
        raise ValueError("Parquet or frozen cohort hash/revision mismatch")
    if manifest.get("native_pilot"):
        check_native_pilot(manifest)
        return manifest
    splits = manifest["splits"]
    if {key: sum(map(len, value["main"])) for key, value in splits.items()} != {
        "train": 400, "development": 50, "held_out": 50,
    }:
        raise ValueError("unexpected frozen cohort split sizes")
    main = [group for split in splits.values() for group in split["main"]]
    repo_split = {}
    training_prompts = {}
    trajectories, issues = set(), set()
    for name, split in splits.items():
        for group in split["main"] + split["reserve"]:
            first = group[0]
            if (first["trajectory"] in trajectories or first["issue"] in issues
                    or len(group) not in (1, 4)):
                raise ValueError("a trajectory or issue is assigned to more than one group")
            trajectories.add(first["trajectory"])
            issues.add(first["issue"])
            for index, prompt in enumerate(group):
                if (prompt["trajectory"] != first["trajectory"] or prompt["issue"] != first["issue"]
                        or prompt["row"] != first["row"] or prompt["turn"] != first["turn"] + index):
                    raise ValueError("cohort groups must contain consecutive turns from one trajectory")
                if name == "train" and group in split["main"]:
                    training_prompts[(prompt["trajectory"], prompt["turn"])] = prompt
                repo = prompt["repo"].casefold()
                if repo_split.setdefault(repo, name) != name:
                    raise ValueError(f"cohort repository crosses splits: {repo}")
    if sorted(map(len, main)) != [1] * 300 + [4] * 50:
        raise ValueError("expected 300 singles and 50 four-turn groups")
    for stage, count in (("audit", 2), ("performance", 32)):
        prompts = manifest[stage]
        keys = [(p["trajectory"], p["turn"]) for p in prompts]
        if len(set(keys)) != count or len(keys) != count or any(
            training_prompts.get(key) != prompt for key, prompt in zip(keys, prompts, strict=True)
        ):
            raise ValueError(f"{stage} must contain {count} distinct frozen training prompts")
    return manifest


def paired_groups(manifest, replace):
    """Use frozen reserves with the same split and group length for both models."""
    swaps = {}
    used = set()
    for item in replace:
        main, separator, reserve = item.partition("=")
        if not separator or not main or not reserve or main in swaps or reserve in used:
            raise ValueError(f"invalid or duplicate MAIN=RESERVE assignment: {item}")
        swaps[main] = reserve
        used.add(reserve)
    found, groups = set(), []
    for split, selection in manifest["splits"].items():
        reserves = {group[0]["trajectory"]: group for group in selection["reserve"]}
        for group in selection["main"]:
            trajectory = group[0]["trajectory"]
            if trajectory in swaps:
                substitute = reserves.get(swaps[trajectory])
                if substitute is None or len(substitute) != len(group):
                    raise ValueError(f"reserve for {trajectory} must match {split} and group length")
                group = substitute
                found.add(trajectory)
            groups.append([dict(p, split=split) for p in group])
    if found != swaps.keys():
        raise ValueError(f"unknown main trajectories for replacement: {sorted(swaps.keys() - found)}")
    return groups, swaps


class PublishedArchives:
    """Publish closed databases before advancing each trajectory's receipt."""

    def __init__(self, root, commit):
        self.root = root
        self.commit = commit
        self.lock = threading.Lock()
        self.receipts = root / "receipts"
        self.snapshots = root / "snapshots"
        for path in (self.receipts, self.snapshots):
            path.mkdir(parents=True, exist_ok=True)

    def publish(self, local, prompt):
        with self.lock:
            receipt = self.receipts / f"{local.stem}.json"
            previous = read_json(receipt) if receipt.exists() else None
            digest_value = digest(local)
            name = f"{local.stem}-{digest_value}.sqlite3"
            snapshot = self.snapshots / name
            temp = snapshot.with_suffix(".tmp")
            try:
                shutil.copyfile(local, temp)
                temp.replace(snapshot)
                self.commit()
                records = {} if previous is None else previous["prompts"]
                records[prompt["rid"]] = dict(prompt)
                write_json(receipt, dict(sha256=digest_value, prompts=records))
                self.commit()
            finally:
                temp.unlink(missing_ok=True)
            if previous and previous["sha256"] != digest_value:
                old = self.snapshots / f"{local.stem}-{previous['sha256']}.sqlite3"
                old.unlink(missing_ok=True)

    def recover(self, destination=None):
        from training.data.capture_archive import Archive

        if destination is not None:
            destination.mkdir(parents=True, exist_ok=True)
        active = set()
        records = {}
        for receipt in sorted(self.receipts.glob("*.json")):
            record = read_json(receipt)
            name = receipt.stem
            snapshot = self.snapshots / f"{name}-{checked_hash(record['sha256'])}.sqlite3"
            if digest(snapshot) != record["sha256"]:
                raise ValueError(f"corrupt published trajectory archive: {snapshot.name}")
            for rid, prompt in record["prompts"].items():
                expected_name = hashlib.sha256(prompt["trajectory"].encode()).hexdigest()
                if expected_name != name or rid != prompt["rid"] or rid in records:
                    raise ValueError(f"published archive identity mismatch for {rid}")
                records[rid] = prompt
            if not record["prompts"]:
                raise ValueError(f"empty published receipt: {receipt}")
            first = next(iter(record["prompts"].values()))
            with Archive(self.snapshots, first["trajectory"], snapshot=snapshot) as archive:
                archived_ids = {rid for rid, in archive.db.execute("SELECT rid FROM prompts")}
                if archived_ids != record["prompts"].keys():
                    raise ValueError(f"published prompt set differs from {receipt}")
                for rid, prompt in record["prompts"].items():
                    archive.receipt(rid, prompt)
            active.add(snapshot)
            if destination is not None:
                shutil.copyfile(snapshot, destination / f"{name}.sqlite3")
        return records, active

    def prune_unreferenced(self, active):
        # Called only by the single writer after recovery has verified receipts.
        for path in self.snapshots.iterdir():
            if path not in active:
                path.unlink()


def run_root(args, stage=None, run_id=None):
    return RESULTS / args.model / (stage or args.stage) / (run_id or args.run_id)


def fetch_parquet(path):
    import requests

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with requests.get(DATASET_URL, timeout=(15, 45), stream=True) as response:
            response.raise_for_status()
            with temporary.open("xb") as file:
                for chunk in response.iter_content(chunk_size=8 * 2**20):
                    file.write(chunk)
        if digest(temporary) != DATASET_SHA256:
            raise ValueError("downloaded Nebius Parquet hash mismatch")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def prepare_remote(args, image_identity, writable_inputs=None):
    check_image()
    if digest(REPO / IMAGE_MANIFEST) != image_identity:
        raise ValueError("resolved image source manifest differs from the submitted image")
    profile = model_profile(args.model, "v0.5.22")
    path = MODELS / profile.directory
    checkpoint = check_model_cache(profile, path)
    checkpoint["weight_index_sha256"] = digest(path / "model.safetensors.index.json")
    parquet = INPUTS / DATASET_SHA256 / "trajectories.parquet"
    cohort = INPUTS / args.cohort_sha256 / "cohort.json"
    if writable_inputs is not None and not parquet.is_file():
        fetch_parquet(parquet)
        writable_inputs.commit()
    manifest = validate_inputs(parquet, cohort, args.cohort_sha256)
    if args.stage == "native-pilot" and not manifest.get("native_pilot"):
        raise ValueError("Native pilot requires the frozen 40-trajectory manifest")
    if args.stage == "full":
        paired_groups(manifest, args.replace_trajectory)
    return checkpoint


def check_gate(root, identity, stage):
    evidence = read_json(root / "qualified.json")
    if evidence["stage"] != stage or evidence["identity"] != identity or evidence["passed"] is not True:
        raise ValueError(f"missing passing {stage} evidence for current settings: {root}")
    return evidence


def comparable_source(evidence, identity):
    keys = ("model", "model_details", "image_id", "image_source_manifest", "cohort",
            "parquet", "context", "memory_fraction")
    if any(evidence["identity"][key] != identity[key] for key in keys):
        raise ValueError("engineering evidence comes from a different image, workload or server configuration")


def interaction_screen(args, identity):
    record = read_json(run_root(args, "screen", args.screen_id) / "latest.json")
    comparable_source(record, identity)
    if record["status"] != "complete" or record["identity"]["gpu"] != identity["gpu"]:
        raise ValueError("interaction requires a completed screen on its own hardware")
    valid = {
        p["concurrency"]: p["verified_prompts_per_hour"] for p in record["points"]
        if p["passed"] and p["concurrency"] <= args.concurrency
    }
    if args.common_concurrency not in valid:
        raise ValueError("the common concurrency must pass the single-turn screen first")
    return sorted(valid, key=lambda c: (-valid[c], c))


def verify_archives(publisher, summary, *, allow_preserved=False):
    from training.data.capture_archive import Archive, LAYERS

    records, snapshots = publisher.recover()
    selected = {item["rid"] for item in summary["requests"]
                if "pilot_status" not in summary or item.get("status") == "complete"}
    if not (selected <= records.keys() if allow_preserved else selected == records.keys()):
        raise ValueError("durable receipts differ from the selected requests")
    for snapshot in snapshots:
        receipt_name = snapshot.name.split("-", 1)[0] + ".json"
        published = read_json(publisher.receipts / receipt_name)["prompts"]
        item = next(iter(published.values()))
        with Archive(publisher.snapshots, item["trajectory"], snapshot=snapshot) as store:
            for rid in selected.intersection(published):
                layers = store.read(rid)
                family = item["model_family"]
                if published[rid].get("zero_decode"):
                    if layers or published[rid].get("saved_positions") != 0:
                        raise ValueError(f"zero-decode receipt carries a capture for {rid}")
                    continue
                if not layers or any(set(sample) != set(LAYERS[family]) or any(
                    record["q"].shape[0] != 64 or record["output"].shape[0] != 64
                    for record in sample.values()
                ) for sample in layers.values()):
                    raise ValueError(f"incomplete durable layer or head coverage for {rid}")
    return records, snapshots


def check_prefix_replay(summaries):
    warm = summaries["warm"]["requests"]
    cold = summaries["cold"]["requests"]
    forced_miss = summaries["eviction"]["requests"]
    if (any(r["cached_tokens"] for r in cold) or warm[0]["cached_tokens"]
            or any(not r["cached_tokens"] for r in warm[1:])
            or sum(r["prefilled_tokens"] for r in warm) >= sum(r["prefilled_tokens"] for r in cold)):
        raise ValueError("warm replay did not exercise prefix reuse across all later turns")
    eviction = summaries["eviction"]["eviction"]
    if (len(eviction) != 4 or any(r["native_evicted_tokens"] <= 0 or r["raw_bytes_after"] != 0 for r in eviction)
            or not forced_miss[1]["cached_tokens"] or forced_miss[2]["cached_tokens"]):
        raise ValueError("Native eviction did not release raw pages and force the expected cold third turn")
    if not any(r["cached_tokens"] for r in summaries["natural"]["requests"][1:]):
        raise ValueError("natural replies did not exercise the trajectory sampler with reuse")


def check_fixed_pair(root, reference, trial, *, first_only=False):
    import torch
    from training.data.capture_archive import Archive, compare_bytes

    def snapshot(label):
        path = root / label / "snapshots"
        published, = path.glob("*.sqlite3")
        return published

    name, items = trial
    cold, first = reference
    if first_only:
        first = first[:1]
        items = items[:1]
    with Archive(root, first[0]["trajectory"], snapshot=snapshot(cold)) as left_store, Archive(
        root, items[0]["trajectory"], snapshot=snapshot(name),
    ) as right_store:
        for expected, measured in zip(first, items, strict=True):
            if (expected["rid"] != measured["rid"] or expected["usage"] != measured["usage"]
                    or expected["fixed_token_id"] != measured["fixed_token_id"]):
                raise ValueError("fixed replay workload changed between prefix trials")
            left = left_store.read(expected["rid"])[0]
            right = right_store.read(measured["rid"])[0]
            for layer, a in left.items():
                b = right[layer]
                ai = a["logical"].argsort(stable=True)
                bi = b["logical"].argsort(stable=True)
                if a["position"] != b["position"]:
                    raise ValueError(f"fixed decode position changed for {expected['rid']}, layer {layer}")
                for field in ("logical", "raw", "native", "frequencies"):
                    if not compare_bytes(a[field][ai], b[field][bi]):
                        raise ValueError(f"{name} vs {cold}: {field} mismatch for "
                                         f"{expected['rid']}, C4 layer {layer}")
                torch.testing.assert_close(a["output"].float(), b["output"].float(), atol=0.02, rtol=0.02)


def prefill_batches(log, offset):
    with log.open("rb") as stream:
        stream.seek(offset)
        return [
            [int(new), int(cached)]
            for new, cached in re.findall(
                rb"Prefill batch, #new-seq: 1, #new-token: (\d+), #cached-token: (\d+)",
                stream.read(),
            )
        ]


def check_boundary_requests(summaries, boundary):
    cold, = summaries["boundary-cold"]["requests"]
    seed, warm = summaries["boundary-warm"]["requests"]
    prompt_tokens = cold["usage"]["prompt_tokens"]
    chunk_tokens = prompt_tokens - boundary
    if (any(cold[k] != warm[k] for k in ("rid", "usage", "fixed_token_id", "input_token_sha256"))
            or not 0 < chunk_tokens <= 8192):
        raise ValueError("boundary check needs the same fixed reply and a single final prefill chunk")
    if (cold["cached_tokens"] != 0 or cold["prefilled_tokens"] != prompt_tokens
            or seed["cached_tokens"] != 0 or seed["prefilled_tokens"] != boundary
            or seed["usage"]["prompt_tokens"] != boundary
            or warm["cached_tokens"] != boundary or warm["prefilled_tokens"] != chunk_tokens
            or warm["shared_prefix_tokens"] < boundary):
        raise ValueError("observed V4 cache hits do not reproduce the selected prefill boundary")
    earlier_batches = [[8192, 0]] * (boundary // 8192)
    cold_batches = summaries["boundary-cold"]["prefill_batches"]
    warm_batches = summaries["boundary-warm"]["prefill_batches"]
    if cold_batches != earlier_batches + [[chunk_tokens, 0]] or warm_batches != earlier_batches + [[chunk_tokens, boundary]]:
        raise ValueError(f"final prefill batches did not match: cold={cold_batches}, warm={warm_batches}")
    return cold, warm, chunk_tokens


def compare_prefill_boundary(root, summaries, boundary):
    import torch
    from training.data.capture_archive import Archive, compare_bytes

    cold, warm, chunk_tokens = check_boundary_requests(summaries, boundary)

    def read(label, request):
        snapshot, = (root / label / "snapshots").glob("*.sqlite3")
        with Archive(root, request["trajectory"], snapshot=snapshot) as archive:
            return archive.read(request["rid"])[0]

    cold_layers, warm_layers = read("boundary-cold", cold), read("boundary-warm", warm)
    if cold_layers.keys() != warm_layers.keys():
        raise ValueError("fixed boundary captures disagree on observed layers")
    layers = {}
    for layer, a in cold_layers.items():
        b = warm_layers[layer]
        if a["position"] != b["position"]:
            raise ValueError(f"fixed boundary decode position changed at layer {layer}")
        ai = a["logical"].argsort(stable=True)
        bi = b["logical"].argsort(stable=True)
        raw_fields = ("logical", "raw", "native", "frequencies")
        row_bytes = all(compare_bytes(a[field][ai], b[field][bi]) for field in raw_fields)
        x, y = a["output"].float(), b["output"].float()
        difference = x - y
        layers[str(layer)] = dict(
            c4_rows_equal=row_bytes, query_equal=compare_bytes(a["q"], b["q"]),
            swa_equal=compare_bytes(a["swa"], b["swa"]),
            output_equal=compare_bytes(a["output"], b["output"]),
            max_abs_output_delta=float(difference.abs().max()),
            relative_l2_output_delta=float(difference.norm() / x.norm()),
            outside_tolerance=int((~torch.isclose(x, y, atol=0.02, rtol=0.02)).sum()),
        )
    return dict(
        cached_tokens=boundary, matched_final_prefill_tokens=chunk_tokens,
        prompt_tokens=cold["usage"]["prompt_tokens"], fixed_token_id=cold["fixed_token_id"],
        outputs_equal=all(row["output_equal"] for row in layers.values()),
        outputs_within_tolerance=all(row["outside_tolerance"] == 0 for row in layers.values()),
        layers=layers,
    )


def project_capture(summary, first_count=None, later_count=None):
    if first_count is None and later_count is None:
        population = summary.get("population")
        if not population or population["trajectories"] + population["later_turns"] != population["prompts"]:
            raise ValueError("projection requires frozen first/later population counts")
        first_count, later_count = population["trajectories"], population["later_turns"]
    by_turn = summary["by_turn"]
    modeled = 0.0
    observed = 0.0
    predicted_bytes = 0.0
    for label, population in (("first", first_count), ("later", later_count)):
        measured = by_turn[label]
        if not measured["requests"] or not measured["elapsed_request_seconds"] > 0:
            raise ValueError("projection requires measured first and later turns")
        observed += measured["elapsed_request_seconds"]
        modeled += population * measured["elapsed_request_seconds"] / measured["requests"]
        predicted_bytes += population * measured["archive_growth_bytes"] / measured["requests"]
    occupancy = observed / summary["wall_seconds"]
    return dict(projected_worker_hours=modeled / occupancy / 3600,
                projected_gpu_days=4 * modeled / occupancy / 86400,
                projected_tib=predicted_bytes / 2**40, mean_client_occupancy=occupancy,
                by_turn=by_turn)


def qualify_interaction(root, attempt, identity, args, record, summaries):
    common = args.common_concurrency
    points = {p["trial"]: p for p in record["points"] if p["passed"]}
    if any(f"{label}-c{common}" not in points for label in ("cold", "warm")):
        raise ValueError("cold and warm points must both pass at the common concurrency")
    cold = summaries[f"cold-c{common}"]
    warm = summaries[f"warm-c{common}"]
    cold_later, warm_later = (t["by_turn"]["later"] for t in (cold, warm))
    if (cold_later["cached_tokens"] or not warm_later["cached_tokens"]
            or warm["by_turn"]["first"]["cached_tokens"]
            or warm_later["prefilled_tokens"] >= cold_later["prefilled_tokens"]):
        raise ValueError("paired comparison did not demonstrate reduced later-turn prefill")
    choice = max((p for p in points.values() if p["prefix_reuse"] == "trajectory"),
                 key=lambda p: (p["verified_prompts_per_hour"], -p["concurrency"]))
    selected = summaries[choice["trial"]]
    # Compare the observed work at each paired point even when natural replies diverge.
    work_changes = sum(
        (a["usage"]["completion_tokens"], a["finish"], a["reply_sha256"]) !=
        (b["usage"]["completion_tokens"], b["finish"], b["reply_sha256"])
        for a, b in zip(cold["requests"], warm["requests"], strict=True)
    )
    if any((a["rid"], a["usage"]["prompt_tokens"]) != (b["rid"], b["usage"]["prompt_tokens"])
           for a, b in zip(cold["requests"], warm["requests"], strict=True)):
        raise ValueError("paired cold and warm workloads differ")
    evidence = dict(
        stage="interaction", passed=True, identity=identity, attempt=attempt,
        run_id=args.run_id, prefix_check_id=args.prefix_check_id, screen_id=args.screen_id, selected=choice,
        common_concurrency=common, startup_s=choice["startup_s"],
        cold=points[f"cold-c{common}"], warm=points[f"warm-c{common}"],
        common_turn_metrics={"cold": cold["by_turn"], "warm": warm["by_turn"]},
        common_changed_replies=work_changes,
        projection=project_capture(selected),
    )
    write_json(root / "qualified.json", evidence)


def compare_hardware(h100, h200, h100_performance, h200_performance, h100_hourly, h200_hourly):
    comparable_source(h100, h200["identity"])
    if (h100["common_concurrency"] != h200["common_concurrency"]
            or h100["prefix_check_id"] != h200["prefix_check_id"]):
        raise ValueError("hardware comparisons require a common load and prefix check")
    comparison = {}
    for name, gpu, result, performance, hourly in (
        ("h100", "H100!:4", h100, h100_performance, h100_hourly),
        ("h200", "H200:4", h200, h200_performance, h200_hourly),
    ):
        if result["stage"] != "interaction" or not result["passed"] or result["identity"]["gpu"] != gpu:
            raise ValueError(f"expected passing {name} interaction evidence")
        comparable_source(performance, result["identity"])
        finalist = performance["identity"]
        if (performance["stage"] != "performance" or not performance["passed"]
                or not performance["comparison"]["performance_gate"]
                or finalist["interaction_id"] != result["run_id"] or finalist["gpu"] != gpu
                or finalist["prefix_reuse"] != "trajectory"
                or finalist["concurrency"] != result["selected"]["concurrency"]):
            raise ValueError(f"{name} is missing matching throughput qualification")
        projection = result["projection"]
        hours = projection["projected_worker_hours"]
        # The nominal projection amortizes one startup. A multi-allocation
        # rollout adds one boot and a cold partial trajectory per restart.
        total_hours = hours + result["startup_s"] / 3600
        point = result["selected"]
        comparison[name] = dict(
            concurrency=point["concurrency"], common_concurrency=result["common_concurrency"],
            common_cold_prompts_per_hour=result["cold"]["verified_prompts_per_hour"],
            common_warm_prompts_per_hour=result["warm"]["verified_prompts_per_hour"],
            verified_prompts_per_hour=point["verified_prompts_per_hour"],
            minimum_sampled_free_gib=point["minimum_sampled_free_bytes"] / 2**30,
            projected_elapsed_days_100k=total_hours / 24, projected_compute_usd_100k=total_hours * hourly,
            projected_compute_usd_per_1000=total_hours * hourly / 100,
            startup_s=result["startup_s"], hourly_rate=hourly, projection=projection,
            throughput_qualification=performance["comparison"],
            common_turn_metrics=result["common_turn_metrics"],
        )
    return comparison


def check_prior(args, identity):
    if args.stage == "interaction":
        interaction_screen(args, identity)
        cohort = INPUTS / args.cohort_sha256 / "cohort.json"
        if not read_json(cohort).get("population"):
            raise ValueError("interaction requires the frozen top-100K population metadata")
        prefix = read_json(run_root(args, "prefix-check", args.prefix_check_id) / "qualified.json")
        comparable_source(prefix, identity)
        if (prefix["stage"] != "prefix-check" or prefix["passed"] is not True
                or prefix["identity"]["gpu"] != "H100!:4"):
            raise ValueError("interaction requires the independent H100 prefix check")
    if getattr(args, "interaction_id", None):
        evidence = read_json(run_root(args, "interaction", args.interaction_id) / "qualified.json")
        comparable_source(evidence, identity)
        if (not evidence["passed"] or evidence["identity"]["gpu"] != identity["gpu"]
                or evidence["selected"]["concurrency"] != identity["concurrency"]):
            raise ValueError("trajectory qualification must match the passing interaction finalist")
    if args.stage in ("performance", "full"):
        check_gate(run_root(args, "audit", args.audit_id), identity, "audit")
    if args.stage == "full":
        evidence = check_gate(run_root(args, "performance", args.performance_id), identity, "performance")
        if evidence["audit_id"] != args.audit_id:
            raise ValueError("performance qualification references a different audit")


def check_run(args, identity):
    check_prior(args, identity)
    root = run_root(args)
    if getattr(args, "resume", False):
        previous = read_json(root / "latest.json")
        if previous["identity"] != identity:
            raise ValueError("resume requires the same model, sources, inputs and hardware")
    elif root.exists():
        raise FileExistsError(f"capture run already exists: {root}; use a fresh run ID")


def check_outputs(ordinary, control, one, four):
    from training.data.compare_capture import compare

    def replies(trial):
        return [
            (r["trajectory"], r["turn"], r["usage"]["prompt_tokens"],
             r["usage"]["completion_tokens"], r["finish"])
            for r in trial["requests"]
        ]
    if (ordinary["completed"] != 32 or ordinary["measured"] != 32
            or ordinary["settings"]["quota"] != 0 or ordinary["settings"]["phase"] != "ordinary"
            or replies(ordinary) != replies(control)):
        raise ValueError("ordinary Native and capture control differ in request coverage, tokens or finish")
    def trial_settings(trial):
        return {key: v for key, v in trial["settings"].items() if key not in ("phase", "server_command")}
    if trial_settings(ordinary) != trial_settings(control):
        raise ValueError("ordinary Native and capture control use different inputs or allocators")
    rates = [trial["prompts_per_second"] for trial in (ordinary, control, one, four)]
    if not all(math.isfinite(rate) and rate > 0 for rate in rates):
        raise ValueError("invalid trial throughput")
    result = compare(control, one, four)
    ratio = one["prompts_per_second"] / ordinary["prompts_per_second"]
    return dict(
        result, ordinary_prompts_per_second=ordinary["prompts_per_second"],
        one_position_vs_ordinary=ratio,
        performance_gate=result["performance_gate"] and ratio >= 0.85,
    )


def audit_archive(args, identity, volume):
    import torch
    from training.data.capture_archive import Archive, LAYERS
    from training.data.capture_replay import validate, v4_reference

    torch.set_num_threads(1)
    root = run_root(args)
    run = read_json(root / "latest.json")
    if run["status"] != "complete" or run["identity"] != identity:
        raise ValueError("audit replay needs a completed GPU run with matching identity")
    attempt = run["attempt"]
    summary = read_json(root / attempt / "audit.json")
    if summary["completed"] != 2 or summary["measured"] != 2:
        raise ValueError("expected two complete fresh audit prompts")
    reference = v4_reference(REPO / ORACLE) if args.model == "dsv4" else None
    with tempfile.TemporaryDirectory(prefix="capture-audit-") as tmp:
        restored = Path(tmp)
        records, _ = PublishedArchives(root / "audit", volume.commit).recover(restored)
        if records.keys() != {r["rid"] for r in summary["requests"]}:
            raise ValueError("durable audit archive and summary contain different prompts")
        for rid, prompt in records.items():
            with Archive(restored, prompt["trajectory"]) as archive:
                slots = archive.read(rid)
            if len(slots) != 1 or tuple(next(iter(slots.values()))) != LAYERS[args.model]:
                raise ValueError(f"incomplete archived layers for {rid}")
            for state in next(iter(slots.values())).values():
                if args.model == "glm53" and "native" not in state:
                    raise ValueError(f"missing Native FP8 row audit for {rid}")
                errors = validate(state, args.model, reference)
                if set(errors) != {192, 256} or not all(map(math.isfinite, errors.values())):
                    raise ValueError(f"missing finite retained feature comparisons for {rid}")
    evidence = dict(stage="audit", passed=True, identity=identity, attempt=attempt)
    write_json(root / "qualified.json", evidence)
    volume.commit()
    return evidence


def run_trial(args, parquet, cohort, boot, output, quota, publisher, archive, deadline, groups, concurrency,
              *, prefix_reuse=None, fixed_continuation=False, flush_before_turn=None, seed_prefix_tokens=None,
              pilot=None):
    from training.data.run_capture import run

    boot_record = read_json(boot / "boot.json")
    trial = SimpleNamespace(
        family=args.model, model=args.model, model_revision=boot_record["model_revision"],
        server_source=boot_record["pins"]["sglang"], endpoint=f"http://127.0.0.1:{PORT}",
        stage=args.stage, positions=quota, cohort=cohort, parquet=parquet, archive=archive,
        scratch=boot, summary=output, reference=REPO / ORACLE, concurrency=concurrency,
        timeout=600, drain_timeout=120,
        prefix_reuse=args.prefix_reuse if prefix_reuse is None else prefix_reuse,
        fixed_continuation=fixed_continuation, flush_before_turn=flush_before_turn,
        seed_prefix_tokens=seed_prefix_tokens,
    )
    if not run(trial, publish=None if publisher is None else publisher.publish,
               deadline=deadline, groups=groups, pilot=pilot):
        if args.stage not in ("screen", "interaction", "native-pilot"):
            raise RuntimeError(f"incomplete {output.stem}; inspect {output.name}")
    return read_json(output)


def gpu_worker(args, identity, results, locks):
    import modal

    started = time.monotonic()
    deadline = started + args.timeout_minutes * 60 - 60
    if args.stage == "native-pilot":
        deadline = min(deadline, started + args.worker_deadline - time.time() - 25)
    root = run_root(args)
    lock_key = str(root.relative_to(RESULTS))
    attempt_name = f"attempt-{uuid4().hex}"
    call_id = modal.current_function_call_id()
    lock = dict(attempt=attempt_name, call_id=call_id, expires_unix=time.time() + args.timeout_minutes * 60)
    if not locks.put(lock_key, lock, skip_if_exists=True):
        raise RuntimeError(f"another worker owns {lock_key}; check the active Modal run")
    try:
        results.reload()
        return run_gpu(args, identity, root, attempt_name, call_id, started, deadline, results)
    finally:
        locks.pop(lock_key, None)


def capture_profiles(args, identity):
    concurrency = args.concurrency
    if args.stage == "screen":
        return [("screen", concurrency, [(f"c{c}", c, 1, {}) for c in args.ladder])]
    if args.stage == "prefix-check":
        if args.match_prefill_boundary is not None:
            return [("prefix-check", 2, [
                ("boundary-cold", 2, 1, dict(prefix_reuse="off", fixed_continuation=True)),
                ("boundary-warm", 2, 1, dict(fixed_continuation=True,
                                             seed_prefix_tokens=args.match_prefill_boundary)),
            ])]
        return [("prefix-check", 2, [
            ("cold", 2, 1, dict(prefix_reuse="off", fixed_continuation=True)),
            ("cold-repeat", 2, 1, dict(prefix_reuse="off", fixed_continuation=True)),
            ("warm", 2, 1, dict(fixed_continuation=True)),
            ("eviction", 2, 1, dict(fixed_continuation=True, flush_before_turn=2)),
            ("natural", 2, 1, {}),
        ])]
    if args.stage == "interaction":
        common = args.common_concurrency
        profiles = [("interaction-common", common, [
            (f"cold-c{common}", common, 1, dict(prefix_reuse="off")),
            (f"warm-c{common}", common, 1, {}),
        ])]
        screened = interaction_screen(args, identity)
        best = screened[0]
        if best != common:
            fallbacks = sorted((c for c in screened if common < c < best), reverse=True)
            profiles.extend((f"interaction-c{c}", c, [(f"warm-c{c}", c, 1, {})])
                            for c in [best, *fallbacks])
        return profiles
    if args.stage == "performance":
        return [
            ("ordinary", concurrency, [("ordinary", concurrency, 0, {})]),
            ("capture", concurrency, [(f"performance-{q}", concurrency, q, {}) for q in (0, 1, 4)]),
        ]
    ceiling = 2 if args.stage == "audit" else concurrency
    return [(args.stage, ceiling, [(args.stage, ceiling, 1, {})])]


def run_gpu(args, identity, root, attempt_name, call_id, started, deadline, results):
    check_run(args, identity)
    if args.stage == "full" and args.resume:
        previous = read_json(root / "latest.json")
    else:
        previous = None
    attempt = root / attempt_name
    checkpoint = MODELS / model_profile(args.model, "v0.5.22").directory
    parquet = INPUTS / DATASET_SHA256 / "trajectories.parquet"
    cohort = INPUTS / args.cohort_sha256 / "cohort.json"
    groups, replacements = (
        paired_groups(read_json(cohort), args.replace_trajectory) if args.stage == "full" else (None, {})
    )
    if args.stage == "screen":
        groups = engineering_groups(read_json(cohort), 1, 64)
    if args.stage in ("prefix-check", "interaction"):
        manifest = read_json(cohort)
        if args.stage == "interaction" and not manifest.get("population"):
            raise ValueError("interaction requires the frozen top-100K population metadata")
        groups = engineering_groups(manifest, 4, 32)
        if args.stage == "prefix-check":
            groups = [groups[len(groups) // 2]]
            if args.match_prefill_boundary is not None:
                groups = [groups[0][:2]]
    record = dict(
        identity=identity, attempt=attempt_name, stage=args.stage, replacements=replacements,
        status="running", started_ns=time.time_ns(), timeout_s=args.timeout_minutes * 60,
        call_id=call_id, audit_id=getattr(args, "audit_id", None),
        performance_id=getattr(args, "performance_id", None),
    )
    if previous and not previous["replacements"].items() <= replacements.items():
        raise ValueError("resume must preserve prior paired replacement choices")
    if args.stage == "full":
        peer_model = "glm53" if args.model == "dsv4" else "dsv4"
        peer_path = RESULTS / peer_model / "full" / args.run_id / "latest.json"
        if peer_path.is_file():
            peer = read_json(peer_path)
            if (peer["identity"]["cohort"] != identity["cohort"]
                    or any(replacements.get(k, v) != v for k, v in peer["replacements"].items())
                    or any(k not in replacements and v in replacements.values()
                           for k, v in peer["replacements"].items())):
                raise ValueError("paired model has a different cohort or conflicting reserve assignments")
    if args.stage == "interaction":
        record.update(screen_id=args.screen_id, prefix_check_id=args.prefix_check_id)
    if args.stage == "native-pilot":
        record.update(timeout_s=args.pilot_worker_seconds, prior_pilot_spend=args.pilot_prior_spend,
                      worker_deadline=args.worker_deadline, admission_deadline=args.admission_deadline)
    if previous is None:
        root.mkdir(parents=True, exist_ok=False)
    attempt.mkdir()
    write_json(root / "latest.json", record)
    results.commit()
    try:
        with tempfile.TemporaryDirectory(prefix="remnant-capture-") as tmp:
            scratch = Path(tmp)
            comparison = None
            summaries = {}
            for mode, concurrency, points in capture_profiles(args, identity):
                decision = None
                boot = scratch / (mode + "-ranks")
                env = {**os.environ, "PORT": str(PORT)}
                flags = {"ordinary": ["--ordinary"], "audit": ["--audit"]}.get(mode, [])
                if args.stage in ("screen", "interaction"):
                    flags.append("--measure-capture")
                if args.stage in ("prefix-check", "native-pilot"):
                    flags.append("--all-ranks")
                if args.stage == "native-pilot":
                    flags.extend(["--prefix-reuse", "native"])
                if args.prefix_reuse == "trajectory" or args.stage == "prefix-check":
                    flags.extend(["--prefix-reuse", "trajectory"])
                command = [
                    "bash", str(REPO / "scripts/local/capture-latent.sh"), "native-server",
                    "--family", args.model, "--checkpoint", str(checkpoint), "--scratch", str(boot),
                    "--port", str(PORT), "--concurrency", str(concurrency), "--gpu", args.gpu,
                    "--context", str(CONTEXT), "--memory-fraction", str(identity["memory_fraction"]), *flags,
                ]
                launch = time.monotonic()
                log = scratch / f"{mode}-server.log"
                try:
                    with running_server(
                        env, log, min(deadline, launch + 900), repo=REPO, command=command,
                    ):
                        if not (boot / "boot.json").is_file():
                            raise RuntimeError(f"server {mode} became healthy without a capture boot record")
                        shutil.copyfile(boot / "boot.json", attempt / f"{mode}-boot.json")
                        shutil.copyfile(log, attempt / log.name)
                        results.commit()
                        devices = read_json(boot / "boot.json")["devices"]
                        expected_gpu = identity["gpu"].split(":")[0].rstrip("!")
                        if len(devices) != 4 or any(expected_gpu not in gpu["name"] for gpu in devices):
                            raise ValueError(f"allocated GPU type differs from run identity: {devices}")
                        record[f"{mode}_startup_s"] = time.monotonic() - launch
                        for name, client_concurrency, quota, options in points:
                            publisher = PublishedArchives(root / name, results.commit) if quota else None
                            archive = scratch / name
                            if publisher is not None and previous is not None:
                                _, active = publisher.recover(archive)
                                publisher.prune_unreferenced(active)
                            trial_groups = groups
                            if name == "cold-repeat":
                                trial_groups = [groups[0][:1]]
                            if name == "boundary-cold":
                                trial_groups = [groups[0][1:]]
                            log_offset = log.stat().st_size if name.startswith("boundary-") else None
                            if args.stage == "native-pilot":
                                options = dict(options, pilot=pilot_callbacks(
                                    attempt, read_json(cohort), results.commit,
                                    time.monotonic() + args.admission_deadline - time.time(),
                                ))
                            summary = summaries[name] = run_trial(
                                args, parquet, cohort, boot, attempt / f"{name}.json",
                                quota, publisher, archive, deadline, trial_groups, client_concurrency, **options,
                            )
                            if log_offset is not None:
                                summary["prefill_batches"] = prefill_batches(log, log_offset)
                                write_json(attempt / f"{name}.json", summary)
                            if name in ("cold-repeat", "warm", "eviction"):
                                check_fixed_pair(root, ("cold", summaries["cold"]["requests"]),
                                                 (name, summary["requests"]), first_only=name == "cold-repeat")
                            if args.stage in ("screen", "interaction"):
                                decision = screen_point(summary, client_concurrency, sum(map(len, groups)))
                                if decision["passed"]:
                                    try:
                                        verify_archives(publisher, summary)
                                    except (OSError, ValueError, RuntimeError) as error:
                                        decision.update(passed=False, archive_error=str(error))
                                decision.update(trial=name, server_concurrency=summary["server_concurrency"],
                                                prefix_reuse=summary["settings"]["prefix_reuse"],
                                                startup_s=record[f"{mode}_startup_s"])
                                record.setdefault("points", []).append(decision)
                                write_json(attempt / f"{mode}.json", record["points"])
                                results.commit()
                                if not decision["passed"]:
                                    break
                finally:
                    if log.is_file():
                        shutil.copyfile(log, attempt / log.name)
                    # Preserve raw audit evidence if the client rejected a prompt.
                    rank_pattern = "*/rank-*.*" if args.stage in ("audit", "prefix-check") else "*/rank-*.json"
                    for report in boot.glob(rank_pattern):
                        target = attempt / "rank-failures" / report.parent.name
                        target.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(report, target / report.name)
                if args.stage == "interaction" and decision is not None:
                    if (decision.get("measurement_error") or decision.get("archive_error")
                            or (mode == "interaction-common" and not decision["passed"])
                            or (mode != "interaction-common" and decision["passed"])):
                        break
            if args.stage == "prefix-check" and args.match_prefill_boundary is not None:
                record["matched_prefill_boundary"] = compare_prefill_boundary(
                    root, summaries, args.match_prefill_boundary,
                )
                write_json(attempt / "boundary-comparison.json", record["matched_prefill_boundary"])
            elif args.stage == "prefix-check":
                check_prefix_replay(summaries)
                write_json(root / "qualified.json", dict(
                    stage="prefix-check", passed=True, identity=identity, attempt=attempt_name,
                ))
            if args.stage == "interaction":
                qualify_interaction(root, attempt_name, identity, args, record, summaries)
            if args.stage == "performance":
                comparison = check_outputs(*(summaries[name] for name in (
                    "ordinary", "performance-0", "performance-1", "performance-4",
                )))
                write_json(attempt / "comparison.json", comparison)
                if not comparison["performance_gate"]:
                    raise RuntimeError("one-position capture failed the 85% throughput gate")
            if args.stage == "full":
                verify_full(root, summaries["full"], record)
                if peer_path.is_file():
                    peer = read_json(peer_path)
                    record["paired_complete"] = (
                        peer["status"] == "complete" and peer["replacements"] == replacements
                    )
                else:
                    record["paired_complete"] = False
            record["status"] = "complete"
            if args.stage == "native-pilot":
                summary = summaries["native-pilot"]
                saved, snapshots = verify_archives(
                    PublishedArchives(root / "native-pilot", results.commit), summary,
                )
                record.update(status=summary["pilot_status"], usable_prompts=summary["usable"],
                              completed_prompts=summary["completed"], zero_decode=summary["zero_decode"],
                              bytes=sum(p.stat().st_size for p in snapshots),
                              completed_ids=sorted(saved))
                finalize_pilot_ledger(attempt / "ledger.json", saved)
                record["peak_used_gib"] = read_json(attempt / "ledger.json")["peak_used_gib"]
            if comparison:
                write_json(root / "qualified.json", dict(
                    stage="performance", passed=True, identity=identity, audit_id=args.audit_id,
                    attempt=attempt_name, comparison=comparison,
                ))
    except BaseException as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        full_summary = attempt / "full.json"
        if args.stage == "full" and full_summary.is_file():
            summary = read_json(full_summary)
            record.update(usable_prompts=summary["completed"],
                          failed_prompts=summary["requested"] - summary["completed"])
        record["worker_wall_seconds"] = time.monotonic() - started
        record["worker_gpu_seconds"] = 4 * record["worker_wall_seconds"]
        write_json(attempt / "run.json", record)
        write_json(root / "latest.json", record)
        results.commit()
    return record


def verify_full(root, summary, record):
    publisher = PublishedArchives(root / "full", None)
    durable, snapshots = verify_archives(publisher, summary, allow_preserved=True)
    expected = {item["rid"]: item for item in summary["requests"]}
    if len(expected) != 500 or any(rid not in durable for rid in expected):
        raise ValueError("expected 500 verified durable captures in the selected cohort")
    # Expose only the selected paired cohort. Preserved captures from replaced
    # groups stay addressable for diagnosis and keep their original receipts.
    snapshots_by_trajectory = {p.name.split("-", 1)[0]: p for p in snapshots}
    selected = []
    selected_snapshots = set()
    for rid in expected:
        item = durable[rid]
        name = hashlib.sha256(item["trajectory"].encode()).hexdigest()
        snapshot = snapshots_by_trajectory[name]
        selected_snapshots.add(snapshot)
        selected.append(dict(item, archive=str(snapshot.relative_to(root))))
    write_json(root / "selected-prompts.json", selected)
    durable_bytes = sum(p.stat().st_size for p in selected_snapshots)
    fresh = summary["measured"]
    measured = summary["wall_seconds"]
    reuse = summary["settings"]["prefix_reuse"] == "trajectory"
    if reuse and fresh == 500:
        record["trajectory_projection_100k"] = project_capture(summary)
    gpu_days = summary["projected_100k_days_independent"]
    record.update(
        usable_prompts=len(expected), failed_prompts=summary["requested"] - summary["completed"],
        durable_bytes=durable_bytes, durable_mib_per_prompt=durable_bytes / len(expected) / 2**20,
        fresh_prompts=fresh, resumed_prompts=summary["completed"] - fresh,
        measured_gpu_seconds_per_prompt=summary["gpu_seconds_per_prompt"],
        measured_prompts_per_second=summary["prompts_per_second"],
        independent_100k_gpu_days=gpu_days * 4 if fresh == 500 and not reuse else None,
        independent_100k_tib=durable_bytes / len(expected) * 100_000 / 2**40,
        replay_seconds=measured, retries=0, by_group_size=summary["by_group_size"],
    )


def stage_inputs(args, inputs):
    from modal.exception import NotFoundError

    args.cohort_sha256 = digest(args.cohort)
    files = {f"/{args.cohort_sha256}/cohort.json": args.cohort}
    if args.parquet is not None:
        validate_inputs(args.parquet, args.cohort, args.cohort_sha256)
        files[f"/{DATASET_SHA256}/trajectories.parquet"] = args.parquet
    missing = []
    for remote, local in files.items():
        try:
            exists = bool(inputs.listdir(remote))
        except (FileNotFoundError, NotFoundError):
            exists = False
        if not exists:
            missing.append((remote, local))
    if missing:
        with inputs.batch_upload() as batch:
            for remote, local in missing:
                batch.put_file(local, remote)


def pilot_callbacks(attempt, manifest, commit, admission_deadline):
    path = attempt / "ledger.json"
    audit, rest = check_native_pilot(manifest)
    prompts = {
        "capture1-" + hashlib.sha256(f'{p["trajectory"]}:{p["turn"]}'.encode()).hexdigest()[:24]:
        dict(trajectory=p["trajectory"], turn=p["turn"], split=p["split"], status="unstarted")
        for group in audit + rest for p in group
    }
    ledger = dict(prompts=prompts, progress=[], peak_used_gib=[0.] * 4)
    lock = threading.Lock()
    write_json(path, ledger)
    commit()

    def free_gib():
        report = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free,memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=3,
        )
        pairs = [tuple(map(int, line.split(","))) for line in report.splitlines()]
        if len(pairs) != 4:
            raise RuntimeError("pilot GPU memory monitor expected exactly four GPUs")
        for i, (_, used) in enumerate(pairs):
            ledger["peak_used_gib"][i] = max(used / 1024, ledger["peak_used_gib"][i])
        return [free / 1024 for free, _ in pairs]

    def event(item):
        with lock:
            if "rid" in item:
                prompt = prompts[item["rid"]]
                if item["kind"] == "started" and prompt["status"] != "unstarted":
                    raise ValueError(f"duplicate pilot admission for {item['rid']}")
                prompt["status"] = item["kind"]
                if item["kind"] == "complete" and not item["saved_positions"]:
                    prompt["status"] = "zero_decode"
            else:
                ledger["progress"].append(item)
                print(json.dumps(item), flush=True)
            write_json(path, ledger)
            commit()

    return SimpleNamespace(admission_deadline=admission_deadline, event=event, free_gib=free_gib)


def finalize_pilot_ledger(path, saved):
    ledger = read_json(path)
    for rid, prompt in ledger["prompts"].items():
        if rid in saved:
            prompt["status"] = "zero_decode" if saved[rid].get("zero_decode") else "complete"
        elif prompt["status"] == "started":
            prompt["status"] = "interrupted"
    write_json(path, ledger)


def pilot_total_spend(metered, baseline, floor, prior_workspaces):
    if any(not amount.is_finite() or amount < 0 for amount in (
        metered, baseline, floor, prior_workspaces,
    )) or metered < baseline:
        raise ValueError("invalid pilot compute billing baseline or spend floor")
    return prior_workspaces + max(metered - baseline, floor)


def pilot_worker_seconds(rates, spent=Decimal(0)):
    if not spent.is_finite() or spent < 0:
        raise ValueError("prior pilot spend must be finite and nonnegative")
    gpu, cpu, memory = (Decimal(rates[k]) for k in (
        "gpu_hour_cost_h200", "cpu_hour_cost", "mem_gib_hour_cost",
    ))
    if any(not rate.is_finite() or rate <= 0 for rate in (gpu, cpu, memory)):
        raise ValueError("live H200, CPU and memory rates must be finite and positive")
    hourly = 4 * gpu + CPU_CORES * cpu + Decimal(MEMORY_MIB) / 1024 * memory
    seconds = min(PILOT_WALL, int((PILOT_CAP - spent - PILOT_PREP - PILOT_MARGIN) * 3600 / hourly))
    if seconds <= PILOT_DRAIN + 600:
        raise ValueError("budget cannot cover startup and drain with the quoted resources")
    return seconds, hourly


def pilot_account(profile):
    if os.environ.get("MODAL_PROFILE") != profile:
        raise ValueError(f"set MODAL_PROFILE={profile} for every pilot operation")
    if any(os.environ.get(name) for name in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "MODAL_FORCE_BUILD")):
        raise ValueError("direct token or force-build overrides are incompatible with the pilot")
    def query(*args):
        return json.loads(subprocess.check_output(["modal", *args, "--json"], timeout=30))
    apps = query("app", "list")
    if any(str(app.get("state", app.get("State", ""))).casefold() not in ("stopped", "disabled")
           for app in apps):
        raise ValueError("stop competing Modal apps on the pilot workspace before launching")
    bill = query("billing", "summary")
    return query("billing", "rates"), bill


def existing_pilot_image(image_id):
    # SDK Images cannot hydrate outside an app. This read-only lookup prevents
    # app setup from starting an unbudgeted image build or looking up another profile.
    from modal.client import _Client
    from modal_proto import api_pb2

    async def lookup():
        client = await _Client.from_env()
        return await client.stub.ImageFromId(api_pb2.ImageFromIdRequest(image_id=image_id))

    if asyncio.run(lookup()).image_id != image_id:
        raise ValueError("the requested prepared image was not resolved")


def run_capped_worker(worker, args, identity, results, locks):
    start_wall = time.time()
    args.worker_deadline = start_wall + args.pilot_worker_seconds
    args.admission_deadline = args.worker_deadline - PILOT_DRAIN
    call = worker.spawn(args, identity, results, locks)
    from modal.exception import ConnectionError as ModalConnectionError

    try:
        print(json.dumps(dict(call_id=call.object_id, budget_deadline=args.worker_deadline)), flush=True)
        # A read timeout or short transport outage does not justify cancelling
        # an active worker. Poll the same call and keep the absolute cutoff.
        while (remaining := args.worker_deadline - time.time()) > 0:
            try:
                return call.get(timeout=min(20, remaining))
            except (TimeoutError, ModalConnectionError):
                continue
        raise TimeoutError("pilot reached its absolute compute deadline")
    except BaseException:
        # The server-configured timeout also protects caller disconnects.
        call.cancel(terminate_containers=True)
        raise


def submit(args, context):
    import modal

    image_identity = build_context(context, modal.__version__)
    if args.stage == "native-pilot":
        rates, bill = pilot_account(args.profile)
        metered = Decimal(bill["metered_cost_breakdown"]["ephemeral_apps"])
        spent = pilot_total_spend(metered, args.compute_baseline_usd, args.spent_floor_usd,
                                  args.prior_workspaces_usd)
        args.pilot_worker_seconds, hourly = pilot_worker_seconds(rates, spent)
        args.pilot_prior_spend = str(spent)
        existing_pilot_image(args.cached_image_id)
        print(json.dumps(dict(worker_max_seconds=args.pilot_worker_seconds, hourly=str(hourly),
                              prior_pilot_spend=str(spent), workspace=args.profile)), flush=True)
        image = modal.Image.from_id(args.cached_image_id).add_local_dir(
            context / "source", "/opt/remnant-capture", copy=False,
        )
    else:
        image = modal.Image.from_dockerfile(
            context / "Dockerfile.capture", context_dir=context,
            build_args={"MODAL_VERSION": modal.__version__},
        )
    app = modal.App(f"remnant-capture-{args.model}-{args.stage}", include_source=False)
    checkpoint = modal.Volume.from_name(model_profile(args.model, "v0.5.22").volume)
    inputs = modal.Volume.from_name(INPUT_VOLUME, create_if_missing=args.stage in ("prepare", "native-pilot"), version=2)
    if args.stage in ("prepare", "native-pilot"):
        stage_inputs(args, inputs)
    mounts = {str(MODELS): checkpoint.read_only(), str(INPUTS): inputs.read_only()}
    writable_inputs = inputs if args.stage == "prepare" and args.download_parquet else None
    prepare_mounts = {**mounts, str(INPUTS): inputs} if writable_inputs is not None else mounts
    cpu_prepare = app.function(
        image=image, volumes=prepare_mounts, timeout=600, max_containers=1,
        cpu=(4, 4) if args.stage == "native-pilot" else 4,
        memory=(8192, 8192) if args.stage == "native-pilot" else 8192, retries=0,
    )(prepare_remote)

    if args.stage != "prepare":
        gpu_type = {"h100": "H100!:4", "h200": "H200:4"}[args.gpu]
        results = modal.Volume.from_name(RESULT_VOLUME, create_if_missing=True, version=2)
        locks = modal.Dict.from_name(RUN_LOCKS, create_if_missing=True).hydrate()
        gpu = app.function(
            image=image, volumes={**mounts, str(RESULTS): results}, gpu=gpu_type,
            cpu=(CPU_CORES, CPU_CORES) if args.stage == "native-pilot" else CPU_CORES,
            memory=(MEMORY_MIB, MEMORY_MIB) if args.stage == "native-pilot" else MEMORY_MIB,
            timeout=args.pilot_worker_seconds if args.stage == "native-pilot" else args.timeout_minutes * 60,
            max_containers=1, retries=0,
            **({"single_use_containers": True, "scaledown_window": 2}
               if args.stage == "native-pilot" else {}),
        )(gpu_worker)
        if args.stage == "audit":
            audit_cpu = app.function(
                image=image, volumes={str(RESULTS): results}, timeout=600, cpu=4, memory=8192, retries=0,
            )(audit_archive)
        check_cpu = app.function(
            image=image, volumes={str(RESULTS): results.read_only(), str(INPUTS): inputs.read_only()},
            timeout=60, cpu=1, memory=512, retries=0,
        )(check_run)

    with modal.enable_output(), app.run(detach=args.stage == "native-pilot"):
        model_details = cpu_prepare.remote(args, image_identity, writable_inputs)
        result = dict(
            model=args.model, model_details=model_details, image_id=image.object_id,
            image_source_manifest=image_identity, cohort=args.cohort_sha256,
        )
        if args.stage != "prepare":
            identity = dict(
                result, parquet=DATASET_SHA256, gpu=gpu_type, concurrency=args.concurrency,
                context=CONTEXT, memory_fraction=MEMORY_FRACTION[args.model],
                prefix_reuse=args.prefix_reuse,
                interaction_id=getattr(args, "interaction_id", None),
            )
            if getattr(args, "match_prefill_boundary", None) is not None:
                identity["match_prefill_boundary"] = args.match_prefill_boundary
            check_cpu.remote(args, identity)
            if args.stage == "native-pilot":
                result = run_capped_worker(gpu, args, identity, results, locks)
            else:
                result = gpu.remote(args, identity, results, locks)
            if args.stage == "audit":
                result["qualification"] = audit_cpu.remote(args, identity, results)
            result.update(volume=RESULT_VOLUME, path=str(run_root(args).relative_to(RESULTS)))
    print(json.dumps(result, indent=2), flush=True)


def main(argv=None):
    if (sys.argv[1:] if argv is None else argv) == ["--check-image"]:
        check_image()
        return
    args = parse_args(argv)
    if args.stage == "compare-hardware":
        h100, h200 = read_json(args.h100), read_json(args.h200)
        result = compare_hardware(
            h100, h200, read_json(args.h100_performance), read_json(args.h200_performance),
            args.h100_usd_per_hour, args.h200_usd_per_hour,
        )
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    from scripts.build_lock import acquire, release

    acquire(REPO)
    try:
        with tempfile.TemporaryDirectory(prefix="remnant-capture-image-") as tmp:
            submit(args, Path(tmp))
    finally:
        release(REPO)


if __name__ == "__main__":
    # Modal must be able to import functions under their package name.
    from scripts.modal.capture import main

    main()
