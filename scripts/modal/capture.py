"""Collect and qualify Native latent captures on Modal.

Author: Winston Cai.
"""

from __future__ import annotations

import argparse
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
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from scripts.model_profiles import check_model_cache, model_profile
from scripts.modal.serving_runtime import running_server
from training.data.capture_cohort import DATASET_REVISION, DATASET_SHA256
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


def screen_point(summary, concurrency):
    ranks = summary["device_measurements"]
    if len(ranks) != 4 or any(r["rank"] != i for i, r in enumerate(ranks)):
        raise ValueError("missing one or more TP ranks from capture screen")
    peak = min(r["peak_active_requests"] for r in ranks)
    headroom = min(r["minimum_sampled_free_bytes"] for r in ranks)
    completed = summary["completed"] == summary["requested"] == summary["measured"]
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
    for stage in ("prepare", "audit", "performance", "full", "screen"):
        cmd = stages.add_parser(stage, allow_abbrev=False)
        cmd.add_argument("--model", choices=GPUS, default="dsv4")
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
    if args.stage != "prepare":
        if not 1 <= args.concurrency <= 32:
            parser.error("--concurrency must be between 1 and 32")
        if args.model == "glm53" and (args.gpu or args.concurrency != CONCURRENCY or args.stage == "screen"):
            parser.error("custom hardware and concurrency are qualified separately for V4")
        args.gpu = args.gpu or ("h100" if args.model == "dsv4" else "h200")
        if args.stage == "screen":
            args.ladder = args.ladder or ((4, 8) if args.gpu == "h100" else (8, 16, 24, 32))
            args.concurrency = args.ladder[-1]
        maximum = 30 if args.stage == "audit" else 24 * 60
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
    if args.stage == "full":
        paired_groups(manifest, args.replace_trajectory)
    return checkpoint


def check_gate(root, identity, stage):
    evidence = read_json(root / "qualified.json")
    if evidence["stage"] != stage or evidence["identity"] != identity or evidence["passed"] is not True:
        raise ValueError(f"missing passing {stage} evidence for current settings: {root}")
    return evidence


def check_prior(args, identity):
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


def run_trial(args, parquet, cohort, boot, output, quota, publisher, archive, deadline, groups, concurrency):
    from training.data.run_capture import run

    boot_record = read_json(boot / "boot.json")
    trial = SimpleNamespace(
        family=args.model, model=args.model, model_revision=boot_record["model_revision"],
        server_source=boot_record["pins"]["sglang"], endpoint=f"http://127.0.0.1:{PORT}",
        stage=args.stage, positions=quota, cohort=cohort, parquet=parquet, archive=archive,
        scratch=boot, summary=output, reference=REPO / ORACLE, concurrency=concurrency,
        timeout=600, drain_timeout=120,
    )
    if not run(trial, publish=None if publisher is None else publisher.publish,
               deadline=deadline, groups=groups):
        if args.stage != "screen":
            raise RuntimeError(f"incomplete {output.stem}; inspect {output.name}")
    return read_json(output)


def gpu_worker(args, identity, results, locks):
    import modal

    started = time.monotonic()
    deadline = started + args.timeout_minutes * 60 - 60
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
    if previous is None:
        root.mkdir(parents=True, exist_ok=False)
    attempt.mkdir()
    write_json(root / "latest.json", record)
    results.commit()
    try:
        with tempfile.TemporaryDirectory(prefix="remnant-capture-") as tmp:
            scratch = Path(tmp)
            comparison = None
            profiles = (("ordinary", (0,)), ("capture", (0, 1, 4))) if args.stage == "performance" else (
                (args.stage, (1,)),
            )
            summaries = {}
            for mode, quotas in profiles:
                boot = scratch / (mode + "-ranks")
                env = {**os.environ, "PORT": str(PORT)}
                flags = {"ordinary": ["--ordinary"], "audit": ["--audit"]}.get(mode, [])
                concurrency = 2 if mode == "audit" else args.concurrency
                if args.stage == "screen":
                    flags.append("--measure-capture")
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
                        points = [(point, 1) for point in args.ladder] if mode == "screen" else [
                            (concurrency, quota) for quota in quotas
                        ]
                        for client_concurrency, quota in points:
                            if mode == "screen":
                                name = f"c{client_concurrency}"
                            elif args.stage == "performance" and mode != "ordinary":
                                name = f"performance-{quota}"
                            else:
                                name = mode
                            publisher = PublishedArchives(root / name, results.commit) if quota else None
                            archive = scratch / name
                            if publisher is not None and previous is not None:
                                _, active = publisher.recover(archive)
                                publisher.prune_unreferenced(active)
                            summary = summaries[name] = run_trial(
                                args, parquet, cohort, boot, attempt / f"{name}.json",
                                quota, publisher, archive, deadline, groups, client_concurrency,
                            )
                            if mode == "screen":
                                decision = screen_point(summary, client_concurrency)
                                record.setdefault("points", []).append(decision)
                                write_json(attempt / "screen.json", record["points"])
                                results.commit()
                                if not decision["passed"]:
                                    break
                finally:
                    if log.is_file():
                        shutil.copyfile(log, attempt / log.name)
                    # Preserve raw audit evidence if the client rejected a prompt.
                    rank_pattern = "*/rank-*.*" if args.stage == "audit" else "*/rank-*.json"
                    for report in boot.glob(rank_pattern):
                        target = attempt / "rank-failures" / report.parent.name
                        target.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(report, target / report.name)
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
    durable, snapshots = PublishedArchives(root / "full", None).recover()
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
    gpu_days = summary["projected_100k_days_independent"]
    record.update(
        usable_prompts=len(expected), failed_prompts=summary["requested"] - summary["completed"],
        durable_bytes=durable_bytes, durable_mib_per_prompt=durable_bytes / len(expected) / 2**20,
        fresh_prompts=fresh, resumed_prompts=summary["completed"] - fresh,
        measured_gpu_seconds_per_prompt=summary["gpu_seconds_per_prompt"],
        measured_prompts_per_second=summary["prompts_per_second"],
        independent_100k_gpu_days=gpu_days * 4 if fresh == 500 else None,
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


def submit(args, context):
    import modal

    image_identity = build_context(context, modal.__version__)
    image = modal.Image.from_dockerfile(
        context / "Dockerfile.capture", context_dir=context,
        build_args={"MODAL_VERSION": modal.__version__},
    )
    app = modal.App(f"remnant-capture-{args.model}-{args.stage}", include_source=False)
    checkpoint = modal.Volume.from_name(model_profile(args.model, "v0.5.22").volume)
    inputs = modal.Volume.from_name(INPUT_VOLUME, create_if_missing=args.stage == "prepare", version=2)
    if args.stage == "prepare":
        stage_inputs(args, inputs)
    mounts = {str(MODELS): checkpoint.read_only(), str(INPUTS): inputs.read_only()}
    writable_inputs = inputs if args.stage == "prepare" and args.download_parquet else None
    prepare_mounts = {**mounts, str(INPUTS): inputs} if writable_inputs is not None else mounts
    cpu_prepare = app.function(
        image=image, volumes=prepare_mounts, timeout=600, cpu=4, memory=8192, retries=0,
    )(prepare_remote)

    if args.stage != "prepare":
        gpu_type = {"h100": "H100!:4", "h200": "H200:4"}[args.gpu]
        results = modal.Volume.from_name(RESULT_VOLUME, create_if_missing=True, version=2)
        locks = modal.Dict.from_name(RUN_LOCKS, create_if_missing=True).hydrate()
        gpu = app.function(
            image=image, volumes={**mounts, str(RESULTS): results}, gpu=gpu_type,
            cpu=CPU_CORES, memory=MEMORY_MIB,
            timeout=args.timeout_minutes * 60, max_containers=1, retries=0,
        )(gpu_worker)
        if args.stage == "audit":
            audit_cpu = app.function(
                image=image, volumes={str(RESULTS): results}, timeout=600, cpu=4, memory=8192, retries=0,
            )(audit_archive)
        check_cpu = app.function(
            image=image, volumes={str(RESULTS): results.read_only()},
            timeout=60, cpu=1, memory=512, retries=0,
        )(check_run)

    with modal.enable_output(), app.run():
        model_details = cpu_prepare.remote(args, image_identity, writable_inputs)
        result = dict(
            model=args.model, model_details=model_details, image_id=image.object_id,
            image_source_manifest=image_identity, cohort=args.cohort_sha256,
        )
        if args.stage != "prepare":
            identity = dict(
                result, parquet=DATASET_SHA256, gpu=gpu_type, concurrency=args.concurrency,
                context=CONTEXT, memory_fraction=MEMORY_FRACTION[args.model],
            )
            check_cpu.remote(args, identity)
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
