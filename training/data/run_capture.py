"""Run a qualified cohort against one Native SGLang boot.

Author: Winston Cai.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from uuid import uuid4

import requests
import torch

from .capture_archive import Archive, combine
from .capture_cohort import DATASET_REVISION, DATASET_SHA256
from .capture_replay import validate, v4_reference


def workload(manifest, stage):
    splits = manifest["splits"]
    split_by_turn = {
        (p["trajectory"], p["turn"]): split
        for split, selection in splits.items() for group in selection["main"] for p in group
    }
    if stage == "full":
        return [
            [dict(p, split=split) for p in group]
            for split, selection in splits.items() for group in selection["main"]
        ]
    groups = []
    for prompt in manifest[stage]:
        if groups and prompt["trajectory"] == groups[-1][0]["trajectory"]:
            groups[-1].append(prompt)
        else:
            groups.append([prompt])
    return [
        [dict(p, split=split_by_turn[(p["trajectory"], p["turn"])]) for p in group]
        for group in groups
    ]


def histories(source, groups):
    import pyarrow.parquet as pq

    required = {p["row"]: p for group in groups for p in group}
    parquet = pq.ParquetFile(source)
    selected = {}
    offset = 0
    for batch in parquet.iter_batches(
        batch_size=16, columns=["trajectory_id", "instance_id", "repo", "trajectory", "tools"]
    ):
        indices = [i for i in range(batch.num_rows) if offset + i in required]
        for index, row in zip(indices, batch.take(indices).to_pylist() if indices else [], strict=True):
            expected = required[offset + index]
            keys = {"trajectory": "trajectory_id", "issue": "instance_id", "repo": "repo"}
            if any(expected[label] != row[key] for label, key in keys.items()):
                raise ValueError("source trajectory identity changed")
            selected[offset + index] = row
        offset += batch.num_rows
        if len(selected) == len(required):
            break
    if selected.keys() != required.keys():
        raise ValueError("source corpus does not contain all selected histories")
    return selected


def literals(value):
    if isinstance(value, dict):
        return {key: literals(item) for key, item in value.items() if item is not None}
    if isinstance(value, list):
        return [literals(item) for item in value]
    return value


def body(history, prompt, rid, model):
    messages = []
    for record in history["trajectory"][:prompt["message"]]:
        item = literals(record)
        if item.get("tool_calls"):
            for call in item["tool_calls"]:
                call.setdefault("type", "function")
                arguments = call["function"].get("arguments", "{}")
                if not isinstance(arguments, str):
                    call["function"]["arguments"] = json.dumps(arguments)
        messages.append(item)
    return {
        "model": model, "rid": rid, "messages": messages,
        "tools": literals(history["tools"]), "temperature": 0.0, "seed": 42,
        "stream": True, "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"thinking": False, "enable_thinking": False},
    }


def tokenize(endpoint, payload, timeout):
    response = requests.post(endpoint + "/v1/tokenize", json=payload, timeout=(15, timeout))
    response.raise_for_status()
    return response.json()["tokens"]


def rendered_tokens(endpoint, request, timeout):
    fields = ("model", "messages", "tools", "chat_template_kwargs")
    return tokenize(endpoint, {name: request[name] for name in fields}, timeout)


def flush(endpoint, deadline):
    requests.post(endpoint + "/flush_cache", params={"timeout": 45},
                  timeout=(15, time_left(60, deadline))).raise_for_status()


def fixed_reply(endpoint, request, token, deadline, *, seed_prefix_tokens=None):
    tokens = rendered_tokens(endpoint, request, time_left(120, deadline))
    if seed_prefix_tokens is not None:
        if not 0 < seed_prefix_tokens < len(tokens):
            raise ValueError("seed prefix must end within the rendered first prompt")
        tokens = tokens[:seed_prefix_tokens]
    token_digest = hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()
    start = time.monotonic()
    response = requests.post(endpoint + "/generate", json={
        "input_ids": tokens, "rid": request["rid"], "cache_salt": request["cache_salt"],
        "sampling_params": {"max_new_tokens": 2, "temperature": 0, "ignore_eos": True,
                            "logit_bias": {str(token): 1e6}},
    }, timeout=(15, time_left(600, deadline)))
    response.raise_for_status()
    record = response.json()
    meta = record["meta_info"]
    if record["output_ids"] != [token, token] or meta["finish_reason"]["type"] != "length":
        raise ValueError("fixed-continuation probe did not execute the designated decode token")
    return dict(usage=dict(prompt_tokens=meta["prompt_tokens"], completion_tokens=2),
                finish="length", fixed_token_id=token, input_token_sha256=token_digest,
                elapsed_s=time.monotonic() - start,
                first_output_s=None)


def prefix_lengths(endpoint, groups, source, model, deadline=None):
    """Compare target-model rendered tokens without persisting conversation material."""
    lengths = {}
    for group in groups:
        if len(group) == 1:
            continue
        previous = []
        for prompt in group:
            rendered = body(source[prompt["row"]], prompt, "token-audit", model)
            tokens = rendered_tokens(endpoint, rendered, time_left(120, deadline))
            shared = next((i for i, (left, right) in enumerate(zip(previous, tokens))
                           if left != right), min(len(previous), len(tokens)))
            lengths[(prompt["trajectory"], prompt["turn"])] = (shared, len(tokens))
            previous = tokens
    return lengths


def generate(endpoint, request, timeout):
    usage = finish = None
    reply = hashlib.sha256()
    start = time.monotonic()
    first = None
    with requests.post(endpoint + "/v1/chat/completions", json=request,
                       stream=True, timeout=(15, timeout)) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if time.monotonic() - start > timeout:
                raise TimeoutError("natural completion exceeded the request budget")
            if not line.startswith(b"data: "):
                continue
            if line == b"data: [DONE]":
                break
            record = json.loads(line[6:])
            if "error" in record:
                raise RuntimeError(record["error"])
            usage = record.get("usage") or usage
            for choice in record.get("choices", []):
                delta = {key: value for key, value in choice["delta"].items() if value is not None}
                if any(delta.get(key) for key in ("content", "reasoning_content", "tool_calls")):
                    if first is None:
                        first = time.monotonic()
                    reply.update(json.dumps(delta, sort_keys=True).encode())
                finish = choice.get("finish_reason") or finish
    if not usage or finish not in ("stop", "tool_calls"):
        raise ValueError(f"generation did not finish naturally: {finish}, usage={usage}")
    end = time.monotonic()
    return dict(
        usage=usage, finish=finish, reply_sha256=reply.hexdigest(),
        elapsed_s=end - start, first_output_s=None if first is None else first - start,
    )


def collect(directory, timeout):
    expected = [directory / f"rank-{rank}.pt" for rank in range(4)]
    deadline = time.monotonic() + timeout
    while not all(path.is_file() for path in expected):
        diagnostics = list(directory.glob("rank-*.json"))
        if diagnostics:
            raise ValueError(f"no valid snapshot for {directory.name}: {diagnostics[0].read_text().strip()}")
        if time.monotonic() >= deadline:
            present = [p.name for p in expected if p.is_file()]
            raise TimeoutError(f"incomplete snapshot for {directory.name}: {present}")
        time.sleep(0.05)
    return [torch.load(p, mmap=True, map_location="cpu", weights_only=True) for p in expected]


def file_bytes(root):
    return sum(p.stat().st_size for p in root.glob("*.sqlite3"))


class CapturePublicationError(Exception):
    pass


def time_left(limit, deadline):
    if deadline is None:
        return limit
    remaining = min(limit, deadline - time.monotonic())
    if remaining <= 0:
        raise TimeoutError("capture job exhausted its time budget")
    return remaining


def run(args, *, publish=None, deadline=None, groups=None):
    manifest_bytes = args.cohort.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["dataset_revision"] != DATASET_REVISION:
        raise ValueError("wrong corpus revision in manifest")
    with args.parquet.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DATASET_SHA256:
            raise ValueError("wrong Parquet data")
    if groups is None:
        groups = workload(manifest, args.stage)
    source = histories(args.parquet, groups)
    boot = json.loads((args.scratch / "boot.json").read_text())
    if (boot["model_revision"] != args.model_revision
            or boot["pins"]["sglang"] != args.server_source
            or boot["family"] != args.family
            or (args.concurrency > boot["concurrency"] if args.stage in ("screen", "interaction")
                else args.concurrency != boot["concurrency"])
            or (bool(args.positions) and args.stage == "audit") != (boot["phase"] == "audit")):
        raise ValueError("client settings do not match the pinned server boot")
    if args.positions and boot["phase"] == "ordinary":
        raise ValueError("ordinary boot has the capture observer disabled")
    measured_device = boot.get("measure_capture", False)
    prefix_policy = getattr(args, "prefix_reuse", "off")
    paged = boot.get("prefix_reuse", "off") == "trajectory"
    if prefix_policy == "trajectory" and not paged:
        raise ValueError("trajectory reuse needs a server with raw prefix capture enabled")
    fixed = getattr(args, "fixed_continuation", False)
    seed_prefix_tokens = getattr(args, "seed_prefix_tokens", None)
    if seed_prefix_tokens is not None and (
        not fixed or prefix_policy != "trajectory" or any(len(group) < 2 for group in groups)
    ):
        raise ValueError("a truncated seed requires a multi-turn fixed replay with trajectory reuse")
    audit_rows = args.stage == "audit" or boot.get("all_ranks", False)
    numerical_check = args.stage in ("audit", "prefix-check")
    reference = v4_reference(args.reference) if args.family == "dsv4" and numerical_check else None
    args.archive.mkdir(parents=True, exist_ok=True)
    expected = {
        "model_family": args.family, "model_revision": args.model_revision,
        "server_source": args.server_source, "manifest": hashlib.sha256(manifest_bytes).hexdigest(),
        "quota": args.positions, "stage": args.stage, "concurrency": args.concurrency,
        "phase": boot["phase"], "prefix_reuse": prefix_policy,
        "seed_prefix_tokens": seed_prefix_tokens,
        "server_command": boot["command"],
        "flashmla_source": boot["pins"]["flashmla"],
        "devices": [{k: d[k] for k in ("name", "capacity_bytes")} for d in boot["devices"]],

    }
    if args.stage == "audit" and not args.positions:
        raise ValueError("audit must capture data")
    flush(args.endpoint, deadline)
    torch.set_num_threads(1)
    rendered_lengths = (
        prefix_lengths(args.endpoint, groups, source, args.model, deadline)
        if args.stage in ("performance", "prefix-check") else {}
    )
    if measured_device:
        for rank in range(4):
            (args.scratch / f"measurement-{rank}.json").unlink(missing_ok=True)
    fixed_token = None
    if fixed:
        fixed_ids = tokenize(args.endpoint, {"model": args.model, "prompt": " hello",
                                             "add_special_tokens": False}, time_left(30, deadline))
        if len(fixed_ids) != 1:
            raise ValueError("expected a single ordinary V4 continuation token")
        fixed_token = fixed_ids[0]
    before = file_bytes(args.archive)
    start = time.monotonic()
    publication_failed = Event()

    def group_capture(group):
        output = []
        namespace = uuid4().hex
        for index, prompt in enumerate(group):
            if publication_failed.is_set():
                return output
            if deadline is not None and time.monotonic() >= deadline:
                output.append(dict(prompt, status="failed", error="capture job deadline reached"))
                continue
            key = hashlib.sha256(f'{prompt["trajectory"]}:{prompt["turn"]}'.encode()).hexdigest()[:24]
            rid = f"capture{args.positions}-{key}" if args.positions else f"control-{key}"
            item = dict(prompt, rid=rid, group_size=len(group), group_turn_index=index)
            if args.positions:
                with Archive(args.archive, prompt["trajectory"], writable=True) as archive:
                    previous = archive.receipt(rid, expected)
                    if previous is not None:
                        archive.read(rid)
                        output.append(dict(previous, resumed=True))
                        continue
            try:
                if index == getattr(args, "flush_before_turn", None):
                    marker = args.scratch / "probe-eviction"
                    marker.touch(exist_ok=False)
                    try:
                        flush(args.endpoint, deadline)
                    finally:
                        marker.unlink()
                turn_started = time.monotonic()
                request_id = f"{rid}-{uuid4().hex}"
                request = body(source[prompt["row"]], prompt, request_id, args.model)
                if paged:
                    salt = namespace if prefix_policy == "trajectory" else uuid4().hex
                    keep = prefix_policy == "trajectory" and index + 1 < len(group)
                    marker = "more" if keep else "last"
                    request_id += f"-{salt}-{marker}" + ("-fixed" if fixed else "")
                    request.update(rid=request_id, cache_salt=salt)
                seed = seed_prefix_tokens if index == 0 else None
                if fixed:
                    item.update(fixed_reply(args.endpoint, request, fixed_token, deadline, seed_prefix_tokens=seed))
                else:
                    item.update(generate(args.endpoint, request, time_left(args.timeout, deadline)))
                item["cached_tokens"] = (item["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
                item["capture_request_id"] = request_id
                tokens = rendered_lengths.get((prompt["trajectory"], prompt["turn"]))
                if tokens is not None:
                    item["shared_prefix_tokens"], item["rendered_prompt_tokens"] = tokens
                    expected_prompt_tokens = tokens[1] if seed is None else seed
                    if expected_prompt_tokens != item["usage"]["prompt_tokens"]:
                        raise ValueError("rendered token audit disagrees with generation usage")
                item.update(expected)
                if args.positions:
                    shards = collect(args.scratch / request_id, time_left(args.drain_timeout, deadline))
                    slots = combine(shards, args.family, audit_rows)
                    if paged:
                        counts = shards[0]["prefix_counts"]
                        if not counts or any(shard["prefix_counts"] != counts for shard in shards):
                            raise ValueError("capture ranks disagree on actual reused and executed tokens")
                        if counts["prefilled_tokens"] + counts["cached_tokens"] < item["usage"]["prompt_tokens"]:
                            raise ValueError("capture token counts do not cover the prompt")
                        if prefix_policy == "off" and counts["cached_tokens"]:
                            raise ValueError("cold trajectory unexpectedly reused a prefix")
                        item.update(counts)
                    expected_positions = min(args.positions, item["usage"]["completion_tokens"] - 1)
                    if not 1 <= len(slots) <= args.positions or len(slots) < expected_positions:
                        raise ValueError("incomplete capture quota for a natural reply")
                    item["saved_positions"] = len(slots)
                    item.update(
                        copied_bytes=sum(p["copied_bytes"] for p in shards),
                        queue_s_max=max(p["queue_seconds"] for p in shards),
                        copy_s_max=max(p["copy_wall_seconds"] for p in shards),
                        transient_bytes=sum(p.stat().st_size for p in (args.scratch / request_id).glob("rank-*.pt")),
                    )
                    if numerical_check:
                        item["replay_errors"] = [
                            validate(state, args.family, reference)
                            for layers in slots.values() for state in layers.values()
                        ]
                    item["status"] = "complete"
                    publication_started = time.monotonic()
                    with Archive(args.archive, prompt["trajectory"], writable=True) as archive:
                        old_size = archive.path.stat().st_size
                        archive.publish(rid, slots, item, verify=numerical_check)
                    # A failed durable write must stop the run. Continuing could
                    # conceal a published prompt or race a later snapshot.
                    if publish is not None:
                        try:
                            if publication_failed.is_set():
                                return output
                            publish(archive.path, item)
                        except Exception as error:
                            publication_failed.set()
                            raise CapturePublicationError(f"cannot publish {rid}") from error
                    item["archive_growth_bytes"] = archive.path.stat().st_size - old_size
                    item["publication_seconds"] = time.monotonic() - publication_started
                    for rank in range(4):
                        (args.scratch / request_id / f"rank-{rank}.pt").unlink()
                    (args.scratch / request_id).rmdir()
                item["status"] = "complete"
                item["turn_wall_seconds"] = time.monotonic() - turn_started
            except (ValueError, TimeoutError, requests.RequestException, RuntimeError) as error:
                item.update(status="failed", error=str(error)[:2000])
                if paged or args.stage == "screen":
                    publication_failed.set()
            output.append(item)
        return output

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        records = [r for group in pool.map(group_capture, groups) for r in group]
    elapsed = time.monotonic() - start
    device_measurements = []
    measurement_error = None
    if measured_device:
        try:
            flush(args.endpoint, deadline)
            for rank in range(4):
                path = args.scratch / f"measurement-{rank}.json"
                device_measurements.append(json.loads(path.read_text()))
        except (OSError, TimeoutError, ValueError, requests.RequestException) as error:
            measurement_error = str(error)[:2000]
    eviction = []
    if getattr(args, "flush_before_turn", None) is not None and not publication_failed.is_set():
        eviction = [json.loads((args.scratch / f"eviction-{rank}.json").read_text()) for rank in range(4)]
    completed = [r for r in records if r.get("status") == "complete" or r.get("resumed")]
    measured = [r for r in completed if not r.get("resumed")]
    summary = dict(
        settings=expected, wall_seconds=elapsed, requested=sum(map(len, groups)), completed=len(completed),
        device_measurements=device_measurements, measurement_error=measurement_error, eviction=eviction,
        server_concurrency=boot["concurrency"],
        measured=len(measured), prompts_per_second=len(measured) / elapsed,
        gpu_seconds_per_prompt=None if not measured else 4 * elapsed / len(measured),
        durable_bytes=file_bytes(args.archive) - before, requests=records,
        copied_bytes=sum(r.get("copied_bytes", 0) for r in measured),
        population=manifest.get("population"),
        durable_mib_per_measured_prompt=None if not measured else (file_bytes(args.archive) - before) / len(measured) / 2**20,
        projected_100k_days_independent=None if not measured or prefix_policy != "off" else elapsed / len(measured) * 100_000 / 86400,
        projected_100k_tib_independent=None if not measured or prefix_policy != "off" else (file_bytes(args.archive) - before) / len(measured) * 100_000 / 2**40,
        transient_bytes_written=sum(r.get("transient_bytes", 0) for r in measured),
        by_turn={
            ("first" if first else "later"): {
                "requests": len(selected),
                "elapsed_request_seconds": sum(r["turn_wall_seconds"] for r in selected),
                "prefilled_tokens": sum(r.get("prefilled_tokens", r["usage"]["prompt_tokens"] - r["cached_tokens"])
                                        for r in selected),
                "cached_tokens": sum(r["cached_tokens"] for r in selected),
                "completion_tokens": sum(r["usage"]["completion_tokens"] for r in selected),
                "archive_growth_bytes": sum(r.get("archive_growth_bytes", 0) for r in selected),
                "publication_seconds": sum(r.get("publication_seconds", 0) for r in selected),
            }
            for first in (True, False)
            for selected in [[r for r in measured if (r["group_turn_index"] == 0) == first]]
        },
        by_group_size={
            str(size): {
                "requests": sum(r["group_size"] == size for r in measured),
                "prompt_tokens": sum(r["usage"]["prompt_tokens"] for r in measured if r["group_size"] == size),
                "completion_tokens": sum(r["usage"]["completion_tokens"] for r in measured if r["group_size"] == size),
                "elapsed_request_seconds": sum(r["elapsed_s"] for r in measured if r["group_size"] == size),
                "archive_growth_bytes": sum(r.get("archive_growth_bytes", 0) for r in measured if r["group_size"] == size),
            }
            for size in (1, 4)
        },

    )
    with args.summary.open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({key: val for key, val in summary.items() if key != "requests"}), flush=True)
    if len(completed) != summary["requested"] or measurement_error:
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("dsv4", "glm53"), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--server-source", required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:30312")
    parser.add_argument("--stage", choices=("audit", "performance", "full"), required=True)
    parser.add_argument("--positions", choices=(0, 1, 4), type=int, required=True)
    for name in ("parquet", "cohort", "archive", "scratch", "summary", "reference"):
        parser.add_argument(f"--{name}", type=Path, required=name != "reference")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--drain-timeout", type=int, default=120)
    args = parser.parse_args()
    if args.concurrency < 1 or args.timeout < 1 or args.drain_timeout < 1:
        parser.error("concurrency and timeouts must be positive")
    if args.summary.exists():
        parser.error("use a fresh summary path")
    if args.family == "dsv4" and args.stage == "audit" and args.reference is None:
        parser.error("V4 audit requires --reference pointing to the maintained calibrate.py")
    args.archive = args.archive.resolve()
    if not run(args):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
