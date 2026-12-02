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
        groups = [g for selection in splits.values() for g in selection["main"]]
    else:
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


def prefix_lengths(endpoint, groups, source, model):
    """Compare target-model rendered tokens without persisting conversation material."""
    lengths = {}
    for group in groups:
        if len(group) == 1:
            continue
        previous = []
        for prompt in group:
            rendered = body(source[prompt["row"]], prompt, "token-audit", model)
            request = {name: rendered[name] for name in
                       ("model", "messages", "tools", "chat_template_kwargs")}
            response = requests.post(endpoint + "/v1/tokenize", json=request, timeout=(15, 120))
            response.raise_for_status()
            tokens = response.json()["tokens"]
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


def run(args):
    manifest_bytes = args.cohort.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["dataset_revision"] != DATASET_REVISION:
        raise ValueError("wrong corpus revision in manifest")
    with args.parquet.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DATASET_SHA256:
            raise ValueError("wrong Parquet data")
    groups = workload(manifest, args.stage)
    source = histories(args.parquet, groups)
    boot = json.loads((args.scratch / "boot.json").read_text())
    if (boot["model_revision"] != args.model_revision
            or boot["pins"]["sglang"] != args.server_source
            or boot["family"] != args.family
            or boot["concurrency"] != args.concurrency
            or (bool(args.positions) and args.stage == "audit") != (boot["phase"] == "audit")):
        raise ValueError("client settings do not match the pinned server boot")
    if args.positions and boot["phase"] == "ordinary":
        raise ValueError("ordinary boot has the capture observer disabled")
    reference = v4_reference(args.reference) if args.family == "dsv4" and args.stage == "audit" else None
    args.archive.mkdir(parents=True, exist_ok=True)
    expected = {
        "model_family": args.family, "model_revision": args.model_revision,
        "server_source": args.server_source, "manifest": hashlib.sha256(manifest_bytes).hexdigest(),
        "quota": args.positions, "stage": args.stage, "concurrency": args.concurrency,
        "phase": boot["phase"],
        "server_command": boot["command"],
        "flashmla_source": boot["pins"]["flashmla"],
        "devices": [{k: d[k] for k in ("name", "capacity_bytes")} for d in boot["devices"]],

    }
    if args.stage == "audit" and not args.positions:
        raise ValueError("audit must capture data")
    requests.post(args.endpoint + "/flush_cache", params={"timeout": 45}, timeout=(15, 60)).raise_for_status()
    torch.set_num_threads(1)
    rendered_lengths = (
        prefix_lengths(args.endpoint, groups, source, args.model)
        if args.stage == "performance" else {}
    )
    before = file_bytes(args.archive)
    start = time.monotonic()

    def group_capture(group):
        output = []
        for prompt in group:
            key = hashlib.sha256(f'{prompt["trajectory"]}:{prompt["turn"]}'.encode()).hexdigest()[:24]
            rid = f"capture{args.positions}-{key}" if args.positions else f"control-{key}"
            item = dict(prompt, rid=rid, group_size=len(group))
            if args.positions:
                with Archive(args.archive, prompt["trajectory"], writable=True) as archive:
                    previous = archive.receipt(rid, expected)
                    if previous is not None:
                        archive.read(rid)
                        output.append(dict(previous, resumed=True))
                        continue
            try:
                request_id = f"{rid}-{uuid4().hex}"
                item.update(generate(args.endpoint, body(source[prompt["row"]], prompt, request_id, args.model), args.timeout))
                item["capture_request_id"] = request_id
                tokens = rendered_lengths.get((prompt["trajectory"], prompt["turn"]))
                if tokens is not None:
                    item["shared_prefix_tokens"], item["rendered_prompt_tokens"] = tokens
                    if tokens[1] != item["usage"]["prompt_tokens"]:
                        raise ValueError("rendered token audit disagrees with generation usage")
                item.update(expected)
                if args.positions:
                    shards = collect(args.scratch / request_id, args.drain_timeout)
                    slots = combine(shards, args.family, args.stage == "audit")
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
                    if args.stage == "audit":
                        item["replay_errors"] = [
                            validate(state, args.family, reference)
                            for layers in slots.values() for state in layers.values()
                        ]
                    publish = time.monotonic()
                    with Archive(args.archive, prompt["trajectory"], writable=True) as archive:
                        old_size = archive.path.stat().st_size
                        archive.publish(rid, slots, item, verify=args.stage == "audit")
                        item["archive_growth_bytes"] = archive.path.stat().st_size - old_size
                    item["publication_seconds"] = time.monotonic() - publish
                    for rank in range(4):
                        (args.scratch / request_id / f"rank-{rank}.pt").unlink()
                    (args.scratch / request_id).rmdir()
                item["status"] = "complete"
            except (ValueError, TimeoutError, requests.RequestException, RuntimeError) as error:
                item.update(status="failed", error=str(error)[:2000])
            output.append(item)
        return output

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        records = [r for group in pool.map(group_capture, groups) for r in group]
    elapsed = time.monotonic() - start
    completed = [r for r in records if r.get("status") == "complete" or r.get("resumed")]
    measured = [r for r in completed if not r.get("resumed")]
    summary = dict(
        settings=expected, wall_seconds=elapsed, requested=len(records), completed=len(completed),
        measured=len(measured), prompts_per_second=len(measured) / elapsed,
        gpu_seconds_per_prompt=None if not measured else 4 * elapsed / len(measured),
        durable_bytes=file_bytes(args.archive) - before, requests=records,
        copied_bytes=sum(r.get("copied_bytes", 0) for r in measured),
        population=manifest.get("population"),
        durable_mib_per_measured_prompt=None if not measured else (file_bytes(args.archive) - before) / len(measured) / 2**20,
        projected_100k_days_independent=None if not measured else elapsed / len(measured) * 100_000 / 86400,
        projected_100k_tib_independent=None if not measured else (file_bytes(args.archive) - before) / len(measured) * 100_000 / 2**40,
        transient_bytes_written=sum(r.get("transient_bytes", 0) for r in measured),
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
    if len(completed) != len(records):
        raise SystemExit(1)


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
    run(args)


if __name__ == "__main__":
    main()
