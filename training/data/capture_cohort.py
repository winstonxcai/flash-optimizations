"""Index and select frozen OpenHands prompts for Native capture.

Author: Winston Cai.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

DATASET_REVISION = "35455389ab51bf5e2306bfd436ef72d0f98bf882"
DATASET_SHA256 = "14048dd1fcd22ce094b6e85f8a38f223a9ef1327031aaaad052804870212efa1"
SEED = 42

# Historical development repositories, from the original 40/10 training split.
OLD_DEVELOPMENT_REPOS = frozenset(repo.casefold() for repo in (
    "CS-SI/eodag", "encode/httpx", "fls-bioinformatics-core/auto_process_ngs",
    "yt-dlp/yt-dlp", "ESMValGroup/ESMValCore", "ramonhagenaars/nptyping",
    "pypest/pyemu", "DataBiosphere/toil", "faucetsdn/chewie", "canonical/charmcraft",
))


class Prompt(NamedTuple):
    tokens: int
    trajectory: str
    turn: int
    issue: str
    repo: str
    row: int
    message: int


def token_counter():
    import tiktoken

    encode = tiktoken.get_encoding("o200k_base").encode_to_numpy
    json_args = {"ensure_ascii": False, "separators": (",", ":")}

    @lru_cache(maxsize=1024)
    def constant_tokens(text):
        return encode(text, disallowed_special=()).size

    def lengths(row):
        tools = row.get("tools")
        prefix = constant_tokens("tools\n" + json.dumps(tools, **json_args)) if tools else 0
        prompt_counts = []
        for message in row["trajectory"]:
            role = message["role"]
            if role == "assistant":
                prompt_counts.append(prefix + constant_tokens("assistant\n"))
            fields = [role, "\n"]
            if message.get("name"):
                fields.extend((message["name"], "\n"))
            if message.get("tool_call_id"):
                fields.extend((message["tool_call_id"], "\n"))
            content = message.get("content")
            if content is not None:
                fields.append(content if isinstance(content, str) else json.dumps(content, **json_args))
            if message.get("tool_calls"):
                fields.extend(("\n", json.dumps(message["tool_calls"], **json_args)))
            fields.append("\n")
            text = "".join(fields)
            if len(text) <= 32768:
                prefix += constant_tokens(text)
            else:
                prefix += encode(text, disallowed_special=()).size
        return prompt_counts, prefix

    return lengths


def rank(index: int, row: dict, counts: list[int]) -> list[Prompt]:
    positions = [i for i, message in enumerate(row["trajectory"]) if message["role"] == "assistant"]
    return [
        Prompt(tokens, row["trajectory_id"], turn, row["instance_id"], row["repo"], index, message)
        for turn, (tokens, message) in enumerate(zip(counts, positions, strict=True))
    ]


def build_index(source: Path, output: Path, workers: int) -> None:
    import pyarrow.parquet as pq

    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DATASET_SHA256:
            raise ValueError("Parquet input is not the pinned Nebius corpus")
    parquet = pq.ParquetFile(source)
    lengths = token_counter()

    def prompts():
        offset = 0
        columns = ["trajectory_id", "instance_id", "repo", "trajectory", "tools"]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for batch in parquet.iter_batches(batch_size=48, columns=columns):
                rows = batch.to_pylist()
                for index, (row, (counts, _)) in enumerate(
                    zip(rows, pool.map(lengths, rows), strict=True), offset
                ):
                    yield from rank(index, row, counts)
                offset += len(rows)
                if offset % (48 * 100) == 0:
                    print(f"Indexed {offset}/{parquet.metadata.num_rows} trajectories", flush=True)

    top = heapq.nsmallest(100_000, prompts(), key=lambda p: (-p.tokens, p.trajectory, p.turn))
    if len(top) != 100_000 or len({(p.trajectory, p.turn) for p in top}) != len(top):
        raise ValueError("incomplete top-100K index or ambiguous trajectory/turn identities")
    with output.open("x") as stream:
        for prompt in top:
            stream.write(json.dumps(prompt._asdict(), separators=(",", ":")) + "\n")


def priority(value: str) -> int:
    return int.from_bytes(hashlib.blake2b(f"{SEED}:{value}".encode(), digest_size=8).digest(), "big")


def repo_split(repo: str) -> str:
    bucket = priority(repo.casefold()) % 10
    if bucket == 9 and repo.casefold() not in OLD_DEVELOPMENT_REPOS:
        return "held_out"
    return "development" if bucket == 8 else "train"


def cohort(top: list[Prompt]) -> dict:
    trajectories = defaultdict(list)
    for prompt in top:
        trajectories[prompt.trajectory].append(prompt)
    groups = []
    for turns in trajectories.values():
        turns.sort(key=lambda p: p.turn)
        for start in range(len(turns) - 3):
            block = tuple(turns[start:start + 4])
            if block[-1].turn == block[0].turn + 3:
                groups.append(block)
    bounds = sorted(top[i].tokens for i in (20_000, 40_000, 60_000, 80_000))

    def spread(candidates, number, used):
        from bisect import bisect_right

        bins = [[] for _ in range(5)]
        for entry in candidates:
            bins[bisect_right(bounds, entry[0].tokens)].append(entry)
        for entries in bins:
            entries.sort(key=lambda e: priority(f"{e[0].trajectory}:{e[0].turn}"), reverse=True)
        selected = []
        while len(selected) < number:
            start = len(selected)
            for entries in bins:
                while entries and entries[-1][0].issue in used:
                    entries.pop()
                if entries:
                    choice = entries.pop()
                    used.add(choice[0].issue)
                    selected.append(choice)
                if len(selected) == number:
                    break
            if start == len(selected):
                raise ValueError(f"could only select {start}/{number} issue-distinct entries")
        return selected

    splits = {"train": (240, 40), "development": (30, 5), "held_out": (30, 5)}
    controls = {"train": (30, 10), "development": (10, 2), "held_out": (10, 2)}
    used = set()
    entries = {}
    for split, (singles, blocks) in splits.items():
        split_groups = [g for g in groups if repo_split(g[0].repo) == split]
        split_singles = [(p,) for p in top if repo_split(p.repo) == split]
        main_groups = spread(split_groups, blocks, used)
        main_singles = spread(split_singles, singles, used)
        reserve_singles, reserve_groups = controls[split]
        reserves = spread(split_groups, reserve_groups, used) + spread(split_singles, reserve_singles, used)
        entries[split] = {
            "main": [[p._asdict() for p in g] for g in main_singles + main_groups],
            "reserve": [[p._asdict() for p in g] for g in reserves],
        }

    train = entries["train"]["main"]
    singles = [g[0] for g in train if len(g) == 1]
    blocks = [g for g in train if len(g) == 4]
    return {
        "schema": 1,
        "dataset_revision": DATASET_REVISION,
        "dataset_sha256": DATASET_SHA256,
        "seed": SEED,
        "audit": singles[:2],
        "performance": singles[:16] + [p for block in blocks[:4] for p in block],
        "population": {
            "prompts": len(top),
            "trajectories": len(trajectories),
            "later_turns": len(top) - len(trajectories),
            "total_proxy_tokens": sum(p.tokens for p in top),
            "cutoff_proxy_tokens": top[-1].tokens,
        },
        "splits": entries,
    }


PILOT_IDS_SHA256 = "4884cc7460f865dca13c02d8996a25f4ddaf2c4d91d6749e5411ced1df572e48"
PILOT_INDEX_SHA256 = "61ad3f052340f5040ab8307888fdd6154c03016c62d8be4262b0759087a72a9c"
PILOT_AUDIT_ROWS = (63591, 22858)
PILOT_RENDERED_TOKENS_SHA256 = "2b4c856e545e5e92d430363d87a0d82b9f60abd46cbf7c1390ba4094453f29c3"


def native_pilot(top_path: Path, audit_path: Path) -> dict:
    data = top_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != PILOT_INDEX_SHA256:
        raise ValueError("Native pilot requires the exact frozen top-100K index")
    groups = defaultdict(list)
    for line in data.splitlines():
        prompt = Prompt(**json.loads(line))
        groups[prompt.trajectory].append(prompt)
    bins = [[] for _ in range(5)]
    for key in sorted(groups):
        bins[sum(len(groups[key]) > n for n in (1, 4, 12, 24))].append(key)
    rng = random.Random(SEED)
    for _ in range(27_561):
        selected = [key for bucket, count in zip(bins, (2, 6, 15, 12, 5), strict=True)
                    for key in rng.sample(bucket, count)]
    audit = json.loads(audit_path.read_text())
    if [record[0] for record in audit] != selected:
        raise ValueError("offline tokenizer audit does not match the frozen draw")
    splits = {name: {"main": [], "reserve": []}
              for name in ("train", "development", "held_out")}
    for key, row, first_turn, rows in audit:
        prompts = sorted(groups[key], key=lambda p: p.turn)
        previous = 0
        entries = []
        for offset, (prompt, (tokens, prefix, digest)) in enumerate(zip(prompts, rows, strict=True)):
            if (prompt.row != row or prompt.turn != first_turn + offset or prefix != previous
                    or len(digest) != 64 or not isinstance(tokens, int) or tokens <= prefix):
                raise ValueError(f"invalid offline token audit for row {row} turn {prompt.turn}")
            entries.append(dict(**prompt._asdict(), split=repo_split(prompt.repo), rendered_prompt_tokens=tokens,
                                shared_prefix_tokens=prefix, input_token_sha256=digest,
                                group_turn_index=offset, group_size=len(prompts)))
            previous = tokens
        splits[repo_split(prompts[0].repo)]["main"].append(entries)
    result = dict(schema=1, native_pilot=True, dataset_revision=DATASET_REVISION,
                  dataset_sha256=DATASET_SHA256, seed=SEED, trajectory_ids=selected, splits=splits)
    check_native_pilot(result)
    return result


def check_native_pilot(manifest):
    import re

    if not manifest.get("native_pilot") or manifest["dataset_sha256"] != DATASET_SHA256:
        raise ValueError("expected the frozen Native pilot cohort and corpus")
    groups = [g for split in manifest["splits"].values() for g in split["main"]]
    by_id = {g[0]["trajectory"]: g for g in groups}
    selected = manifest["trajectory_ids"]
    if (len(groups) != 40 or len({g[0]["issue"] for g in groups}) != 40
            or len({g[0]["repo"] for g in groups}) != 38 or set(by_id) != set(selected)
            or hashlib.sha256("\n".join(selected).encode()).hexdigest() != PILOT_IDS_SHA256):
        raise ValueError("expected 40 specific Native pilot trajectories")
    for role, count in (("train", 416), ("development", 45), ("held_out", 39)):
        entries = manifest["splits"][role]
        if (entries["reserve"] or sum(map(len, entries["main"])) != count
                or any(repo_split(p["repo"]) != role or p["split"] != role
                       for g in entries["main"] for p in g)):
            raise ValueError(f"incorrect pilot split for {role}")
    audit = [next(g for g in groups if g[0]["row"] == row) for row in PILOT_AUDIT_ROWS]
    lengths = []
    token_records = []
    prefill = 0
    for key in selected:
        group = by_id[key]
        previous = 0
        for index, item in enumerate(group):
            length = item["rendered_prompt_tokens"]
            if (item["trajectory"] != key or item["group_turn_index"] != index
                    or item["group_size"] != len(group) or item["shared_prefix_tokens"] != previous
                    or item["turn"] != group[0]["turn"] + index or item["row"] != group[0]["row"]
                    or not re.fullmatch("[0-9a-f]{64}", item["input_token_sha256"])):
                raise ValueError(f"invalid prompt/turn identity in trajectory {key}")
            lengths.append(length)
            token_records.append(
                f'{item["row"]},{item["turn"]},{length},{previous},{item["input_token_sha256"]}'
            )
            prefill += length - (previous // 256) * 256
            previous = length
    if (min(lengths), max(lengths), sum(lengths), prefill, sum(map(len, audit))) != (
        71908, 124584, 42449566, 3514014, 5
    ):
        raise ValueError("frozen pilot prompt totals changed")
    if hashlib.sha256("\n".join(token_records).encode()).hexdigest() != PILOT_RENDERED_TOKENS_SHA256:
        raise ValueError("frozen V4 rendered token hashes changed")
    return audit, [by_id[key] for key in selected if by_id[key] not in audit]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("index", "select", "native-pilot"))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--token-audit", type=Path)
    args = parser.parse_args()
    if args.command == "index":
        build_index(args.source, args.output, args.workers)
        return
    if args.command == "native-pilot":
        if args.token_audit is None:
            parser.error("native-pilot requires --token-audit")
        with args.output.open("x") as stream:
            json.dump(native_pilot(args.source, args.token_audit), stream, indent=2)
            stream.write("\n")
        return
    source = args.source.read_bytes()
    top = [Prompt(**json.loads(line)) for line in source.splitlines()]
    if len(top) != 100_000:
        parser.error("selection requires the complete 100,000-prompt index")
    result = cohort(top)
    result["index_sha256"] = hashlib.sha256(source).hexdigest()
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
