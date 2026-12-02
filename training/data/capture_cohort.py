"""Index and select frozen OpenHands prompts for Native capture.

Author: Winston Cai.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("index", "select"))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.command == "index":
        build_index(args.source, args.output, args.workers)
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
