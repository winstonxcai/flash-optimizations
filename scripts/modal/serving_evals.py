"""Run the local LongBench v2 and LongSWE clients against a managed SGLang server.

Author: Winston Cai.
"""

from __future__ import annotations

import gzip
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

from scripts.local.business_replay import capacity_plan, runner
from scripts.modal.serving_runtime import stop_process_group


# Frozen business-user-replay-v2 corpus. The converter preserves its raw records.
REPLAY_REQUESTS, REPLAY_USERS = 4916, 92
REPLAY_DRAIN_ALLOWANCE = 900


def _write_json(path: Path, document: object) -> None:
    path.write_text(json.dumps(document, indent=2) + "\n")


def _replay_receipt(manifest: dict) -> dict:
    receipt = {key: manifest[key] for key in (
        "source_dataset_sha256", "dataset_sha256", "selected_requests", "selected_users",
    )}
    rows = manifest["records"]
    if (
        (len(rows), receipt["selected_requests"]) != (REPLAY_REQUESTS, REPLAY_REQUESTS)
        or (len({r["user_id"] for r in rows}), receipt["selected_users"]) != (REPLAY_USERS, REPLAY_USERS)
        or runner.workload_sha256(rows) != receipt["dataset_sha256"]
    ):
        raise ValueError("prepared LongSWE manifest does not match the frozen corpus counts or workload hash")
    return receipt


def prepare_replay(repo: Path, data_root: Path) -> dict:
    """Verify existing records or convert the uploaded corpus before allocating a server."""
    prepared = data_root / "replay"
    if not prepared.exists():
        packed = data_root / "longswebench.jsonl.gz"
        if not packed.is_file():
            raise FileNotFoundError(f"upload longswebench.jsonl.gz to {data_root} before running LongSWE replay")
        # Validate corpus identity before publication, including when the uploaded
        # gzip is valid but contains a different dataset. A corrected retry can
        # then reuse the same named volume without manual cleanup.
        with tempfile.TemporaryDirectory(dir=data_root, prefix=".prepare-") as staging:
            converted = Path(staging) / "replay"
            with tempfile.TemporaryDirectory() as scratch:
                raw = Path(scratch) / "longswebench.jsonl"
                with gzip.open(packed, "rb") as source, raw.open("wb") as target:
                    shutil.copyfileobj(source, target, 1 << 20)
                subprocess.run(
                    [sys.executable, str(repo / "scripts/local/convert_lswb.py"), "--format", "replay",
                     "--input", str(raw), "--output-dir", str(converted)],
                    check=True, timeout=1500,
                )
            _replay_receipt(json.loads((converted / "manifest.json").read_text()))
            converted.rename(prepared)
    manifest = prepared / "manifest.json"
    receipt = _replay_receipt(json.loads(manifest.read_text()))
    runner.load_dataset_manifest(manifest, prepared / "records", 0, verify_snapshot=True)
    output = data_root / "prepare-receipt.json"
    if output.exists():
        if json.loads(output.read_text()) != receipt:
            raise ValueError(f"{manifest} differs from {output}")
    else:
        _write_json(output, receipt)
    return receipt


def read_replay_receipt(data_root: Path) -> dict:
    """Require a complete CPU preparation before booting a specialized replay server."""
    manifest = json.loads((data_root / "replay/manifest.json").read_text())
    receipt = json.loads((data_root / "prepare-receipt.json").read_text())
    if receipt != _replay_receipt(manifest):
        raise ValueError("prepared LongSWE data differs from the CPU preparation receipt")
    return receipt


def run_longbenchv2(repo: Path, env: dict[str, str], run: Path, timeout_s: int) -> Path:
    """Evaluate the selected model through its completions endpoint and persist lm-eval output."""
    if timeout_s <= 0:
        raise ValueError("LongBench timeout must be positive")
    output = run / "longbenchv2"
    cmd = ["bash", str(repo / "scripts/local/bench-lb2.sh"), env["SERVING_MODE"], env["PORT"], str(output)]
    with (run / "longbenchv2.log").open("w") as log:
        process = subprocess.Popen(
            cmd, cwd=repo, env={**env, "BENCH_EXECUTION": "direct", "HF_HUB_OFFLINE": "0",
                                "HF_DATASETS_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0"}, stdout=log,
            stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            status = process.wait(timeout=timeout_s)
            if status:
                raise subprocess.CalledProcessError(status, cmd)
        except BaseException:
            stop_process_group(process)
            raise
    return output


def validate_replay_options(c_low: int, c_high: int, duration_s: int, max_running: int) -> None:
    if (c_low or c_high) and not 0 < c_low < c_high <= max_running:
        raise ValueError(f"give both 0 < c_low < c_high <= {max_running}, or neither")
    if duration_s <= 0:
        raise ValueError("LongSWE duration must be positive")


def _http_json(url: str, payload: dict | None = None, timeout: float = 60) -> dict:
    request = urllib.request.Request(
        url, data=None if payload is None else json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def _check_server_info(info: dict, env: dict[str, str]) -> None:
    expected = {
        "tp_size": int(env["TP"]), "ep_size": int(env.get("EP") or 1),
        "max_running_requests": int(env["MAX_RUN"]), "mem_fraction_static": float(env.get("MEM_FRAC") or 0.88),
        "random_seed": int(env["SERVER_SEED"]), "served_model_name": env["MODEL_NAME"],
    }
    fmt = env["SERVING_MODE"]
    if env.get("REMNANT_INTEGRATION") == "v0.5.18":
        expected["dsv4_c4_cache_format"] = {"native": "native", "direct": "remnant"}[fmt]
        if fmt == "direct":
            expected["dsv4_c4_cache_implementation"] = "kernel"
    else:
        expected["kv_cache_format"] = fmt
    wrong = {k: info.get(k) for k, v in expected.items() if info.get(k) != v}
    if wrong:
        raise RuntimeError(f"server_info differs from request: {wrong}; expected {expected}")
    decode = info.get("cuda_graph_config", {}).get("decode", {})
    if decode.get("backend") != "full" or max(decode.get("bs") or [], default=0) < expected["max_running_requests"]:
        raise RuntimeError(f"decode graphs {decode} do not cover max_running_requests={expected['max_running_requests']}")


def _sanity_check(port: str, model: str) -> list[str]:
    replies = []
    for prompt in ("Name the capital of France in one sentence.",
                   "Write a Python function that reverses a string.",
                   "List three prime numbers greater than 100."):
        message = _http_json(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": prompt}],
             "temperature": 0, "max_tokens": 128},
        )["choices"][0]["message"]
        text = (message.get("content") or "") + (message.get("reasoning_content") or "")
        if len(set(text)) < 8:
            raise RuntimeError(f"degenerate sanity reply for {prompt!r}: {text!r}")
        replies.append(text)
    return replies


def _replay_stalled(responses: Path, elapsed: float) -> str | None:
    # The writer may be appending the last line while we sample.
    lines = responses.read_bytes().split(b"\n")[:-1] if responses.is_file() else []
    if elapsed > 300 and not lines:
        return "no request completed in the first 300 s"
    failed = sum(not json.loads(line).get("valid", False) for line in lines)
    if len(lines) >= 50 and failed / len(lines) > 0.05:
        return f"{failed}/{len(lines)} requests failed"
    return None


def _run_replay_point(repo: Path, env: dict[str, str], root: Path, concurrency: int, duration: int) -> None:
    cmd = ["bash", str(repo / "scripts/local/bench-lswb.sh"), root.name, env["PORT"], str(concurrency), str(duration)]
    process = subprocess.Popen(cmd, cwd=repo, env={**env, "LSWB_RUN_ROOT": str(root)}, start_new_session=True)
    started = time.monotonic()
    try:
        while process.poll() is None:
            elapsed = time.monotonic() - started
            if elapsed >= duration + REPLAY_DRAIN_ALLOWANCE:
                raise TimeoutError(f"{root.name}: replay exceeded its duration plus drain allowance")
            reason = _replay_stalled(root / "client/responses.jsonl", elapsed)
            if reason:
                raise RuntimeError(f"{root.name}: {reason}")
            time.sleep(10)
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, cmd)
    except BaseException:
        stop_process_group(process)
        raise


def run_longswe_replay(
    repo: Path, env: dict[str, str], run: Path, data_root: Path, *,
    c_low: int, c_high: int, duration_s: int, timeout_s: int, commit_results: Callable[[], None],
) -> Path:
    """Run both capacity points on one server. The caller owns server cleanup and final artifact commit."""
    deadline = time.monotonic() + timeout_s
    max_running = int(env["MAX_RUN"])
    validate_replay_options(c_low, c_high, duration_s, max_running)
    prepared = data_root / "replay"
    manifest = json.loads((prepared / "manifest.json").read_text())
    _write_json(run / "prepare-receipt.json", read_replay_receipt(data_root))
    info = _http_json(f"http://127.0.0.1:{env['PORT']}/server_info", timeout=30)
    _write_json(run / "server-info.json", info)
    _check_server_info(info, env)
    pool = int(info["max_total_num_tokens"])
    sessions = capacity_plan.session_sizes(manifest)
    if c_high:
        peak_high = capacity_plan.peak_working_set(sessions, c_high)
        peak_low = capacity_plan.peak_working_set(sessions, c_low)
        if max(peak_low, peak_high) > pool:
            raise RuntimeError(f"matched C={c_low}/{c_high} peaks at {max(peak_low, peak_high)} tokens, above the {pool}-token pool")
        plan = {"c_low": c_low, "c_high": c_high, "peak_low": peak_low, "peak_high": peak_high,
                "pool_tokens": pool, "max_running": max_running, "ticks": capacity_plan.DEFAULT_TICKS, "given": True}
    else:
        plan = capacity_plan.plan_concurrency(sessions, pool, max_running)
    _write_json(run / "c-plan.json", plan)
    _write_json(run / "sanity.json", _sanity_check(env["PORT"], env["MODEL_NAME"]))
    env = {**env, "LSWB_EXECUTION": "direct", "RESULTS_HOST": str(run), "LOG_HOST": str(run),
           "REPLAY_DATASET": str(prepared / "records"), "REPLAY_MANIFEST": str(prepared / "manifest.json")}
    for c in (plan["c_low"], plan["c_high"]):
        if time.monotonic() + duration_s + REPLAY_DRAIN_ALLOWANCE > deadline:
            raise TimeoutError("remaining budget cannot cover another replay point")
        _run_replay_point(repo, env, run / "lswb-replay" / f"{env['SERVING_MODE']}-c{c}", c, duration_s)
        commit_results()
    return run
