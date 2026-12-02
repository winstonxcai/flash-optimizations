"""Compare one-position and four-position trials with the same matched control.

Author: Winston Cai.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def compare(control, one, four):
    trials = (control, one, four)
    for trial, quota in zip(trials, (0, 1, 4), strict=True):
        if trial["completed"] != 32 or trial["measured"] != 32:
            raise ValueError("all 32 prompts must complete in a fresh timed run")
        if trial["settings"]["quota"] != quota:
            raise ValueError("expected quotas 0, 1 and 4 respectively")
    def settings(trial):
        return {key: value for key, value in trial["settings"].items() if key != "quota"}

    if any(settings(trial) != settings(control) for trial in (one, four)):
        raise ValueError("trial source and server settings do not match")

    def replies(trial):
        return [
            (r["trajectory"], r["turn"], r["usage"]["prompt_tokens"],
             r["usage"]["completion_tokens"], r["finish"])
            for r in trial["requests"]
        ]

    if any(replies(trial) != replies(control) for trial in (one, four)):
        raise ValueError("request order, observed token counts or finish reasons differ")
    ratio = one["prompts_per_second"] / control["prompts_per_second"]
    return {
        "one_position_throughput_ratio": ratio,
        "four_position_throughput_ratio": four["prompts_per_second"] / control["prompts_per_second"],
        "performance_gate": ratio >= 0.85,
        "steady_500_hours": 500 / one["prompts_per_second"] / 3600,
        "steady_100k_days": 100_000 / one["prompts_per_second"] / 86400,
        "durable_100k_tib": one["durable_bytes"] / 32 * 100_000 / 2**40,
    }


def qualify(audit_path, performance_root, family, cohort):
    from .capture_server import source_pins

    audit = json.loads(audit_path.read_text())
    trials = [json.loads((performance_root / f"performance-{q}.json").read_text()) for q in (0, 1, 4)]
    performance = compare(*trials)
    pins = source_pins()
    expected = {
        "model_family": family,
        "manifest": hashlib.sha256(cohort.read_bytes()).hexdigest(),
        "server_source": pins["sglang"],
        "flashmla_source": pins["flashmla"],
    }
    for summary in [audit, *trials]:
        if any(summary["settings"].get(key) != value for key, value in expected.items()):
            raise ValueError("audit or performance evidence does not match the full capture inputs")
    if (audit["completed"] != 2 or audit["settings"]["phase"] != "audit"
            or any(not record.get("replay_errors") for record in audit["requests"])):
        raise ValueError("a complete two-issue numerical audit is required")
    if not performance["performance_gate"]:
        raise ValueError("capture throughput gate failed")
    return performance


def main():
    if "--qualify" in sys.argv:
        parser = argparse.ArgumentParser(description="Qualify the 500-prompt capture")
        parser.add_argument("--qualify", action="store_true")
        parser.add_argument("audit", type=Path)
        parser.add_argument("performance", type=Path)
        parser.add_argument("family", choices=("dsv4", "glm53"))
        parser.add_argument("cohort", type=Path)
        args = parser.parse_args()
        print(json.dumps(qualify(args.audit, args.performance, args.family, args.cohort)))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("off", type=Path)
    parser.add_argument("one", type=Path)
    parser.add_argument("four", type=Path)
    args = parser.parse_args()
    result = compare(*(json.loads(p.read_text()) for p in (args.off, args.one, args.four)))
    print(json.dumps(result, indent=2))
    if not result["performance_gate"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
