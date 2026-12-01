"""Model-free checks of the SGLang command line. Author: Winston Cai."""

import os
import subprocess
import tempfile
from pathlib import Path


def test_cache_launcher() -> None:
    """Exercise all six serving profiles using only bash and a stand-in executable."""
    launcher = Path(__file__).with_name("run-server.sh")
    with tempfile.TemporaryDirectory() as temporary:
        executable = Path(temporary) / "sglang"
        executable.write_text('#!/bin/bash\nprintf "%s\\0" "$@"\n')
        executable.chmod(0o755)
        base = {
            "PATH": temporary + os.pathsep + os.defpath,
            "REMNANT_INTEGRATION": "v0.5.22",
            "DECODE_CFG": "{}",
            "MAX_TOTAL_TOKENS": "16384",
        }
        for family in ("dsv4", "dsv41", "glm53"):
            for mode in ("baseline", "remnant"):
                for tp in (4, 8):
                    overrides = '{"0": 64, "3": 448}'
                    env = {**base, "MODEL_FAMILY": family, "TP": str(tp)}
                    expected = {"--tp": str(tp), "--max-total-tokens": "16384", "--kv-cache-format": mode}
                    if family != "dsv4":
                        expected.update({"--ep": str(tp), "--model-type": "llm"})
                    if family == "dsv41":
                        expected.update({"--reasoning-parser": "deepseek-v41", "--tool-call-parser": "deepseekv41"})
                    if mode == "remnant":
                        env.update(KV_CACHE_KEEP_COUNT="192", KV_CACHE_LAYER_KEEP_COUNTS=overrides)
                        expected.update({"--kv-cache-keep-count": "192", "--kv-cache-layer-keep-counts": overrides})
                    result = subprocess.run(
                        ["bash", str(launcher), mode, "/config-only", "127.0.0.1", "30212"],
                        env=env, capture_output=True, text=True, timeout=5, check=True,
                    )
                    args = result.stdout.rstrip("\0").split("\0")
                    for flag, value in expected.items():
                        assert args.count(flag) == 1 and args[args.index(flag) + 1] == value, (family, mode, flag, args)
                    assert ("--language-model-only" in args) == (family != "dsv4")
                    assert not any(arg.startswith("--dsv4-c4-cache-") for arg in args)
                    assert not {"--kv-cache-dtype", "--dsv4-attn-backend", "--dsa-prefill-backend", "--dsa-decode-backend"}.intersection(args)
                    if mode == "baseline":
                        assert not {"--kv-cache-keep-count", "--kv-cache-layer-keep-counts"}.intersection(args)
        for mode, changes, error in (
            ("remnant", {"TP": "4", "EP": "8"}, "positive divisor"),
            ("remnant", {"TP": "8", "GPUS": "0,1,2,3"}, "visible GPUs"),
            ("remnant", {"TP": "4", "GPUS": "0,1,2,"}, "visible GPUs"),
            ("baseline", {"KV_CACHE_KEEP_COUNT": "256"}, "keep settings require remnant"),
            ("remnant", {"HICACHE_RATIO": "1"}, "HiCache"),
            ("native", {}, "baseline or remnant"),
            ("direct", {}, "baseline or remnant"),
        ):
            result = subprocess.run(
                ["bash", str(launcher), mode, "/config-only", "127.0.0.1", "30212"],
                env={**base, "MODEL_FAMILY": "glm53", **changes}, capture_output=True, text=True, timeout=5,
            )
            assert result.returncode == 2 and error in result.stderr, (mode, result)
