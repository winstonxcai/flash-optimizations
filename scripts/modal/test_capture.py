"""CPU tests for Modal capture input identity, publication and launch gates.

Author: Winston Cai.
"""

import shutil
import tempfile
import unittest
from pathlib import Path
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from scripts.modal import capture
from scripts.model_profiles import ModelProfile, check_model_cache
from training.data.capture_archive import Archive
from training.data.capture_server import FLASHMLA, UPSTREAM, image_source_pins


class CaptureTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_native_pilot_carries_cost_across_workspaces(self):
        for metered, floor, expected in (("0.15", "0", "8.75"), ("0.15", "0.35", "8.95")):
            spend = capture.pilot_total_spend(
                Decimal(metered), Decimal("0"), Decimal(floor), Decimal("8.60"),
            )
            self.assertEqual(spend, Decimal(expected))
        with self.assertRaises(ValueError):
            capture.pilot_total_spend(Decimal("1"), Decimal("2"), Decimal(0), Decimal(0))

    def test_native_pilot_rates_and_cancellation(self):
        rates = dict(gpu_hour_cost_h200="4.54", cpu_hour_cost="0.04730", mem_gib_hour_cost="0.008")
        seconds, hourly = capture.pilot_worker_seconds(rates)
        self.assertEqual(seconds, 4500)
        self.assertEqual(hourly, Decimal("21.3432"))
        expensive = capture.pilot_worker_seconds(dict(rates, gpu_hour_cost_h200="5"))[0]
        self.assertLess(expensive, seconds)
        self.assertLessEqual(Decimal(expensive) * Decimal("23.1832") / 3600
                             + capture.PILOT_MARGIN + capture.PILOT_PREP, 30)
        retry_seconds, _ = capture.pilot_worker_seconds(rates, Decimal("4.40"))
        self.assertLess(retry_seconds, seconds)
        self.assertLessEqual(Decimal(retry_seconds) * hourly / 3600 + Decimal("4.40")
                             + capture.PILOT_MARGIN + capture.PILOT_PREP, 30)
        with self.assertRaises(ValueError):
            capture.pilot_worker_seconds(rates, Decimal("29"))
        worker = Mock()
        worker.spawn.return_value.object_id = "fc-pilot"
        worker.spawn.return_value.get.side_effect = TimeoutError
        with patch.object(capture.time, "time", side_effect=[100, 120, 4601]):
            args = SimpleNamespace(pilot_worker_seconds=seconds)
            with self.assertRaises(TimeoutError):
                capture.run_capped_worker(worker, args, {}, None, None)
        self.assertEqual(args.worker_deadline, 4600)
        self.assertEqual(args.admission_deadline, 4420)
        worker.spawn.return_value.get.assert_called_once_with(timeout=20)
        worker.spawn.return_value.get.side_effect = [TimeoutError(), {"status": "complete"}]
        with patch.object(capture.time, "time", side_effect=[100, 120, 140]):
            self.assertEqual(capture.run_capped_worker(worker, args, {}, None, None),
                             {"status": "complete"})
        worker.spawn.return_value.cancel.assert_called_once_with(terminate_containers=True)

    def test_screen_defaults_and_qualification(self):
        args = capture.parse_args(["screen", "--gpu", "h200", "--run-id", "h200",
                                   "--timeout-minutes", "40"])
        self.assertEqual((args.ladder, args.concurrency), ((8, 16, 24, 32), 32))
        ranks = [dict(rank=i, peak_active_requests=16, retractions=0,
                      minimum_sampled_free_bytes=2 << 30) for i in range(4)]
        summary = dict(device_measurements=ranks, requested=64, completed=64, measured=64,
                       prompts_per_second=1.0)
        self.assertTrue(capture.screen_point(summary, 16)["passed"])
        self.assertFalse(capture.screen_point(summary, 24)["passed"])
        ranks[3]["minimum_sampled_free_bytes"] -= 1
        self.assertFalse(capture.screen_point(summary, 16)["passed"])
        ranks[3]["minimum_sampled_free_bytes"] += 1
        ranks[2]["retractions"] = 1
        self.assertFalse(capture.screen_point(summary, 16)["passed"])

    def test_hardware_screen_uses_training_length_range(self):
        groups = [[dict(trajectory=f"t{i:03}", turn=0, tokens=i)] for i in range(240)]
        manifest = {"splits": {"train": {"main": groups[::-1]}}}
        picked = capture.engineering_groups(manifest, 1, 64)
        self.assertEqual(len({g[0]["trajectory"] for g in picked}), 64)
        self.assertEqual((picked[0], picked[-1]), (groups[0], groups[-1]))
        with self.assertRaises(ValueError):
            capture.engineering_groups(manifest, 4, 32)

    def test_capture_projection_weights_and_calibrates_overlap(self):
        summary = dict(
            wall_seconds=30,
            by_turn={
                "first": dict(requests=2, elapsed_request_seconds=40, archive_growth_bytes=20),
                "later": dict(requests=4, elapsed_request_seconds=20, archive_growth_bytes=16),
            },
        )
        result = capture.project_capture(summary, 10, 90)
        self.assertEqual(result["mean_client_occupancy"], 2)
        self.assertAlmostEqual(result["projected_worker_hours"], (10 * 20 + 90 * 5) / 2 / 3600)
        self.assertEqual(result["projected_tib"], (10 * 10 + 90 * 4) / 2**40)

    def test_interaction_uses_only_passing_screen_points_for_own_hardware(self):
        args = capture.parse_args(["interaction", "--gpu", "h200", "--concurrency", "32",
                                   "--run-id", "both", "--timeout-minutes", "60",
                                   "--screen-id", "screen", "--prefix-check-id", "prefix"])
        names = ("model", "model_details", "image_id", "image_source_manifest", "cohort",
                 "parquet", "context", "memory_fraction")
        identity = dict.fromkeys(names, "pinned")
        identity["gpu"] = "H200:4"
        record = dict(identity=identity, status="complete", points=[
            dict(concurrency=8, passed=True, verified_prompts_per_hour=10),
            dict(concurrency=16, passed=True, verified_prompts_per_hour=20),
            dict(concurrency=24, passed=False, verified_prompts_per_hour=None),
        ])
        with patch.object(capture, "read_json", return_value=record):
            self.assertEqual(capture.interaction_screen(args, identity), [16, 8])
            with self.assertRaisesRegex(ValueError, "own hardware"):
                capture.interaction_screen(args, {**identity, "gpu": "H100!:4"})

    def test_interaction_uses_a_common_ceiling_and_retests_faster_lower_load(self):
        args = capture.parse_args(["interaction", "--gpu", "h100", "--concurrency", "8",
                                   "--run-id", "both", "--timeout-minutes", "60",
                                   "--screen-id", "screen", "--prefix-check-id", "prefix"])
        with patch.object(capture, "interaction_screen", return_value=[4, 8]):
            common, peak = capture.capture_profiles(args, {})
        self.assertEqual(common, ("interaction-common", 8, [
            ("cold-c8", 8, 1, {"prefix_reuse": "off"}), ("warm-c8", 8, 1, {}),
        ]))
        self.assertEqual(peak, ("interaction-c4", 4, [("warm-c4", 4, 1, {})]))

    def test_matched_prefill_checks_device_hit_and_last_chunk(self):
        args = capture.parse_args(["prefix-check", "--run-id", "boundary", "--timeout-minutes", "16",
                                   "--match-prefill-boundary", "81920"])
        boot, = capture.capture_profiles(args, {})
        self.assertEqual(boot[2][1][3]["seed_prefix_tokens"], 81920)
        cold = dict(rid="turn2", usage={"prompt_tokens": 88945}, fixed_token_id=44388,
                    input_token_sha256="same-input", cached_tokens=0, prefilled_tokens=88945)
        seed = dict(usage={"prompt_tokens": 81920}, cached_tokens=0, prefilled_tokens=81920)
        warm = dict(cold, cached_tokens=81920, prefilled_tokens=7025, shared_prefix_tokens=88214)
        first_batches = [[8192, 0]] * 10
        summaries = {
            "boundary-cold": dict(requests=[cold], prefill_batches=first_batches + [[7025, 0]]),
            "boundary-warm": dict(requests=[seed, warm], prefill_batches=first_batches + [[7025, 81920]]),
        }
        self.assertEqual(capture.check_boundary_requests(summaries, 81920), (cold, warm, 7025))
        log = self.root / "server.log"
        log.write_text("[TP0] Prefill batch, #new-seq: 1, #new-token: 7025, #cached-token: 81920, rest\n")
        self.assertEqual(capture.prefill_batches(log, 0), [[7025, 81920]])
        summaries["boundary-warm"]["prefill_batches"][-1] = [881, 88064]
        with self.assertRaisesRegex(ValueError, "final prefill batches did not match"):
            capture.check_boundary_requests(summaries, 81920)

    def test_wrong_fork_pin_and_tampered_image_are_rejected(self):
        hook = self.root / "hook.py"
        hook.write_text("original")
        manifest = self.root / "capture-image.json"
        pins = {"sglang": "capture", "flashmla": FLASHMLA, "parent": "parent"}
        evidence = {
            "upstream": UPSTREAM, "pins": pins, "files": {hook.name: capture.digest(hook)},
        }
        capture.write_json(manifest, evidence)
        self.assertEqual(image_source_pins(manifest), pins)
        capture.write_json(manifest, {**evidence, "pins": {**pins, "flashmla": "wrong"}})
        with self.assertRaisesRegex(ValueError, "source pins"):
            image_source_pins(manifest)
        capture.write_json(manifest, evidence)
        hook.write_text("changed")
        with self.assertRaisesRegex(ValueError, "source mismatch"):
            image_source_pins(manifest)

    def test_prepare_refuses_missing_checkpoint_shard(self):
        index = self.root / "model.safetensors.index.json"
        capture.write_json(index, {"weight_map": {"layer": "missing.safetensors"}})
        profile = ModelProfile(
            "model", "revision", "hash", "dir", "volume", 1, None, (), ("v0.5.22",),
        )
        with patch.object(capture, "REPO", self.root), patch.object(capture, "check_image"), (
            patch.object(capture, "MODELS", self.root.parent)
        ), patch.object(capture, "model_profile", return_value=profile), (
            patch.object(capture, "digest", return_value="image")
        ):
            args = SimpleNamespace(model="dsv4")
            with patch.object(capture, "check_model_cache",
                              side_effect=lambda profile, _: check_model_cache(profile, self.root)):
                with self.assertRaisesRegex(RuntimeError, "missing.safetensors"):
                    capture.prepare_remote(args, "image")

    def test_snapshot_before_receipt_and_four_turn_resume(self):
        local = self.root / "local"
        local.mkdir()
        durable = capture.PublishedArchives(self.root / "durable", lambda: None)

        def store(root, turn, *, publish=True):
            item = {"rid": f"turn-{turn}", "trajectory": "four", "turn": turn}
            fields = {0: {2: {"raw": torch.arange(512).reshape(1, 512).float(), "position": turn}}}
            with Archive(root, "four", writable=True) as archive:
                archive.publish(item["rid"], fields, item)
            if publish:
                durable.publish(archive.path, item)
            return archive.path

        store(local, 0)
        first_receipt, = durable.receipts.iterdir()
        first_digest = capture.read_json(first_receipt)["sha256"]
        interrupted = store(local, 1, publish=False)
        orphan = durable.snapshots / f"{interrupted.stem}-{capture.digest(interrupted)}.sqlite3"
        shutil.copyfile(interrupted, orphan)
        recovered = self.root / "recovered"
        records, active = durable.recover(recovered)
        self.assertEqual(set(records), {"turn-0"})
        self.assertEqual(len(active), 1)
        self.assertIn(first_digest, next(iter(active)).name)
        durable.prune_unreferenced(active)
        self.assertFalse(orphan.exists())
        for turn in (1, 2, 3):
            store(recovered, turn)
        records, active = durable.recover()
        self.assertEqual(set(records), {f"turn-{i}" for i in range(4)})
        snapshot, = active
        with Archive(durable.snapshots, "four", snapshot=snapshot) as archive:
            for i in range(4):
                self.assertEqual(archive.read(f"turn-{i}")[0][2]["position"], i)
        snapshot.write_bytes(b"damage")
        with self.assertRaisesRegex(ValueError, "corrupt published"):
            durable.recover()

    def test_full_rejects_mismatched_or_failed_evidence(self):
        args = SimpleNamespace(model="dsv4", stage="full", audit_id="audit", performance_id="perf")
        identity = {"image_id": "im-a", "gpu": "H100!:4", "cohort": "frozen", "concurrency": 2}
        with patch.object(capture, "RESULTS", self.root):
            audit = capture.run_root(args, "audit", "audit")
            perf = capture.run_root(args, "performance", "perf")
            audit.mkdir(parents=True)
            perf.mkdir(parents=True)
            capture.write_json(audit / "qualified.json", {"stage": "audit", "passed": True, "identity": identity})
            evidence = {"stage": "performance", "identity": identity, "passed": False, "audit_id": "audit"}
            capture.write_json(perf / "qualified.json", evidence)
            with self.assertRaisesRegex(ValueError, "performance evidence"):
                capture.check_prior(args, identity)
            capture.write_json(perf / "qualified.json", {**evidence, "passed": True})
            with self.assertRaisesRegex(ValueError, "audit evidence"):
                capture.check_prior(args, {**identity, "concurrency": 4})
            capture.check_prior(args, identity)

    def test_performance_requires_both_ratios_and_same_requests(self):
        requests = [
            {"trajectory": f"case-{i}", "turn": 0, "usage": {"prompt_tokens": 100, "completion_tokens": 10},
             "finish": "stop"} for i in range(32)
        ]

        def run(rate, quota, phase="capture"):
            return dict(completed=32, measured=32, settings={"quota": quota, "phase": phase},
                        prompts_per_second=rate, durable_bytes=32, requests=requests)

        matched, one, four = run(100, 0), run(85, 1), run(70, 4)
        self.assertTrue(capture.check_outputs(run(100, 0, "ordinary"), matched, one, four)["performance_gate"])
        self.assertFalse(capture.check_outputs(run(110, 0, "ordinary"), matched, one, four)["performance_gate"])
        ordinary = run(100, 0, "ordinary")
        ordinary["requests"] = requests[::-1]
        with self.assertRaisesRegex(ValueError, "differ in request"):
            capture.check_outputs(ordinary, matched, one, four)

    def test_paired_replacement_preserves_group_and_split(self):
        def group(name, length):
            return [{"trajectory": name, "turn": i} for i in range(length)]

        manifest = {"splits": {"train": {"main": [group("main", 4), group("single", 1)],
                                        "reserve": [group("reserve-single", 1), group("reserve", 4)]}}}
        groups, mapping = capture.paired_groups(manifest, ["main=reserve"])
        self.assertEqual(mapping, {"main": "reserve"})
        self.assertEqual([(g[0]["trajectory"], g[0]["split"], len(g)) for g in groups],
                         [("reserve", "train", 4), ("single", "train", 1)])


if __name__ == "__main__":
    unittest.main()
