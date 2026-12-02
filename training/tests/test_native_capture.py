"""CPU checks for Native capture identity, replay and archival behavior.

Author: Winston Cai.
"""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from training.data.capture_archive import Archive, combine, compare_bytes, decode, encode
from training.data.capture_cohort import rank
from training.data.capture_replay import glm_attention, glm_rows, validate, v4_audit_attention
from training.data.run_capture import body, workload


class NativeCaptureTests(unittest.TestCase):
    def test_typed_encoding_is_byte_exact(self):
        raw = torch.Generator().manual_seed(75)
        tensors = (
            torch.randn((512, 512), generator=raw),
            torch.randn((64, 512), generator=raw).to(torch.bfloat16),
            torch.randn((128, 512), generator=raw).bfloat16().float(),
            torch.tensor([0.0, -0.0], dtype=torch.float32),
            torch.tensor([[2 + 3j, 4 + 5j]], dtype=torch.complex64),
            torch.empty((0, 512), dtype=torch.bfloat16),
        )
        for tensor in tensors:
            with self.subTest(dtype=tensor.dtype, shape=tensor.shape):
                self.assertTrue(compare_bytes(tensor, decode(encode(tensor))))

    def test_trajectory_dedup_and_partial_transaction(self):
        raw = torch.arange(1536).reshape(3, 512).float()
        frame = {0: {2: {"raw": raw[[1, 0, 1]], "position": 10}}}
        with tempfile.TemporaryDirectory() as tmp:
            with Archive(Path(tmp), "trajectory", writable=True) as store:
                store.publish("turn1", frame, {"revision": "pinned"})
                store.publish("turn2", {0: {2: {"raw": raw[[0, 1, 2]]}}}, {})
                count, = store.db.execute("SELECT COUNT(*) FROM rows").fetchone()
                self.assertEqual(count, 3)
                restored = store.read("turn1")
                self.assertTrue(compare_bytes(frame[0][2]["raw"], restored[0][2]["raw"]))
                with self.assertRaises(ValueError):
                    store.receipt("turn1", {"revision": "different"})
                with self.assertRaises(Exception):
                    store.publish("turn1", {0: {2: {"raw": torch.zeros((1, 512))}}}, {})
                count, = store.db.execute("SELECT COUNT(*) FROM rows").fetchone()
                self.assertEqual(count, 3)

    def test_glm_partial_group_duplicate_and_invalid_entries(self):
        raw = torch.randn((5, 512), generator=torch.Generator().manual_seed(166)).bfloat16()
        q = raw[0].repeat(64, 1).contiguous()
        state = {
            "raw": raw[[4, 0, 4, 2]], "q": q, "weight": torch.ones(512).bfloat16(),
            "eps": 1e-5, "scale": 256**-0.5, "selection": torch.tensor([4, 0, 4, -1, 2]),
            "valid": torch.tensor([1, 1, 1, 0, 1], dtype=torch.bool),
        }
        rows = glm_rows(state)
        state.update(native=rows.view(torch.uint8), output=glm_attention(state, rows))
        errors = validate(state, "glm53")
        self.assertEqual(errors.keys(), {192, 256})
        self.assertTrue(all(0 < error < 1 for error in errors.values()))

    def test_v4_rank_alignment_preserves_duplicates_and_native_order(self):
        physical = torch.tensor([10, 12, 12, -1])
        logical = torch.tensor([0, 2, 2])
        rows = torch.arange(3).view(-1, 1).float()
        owner = dict(
            raw=rows, logical=logical, selection=physical, valid=physical != -1,
            q=torch.zeros(16, 512), output=torch.zeros(16, 512),
            position=79_000, scale=1.0, eps=1e-6,
        )
        order = torch.tensor([1, 0, 2])
        reordered = dict(
            owner, selection=physical[[1, 0, 2, 3]], logical=logical[order], raw=rows[order],
        )
        records = [
            dict(rank=rank, rid="capture1-test", family="dsv4", slots={0: {2: value}})
            for rank, value in enumerate((owner, reordered, owner, owner))
        ]
        with patch.dict("training.data.capture_archive.LAYERS", {"dsv4": (2,)}):
            merged = combine(records, "dsv4", True)[0][2]
            torch.testing.assert_close(merged["rank_1_c4_order"], order)
            self.assertTrue(compare_bytes(merged["raw"], rows))
            self.assertEqual(merged["q"].shape, (64, 512))
            state = dict(q=merged["q"], sink=torch.zeros(64), swa=torch.empty((0, 1)), scale=1.0)
            observed = []

            def attention(q, kv, sink, scale):
                observed.append(kv.flatten().tolist())
                return q, None, sink

            v4_audit_attention(merged, state, rows, SimpleNamespace(attention=attention))
            self.assertEqual(observed, [[0, 1, 2], [1, 0, 2], [0, 1, 2], [0, 1, 2]])
            reordered["raw"] = rows
            with self.assertRaisesRegex(ValueError, "raw bytes disagree"):
                combine(records, "dsv4", True)
            reordered["selection"] = torch.tensor([12, 11, 12, -1])
            with self.assertRaisesRegex(ValueError, "row multiset differs"):
                combine(records, "dsv4", True)

    def test_history_slice_excludes_current_and_later_replies(self):
        trajectory = [{"role": role, "content": str(i)} for i, role in enumerate(
            ("system", "user", "assistant", "tool", "assistant")
        )]
        history = {"trajectory": trajectory, "trajectory_id": "t", "instance_id": "i",
                   "repo": "a/b", "tools": []}
        p1, p2 = rank(0, history, [64000, 64030])
        self.assertEqual((p1.turn, p1.message, p2.turn, p2.message), (0, 2, 1, 4))
        request = body(history, p2._asdict(), "capture1-p", "dsv4")
        self.assertEqual([m["content"] for m in request["messages"]], ["0", "1", "2", "3"])
        self.assertNotIn("max_tokens", request)
        manifest = {"audit": [p1._asdict()], "splits": {"train": {"main": [[p1._asdict(), p2._asdict()]]}}}
        self.assertEqual(workload(manifest, "full")[0][1]["turn"], 1)

    def test_shared_sampling_and_slot_lifetime(self):
        runtime = Path(__file__).resolve().parents[2] / "third_party/sglang-v0.5.22/python/sglang/srt/latent_capture.py"
        spec = importlib.util.spec_from_file_location("test_native_observer", runtime)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        self.addCleanup(sys.modules.pop, spec.name)
        spec.loader.exec_module(module)
        module._ROOT = "unused"
        observer = module.Observer.__new__(module.Observer)
        observer.max_active, observer.error, observer.requests, observer.owners = 2, None, {}, {}
        observer.invalid, observer.rank = set(), 0
        mode = SimpleNamespace(is_decode=lambda: True)
        for step in range(90, 140):
            batch = SimpleNamespace(rids=["capture1-r", "capture4-r"], positions=torch.tensor([step, step]),
                                    forward_mode=mode)
            selected = observer.choose(batch)
            self.assertIs(observer.choose(batch), selected)
            for state, slot, position, _ in selected.values():
                state.candidates[slot][2] = {"position": position}
        ranked = sorted(range(90, 140), key=lambda step: module.sample_priority("capture1-r", step))
        for quota in (1, 4):
            samples = observer.requests[f"capture{quota}-r"].candidates
            self.assertEqual({sample[2]["position"] for sample in samples.values()}, set(ranked[:quota]))
        with tempfile.TemporaryDirectory() as temp:
            observer.root = Path(temp)
            observer.release("capture1-r", finish=None)
            self.assertFalse(observer.accepts("capture1-r"))
            self.assertNotIn("capture1-r", observer.requests)
            self.assertTrue((observer.root / "capture1-r/rank-0.json").is_file())
            observer.release("capture1-r", finish="stop")
            self.assertNotIn("capture1-r", observer.invalid)


if __name__ == "__main__":
    unittest.main()
