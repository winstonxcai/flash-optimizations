"""CPU reader and numerical checks for V4 and GLM Native archives.

Author: Winston Cai.
"""

from __future__ import annotations

from pathlib import Path

import torch

from training.losses import packed_rows, rounded_output

from .capture_archive import compare_bytes


def v4_reference(runner):
    import importlib.util

    spec = importlib.util.spec_from_file_location("capture_calibration", runner)
    math = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(math)
    ref = math.reference()
    return math, ref


def v4_state(record, math):
    """Adapt the archived V4 state to the maintained scorer training loss."""
    decode = getattr(math, "decode_baseline", None) or math.decode_native
    swa = decode(record["swa"])
    native = torch.cat((swa, decode(record["native"])))
    target = rounded_output(math, record["output"].float(), record["query_frequency"])
    return {
        "raw": record["raw"],
        "weight": record["weight"],
        "eps": record["eps"],
        "freq": record["frequencies"],
        "query_freq": record["query_frequency"],
        "q": record["q"].float(),
        "sink": record["sink"].float(),
        "scale": record["scale"],
        "swa": swa,
        "target": target,
        "reference_squared_norm": float(target.square().sum()),
    }, native


def glm_rows(record, mask=None):
    raw = record["raw"]
    if mask is not None:
        raw = raw.masked_fill(~mask, 0)
    x = raw.float()
    normalized = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + record["eps"])
    # GLM's fused RMSNorm multiplies FP32 values and stores BF16.
    return (normalized * record["weight"].float()).to(torch.bfloat16).to(torch.float8_e4m3fn)


def glm_attention(record, rows):
    q = record["q"].to(torch.float8_e4m3fn).float()
    kv = rows.float()
    scores = (q @ kv.T) * record["scale"]
    return (scores.softmax(-1) @ kv).to(torch.bfloat16).float()


def mask_for(raw, keep):
    order = raw.abs().float().argsort(dim=-1, stable=True)
    return torch.ones_like(raw, dtype=torch.bool).scatter_(-1, order[:, :512 - keep], False)


def v4_audit_attention(record, state, c4_rows, math):
    """Replay heads against each rank's own order using the byte-verified rows."""
    outputs, lses = [], []
    for rank in range(4):
        heads = slice(rank * 16, (rank + 1) * 16)
        c4_order = record.get(f"rank_{rank}_c4_order")
        swa_order = record.get(f"rank_{rank}_swa_order")
        c4 = c4_rows if c4_order is None else c4_rows[c4_order]
        swa = state["swa"] if swa_order is None else state["swa"][swa_order]
        output, _, lse = math.attention(
            state["q"][heads], torch.cat((swa, c4)), state["sink"][heads], state["scale"],
        )
        outputs.append(output)
        lses.append(lse)
    return torch.cat(outputs), torch.cat(lses)


def validate(record, family, reference=None):
    """Use actual Native targets and require the existing output tolerance."""
    if record["q"].shape != (64, 512) or record["output"].shape != (64, 512):
        raise ValueError("incomplete query/output geometry")
    if not bool(torch.isfinite(record["q"]).all() and torch.isfinite(record["output"]).all()):
        raise ValueError("non-finite capture")
    if len(record["raw"]) != int(record["valid"].sum()):
        raise ValueError("raw rows and sparse selection disagree")
    outputs = {}
    if family == "dsv4":
        math, ref = reference
        state, native_rows = v4_state(record, math)
        baseline, lse = v4_audit_attention(record, state, native_rows[len(state["swa"]):], math)
        if "lse" in record:
            torch.testing.assert_close(lse, record["lse"].float(), atol=0.01, rtol=0)
        for keep in (192, 256):
            raw = state["raw"]
            packed = packed_rows(
                math, ref, raw, mask_for(raw, keep), state["weight"], state["eps"],
                state["freq"], retained_features=keep,
            )
            value, _ = v4_audit_attention(record, state, packed, math)
            outputs[keep] = rounded_output(math, value, state["query_freq"])
        target = state["target"]
    else:
        native_rows = glm_rows(record)
        native = record.get("native")
        if native is not None and not compare_bytes(native, native_rows.view(torch.uint8)):
            raise ValueError("GLM reference did not regenerate the Native FP8 bytes")
        baseline = glm_attention(record, native_rows)
        for keep in (192, 256):
            outputs[keep] = glm_attention(record, glm_rows(record, mask_for(record["raw"], keep)))
        target = record["output"].float()
    torch.testing.assert_close(baseline, record["output"].float(), atol=0.02, rtol=0.02)
    norm = target.norm()
    if not torch.isfinite(norm) or norm <= 0:
        raise ValueError("invalid Native target norm")
    return {keep: float((value - target).norm() / norm) for keep, value in outputs.items()}


def iterate_v4_layer(root, prompts, layer, math):
    """Yield one training state at a time from the canonical archive."""
    from .capture_archive import Archive

    for prompt in prompts:
        snapshot = Path(root) / prompt["archive"] if "archive" in prompt else None
        with Archive(root, prompt["trajectory"], snapshot=snapshot) as archive:
            for layers in archive.read(prompt["rid"], only_layer=layer).values():
                state, _ = v4_state(layers[layer], math)
                split = prompt["split"]
                yield dict(state, rid=prompt["rid"], split=split, role=split,
                           ordinal=layers[layer]["position"])
