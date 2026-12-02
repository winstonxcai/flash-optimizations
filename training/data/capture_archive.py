"""Lossless, per-trajectory archives for Native latent capture.

Author: Winston Cai.
"""

from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import struct
import threading
from pathlib import Path

import numpy as np
import torch
import zstandard

LAYERS = {"dsv4": tuple(range(2, 43, 2)), "glm53": tuple(range(3, 44, 4))}
_RAW_FIELDS = ("raw", "native", "frequencies", "swa")
_CODECS = threading.local()
_DTYPE = {
    str(value): value for value in (
        torch.bool, torch.uint8, torch.int32, torch.int64,
        torch.float32, torch.bfloat16, torch.complex64,
    )
}


def tensor_bytes(value):
    return value.contiguous().view(torch.uint8).numpy().tobytes()


def compressor():
    codec = getattr(_CODECS, "zstd", None)
    if codec is None:
        codec = _CODECS.zstd = zstandard.ZstdCompressor(level=3)
    return codec


def encode(value):
    data = tensor_bytes(value)
    width = value.element_size()
    compact = value.dtype == torch.float32 and not bool(
        (np.frombuffer(data, dtype="<u4") & 65535).any()
    )
    if compact:
        data = (np.frombuffer(data, dtype="<u4") >> 16).astype("<u2").tobytes()
        width = 2
    shuffled = np.frombuffer(data, dtype=np.uint8).reshape(-1, width).T.tobytes()
    compressed = compressor().compress(shuffled)
    return (str(value.dtype), list(value.shape), compact, width,
            compressed if len(compressed) < len(data) else data, len(compressed) < len(data))


def decode(encoded):
    dtype, shape, compact, width, payload, compressed = encoded
    size = int(np.prod(shape)) * width
    if compressed:
        payload = zstandard.ZstdDecompressor().decompress(payload, max_output_size=size)
        payload = np.frombuffer(payload, dtype=np.uint8).reshape(width, -1).T.tobytes()
    if len(payload) != size:
        raise ValueError("incorrect archive tensor length")
    if compact:
        payload = (np.frombuffer(payload, dtype="<u2").astype("<u4") << 16).tobytes()
    if not payload:
        return torch.empty(shape, dtype=_DTYPE[dtype])
    return torch.frombuffer(bytearray(payload), dtype=_DTYPE[dtype]).reshape(shape)


def compare_bytes(left, right):
    return (left.dtype == right.dtype and left.shape == right.shape
            and tensor_bytes(left) == tensor_bytes(right))


def aligned_order(owner, piece, indices, mask, context):
    """Return the piece's valid row positions in owner order, preserving duplicates."""
    if compare_bytes(owner[indices], piece[indices]) and compare_bytes(owner[mask], piece[mask]):
        return None
    owner_rows = owner[indices][owner[mask]]
    piece_rows = piece[indices][piece[mask]]
    owner_sorted = owner_rows.argsort(stable=True)
    piece_sorted = piece_rows.argsort(stable=True)
    if not compare_bytes(owner_rows[owner_sorted], piece_rows[piece_sorted]):
        logical = None
        if indices == "selection" and "logical" in owner and "logical" in piece:
            logical = compare_bytes(owner["logical"].sort().values, piece["logical"].sort().values)
        raise ValueError(
            f"rank {indices} row multiset differs ({len(owner_rows)} vs {len(piece_rows)}); "
            f"same logical multiset={logical}: {context}"
        )
    return piece_sorted[owner_sorted.argsort()]


def verify_rank_rows(owner, piece, common, rank, order, context):
    if piece["eps"] != owner["eps"]:
        raise ValueError(f"rank RMSNorm epsilon mismatch: {context}")
    for key in ("raw", "logical", "native", "frequencies"):
        if key in owner:
            value = piece[key] if order is None else piece[key][order]
            if not compare_bytes(owner[key], value):
                raise ValueError(f"rank {key} bytes disagree after aligning selected rows: {context}")
    for key in ("weight", "query_frequency"):
        if key in owner and not compare_bytes(owner[key], piece[key]):
            raise ValueError(f"rank {key} bytes disagree: {context}")
    if "swa" in owner:
        swa_order = aligned_order(owner, piece, "swa_selection", "swa_valid", context)
        value = piece["swa"] if swa_order is None else piece["swa"][swa_order]
        if not compare_bytes(owner["swa"], value):
            raise ValueError(f"rank SWA bytes disagree after aligning selected rows: {context}")
        if swa_order is not None:
            common[f"rank_{rank}_swa_order"] = swa_order.argsort()
            common[f"rank_{rank}_swa_valid"] = piece["swa_valid"]


def combine(ranks, family, audit):
    if len(ranks) != 4 or [r["rank"] for r in ranks] != list(range(4)):
        raise ValueError("missing or duplicate tensor-parallel ranks")
    first = ranks[0]
    rid = first["rid"]
    if any(r["rid"] != rid or r["family"] != family or
           r["slots"].keys() != first["slots"].keys() for r in ranks):
        raise ValueError("capture rank identities or reservoir slot sets disagree")
    result = {}
    for slot in sorted(first["slots"]):
        result[slot] = {}
        for number, layer in enumerate(LAYERS[family]):
            pieces = [r["slots"][slot][layer] for r in ranks]
            owner = pieces[number % 4]
            if "raw" not in owner:
                raise ValueError(f"missing owning rank for {rid}, layer {layer}")
            common = dict(owner)
            for rank, piece in enumerate(pieces):
                context = f"{rid}, layer {layer}, owner {number % 4}, rank {rank}"
                if piece["position"] != owner["position"] or piece["scale"] != owner["scale"]:
                    raise ValueError(f"rank decode position or attention scale differs: {context}")
                if family != "dsv4" and any(
                    not compare_bytes(piece[key], owner[key]) for key in ("selection", "valid")
                ):
                    raise ValueError(f"inconsistent layer selection: {context}")
                order = aligned_order(owner, piece, "selection", "valid", context)
                if order is not None:
                    common[f"rank_{rank}_c4_order"] = order.argsort()
                    common[f"rank_{rank}_c4_valid"] = piece["valid"]
                if audit:
                    verify_rank_rows(owner, piece, common, rank, order, context)
            for key in ("q", "output", "sink", "lse"):
                if key in owner:
                    if any(p[key].shape[0] != 16 for p in pieces):
                        raise ValueError(f"wrong local head count for {rid}, layer {layer}: {key}")
                    common[key] = torch.cat([p[key] for p in pieces])
            result[slot][layer] = common
    return result


def pack(obj):
    stream = io.BytesIO()
    torch.save(obj, stream)
    return stream.getvalue()


def unpack(obj):
    return torch.load(io.BytesIO(obj), map_location="cpu", weights_only=True)


class Archive:
    """Each prompt and its referenced rows commit in a single transaction."""

    def __init__(self, root: Path, trajectory: str, *, writable=False, snapshot: Path | None = None):
        key = hashlib.sha256(trajectory.encode()).hexdigest()
        path = snapshot.resolve() if snapshot is not None else root.resolve() / f"{key}.sqlite3"
        if snapshot is not None and writable:
            raise ValueError("published snapshots are read-only")
        self.path = path
        self.db = sqlite3.connect(path if writable else f"{path.as_uri()}?mode=ro", uri=not writable)
        if writable:
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS rows (digest BLOB PRIMARY KEY, payload BLOB);
                CREATE TABLE IF NOT EXISTS prompts (rid TEXT PRIMARY KEY, receipt TEXT, checksum BLOB, payload BLOB);
            """)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.db.close()

    @staticmethod
    def _pack_row(row):
        dtype, shape, compact, width, payload, compressed = encode(row)
        metadata = json.dumps([dtype, shape, compact, width, compressed], separators=(",", ":")).encode()
        return struct.pack("<H", len(metadata)) + metadata + payload

    @staticmethod
    def _unpack_row(value):
        size, = struct.unpack_from("<H", value)
        dtype, shape, compact, width, compressed = json.loads(value[2:2 + size])
        return decode((dtype, shape, compact, width, value[2 + size:], compressed))

    def publish(self, rid, slots, receipt, *, verify=False):
        with self.db:
            manifest = {}
            for slot, layers in slots.items():
                manifest[slot] = {}
                for layer, fields in layers.items():
                    tensors, references, values = {}, {}, {}
                    for name, value in fields.items():
                        if not isinstance(value, torch.Tensor):
                            values[name] = value
                        elif name not in _RAW_FIELDS or len(value) == 0:
                            tensors[name] = encode(value)
                        else:
                            row_ids = []
                            for row in value:
                                # Frame each field so different dtypes/shapes
                                # cannot resolve to the same content identity.
                                prefix = f"{row.dtype}:{tuple(row.shape)}:".encode()
                                digest = hashlib.sha256(prefix + tensor_bytes(row)).digest()
                                row_ids.append(digest)
                            for row, digest in zip(value, row_ids, strict=True):
                                if self.db.execute("SELECT 1 FROM rows WHERE digest=?", (digest,)).fetchone():
                                    continue
                                self.db.execute("INSERT INTO rows VALUES (?, ?)", (digest, self._pack_row(row)))
                            references[name] = row_ids
                    manifest[slot][layer] = (tensors, references, values)
            payload = pack(manifest)
            checksum = hashlib.sha256(payload).digest()
            self.db.execute(
                "INSERT INTO prompts VALUES (?, ?, ?, ?)", (rid, json.dumps(receipt), checksum, payload)
            )
            if verify:
                restored = self.read(rid)
                for slot, layers in slots.items():
                    for layer, fields in layers.items():
                        for name, value in fields.items():
                            actual = restored[slot][layer][name]
                            matches = (
                                compare_bytes(value, actual) if isinstance(value, torch.Tensor)
                                else value == actual
                            )
                            if not matches:
                                raise ValueError(f"archive round-trip mismatch for {rid}/{layer}/{name}")

    def receipt(self, rid, expected):
        record = self.db.execute(
            "SELECT receipt, checksum, payload FROM prompts WHERE rid=?", (rid,)
        ).fetchone()
        if record is None:
            return None
        receipt, checksum, payload = record
        if hashlib.sha256(payload).digest() != checksum:
            raise ValueError(f"corrupt archive manifest for {rid}")
        actual = json.loads(receipt)
        if any(actual.get(key) != value for key, value in expected.items()):
            raise ValueError(f"existing archive for {rid} has different sources or execution settings")
        return actual

    def read(self, rid, only_layer=None):
        if self.receipt(rid, {}) is None:
            raise KeyError(rid)
        payload, = self.db.execute("SELECT payload FROM prompts WHERE rid=?", (rid,)).fetchone()
        columns = unpack(payload)
        result = {}
        for slot, layers in columns.items():
            result[slot] = {}
            for layer, (tensors, references, values) in layers.items():
                if only_layer is not None and layer != only_layer:
                    continue
                for name, item in tensors.items():
                    values[name] = decode(item)
                for name, row_ids in references.items():
                    rows = []
                    for digest in row_ids:
                        record = self.db.execute("SELECT payload FROM rows WHERE digest=?", (digest,)).fetchone()
                        if record is None:
                            raise ValueError(f"missing referenced row for {rid}/{layer}/{name}")
                        row = self._unpack_row(record[0])
                        prefix = f"{row.dtype}:{tuple(row.shape)}:".encode()
                        if hashlib.sha256(prefix + tensor_bytes(row)).digest() != digest:
                            raise ValueError(f"corrupt referenced row for {rid}/{layer}/{name}")
                        rows.append(row)
                    values[name] = torch.stack(rows)
                result[slot][layer] = values
        return result
