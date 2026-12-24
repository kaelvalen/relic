"""How a part is stored: int8 rows with one fp16 scale each, and the key that opens it."""

from __future__ import annotations

import hashlib

import torch

KEYED = "key"  # beside the modules of an "int8-rows+key" record (relic.hypernetwork)


class NonFiniteAdapter(ValueError):
    """An adapter with a NaN or an infinite value; it is never stored."""


def quantize_rows(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric int8 with one fp16 absmax scale per row: (int8 values, fp16 scales).

    A row whose scale is 0 in fp16 (all zeros, or an absmax that underflows) gets the
    scale 1, so its values quantize to 0. A non-finite value raises: rounding would turn
    a NaN row into zeros.
    """
    if not bool(torch.isfinite(t).all()):
        raise NonFiniteAdapter("non-finite value in an adapter tensor")
    scale = (t.float().abs().amax(dim=1, keepdim=True) / 127.0).half().float()
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = (t.float() / scale).round().clamp(-127, 127).to(torch.int8)
    return q, scale.half()


def dequantize(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return q.float() * s.float()


def pack_int8(delta: dict) -> dict:
    """The int8 record of a trained adapter: quantize_rows applied to each tensor."""
    tensors = {}
    for n, ab in delta.items():
        qa, sa = quantize_rows(ab["A"])
        qb, sb = quantize_rows(ab["B"])
        tensors[n] = {"qA": qa, "sA": sa, "qB": qb, "sB": sb}
    return {"format": "int8-rows", "tensors": tensors}


def unpack_delta(packed: dict) -> dict:
    """The narrow fp32 adapter of a stored record."""
    if packed["format"] in ("int8-rows", "int8-rows+key"):
        return {
            n: {"A": dequantize(t["qA"], t["sA"]), "B": dequantize(t["qB"], t["sB"])}
            for n, t in packed["tensors"].items()
            if n != KEYED
        }
    raise ValueError(f"unknown adapter format {packed['format']!r}")


_DTYPES = {str(t): t for t in (torch.int8, torch.float16)}


def record_to_blob(packed: dict) -> dict:
    """A stored record as one byte buffer and an index, for writing to a file.

    torch.save frames every tensor on its own; a record has 26 of them, so one buffer
    keeps the file within a few hundred bytes of the record's size.
    """
    index, parts, offset = [], [], 0
    for n in sorted(packed["tensors"]):
        for k in sorted(packed["tensors"][n]):
            t = packed["tensors"][n][k].contiguous()
            raw = t.view(torch.uint8).reshape(-1)
            index.append((n, k, str(t.dtype), tuple(t.shape), offset))
            parts.append(raw)
            offset += raw.numel()
    blob = torch.cat(parts) if parts else torch.zeros(0, dtype=torch.uint8)
    return {"format": packed["format"], "index": index, "blob": blob}


def blob_to_record(stored: dict) -> dict:
    tensors: dict = {}
    blob = stored["blob"]
    for n, k, dtype, shape, offset in stored["index"]:
        dtype = _DTYPES[dtype]
        size = dtype.itemsize
        for dim in shape:
            size *= dim
        t = blob[offset : offset + size].clone().view(dtype).reshape(shape)
        tensors.setdefault(n, {})[k] = t
    return {"format": stored["format"], "tensors": tensors}


def framed(s: str) -> bytes:
    b = s.encode()
    return b"%d:%b" % (len(b), b)


def hash_text(h, s: str) -> None:
    h.update(framed(s))


def packed_digest(packed: dict) -> str:
    """Digest of a stored adapter record: the same record gives the same digest."""
    h = hashlib.sha256()
    hash_text(h, packed["format"])
    for n in sorted(packed["tensors"]):
        hash_text(h, n)
        for k in sorted(packed["tensors"][n]):
            t = packed["tensors"][n][k].contiguous()
            hash_text(h, f"{k}|{t.dtype}|{tuple(t.shape)}")
            h.update(t.numpy().tobytes())
    return h.hexdigest()
