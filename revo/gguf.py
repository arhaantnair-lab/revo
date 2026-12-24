"""Minimal GGUF metadata reader.

Why this exists: the planner's KV-cache maths needs block_count,
attention.head_count_kv and key_length. Hardcoding those per model is
error-prone and goes stale. GGUF puts them in a header at the start of the
file, so we can read them from a local file -- or over HTTP with a Range
request *before* downloading 12 GB -- and plan exactly.
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, BinaryIO, Optional

MAGIC = b"GGUF"

# GGUF value type enum
(U8, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64) = range(13)

_SIMPLE = {
    U8: ("<B", 1), I8: ("<b", 1), U16: ("<H", 2), I16: ("<h", 2),
    U32: ("<I", 4), I32: ("<i", 4), F32: ("<f", 4), BOOL: ("<?", 1),
    U64: ("<Q", 8), I64: ("<q", 8), F64: ("<d", 8),
}


class _Reader:
    """Reads from a stream, transparently refilling from a byte source."""

    def __init__(self, fetch, chunk: int = 1 << 20):
        self._fetch = fetch          # fetch(offset, length) -> bytes
        self._buf = b""
        self._base = 0               # file offset of buf[0]
        self._pos = 0                # absolute position
        self._chunk = chunk

    def read(self, n: int) -> bytes:
        while self._pos + n > self._base + len(self._buf):
            want = max(self._chunk, n)
            more = self._fetch(self._base + len(self._buf), want)
            if not more:
                raise EOFError("unexpected end of GGUF header")
            self._buf += more
        off = self._pos - self._base
        out = self._buf[off:off + n]
        self._pos += n
        # keep the buffer from growing without bound
        if off > (8 << 20):
            self._buf = self._buf[off:]
            self._base = self._pos
        return out

    def u32(self) -> int:
        return struct.unpack("<I", self.read(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.read(8))[0]

    def string(self) -> str:
        n = self.u64()
        if n > (16 << 20):
            raise ValueError("absurd GGUF string length")
        return self.read(n).decode("utf-8", "replace")

    def value(self, vtype: int) -> Any:
        if vtype in _SIMPLE:
            fmt, size = _SIMPLE[vtype]
            return struct.unpack(fmt, self.read(size))[0]
        if vtype == STRING:
            return self.string()
        if vtype == ARRAY:
            etype = self.u32()
            n = self.u64()
            if etype == STRING:
                # token lists can be 150k+ entries; we never need them
                if n > 4096:
                    for _ in range(n):
                        ln = self.u64()
                        self.read(ln)
                    return f"<{n} strings>"
                return [self.string() for _ in range(n)]
            if etype in _SIMPLE:
                fmt, size = _SIMPLE[etype]
                if n > 1_000_000:
                    self.read(n * size)
                    return f"<{n} values>"
                raw = self.read(n * size)
                return list(struct.unpack("<" + fmt[1] * n, raw))
            raise ValueError(f"unsupported array element type {etype}")
        raise ValueError(f"unsupported GGUF value type {vtype}")


def _parse(fetch) -> dict:
    r = _Reader(fetch)
    if r.read(4) != MAGIC:
        raise ValueError("not a GGUF file")
    version = r.u32()
    if version not in (2, 3):
        raise ValueError(f"unsupported GGUF version {version}")
    n_tensors = r.u64()
    n_kv = r.u64()
    if n_kv > 10000:
        raise ValueError("implausible GGUF kv count")
    meta: dict[str, Any] = {}
    for _ in range(n_kv):
        # A header cut short (slow link, budget spent) still tells us the
        # architecture: those keys come before the long tokenizer lists.
        try:
            key = r.string()
            vtype = r.u32()
            meta[key] = r.value(vtype)
        except Exception:
            meta["__partial"] = True
            break
    meta["__version"] = version
    meta["__n_tensors"] = n_tensors
    return meta


def read_local(path: str | Path, max_header: int = 48 << 20) -> dict:
    """Metadata from a GGUF file on disk."""
    p = Path(path)
    f: BinaryIO = p.open("rb")
    try:
        def fetch(off: int, length: int) -> bytes:
            if off > max_header:
                return b""
            f.seek(off)
            return f.read(length)
        return _parse(fetch)
    finally:
        f.close()


def read_remote(url: str, timeout: float = 15.0,
                budget_s: float = 45.0, max_requests: int = 240) -> dict:
    """Metadata over HTTP Range -- inspect a 30 GB model without downloading it.

    The parser walks the header in small reads, and a model with thousands of
    tensors needs a lot of them. A per-request timeout alone does not bound
    that: hundreds of requests at 15 s each is hours, which is exactly how this
    hung on a sharded 20 GB repo. So the whole read gets a wall-clock budget
    and a request cap, and gives up cleanly instead of blocking a command.
    """
    import time

    import httpx
    t0 = time.monotonic()
    n = 0
    with httpx.Client(timeout=timeout, follow_redirects=True) as c:
        def fetch(off: int, length: int) -> bytes:
            nonlocal n
            if off > (48 << 20):
                return b""
            if n >= max_requests or time.monotonic() - t0 > budget_s:
                # Returning empty makes _parse stop where it is; callers treat
                # a short read as "metadata unavailable", which is accurate.
                return b""
            n += 1
            # Streamed, and cut off at the bytes asked for. A server or CDN
            # that ignores Range answers 200 with the *whole file*; reading
            # `.content` there pulled a multi-gigabyte model into memory to
            # look at its first few kilobytes.
            try:
                with c.stream("GET", url, headers={
                        "Range": f"bytes={off}-{off + length - 1}"}) as r:
                    if r.status_code == 206:
                        buf = bytearray()
                        for chunk in r.iter_bytes():
                            buf += chunk
                            if len(buf) >= length:
                                break
                            # a slow server must not outlive the budget either:
                            # hand back what arrived and let the parser stop
                            if time.monotonic() - t0 > budget_s:
                                break
                        return bytes(buf[:length])
                    if r.status_code == 200 and off == 0:
                        buf = bytearray()
                        for chunk in r.iter_bytes():
                            buf += chunk
                            if len(buf) >= length:
                                break
                        return bytes(buf[:length])
                    # 200 at a non-zero offset would mean skipping `off`
                    # bytes of download to honour one read: give up instead.
                    return b""
            except Exception:
                return b""
        return _parse(fetch)


def hf_url(repo: str, path: str) -> str:
    import os
    ep = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    return f"{ep}/{repo}/resolve/main/{path}"


# ---------------------------------------------------------------------------
# normalise into the fields the planner cares about
# ---------------------------------------------------------------------------
def architecture(meta: dict) -> dict:
    """Pull the planning-relevant numbers out of raw GGUF metadata."""
    arch = meta.get("general.architecture", "qwen3")
    g = lambda k, d=0: meta.get(f"{arch}.{k}", d)  # noqa: E731

    n_layer = int(g("block_count", 0) or 0)
    n_head = g("attention.head_count", 0) or 0
    if isinstance(n_head, (list, tuple)):       # Step 3.5: one number per layer
        n_head = max(n_head, default=0)
    n_head = int(n_head)
    kv_raw = g("attention.head_count_kv", n_head)
    # hybrid models (Qwen3-Next) give a per-layer array: linear-attention layers
    # report 0 KV heads and hold no cache at all.
    if isinstance(kv_raw, (list, tuple)):
        per_layer = [int(x) for x in kv_raw]
        n_head_kv = max(per_layer) if per_layer else n_head
        attn_layers = sum(1 for x in per_layer if x > 0)
    else:
        n_head_kv = int(kv_raw or n_head or 1)
        attn_layers = n_layer

    embd = int(g("embedding_length", 0) or 0)
    head_dim = int(g("attention.key_length", 0) or 0)
    if not head_dim and n_head:
        head_dim = embd // n_head

    out = {
        "arch": arch,
        "name": meta.get("general.name", ""),
        "layers": n_layer,
        "attn_layers": attn_layers,
        "n_head": n_head,
        "n_head_kv": n_head_kv,
        "head_dim": head_dim or 128,
        "hidden": embd,
        "max_ctx": int(g("context_length", 0) or 0),
        "n_experts": int(g("expert_count", 0) or 0),
        "n_experts_used": int(g("expert_used_count", 0) or 0),
        "rope_freq_base": float(g("rope.freq_base", 0) or 0),
        "n_tensors": meta.get("__n_tensors", 0),
        "quant": meta.get("general.file_type", None),
        "size_label": meta.get("general.size_label", ""),
        "chat_template": bool(meta.get("tokenizer.chat_template")),
    }
    return out


def describe(meta: dict) -> str:
    a = architecture(meta)
    moe = (f"  MoE {a['n_experts_used']}/{a['n_experts']} experts"
           if a["n_experts"] else "  dense")
    hyb = (f"  ({a['attn_layers']}/{a['layers']} layers hold KV)"
           if a["attn_layers"] < a["layers"] else "")
    return (f"{a['name'] or a['arch']}{moe}\n"
            f"  layers {a['layers']}{hyb}  heads {a['n_head']}q/{a['n_head_kv']}kv "
            f"x{a['head_dim']}  hidden {a['hidden']}\n"
            f"  native ctx {a['max_ctx']:,}  tensors {a['n_tensors']}")
