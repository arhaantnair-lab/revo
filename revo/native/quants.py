"""Dequantisation of GGML block formats into float32, vectorised in numpy.

Every layout here is transcribed from ggml-common.h and ggml-quants.c. The
block structures are fixed on disk, so the comments give the C struct beside
each one: if a field order looks arbitrary, it is because the file says so.

These run once per tensor at load time, not per token. That is the whole
reason a pure-numpy engine is viable at all -- dequantising in the hot loop
would be hopeless in Python, but paying it once and then letting BLAS do the
matmuls puts the per-token cost back where it belongs, on memory bandwidth.
"""
from __future__ import annotations

import numpy as np

from .gguf_file import (BF16, F16, F32, Q4_0, Q4_1, Q4_K, Q5_0, Q5_1, Q5_K,
                        Q6_K, Q8_0, QK_K, MXFP4, TYPE_NAMES)


def _blocks(raw: np.ndarray, nbytes: int) -> np.ndarray:
    """Reshape a flat byte buffer into (n_blocks, nbytes)."""
    if raw.size % nbytes:
        raise ValueError(f"{raw.size} bytes is not a multiple of {nbytes}")
    return raw.reshape(-1, nbytes)


def _f16(b: np.ndarray) -> np.ndarray:
    """Read little-endian float16 from a (n, 2) uint8 view."""
    return b.copy().view(np.float16).astype(np.float32).reshape(b.shape[0], -1)


# ---------------------------------------------------------------------------
# trivial types
# ---------------------------------------------------------------------------
def _dq_f32(raw: np.ndarray) -> np.ndarray:
    return raw.copy().view(np.float32)


def _dq_f16(raw: np.ndarray) -> np.ndarray:
    return raw.copy().view(np.float16).astype(np.float32)


def _dq_bf16(raw: np.ndarray) -> np.ndarray:
    # bfloat16 is the top 16 bits of a float32, so widen rather than convert.
    u16 = raw.copy().view(np.uint16).astype(np.uint32)
    return (u16 << 16).view(np.float32)


# ---------------------------------------------------------------------------
# legacy 32-element blocks
# ---------------------------------------------------------------------------
def _dq_q8_0(raw: np.ndarray) -> np.ndarray:
    # struct { half d; int8 qs[32]; }
    b = _blocks(raw, 34)
    d = _f16(b[:, 0:2])
    qs = b[:, 2:34].view(np.int8).astype(np.float32)
    return (qs * d).reshape(-1)


def _dq_q4_0(raw: np.ndarray) -> np.ndarray:
    # struct { half d; uint8 qs[16]; }  two nibbles per byte, low half first
    b = _blocks(raw, 18)
    d = _f16(b[:, 0:2])
    qs = b[:, 2:18]
    lo = (qs & 0x0F).astype(np.float32) - 8.0
    hi = (qs >> 4).astype(np.float32) - 8.0
    return (np.concatenate([lo, hi], axis=1) * d).reshape(-1)


def _dq_q4_1(raw: np.ndarray) -> np.ndarray:
    # struct { half d; half m; uint8 qs[16]; }
    b = _blocks(raw, 20)
    d = _f16(b[:, 0:2])
    m = _f16(b[:, 2:4])
    qs = b[:, 4:20]
    lo = (qs & 0x0F).astype(np.float32)
    hi = (qs >> 4).astype(np.float32)
    return (np.concatenate([lo, hi], axis=1) * d + m).reshape(-1)


def _q5_high_bits(qh4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unpack the 5th bit of each of 32 quants from a 4-byte field."""
    qh = qh4.copy().view(np.uint32).reshape(-1, 1)
    idx = np.arange(32, dtype=np.uint32).reshape(1, 32)
    bits = ((qh >> idx) & 1).astype(np.uint8)
    return bits[:, :16], bits[:, 16:]


def _dq_q5_0(raw: np.ndarray) -> np.ndarray:
    # struct { half d; uint8 qh[4]; uint8 qs[16]; }
    b = _blocks(raw, 22)
    d = _f16(b[:, 0:2])
    b_lo, b_hi = _q5_high_bits(b[:, 2:6])
    qs = b[:, 6:22]
    lo = ((qs & 0x0F) | (b_lo << 4)).astype(np.float32) - 16.0
    hi = ((qs >> 4) | (b_hi << 4)).astype(np.float32) - 16.0
    return (np.concatenate([lo, hi], axis=1) * d).reshape(-1)


def _dq_q5_1(raw: np.ndarray) -> np.ndarray:
    # struct { half d; half m; uint8 qh[4]; uint8 qs[16]; }
    b = _blocks(raw, 24)
    d = _f16(b[:, 0:2])
    m = _f16(b[:, 2:4])
    b_lo, b_hi = _q5_high_bits(b[:, 4:8])
    qs = b[:, 8:24]
    lo = ((qs & 0x0F) | (b_lo << 4)).astype(np.float32)
    hi = ((qs >> 4) | (b_hi << 4)).astype(np.float32)
    return (np.concatenate([lo, hi], axis=1) * d + m).reshape(-1)


# ---------------------------------------------------------------------------
# k-quants: 256-element super-blocks
# ---------------------------------------------------------------------------
def _scale_min_k4(scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unpack eight 6-bit scales and eight 6-bit mins from 12 bytes.

    Transcribed from get_scale_min_k4: the first four pairs sit in the low six
    bits of bytes 0-7, and the last four are split, taking four low bits from
    bytes 8-11 and two high bits from bytes 0-7.
    """
    q = scales.astype(np.uint8)
    sc = np.empty((q.shape[0], 8), dtype=np.uint8)
    mn = np.empty((q.shape[0], 8), dtype=np.uint8)
    sc[:, 0:4] = q[:, 0:4] & 63
    mn[:, 0:4] = q[:, 4:8] & 63
    sc[:, 4:8] = (q[:, 8:12] & 0x0F) | ((q[:, 0:4] >> 6) << 4)
    mn[:, 4:8] = (q[:, 8:12] >> 4) | ((q[:, 4:8] >> 6) << 4)
    return sc, mn


def _dq_q4_k(raw: np.ndarray) -> np.ndarray:
    # struct { half d; half dmin; uint8 scales[12]; uint8 qs[128]; }
    b = _blocks(raw, 144)
    n = b.shape[0]
    d = _f16(b[:, 0:2])
    dmin = _f16(b[:, 2:4])
    sc, mn = _scale_min_k4(b[:, 4:16])
    qs = b[:, 16:144].reshape(n, 4, 32)      # four 64-element groups

    # Each group of 64 uses two scale/min pairs: low nibbles then high nibbles.
    scf = (d * sc.astype(np.float32)).reshape(n, 8)
    mnf = (dmin * mn.astype(np.float32)).reshape(n, 8)
    lo = (qs & 0x0F).astype(np.float32)
    hi = (qs >> 4).astype(np.float32)

    out = np.empty((n, 8, 32), dtype=np.float32)
    out[:, 0::2, :] = lo * scf[:, 0::2, None] - mnf[:, 0::2, None]
    out[:, 1::2, :] = hi * scf[:, 1::2, None] - mnf[:, 1::2, None]
    return out.reshape(-1)


def _dq_q5_k(raw: np.ndarray) -> np.ndarray:
    # struct { half d; half dmin; uint8 scales[12]; uint8 qh[32]; uint8 qs[128]; }
    b = _blocks(raw, 176)
    n = b.shape[0]
    d = _f16(b[:, 0:2])
    dmin = _f16(b[:, 2:4])
    sc, mn = _scale_min_k4(b[:, 4:16])
    qh = b[:, 16:48]
    qs = b[:, 48:176].reshape(n, 4, 32)

    scf = (d * sc.astype(np.float32)).reshape(n, 8)
    mnf = (dmin * mn.astype(np.float32)).reshape(n, 8)

    # The fifth bit of element j of group g is bit (2g + parity) of qh[j].
    shifts = np.arange(8, dtype=np.uint8).reshape(1, 8, 1)
    bits = ((qh[:, None, :] >> shifts) & 1).astype(np.uint8)   # (n, 8, 32)

    out = np.empty((n, 8, 32), dtype=np.float32)
    lo = (qs & 0x0F)
    hi = (qs >> 4)
    q_lo = (lo | (bits[:, 0::2, :] << 4)).astype(np.float32)
    q_hi = (hi | (bits[:, 1::2, :] << 4)).astype(np.float32)
    out[:, 0::2, :] = q_lo * scf[:, 0::2, None] - mnf[:, 0::2, None]
    out[:, 1::2, :] = q_hi * scf[:, 1::2, None] - mnf[:, 1::2, None]
    return out.reshape(-1)


def _dq_q6_k(raw: np.ndarray) -> np.ndarray:
    # struct { uint8 ql[128]; uint8 qh[64]; int8 scales[16]; half d; }
    b = _blocks(raw, 210)
    n = b.shape[0]
    ql = b[:, 0:128].reshape(n, 2, 64)       # two 128-element halves
    qh = b[:, 128:192].reshape(n, 2, 32)
    sc = b[:, 192:208].view(np.int8).reshape(n, 2, 8).astype(np.float32)
    d = _f16(b[:, 208:210]).reshape(n, 1, 1)

    ql_lo = ql[:, :, 0:32]
    ql_hi = ql[:, :, 32:64]
    q1 = ((ql_lo & 0x0F) | (((qh >> 0) & 3) << 4)).astype(np.float32) - 32.0
    q2 = ((ql_hi & 0x0F) | (((qh >> 2) & 3) << 4)).astype(np.float32) - 32.0
    q3 = ((ql_lo >> 4) | (((qh >> 4) & 3) << 4)).astype(np.float32) - 32.0
    q4 = ((ql_hi >> 4) | (((qh >> 6) & 3) << 4)).astype(np.float32) - 32.0

    # Scale index is l//16, offset by 0, 2, 4, 6 for the four quarters.
    s = np.repeat(sc, 16, axis=2)            # (n, 2, 128)
    out = np.concatenate([q1 * s[:, :, 0:32], q2 * s[:, :, 32:64],
                          q3 * s[:, :, 64:96], q4 * s[:, :, 96:128]], axis=2)
    return (out * d).reshape(-1)


_FP4 = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
                dtype=np.float32)


def _dq_mxfp4(raw: np.ndarray) -> np.ndarray:
    # struct { uint8 e; uint8 qs[16]; }: 32 four-bit floats sharing a power
    # of two. The table holds twice each value, so the scale is 2^(e - 128).
    b = _blocks(raw, 17)
    d = np.ldexp(np.float32(1.0), b[:, 0:1].astype(np.int32) - 128)
    qs = b[:, 1:17]
    out = np.concatenate([_FP4[qs & 0x0F], _FP4[qs >> 4]], axis=1)
    return (out * d.astype(np.float32)).reshape(-1)


_DEQUANT = {
    MXFP4: _dq_mxfp4,
    F32: _dq_f32, F16: _dq_f16, BF16: _dq_bf16,
    Q8_0: _dq_q8_0, Q4_0: _dq_q4_0, Q4_1: _dq_q4_1,
    Q5_0: _dq_q5_0, Q5_1: _dq_q5_1,
    Q4_K: _dq_q4_k, Q5_K: _dq_q5_k, Q6_K: _dq_q6_k,
}

SUPPORTED = frozenset(_DEQUANT)


def supported(ggml_type: int) -> bool:
    return ggml_type in _DEQUANT


def dequantize(raw: np.ndarray, ggml_type: int, shape: tuple[int, ...],
               dtype=np.float32) -> np.ndarray:
    """Decode one tensor's bytes into an array of `shape`."""
    fn = _DEQUANT.get(ggml_type)
    if fn is None:
        name = TYPE_NAMES.get(ggml_type, f"type{ggml_type}")
        raise NotImplementedError(
            f"revo's native backend cannot read {name} yet; "
            f"revo's compiled engine may read it")
    flat = fn(raw)
    want = int(np.prod(shape)) if shape else 0
    if flat.size != want:
        raise ValueError(f"decoded {flat.size} elements, expected {want}")
    out = flat.reshape(shape)
    return out if dtype == np.float32 else out.astype(dtype)
