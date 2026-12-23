"""Small products run straight through the compiled core, each one resting on
one of its hand-written kernels. tests/test_simd.py runs them in the build
under test and, with `python simd_ops.py out.npz`, in another process -- the
portable build, when REVO_CORE_PORTABLE=1 is set -- and compares the two.
The inputs are the same every time."""
from __future__ import annotations

import ctypes
import sys

import numpy as np

# where each format keeps its half-float scales
SCALE_AT = {12: (0, 2), 13: (0, 2), 14: (208,), 10: (80, 82), 11: (108,),
            16: (0,), 17: (0,), 18: (0,), 21: (0,), 22: (0,), 23: (0,), 19: (0,),
            2: (0,), 6: (0,), 8: (0,), 20: (0,)}
ROW_KERNEL = {10: "row_q2_k", 11: "row_q3_k", 12: "row_q4_k", 13: "row_q5_k",
              14: "row_q6_k", 19: "row_iq1_s", 29: "row_iq1_m", 16: "row_iq2_xxs",
              17: "row_iq2_xs", 22: "row_iq2_s", 18: "row_iq3_xxs", 21: "row_iq3_s",
              23: "row_iq4_xs", 2: "row_q4_0", 6: "row_q5_0", 8: "row_q8_0",
              20: "row_iq4_nl", 39: "row_mxfp4"}


def matrix(lib, rng, typ: int, rows: int, cols: int) -> np.ndarray:
    """Random blocks of a format: any bits are a valid block, except that
    the scales are set to ordinary numbers."""
    per = lib.rc_block_elems(typ)
    a = rng.integers(0, 256, (rows * cols // per, lib.rc_block_bytes(typ)), dtype=np.uint8)
    d = np.float16(0.004).tobytes()
    for p in SCALE_AT.get(typ, ()):
        a[:, p], a[:, p + 1] = d[0], d[1]
    if typ == 29:                       # IQ1_M: the scale is spread over four nibbles
        a[:, 55] = (a[:, 55] & 0x0F) | 0x30
    if typ == 39:                       # MXFP4: one byte, a power of two
        a[:, 0] = 120 + (a[:, 0] & 15)
    return np.ascontiguousarray(a.reshape(-1))


def _inputs(rng, cols: int):
    xs = []
    for scale in (1e-3, 1.0, 40.0):
        x = (rng.standard_normal(cols) * scale).astype(np.float32)
        x[rng.integers(0, cols, 5)] = 0.0
        xs.append(x)
    return xs


def gemv(lib, typ: int) -> np.ndarray:
    """A matrix of one format times three vectors: its row kernel."""
    lib.rc_gemv_any.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int64,
                                ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p,
                                ctypes.c_void_p]
    rng = np.random.default_rng(1000 + typ)
    rows = 37
    cols = 2880 if lib.rc_block_elems(typ) == 32 else 1024
    w = matrix(lib, rng, typ, rows, cols)
    out = []
    for x in _inputs(rng, cols):
        y = np.zeros(rows, np.float32)
        assert lib.rc_gemv_any(typ, w.ctypes.data, rows, cols, x.ctypes.data, None,
                               y.ctypes.data) == 0
        out.append(y)
    return np.stack(out)


def gemv_float(lib) -> np.ndarray:
    """An unquantised matrix: the float dot product."""
    lib.rc_gemv_any.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int64,
                                ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p,
                                ctypes.c_void_p]
    rng = np.random.default_rng(7)
    out = []
    for rows, cols in ((5, 1), (9, 7), (33, 100), (17, 1031)):
        w = rng.standard_normal((rows, cols)).astype(np.float32)
        x = rng.standard_normal(cols).astype(np.float32)
        y = np.zeros(rows, np.float32)
        assert lib.rc_gemv_any(-1, w.ctypes.data, rows, cols, x.ctypes.data, None,
                               y.ctypes.data) == 0
        out.append(y)
    return np.concatenate(out)


def gemv_k(lib, typ: int, K: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """One matrix against K vectors in one pass, and each on its own."""
    rng = np.random.default_rng(2000 + typ)
    rows, cols = 21, 768
    w = matrix(lib, rng, typ, rows, cols)
    x = np.ascontiguousarray(np.stack(_inputs(rng, cols)[:K]))
    y = np.zeros((K, rows), np.float32)
    lib.rc_gemv_k.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
                              ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    assert lib.rc_gemv_k(typ, w.ctypes.data, rows, cols, K, x.ctypes.data, None,
                         y.ctypes.data) == 0
    one = np.zeros((K, rows), np.float32)
    for j in range(K):
        assert lib.rc_gemv_any(typ, w.ctypes.data, rows, cols, x[j].ctypes.data, None,
                               one[j].ctypes.data) == 0
    return y, one


def attention(lib) -> np.ndarray:
    """Attention over a cache of 70 tokens: scores, softmax, mixing values."""
    rng = np.random.default_rng(11)
    T, n, n_head, n_kv, hd = 70, 3, 4, 2, 64
    kf = rng.standard_normal((T + n, n_kv, hd)).astype(np.float32)
    vf = rng.standard_normal((T + n, n_kv, hd)).astype(np.float32)
    K = np.zeros((T + n, n_kv, hd), np.int16); ks = np.zeros((T + n, n_kv), np.float32)
    V = np.zeros((T + n, n_kv, hd), np.int16); vs = np.zeros((T + n, n_kv), np.float32)
    lib.rc_quant_rows(kf.ctypes.data, (T + n) * n_kv, hd, K.ctypes.data, ks.ctypes.data)
    lib.rc_quant_rows(vf.ctypes.data, (T + n) * n_kv, hd, V.ctypes.data, vs.ctypes.data)
    q = rng.standard_normal((n, n_head, hd)).astype(np.float32)
    out = np.zeros((n, n_head, hd), np.float32)
    assert lib.rc_attn(q.ctypes.data, K.ctypes.data, ks.ctypes.data, V.ctypes.data,
                       vs.ctypes.data, T, n, n_head, n_kv, hd, ctypes.c_float(0.125),
                       out.ctypes.data) == 0
    return out


def model_scores(path) -> np.ndarray:
    """A small quantised model generating: its scores for the next token at
    twelve positions, each token through every layer on its own."""
    from revo.native.fast import FastModel
    rng = np.random.default_rng(5)
    m = FastModel(str(path), n_ctx=64)
    try:
        m._batch_ok = False                 # one token at a time, as generating does
        tokens = rng.integers(0, 64, 12).tolist()
        return np.stack([np.asarray(m.forward([t]), dtype=np.float32).reshape(-1)
                         for t in tokens])
    finally:
        m.close()


def everything(lib) -> dict:
    res = {f"gemv_{t}": gemv(lib, t) for t in ROW_KERNEL}
    res["gemv_float"] = gemv_float(lib)
    for t in (12, 13, 14):
        res[f"gemv_k_{t}"] = gemv_k(lib, t)[0]
    res["attention"] = attention(lib)
    return res


if __name__ == "__main__":
    from revo.native import corelib
    lib = corelib.load()
    assert lib is not None, corelib.error()
    res = everything(lib)
    if len(sys.argv) > 2:
        res["model"] = model_scores(sys.argv[2])
    np.savez(sys.argv[1], kernels=np.int32(lib.rc_kernels()), **res)
