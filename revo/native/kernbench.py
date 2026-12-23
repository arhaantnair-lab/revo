"""How fast the core's hand-written kernels are on this machine, against the
plain C they replace. Needs no model: the matrices are random bits.

    python -m revo.native.kernbench            # every core
    python -m revo.native.kernbench --threads 1

For each kind of work it times the same product with the kernels on and
with them off (as REVO_SIMD=0 / REVO_NEON=0 would leave them), and prints
both and the ratio. The first thing to run on a processor the kernels have
not been run on before: `revo doctor` says whether they are right, this says
what they are worth.
"""
from __future__ import annotations

import argparse
import ctypes
import time

import numpy as np

from . import corelib

# (name, matrix type, rows, columns): a 30B-class layer's worth of each
ROWS = [("Q4_K", 12, 2048, 4096), ("Q5_K", 13, 2048, 4096), ("Q6_K", 14, 2048, 4096),
        ("IQ2_XXS", 16, 2048, 4096), ("IQ2_XS", 17, 2048, 4096), ("IQ2_S", 22, 2048, 4096),
        ("IQ3_XXS", 18, 2048, 4096), ("IQ3_S", 21, 2048, 4096), ("IQ4_XS", 23, 2048, 4096)]
SCALE_AT = {12: (0, 2), 13: (0, 2), 14: (208,)}


def _matrix(lib, rng, typ, rows, cols):
    a = rng.integers(0, 256, (rows * cols // 256, lib.rc_block_bytes(typ)), dtype=np.uint8)
    d = np.float16(0.004).tobytes()
    for p in SCALE_AT.get(typ, (0,)):
        a[:, p], a[:, p + 1] = d[0], d[1]
    return np.ascontiguousarray(a.reshape(-1))


def _time(fn, seconds=0.25):
    fn()
    best, n, t_end = float("inf"), 0, time.perf_counter() + seconds
    while time.perf_counter() < t_end or n < 5:
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
        n += 1
    return best


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--threads", type=int, default=0, help="0 = what the core chose")
    args = ap.parse_args(argv)
    lib = corelib.load()
    if lib is None:
        print("the core could not be built:", corelib.error())
        return 1
    print(corelib.describe())
    print(corelib.simd_line())
    if lib.rc_kernels() == 0:
        print("this build has no hand-written kernels to time")
        return 0
    if args.threads > 0:
        lib.rc_set_threads(args.threads)
    lib.rc_gemv_any.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
                                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    rng = np.random.default_rng(0)
    jobs = []
    for name, typ, rows, cols in ROWS:
        w = _matrix(lib, rng, typ, rows, cols)
        x = rng.standard_normal(cols).astype(np.float32)
        y = np.zeros(rows, np.float32)
        jobs.append((name, rows * cols, "weights",
                     lambda typ=typ, w=w, rows=rows, cols=cols, x=x, y=y:
                     lib.rc_gemv_any(typ, w.ctypes.data, rows, cols, x.ctypes.data, None,
                                     y.ctypes.data)))
    wf = rng.standard_normal((1024, 4096)).astype(np.float32)
    xf = rng.standard_normal(4096).astype(np.float32)
    yf = np.zeros(1024, np.float32)
    jobs.append(("float32", wf.size, "weights",
                 lambda: lib.rc_gemv_any(-1, wf.ctypes.data, 1024, 4096, xf.ctypes.data, None,
                                         yf.ctypes.data)))
    T, nh, nkv, hd = 4000, 16, 4, 128
    kf = rng.standard_normal((T + 1, nkv, hd)).astype(np.float32)
    K = np.zeros((T + 1, nkv, hd), np.int16)
    ks = np.zeros((T + 1, nkv), np.float32)
    lib.rc_quant_rows(kf.ctypes.data, (T + 1) * nkv, hd, K.ctypes.data, ks.ctypes.data)
    q = rng.standard_normal((1, nh, hd)).astype(np.float32)
    out = np.zeros((1, nh, hd), np.float32)
    jobs.append((f"attention, {T} tokens back", T * nh * hd * 2, "values",
                 lambda: lib.rc_attn(q.ctypes.data, K.ctypes.data, ks.ctypes.data, K.ctypes.data,
                                     ks.ctypes.data, T, 1, nh, nkv, hd, ctypes.c_float(0.09),
                                     out.ctypes.data)))
    print(f"{lib.rc_get_threads()} threads; millions a second, kernels on / off")
    try:
        for name, count, unit, fn in jobs:
            lib.rc_simd_enable(1)
            on = _time(fn)
            lib.rc_simd_enable(0)
            off = _time(fn)
            print(f"  {name:28s} {count / on / 1e6:9.0f} / {count / off / 1e6:7.0f} M {unit}/s"
                  f"   {off / on:5.1f}x")
    finally:
        lib.rc_simd_enable(1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
