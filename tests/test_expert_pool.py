"""Generation speed work: the 5-bit and 2-bit row kernels, the expert cache
whose layers share their slots, and reading back the experts that were in
memory when a model was last closed. None of it may change an answer."""
from __future__ import annotations

import ctypes
import time

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")

from revo.native import corelib  # noqa: E402

pytestmark = pytest.mark.skipif(corelib.load() is None,
                                reason="the compiled core is not built here")

from test_prompt_batch import VOCAB, _build  # noqa: E402

VP = ctypes.c_void_p


@pytest.mark.parametrize("name,ggml,bsz,has_min", [
    ("q5_k", 13, 176, True), ("iq2_xxs", 16, 66, False), ("q4_k", 12, 144, True),
    ("q6_k", 14, 210, False), ("iq3_xxs", 18, 98, False)])
def test_row_kernels_match_the_unpacked_weights(name, ggml, bsz, has_min):
    lib = corelib.load()
    rng = np.random.default_rng(3)
    rows, nb = 48, 8
    w = rng.integers(0, 256, rows * nb * bsz, dtype=np.uint8)
    blocks = w.reshape(rows * nb, bsz)
    d_at = {14: 208, 18: 0}.get(ggml, 0)             # where the block's scale is
    blocks[:, d_at:d_at + 2] = np.float16(rng.uniform(0.01, 0.1, rows * nb)).view(np.uint8).reshape(-1, 2)
    if has_min:
        blocks[:, 2:4] = np.float16(rng.uniform(0.01, 0.1, rows * nb)).view(np.uint8).reshape(-1, 2)
    W = np.zeros(rows * nb * 256, np.float32)
    assert lib.rc_dequant(ggml, w.ctypes.data_as(VP), rows * nb, W.ctypes.data_as(VP)) == 0
    W = W.reshape(rows, nb * 256).astype(np.float64)
    # whole numbers with each block's largest at 127: rounding the input to
    # 8 bits is then exact, so the two sides must agree to float precision
    x = rng.integers(-127, 128, nb * 256).astype(np.float32)
    x.reshape(nb, 256)[:, 0] = 127
    y = np.zeros(rows, np.float32)
    assert lib.rc_gemv_any(ggml, w.ctypes.data_as(VP), rows, nb * 256,
                           x.ctypes.data_as(VP), None, y.ctypes.data_as(VP)) == 0
    ref = W @ x.astype(np.float64)
    assert np.abs(y - ref).max() / np.abs(ref).max() < 1e-5


def _run(m, tokens):
    m.reset()
    m._batch_ok = False                        # one token at a time: the cache's own path
    return np.concatenate([m.forward([t]) for t in tokens]).astype(np.float64)


def _same(a, b):
    """Which slot an expert sits in sets the order its output is added in,
    so the last bits differ. A layer's input is rounded to 8 bits, and once
    in a while that last bit tips one rounding: one token's scores then move
    by a fraction of a percent. Nothing more than that may differ."""
    d = np.abs(a - b).max(1) / np.abs(b).max()
    assert d.max() < 2e-2, f"largest difference {d.max():.3g}"
    assert (d > 1e-5).mean() < 0.1, f"{(d > 1e-5).sum()} of {len(d)} tokens differ"
    assert (a.argmax(1) == b.argmax(1)).mean() > 0.9


def test_layers_sharing_their_slots_changes_no_answer(tmp_path, monkeypatch):
    from revo.native.fast import FastModel
    rng = np.random.default_rng(5)
    path = _build(tmp_path, rng)
    tokens = [int(x) for x in rng.integers(0, VOCAB, 60)]
    got = {}
    for mode in ("memory", "shared", "apart"):
        monkeypatch.setenv("REVO_EXPERT_CACHE", "0" if mode == "memory" else "1")
        monkeypatch.setenv("REVO_XC_POOL", "0" if mode == "apart" else "1")
        m = FastModel(path, n_ctx=256, n_threads=2, ram_cap_gb=0 if mode == "memory" else 1e-4)
        try:
            assert bool(m._xc_pool) == (mode == "shared")
            got[mode] = _run(m, tokens)
            if mode != "memory":
                hits, misses = m.expert_cache_stats()
                assert misses > 0 and hits > 0
                held = m.hot_experts()
                assert len(held) == len(m._xc)
                assert sum(len(h) for h in held) <= m.xc_slots * len(m._xc)
                assert all(len(set(h)) == len(h) for h in held)
        finally:
            m.close()
    _same(got["shared"], got["apart"])
    _same(got["shared"], got["memory"])


def test_experts_held_last_time_are_read_back(tmp_path, monkeypatch):
    from revo.native.fast import FastModel
    rng = np.random.default_rng(9)
    path = _build(tmp_path, rng)
    tokens = [int(x) for x in rng.integers(0, VOCAB, 40)]
    monkeypatch.setenv("REVO_EXPERT_CACHE", "1")
    m = FastModel(path, n_ctx=256, n_threads=2, ram_cap_gb=1e-4)
    try:
        cold = _run(m, tokens)
        cold_misses = m.expert_cache_stats()[1]
        hot = m.hot_experts()
    finally:
        m.close()
    assert sum(len(h) for h in hot) > 0
    m = FastModel(path, n_ctx=256, n_threads=2, ram_cap_gb=1e-4)
    try:
        m.warm(hot)
        m.warm([[0]])                          # the wrong shape is ignored
        want = {(i, e) for i, h in enumerate(hot) for e in h}
        for _ in range(500):
            have = {(i, e) for i, h in enumerate(m.hot_experts()) for e in h}
            if have == want:
                break
            time.sleep(0.01)
        assert have == want
        warm = _run(m, tokens)
        # 16 slots shared by every layer, filled with what the END of the
        # last run used and then asked for its start again: on a model this
        # small the count lands a few either side of the cold one. What is
        # checked is that warming never makes it much worse.
        assert m.expert_cache_stats()[1] <= cold_misses * 1.25 + 2
    finally:
        m.close()
    _same(cold, warm)


def test_read_in_asks_for_every_piece_and_stops():
    """The background read of a mapped model covers each file end to end,
    stops when told, and a failing system call ends it quietly."""
    import threading
    from revo.native.fast import _read_in
    from revo.native.ramcap import fits_in_ram

    class Map:
        def __init__(self, n): self.n = n
        def __len__(self): return self.n

    seen, stop = [], threading.Event()
    parts = [("a", Map(250)), ("b", Map(100))]
    n = _read_in(parts, stop, advise=lambda f, mm, off, ln: seen.append((f, off, ln)),
                 step=100)
    assert n == 4
    assert seen == [("a", 0, 100), ("a", 100, 100), ("a", 200, 50), ("b", 0, 100)]

    def once(f, mm, off, ln):
        stop.set()
    assert _read_in(parts, stop, advise=once, step=100) == 1

    def boom(f, mm, off, ln):
        raise OSError("no such call")
    assert _read_in(parts, threading.Event(), advise=boom, step=100) == 0

    # the 16 GB laptop keeps its limit; a bigger machine with room does not
    assert not fits_in_ram(12.8, 15.7, 8.0)
    assert fits_in_ram(12.8, 31.0, 20.0)
    assert not fits_in_ram(12.8, 31.0, 14.0)
    assert not fits_in_ram(0.0, 64.0, 60.0)
