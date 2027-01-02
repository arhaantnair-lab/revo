"""The vocabulary head by sketch (head.h): the words the pick is made from
must have the scores the whole head gives them, to the bit."""
import ctypes
import sys
from pathlib import Path

import numpy as np
import pytest

from revo.native import corelib
from revo.native.sampling import Sampler

sys.path.insert(0, str(Path(__file__).parent))
pytestmark = pytest.mark.skipif(corelib.load() is None, reason="the core is not built here")


class Head:
    def __init__(self, W, ty=-1):
        self.lib, self.W, self.ty = corelib.load(), W, ty
        self.V, self.E = W.shape if ty == -1 else (None, None)

    def open(self, V, E):
        self.V, self.E = V, E
        self.p = self.lib.rc_head_new(self.ty, self.W.ctypes.data, V, E)
        return self

    def mul(self, x, k=0, recent=(), mode=1):
        r = np.asarray(recent, np.int32)
        self.lib.rc_head_want(self.p, k, r.ctypes.data, r.size, mode)
        y = np.empty(self.V, np.float32)
        assert self.lib.rc_head_mul(self.p, self.ty, self.W.ctypes.data, self.V, self.E,
                                    x.ctypes.data, y.ctypes.data) == 0
        return y

    def stats(self):
        o = np.zeros(5)
        self.lib.rc_head_stats(self.p, o.ctypes.data)
        return o

    def close(self):
        self.lib.rc_head_free(self.p)


def _weights(rng, V, E):
    """Rows with a shared part and a few loud columns, as real heads have."""
    W = rng.standard_normal((V, E)).astype(np.float32) * 0.02
    W += rng.standard_normal(E).astype(np.float32) * 0.01
    W[:, rng.integers(0, E, 3)] *= 12
    return np.ascontiguousarray(W)


def _input(rng, W, near=12):
    """Something that points at a few words, as a model's last state does."""
    x = rng.standard_normal(W.shape[1]).astype(np.float32)
    for i in rng.integers(0, W.shape[0], near):
        x += W[i] / np.linalg.norm(W[i]) * np.float32(rng.uniform(6, 22))
    return np.ascontiguousarray(x, np.float32)


def _best(y, k):
    return np.sort(np.argpartition(y, y.size - k)[y.size - k:])


@pytest.mark.parametrize("V,E", [(20000, 1024), (20011, 768), (9001, 3072), (5000, 2560)])
def test_the_best_words_have_their_real_scores(V, E):
    rng = np.random.default_rng(V)
    W = _weights(rng, V, E)
    h = Head(W).open(V, E)
    for _ in range(25):
        x = _input(rng, W)
        full = h.mul(x)
        for k in (1, 20, 64):
            y = h.mul(x, k)
            b = _best(full, k)
            assert np.array_equal(b, _best(y, k))
            assert np.array_equal(full[b], y[b])
    used, rows = h.stats()[:2]
    assert used >= 60 and rows / used < 0.25 * V       # and most rows were not computed
    h.close()


def test_the_rough_scores_err_as_much_as_the_cut_assumes():
    """The cut is 5.5 widths of a bell curve. That means something only if
    the errors are one: here against the width worked out by hand."""
    rng = np.random.default_rng(3)
    V, E = 30000, 1536                                  # not a power of two
    W = _weights(rng, V, E)
    h = Head(W).open(V, E)
    zs = []
    for _ in range(6):
        x = _input(rng, W)
        full, y = h.mul(x), h.mul(x, 1)
        rough = y != full
        C = W - W[::16][:V // 16].mean(0)
        # a row's width, with the average |entry| of a turned row
        sig = np.linalg.norm(C, axis=1) * np.linalg.norm(x) * np.sqrt((np.pi / 2 - 1) / E)
        zs.append(((y - full) / sig)[rough])
    z = np.concatenate(zs)
    assert z.size > 100000
    assert abs(z.mean()) < 0.03 and 0.93 < z.std() < 1.07
    assert (np.abs(z) > 4).mean() < 2e-4 and np.abs(z).max() < 5.6
    h.close()


def test_recent_words_are_exact_and_do_not_take_up_places():
    rng = np.random.default_rng(5)
    V, E = 12000, 1024
    W = _weights(rng, V, E)
    h = Head(W).open(V, E)
    for _ in range(20):
        x = _input(rng, W, near=40)
        full = h.mul(x)
        recent = np.concatenate([np.argsort(-full)[:30], rng.integers(0, V, 20)])
        y = h.mul(x, 20, recent)
        assert np.array_equal(full[recent], y[recent])
        for seed in range(3):
            mk = lambda: Sampler(temperature=0.7, top_k=20, top_p=0.95, repeat_penalty=1.3,
                                 presence_penalty=1.0, seed=seed)
            assert mk()(full.copy(), list(recent)) == mk()(y.copy(), list(recent))
    h.close()


def test_scores_with_nothing_standing_out_are_all_computed():
    rng = np.random.default_rng(6)
    V, E = 8000, 512
    W = _weights(rng, V, E)
    h = Head(W).open(V, E)
    for x in (np.zeros(E, np.float32), np.full(E, np.nan, np.float32)):
        assert np.array_equal(h.mul(x), h.mul(x, 20), equal_nan=True)
    assert h.stats()[0] == 0
    h.close()


def test_too_small_or_unreadable_heads_get_no_sketch():
    lib = corelib.load()
    W = np.zeros((2000, 512), np.float32)
    assert not lib.rc_head_new(-1, W.ctypes.data, 500, 512)
    assert not lib.rc_head_new(-2, W.ctypes.data, 2000, 512)
    assert not lib.rc_head_new(-1, W.ctypes.data, 2000, 128)


@pytest.mark.parametrize("ty", [8, 12, 13, 14])
def test_stored_formats(ty):
    lib = corelib.load()
    rng = np.random.default_rng(ty)
    V, E = 6000, 2048
    el, bb = lib.rc_block_elems(ty), lib.rc_block_bytes(ty)
    raw = rng.integers(0, 256, (V * E // el, bb), dtype=np.uint8)
    for o in {8: (0,), 12: (0, 2), 13: (0, 2), 14: (208,)}[ty]:
        raw[:, o:o + 2] = np.full(len(raw), 0.002, np.float16).view(np.uint8).reshape(-1, 2)
    W = np.empty(V * E, np.float32)
    lib.rc_dequant(ty, raw.ctypes.data, len(raw), W.ctypes.data)
    h = Head(np.ascontiguousarray(raw), ty).open(V, E)
    for _ in range(10):
        x = _input(rng, W.reshape(V, E), near=40)   # more than the 20 asked for
        full, y = h.mul(x), h.mul(x, 20)
        b = _best(full, 20)
        assert np.array_equal(b, _best(y, 20)) and np.array_equal(full[b], y[b])
    assert h.stats()[0] > 0
    h.close()


def test_which_settings_allow_it(monkeypatch):
    """FastModel.head_for: only a short list and penalties that push down."""
    from revo.native.fast import FastModel
    m = FastModel.__new__(FastModel)
    m._c, m._gpu, m._head, m.lib = object(), None, 0, corelib.load()
    asked = []
    m.head_build = lambda: asked.append(1)
    monkeypatch.delenv("REVO_HEAD", raising=False)
    for ok, kw in [(True, {}), (True, dict(temperature=0, top_k=0)), (False, dict(top_k=0)),
                   (False, dict(top_k=100)), (False, dict(repeat_penalty=0.9)),
                   (False, dict(presence_penalty=-1)), (False, dict(repeat_last_n=-1))]:
        asked.clear()
        m.head_for(Sampler(**kw))
        assert bool(asked) == ok, kw
        assert (m._head_k > 0) == ok
    monkeypatch.setenv("REVO_HEAD", "0")
    asked.clear(); m.head_for(Sampler())
    assert not asked
