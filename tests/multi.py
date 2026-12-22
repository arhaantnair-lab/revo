"""Proof that a model's pass over several tokens is its passes over one.

check_multi(path, vocab) loads the model file twice and, for K = 2, 3 and 4:

  * decodes K tokens in one pass on one copy and one by one on the other, and
    compares every score and all the running state, bit for bit
  * makes the guesses wrong from each position on, takes the right ones,
    drops the rest, and checks the model stands exactly where plain decoding
    stands, and goes on from there the same
  * takes a copy of the state, goes back to it after passes with guesses,
    and reads on: the same again

With experts, all of it is repeated with the experts read from the drive
through a cache too small to hold them (two copies of the model then hold
different experts in different slots; the numbers must not depend on it).

families.compare calls it for every architecture the family tests build, so
each one that has such a pass is covered; the ones that do not are listed in
NO_MULTI below and must say so (multi_max() == 1).
"""
from __future__ import annotations

import os

import numpy as np

# what has no pass over several tokens: several streams (Qwen4, and its
# history of n-grams), which rc_decode_k does not carry. NemoChonk has its
# own pass (tests/test_draft.py).
NO_MULTI = ("hc",)


def same_state(a, b) -> bool:
    ok = (a.pos == b.pos
          and np.array_equal(a.kq[:, :a.pos], b.kq[:, :b.pos])
          and np.array_equal(a.vq[:, :a.pos], b.vq[:, :b.pos])
          and np.array_equal(a.ks[:, :a.pos], b.ks[:, :b.pos])
          and np.array_equal(a.vs[:, :a.pos], b.vs[:, :b.pos]))
    if a.rec:
        ok = ok and np.array_equal(a.rS, b.rS) and np.array_equal(a.rconv, b.rconv)
    if a.mla:
        ok = ok and np.array_equal(a.mk[:, :a.pos], b.mk[:, :b.pos])
    return bool(ok)


def _one(path, vocab, seed, load, n_ctx=160):
    from revo.native.fast import FastModel
    rng = np.random.default_rng(seed)
    a = FastModel(path, n_ctx=n_ctx, **load)
    b = FastModel(path, n_ctx=n_ctx, **load)
    try:
        if a.hc or a._c is None:
            assert b.multi_max() == 1
            return False
        assert b.multi_max() >= 4, "this model should have a pass over several tokens"
        tok = [int(x) for x in rng.integers(0, vocab, 150)]
        a.forward(tok[:5]); b.forward(tok[:5])
        i = 5
        short = 0
        for K0 in (2, 3, 4):
            # K tokens in one pass = K passes
            for _ in range(2):
                # a model told something per position (Mistral 3's sharpening,
                # Llama 4's) takes fewer just before that changes
                K = min(K0, b.multi_max())
                short += K < K0
                want = np.concatenate([a.forward([t]) for t in tok[i:i + K]])
                got = b.decode_multi(tok[i:i + K])
                assert got.shape == want.shape
                assert b.pos == i + 1 and b.multi_pending() == K - 1
                for _ in range(K - 1):
                    b.multi_accept()
                assert b.multi_pending() == 0
                assert np.array_equal(got, want), ("scores", K, i)
                assert same_state(a, b), ("state", K, i)
                i += K
            # the first j guesses right, the rest wrong
            for j in range(K0):
                K = min(K0, b.multi_max())
                short += K < K0
                if j >= K:
                    continue
                guess = list(tok[i + 1:i + K])
                for g in range(j, K - 1):
                    guess[g] = (guess[g] + 1 + j) % vocab
                got = b.decode_multi([tok[i]] + guess)
                for _ in range(j):
                    b.multi_accept()
                want = np.concatenate([a.forward([t]) for t in tok[i:i + j + 1]])
                assert np.array_equal(got[:j + 1], want), ("taken back", K, j)
                if j < K - 1:
                    b.multi_drop()
                assert same_state(a, b), ("taken back", K, j)
                i += j + 1
                assert np.array_equal(a.forward([tok[i]]), b.forward([tok[i]])), (K, j)
                assert same_state(a, b)
                i += 1
        assert a.tokens_run == b.tokens_run and a.experts_run == b.experts_run
        assert short <= 6, "too few passes took the tokens asked for"
        # a copy of the state, passes with guesses after it, and back
        def ahead(at, n=3):               # as many as the model takes here, up to n
            return tok[at:at + min(n, b.multi_max())]
        a.snapshot(); b.snapshot()
        at = a.pos
        part = ahead(i)
        b.decode_multi(part); a.forward(tok[i:i + 1])
        if len(part) > 1:
            b.multi_accept(); a.forward(tok[i + 1:i + 2])
        b.decode_multi(ahead(b.pos))                   # left pending
        assert a.truncate(at) == b.truncate(at) == at and b.multi_pending() == 0
        assert same_state(a, b)
        part = ahead(i + 7)
        want = np.concatenate([a.forward([t]) for t in part])
        got = b.decode_multi(part)
        for _ in part[1:]:
            b.multi_accept()
        assert np.array_equal(got, want) and same_state(a, b)
        # anything that moves the model voids what is pending
        b.decode_multi(ahead(i)); a.forward([tok[i]])
        assert np.array_equal(a.forward([tok[i + 1]]), b.forward([tok[i + 1]]))
        assert b.multi_pending() == 0 and same_state(a, b)
        b.reset(); a.reset()
        assert np.array_equal(a.forward([tok[0]]), b.decode_multi(ahead(0, 2))[:1])
        return True
    finally:
        a.close(); b.close()


def check_multi(path, vocab: int, seed: int = 3, **load) -> bool:
    """True when the model has a pass over several tokens (and it was shown
    to equal passes over one); False when it has none."""
    from revo.native.fast import FastModel
    old = os.environ.get("REVO_EXPERT_CACHE")
    try:
        os.environ["REVO_EXPERT_CACHE"] = "0"
        got = _one(path, vocab, seed, load)
        if not got:
            return False
        probe = FastModel(path, n_ctx=64, **load)
        has_experts = bool(probe.n_expert)
        probe.close()
        if has_experts and "ram_cap_gb" not in load:
            os.environ["REVO_EXPERT_CACHE"] = "1"
            probe = FastModel(path, n_ctx=64, ram_cap_gb=1e-4, **load)
            on_drive = bool(probe.xc_slots)
            probe.close()
            if on_drive:
                assert _one(path, vocab, seed + 1, dict(load, ram_cap_gb=1e-4))
        return True
    finally:
        if old is None:
            os.environ.pop("REVO_EXPERT_CACHE", None)
        else:
            os.environ["REVO_EXPERT_CACHE"] = old
