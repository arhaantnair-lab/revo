"""Mistral 5 Nano's prompts read a layer at a time (nprompt.h) leave the model
where reading them token by token does."""
import numpy as np
import pytest

gguf = pytest.importorskip("gguf")

from revo.native import corelib  # noqa: E402

pytestmark = pytest.mark.skipif(corelib.load() is None,
                                reason="the compiled core is not built here")

import test_nemochonk as T  # noqa: E402


class Spy:
    """Stands where a drafter does: what is it told about each token?"""
    def __init__(self): self.got = []
    def advance(self, token, pos, hidden): self.got.append((token, pos, np.array(hidden)))
    def unseen(self): pass
    def truncate(self, n): pass
    def reset(self): pass
    def resize(self, n): pass
    def close(self): pass


def _read(m, tokens, more, batch):
    m.reset()
    m._batch_ok = None if batch else False
    spy = Spy()
    m.attach_drafter(spy)
    got = [m.forward(tokens)]
    assert m._batch_ok is batch and m.pos == len(tokens)
    state = [np.array(a, np.float64) for a in list(m.rconv) + list(m.rS)]
    got += [m.forward([t]) for t in more]
    return np.concatenate(got).astype(np.float64), state, spy.got


def _near(a, b, tol):
    return np.abs(a - b).max() <= tol * max(np.abs(b).max(), 1e-9)


@pytest.mark.parametrize("kind,drive", [("float", False), ("q8", False), ("q8", True),
                                        ("iq", False), ("iq", True), ("bf16", False)])
def test_batches_leave_the_model_where_single_tokens_do(tmp_path, monkeypatch, kind, drive):
    from revo.native import fast
    monkeypatch.setattr(fast, "BATCH", 130)          # longer than a slice, and a ragged end
    monkeypatch.setattr(fast, "BATCH_NEMO", 130)
    if kind == "iq":
        monkeypatch.setattr(T, "LAT", 256)
        monkeypatch.setattr(T, "F", 512)
    monkeypatch.setenv("REVO_EXPERT_CACHE", "1" if drive else "0")
    rng = np.random.default_rng(41)
    path, _ = T._build(tmp_path, rng, quantised=kind == "q8", half=30 if kind == "bf16" else 0,
                       packed=(16, 19) if kind == "iq" else None)
    tokens = [int(x) for x in rng.integers(0, T.V, 200)]
    more = [int(x) for x in rng.integers(0, T.V, 5)]
    m = fast.FastModel(path, n_ctx=256, n_threads=3, device="cpu", ram_cap_gb=1e-4 if drive else 0)
    try:
        assert bool(m.xc_slots) == drive
        a, sa, ha = _read(m, tokens, more, True)
        b, sb, hb = _read(m, tokens, more, False)
    finally:
        m.close()
    # the same numbers in another order of adding: the last bits may differ
    assert _near(a, b, 2e-3), np.abs(a - b).max() / np.abs(b).max()
    assert (a.argmax(1) == b.argmax(1)).all()
    for x, y in zip(sa, sb):
        assert _near(x, y, 2e-3)
    # a draft head is told of every token, in order, with the same state
    assert [h[:2] for h in ha] == [h[:2] for h in hb]
    err = np.array([np.abs(x[2] - y[2]).max() / np.abs(y[2]).max() for x, y in zip(ha, hb)])
    # now and then a last bit tips an 8-bit rounding, for that one token
    assert np.median(err) < 1e-5 and err.max() < 1e-2 and (err > 2e-3).sum() <= 2


def test_a_drive_that_fails_is_an_error_and_not_a_wrong_answer(tmp_path, monkeypatch):
    from revo.native import fast
    monkeypatch.setenv("REVO_EXPERT_CACHE", "1")
    path, _ = T._build(tmp_path, np.random.default_rng(5), quantised=True)
    m = fast.FastModel(path, n_ctx=128, n_threads=2, device="cpu", ram_cap_gb=1e-4)
    try:
        for fid in m._xc_ids.values():
            m.lib.rc_xc_close(fid)
        with pytest.raises(RuntimeError):
            m.forward(list(range(40)))
    finally:
        m.close()
