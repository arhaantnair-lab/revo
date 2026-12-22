"""NemoChonk's faster routes: the expert kernel, the delta-net state four
rows at a time, a layer's matrices as one job, and the row kernels for the
formats its experts are stored in. Each must give the numbers of the plain
route it replaces, bit for bit."""
import ctypes

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")

from revo.native import corelib  # noqa: E402

pytestmark = pytest.mark.skipif(corelib.load() is None,
                                reason="the compiled core is not built here")

import test_nemochonk as T  # noqa: E402

VP = ctypes.c_void_p
ALL = 15                                  # every faster route (rc_nemo_opt)


@pytest.mark.parametrize("name,ggml", [("iq1_s", 19), ("iq2_s", 22), ("iq2_xs", 17), ("iq2_xxs", 16)])
def test_row_kernels_of_the_expert_formats_match_the_unpacked_weights(name, ggml):
    lib = corelib.load()
    rng = np.random.default_rng(ggml)
    rows, nb = 53, 5
    bsz = lib.rc_block_bytes(ggml)
    w = rng.integers(0, 256, rows * nb * bsz, dtype=np.uint8)
    w.reshape(rows * nb, bsz)[:, 0:2] = np.float16(
        rng.uniform(0.01, 0.1, rows * nb)).view(np.uint8).reshape(-1, 2)
    W = np.zeros(rows * nb * 256, np.float32)
    assert lib.rc_dequant(ggml, w.ctypes.data_as(VP), rows * nb, W.ctypes.data_as(VP)) == 0
    W = W.reshape(rows, nb * 256).astype(np.float64)

    def run(x):
        y = np.zeros(rows, np.float32)
        assert lib.rc_gemv_any(ggml, w.ctypes.data_as(VP), rows, nb * 256,
                               x.ctypes.data_as(VP), None, y.ctypes.data_as(VP)) == 0
        return y

    # whole numbers with each block's largest at 127: rounding the input to
    # 8 bits is then exact, so the two sides must agree to float precision
    x = rng.integers(-127, 128, nb * 256).astype(np.float32)
    x.reshape(nb, 256)[:, 0] = 127
    y = run(x)
    ref = W @ x.astype(np.float64)
    assert np.abs(y - ref).max() / np.abs(ref).max() < 1e-5
    if ggml == 19:
        # IQ1_S's kernel is the unpacker's sum in another form: the same bits
        try:
            for scale in (1e-3, 1.0, 40.0):
                x = (rng.standard_normal(nb * 256) * scale).astype(np.float32)
                x[rng.integers(0, nb * 256, 9)] = 0.0
                lib.rc_fused(0)
                slow = run(x)
                lib.rc_fused(1)
                assert np.array_equal(run(x), slow)
        finally:
            lib.rc_fused(1)


def _scores(path, tokens, opt, **load):
    from revo.native.fast import FastModel
    m = FastModel(path, n_ctx=64, device="cpu", **load)
    try:
        m.lib.rc_nemo_opt(opt)
        return np.concatenate([m.forward([t]) for t in tokens]).astype(np.float64), m.xc_slots
    finally:
        m.lib.rc_nemo_opt(ALL)
        m.close()


@pytest.mark.parametrize("up,down", [(16, 19), (17, 22), (16, 16), (16, 17)],
                         ids=["iq2_xxs-iq1_s", "iq2_xs-iq2_s", "iq2_xxs-iq2_xxs", "iq2_xxs-iq2_xs"])
def test_the_faster_routes_change_no_bit(tmp_path, monkeypatch, up, down):
    """Experts in the formats the published file stores them in, 256 wide
    in and out: every faster route on its own, and all together, against
    none of them; and all of it against the float64 reading."""
    monkeypatch.setattr(T, "LAT", 256)
    monkeypatch.setattr(T, "F", 512)
    rng = np.random.default_rng(100 + up + down)
    path, W = T._build(tmp_path, rng, packed=(up, down))
    tokens = [int(x) for x in rng.integers(0, T.V, 20)]
    plain, _ = _scores(path, tokens, 0, n_threads=2)
    for opt in (1, 2, 4, 8, ALL):
        got, _ = _scores(path, tokens, opt, n_threads=3)
        assert np.array_equal(got, plain), opt
    # and it is the model: the experts round their input to 8 bits, about a
    # percent a token (as in test_nemochonk's test with the drive)
    want = T._reference(W, tokens)
    err = np.abs(plain - want).max(1) / np.abs(want).max(1)
    assert np.median(err) < 5e-2, err
    assert (plain.argmax(1) == want.argmax(1)).mean() > 0.8


def test_the_faster_routes_change_no_bit_with_experts_from_the_drive(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "LAT", 256)
    monkeypatch.setattr(T, "F", 512)
    monkeypatch.setenv("REVO_EXPERT_CACHE", "1")
    rng = np.random.default_rng(77)
    path, _ = T._build(tmp_path, rng, packed=(16, 19))
    tokens = [int(x) for x in rng.integers(0, T.V, 30)]
    plain, slots = _scores(path, tokens, 0, n_threads=2, ram_cap_gb=1e-4)
    assert 0 < slots < T.NEXP
    got, _ = _scores(path, tokens, ALL, n_threads=2, ram_cap_gb=1e-4)
    assert np.array_equal(got, plain)
