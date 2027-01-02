"""The batched product's three inner loops must give the same numbers."""
import numpy as np
import pytest

from revo.native import corelib

lib = corelib.load()
pytestmark = pytest.mark.skipif(lib is None or lib.rc_kernels() != 1, reason="AVX2 only")
SCALES = {12: (0, 2), 13: (0, 2), 14: (208,), 10: (80, 82), 11: (108,), 16: (0,), 17: (0,),
          18: (0,), 19: (0,), 21: (0,), 22: (0,), 23: (0,), 29: ()}


@pytest.fixture(autouse=True)
def back():
    yield
    lib.rc_gemm_kind(-1)


def _mul(ty, W, rows, cols, x, kind):
    if lib.rc_gemm_kind(kind) != kind:
        pytest.skip("this processor has no AVX-VNNI")
    y = np.empty((len(x), rows), np.float32)
    assert lib.rc_gemm(ty, W.ctypes.data, rows, cols, x.ctypes.data, len(x), y.ctypes.data) == 0
    return y


@pytest.mark.parametrize("kind", [1, 2])
@pytest.mark.parametrize("ty", sorted(SCALES))
def test_positive_weights_give_the_same_product(ty, kind):
    rng = np.random.default_rng(ty)
    rows, cols, bb = 21, 768, lib.rc_block_bytes(ty)
    for fill in ("random", "low", "high"):              # all weights at an end: the largest sums
        W = rng.integers(0, 256, (rows * cols // 256, bb), dtype=np.uint8)
        if fill != "random":
            W[:] = 0 if fill == "low" else 255
        for o in SCALES[ty]:
            W[:, o:o + 2] = np.full(len(W), 0.01, np.float16).view(np.uint8).reshape(-1, 2)
        if ty == 29:                                    # its scale shares its bytes with others
            W[:, 55] = (W[:, 55] & 0x0F) | 0x10         # a scale that is an ordinary number
        for B in (2, 48, 53):
            x = rng.standard_normal((B, cols)).astype(np.float32)
            x[0] = 1.0
            x[1] = -1.0                                 # every input at 127 and at -127
            x = np.ascontiguousarray(x)
            a, b = _mul(ty, W, rows, cols, x, 0), _mul(ty, W, rows, cols, x, kind)
            assert np.isfinite(a).all()
            # adding in another order: nothing but last bits, against the size
            # of what is added up (the sum itself may come out near nothing)
            w = np.empty(W.shape[0] * 256, np.float32)
            lib.rc_dequant(ty, W.ctypes.data, W.shape[0], w.ctypes.data)
            size = np.abs(x) @ np.abs(w.reshape(rows, cols)).T + 1e-6
            assert (np.abs(a - b) / size).max() < 3e-5, fill


def test_left_alone_it_picks_one_that_was_checked():
    W = np.zeros((4, 144), np.uint8)
    x = np.ones((2, 1024), np.float32)
    y = np.empty((2, 1), np.float32)
    lib.rc_gemm_kind(-1)
    lib.rc_gemm(12, W.ctypes.data, 1, 1024, x.ctypes.data, 2, y.ctypes.data)
    assert lib.rc_gemm_kind(-9) in (1, 2)
