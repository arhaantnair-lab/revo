"""The check the core runs on its hand-written kernels when it loads.

The NEON kernels (Apple silicon, ARM Linux) were written on an x86 machine
and cannot be run here, so what stands between a mistake in one of them and
a wrong token is that check: each kernel against its plain-C twin, and the
twin used from then on where they disagree. The same machinery carries the
AVX2 kernels, and that is what these tests run: every AVX2 kernel passes;
a kernel made to give wrong answers is caught, and what comes out afterwards
is what the portable build gives.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from revo.native import corelib

import simd_ops

pytestmark = pytest.mark.skipif(
    corelib.load() is None or corelib.load().rc_kernels() == 0,
    reason="this build of the core has no hand-written kernels")

HERE = Path(__file__).parent


@pytest.fixture()
def lib():
    lib = corelib.load()
    yield lib
    for name in corelib.simd_report()["kernels"]:      # leave the core as it was found
        lib.rc_simd_break(name.encode(), 0)
    lib.rc_simd_enable(1)
    assert set(corelib.simd_report()["kernels"].values()) <= {"on", "plain"}


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    """A small model with quantised weights (Q4_K), experts, attention and
    the other kind of layer: the one the prompt-reading tests build."""
    pytest.importorskip("gguf")
    import test_prompt_batch as PB
    return PB._build(tmp_path_factory.mktemp("simd_model"), np.random.default_rng(21))


@pytest.fixture(scope="module")
def portable(tmp_path_factory, tiny_model):
    """The same products from the portable build, run in a process of its own."""
    out = tmp_path_factory.mktemp("simd") / "portable.npz"
    env = dict(os.environ, REVO_CORE_PORTABLE="1", PYTHONIOENCODING="utf-8",
               PYTHONPATH=os.pathsep.join([str(HERE.parent), os.environ.get("PYTHONPATH", "")]))
    r = subprocess.run([sys.executable, str(HERE / "simd_ops.py"), str(out), str(tiny_model)],
                       env=env, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]
    res = dict(np.load(out))
    assert int(res.pop("kernels")) == 0, "that was not the portable build"
    return res


def same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and a.tobytes() == b.tobytes()


def test_every_kernel_passes_the_check(lib):
    r = corelib.simd_report()
    assert r["isa"] in ("avx2", "neon", "neon+dotprod")
    assert r["kernels"], "no kernels listed"
    assert "fail" not in r["kernels"].values(), r
    assert "off" not in r["kernels"].values(), r
    assert lib.rc_simd_selfcheck() == 0
    # the float kernels sit well inside what the check allows
    assert lib.rc_simd_worst() < 0.25
    # and it is not luck with one set of inputs
    assert lib.rc_simd_stress(30) == 0
    assert "passed the self-check" in corelib.simd_line()
    assert "FAILED" not in corelib.simd_line()


def test_the_doctor_line_says_what_failed(lib):
    assert lib.rc_simd_break(b"dotf", 1) == 1
    line = corelib.simd_line()
    assert "FAILED" in line and "dotf" in line
    assert lib.rc_simd_break(b"no_such_kernel", 1) == -1


@pytest.mark.parametrize("name", sorted(set(simd_ops.ROW_KERNEL.values()) | {
    "quant", "quant32", "idot", "rowk", "dotf", "rms", "idot16", "mix", "expsum", "exp"}))
def test_a_kernel_made_wrong_is_caught_and_replaced(lib, name):
    before = corelib.simd_report()["kernels"]
    if before.get(name) != "on":
        pytest.skip(f"{name} has no hand-written kernel in this build")
    assert lib.rc_simd_break(name.encode(), 1) == 1, "the check did not notice"
    after = corelib.simd_report()["kernels"]
    assert after[name] == "fail"
    assert {k: v for k, v in after.items() if k != name} == \
           {k: v for k, v in before.items() if k != name}
    # put right, it is taken back
    assert lib.rc_simd_break(name.encode(), 0) == 0
    assert corelib.simd_report()["kernels"] == before


def test_a_broken_row_kernel_would_have_changed_the_answer(lib):
    """The hook really breaks the kernel the engine runs: with the check's
    verdict overridden the product comes out wrong."""
    good = simd_ops.gemv(lib, 12)
    assert lib.rc_simd_break(b"row_q4_k", 1) == 1
    fell_back = simd_ops.gemv(lib, 12)
    # the fallback is the same sums in another order: equal to a few parts in a million
    assert np.abs(fell_back - good).max() <= 2e-5 * np.abs(good).max()
    assert lib.rc_simd_break(b"row_q4_k", 0) == 0
    assert same_bits(simd_ops.gemv(lib, 12), good)


def test_after_a_fallback_a_product_is_the_portable_builds(lib, portable):
    """One kernel at a time made wrong: what its product gives afterwards is,
    to the bit, what the build with no hand-written kernels gives."""
    on = corelib.simd_report()["kernels"]
    for typ, name in simd_ops.ROW_KERNEL.items():
        if on.get(name) != "on":
            continue
        ours = simd_ops.gemv(lib, typ)
        assert lib.rc_simd_break(name.encode(), 1) == 1
        got = simd_ops.gemv(lib, typ)
        assert lib.rc_simd_break(name.encode(), 0) == 0
        assert same_bits(got, portable[f"gemv_{typ}"]), name
        # and the kernel itself was right all along, within the order of its sums
        assert np.abs(ours - got).max() <= 2e-5 * np.abs(got).max(), name
    assert lib.rc_simd_break(b"dotf", 1) == 1
    assert same_bits(simd_ops.gemv_float(lib), portable["gemv_float"])


def test_with_every_kernel_off_the_core_is_the_portable_build(lib, portable):
    lib.rc_simd_enable(0)
    r = corelib.simd_report()["kernels"]
    assert set(r.values()) <= {"off", "plain"}
    assert "turned off" in corelib.simd_line()
    ours = simd_ops.everything(lib)
    assert set(ours) == set(portable) - {"model"}
    for key, val in ours.items():
        assert same_bits(val, portable[key]), key
    lib.rc_simd_enable(1)
    assert "off" not in corelib.simd_report()["kernels"].values()
    # back on, the answers are the kernels' again: close, and not the same bits everywhere
    again = simd_ops.everything(lib)
    assert any(not same_bits(again[k], portable[k]) for k in again)
    for key, val in again.items():
        scale = np.abs(portable[key]).max()
        assert np.abs(val - portable[key]).max() <= 1e-4 * scale, key


def test_a_model_after_fallbacks_scores_as_the_portable_build_does(lib, portable, tiny_model):
    """Every kernel a small model uses made wrong, each caught and replaced:
    the model goes on scoring every token as the portable build does, and
    picks the same ones.

    Each product on its own comes out the portable build's to the bit (the
    tests above). A whole model does not quite, on x86: the code between
    the kernels is compiled for a processor with fused multiply-add here and
    without it in the portable build, and that moves the last bit of a few
    sums. (On ARM both builds are compiled alike.) So this compares to a few
    parts in a million, where a kernel left wrong would be out by half."""
    want = portable["model"].astype(np.float64)
    assert np.isfinite(want).all() and np.abs(want).max() > 0
    scale = np.abs(want).max()
    right = simd_ops.model_scores(tiny_model)
    used = ("quant", "row_q4_k", "dotf", "rms", "idot16", "mix", "expsum", "exp")
    for i, name in enumerate(used):
        assert lib.rc_simd_break(name.encode(), 1) == i + 1
    state = corelib.simd_report()["kernels"]
    assert all(state[name] == "fail" for name in used)
    got = simd_ops.model_scores(tiny_model)
    assert np.abs(got - want).max() <= 5e-6 * scale
    assert (got.argmax(-1) == want.argmax(-1)).all()
    # the kernels themselves were right all along, to the order of their sums
    assert np.abs(right - want).max() <= 1e-3 * scale
    assert (right.argmax(-1) == want.argmax(-1)).all()
    # with every kernel off, the same
    for name in used:
        lib.rc_simd_break(name.encode(), 0)
    lib.rc_simd_enable(0)
    off = simd_ops.model_scores(tiny_model)
    assert same_bits(off, got)
    lib.rc_simd_enable(1)
    assert same_bits(simd_ops.model_scores(tiny_model), right)


def test_k_inputs_at_once_fall_back_with_their_row_kernel(lib):
    """A pass over several tokens gives each token what a pass over one
    gives -- with the K kernel, without it, and when the format's own row
    kernel has failed and been replaced."""
    for typ in (12, 13, 14):
        many, one = simd_ops.gemv_k(lib, typ)
        assert same_bits(many, one)
        assert lib.rc_simd_break(b"rowk", 1) == 1
        many, one = simd_ops.gemv_k(lib, typ)
        assert same_bits(many, one)
        assert lib.rc_simd_break(b"rowk", 0) == 0
        name = simd_ops.ROW_KERNEL[typ].encode()
        assert lib.rc_simd_break(name, 1) >= 1
        many, one = simd_ops.gemv_k(lib, typ)
        assert same_bits(many, one)
        assert lib.rc_simd_break(name, 0) == 0


def test_the_environment_switch_turns_the_kernels_off():
    code = ("from revo.native import corelib as c; r = c.simd_report(); "
            "print(sorted(set(r['kernels'].values())), c.load().rc_kernels())")
    env = dict(os.environ, REVO_SIMD="0", PYTHONIOENCODING="utf-8",
               PYTHONPATH=os.pathsep.join([str(HERE.parent), os.environ.get("PYTHONPATH", "")]))
    env.pop("REVO_CORE_PORTABLE", None)
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                       text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]
    states, kernels = r.stdout.strip().rsplit(" ", 1)
    assert kernels != "0"
    assert "on" not in states and "off" in states
