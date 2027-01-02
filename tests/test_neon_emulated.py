"""The NEON kernels, compiled for ARM and run under an emulator.

There is no ARM machine here. With two packages installed

    pip install ziglang unicorn

this builds the core for 64-bit ARM with zig's C compiler and runs it in
Unicorn (QEMU's instruction emulation): the check the core makes on itself
when it loads, the same check on other inputs, every kernel made wrong in
turn to see it caught, and matrices of every format multiplied with the
kernels on and off. Without the packages these tests are skipped.

What it shows: the NEON code does what its plain-C twins do, instruction for
instruction, on an emulated processor with and without the dot-product
instruction. What it does not show: anything about a real Apple chip, its
compiler, or speed. Emulation is slow: the file takes about eight minutes.
"""
from __future__ import annotations

import faulthandler
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("ziglang")
pytest.importorskip("unicorn")

import arm_emu  # noqa: E402

HERE = Path(__file__).parent
CORE = HERE.parent / "revo" / "native" / "core"
WARN = ["-Wall", "-Wextra", "-Wno-unused-parameter", "-Wno-missing-field-initializers"]
NEON = ["quant", "idot", "row_q2_k", "row_q3_k", "row_q4_k", "row_q5_k", "row_q6_k",
        "row_iq1_s", "row_iq1_m", "row_iq2_xxs", "row_iq2_xs", "row_iq2_s", "row_iq3_xxs",
        "row_iq3_s", "row_iq4_xs", "rowk", "dotf", "rms", "idot16", "mix", "expsum"]
PLAIN = ["exp", "quant32", "row_q4_0", "row_q5_0", "row_q8_0", "row_iq4_nl", "row_mxfp4"]


def zig(*args, timeout=600):
    return subprocess.run([sys.executable, "-m", "ziglang", "cc", *args],
                          capture_output=True, text=True, timeout=timeout)


@pytest.mark.parametrize("target,cpu", [
    ("aarch64-macos", "-mcpu=apple_m1"),        # what `-mcpu=native` means on the first Apple chips
    ("aarch64-macos", "-mcpu=apple_m4"),
    ("aarch64-linux-gnu", "-mcpu=generic"),     # 64-bit ARM with nothing extra: no dot products
    ("aarch64-linux-musl", "-mcpu=neoverse_n1"),
])
def test_the_core_compiles_for_arm_without_a_warning(tmp_path, target, cpu):
    out = tmp_path / ("core.dylib" if "macos" in target else "core.so")
    r = zig("-target", target, cpu, "-O3", "-shared", "-fPIC", *WARN,
            "-o", str(out), str(CORE / "revocore.c"), "-lm")
    assert r.returncode == 0, r.stderr[-3000:]
    assert "warning" not in r.stderr, r.stderr[-3000:]
    assert out.stat().st_size > 100_000


@pytest.fixture(scope="module", params=["generic+dotprod", "generic"])
def run(request, tmp_path_factory):
    """The core and tests/neon_main.c as one ARM program; returns a function
    that runs it in the emulator and gives back what it printed."""
    exe = tmp_path_factory.mktemp("neon") / "core_arm"
    r = zig("-target", "aarch64-linux-musl", "-static", "-O3", f"-mcpu={request.param}",
            f"-I{CORE}", *WARN, "-o", str(exe), str(HERE / "neon_main.c"), "-lm")
    assert r.returncode == 0, r.stderr[-3000:]
    assert "warning" not in r.stderr, r.stderr[-3000:]

    def go(*args, env=()):
        # the emulator handles processor exceptions of its own on Windows,
        # and pytest's fault handler would print a stack for each
        noisy = faulthandler.is_enabled()
        if noisy:
            faulthandler.disable()
        try:
            code, out = arm_emu.run(str(exe), [str(exe), *args], env=list(env), quiet=True)
        finally:
            if noisy:
                faulthandler.enable()
        text = out.decode()
        assert code == 0 and text.rstrip().endswith("done"), text[-2000:]
        return text
    go.dotprod = "dotprod" in request.param
    return go


def _report(text):
    line = next(ln for ln in text.splitlines() if ln.startswith("report "))
    parts = line.split()[1:]
    return parts[0], dict(p.split("=") for p in parts[1:])


def test_every_neon_kernel_passes_its_check_and_wrong_ones_are_caught(run):
    text = run(*NEON)
    lines = text.splitlines()
    assert lines[0] == "init=1 kernels=2 failed=0"          # 2: the NEON build
    isa, state = _report(text)
    assert isa == ("neon+dotprod" if run.dotprod else "neon")
    assert [k for k in NEON if state[k] != "on"] == []
    assert [k for k in PLAIN if state[k] != "plain"] == []
    # the row kernels give their plain-C twins' answers to the bit
    assert state["rows_to_the_bit"] == "1"
    assert "head_scan same=1 largest=195840" in lines
    assert "stress=0" in lines                                # other inputs, four times over
    for name in NEON:                                         # made wrong: caught, and only it
        assert f"break {name} failed=1 marked=1 restored=0" in lines
    # through the public entry points, kernels on against kernels off
    gemv = [ln for ln in lines if ln.startswith("gemv ")]
    assert len(gemv) == 15 and all(ln.endswith("same_bits=1 nonzero=1") for ln in gemv), gemv
    gemv_k = [ln for ln in lines if ln.startswith("gemv_k ")]
    assert len(gemv_k) == 3 and all(ln.endswith("same_bits=1") for ln in gemv_k), gemv_k
    assert "float_gemv close=1" in lines and "attention close=1" in lines


def test_revo_neon_0_turns_every_kernel_off(run):
    isa, state = _report(run(env=["REVO_NEON=0"]))
    assert [k for k in NEON if state[k] != "off"] == []
    isa, state = _report(run(env=["REVO_SIMD=0"]))
    assert [k for k in NEON if state[k] != "off"] == []
