"""Build and load revocore, the compiled half of revo's own engine.

The C source ships with revo and is compiled on the machine that runs it, so
the binary is always built for the CPU it executes on. Needs gcc or clang;
`revo doctor` says which was found.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

from ..config import revo_home

SRC_DIR = Path(__file__).parent / "core"
SUPPORTED_TYPES = {12: "q4_k", 13: "q5_k", 14: "q6_k", 17: "iq2_xs",
                   18: "iq3_xxs", 21: "iq3_s", 22: "iq2_s", 23: "iq4_xs",
                   10: "q2_k", 19: "iq1_s", 29: "iq1_m", 11: "q3_k", 16: "iq2_xxs"}
# 32 weights to a block: what a matrix whose width is not a multiple of 256
# has to be stored in (gpt-oss is 2880 wide). Slower path, one token at a time.
BLOCK32_TYPES = {2: "q4_0", 6: "q5_0", 8: "q8_0", 20: "iq4_nl", 39: "mxfp4"}
ALL_TYPES = {**SUPPORTED_TYPES, **BLOCK32_TYPES}

_P = ctypes.c_void_p


class RcLayer(ctypes.Structure):
    _fields_ = [("tq", ctypes.c_int32), ("tk", ctypes.c_int32),
                ("tv", ctypes.c_int32), ("to", ctypes.c_int32),
                ("tg", ctypes.c_int32), ("tu", ctypes.c_int32),
                ("td", ctypes.c_int32), ("window", ctypes.c_int32),
                ("q", _P), ("k", _P), ("v", _P), ("o", _P),
                ("g", _P), ("u", _P), ("d", _P), ("router", _P),
                ("attn_norm", _P), ("ffn_norm", _P),
                ("q_norm", _P), ("k_norm", _P),
                ("kq", _P), ("vq", _P), ("ks", _P), ("vs", _P),
                ("bq", _P), ("bk", _P), ("bv", _P), ("bo", _P),
                ("sinks", _P), ("b_router", _P), ("bg", _P), ("bu", _P),
                ("bd", _P),
                ("kind", ctypes.c_int32), ("tz", ctypes.c_int32),
                ("tba", ctypes.c_int32), ("tso", ctypes.c_int32),
                ("tsg", ctypes.c_int32), ("tsu", ctypes.c_int32),
                ("tsd", ctypes.c_int32), ("pad3", ctypes.c_int32),
                ("z", _P), ("ba", _P), ("so", _P),
                ("conv", _P), ("ssm_dt", _P), ("ssm_a", _P), ("ssm_norm", _P),
                ("conv_state", _P), ("S", _P),
                ("sg", _P), ("su", _P), ("sd", _P), ("sh_gate", _P),
                ("tal", ctypes.c_int32), ("ktile", ctypes.c_int32), ("al", _P),
                ("tqa", ctypes.c_int32), ("tqb", ctypes.c_int32),
                ("tkva", ctypes.c_int32), ("tkb", ctypes.c_int32),
                ("tvb", ctypes.c_int32), ("n_ff_l", ctypes.c_int32),
                ("qa", _P), ("qb", _P), ("kva", _P), ("kb", _P), ("vb", _P),
                ("qa_norm", _P), ("kva_norm", _P), ("probs_b", _P), ("mk", _P),
                ("xc", _P), ("post_attn", _P), ("post_ffn", _P),
                ("cos", _P), ("sin", _P),
                ("q_mul", ctypes.c_float), ("fused", ctypes.c_int32),
                ("thad", ctypes.c_int32), ("thau", ctypes.c_int32),
                ("thfd", ctypes.c_int32), ("thfu", ctypes.c_int32),
                ("had", _P), ("hau", _P), ("hfd", _P), ("hfu", _P),
                ("han", _P), ("hfn", _P),
                ("tpk", ctypes.c_int32), ("tpv", ctypes.c_int32),
                ("pk", _P), ("pv", _P), ("pnk", _P), ("pnq", _P), ("pnc", _P),
                ("pconv", _P), ("phist", _P),
                ("ag", _P), ("tag", ctypes.c_int32), ("post_eps", ctypes.c_float),
                ("ha_read", _P), ("ha_write", _P), ("ha_mix", _P),
                ("hf_read", _P), ("hf_write", _P), ("hf_mix", _P),
                ("hm_read", _P), ("pre_exp_norm", _P), ("routed_norm", _P),
                ("ld", _P), ("lu", _P),
                ("tld", ctypes.c_int32), ("tlu", ctypes.c_int32),
                ("eh", _P), ("teh", ctypes.c_int32), ("pad8", ctypes.c_int32),
                ("enorm", _P), ("hnorm", _P), ("shnorm", _P),
                ("n_head_l", ctypes.c_int32), ("n_rot_l", ctypes.c_int32),
                ("ag_heads", ctypes.c_int32), ("pad9", ctypes.c_int32),
                ("lim_exp", ctypes.c_float), ("lim_sh", ctypes.c_float)]


class RcModel(ctypes.Structure):
    _fields_ = [("n_layer", ctypes.c_int32), ("n_embd", ctypes.c_int32),
                ("n_head", ctypes.c_int32), ("n_kv", ctypes.c_int32),
                ("hd", ctypes.c_int32), ("n_ff", ctypes.c_int32),
                ("n_expert", ctypes.c_int32), ("n_used", ctypes.c_int32),
                ("moe_norm", ctypes.c_int32), ("t_out", ctypes.c_int32),
                ("eps", ctypes.c_float), ("min_w", ctypes.c_float),
                ("n_vocab", ctypes.c_int64),
                ("out", _P), ("out_norm", _P), ("cos", _P), ("sin", _P),
                ("layers", ctypes.POINTER(RcLayer)),
                ("act", ctypes.c_int32), ("gating", ctypes.c_int32),
                ("rope_pairs", ctypes.c_int32), ("n_rot", ctypes.c_int32),
                ("q_gate", ctypes.c_int32), ("nk", ctypes.c_int32),
                ("nv", ctypes.c_int32), ("d_state", ctypes.c_int32),
                ("d_conv", ctypes.c_int32), ("n_ff_sh", ctypes.c_int32),
                ("resid_scale", ctypes.c_float), ("attn_scale", ctypes.c_float),
                ("q_rank", ctypes.c_int32), ("kv_rank", ctypes.c_int32),
                ("hk_mla", ctypes.c_int32), ("hv_mla", ctypes.c_int32),
                ("n_ff_max", ctypes.c_int32), ("n_group", ctypes.c_int32),
                ("w_scale", ctypes.c_float), ("topk_group", ctypes.c_int32),
                ("w_in", ctypes.c_int32), ("pad6", ctypes.c_int32),
                ("hc", ctypes.c_int32), ("hc_rank", ctypes.c_int32),
                ("z_sigmoid", ctypes.c_int32), ("ple_dim", ctypes.c_int32),
                ("ple_k", ctypes.c_int32), ("ple_dil", ctypes.c_int32),
                ("t_ohd", ctypes.c_int32), ("t_ohu", ctypes.c_int32),
                ("ohd", _P), ("ohu", _P), ("ohn", _P), ("ple_emb", _P),
                ("nemo", ctypes.c_int32), ("lat", ctypes.c_int32),
                ("dv", ctypes.c_int32), ("n_rep", ctypes.c_int32),
                ("bias_logit", ctypes.c_int32), ("pad7", ctypes.c_int32),
                ("relu_clamp", ctypes.c_float), ("decay_min", ctypes.c_float),
                ("head_read", _P), ("hout", _P), ("head", _P)]


_lib: Optional[ctypes.CDLL] = None
_err: str = ""


def bin_dir() -> Path:
    d = revo_home() / "bin"
    d.mkdir(parents=True, exist_ok=True)
    return d


def machine() -> str:
    import platform
    m = (os.environ.get("PROCESSOR_ARCHITECTURE", "") or platform.machine()).lower()
    return {"amd64": "x86_64", "x64": "x86_64", "aarch64": "arm64"}.get(m, m)


def _cpu_has_avx2() -> bool:
    """Whether the hand-written kernels can run here."""
    if machine() != "x86_64":
        return False
    try:
        if sys.platform == "win32":
            k32 = ctypes.WinDLL("kernel32")
            return bool(k32.IsProcessorFeaturePresent(40))      # PF_AVX2
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.leaf7_features"],
                                 capture_output=True, text=True).stdout
            return "AVX2" in out
        return " avx2 " in (" " + open("/proc/cpuinfo").read().replace("\n", " ") + " ")
    except Exception:
        return True


def variant() -> str:
    """'avx2' for Intel/AMD with AVX2, 'neon' for 64-bit ARM (Apple Silicon,
    ARM Linux), 'portable' for everything else (older x86) and when
    REVO_CORE_PORTABLE is set."""
    if os.environ.get("REVO_CORE_PORTABLE"):
        return "portable"
    if machine() == "arm64" and sys.byteorder == "little":
        return "neon"
    return "avx2" if _cpu_has_avx2() else "portable"


def _source_hash() -> str:
    h = hashlib.sha1()
    for name in ("revocore.c", "tables.h", "portable.h", "iq1.h", "neon.h",
                 "selfcheck.h", "head.h", "nprompt.h"):
        h.update((SRC_DIR / name).read_bytes())
    h.update(os.environ.get("REVO_CORE_CFLAGS", "").encode())
    return h.hexdigest()[:12]


def lib_path() -> Path:
    ext = {"win32": "dll", "darwin": "dylib"}.get(sys.platform, "so")
    return bin_dir() / f"revocore-{variant()}-{_source_hash()}.{ext}"


def find_compiler() -> Optional[str]:
    for name in ("gcc", "clang", "cc"):
        p = shutil.which(name)
        if p:
            return p
    return None


def _compile_commands(cc: str, out: Path) -> list[list[str]]:
    """Commands to try, best first. The last has no OpenMP: one thread, but
    it builds anywhere there is a C compiler."""
    src = str(SRC_DIR / "revocore.c")
    base = [cc, "-O3", "-shared", "-fPIC", "-o", str(out), src, "-lm"]
    extra = os.environ.get("REVO_CORE_CFLAGS", "").split()   # extra flags, for experiments
    v = variant()
    if v == "avx2":
        tunes = [["-march=haswell"]]                    # AVX2 + FMA + F16C
    elif v == "neon":
        # NEON is part of every 64-bit ARM processor, so the kernels build
        # with no flag at all. Naming the processor adds what it has beyond
        # that -- the dot-product instruction, on every Apple chip -- and a
        # compiler that does not know "native" is asked for the first Apple
        # chip instead, then for nothing.
        tunes = [["-mcpu=native"]]
        if sys.platform == "darwin":
            tunes.append(["-mcpu=apple-m1"])
        tunes.append([])
    elif machine() == "arm64":
        tunes = [["-DRC_PORTABLE", "-mcpu=native"], ["-DRC_PORTABLE"]]
    else:
        tunes = [["-DRC_PORTABLE"]]
    cmds = []
    for tune in tunes:
        tune = tune + extra
        cmds.append(base[:2] + tune + ["-fopenmp"] + base[2:])
        if sys.platform == "darwin":
            # Apple's clang has OpenMP only through Homebrew's libomp
            for root in ("/opt/homebrew/opt/libomp", "/usr/local/opt/libomp"):
                if Path(root).exists():
                    cmds.append(base[:2] + tune + ["-Xclang", "-fopenmp",
                                                   f"-I{root}/include"] + base[2:]
                                + [f"-L{root}/lib", "-lomp"])
        # without OpenMP the core still uses every core to generate (its own
        # thread pool); better that with this processor's kernels than
        # OpenMP without them
        cmds.append(base[:2] + tune + base[2:])
    if v == "neon":
        # last resort: plain C. rc_kernels() says which was built.
        cmds.append(base[:2] + ["-DRC_PORTABLE"] + extra + base[2:])
    return cmds


def _copy_runtime(cc: Optional[str], out: Path) -> None:
    """MinGW's OpenMP runtime is four DLLs; keep copies beside the core so it
    loads no matter what is on PATH later."""
    if sys.platform != "win32" or not cc:
        return
    ccdir = Path(cc).parent
    for dll in ("libgomp-1.dll", "libwinpthread-1.dll",
                "libgcc_s_seh-1.dll", "libdl.dll"):
        src = ccdir / dll
        if src.exists() and not (out.parent / dll).exists():
            try:
                shutil.copy2(src, out.parent / dll)
            except Exception:
                pass


def build(force: bool = False) -> tuple[Optional[Path], str]:
    """Compile the core if this exact source has not been built yet."""
    out = lib_path()
    if out.exists() and not force:
        _copy_runtime(find_compiler(), out)
        return out, ""
    cc = find_compiler()
    if cc is None:
        return None, ("no C compiler found (looked for gcc, clang). revo's own "
                      "engine is compiled on your machine; install one, or use "
                      "--engine numpy (slow, needs no compiler)")
    last = ""
    for cmd in _compile_commands(cc, out):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        except Exception as e:
            last = f"compiler failed to run: {e}"
            continue
        if r.returncode == 0 and out.exists():
            break
        last = "compile failed:\n" + (r.stderr or r.stdout)[-1500:]
    else:
        return None, last
    _copy_runtime(cc, out)
    for old in out.parent.glob(f"revocore-{variant()}-*"):
        if old != out:
            try:
                old.unlink()
            except Exception:
                pass
    return out, ""


def full_speed() -> bool:
    """Tell Windows this process is not background work.

    Windows 11 decides per process whether it may be slowed down to save
    power ("efficiency mode"). For a console program it often decides yes,
    and on a processor with fast and slow cores that puts the whole model on
    the slow ones: measured here, the eight fast threads sat at 6-10% busy
    while the four slow cores did the work, at under half the speed. This
    opts the process out. REVO_ECO=1 leaves Windows to decide."""
    if sys.platform != "win32" or os.environ.get("REVO_ECO"):
        return False
    try:
        class _Throttle(ctypes.Structure):
            _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong),
                        ("StateMask", ctypes.c_ulong)]
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetProcessInformation.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
        st = _Throttle(1, 1, 0)       # control execution speed; state: not throttled
        return bool(k32.SetProcessInformation(
            k32.GetCurrentProcess(), 4, ctypes.byref(st), ctypes.sizeof(st)))
    except Exception:
        return False


def load() -> Optional[ctypes.CDLL]:
    """The loaded library, or None (see `error()`)."""
    global _lib, _err
    if _lib is not None:
        return _lib
    full_speed()
    path, why = build()
    if path is None:
        _err = why
        return None
    try:
        if sys.platform == "win32":
            os.add_dll_directory(str(path.parent))
        lib = ctypes.CDLL(str(path))
    except Exception as e:
        _err = f"could not load {path.name}: {e}"
        return None

    c = ctypes
    i64, i32, f32 = c.c_int64, c.c_int, c.c_float
    vp = c.c_void_p
    lib.rc_init.restype = i32
    lib.rc_kernels.restype = i32
    lib.rc_set_threads.argtypes = [i32]
    lib.rc_get_threads.restype = i32
    lib.rc_block_bytes.argtypes = [i32]; lib.rc_block_bytes.restype = i32
    lib.rc_dequant.argtypes = [i32, vp, i64, vp]; lib.rc_dequant.restype = i32
    lib.rc_gemm.argtypes = [i32, vp, i64, i64, vp, i32, vp]
    lib.rc_gemm.restype = i32
    lib.rc_moe.argtypes = [i32, vp, i32, vp, i32, vp, i32, i64, i64, vp, i32,
                           vp, vp, i32, vp]
    lib.rc_moe.restype = i32
    lib.rc_attn.argtypes = [vp, vp, vp, vp, vp, i64, i32, i32, i32, i32, f32,
                            vp]
    lib.rc_attn.restype = i32
    lib.rc_quant_rows.argtypes = [vp, i64, i32, vp, vp]
    lib.rc_quant_rows.restype = None
    lib.rc_decode.argtypes = [ctypes.POINTER(RcModel), vp, i64, vp, vp]
    lib.rc_decode.restype = i32
    lib.rc_exp.argtypes = [vp, i64, vp]
    lib.rc_block_elems.argtypes = [i32]; lib.rc_block_elems.restype = i32
    lib.rc_set_prefetch.argtypes = [i32]; lib.rc_set_prefetch.restype = None
    lib.rc_pool_yield.argtypes = [i32]; lib.rc_pool_yield.restype = None
    if os.environ.get("REVO_POOL_YIELD", "") == "0":
        lib.rc_pool_yield(0)
    if hasattr(lib, "rc_gemm_kind"):
        lib.rc_gemm_kind.argtypes = [i32]; lib.rc_gemm_kind.restype = i32
    i64 = ctypes.c_int64
    lib.rc_head_new.argtypes = [i32, vp, i64, i64]; lib.rc_head_new.restype = vp
    lib.rc_head_free.argtypes = [vp]; lib.rc_head_free.restype = None
    lib.rc_head_want.argtypes = [vp, i32, vp, i32, i32]; lib.rc_head_want.restype = None
    lib.rc_head_stats.argtypes = [vp, vp]; lib.rc_head_stats.restype = None
    lib.rc_head_mul.argtypes = [vp, i32, vp, i64, i64, vp, vp]; lib.rc_head_mul.restype = i32
    lib.rc_xc_open.argtypes = [ctypes.c_char_p]; lib.rc_xc_open.restype = i32
    lib.rc_xc_new.argtypes = [i32, i32, vp, vp, vp]; lib.rc_xc_new.restype = vp
    lib.rc_xc_warm.argtypes = [vp, vp, i32, vp]; lib.rc_xc_warm.restype = i32
    lib.rc_xc_held.argtypes = [vp, vp, i32]; lib.rc_xc_held.restype = i32
    lib.rc_xc_new_pool.argtypes = [i32, i32, vp, vp, vp]; lib.rc_xc_new_pool.restype = vp
    lib.rc_xc_new_shared.argtypes = [vp, i32, vp, vp, vp]; lib.rc_xc_new_shared.restype = vp
    lib.rc_xc_free.argtypes = [vp]; lib.rc_xc_free.restype = None
    lib.rc_xc_set_direct.argtypes = [i32]; lib.rc_xc_set_direct.restype = None
    lib.rc_xc_io.argtypes = [vp, vp, i32]; lib.rc_xc_io.restype = None
    lib.rc_look_stats.argtypes = [i32, vp]; lib.rc_look_stats.restype = None
    lib.rc_xc_set_look.argtypes = [i32, i32]; lib.rc_xc_set_look.restype = None
    lib.rc_xc_times.argtypes = [vp, vp, vp, i32]; lib.rc_xc_times.restype = None
    lib.rc_xc_handles.argtypes = [i32]; lib.rc_xc_handles.restype = i32
    lib.rc_xc_load.argtypes = [i32, ctypes.c_int64, vp, ctypes.c_int64]; lib.rc_xc_load.restype = i32
    lib.rc_xc_set_near.argtypes = [i32]; lib.rc_xc_set_near.restype = None
    lib.rc_route_test.argtypes = [ctypes.c_float, ctypes.c_float, i32, i32, ctypes.c_float]; lib.rc_route_test.restype = None
    lib.rc_xc_close.argtypes = [i32]; lib.rc_xc_close.restype = None
    lib.rc_xc_ahead.argtypes = [vp, vp, vp]; lib.rc_xc_ahead.restype = None
    lib.rc_xc_stats.argtypes = [vp, vp, vp]; lib.rc_xc_stats.restype = None
    lib.rc_prof.argtypes = [vp, i32]; lib.rc_prof.restype = None
    lib.rc_nemo_prof.argtypes = [vp, i32]; lib.rc_nemo_prof.restype = None
    lib.rc_nemo_opt.argtypes = [i32]; lib.rc_nemo_opt.restype = None
    lib.rc_gemv_any.argtypes = [i32, vp, i64, i64, vp, vp, vp]
    lib.rc_gemv_any.restype = i32
    lib.rc_moe_any.argtypes = [i32, vp, i32, vp, i32, vp, vp, vp, vp, i32, i64,
                               i64, vp, i32, vp, vp, i32, i32, vp]
    lib.rc_moe_any.restype = i32
    lib.rc_attn_ext.argtypes = [vp, vp, vp, vp, vp, i64, i32, i32, i32, i32, f32,
                                i64, vp, vp]
    lib.rc_attn_ext.restype = i32
    lib.rc_decode_any.argtypes = [ctypes.POINTER(RcModel), vp, i64, vp, vp]
    lib.rc_decode_any.restype = i32
    lib.rc_nemo_decode_k.argtypes = [ctypes.POINTER(RcModel), i32, vp, i64, vp, vp, vp, vp, vp]
    lib.rc_nemo_decode_k.restype = i32
    lib.rc_decode_k.argtypes = [ctypes.POINTER(RcModel), i32, vp, i64, vp, vp, vp, vp]
    lib.rc_decode_k.restype = i32
    lib.rc_decode_k_ok.argtypes = [ctypes.POINTER(RcModel)]
    lib.rc_decode_k_ok.restype = i32
    lib.rc_gemv_k.argtypes = [i32, vp, i64, i64, i32, vp, vp, vp]
    lib.rc_gemv_k.restype = i32
    lib.rc_kshare.argtypes = [i32]; lib.rc_kshare.restype = None
    lib.rc_nemo_draft.argtypes = [ctypes.POINTER(RcModel), vp, vp, i64, i64, vp, vp, vp]
    lib.rc_nemo_draft.restype = i32
    lib.rc_prompt_any.argtypes = [ctypes.POINTER(RcModel), vp, i64, i32, vp]
    lib.rc_prompt_any.restype = i32
    lib.rc_prompt_any_ok.argtypes = [ctypes.POINTER(RcModel)]
    lib.rc_prompt_any_ok.restype = i32
    lib.rc_exp.restype = None
    f32 = ctypes.c_float
    lib.rc_ds_round.argtypes = [vp, i64, i32, i32, i32]; lib.rc_ds_round.restype = i32
    lib.rc_ds_mix.argtypes = [vp, vp, i32, i32, vp, vp, i32, f32, f32, vp, vp, vp]
    lib.rc_ds_mix.restype = i32
    lib.rc_ds_experts.argtypes = [i32, vp, i32, vp, i32, vp, vp, i32, i64, i64, vp, vp, vp,
                                  i32, f32, vp]
    lib.rc_ds_experts.restype = i32
    lib.rc_xc_want.argtypes = [vp, vp, i32]; lib.rc_xc_want.restype = i32
    lib.rc_dot16.argtypes = [i32, vp, vp, i32, i32]; lib.rc_dot16.restype = f32
    lib.rc_ds_attn.argtypes = [vp, vp, i32, i32, i32, f32, vp, vp]; lib.rc_ds_attn.restype = i32
    lib.rc_simd_report.argtypes = [ctypes.c_char_p, i32]; lib.rc_simd_report.restype = i32
    lib.rc_simd_enable.argtypes = [i32]; lib.rc_simd_enable.restype = None
    lib.rc_simd_selfcheck.argtypes = []; lib.rc_simd_selfcheck.restype = i32
    lib.rc_simd_stress.argtypes = [i32]; lib.rc_simd_stress.restype = i32
    lib.rc_simd_break.argtypes = [ctypes.c_char_p, i32]; lib.rc_simd_break.restype = i32
    lib.rc_simd_worst.argtypes = []; lib.rc_simd_worst.restype = ctypes.c_double
    # Said here as well as read by the core itself: on Windows a variable set
    # after the process started is not seen by the C library the core uses.
    if os.environ.get("REVO_SIMD", "") == "0" or (
            machine() == "arm64" and os.environ.get("REVO_NEON", "") == "0"):
        lib.rc_simd_enable(0)
    if not lib.rc_init():
        _err = "the compiled core does not match this CPU"
        return None
    _lib = lib
    return lib


def simd_report() -> dict:
    """How the hand-written kernels stand after the check the core runs on
    itself when it loads: {"isa": "avx2" | "neon" | "neon+dotprod" | "none",
    "kernels": {name: "on" | "fail" | "off" | "plain"}, "exact": bool | None}.
    on: in use. fail: disagreed with its plain-C twin, which is used instead.
    off: turned off (REVO_SIMD=0, REVO_NEON=0). plain: not written for this
    processor."""
    lib = load()
    if lib is None:
        return {"isa": "none", "kernels": {}, "exact": None}
    buf = ctypes.create_string_buffer(4096)
    lib.rc_simd_report(buf, len(buf))
    parts = buf.value.decode().split()
    kernels = dict(p.split("=", 1) for p in parts[1:])
    exact = kernels.pop("rows_to_the_bit", None)
    return {"isa": parts[0] if parts else "none", "kernels": kernels,
            "exact": None if exact is None else exact == "1"}


def simd_line() -> str:
    """The check's outcome in a few words, for `revo doctor`."""
    r = simd_report()
    ks = r["kernels"]
    if r["isa"] == "none" or not ks:
        return "no hand-written kernels in this build (plain C)"
    on = [k for k, st in ks.items() if st == "on"]
    failed = [k for k, st in ks.items() if st == "fail"]
    off = [k for k, st in ks.items() if st == "off"]
    plain = [k for k, st in ks.items() if st == "plain"]
    name = {"avx2": "AVX2", "neon": "NEON", "neon+dotprod": "NEON with dot products"}.get(
        r["isa"], r["isa"])
    if off and not on:
        return f"{name} kernels turned off: every one of {len(off)} runs as plain C"
    line = f"{name} kernels: {len(on)} of {len(on) + len(failed)} passed the self-check"
    if failed:
        line += f"; FAILED and running as plain C instead: {', '.join(failed)}"
    if plain:
        line += f"; {len(plain)} more are plain C by design"
    if r["exact"] is False and not failed:
        line += "; row results differ from plain C in the last bits"
    return line


def error() -> str:
    return _err


def describe() -> str:
    """One line for `revo doctor`."""
    lib = load()
    if lib is None:
        return ""
    kind = {1: "AVX2 kernels", 2: "NEON kernels"}.get(lib.rc_kernels(), "portable kernels")
    return f"{kind}, {lib.rc_get_threads()} threads, {machine()} {sys.platform}"
