"""A hard ceiling on how much RAM revo may hold.

The engine maps the model file instead of loading it, so what it "uses" is
whatever part of the file is in memory at the moment. For a mixture of
experts that is naturally a fraction: a token touches a few experts per
layer and the rest can stay on disk. This puts a number on that fraction.
With a cap set, the operating system keeps the most recently used pages
inside it and fetches the others from the SSD when a token asks for them.
"""
from __future__ import annotations

import ctypes
import sys

QUOTA_LIMITS_HARDWS_MIN_DISABLE = 0x2
QUOTA_LIMITS_HARDWS_MAX_ENABLE = 0x4


def limit_ram(gb: float) -> tuple[bool, str]:
    """Cap this process's resident memory. Returns (applied, message)."""
    if gb <= 0:
        return False, ""
    nbytes = int(gb * (1 << 30))
    if sys.platform == "win32":
        try:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.SetProcessWorkingSetSizeEx.argtypes = [
                ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint32]
            k32.SetProcessWorkingSetSizeEx.restype = ctypes.c_int
            ok = k32.SetProcessWorkingSetSizeEx(
                k32.GetCurrentProcess(), 64 << 20, nbytes,
                QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_ENABLE)
            if not ok:
                return False, f"could not set the cap (error {ctypes.get_last_error()})"
            return True, f"RAM capped at {gb:g} GB"
        except Exception as e:
            return False, f"could not set the cap: {e}"
    return False, ("no per-process ceiling on this system; the engine's own "
                   "expert cache keeps to the limit instead")


def fits_in_ram(need_gb: float, ram_gb: float, free_gb: float) -> bool:
    """Whether a model is small enough beside this machine to need no limit.

    The budgets below were set for a 16 GB laptop, where a 12 GB file is
    most of the machine. On a machine with more memory the same file is a
    fraction of it, and holding it to a limit only makes it read from the
    drive for nothing. So: under 60% of the RAM, and 3 GB still free after
    it is loaded."""
    return 0 < need_gb <= 0.6 * ram_gb and need_gb + 3.0 <= free_gb


def resident_gb() -> float:
    try:
        import psutil
        return psutil.Process().memory_info().rss / (1 << 30)
    except Exception:
        return 0.0


def ram_budget_gb(params_b: float, ram_gb: float) -> float:
    """How much RAM a model of this size is allowed on a machine of this size.

    The owner's rule: a 30B-class model gets 12 GB (its whole file, so
    nothing is read from the SSD while it runs), an 80B-class model gets
    12 GB on a 16 GB machine and 20 GB on a bigger one. Returns 0 when the
    machine is large enough that no limit is needed.

    A file smaller than its budget runs entirely from RAM, at full speed. A
    bigger file still runs, reading the rest from the SSD, and is slow for
    it -- so the budget is also what the hub uses to pick a file.
    """
    if params_b <= 0 or ram_gb <= 0:
        return 0.0
    if params_b < 20:
        want = min(8.0, max(2.0, params_b * 0.45))
    elif params_b < 45:
        want = 12.0                              # the 30B class: all of it in RAM
    elif params_b < 150:
        want = 12.0 if ram_gb <= 20 else 20.0    # the 80B class
    else:
        # the 150B+ class: far bigger than any desktop's RAM, so it always
        # gets a limit -- 20 GB on a small machine, 60% of a bigger one
        # (a 64 GB machine: 38 GB), leaving the rest for everything else
        want = 20.0 if ram_gb <= 40 else round(ram_gb * 0.6, 1)
    if ram_gb >= 48 and params_b < 150:
        return 0.0                               # plenty: no limit
    # never promise more than the machine can give without swapping
    ceiling = max(2.0, ram_gb - 4.0)
    return round(min(want, ceiling), 1)
