"""Full speed on battery, and a gentle limit instead of a collapse.

Windows keeps two sets of processor settings in a power plan, one for mains
and one for battery. On the laptop this was written on the battery set asks
for efficiency over speed (90 on a scale where mains has 33) and lets all
but 4% of the cores be parked, where mains keeps every core awake. That is
the system holding the processor back on battery, and it is a setting, not
a law: `full_speed()` sets both to "prefer speed, park nothing" while a
model is loaded, and `restore()` puts back what was there. The laptop's own
power manager turned out to rewrite these values by itself every so often,
so the engine calls `full_speed()` again every few seconds while it
generates; it writes only when something has drifted.

`hold_back(90)` is for the other case: the machine is overheating and
something has to give. Limiting the processor to 90% of its nominal speed
turns off its short bursts far above nominal, which is where most of the
heat comes from, and leaves every core running. Left alone, the firmware's
own answer on that laptop is 39% speed with 8 of 12 logical processors
parked.

Everything changed is written to `state/power.json` first, so a run that
is killed is undone by the next one. Nothing here needs administrator
rights. Linux and macOS: nothing to do without root, so these are no-ops
there. REVO_POWER=0 turns the whole module off.
"""
from __future__ import annotations

import atexit
import ctypes
import json
import os
import sys
import threading
import uuid
from pathlib import Path
from typing import Optional

SUB_PROCESSOR = "54533251-82be-4824-96c1-47b60b740d00"
# the "1" settings are the same thing for the efficiency cores
SETTINGS = {
    "max": "bc5038f7-23e0-4960-96da-33abaf5935ec",        # most the clock may be, %
    "max1": "bc5038f7-23e0-4960-96da-33abaf5935ed",
    "epp": "36687f9e-e3a5-4dbf-b1dc-15eb381c6863",        # 0 = speed, 100 = efficiency
    "epp1": "36687f9e-e3a5-4dbf-b1dc-15eb381c6864",
    "mincores": "0cc5b647-c1df-4637-891a-dec35c318583",   # % of cores never parked
    "mincores1": "0cc5b647-c1df-4637-891a-dec35c318584",
}


class _GUID(ctypes.Structure):
    _fields_ = [("a", ctypes.c_ulong), ("b", ctypes.c_ushort),
                ("c", ctypes.c_ushort), ("d", ctypes.c_ubyte * 8)]


def _guid(s: str) -> _GUID:
    return _GUID.from_buffer_copy(uuid.UUID(s).bytes_le)


class WindowsPlan:
    """The active power plan, through powrprof.dll."""

    def __init__(self):
        self._pp = ctypes.WinDLL("powrprof")
        self._k32 = ctypes.WinDLL("kernel32")
        P = ctypes.POINTER(_GUID)
        vp, dw = ctypes.c_void_p, ctypes.c_ulong
        self._pp.PowerGetActiveScheme.argtypes = [vp, ctypes.POINTER(P)]
        for name in ("PowerReadACValueIndex", "PowerReadDCValueIndex"):
            getattr(self._pp, name).argtypes = [vp, P, P, P, ctypes.POINTER(dw)]
        for name in ("PowerWriteACValueIndex", "PowerWriteDCValueIndex"):
            getattr(self._pp, name).argtypes = [vp, P, P, P, dw]
        self._pp.PowerSetActiveScheme.argtypes = [vp, P]
        self._k32.LocalFree.argtypes = [vp]
        self._k32.LocalFree.restype = vp
        p = P()
        if self._pp.PowerGetActiveScheme(None, ctypes.byref(p)) != 0 or not p:
            raise OSError("no active power plan")
        self._scheme = _GUID.from_buffer_copy(p.contents)
        self._k32.LocalFree(ctypes.cast(p, vp))
        self._sub = _guid(SUB_PROCESSOR)
        self.scheme = str(uuid.UUID(bytes_le=bytes(self._scheme)))

    def read(self, mains: bool, key: str) -> Optional[int]:
        fn = self._pp.PowerReadACValueIndex if mains else self._pp.PowerReadDCValueIndex
        v = ctypes.c_ulong(0)
        g = _guid(SETTINGS[key])
        if fn(None, ctypes.byref(self._scheme), ctypes.byref(self._sub),
              ctypes.byref(g), ctypes.byref(v)) != 0:
            return None
        return int(v.value)

    def write(self, mains: bool, key: str, value: int) -> bool:
        fn = self._pp.PowerWriteACValueIndex if mains else self._pp.PowerWriteDCValueIndex
        g = _guid(SETTINGS[key])
        return fn(None, ctypes.byref(self._scheme), ctypes.byref(self._sub),
                  ctypes.byref(g), int(value)) == 0

    def apply(self) -> bool:
        """Settings take effect when the plan is made active again."""
        return self._pp.PowerSetActiveScheme(None, ctypes.byref(self._scheme)) == 0


_lock = threading.Lock()
_plan = None                 # the plan being changed, or False when there is none
_saved: dict[str, int] = {}  # "dc.epp" -> the value before revo touched it
_lifted = False
_held: int = 0               # the limit in force, 0 = none
_hooked = False


def _state_file() -> Path:
    from .config import state_dir
    return state_dir() / "power.json"


def _off() -> bool:
    return os.environ.get("REVO_POWER", "") == "0"


def _get_plan(plan=None):
    """The plan to work on; `plan` is for the tests."""
    global _plan
    if plan is not None:
        _plan = plan
    if _plan is None:
        _plan = False
        if sys.platform == "win32" and not _off():
            try:
                _plan = WindowsPlan()
            except Exception:
                _plan = False
        if _plan:
            _recover()
    return _plan or None


def _recover() -> None:
    """Values a killed run left changed: remember them, so that this run's
    restore() puts back what the user had and not what revo set."""
    try:
        d = json.loads(_state_file().read_text())
        if d.get("scheme") == getattr(_plan, "scheme", None):
            for k, v in dict(d.get("saved", {})).items():
                _saved.setdefault(str(k), int(v))
            if _saved:
                _remember()          # and undo them when this run ends
    except Exception:
        pass


def _remember() -> None:
    global _hooked
    try:
        f = _state_file()
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"scheme": getattr(_plan, "scheme", ""),
                                 "saved": _saved}))
    except Exception:
        pass
    if not _hooked:
        _hooked = True
        atexit.register(restore)


def _set(plan, mains: bool, key: str, value: int) -> bool:
    """Write one value, noting what it was the first time. True if written."""
    now = plan.read(mains, key)
    if now is None or now == value:
        return False
    name = ("ac." if mains else "dc.") + key
    first = name not in _saved
    if first:
        _saved[name] = now
        _remember()                  # on disk before the system is touched
    if not plan.write(mains, key, value):
        if first:
            _saved.pop(name, None)
            _remember()
        return False
    return True


# What "not held back" means: Windows' own mains defaults for a balanced
# plan (prefer speed 33 on its 0-100 scale), and no core parked.
FULL = {"epp": 33, "epp1": 33, "mincores": 100, "mincores1": 100}


def full_speed(plan=None) -> bool:
    """Run the processor as a balanced plan does on mains, on battery too:
    prefer speed, park no cores. Both the battery and the mains values are
    set, because some laptops' own power managers rewrite the mains ones as
    well (seen here: mains at "efficiency 80, all but 4% of cores may park"
    while idle). Values already at least that fast are left alone, and so
    is any limit on the clock itself. Safe to call again and again: it
    writes only what has drifted. True when the settings are in force."""
    global _lifted
    with _lock:
        p = _get_plan(plan)
        if p is None:
            return False
        changed = False
        ok = True
        for mains in (True, False):
            for key, want in FULL.items():
                now = p.read(mains, key)
                if now is None:
                    continue
                sparing = now > want if key.startswith("epp") else now < want
                if sparing:
                    if _set(p, mains, key, want):
                        changed = True
                    else:
                        ok = False
        if changed:
            p.apply()
        _lifted = ok
        return ok


def lifted() -> bool:
    """Whether battery is being treated as mains right now."""
    return _lifted


def hold_back(pct: int = 90, plan=None) -> bool:
    """The machine is overheating: limit the processor to pct% of its
    nominal speed, on mains and on battery, until restore(). Never raises a
    limit that is already lower. True when the limit is in force."""
    global _held
    pct = max(50, min(100, int(pct)))
    with _lock:
        p = _get_plan(plan)
        if p is None or pct >= 100:
            return False
        changed = False
        for mains in (True, False):
            for key in ("max", "max1"):
                now = p.read(mains, key)
                if now is not None and now > pct and _set(p, mains, key, pct):
                    changed = True
        if changed:
            p.apply()
        top = [p.read(m, "max") for m in (True, False)]
        if all(v is not None and v <= pct for v in top):
            _held = pct
        return bool(_held)


def release_hold(plan=None) -> bool:
    """The machine has stayed cool: take the heat limit off again."""
    global _held
    with _lock:
        p = _get_plan(plan)
        if p is None or not _held:
            return False
        for name in [n for n in _saved if n.split(".", 1)[1] in ("max", "max1")]:
            side, key = name.split(".", 1)
            if p.write(side == "ac", key, _saved[name]):
                del _saved[name]
        p.apply()
        _held = 0
        _remember()
        return True


def held() -> int:
    """The heat limit in force (percent), or 0."""
    return _held


def restore(plan=None) -> bool:
    """Put back everything this module changed."""
    global _lifted, _held
    with _lock:
        p = _get_plan(plan)
        _lifted, _held = False, 0
        if p is None or not _saved:
            return False
        left = {}
        for name, value in list(_saved.items()):
            side, key = name.split(".", 1)
            if key not in SETTINGS or not p.write(side == "ac", key, value):
                left[name] = value
        p.apply()
        _saved.clear()
        _saved.update(left)
        try:
            if _saved:
                _remember()
            else:
                _state_file().unlink(missing_ok=True)
        except Exception:
            pass
        return not left


def _reset_for_tests() -> None:
    global _plan, _lifted, _held
    _plan, _lifted, _held = None, False, 0
    _saved.clear()
