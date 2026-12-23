"""Pause when the computer is too hot, carry on when it has cooled.

A model keeps every core busy for minutes. A thin laptop answers that by
getting hot, then slowing the processor, and in the worst case switching
off. The guard here is asked between tokens; when the machine is too hot it
waits, with the cores idle, until the temperature is back under a lower
mark, and then generation carries on from the same token.

What "too hot" can be read from differs by system, and none of them needs
administrator rights:

  Windows  the firmware's thermal zones (degrees), and whether the firmware
           is already holding the processor back for heat. On many laptops
           the zone is the processor; on some it is a board sensor that
           never moves (the laptop this was written on reads 27.9°C idle
           and at full load). So there is a second signal that needs no
           sensor: the processor's clock speed while the model runs. On
           mains a healthy processor under load runs at or above its
           nominal speed. When it stays under 70% of nominal (or under 40%
           of the best this run has seen), the firmware is choking it --
           which is what overheating looks like from outside -- and revo
           rests for 30 s, then for 60. If the speed is still not back, a
           pause is not what fixes it: revo says so, carries on slowly and
           does not try again for ten minutes. Measured on that laptop in
           that state: clock 40-60% of nominal, a 0.6B model at 2.6 tok/s
           against 41 when healthy, and three and a half minutes of rest
           did not change it -- which is why the rests are capped.
  Linux    the kernel's sensors (degrees), the processor's own when present.
  macOS    the system's thermal state (nominal, fair, serious, critical).
           Degrees are not available without extra rights, so the pause is
           at "serious" and the resume at "fair" or better.
"""

from __future__ import annotations

import ctypes
import sys
import time
from dataclasses import dataclass
from typing import Callable, Optional

PAUSE_C = 92.0          # pause at or above this
RESUME_C = 80.0         # carry on at or below this


@dataclass
class Reading:
    temp_c: Optional[float] = None   # hottest sensor, or None when there is none
    pressure: bool = False           # the system itself says it is too hot
    source: str = ""                 # where the figures came from
    speed_pct: Optional[float] = None  # processor clock, % of its nominal speed

    @property
    def known(self) -> bool:
        return self.temp_c is not None or bool(self.source)


# ---------------------------------------------------------------- Windows
class _WinZones:
    """The "Thermal Zone Information" performance counters, read in place."""

    def __init__(self):
        from ctypes import wintypes
        self.pdh = ctypes.WinDLL("pdh.dll")
        self.q = wintypes.HANDLE()
        if self.pdh.PdhOpenQueryW(None, 0, ctypes.byref(self.q)):
            raise OSError("no performance counters")
        self.temp = self._add(r"\Thermal Zone Information(*)\High Precision Temperature")
        self.limit = self._add(r"\Thermal Zone Information(*)\% Passive Limit")
        try:
            self.speed = self._add(
                r"\Processor Information(_Total)\% Processor Performance")
        except OSError:
            self.speed = None

    def _add(self, path: str):
        from ctypes import wintypes
        h = wintypes.HANDLE()
        add = self.pdh.PdhAddEnglishCounterW
        add.argtypes = [wintypes.HANDLE, wintypes.LPCWSTR, ctypes.c_void_p,
                        ctypes.POINTER(wintypes.HANDLE)]
        if add(self.q, path, None, ctypes.byref(h)):
            raise OSError(f"no counter {path}")
        return h

    def _values(self, counter) -> list[float]:
        from ctypes import wintypes

        class _Item(ctypes.Structure):
            _fields_ = [("name", wintypes.LPWSTR), ("status", wintypes.DWORD),
                        ("value", ctypes.c_double)]

        get = self.pdh.PdhGetFormattedCounterArrayW
        get.argtypes = [wintypes.HANDLE, wintypes.DWORD,
                        ctypes.POINTER(wintypes.DWORD),
                        ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
        size, count = wintypes.DWORD(0), wintypes.DWORD(0)
        fmt = 0x00000200 | 0x00008000            # as a double, no 100% cap
        get(counter, fmt, ctypes.byref(size), ctypes.byref(count), None)
        if not size.value:
            return []
        buf = ctypes.create_string_buffer(size.value)
        if get(counter, fmt, ctypes.byref(size), ctypes.byref(count), buf):
            return []
        items = ctypes.cast(buf, ctypes.POINTER(_Item))
        return [items[i].value for i in range(count.value)
                if items[i].status in (0, 1)]

    def read(self) -> Reading:
        from ctypes import wintypes
        collect = self.pdh.PdhCollectQueryData
        collect.argtypes = [wintypes.HANDLE]
        if collect(self.q):
            return Reading()
        # tenths of a kelvin; a zone the firmware does not fill reads 0
        temps = [v / 10.0 - 273.15 for v in self._values(self.temp) if v > 2000]
        limits = self._values(self.limit)
        # a rate: empty on the first call, then the average since the last
        speed = self._values(self.speed) if self.speed is not None else []
        return Reading(temp_c=max(temps) if temps else None,
                       pressure=any(0 <= v < 100 for v in limits),
                       source="firmware thermal zone",
                       speed_pct=speed[0] if speed and speed[0] > 0 else None)


# ------------------------------------------------------------------ Linux
_CPU_SENSORS = ("coretemp", "k10temp", "zenpower", "cpu_thermal", "cpu-thermal",
                "soc_thermal", "cpu", "x86_pkg_temp")


def _read_linux() -> Reading:
    import psutil  # type: ignore
    all_ = psutil.sensors_temperatures() or {}
    own = {k: v for k, v in all_.items()
           if any(k.lower().startswith(n) for n in _CPU_SENSORS)}
    pick = own or {k: v for k, v in all_.items() if k.lower() == "acpitz"}
    temps = [float(t.current) for v in pick.values() for t in v
             if t.current and 0 < t.current < 150]
    if not temps:
        return Reading()
    return Reading(temp_c=max(temps),
                   source="processor sensor" if own else "board sensor")


# ------------------------------------------------------------------ macOS
_MAC_STATES = ("nominal", "fair", "serious", "critical")


def _mac_state() -> int:
    """NSProcessInfo.thermalState: 0 nominal, 1 fair, 2 serious, 3 critical."""
    import ctypes.util
    objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
    ctypes.cdll.LoadLibrary(
        "/System/Library/Frameworks/Foundation.framework/Foundation")
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    addr = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
    as_id = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(addr)
    as_int = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p)(addr)
    info = as_id(objc.objc_getClass(b"NSProcessInfo"),
                 objc.sel_registerName(b"processInfo"))
    return int(as_int(info, objc.sel_registerName(b"thermalState")))


def _read_mac() -> Reading:
    s = _mac_state()
    name = _MAC_STATES[s] if 0 <= s < len(_MAC_STATES) else str(s)
    return Reading(temp_c=None, pressure=s >= 2,
                   source=f"macOS thermal state: {name}")


# ------------------------------------------------------------------ common
_win: Optional[_WinZones] = None
_dead = False


def read() -> Reading:
    """What this machine reports now. An empty Reading when it reports nothing."""
    global _win, _dead
    if _dead:
        return Reading()
    try:
        if sys.platform == "win32":
            if _win is None:
                _win = _WinZones()
            return _win.read()
        if sys.platform == "darwin":
            return _read_mac()
        return _read_linux()
    except Exception:
        _dead = True                 # do not retry a probe that cannot work
        return Reading()


def describe(r: Reading) -> str:
    if not r.known:
        return "no temperature reading on this machine"
    bits = []
    if r.temp_c is not None:
        bits.append(f"{r.temp_c:.0f}°C")
    if r.pressure:
        bits.append("the system is holding the processor back for heat")
    if r.speed_pct is not None:
        bits.append(f"processor clock {r.speed_pct:.0f}% of nominal")
    return ", ".join(bits) + f" ({r.source})" if bits else r.source


def _on_mains() -> bool:
    try:
        from .hw import on_battery
        return on_battery() is False
    except Exception:
        return False


class ThermalGuard:
    """Asked between tokens; blocks while the machine is too hot.

    pause_c / resume_c: degrees. pause_c <= 0 turns the guard off. A system
    that reports heat pressure but no degrees (macOS) pauses on pressure and
    resumes when it is gone.
    """

    def __init__(self, pause_c: float = PAUSE_C, resume_c: float = RESUME_C,
                 every: float = 2.0, read: Callable[[], Reading] = read,
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic,
                 on_mains: Optional[Callable[[], bool]] = None,
                 rest_when_slow: bool = True):
        # False: heat is the only reason to rest; a slow clock is left alone
        self.rest_when_slow = bool(rest_when_slow)
        self.pause_c = float(pause_c)
        # the resume mark must sit below the pause mark, or it would flap
        self.resume_c = min(float(resume_c), self.pause_c - 3.0)
        self.every = every
        self._read, self._sleep, self._clock = read, sleep, clock
        self._next = 0.0
        self._last_check = -1e9
        self.best_speed = 0.0        # the fastest clock seen while generating
        self._slow = 0               # checks in a row with the clock collapsed
        self.stall_ratio = 0.4       # "collapsed" = under this share of the best
        self.stall_checks = 3        # ... for this many checks in a row
        self.stall_floor = 70.0      # on mains, under this % of nominal is collapsed
        self.cooloff = 30.0          # seconds to rest when that happens, at first
        self.max_rests = 2           # rests in a row that may fail (30 s, 60 s)
        self.retry_after = 600.0     # then leave it alone for this long
        self._rest = self.cooloff
        self._failed = 0             # rests since the clock was last healthy
        self._quiet_until = -1e9
        self._on_mains = on_mains or _on_mains
        # called once a pause for heat is over (and when resting did not
        # help): the engine uses it to limit the processor a little
        self.after_pause: Optional[Callable[[], None]] = None
        self.paused_seconds = 0.0
        self.pauses = 0
        self.last = Reading()

    @property
    def on(self) -> bool:
        return self.pause_c > 0

    def _hot(self, r: Reading) -> bool:
        return r.pressure or (r.temp_c is not None and r.temp_c >= self.pause_c)

    def _cool(self, r: Reading) -> bool:
        if not r.known:
            return True              # the sensor went away: do not wait for ever
        return not r.pressure and (r.temp_c is None or r.temp_c <= self.resume_c)

    def check(self, cancel=None, notify: Optional[Callable[[dict], None]] = None) -> float:
        """Return at once when cool enough; otherwise wait, and return the
        seconds waited. `cancel` is an Event that ends the wait early;
        `notify` is told when the pause starts, while it lasts and when it ends."""
        if not self.on:
            return 0.0
        now = self._clock()
        if now < self._next:
            return 0.0
        self._next = now + self.every
        r = self.last = self._read()
        # a reading that spans an idle gap says nothing about running flat out
        fresh = now - self._last_check <= self.every * 3
        self._last_check = now
        stalled = False
        if r.speed_pct is not None and fresh and self.rest_when_slow:
            low = r.speed_pct < self.best_speed * self.stall_ratio
            if not low and r.speed_pct < self.stall_floor:
                low = bool(self._on_mains())     # on battery a slow clock is policy
            if low:
                self._slow += 1
            else:
                self._slow = 0
                if r.speed_pct >= self.stall_floor:
                    self._rest = self.cooloff    # healthy again: start over
                    self._failed = 0
            self.best_speed = max(self.best_speed, r.speed_pct)
            stalled = self._slow >= self.stall_checks and now >= self._quiet_until
            if stalled and self._failed >= self.max_rests and not self._hot(r):
                # rested twice and it is no faster: resting is not the cure
                self._quiet_until = now + self.retry_after
                self._failed, self._rest, self._slow = 0, self.cooloff, 0
                if notify:
                    notify({"paused": False, "stalled": True, "gave_up": True,
                            "speed_pct": r.speed_pct, "waited": 0.0,
                            "temp_c": None, "pressure": False})
                self._held_back()
                return 0.0
        if not self._hot(r) and not stalled:
            return 0.0
        self.pauses += 1
        self._slow = 0
        t0 = self._clock()
        if stalled and not self._hot(r):
            # no thermometer to wait on: rest for a fixed time, then try again
            rest = self._rest
            self._rest *= 2
            self._failed += 1
            slow = {"paused": True, "temp_c": None, "pressure": False,
                    "stalled": True, "speed_pct": r.speed_pct, "cooloff": rest}
            if notify:
                notify(dict(slow, waited=0.0))
            while self._clock() - t0 < rest:
                if cancel is not None and cancel.is_set():
                    break
                self._sleep(1.0)
                if notify and self._clock() - t0 < rest:
                    notify(dict(slow, waited=self._clock() - t0))
            waited = self._clock() - t0
            self.paused_seconds += waited
            self._next = self._clock() + self.every
            self._last_check = -1e9
            if notify:
                notify(dict(slow, paused=False, waited=waited))
            self._held_back()
            return waited

        def tell(paused: bool, r: Reading) -> None:
            if notify:
                notify({"paused": paused, "temp_c": r.temp_c,
                        "pressure": r.pressure, "resume_c": self.resume_c,
                        "waited": self._clock() - t0})

        tell(True, r)
        while True:
            if cancel is not None and cancel.is_set():
                break
            self._sleep(1.0)
            r = self.last = self._read()
            if self._cool(r):
                break
            tell(True, r)
        waited = self._clock() - t0
        self.paused_seconds += waited
        self._next = self._clock() + self.every
        tell(False, r)
        self._held_back()
        return waited

    def _held_back(self) -> None:
        if self.after_pause is not None:
            try:
                self.after_pause()
            except Exception:
                pass


def pause_label(p: dict) -> str:
    """One line for a pause event: 'too hot (96°C): paused 12 s, resumes at 80°C'."""
    t = p.get("temp_c")
    if p.get("gave_up"):
        return (f"resting did not bring the processor's speed back (still "
                f"{p['speed_pct']:.0f}% of normal), so a pause is not what fixes "
                f"this; carrying on slowly")
    if p.get("stalled"):
        if not p.get("paused"):
            return f"rested {p.get('waited', 0):.0f} s; carrying on"
        return (f"the processor is being held to {p['speed_pct']:.0f}% of its "
                f"normal speed (overheating looks like this): resting "
                f"{max(0, p['cooloff'] - p.get('waited', 0)):.0f} s")
    heat = f"{t:.0f}°C" if t is not None else "the system reports heat pressure"
    if not p.get("paused"):
        return f"cooled down ({heat}); carrying on after {p.get('waited', 0):.0f} s"
    goal = (f"resumes at {p.get('resume_c', RESUME_C):.0f}°C" if t is not None
            else "resumes when the system has cooled")
    return f"too hot ({heat}): paused {p.get('waited', 0):.0f} s, {goal}"
