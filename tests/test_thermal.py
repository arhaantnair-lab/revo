"""The pause-when-hot guard, driven by a made-up thermometer and clock."""
import asyncio
import threading

from revo.thermal import Reading, ThermalGuard, pause_label, read


class Fake:
    """A thermometer that replays a list of readings, and a clock that only
    moves when someone sleeps."""

    def __init__(self, temps):
        self.temps, self.i, self.now, self.slept = list(temps), 0, 0.0, 0.0

    def read(self):
        t = self.temps[min(self.i, len(self.temps) - 1)]
        self.i += 1
        return t if isinstance(t, Reading) else Reading(temp_c=t, source="fake")

    def sleep(self, s):
        self.now += s
        self.slept += s

    def guard(self, **kw):
        return ThermalGuard(read=self.read, sleep=self.sleep,
                            clock=lambda: self.now, **kw)


def test_cool_machine_never_waits():
    f = Fake([60, 70, 91.9])
    g = f.guard(every=0)
    assert [g.check() for _ in range(3)] == [0.0, 0.0, 0.0]
    assert f.slept == 0 and g.pauses == 0


def test_it_waits_until_the_resume_mark_not_just_below_the_pause_mark():
    # 95 pauses; 91, 85, 81 are under the pause mark but not yet cool; 80 is
    f = Fake([95, 91, 85, 81, 80, 60])
    said = []
    g = f.guard(every=0)
    waited = g.check(notify=said.append)
    assert waited == 4.0 and f.slept == 4.0 and g.pauses == 1
    assert said[0]["paused"] and said[0]["temp_c"] == 95
    assert [s["paused"] for s in said] == [True, True, True, True, False]
    assert said[-1]["temp_c"] == 80 and g.paused_seconds == 4.0
    assert g.check() == 0.0                       # and then it runs again


def test_readings_are_rate_limited():
    f = Fake([50])
    g = f.guard(every=2.0)
    for _ in range(100):
        g.check()
    assert f.i == 1
    f.now += 2.0
    g.check()
    assert f.i == 2


def test_cancel_ends_the_wait():
    f = Fake([99])                                # never cools
    stop = threading.Event()
    g = f.guard(every=0)
    g._sleep = lambda s: (f.sleep(s), stop.set() if f.now >= 3 else None)
    assert g.check(cancel=stop) == 3.0


def test_off_and_missing_sensor():
    f = Fake([120])
    assert f.guard(pause_c=0).check() == 0.0 and f.i == 0
    # no sensor at all: never pauses
    f = Fake([Reading()])
    assert f.guard(every=0).check() == 0.0
    # sensor disappears while paused: do not wait for ever
    f = Fake([95, Reading()])
    assert f.guard(every=0).check() == 1.0


def test_pressure_without_degrees_as_on_macos():
    hot = Reading(pressure=True, source="macOS thermal state: serious")
    ok = Reading(source="macOS thermal state: fair")
    f = Fake([hot, hot, ok])
    said = []
    assert f.guard(every=0).check(notify=said.append) == 2.0
    assert "heat pressure" in pause_label(said[0])


def test_resume_mark_is_kept_below_the_pause_mark():
    g = ThermalGuard(pause_c=70, resume_c=80)
    assert g.resume_c == 67


def test_labels():
    assert pause_label({"paused": True, "temp_c": 96.2, "resume_c": 80,
                        "waited": 12}) == "too hot (96°C): paused 12 s, resumes at 80°C"
    assert pause_label({"paused": False, "temp_c": 79.6, "waited": 41}) == \
        "cooled down (80°C); carrying on after 41 s"


def test_the_real_probe_does_not_raise():
    r = read()
    assert r.temp_c is None or -20 < r.temp_c < 150


def test_generation_pauses_and_gives_the_same_answer(tmp_path):
    """A real (tiny) model: a heat spike mid-answer pauses the engine, the
    front end is told, the answer is the same tokens as without the spike,
    and the wait is not counted in the speed."""
    import numpy as np
    from test_glm import _build
    from revo.config import Config
    from revo.engine.core import CoreEngine
    from revo.engine.base import GenParams

    first, _ = _build(tmp_path, np.random.default_rng(3))

    class P:                                       # the little a plan must have
        ctx = 256

    async def run(temps):
        cfg = Config()
        eng = CoreEngine(P(), first, cfg, n_ctx=256, threads=2)
        await eng.start()
        # the tiny model's vocabulary cannot spell a real prompt
        eng.model.tok.encode = lambda text, **kw: [5, 9, 17, 3, 11, 20]
        f = Fake(temps)
        eng.guard = f.guard(every=0)
        text, events, done = "", [], None
        async for ch in eng.chat([{"role": "user", "content": "a b c"}],
                                 GenParams(max_tokens=12, temperature=0.0)):
            if ch.progress and ch.progress.get("thermal"):
                events.append(ch.progress["thermal"])
            text += (ch.text or "") + (ch.reasoning or "")
            if ch.done:
                done = ch
        await eng.stop()
        return text, events, done, f

    cool = asyncio.run(run([50]))
    spike = asyncio.run(run([50] * 6 + [97, 96, 90, 79] + [50]))
    assert cool[1] == [] and cool[3].slept == 0
    assert spike[3].slept == 3.0
    assert spike[1][0]["paused"] and not spike[1][-1]["paused"]
    assert spike[1][0]["label"].startswith("too hot (97°C)")
    assert spike[0] == cool[0]
    assert spike[2].usage == cool[2].usage


def _speeds(*pcts, temp=27.9):
    return [Reading(temp_c=temp, source="fake", speed_pct=p) for p in pcts]


def test_a_collapsed_clock_pauses_even_when_the_thermometer_is_stuck():
    """The laptop this was written on reads 27.9 C whatever happens. The
    clock is the only sign: 180% of nominal when healthy, 40% when choked."""
    f = Fake(_speeds(180, 175, 120, 110, 40, 38, 41, 170))
    said = []
    g = f.guard(every=0, on_mains=lambda: False)
    waits = [g.check(notify=said.append) for _ in range(7)]
    # the ordinary drop from burst to sustained speed (180 -> 110) is not a stall
    assert waits[:6] == [0.0] * 6
    assert waits[6] == 30.0 and g.pauses == 1
    assert said[0]["stalled"] and "held to 41% of its normal speed" in pause_label(said[0])
    assert pause_label(said[-1]) == "rested 30 s; carrying on"
    assert g.check() == 0.0


def test_a_short_dip_is_not_a_stall():
    f = Fake(_speeds(180, 40, 40, 170, 40, 40, 170))
    g = f.guard(every=0, on_mains=lambda: True)
    assert sum(g.check() for _ in range(7)) == 0.0


def test_a_reading_across_an_idle_gap_is_ignored():
    f = Fake(_speeds(180, 30, 30, 30))
    g = f.guard(every=2.0, on_mains=lambda: True)
    for _ in range(4):
        assert g.check() == 0.0
        f.now += 60.0                              # a minute between replies
    assert g.pauses == 0


def test_choked_from_the_first_token_rests_twice_then_stops_pausing():
    """What was measured: the clock at 40-60% of nominal from the start, and
    minutes of rest changed nothing. Two rests, then say so and carry on."""
    f = Fake(_speeds(*[50] * 200))
    said = []
    g = f.guard(every=0, on_mains=lambda: True)
    waits = [w for w in (g.check(notify=said.append) for _ in range(60)) if w]
    assert waits == [30.0, 60.0]
    gave_up = [e for e in said if e.get("gave_up")]
    assert len(gave_up) == 1 and "pause is not what fixes" in pause_label(gave_up[0])
    # ... and it tries again after ten minutes
    f.now += 600.0
    assert [w for w in (g.check() for _ in range(5)) if w] == [30.0]


def test_a_rest_that_works_starts_the_count_again():
    # the first reading of a run, and the first after a rest, span idle
    # time, so they are not counted
    f = Fake(_speeds(50, 50, 50, 50, 150, 150, 50, 50, 50, 150, 150, 50, 50, 50, 150))
    g = f.guard(every=0, on_mains=lambda: True)
    waits = [w for w in (g.check() for _ in range(15)) if w]
    assert waits == [30.0, 30.0, 30.0]


def test_a_slow_clock_on_battery_is_not_overheating():
    f = Fake(_speeds(*[55] * 10))
    g = f.guard(every=0, on_mains=lambda: False)
    assert sum(g.check() for _ in range(10)) == 0.0
