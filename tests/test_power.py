"""Battery settings lifted while a model runs, a 90% limit after a pause for
heat, and everything put back -- against a stand-in for the power plan."""
import json

import pytest

from revo import power
from revo.thermal import Reading, ThermalGuard


class Plan:
    scheme = "test-plan"

    def __init__(self, fail=()):
        self.v = {(True, "max"): 100, (False, "max"): 100,
                  (True, "max1"): 100, (False, "max1"): 100,
                  (True, "epp"): 33, (False, "epp"): 90,
                  (True, "epp1"): 33, (False, "epp1"): 80,
                  (True, "mincores"): 100, (False, "mincores"): 4,
                  (True, "mincores1"): 0, (False, "mincores1"): 0}
        self.start = dict(self.v)
        self.applied = 0
        self.fail = set(fail)

    def read(self, mains, key):
        return self.v.get((mains, key))

    def write(self, mains, key, value):
        if key in self.fail:
            return False
        self.v[(mains, key)] = value
        return True

    def apply(self):
        self.applied += 1
        return True


@pytest.fixture
def plan(tmp_path, monkeypatch):
    monkeypatch.setenv("REVO_HOME", str(tmp_path))
    power._reset_for_tests()
    yield Plan()
    power._reset_for_tests()


def test_battery_runs_as_mains_and_is_put_back(plan, tmp_path):
    plan.v[(True, "epp")] = 80                   # the laptop's own manager, on mains
    plan.v[(True, "epp1")] = 20                  # already faster: left alone
    plan.start = dict(plan.v)
    assert power.full_speed(plan)
    assert power.lifted()
    for mains in (True, False):
        assert plan.v[(mains, "epp")] == 33
        assert plan.v[(mains, "mincores")] == 100 and plan.v[(mains, "mincores1")] == 100
        assert plan.v[(mains, "max")] == 100     # the clock limit is not this one's to move
    assert plan.v[(True, "epp1")] == 20 and plan.v[(False, "epp1")] == 33
    saved = json.loads((tmp_path / "state" / "power.json").read_text())
    assert saved["saved"] == {"ac.epp": 80, "ac.mincores1": 0, "dc.epp": 90,
                              "dc.epp1": 80, "dc.mincores": 4, "dc.mincores1": 0}
    applied = plan.applied
    assert power.full_speed(plan) and plan.applied == applied  # nothing more to do
    plan.v[(False, "epp")] = 70                  # moved behind our back
    assert power.full_speed(plan) and plan.v[(False, "epp")] == 33
    assert power.restore(plan)
    assert plan.v == plan.start and not power.lifted()
    assert not (tmp_path / "state" / "power.json").exists()


def test_heat_limit_is_ninety_never_raises_and_is_put_back(plan):
    plan.v[(False, "max")] = 80                  # the user's own, lower limit
    plan.start = dict(plan.v)
    assert power.hold_back(90, plan) and power.held() == 90
    assert plan.v[(True, "max")] == 90 and plan.v[(True, "max1")] == 90
    assert plan.v[(False, "max")] == 80 and plan.v[(False, "max1")] == 90
    assert power.full_speed(plan)                # does not lift the heat limit
    assert plan.v[(True, "max")] == 90 and plan.v[(False, "max")] == 80
    assert power.release_hold(plan) and power.held() == 0
    assert plan.v[(True, "max")] == 100 and plan.v[(False, "max")] == 80
    assert plan.v[(False, "epp")] == 33          # full speed stays on
    assert power.hold_back(90, plan) and plan.v[(True, "max")] == 90
    assert power.restore(plan)
    assert plan.v == plan.start and power.held() == 0


def test_a_killed_run_is_undone_by_the_next(plan, tmp_path):
    assert power.full_speed(plan)
    changed = dict(plan.v)
    power._reset_for_tests()                     # the process died here
    assert plan.v == changed
    power._plan = None
    again = Plan()
    again.v = dict(changed)
    power._plan = again                          # as _get_plan would find it
    power._recover()
    assert power.restore(again)
    assert again.v == plan.start


def test_a_write_that_fails_leaves_nothing_behind(tmp_path, monkeypatch):
    monkeypatch.setenv("REVO_HOME", str(tmp_path))
    power._reset_for_tests()
    p = Plan(fail={"epp", "epp1", "mincores", "mincores1"})
    assert not power.full_speed(p)
    assert not power.lifted() and p.v == p.start
    assert power.restore(p) is False             # nothing was saved
    power._reset_for_tests()


def test_guard_calls_back_after_a_pause_for_heat():
    temps = iter([95.0, 95.0, 70.0])
    t = [0.0]
    called = []
    g = ThermalGuard(pause_c=92, resume_c=80, every=0.0,
                     read=lambda: Reading(temp_c=next(temps, 70.0), source="t"),
                     sleep=lambda s: t.__setitem__(0, t[0] + s),
                     clock=lambda: t[0], on_mains=lambda: True)
    g.after_pause = lambda: called.append(1)
    assert g.check() > 0
    assert called == [1]
    assert g.check() == 0 and called == [1]      # cool: no pause, no call
