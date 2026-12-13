"""Work of failed angle attempts and continuation paths."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from ventorum.airfoil import airfoil
from ventorum.panel2d import vii
from ventorum.panel2d import viscous as vs

_KW = dict(ncrit=9.0, xtr=(1.0, 1.0), height=None, height_reference="pivot", wake_length=1.0, n_wake=30)


@pytest.mark.parametrize("window", [False, True])
def test_probe_records_whether_a_retry_can_change_the_stop(monkeypatch, window):
    """Only a residual-window stop permits another Newton step in the cold attempt."""
    setup = vs.prepare_case(airfoil("0012", n_points=61), 0.0, 1e6, **_KW)
    monkeypatch.setattr(vii, "_early_stop", lambda *a, **kw: vii._EarlyStop("stagnation", "stop", window))
    result = vs._solve_one(setup, vii.initial_state(setup), 1e-6, 50, 1.0)
    assert result.status == "stagnation"
    assert result._window_stop is window


@pytest.mark.parametrize("window", [False, True])
def test_reuse_probe_keeps_the_retry_and_the_remaining_budget(monkeypatch, window):
    """A failed probe can save work. It cannot extend a later attempt or block a retry."""
    coords = airfoil("0012", n_points=61).coords
    ctl = vs._AngleWork(6.0, vs.StopRules(work_budget=20))
    prepared = []
    starts = []
    solves = []
    prepare = vs.prepare_case

    def counted(body, alpha, re, **kw):
        prepared.append(alpha)
        return prepare(body, alpha, re, **kw)

    def estimate(setup, sweeps=0, relax=None):
        starts.append((setup.sys.alpha, sweeps))
        return vii.CaseState(np.full((setup.n_st, 3), float(sweeps)), 1)

    def solve(setups, states, *, omega0, retry_window, **kwargs):
        alpha = setups[0].sys.alpha
        start = states[0]
        sweeps = int(start.x[0, 0])
        solves.append((alpha, sweeps, omega0[0], retry_window))
        start.x.fill(-1)  # A Newton solve changes its input in place.
        ok = window and retry_window and sweeps > 0
        result = vii.NewtonResult(start, None, ok, 3, 0.0 if ok else 2e-3, "stop", 4,
                                  "converged" if ok else "stagnation")
        result._window_stop = window and sweeps > 0 and not retry_window
        return [result]

    monkeypatch.setattr(vs, "zero_lift_angle", lambda *args: 0.0)
    monkeypatch.setattr(vs, "prepare_case", counted)
    monkeypatch.setattr(vii, "initial_state", estimate)
    monkeypatch.setattr(vii, "newton_solve", solve)
    _, result = vs._cold_path(coords, 6.0, 1e6, 1e-6, 50, _KW, ctl=ctl)
    assert result.converged is window
    assert prepared == [6.0, 0.0]
    assert starts == [(6.0, vii.QS_SWEEPS), (0.0, 0), (0.0, vii.QS_SWEEPS), (6.0, 0)]
    target = [s[1:] for s in solves if s[0] == 6.0]
    last = (vii.QS_SWEEPS, 1.0, True) if window else (0, 1.0, False)
    assert target == [(vii.QS_SWEEPS, 1.0, False), (0, 1 / 64, False), last]
    assert ctl.cap(50) == 20 - (3 if window else 4) * 3
    assert ctl.counters() == {"newton_iterations": 18, "linear_solves": 24, "newton_solves": 6}


def _mock_path(monkeypatch):
    """Converge each intermediate step in two iterations. Fail at the target angle [deg]."""
    visited = []

    @dataclass
    class Setup:
        sys: SimpleNamespace
        wake_weights: str

    def prepare(body, alpha, re, **kw):
        return Setup(SimpleNamespace(alpha=alpha, nodes=body, wake_nodes=body), kw.get("wake_weights", "length"))

    def solve(setups, states, *, max_iter, **kwargs):
        a = setups[0].sys.alpha
        visited.append(a)
        iters = min(2, max_iter)
        ok = iters == 2 and abs(a) < 88
        status = "converged" if ok else "max_iter"
        return [vii.NewtonResult(states[0], None, ok, iters, 0.0 if ok else 1.0, status, iters, status)]

    monkeypatch.setattr(vs, "zero_lift_angle", lambda *args: 0.0)
    monkeypatch.setattr(vs, "prepare_case", prepare)
    monkeypatch.setattr(vs, "warm_state", lambda setup, prev, state: state.copy())
    monkeypatch.setattr(vii, "initial_state", lambda *a, **kw: vii.CaseState(np.zeros((3, 3)), 1))
    monkeypatch.setattr(vii, "newton_solve", solve)
    return visited


@pytest.mark.parametrize("alpha", [-89.0, 89.0])
def test_far_path_cannot_spend_a_new_budget_per_step(monkeypatch, alpha):
    """A far angle charges both wake maps and all stages to one budget."""
    visited = _mock_path(monkeypatch)
    rules = vs.StopRules(work_budget=55)
    row, _ = vs.finish_angle(np.zeros((3, 2)), alpha, 1e6, None, 1e-6, 50, {}, rules=rules)
    assert not row["converged"] and np.isnan(row["Cl"])
    assert row["newton_iterations"] <= rules.work_budget
    assert "work budget" in row["reason"]
    assert visited[0] == alpha and 0.0 in visited
    assert row["newton_solves"] == len(visited)


def test_path_without_enough_iterations_for_one_per_step_is_not_started(monkeypatch):
    """The solver still tries the actual angle if the path cannot fit."""
    visited = _mock_path(monkeypatch)
    rules = vs.StopRules(work_budget=9)
    row, _ = vs.finish_angle(np.zeros((3, 2)), 89.0, 1e6, None, 1e-6, 50, {}, rules=rules)
    assert not row["converged"]
    assert row["newton_iterations"] <= rules.work_budget
    assert "continuation path" in row["reason"] and "work budget" in row["reason"]
    assert visited and set(visited) == {89.0}


def test_far_angle_cannot_persist_a_budget_cut_start_for_normal_angles(monkeypatch):
    """The zero-lift start of an ordinary path keeps its independent limit."""
    _mock_path(monkeypatch)
    cache = {}
    rules = vs.StopRules(work_budget=60)
    calls = []

    def cold(setup, tol, max_iter, bk, ctl, *, retry=True):
        a = setup.sys.alpha
        cap = ctl.check(max_iter, a)
        if a == 0.0:
            calls.append(cap)
        result = vii.NewtonResult(None, None, False, cap, 1.0, "iteration limit", cap, "max_iter")
        ctl.add(setup, result, cap, max_iter)
        return result

    monkeypatch.setattr(vs, "_cold_solve", cold)
    vs.finish_angle(np.zeros((3, 2)), 89.0, 1e6, None, 1e-6, 100, {}, rules=rules, cache=cache)
    monkeypatch.setattr(vs, "_angle_probe", lambda *a: None)
    vs.finish_angle(np.zeros((3, 2)), 6.0, 1e6, None, 1e-6, 100, {}, rules=rules, cache=cache)
    assert calls == [58, 100]


@pytest.mark.parametrize("budget", [0, 150])
def test_far_path_that_fits_still_reaches_the_target(monkeypatch, budget):
    """No angle cutoff. A cheap path can still converge after a failed probe."""
    visited = _mock_path(monkeypatch)
    monkeypatch.setattr(vs, "_angle_probe", lambda *a: None)
    ctl = vs._AngleWork(80.0, vs.StopRules(work_budget=budget))
    setup, result = vs._cold_path(None, 80.0, 1e6, 1e-6, 50, {}, ctl=ctl)
    assert result.converged and setup.sys.alpha == 80.0
    assert visited == list(range(0, 81, 2))
    assert ctl.counters()["newton_iterations"] == 82


@pytest.mark.slow
def test_broadside_failure_keeps_nan_loads_within_one_budget():
    """A near broadside section must not run hundreds of iterations beyond the budget."""
    coords = airfoil("0012", n_points=121)
    with pytest.warns(UserWarning, match="did not converge"):
        result = vs.solve_viscous(coords, 89.0, 1e6)
    assert not result.converged
    assert np.isnan(result.Cl) and np.isnan(result.Cd) and np.isnan(result.Cm)
    assert np.all(np.isnan(result.Cp))
    assert result.reason
    assert 0 < result.newton_iterations <= vs.WORK_BUDGET
