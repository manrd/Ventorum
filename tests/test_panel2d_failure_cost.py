"""Work of failed angle attempts and continuation paths."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
import warnings

import numpy as np
import pytest

from ventorum.airfoil import airfoil
from ventorum.airfoil.geometry import AirfoilShape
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

    def estimate(setup, sweeps=0, relax=None, **kw):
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


@pytest.fixture
def shared_budget(monkeypatch):
    """Run the former shared limit as a control for the independent stage limits."""
    monkeypatch.setattr(vs, "_SHARE_PATH_BUDGET", True)


@pytest.mark.usefixtures("shared_budget")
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


@pytest.mark.usefixtures("shared_budget")
def test_path_without_enough_iterations_for_one_per_step_is_not_started(monkeypatch):
    """The solver still tries the actual angle if the path cannot fit."""
    visited = _mock_path(monkeypatch)
    rules = vs.StopRules(work_budget=9)
    row, _ = vs.finish_angle(np.zeros((3, 2)), 89.0, 1e6, None, 1e-6, 50, {}, rules=rules)
    assert not row["converged"]
    assert row["newton_iterations"] <= rules.work_budget
    assert "continuation path" in row["reason"] and "work budget" in row["reason"]
    assert visited and set(visited) == {89.0}


@pytest.mark.parametrize("shared", [False, True])
def test_far_angle_cannot_persist_a_budget_cut_start_for_normal_angles(monkeypatch, shared):
    """The zero-lift start of an ordinary path keeps its independent limit."""
    _mock_path(monkeypatch)
    if shared:
        monkeypatch.setattr(vs, "_SHARE_PATH_BUDGET", True)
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
    if shared:
        assert calls == [58, 100]
    else:
        assert calls == [100]


@pytest.mark.parametrize("budget", [2, 9, 55])
def test_far_path_keeps_the_target_allowance_for_the_last_step(monkeypatch, budget):
    """Even a path longer than the target allowance can reach the final angle."""
    visited = _mock_path(monkeypatch)
    monkeypatch.setattr(vs, "_angle_probe", lambda *a: None)
    ctl = vs._AngleWork(80.0, vs.StopRules(work_budget=budget))
    setup, result = vs._cold_path(None, 80.0, 1e6, 1e-6, 50, {}, ctl=ctl)
    assert result.converged and setup.sys.alpha == 80.0
    assert visited == list(range(0, 81, 2))
    assert ctl.iterations == 2 and ctl.path_iterations == 80
    assert ctl.cap(50) == min(50, budget - 2)
    assert ctl.counters()["newton_iterations"] == 82


@pytest.mark.parametrize("shared", [False, True])
def test_long_path_can_exceed_the_default_angle_budget_after_a_failed_probe(monkeypatch, shared):
    """Keep the full cold start and each intermediate step after a failed probe."""
    visited = _mock_path(monkeypatch)
    if shared:
        monkeypatch.setattr(vs, "_SHARE_PATH_BUDGET", True)

    def solve(setups, states, *, max_iter, **kwargs):
        a = setups[0].sys.alpha
        visited.append((a, max_iter))
        # Only the warm start from the previous step can solve the target.
        ok = max_iter >= 10 and (a != 60.0 or states[0].x[0, 0] == 58.0)
        states[0].x[0, 0] = a
        status = "converged" if ok else "max_iter"
        count = 10 if ok else max_iter
        return [vii.NewtonResult(states[0], None, ok, count, float(not ok), status, count, status)]

    monkeypatch.setattr(vii, "newton_solve", solve)
    ctl = vs._AngleWork(60.0, vs.StopRules())
    cache = {}
    if shared:
        with pytest.raises(vs._BudgetUsedUp):
            vs._cold_path(None, 60.0, 1e6, 1e-6, 50, {}, ctl=ctl, cache=cache)
        assert ctl.counters()["newton_iterations"] == vs.WORK_BUDGET
        return
    setup, result = vs._cold_path(None, 60.0, 1e6, 1e-6, 50, {}, ctl=ctl, cache=cache)
    assert result.converged and setup.sys.alpha == 60.0
    assert visited == [(60.0, 50)] + [(a, 50) for a in range(0, 61, 2)]
    assert ctl.iterations == 60 and ctl.path_iterations == 300
    assert ctl.counters()["newton_iterations"] == 360
    assert cache[0.0, "length"][1].converged


@pytest.mark.parametrize("alpha,budget", [(-89., 55), (89., 55), (89., 9)])
def test_far_failure_counts_each_stage_and_limits_target_solves(monkeypatch, alpha, budget):
    """The angle limit applies to the target across both wake maps."""
    visited = _mock_path(monkeypatch)
    rules = vs.StopRules(work_budget=budget)
    row, _ = vs.finish_angle(np.zeros((3, 2)), alpha, 1e6, None, 1e-6, 50, {}, rules=rules)
    assert not row["converged"] and np.isnan(row["Cl"])
    assert visited[0] == alpha and 0.0 in visited
    assert row["newton_solves"] == len(visited)
    assert "continuation path" in row["reason"]
    path = 2 * sum(a != alpha for a in visited)
    assert path > budget
    assert 0 < row["newton_iterations"] - path <= budget


def test_flap_budget_includes_the_reserved_probe_iterations(monkeypatch):
    """A reused probe at zero deflection cannot extend the deflection path."""
    shape = airfoil("0012", n_points=61)
    initial = vs._failed_row(0., shape.coords, "")
    initial.update(converged=True, newton_iterations=39, _reused_iterations=1)
    setup = vs.prepare_case(shape, 0., 1e6, **_KW)
    monkeypatch.setattr(vs, "finish_angle", lambda *a, **kw: (initial, (setup, None)))
    with pytest.warns(UserWarning, match="work budget used up"):
        result = vs.solve_viscous_flapped(shape, 0., 1e6, x_hinge=0.75, deflection_deg=5., work_budget=2)
    assert not result.converged
    assert result.newton_iterations == 39
    assert result.step_history == [(0., True, 39)]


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
def test_rotated_cold_start_retains_the_target_retry():
    """At zero incidence, rotation can put the zero-lift estimate far from the target."""
    shape = airfoil("0012", n_points=121)
    alpha = 70.
    a = np.radians(alpha)
    rotation = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    ref = shape.reference_geometry().mapped(np.zeros(2), rotation, 1.)
    rotated = AirfoilShape(coords=shape.coords @ rotation.T, reference=ref)
    assert abs(vs.zero_lift_angle(rotated.coords, {"chord_ref": ref.chord_ref}) - alpha) > 40
    normal = vs.solve_viscous(rotated, alpha, 2e5)
    limited = vs.solve_viscous(rotated, alpha, 2e5, work_budget=120)
    assert normal.converged and limited.converged
    assert limited.newton_iterations == normal.newton_iterations
    for field in ("Cl", "Cd", "Cm", "transition_positions", "ue", "theta"):
        np.testing.assert_array_equal(getattr(limited, field), getattr(normal, field))


@pytest.mark.slow
def test_periodic_target_can_converge_after_a_long_failed_path():
    """A full turn gives zero incidence but a long numerical path to the target."""
    result = vs.solve_viscous(airfoil("0012", n_points=121), 360., 2e5)
    assert result.converged, result.reason
    assert result.residual < 1e-6
    assert np.isfinite([result.Cl, result.Cd, result.Cm]).all()


def test_far_path_stops_at_its_total_work_cap(monkeypatch):
    """Each step has its own budget; the whole path is capped at PATH_STEP_ITERATIONS per step."""
    visited = _mock_path(monkeypatch)
    monkeypatch.setattr(vs, "_angle_probe", lambda *a: None)
    monkeypatch.setattr(vs, "PATH_STEP_ITERATIONS", 1)
    monkeypatch.setattr(vs, "PATH_ITERATIONS_BASE", 0)
    ctl = vs._AngleWork(80.0, vs.StopRules())
    vs._cold_path(None, 80.0, 1e6, 1e-6, 50, {}, ctl=ctl)
    # The cold start at 0 deg uses 2 iterations, then each step 2: the cap of 40 stops before step 20.
    assert [a for a in visited if 0.0 < a < 80.0] == [2.0 * k for k in range(1, 20)]
    assert any("work cap" in note for note in ctl.notes)


@pytest.mark.slow
def test_path_cap_keeps_a_converging_far_angle(monkeypatch):
    """A converging far angle has the same result with and without the path cap."""
    shape = airfoil("2412", n_points=201)
    rows = []
    for steps in (vs.PATH_STEP_ITERATIONS, 0):
        monkeypatch.setattr(vs, "PATH_STEP_ITERATIONS", steps)
        monkeypatch.setattr(vs, "PATH_ITERATIONS_BASE", 250 if steps else 0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rows.append(vs.solve_viscous(shape, 24.0, 1e6))
    a, b = rows
    assert a.converged and b.converged
    for name in ("Cl", "Cd", "Cm", "newton_iterations", "newton_solves", "linear_solves", "reason"):
        assert getattr(a, name) == getattr(b, name), name
    assert a.transition_positions == b.transition_positions


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.slow
def test_broadside_failure_keeps_nan_loads_within_one_budget(monkeypatch, shared):
    """Check the applicable budget and the actual work on a failed path."""
    if shared:
        monkeypatch.setattr(vs, "_SHARE_PATH_BUDGET", True)
    work = []
    counters = vs._AngleWork.counters

    def record(ctl):
        work.append((ctl.iterations, ctl.path_iterations, ctl.reused_iterations))
        return counters(ctl)

    monkeypatch.setattr(vs._AngleWork, "counters", record)
    coords = airfoil("0012", n_points=121)
    with pytest.warns(UserWarning, match="did not converge"):
        result = vs.solve_viscous(coords, 89.0, 1e6)
    assert not result.converged
    assert np.isnan(result.Cl) and np.isnan(result.Cd) and np.isnan(result.Cm)
    assert np.all(np.isnan(result.Cp))
    assert result.reason
    (target, path, reused), = work
    charged = target + reused + (path if shared else 0)
    assert 0 < charged <= vs.WORK_BUDGET
    assert result.newton_iterations == target + path
    if shared:
        assert 0 < result.newton_iterations <= vs.WORK_BUDGET
    else:
        assert path > 0
