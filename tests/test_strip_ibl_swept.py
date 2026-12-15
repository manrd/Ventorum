"""Check the swept start and the final three-dimensional strip equations."""

from dataclasses import replace

import numpy as np
import pytest

from ventorum.airfoil import airfoil
from ventorum.core.constants import MU_SL
from ventorum.core.datatypes import FlightCondition, LiftingSurface, SolverSettings, WingSection
from ventorum.viscous import strip_ibl
from ventorum.viscous.alpha_correction import solve_viscous


def _wing(sweep):
    """Return the AR 8 wing with a 1 m chord and sweep in deg."""
    sharp = airfoil("0012", closed_te=True)
    return LiftingSurface(name="Wing", semi_span=4., sweep_le=np.radians(sweep),
                          sections=[WingSection(y, 1., shape=sharp) for y in (0., 1.)])


FLOW = FlightCondition(V_inf=1e6 * MU_SL, rho=1., alpha=np.radians(4.))
GRID = SolverSettings(n_panels=8, n_chord=64, spacing="uniform", panel_backend="numba")


@pytest.mark.parametrize("sweep", [-5., 20.])
def test_normal_section(sweep):
    """Check the normal chord [m], incidence [deg] and Reynolds number."""
    angle = np.radians(sweep)
    axis = np.array([np.sin(angle), np.cos(angle), 0.])
    section = airfoil("0012", closed_te=True, n_points=81).coords
    length = np.linalg.norm(np.diff(section, axis=0), axis=1)
    ids = np.arange(len(length) + strip_ibl._N_WAKE)
    row = strip_ibl._Strip(ids, section, np.eye(3)[[0, 2]], 1., length,
                           np.linspace(0., 1., strip_ibl._N_WAKE + 1), np.ones(len(ids)), axis)
    trip = (0.1, 0.3)
    setup = row.normal_section(FLOW, 8., trip)
    c = np.cos(angle)
    u, w = np.cos(FLOW.alpha) * c, np.sin(FLOW.alpha)
    np.testing.assert_allclose(setup.sys.nodes, section * [c, 1.], rtol=1e-12, atol=1e-14)
    assert setup.sys.chord_ref == pytest.approx(c)
    assert setup.sys.alpha == pytest.approx(np.degrees(np.arctan2(w, u)))
    assert setup.re == pytest.approx(1e6 * c * np.hypot(u, w))
    assert (setup.ncrit, setup.xtr) == (8., trip)
    # At zero incidence both the chord and the speed have the cosine factor.
    level = replace(FLOW, alpha=0.)
    assert row.normal_section(level, 9., trip).re == pytest.approx(1e6 * c**2)
    assert row.normal_section(replace(level, alpha=np.pi), 9., trip) is None
    yaw = replace(level, beta=np.radians(3.))
    assert row.normal_section(yaw, 9., trip).re == pytest.approx(1e6 * c * np.cos(angle - yaw.beta))
    assert replace(row, sweep_axis=axis * [-1., 1., 1.]).normal_section(
        replace(yaw, beta=-yaw.beta), 9., trip).re == pytest.approx(1e6 * c * np.cos(angle - yaw.beta))


@pytest.mark.parametrize("fail", [False, True])
def test_end_strip_continuation(monkeypatch, fail):
    """Use intermediate edge fields only to start the actual end strip."""
    from ventorum.panel2d import coupling, vii

    section = airfoil("0012", closed_te=True, n_points=81).coords
    first = vii.CaseSetup(coupling.build_coupling_system(section, 2.), 1e6, 9., (1., 1.))
    target = vii.CaseSetup(coupling.build_coupling_system(section, 4.), 8e5, 8., (0.2, 0.3))
    state = vii.CaseState(np.zeros((first.n_st, 3)), first.n // 2)
    solves = []

    def solve(setup, start, tol, max_iter, omega):
        assert (setup.re, setup.xtr, setup.ncrit) == (target.re, target.xtr, target.ncrit)
        assert (tol, max_iter, omega) == (1e-6, 50, 1.)
        solves.append(setup)
        return vii.NewtonResult(start, np.ones(setup.n_st), not fail, 1, 0., "")

    monkeypatch.setattr(strip_ibl.viscous, "_solve_one", solve)
    monkeypatch.setattr(strip_ibl.viscous, "warm_state", lambda setup, previous, old: old.copy())
    result = strip_ibl._continue_strip(target, first, state, 1e-6, 50)
    assert solves[0] is not target
    assert not np.array_equal(solves[0].base, first.base)
    if fail:
        assert len(solves) == 1 and result is None
    else:
        assert result.converged and solves[-1] is target
        np.testing.assert_allclose(solves[0].base - first.base, (target.base - first.base) / len(solves),
                                   rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(solves[0].sens - first.sens, (target.sens - first.sens) / len(solves),
                                   rtol=1e-12, atol=1e-14)
    solves.clear()
    first.sys.gamma_inv[2] = -10.
    assert strip_ibl._continue_strip(target, first, state, 1e-6, 50) is None
    assert not solves


@pytest.mark.slow
def test_swept_tip_retry(monkeypatch):
    """Recover a failed tip without replacing its solution by an interior one."""
    from ventorum.panel2d import vii

    cold = strip_ibl._solve_layer
    direct = strip_ibl.viscous._solve_one
    calls = []
    target = None

    def reject_tip(setup, previous, tol, max_iter):
        nonlocal target
        if previous is None and setup.re == pytest.approx(1e6):
            calls.append(setup)
            if len(calls) == 3:
                target = setup
                return vii.NewtonResult(object(), None, False, 1, np.inf, "Failed tip start")
        return cold(setup, previous, tol, max_iter)

    def reject_jump(setup, *args, **kwargs):
        if setup is target and len(calls) == 3:
            calls.append(target)
            return vii.NewtonResult(None, None, False, 1, np.inf, "Failed direct transfer")
        return direct(setup, *args, **kwargs)

    monkeypatch.setattr(strip_ibl, "_solve_layer", reject_tip)
    monkeypatch.setattr(strip_ibl.viscous, "_solve_one", reject_jump)
    monkeypatch.setattr(strip_ibl._Strip, "normal_section", lambda *args: None)
    grid = replace(GRID, n_panels=3, n_chord=40)
    with pytest.warns(RuntimeWarning, match="experimental"):
        r = solve_viscous(_wing(10.), replace(FLOW, alpha=np.radians(2.)), grid, None,
                          model="panel3d", coupling="v2_strip_ibl")
    assert len(calls) == 4 and r.converged
    tip, interior = r.details["strip_ibl"][-1:-3:-1]
    assert tip["wake_join"] and tip["residual"] < 1e-6
    assert not np.array_equal(tip["ue"], interior["ue"])


def test_normal_start_halves_incidence_once(monkeypatch):
    """Discard a failed normal solve and keep the target equations."""
    from types import SimpleNamespace

    from ventorum.panel2d import coupling, vii

    section = airfoil("0012", closed_te=True, n_points=81).coords
    target = vii.CaseSetup(coupling.build_coupling_system(section, 4.), 1e6, 9., (1., 1.))
    angles = []

    def normal(condition, ncrit, xtr):
        angles.append(condition.alpha)
        return replace(target, re=8e5)

    def fail(setup, previous, tol, max_iter):
        assert setup is not target
        return vii.NewtonResult(None, None, False, 0, np.inf, "Failed normal start")

    monkeypatch.setattr(strip_ibl, "_solve_layer", fail)
    row = SimpleNamespace(normal_section=normal)
    assert strip_ibl._swept_start(row, target, FLOW, 1e-6, 50) is None
    assert angles == [FLOW.alpha, FLOW.alpha / 2]


@pytest.mark.slow
@pytest.mark.parametrize("ns,nc", [(6, 48), (8, 64)])
def test_fine_swept_root(ns, nc):
    """Solve the root strip that failed to start at 4 deg."""
    with pytest.warns(RuntimeWarning, match="experimental"):
        grid = replace(GRID, n_panels=ns, n_chord=nc)
        r = solve_viscous(_wing(20.), FLOW, grid, None, model="panel3d", coupling="v2_strip_ibl")
    assert r.converged, r.details["notes"]
    assert r.residual_history[-1] < 1e-6
    assert np.isfinite([r.totals.CL, r.totals.CDp, r.totals.Cm]).all()
    for row in r.details["strip_ibl"]:
        assert row["wake_join"] and row["residual"] < 1e-6
        assert row["Re"] == pytest.approx(1e6)
        assert abs(row["flux_error"]) < 1e-6
        assert abs(row["momentum_error"]) < 1e-6
    assert any("crossflow" in note for note in r.details["notes"])


@pytest.mark.slow
def test_swept_failure_keeps_invalid_loads():
    """An intermediate state cannot supply the wing loads."""
    with pytest.warns(RuntimeWarning, match="experimental"):
        r = solve_viscous(_wing(20.), FLOW, replace(GRID, n_panels=3, n_chord=40), None,
                          model="panel3d", coupling="v2_strip_ibl", max_iter=1)
    assert not r.converged and r.totals.trust.rating == "UNRELIABLE"
    assert np.isnan([r.totals.CL, r.totals.CDi, r.totals.CDp, r.totals.Cm, r.totals.CD_total]).all()
    assert any("invalid" in note for note in r.details["notes"])
