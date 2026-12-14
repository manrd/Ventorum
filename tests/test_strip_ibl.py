"""Interaction of the strip boundary layers and the steady Morino wing."""

from dataclasses import replace

import numpy as np
import pytest

from ventorum.airfoil import airfoil
from ventorum.core.constants import MU_SL
from ventorum.core.datatypes import FlightCondition, LiftingSurface, LinearAirfoil, SolverSettings, WingSection
from ventorum.panel2d import viscous
from ventorum.solvers.factory import make_solver
from ventorum.viscous.alpha_correction import solve_viscous

SHARP = airfoil("0012", closed_te=True)
FLOW = FlightCondition(V_inf=1e6 * MU_SL, rho=1.0, alpha=np.radians(2.0))
GRID = SolverSettings(n_panels=3, n_chord=40, spacing="uniform", panel_backend="numba")


def _wing(ar=8, shape=SHARP, chord=1.0):
    return LiftingSurface(name="Wing", semi_span=ar * chord / 2,
                          sections=[WingSection(y_frac=y, chord=chord, shape=shape) for y in (0, 1)])


def _solve(wing=None, flow=FLOW, settings=GRID, **kw):
    return solve_viscous(wing or _wing(), flow, settings, None, model="panel3d", coupling="v2_strip_ibl", **kw)


def test_scope_and_inputs():
    assert _solve(flow=[]) == []
    with pytest.raises(ValueError, match="shape"):
        _solve(_wing(shape=None))
    with pytest.raises(ValueError, match="blunt|sharp"):
        _solve(_wing(shape=airfoil("0012", closed_te=False)))
    with pytest.raises(ValueError, match="free air"):
        _solve(flow=replace(FLOW, h=1.0))
    with pytest.raises(ValueError, match="incompressible"):
        _solve(flow=replace(FLOW, mach=0.2))
    with pytest.raises(ValueError, match="rates"):
        _solve(flow=replace(FLOW, p=0.01))
    with pytest.raises(ValueError, match="Morino"):
        _solve(settings=replace(GRID, panel_kutta="pressure"))
    with pytest.raises(ValueError, match="panel_estimate_mesh_error"):
        _solve(settings=replace(GRID, panel_estimate_mesh_error=True))
    with pytest.raises(ValueError, match="decambering"):
        _solve(decambering="moment_only")
    with pytest.raises(ValueError, match="xtr"):
        _solve(xtr=(-0.1, 1))
    with pytest.raises(ValueError, match="ncrit"):
        _solve(ncrit=0)
    with pytest.raises(ValueError, match="panel3d"):
        solve_viscous(_wing(), FLOW, GRID, None, model="vlm", coupling="v2_strip_ibl")
    with pytest.raises(ValueError, match="coupling"):
        solve_viscous(_wing(), FLOW, GRID, None, model="panel3d", coupling="fixed")


def test_v1_is_default():
    grid = replace(GRID, n_chord=10)
    args = _wing(), FLOW, grid, LinearAirfoil()
    a = solve_viscous(*args, model="panel3d")
    b = solve_viscous(*args, model="panel3d", coupling="v1")
    assert a.converged and b.converged
    assert a.totals.CD_total == b.totals.CD_total
    np.testing.assert_array_equal(a.details["cp"], b.details["cp"])


@pytest.mark.slow
@pytest.mark.parametrize("xtr", [(1.0, 1.0), (0.05, 0.10)])
def test_rectangular_limit(xtr):
    """Compare the first strip off the centreline with an independent 2D solve."""
    ref = viscous.solve_viscous(SHARP, FLOW.alpha_deg, 1e6, xtr=xtr)
    assert ref.converged, ref.reason
    r = _solve(_wing(ar=40), settings=replace(GRID, n_panels=8, n_chord=80), xtr=xtr)
    assert r.converged, r.details["notes"]
    sw = r.spanwise[0]
    k = len(sw.y) // 2
    assert abs(sw.Cl[k] - ref.Cl) < 0.03
    assert abs(sw.Cm_section[k] - ref.Cm) < 0.0075
    assert abs(sw.Cd_profile[k] - ref.Cd) < 0.0015
    np.testing.assert_allclose(r.details["x_transition"][k], ref.x_transition, rtol=0, atol=0.08)


def test_feedback_and_loads():
    wing = _wing()
    r = _solve(wing, ncrit=8.0)
    assert r.converged, r.details["notes"]
    inv = make_solver("panel3d").solve(wing, FLOW, GRID)
    d, t = r.details, r.totals
    assert r.residual_history[-1] < 1e-6
    assert r.iterations > 1
    assert d["coupling"] == "v2_strip_ibl"
    panel = d["panel_result"]
    assert np.max(abs(d["cp"] - inv.details["cp"])) > 1e-4
    assert np.max(abs(panel.sigma - inv.details["panel_result"].sigma)) > 1e-5
    assert (t.CL, t.Cm, t.CDi) == (panel.CL, panel.Cm, panel.CDi_trefftz)
    assert abs(t.CDi - inv.totals.CDi) > 1e-7
    assert t.CD_total == t.CDi + t.CDp
    assert 0 < d["CD_friction"] < t.CDp
    assert t.CDp == pytest.approx(d["strip_area"] @ r.spanwise[0].Cd_profile / 8.0)
    assert d["separated"].shape == (6, 2)
    assert d["x_transition"].shape == (6, 2)
    np.testing.assert_array_equal(d["x_transition"], d["x_transition"][::-1])
    assert len(d["strip_ibl"]) == 6
    for i, row in enumerate(d["strip_ibl"]):
        assert row["residual"] < 1e-6
        assert row["wake_join"] and row["converged"]
        assert row["Cl"] == r.spanwise[0].Cl[i]
        assert row["Cm"] == r.spanwise[0].Cm_section[i]
        assert abs(row["flux_error"]) < 1e-6
        assert np.nanmax(row["Cf"]) > 0
        wake = row["wake"]
        cd = 2 * wake["theta"][-1] * wake["ue"][-1] ** ((wake["H"][-1] + 5) / 2)
        assert cd == pytest.approx(r.spanwise[0].Cd_profile[i], rel=1e-12)
    assert any("spanwise" in note for note in d["notes"])


def test_panel_option_spelling_and_section_inputs():
    """The panel factory accepts either case for a backend and Kutta rule."""
    r = _solve(settings=replace(GRID, panel_backend="GPU", panel_kutta="Morino"), xtr=(0.1, 0.1))
    assert r.converged and r.details["device"] == "cpu"
    assert "GPU" in r.details["dispatch"]["reason"]
    for row in r.details["strip_ibl"]:
        assert row["Re"] == pytest.approx(1e6)
        assert row["wake"]["ue"][0] == pytest.approx(row["ue"][0], rel=1e-12, abs=1e-14)
        assert row["wake"]["ue"][0] == pytest.approx(row["ue"][-1], rel=1e-12, abs=1e-14)
        assert row["wake"]["theta"][0] == pytest.approx(row["theta"][0] + row["theta"][-1], rel=1e-6)
        assert abs(row["momentum_error"]) < 1e-6


def test_ambiguous_strip_map():
    from ventorum.viscous import strip_ibl
    from ventorum.panel3d.mesh import mesh_lifting_surface
    from ventorum.panel3d.solver import PanelSolver

    mesh = mesh_lifting_surface(_wing(), SHARP.coords, n_chord=6, n_span=2, half=True)
    with pytest.raises(ValueError, match="one skin row"):
        strip_ibl._sections(PanelSolver(mesh), [], None, [], [])


def test_blunt_section_cut():
    """Check the actual polygon even when the input profiles were sharp."""
    from ventorum.viscous import strip_ibl

    nodes = airfoil("0012", closed_te=False).coords
    lengths = np.linalg.norm(np.diff(nodes, axis=0), axis=1)
    ids = np.arange(len(nodes))
    row = strip_ibl._Strip(ids, nodes, np.eye(3)[[0, 2]], 1., lengths, np.array([0., 1.]), np.ones(len(ids)))
    with pytest.raises(ValueError, match="sharp"):
        row.bind(np.zeros((len(ids), len(ids))))


def test_twisted_wake_flux(monkeypatch):
    """The streamwise wake carries the same strip width as the skin sources."""
    from ventorum.viscous import strip_ibl

    sections = strip_ibl._sections
    ratios = []

    def inspect(solver, maps, lattice, strips, widths):
        rows, tangent, distance = sections(solver, maps, lattice, strips, widths)
        wake = solver.wake
        for row, width in zip(rows, widths):
            k = np.flatnonzero(wake.wake_up == row.ids[0]).item()
            edge = wake.p_right[k] - wake.p_left[k]
            area = np.diff(distance[k]) * np.linalg.norm(edge[1:])
            ratios.extend(area * row.scale[len(row.length):] / (width * np.diff(distance[k])))
        right = wake.p_right[0].copy()
        try:
            wake.p_right[0] = wake.p_left[0]
            with pytest.raises(ValueError, match="wake width"):
                sections(solver, maps, lattice, strips, widths)
        finally:
            wake.p_right[0] = right
        return rows, tangent, distance

    monkeypatch.setattr(strip_ibl, "_sections", inspect)
    wing = _wing()
    wing = replace(wing, sections=[wing.sections[0], replace(wing.sections[1], twist=0.05)])
    _solve(wing, max_iter=1)
    assert ratios
    np.testing.assert_allclose(ratios, 1.0, rtol=1e-12, atol=1e-14)


def test_release_response_after_solve(monkeypatch):
    """Release the dense interaction even if a strip fails to converge."""
    from ventorum.viscous import strip_ibl

    solver = make_solver("panel3d")
    monkeypatch.setattr(strip_ibl, "make_solver", lambda name: solver)
    _solve(max_iter=1)
    assert solver._viscous_coupling.operator is None


@pytest.mark.slow
def test_full_span_and_sweep():
    trip = (0.1, 0.1)
    a, b = _solve(flow=[FLOW, replace(FLOW, alpha=-FLOW.alpha)], xtr=trip, settings=replace(GRID, panel_backend="gpu"))
    assert a.converged and b.converged
    assert a.totals.CL == pytest.approx(-b.totals.CL, abs=1e-5)
    assert a.totals.CDp == pytest.approx(b.totals.CDp, abs=1e-6)
    assert a.details["device"] == "cpu" and a.details["precision"] == "float64"
    assert "GPU" in a.details["dispatch"]["reason"]
    assert a.details["dispatch"]["factorization_count"] == 1
    np.testing.assert_allclose(a.details["x_transition"], 0.1, atol=1e-6)
    full = _solve(settings=replace(GRID, use_symmetry=False, panel_backend="numpy"), xtr=trip)
    assert full.converged and not full.symmetry_used
    np.testing.assert_allclose(full.spanwise[0].Cl, a.spanwise[0].Cl, rtol=0, atol=1e-5)
    np.testing.assert_allclose(full.spanwise[0].Cd_profile, a.spanwise[0].Cd_profile, rtol=0, atol=1e-6)


@pytest.mark.slow
def test_refinement_and_scale():
    """Change the chord and span counts independently at fixed aspect ratio."""
    kw = dict(flow=replace(FLOW, alpha=np.radians(4.0)), xtr=(0.05, 0.05))
    a, b, c = [_solve(settings=replace(GRID, n_panels=n, n_chord=m), **kw)
               for n, m in ((6, 40), (6, 64), (12, 64))]
    for r in (a, b, c):
        assert r.converged, r.details["notes"]
    for r, s in ((a, b), (b, c)):
        assert abs(r.totals.CL - s.totals.CL) < 0.04
        assert abs(r.totals.CDp - s.totals.CDp) < 0.002
        assert abs(r.totals.Cm - s.totals.Cm) < 0.01
    scaled = _solve(_wing(chord=2), replace(kw["flow"], rho=0.5), replace(GRID, n_panels=6), xtr=kw["xtr"])
    assert scaled.converged
    assert a.totals.CDp == pytest.approx(scaled.totals.CDp, abs=1e-7)


def test_iteration_limit():
    r = _solve(max_iter=1, relaxation=0.5)
    assert not r.converged
    assert r.totals.trust.rating == "UNRELIABLE"
    assert not np.isfinite(r.totals.CD_total)
    assert any("converge" in note for note in r.details["notes"])


def test_rejected_source_step(monkeypatch):
    """An invalid trial must not overwrite the accepted section states."""
    from ventorum.viscous import strip_ibl

    solve = strip_ibl._solve_layer
    trials = []

    def reject_once(setup, previous, tol, max_iter):
        if previous is not None and not trials:
            trials.append(previous[1])
            return strip_ibl.vii.NewtonResult(None, None, False, 0, np.inf, "Rejected trial")
        if len(trials) == 1 and previous is not None and previous[1] is trials[0]:
            trials.append(previous[1])
        return solve(setup, previous, tol, max_iter)

    monkeypatch.setattr(strip_ibl, "_solve_layer", reject_once)
    r = _solve(ncrit=8.0)
    assert r.converged and len(trials) == 2
    assert r.residual_history[-1] < 1e-6
    assert r.details["source_backtracks"] == 1


def test_failed_join(monkeypatch):
    from ventorum.viscous import strip_ibl

    original = strip_ibl._wake_join
    failed = []

    def fail_first(setup, result):
        if not failed:
            failed.append(setup)
        return setup is not failed[0] and original(setup, result)

    monkeypatch.setattr(strip_ibl, "_wake_join", fail_first)
    r = _solve()
    assert not r.converged
    assert r.totals.trust.rating == "UNRELIABLE"
    assert not np.isfinite(r.totals.CDp)
    assert sum(not row["wake_join"] for row in r.details["strip_ibl"]) == 2
    assert any("wake join" in note for note in r.details["notes"])


def test_fixed_outer_field_and_source_balance():
    """Verify the strip law before the first wing update, including stagnation."""
    from ventorum.panel2d import vii
    from ventorum.viscous import strip_ibl

    nodes = SHARP.coords[::4]
    lengths = np.linalg.norm(np.diff(nodes, axis=0), axis=1)
    n = len(lengths)
    ids = np.arange(n + 3)
    wake = np.array([0., 0.01, 0.1, 1.])
    row = strip_ibl._Strip(ids, nodes, np.eye(3)[[0, 2]], 1., lengths, wake, np.ones(len(ids)))
    row.bind(np.zeros((len(ids), len(ids))))
    s = np.r_[0., np.cumsum(lengths)]
    mid = 0.5 * (s[1:] + s[:-1])
    k = n // 2
    field = np.r_[mid[k] - mid, np.ones(3)]
    setup = row.setup(field, np.ones_like(field), FLOW, 9., (1., 1.))
    np.testing.assert_allclose(setup.sys.gamma_inv[1:-1], mid[k] - s[1:-1], atol=1e-14)
    state = vii.CaseState(np.zeros((setup.n_st, 3)), k)
    defects = np.abs(s - mid[k])
    combined = defects[0] + defects[-1]
    mass = np.r_[defects, combined + wake]
    sources = vii._source_matrix(setup, state) @ mass
    np.testing.assert_allclose(sources, 1., atol=1e-12, rtol=1e-12)
    assert np.r_[lengths, np.diff(wake)] @ sources == pytest.approx(mass[-1], abs=1e-12)
    # The signed projection needs one crossing. A second reversal fails.
    setup.sys.gamma_inv[2] = -1
    assert not strip_ibl._solve_layer(setup, None, 1e-6, 50).converged
