"""Acceptance checks for pressure-based viscous panel coupling."""

import warnings
from dataclasses import replace

import numpy as np
import pytest

from ventorum.airfoil import airfoil
from ventorum.core.datatypes import (
    ControlSurface, FlightCondition, LiftingSurface, LinearAirfoil, SolverSettings,
    TabulatedAirfoil, WingSection,
)
from ventorum.panel3d.mesh import mesh_lifting_surface
from ventorum.panel3d.solver import PanelSolver
from ventorum.solvers.factory import make_solver
from ventorum.solvers.panel3d import _surface_strip_maps
from ventorum.viscous.alpha_correction import solve_viscous


def _wing(ar=8.0, shape="0012"):
    return LiftingSurface(
        name="Wing", semi_span=ar / 2, spacing="uniform",
        sections=[WingSection(y_frac=0, chord=1, shape=shape),
                  WingSection(y_frac=1, chord=1, shape=shape)],
    )


def _settings(**kwargs):
    return replace(SolverSettings(n_panels=3, n_chord=10, spacing="uniform",
                                  panel_backend="numpy", panel_cache=False), **kwargs)


def _condition(alpha=4.0, **kwargs):
    return FlightCondition(V_inf=30.0, alpha=np.radians(alpha), **kwargs)


def _defect_corrected(result, polar):
    """Return the target strip lift [-]: polar - converged 2D reference + same-mesh 2D curve.

    The coupling reads the departure of the polar from the converged
    inviscid 2D section and adds it to the same-mesh 2D section, as the
    vortex-lattice coupling does. The polar lift is checked at the
    effective angle.
    """
    details = result.details
    np.testing.assert_allclose(details["cl_polar"], polar.Cl(details["alpha_eff"]), atol=1e-12, rtol=0)
    return details["cl_polar"] - details["cl_section_converged"] + details["cl_section_mesh"]


def _capture_references(monkeypatch):
    """Record the converged 2D reference curve of each strip (public strip order)."""
    from ventorum.viscous import alpha_correction as module

    captured = {}
    original = module._PanelCoupling.references

    def record(self, ground, uses_height, curves):
        refs = original(self, ground, uses_height, curves)
        captured["refs"] = list(self.full(np.array(refs, dtype=object)))
        return refs

    monkeypatch.setattr(module._PanelCoupling, "references", record)
    return captured


class _ReferencePolar(LinearAirfoil):
    """Polar that is the converged inviscid 2D reference curve of one strip (exact, no table)."""

    def __init__(self, curve, cm=None):
        super().__init__(a0=2 * np.pi)
        self.curve = curve
        self.cm = cm

    def Cl(self, angle):
        return np.vectorize(lambda a: self.curve.evaluate(a)[0], otypes=[float])(np.asarray(angle, dtype=float))

    def Cm(self, angle):
        if self.cm is None:
            return super().Cm(angle)
        co, si = np.cos(angle), np.sin(angle)
        return self.cm[0] + self.cm[1] * co**2 + self.cm[2] * co * si + self.cm[3] * si**2


def _reference_polars(refs, cm=None):
    """Return a polar dict with one _ReferencePolar per reference curve.

    A strip and its mirror strip share one curve, so they get the same
    polar object. The coupling then keeps the half mesh, as for the
    inviscid solve that the tests compare with (different polar objects on
    the two halves make the coupling solve the full mesh).
    """
    shared = {}
    return {i: shared.setdefault(id(curve), _ReferencePolar(curve, cm)) for i, curve in enumerate(refs)}


def _solve(polar=None, *, wing=None, settings=None, conditions=None, **kwargs):
    return solve_viscous(
        _wing() if wing is None else wing,
        _condition() if conditions is None else conditions,
        _settings() if settings is None else settings,
        LinearAirfoil(a0=5.0) if polar is None else polar,
        model="panel3d", tol=1e-10, **kwargs,
    )


@pytest.mark.slow
def test_fixed_lift_inverts_panel_reference_curve(monkeypatch):
    captured = _capture_references(monkeypatch)
    _solve()
    polars = _reference_polars(captured["refs"], cm=(-0.05, 0., 0.13, 0.))
    base = _solve(polars)
    result = _solve(polars, decambering="fixed_lift")
    assert base.converged and result.converged
    assert np.asarray(base.totals.CL).tobytes() == np.asarray(result.totals.CL).tobytes()
    assert base.spanwise[0].Cl.tobytes() == result.spanwise[0].Cl.tobytes()
    d = result.details
    assert not d["post_stall_strips"].any()
    assert set(d["strip_flags"]) == {"attached"} and d["moment_applied"].all()
    for i, angle in enumerate(d["alpha_polar"]):
        lift, slope = polars[i].curve.evaluate(angle)
        assert slope > 0
        assert lift == pytest.approx(base.spanwise[0].Cl[i], abs=1e-14, rel=1e-12)
        cm = d["cm_section_inviscid"][i] + d["delta_cm"][i]
        assert cm == pytest.approx(polars[i].Cm(angle), abs=1e-14, rel=1e-12)


@pytest.mark.parametrize("flap", [False, True])
def test_missing_moment_keeps_pressure_moment(flap):
    wing = _wing(shape="4412")
    if flap:
        wing.controls = [ControlSurface("flap", 0.0, 1.0, 0.75, np.radians(5.0))]
    alpha = np.radians(np.arange(-15.0, 21.0))
    polar = TabulatedAirfoil(alpha=alpha, Cl_data=2 * np.pi * (alpha + np.radians(4.0)),
                             Cd_data=np.zeros_like(alpha), Cm_data=None)
    result = _solve(polar, wing=wing)
    assert result.converged
    pressure = result.details["cm_section_pressure"]
    assert np.max(abs(pressure)) > 0.05
    np.testing.assert_array_equal(result.spanwise[0].Cm_section, pressure)
    assert result.totals.Cm == result.details["panel_result"].Cm
    if not flap:
        # A measured zero still requires the full inviscid subtraction.
        zero = _solve(replace(polar, Cm_data=np.zeros_like(alpha)), wing=wing)
        assert zero.converged
        expected = zero.details["cm_section_pressure"] - zero.details["cm_section_inviscid"]
        np.testing.assert_allclose(zero.spanwise[0].Cm_section, expected, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("symmetry", [False, True])
def test_panel_trust_counts_main_semispan(symmetry):
    wing = _wing()
    wing.n_panels = 6
    result = _solve(wing=wing, settings=_settings(n_panels=10, use_symmetry=symmetry))
    assert result.symmetry_used == symmetry
    assert any("Coarse spanwise mesh (n_panels=6 < 8)" in msg for msg in result.totals.trust.warnings)


@pytest.mark.parametrize("backend", ["numpy", "numba"])
@pytest.mark.parametrize("half", [True, False])
def test_partition_identity(backend, half):
    wing = _wing()
    coords = airfoil("0012").coords
    mesh = mesh_lifting_surface(wing, [coords, coords], n_chord=4, n_span=2, half=half)
    right, left = _surface_strip_maps(mesh, wing, 2, np.linspace(0, 1, 3), 0, half)
    maps = right if half else left + right
    solver = PanelSolver(mesh, S_ref=8, b_ref=8, c_ref=1, backend=backend)
    solver._set_viscous_strips(maps)
    condition = _condition()
    solver.solve_conditions([condition])
    cfg = solver._configs[("free",)]
    g = solver._viscous_response(cfg, condition)
    derivative = condition.V_inf * (
        -np.sin(condition.alpha) * cfg.unit_mu[:, 0]
        + np.cos(condition.alpha) * cfg.unit_mu[:, 2]
    )
    assert np.max(np.abs(g.sum(axis=1) + derivative)) < 1e-10 * np.max(np.abs(derivative))
    assert solver.factorization_count == 1
    assert all(factors is None for factors in cfg.systems.values())


@pytest.mark.parametrize("kutta", ["morino", "pressure"])
@pytest.mark.parametrize("warm", [False, True])
def test_half_mesh_viscous_asymmetric_flow_refused(kutta, warm):
    wing = _wing()
    coords = airfoil("0012").coords
    mesh = mesh_lifting_surface(wing, [coords, coords], n_chord=4, n_span=2, half=True)
    maps, _ = _surface_strip_maps(mesh, wing, 2, np.linspace(0, 1, 3), 0, True)
    solver = PanelSolver(mesh, S_ref=8, b_ref=8, c_ref=1, kutta=kutta, backend="numpy")
    solver._set_viscous_strips(maps)
    if warm:
        solver.solve_conditions([_condition()])
        cfg = solver._configs[("free",)]
        units = cfg.viscous_units.copy()
    count = solver.factorization_count
    with pytest.raises(ValueError, match="asymmetric.*half mesh.*full mesh"):
        solver.solve_conditions([_condition(beta=np.radians(5))])
    assert solver.factorization_count == count
    if warm:
        np.testing.assert_array_equal(cfg.viscous_units, units)


@pytest.mark.parametrize("warm", [False, True])
def test_half_mesh_viscous_pressure_cache_refuses_asymmetric_flow(warm):
    wing = _wing()
    coords = airfoil("0012").coords
    mesh = mesh_lifting_surface(wing, [coords, coords], n_chord=4, n_span=2, half=True)
    maps, _ = _surface_strip_maps(mesh, wing, 2, np.linspace(0, 1, 3), 0, True)
    solver = PanelSolver(mesh, S_ref=8, b_ref=8, c_ref=1, kutta="pressure", backend="numpy")
    solver._set_viscous_strips(maps)
    condition = _condition()
    solver.solve_conditions([condition])
    cfg = solver._configs[("free",)]
    if warm:
        solver._viscous_pressure_response(cfg, solver._condition_coeffs(condition))
    cached = cfg.viscous_wake
    count = solver._viscous_solve_count
    with pytest.raises(ValueError, match="asymmetric.*half mesh.*full mesh"):
        solver._viscous_pressure_response(
            cfg, solver._condition_coeffs(_condition(beta=np.radians(5))),
        )
    assert cfg.viscous_wake is cached
    assert solver._viscous_solve_count == count


def test_viscous_mesh_error_estimate_refused():
    message = ("panel_estimate_mesh_error is not supported with the viscous panel coupling; "
               "run the mesh study inviscid")
    with pytest.raises(ValueError, match=message):
        _solve(settings=_settings(n_panels=4, panel_estimate_mesh_error=True))


@pytest.mark.parametrize("half", [True, False])
def test_partition_matches_finite_difference(half):
    wing = _wing()
    coords = airfoil("0012").coords
    mesh = mesh_lifting_surface(wing, [coords, coords], n_chord=4, n_span=2, half=half)
    right, left = _surface_strip_maps(mesh, wing, 2, np.linspace(0, 1, 3), 0, half)
    solver = PanelSolver(mesh, S_ref=8, b_ref=8, c_ref=1, backend="numpy")
    solver._set_viscous_strips(right if half else left + right)
    condition = _condition(beta=0 if half else np.radians(5))
    step = 1e-3
    conditions = [replace(condition, alpha=condition.alpha + k * step) for k in (-2, -1, 1, 2)]
    results = solver.solve_conditions(conditions)
    derivative = (results[0].mu - 8 * results[1].mu + 8 * results[2].mu - results[3].mu) / (12 * step)
    response = solver._viscous_response(solver._configs[("free",)], condition).sum(axis=1)
    assert np.max(np.abs(response + derivative)) < 1e-10 * max(1, np.max(np.abs(derivative)))
    assert solver.factorization_count == 1


def test_identity_polar_gives_zero_correction(monkeypatch):
    # The identity polar is now the converged inviscid 2D section (the
    # coupling reads the departure of the polar from it, as the
    # vortex-lattice coupling does). Before, it was the same-mesh section
    # line; that polar now gets the mesh-error correction
    # (test_same_mesh_polar_gives_the_mesh_error_correction).
    captured = _capture_references(monkeypatch)
    _solve()
    polars = _reference_polars(captured["refs"])
    result = _solve(polars)
    inv = make_solver("panel3d").solve(_wing(), _condition(), _settings())
    assert result.converged
    assert np.max(np.abs(result.details["delta"])) < 1e-9
    np.testing.assert_allclose(result.details["cp"], inv.details["cp"], rtol=1e-12, atol=1e-14)
    for key in ("CL", "CDi", "CY", "Cl", "Cn"):
        assert getattr(result.totals, key) == pytest.approx(getattr(inv.totals, key), abs=1e-12)


def test_coupling_keeps_a_copy_of_each_condition():
    conditions = [_condition(alpha) for alpha in (2.0, 5.0)]
    results = _solve(conditions=conditions)
    assert len(results) == len(conditions)
    for result, condition in zip(results, conditions, strict=True):
        assert result.condition == condition
        assert result.condition is not condition
        alpha = condition.alpha
        condition.alpha = 0.0
        assert result.condition.alpha == alpha


def test_cl_matches_polar():
    # The strip lift now matches the defect-corrected polar (polar minus the
    # converged 2D section plus the same-mesh 2D section), not the polar
    # itself: the mesh error of the section is not a viscous correction.
    polar = LinearAirfoil(a0=4.5)
    result = _solve(polar)
    assert result.converged
    cl = np.concatenate([sw.Cl for sw in result.spanwise])
    np.testing.assert_allclose(cl, _defect_corrected(result, polar), atol=1e-10, rtol=0)
    area = result.details["strip_area"]
    assert result.totals.CL == pytest.approx(np.dot(cl, area) / 8, abs=1e-12)


@pytest.mark.slow
def test_matches_vlm_v1_high_aspect_ratio():
    from ventorum.panel2d.viscous import solve_viscous as solve_2d

    angles = np.arange(-2.0, 8.1, 1.0)
    section = solve_2d(airfoil("0012", n_points=161), angles, Re=2e6, max_iter=100, tol=1e-5)
    assert np.all(section.converged)
    polar = TabulatedAirfoil(alpha=np.radians(angles), Cl_data=np.asarray(section.Cl),
                            Cd_data=np.asarray(section.Cd), Cm_data=np.asarray(section.Cm), Re=2e6)
    wing = _wing(20)
    settings = _settings(n_panels=12, n_chord=32)
    cond = _condition()
    panel = _solve(polar, wing=wing, settings=settings, conditions=cond)
    vlm = solve_viscous(wing, cond, settings, polar, model="vlm", tol=1e-10)
    assert panel.converged and vlm.converged
    print(f"real polar comparison: CL_panel={panel.totals.CL:.16g}, CL_vlm={vlm.totals.CL:.16g}")
    assert abs(panel.totals.CL / vlm.totals.CL - 1) < 0.03


def test_pressure_kutta_closure():
    result = _solve(settings=_settings(panel_kutta="pressure"))
    assert result.converged
    assert np.max(np.abs(result.details["trailing_edge_pressure_jump"])) < 1e-8
    panel = result.details["panel_result"]
    mesh = result.details["mesh"]
    solver = PanelSolver(mesh)
    cond = result.condition
    # Rebuild the ordinary velocity with the local incidence correction.
    from ventorum.panel3d.post import compute_surface_velocity_and_cp, surface_gradient

    up, lo = mesh.wake_edges[:, :2].T
    onset = solver._condition_velocity(cond, solver._full_geom.centroid)
    grad = surface_gradient(solver._grad_op, np.tile(panel.mu, 2))
    d = result.details["delta"][-len(up):]
    ua = np.array([-np.sin(cond.alpha), 0.0, np.cos(cond.alpha)])
    pair = np.column_stack([up, lo])
    velocity, cp = compute_surface_velocity_and_cp(
        onset[pair] - cond.V_inf * d[:, None, None] * ua, solver._full_geom.normal[pair], grad[pair], cond.V_inf,
    )
    jump = np.max(np.abs(cp[:, 0] - cp[:, 1]))
    assert jump > 1e-6
    assert panel.kutta_panel_residual == pytest.approx(jump, rel=1e-12, abs=1e-12)
    assert np.max(np.abs(velocity - panel.velocity[pair])) > 1e-6
    assert panel.trust_note in result.details["notes"]
    assert panel.trust_note in result.totals.trust.warnings
    # Defect-corrected polar (see test_cl_matches_polar).
    np.testing.assert_allclose(result.spanwise[0].Cl,
                               _defect_corrected(result, LinearAirfoil(a0=5.0)), atol=1e-10, rtol=0)


def test_viscous_pressure_refusal():
    """A zero iteration budget cannot close the pressure at incidence."""
    from ventorum.core.errors import ValidityError

    settings = _settings(panel_kutta="pressure")
    with pytest.warns(RuntimeWarning, match="Pressure Kutta"), pytest.raises(ValidityError, match="No closed pressure"):
        _solve(settings=settings, max_iter=0)
    with pytest.warns(RuntimeWarning, match="Pressure Kutta"):
        first, second = _solve(settings=settings, max_iter=0, conditions=[_condition(4), _condition(0)])
    assert not first.converged and first.details["panel_result"].kutta_error
    assert np.isnan(first.totals.CL) and first.totals.trust.rating == "UNRELIABLE"
    assert second.details["panel_result"].kutta_error is None
    assert np.isfinite(second.totals.CL)


def test_viscous_pressure_requires_a_common_edge(monkeypatch):
    from ventorum.core.errors import ValidityError
    from ventorum.panel3d import kutta

    monkeypatch.setattr(kutta, "_edge_gradient", lambda *args: None)
    with pytest.warns(RuntimeWarning, match="Pressure Kutta"), pytest.raises(ValidityError, match="common edge"):
        _solve(settings=_settings(panel_kutta="pressure"))


def test_viscous_pressure_on_a_solid_base(monkeypatch):
    """Keep the wake corrections when the mesh has two distinct corners."""
    from ventorum.solvers import panel3d

    def blunt(surf, coords, **kwargs):
        section = airfoil("0012").coords.copy()
        section[0, 1], section[-1, 1] = 0.002, -0.002
        return mesh_lifting_surface(surf, section, trailing_edge="base", **kwargs)

    monkeypatch.setattr(panel3d, "mesh_lifting_surface", blunt)
    result = _solve(settings=_settings(panel_kutta="pressure"))
    panel = result.details["panel_result"]
    mesh = result.details["mesh"]
    up, lo = mesh.wake_edges[:, :2].T
    assert np.any(mesh.kind == "base")
    assert result.converged and panel.kutta_residual < 1e-8
    assert panel.kutta_panel_residual == pytest.approx(panel.kutta_residual, abs=1e-12)
    assert np.max(abs(panel.mu_w - (panel.mu[up] - panel.mu[lo]))) > 1e-6
    assert "edge potential" not in panel.trust_note


def test_viscous_pressure_trust_uses_strip_indices(monkeypatch):
    """Keep ordinary diagnostics as notes and warn for reverse flow."""
    from ventorum.panel3d.kutta import _EdgeGradient
    from ventorum.viscous import alpha_correction

    settings = _settings(panel_kutta="pressure", n_panels=10, n_chord=16)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        clear = _solve(settings=settings, conditions=[_condition(3), _condition(4)])
    assert not any("edge potential" in str(w.message) for w in caught)
    for result in clear:
        assert result.details["panel_result"].trust_note in result.totals.trust.warnings

    evaluate = alpha_correction.evaluate_aerodynamic_trust

    def check(**kwargs):
        assert kwargs["reverse_flow_strips"] == (19,)
        kwargs["notes"] = list(map(str, kwargs["notes"]))
        return evaluate(**kwargs)

    monkeypatch.setattr(alpha_correction, "evaluate_aerodynamic_trust", check)
    monkeypatch.setattr(_EdgeGradient, "reverse_strips", lambda self, velocity: (19,))
    with pytest.warns(RuntimeWarning, match="reverse flow"):
        warned = _solve(settings=settings)
    assert warned.totals.trust.score < clear[-1].totals.trust.score
    assert warned.totals.trust.rating != clear[-1].totals.trust.rating


def test_viscous_newton_uses_the_outflow_root_at_the_tip(monkeypatch):
    """Use the positive speed root in the coupled Newton step near the ground."""
    from ventorum.panel3d.kutta import _EdgeGradient

    original = _EdgeGradient.outflow_step
    root_rows = []

    def record(self, velocity, dv_target, speed, jump, jac):
        residual, matrix = original(self, velocity, dv_target, speed, jump, jac)
        root_rows.append(int(np.sum(residual != jump)))
        return residual, matrix

    monkeypatch.setattr(_EdgeGradient, "outflow_step", record)
    # At the tip strip the Morino transverse speed is about 19 m/s and the
    # pressure needs about 40 m/s, so the first step uses the root row.
    wing = replace(_wing(shape="4412"), spacing="cosine")
    settings = _settings(panel_kutta="pressure", n_panels=40, n_chord=12,
                         panel_backend="numba", spacing="cosine")
    result = _solve(wing=wing, settings=settings, conditions=_condition(10, h=0.48))
    panel = result.details["panel_result"]
    assert root_rows and root_rows[0] >= 1
    assert result.converged and panel.kutta_converged
    assert panel.kutta_residual < 1e-8
    assert np.max(np.abs(result.details["trailing_edge_pressure_jump"])) < 1e-8
    assert not panel.reverse_flow_strips


def test_sweep_reuses_one_factorization(monkeypatch):
    count = 0
    original = PanelSolver._factorize

    def factor(self, matrix):
        nonlocal count
        count += 1
        return original(self, matrix)

    monkeypatch.setattr(PanelSolver, "_factorize", factor)
    conditions = [_condition(a) for a in (-2, 0, 2, 4, 6)]
    sweep = _solve(conditions=conditions)
    assert count == 1
    assert all(r.details["factorization_count"] == 1 for r in sweep)
    for cond, result in zip(conditions, sweep):
        single = _solve(conditions=cond)
        assert single.totals.CL == pytest.approx(result.totals.CL, abs=1e-10)
        np.testing.assert_allclose(single.details["delta"], result.details["delta"], atol=1e-9)


def test_negative_sweep_starts_from_nearest_positive(monkeypatch):
    from ventorum.viscous import alpha_correction as module

    evaluate = module._PanelCoupling.evaluate
    residual = module._panel_residual
    initial = {}
    current = None

    def condition(coupling, solver, cfg, cond):
        nonlocal current
        current = cond.alpha
        return evaluate(coupling, solver, cfg, cond)

    def record(x, *args):
        initial.setdefault(current, x.copy())
        return residual(x, *args)

    monkeypatch.setattr(module._PanelCoupling, "evaluate", condition)
    monkeypatch.setattr(module, "_panel_residual", record)
    conds = [_condition(a) for a in (0, 6, -2)]
    results = _solve(conditions=conds)
    np.testing.assert_array_equal(initial[conds[-1].alpha], results[0].details["delta"][3:])


@pytest.mark.parametrize("kutta", ["morino", "pressure"])
@pytest.mark.parametrize("mark_branch", [False, True])
def test_stall_branch(kutta, mark_branch, monkeypatch):
    from ventorum.viscous import alpha_correction as module

    # Flag only the branch that lies entirely on the flat part of the polar.
    residual = module._panel_residual

    def mark_stalled_branch(*args):
        state = residual(*args)
        state["curve_outside"][:] = np.all(state["alpha_v"] > np.radians(13.0))
        return state

    if mark_branch:
        monkeypatch.setattr(module, "_panel_residual", mark_stalled_branch)
    angles = np.radians(np.arange(-20.0, 41.0))
    cl = np.where(angles <= np.radians(12), 6.3 * angles,
                  np.where(angles >= np.radians(13), 0.5,
                           6.3 * np.radians(12) + (0.5 - 6.3 * np.radians(12))
                           * (np.degrees(angles) - 12)))
    polar = TabulatedAirfoil(alpha=angles, Cl_data=cl, Cd_data=np.full_like(cl, 0.01))
    result = _solve(polar, conditions=_condition(16), settings=_settings(n_panels=2, panel_kutta=kutta))
    assert result.converged
    assert result.details["post_stall"]
    assert result.details["branch_search_runs"] == 2
    for branch in result.details.get("branches", [result]):
        assert branch.converged
        if mark_branch:
            flagged = any("attached branch" in msg for msg in branch.totals.trust.warnings)
            assert flagged == np.all(branch.details["alpha_eff"] > np.radians(13.0))
        if kutta == "pressure":
            panel = branch.details["panel_result"]
            assert panel.kutta_residual < 1e-8
            assert panel.trust_note in branch.details["notes"]
            assert panel.trust_note in branch.totals.trust.warnings
        assert branch.totals.e == pytest.approx(
            branch.totals.CL**2 / (np.pi * branch.totals.AR * branch.totals.CDi))
        # Defect-corrected polar (see test_cl_matches_polar).
        np.testing.assert_allclose(branch.spanwise[0].Cl, _defect_corrected(branch, polar), atol=1e-10)
    # The polar has a flat part beyond the drop at stall and a sloped
    # part during that drop. The solutions use different parts at the tip.
    branches = result.details.get("branches", [result])
    assert len(branches) > 1
    if mark_branch:
        assert {bool(np.all(b.details["alpha_eff"] > np.radians(13.0))) for b in branches} == {False, True}
    assert any(all(flag == "post-stall, non-unique" for flag in b.details["strip_flags"]) for b in branches)


def test_profile_drag_and_moment():
    polar = LinearAirfoil(a0=5, Cd0=0.023, Cm0=-0.08)
    result = _solve(polar, wing=_wing(shape="2412"))
    area = result.details["strip_area"]
    correction = polar.Cm(result.details["alpha_eff"]) - result.details["cm_section_inviscid"]
    np.testing.assert_allclose(result.spanwise[0].Cm_section,
                               result.details["cm_section_pressure"] + correction, atol=1e-12)
    assert result.totals.CDp == pytest.approx(np.dot(area, polar.Cd(result.details["alpha_eff"])) / 8)
    # The profile drag acts along the free stream at the quarter chord (x = 0.25 m, z = 0)
    # with the moment reference point at the origin: My = -0.25 m * D sin(alpha).
    drag = np.dot(area, polar.Cd(result.details["alpha_eff"]))
    profile_cm = -0.25 * drag * np.sin(result.condition.alpha) / 8
    assert result.totals.Cm == pytest.approx(
        result.details["panel_result"].Cm + np.dot(area, correction) / 8 + profile_cm)


def test_gpu_request_refused(monkeypatch):
    from ventorum import gpu

    monkeypatch.setattr(gpu, "available", lambda: False)
    with pytest.raises(ValueError, match="CPU.*GPU|GPU.*CPU"):
        _solve(settings=_settings(panel_backend="gpu"))


@pytest.mark.parametrize("kutta", ["morino", "pressure"])
def test_ground_supported(kutta):
    result = _solve(settings=_settings(panel_kutta=kutta, panel_ground_solver="direct"),
                    conditions=_condition(h=2.0))
    assert result.converged
    assert result.details["factorization_count"] == 1
    # Defect-corrected polar (see test_cl_matches_polar).
    np.testing.assert_allclose(result.spanwise[0].Cl, _defect_corrected(result, LinearAirfoil(a0=5.0)),
                               atol=1e-10)


def test_krylov_refused():
    with pytest.raises(ValueError, match="one.*LU|one.*factorization"):
        _solve(settings=_settings(panel_ground_solver="krylov"), conditions=_condition(h=2.0))


def test_response_memory_eviction():
    wing = _wing()
    coords = airfoil("0012").coords
    mesh = mesh_lifting_surface(wing, [coords, coords], n_chord=4, n_span=2, half=True)
    maps, _ = _surface_strip_maps(mesh, wing, 2, np.linspace(0, 1, 3), 0, True)
    solver = PanelSolver(mesh, S_ref=8, b_ref=8, c_ref=1)
    solver._set_viscous_strips(maps)
    solver.solve_conditions([_condition()])
    cfg = solver._configs[("free",)]
    assert solver._factor_bytes(cfg)[0] >= cfg.viscous_units.nbytes
    solver._factor_budget_host = 0
    solver._trim_factors()
    assert cfg.viscous_units is None
    assert not cfg.systems


@pytest.mark.parametrize("kutta", ["morino", "pressure"])
def test_analytic_residual_jacobian(monkeypatch, kutta):
    from ventorum.viscous import alpha_correction as module

    original = module._panel_residual
    checked = False

    def check(x, *args):
        nonlocal checked
        state = original(x, *args)
        if not checked:
            trial = x + np.linspace(-0.01, 0.02, len(x))
            jac = original(trial, *args)["jac"]
            fd = np.empty_like(jac)
            for k in range(len(x)):
                step = np.zeros_like(x)
                step[k] = 1e-6
                fd[:, k] = (original(trial + step, *args)["r"] - original(trial - step, *args)["r"]) / 2e-6
            np.testing.assert_allclose(jac, fd, rtol=2e-7, atol=2e-8)
            checked = True
        return state

    monkeypatch.setattr(module, "_panel_residual", check)
    result = _solve(settings=_settings(panel_kutta=kutta))
    assert checked and result.converged


def test_pressure_sweep_reuses_wake_response():
    settings = _settings(panel_kutta="pressure")
    single = _solve(settings=settings)
    sweep = _solve(settings=settings, conditions=[_condition(a) for a in (0, 2, 4, 6, 8)])
    assert all(r.converged for r in sweep)
    assert sweep[-1].details["factorization_count"] == 1
    assert sweep[-1].details["solve_count"] == single.details["solve_count"]
    assert sweep[-1].details["solve_rhs_count"] == single.details["solve_rhs_count"]


def test_ground_auto_sweep():
    conditions = [_condition(a, h=2.0) for a in (0, 2, 4)]
    results = _solve(conditions=conditions)
    for cond, res in zip(conditions, results):
        assert res.converged
        assert res.details["dispatch"]["ground_solver"] == "direct"
        assert "one direct LU" in res.details["dispatch"]["ground_solver_reason"]
        assert res.totals.CL == pytest.approx(_solve(conditions=cond).totals.CL, abs=1e-10)
    assert results[-1].details["factorization_count"] == len(conditions)


def test_full_mesh_backend_parity():
    cond = _condition(beta=np.radians(3))
    numpy = _solve(conditions=cond, settings=_settings(use_symmetry=False))
    numba = _solve(conditions=cond, settings=_settings(use_symmetry=False, panel_backend="numba"))
    assert numpy.converged and numba.converged
    np.testing.assert_allclose(numpy.details["cp"], numba.details["cp"], atol=1e-12, rtol=1e-12)


def test_flap_offset_and_moment():
    wing = _wing(shape="2412")
    wing.controls = [ControlSurface("flap", 0, 1, 0.75, np.radians(5))]
    result = _solve(wing=wing)
    assert result.converged
    np.testing.assert_allclose(result.details["cl_inviscid"],
                               result.details["cl_viscous"] - result.details["flap_offset"], atol=1e-10)
    assert np.all(np.isfinite(result.spanwise[0].Cm_section))


def test_converged_flapped_section_polar_gives_zero_correction(monkeypatch):
    """A polar equal to the converged flapped section gives a CL correction below 0.1 %.

    NACA 2412 wing with a 5 deg full-span flap at 0.75 chord, n_chord 10.
    The converged and the same-mesh references are both the flapped cut
    section, so the coupling has no thin-airfoil flap offset. With the
    offset, this polar got 0.10 deg and a CL 1.1 % lower (the flap
    counted twice). The polar comes from a source that gets the flap, so
    no Glauert shift is added to it.
    """
    from ventorum.viscous import alpha_correction as module

    wing = _wing(shape="2412")
    wing.controls = [ControlSurface("flap", 0, 1, 0.75, np.radians(5))]
    captured = _capture_references(monkeypatch)
    _solve(wing=wing)
    curves = {id(c): c for c in captured["refs"]}
    assert len(curves) == 1

    class Source:
        def __init__(self):
            self.flaps = []

        def polar(self, *, section, Re, alphas_deg, flap=None, height=None):
            self.flaps.append(flap)
            polar = _ReferencePolar(captured["refs"][0])
            polar.alpha = np.radians(np.asarray(alphas_deg, dtype=float))
            polar.name = "converged flapped section"
            return polar

    source = Source()
    original = module.blend_tabulated
    monkeypatch.setattr(module, "blend_tabulated",
                        lambda first, second, weight: first if first is second else original(first, second, weight))
    result = _solve(source, wing=wing)
    inv = make_solver("panel3d").solve(wing, _condition(), _settings())
    assert result.converged
    assert all(flap is not None and flap[2] == pytest.approx(5.0) for flap in source.flaps)
    np.testing.assert_array_equal(result.details["flap_offset"], 0.0)
    change = result.totals.CL / inv.totals.CL - 1.0
    print(f"flapped identity: max |delta| {np.degrees(np.max(np.abs(result.details['delta']))):.2e} deg, "
          f"CL change {100 * change:+.5f} %")
    assert abs(change) < 1e-3


def test_unconverged_has_no_branch_verdict():
    with pytest.warns(RuntimeWarning, match="did not converge"):
        result = _solve(max_iter=0)
    assert not result.converged
    assert "branches" not in result.details
    assert not result.details["non_unique"]


def test_ground_polar_section_reference_uses_images():
    class Source:
        supports_ground = True

        def __init__(self):
            self.heights = []

        def polar(self, **kwargs):
            self.heights.append(kwargs.get("height"))
            angles = np.radians(kwargs["alphas_deg"])
            return TabulatedAirfoil(alpha=angles, Cl_data=5 * angles, Cd_data=np.zeros_like(angles))

    source = Source()
    free = _solve(source)
    ground = _solve(source, conditions=_condition(h=0.6))
    assert ground.converged
    assert any(h is not None for h in source.heights)
    assert np.max(np.abs(ground.details["lift_slope_section"] - free.details["lift_slope_section"])) > 1e-3
    # Defect-corrected polar (see test_cl_matches_polar); the converged 2D
    # reference of a ground strip also has the ground.
    np.testing.assert_allclose(ground.spanwise[0].Cl, _defect_corrected(ground, LinearAirfoil(a0=5.0)),
                               atol=1e-10)
    assert np.max(np.abs(ground.details["cl_section_converged"] - free.details["cl_section_converged"])) > 1e-3


def test_identity_moment_preserves_all_loads(monkeypatch):
    # The lift identity is now the converged inviscid 2D section (see
    # test_identity_polar_gives_zero_correction); the moment identity stays
    # the same-mesh moment quadratic of the section.
    from ventorum.panel3d.mesh import _close_trailing_edge, _resample_section, _target_x
    from ventorum.solvers.panel3d import _morino_section_line

    x = _target_x(10, "cosine")
    yu, yl = _resample_section(airfoil("2412").coords, x)
    yu, yl = _close_trailing_edge(x, yu, yl)
    polygon = np.vstack([np.column_stack([x[::-1], yu[::-1]]), np.column_stack([x[1:], yl[1:]])])
    _, _, cm = _morino_section_line(polygon)

    wing = _wing(shape="2412")
    captured = _capture_references(monkeypatch)
    _solve(wing=wing)
    polars = _reference_polars(captured["refs"], cm)
    result = _solve(polars, wing=wing)
    inv = make_solver("panel3d").solve(wing, _condition(), _settings())
    assert result.converged
    assert np.max(np.abs(result.details["delta"])) < 1e-9
    for key in ("CL", "CDi", "Cm", "CY", "Cl", "Cn"):
        assert getattr(result.totals, key) == pytest.approx(getattr(inv.totals, key), abs=1e-12)


def test_same_mesh_polar_gives_the_mesh_error_correction():
    """The same-mesh section line as the polar now gets the mesh-error correction.

    Before the converged 2D reference, this polar was the identity. Now it
    differs from the converged section by the discretization error of the
    cut section (a smaller lift slope on a coarse chordwise mesh), so the
    coupled CL is lower than the inviscid CL by about that error.
    """
    first = _solve()
    a = first.details["lift_slope_section"]
    a0 = first.details["alpha0_section"]
    polars = {i: LinearAirfoil(a0=slope, alpha_L0=zero) for i, (slope, zero) in enumerate(zip(a, a0))}
    result = _solve(polars)
    inv = make_solver("panel3d").solve(_wing(), _condition(), _settings())
    assert result.converged
    assert np.max(np.abs(result.details["delta"])) > 1e-3
    assert result.totals.CL < inv.totals.CL
    cl = np.concatenate([sw.Cl for sw in result.spanwise])
    expected = (np.array([polars[i].Cl(av) for i, av in enumerate(result.details["alpha_eff"])])
                - result.details["cl_section_converged"] + result.details["cl_section_mesh"])
    np.testing.assert_allclose(cl, expected, atol=1e-10, rtol=0)
    slope_error = 1 - a / (result.details["cl_section_converged"] / result.details["alpha_eff"])
    print(f"CL change {result.totals.CL / inv.totals.CL - 1:+.4%}, section slope error {np.mean(slope_error):+.4%}")


def test_partition_assembly_evaluates_each_pair_once(monkeypatch):
    coords = airfoil("0012").coords
    wing = _wing()
    mesh = mesh_lifting_surface(wing, [coords, coords], n_chord=4, n_span=2, half=True)
    maps, _ = _surface_strip_maps(mesh, wing, 2, np.linspace(0, 1, 3), 0, True)
    solver = PanelSolver(mesh, S_ref=8, b_ref=8, c_ref=1)
    solver._set_viscous_strips(maps)
    pairs = 0
    original = solver._matrices

    def count(points, panels):
        nonlocal pairs
        pairs += len(points) * len(panels)
        return original(points, panels)

    monkeypatch.setattr(solver, "_matrices", count)
    solver.solve_conditions([_condition(a) for a in range(10)])
    assert pairs == 2 * len(solver.centroids)**2
    assert solver.factorization_count == 1


def test_coupled_moment_arm_is_the_panel_area_centroid(monkeypatch):
    """The coupled panel moments use the same moment arm as the inviscid solver.

    The force of a constant Cp on a panel acts at its area centroid. On a
    tapered and swept wing the corner average of a panel (its collocation
    point) is a different point. With the identity polar the coupled Cp is
    the inviscid Cp, so the pressure moments of the coupled solve must equal
    the inviscid moments. With the corner average as the arm, Cm differed
    by about 1e-3 relative on this mesh.
    """
    from ventorum.panel3d import post

    wing = LiftingSurface(
        name="Wing", semi_span=4.0, spacing="uniform",
        sections=[WingSection(y_frac=0, chord=1.0, shape="0012"),
                  WingSection(y_frac=1, chord=0.4, x_le=4.0 * np.tan(np.radians(30.0)), shape="0012")],
    )
    condition = _condition()
    settings = _settings()
    captured = _capture_references(monkeypatch)
    _solve(wing=wing, conditions=condition, settings=settings)
    polars = _reference_polars(captured["refs"])

    forces = []
    original = post.integrate_forces_and_moments

    def record(*args, **kwargs):
        out = original(*args, **kwargs)
        forces.append(out)
        return out

    monkeypatch.setattr(post, "integrate_forces_and_moments", record)
    result = _solve(polars, wing=wing, conditions=condition, settings=settings)
    monkeypatch.setattr(post, "integrate_forces_and_moments", original)
    inv = make_solver("panel3d").solve(wing, condition, settings)
    assert result.converged
    assert forces
    np.testing.assert_allclose(result.details["cp"], inv.details["cp"], rtol=1e-10, atol=1e-12)
    coupled = forces[-1]
    assert coupled["Cm"] == pytest.approx(inv.totals.Cm, rel=1e-9, abs=1e-12)


def test_morino_section_line_exact_slope_and_newton_root(monkeypatch):
    """Verify _morino_section_line on NACA 4412 at 160 panels against fine central difference and root.

    Stated tolerances: 1e-7 1/rad against an independent central difference
    with step 1e-7 rad for the slope at 0 deg, and 1e-13 rad against an
    independent bracketed root (xtol 1e-15 rad) for the zero-lift angle.
    """
    import scipy.optimize
    from ventorum.solvers import panel3d as panel3d_mod
    from ventorum.solvers.panel3d import _morino_section_line, _morino_section_solution

    polygon = airfoil("4412", n_points=161).coords
    assert len(polygon) - 1 == 160
    lift, _ = _morino_section_solution(polygon)
    step = 1.0e-7
    fd_slope = float((lift(step) - lift(-step)) / (2.0 * step))
    exact_root = float(scipy.optimize.brentq(lift, -0.5, 0.5, xtol=1.0e-15))

    slope, alpha0, _ = _morino_section_line(polygon)
    assert abs(slope - fd_slope) < 1.0e-7
    assert abs(alpha0 - exact_root) < 1.0e-13
    assert abs(float(lift(alpha0))) < 1.0e-13

    # Fallback when the lift callable has no slope attribute: central difference.
    original = panel3d_mod._morino_section_solution

    def without_slope(poly, ground=None):
        fn, mom = original(poly, ground)
        return (lambda a: fn(a)), mom

    monkeypatch.setattr(panel3d_mod, "_morino_section_solution", without_slope)
    slope_fb, alpha0_fb, _ = _morino_section_line(polygon)
    assert abs(slope_fb - fd_slope) < 1.0e-6
    assert abs(alpha0_fb - exact_root) < 1.0e-12




def test_profile_drag_force_adds_its_moment_about_the_reference_point():
    """The profile drag of each strip acts at its quarter chord along the free stream.

    The lift polar is the same in both solves, so the coupled solution does
    not change. Only the profile drag changes: Cl, Cm and Cn must change by
    the moment ``r x F`` of the profile-drag force about the moment
    reference point (Katz and Plotkin 2001, chapter 12), with the signs
    Cl = -Mx / (q S b), Cm = My / (q S c), Cn = -Mz / (q S b). Before the
    fix the moments did not change and ``Cd_profile`` was None.
    """
    from ventorum.core.datatypes import Aircraft

    ref_point = np.array([0.1, 0.3, -0.5])
    condition = _condition(alpha=4.0)
    results = []
    for cd0 in (0.0, 0.02):
        aircraft = Aircraft(surfaces=[_wing()], ref_point=ref_point.copy())
        results.append(_solve(LinearAirfoil(a0=5.0, Cd0=cd0), wing=aircraft, conditions=condition,
                              settings=_settings(n_chord=6)))
    clean, dragged = results
    assert clean.converged and dragged.converged
    sw = dragged.spanwise[0]
    np.testing.assert_allclose(sw.Cd_profile, 0.02, rtol=0, atol=1e-15)
    area = dragged.details["strip_area"]
    # Rectangular wing of chord 1 m at the origin: quarter chord at x = 0.25 m, z = 0.
    quarter_chord = np.column_stack([np.full(len(sw.y), 0.25), sw.y, np.zeros(len(sw.y))])
    direction = np.array([np.cos(condition.alpha), 0.0, np.sin(condition.alpha)])
    force = (area * 0.02)[:, None] * direction[None, :]  # per unit q [m^2]
    moment = np.sum(np.cross(quarter_chord - ref_point, force), axis=0) / 8.0
    expected = np.array([-moment[0] / 8.0, moment[1] / 1.0, -moment[2] / 8.0])
    actual = np.array([dragged.totals.Cl - clean.totals.Cl, dragged.totals.Cm - clean.totals.Cm,
                       dragged.totals.Cn - clean.totals.Cn])
    assert np.max(np.abs(expected)) > 1e-3
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-13)
    assert dragged.totals.CDp == pytest.approx(0.02 * np.sum(area) / 8.0, rel=1e-12)
    assert dragged.totals.CL == pytest.approx(clean.totals.CL, rel=1e-12)


def test_mirrored_one_sided_surface_is_the_reflection_of_its_original():
    """A one-sided surface and its exact y mirror give reflected viscous panel results.

    Each physical strip keeps its polar: the polar dict of the mirror is
    reversed, because the strips of a mirrored surface run from the tip to
    the root. Reflection keeps CL, CDi, CDp and Cm and reverses Cl and Cn
    (r x F with the axes of the theory manual). Before the fix the panel
    strips of the mirror ran from the root to the tip, so the maps, areas
    and polars of different physical strips were paired.
    """
    from ventorum.core.datatypes import Aircraft

    wing = LiftingSurface(name="Wing", semi_span=4.0, is_symmetric=False, position=[0.0, 0.5, 0.0],
                          spacing="uniform",
                          sections=[WingSection(0.0, 1.0, shape="0012"), WingSection(1.0, 0.6, shape="0012")])
    normal = LinearAirfoil(name="normal", a0=2 * np.pi, Cd0=0.01, Cm0=-0.02)
    reduced = LinearAirfoil(name="reduced", a0=np.pi, Cd0=0.03, Cm0=-0.02)
    physical = [normal, normal, reduced, reduced]
    out = {}
    for mirror in (False, True):
        surface = wing.mirrored() if mirror else wing.clone()
        aircraft = Aircraft(surfaces=[surface], ref_point=[0.25, 0.0, 0.0], S_ref=3.2, b_ref=4.0, c_ref=0.8)
        polars = dict(enumerate(physical[::-1] if mirror else physical))
        out[mirror] = _solve(polars, wing=aircraft, conditions=FlightCondition(V_inf=25.0, alpha=0.06),
                             settings=_settings(n_panels=4, n_chord=6))
    right, left = out[False], out[True]
    assert right.converged and left.converged
    for key, sign in (("CL", 1), ("CDi", 1), ("CDp", 1), ("Cm", 1), ("Cl", -1), ("Cn", -1)):
        assert getattr(left.totals, key) == pytest.approx(sign * getattr(right.totals, key), rel=0, abs=1e-10)
    a, b = right.spanwise[0], left.spanwise[0]
    np.testing.assert_allclose(b.y, -a.y[::-1], rtol=0, atol=1e-12)
    for key in ("alpha_eff", "Cl", "Cd_profile", "Cm_section"):
        np.testing.assert_allclose(getattr(b, key), getattr(a, key)[::-1], rtol=0, atol=1e-10, err_msg=key)
    for key in ("alpha_eff", "cd_profile", "strip_area", "cl_polar", "delta"):
        np.testing.assert_allclose(left.details[key], right.details[key][::-1], rtol=0, atol=1e-10,
                                   err_msg=key)
