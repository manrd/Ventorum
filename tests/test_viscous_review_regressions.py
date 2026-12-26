"""Regression checks for section references in the viscous coupling."""

from dataclasses import replace

import numpy as np
import pytest

import ventorum as vt
from ventorum.aero.loads import strip_onset_speed
from ventorum.aero.polar_table import PolarTable
from ventorum.core.constants import MU_SL
from ventorum.geometry.controls import flap_effectiveness, flap_moment_derivative
from ventorum.viscous.alpha_correction import (
    _PanelCoupling, _not_converged_note, _strip_control, solve_viscous,
)


def _wing(deflection=0.0, end=1.0):
    return vt.LiftingSurface(
        semi_span=4.0,
        sections=[vt.WingSection(y_frac=0.0, chord=1.0, shape="0012"),
                  vt.WingSection(y_frac=1.0, chord=1.0, shape="0012")],
        controls=[vt.ControlSurface(name="flap", eta_start=0.0, eta_end=end,
                                    hinge_x_c=0.75, deflection=deflection)],
    )


@pytest.mark.parametrize("n_chord", [1, 4])
@pytest.mark.parametrize("tabulated", [False, True])
def test_thin_flap_polar_preserves_lift_and_moment(n_chord, tabulated):
    deflection = np.radians(10.0)
    ac = vt.Aircraft(surfaces=[_wing(deflection)], ref_point=np.array([0.25, 0.0, 0.0]))
    for section in ac.surfaces[0].sections:
        section.shape = None
    settings = vt.SolverSettings(solver_type="vlm", n_panels=6, n_chord=n_chord)
    condition = vt.FlightCondition(V_inf=40.0, alpha=np.radians(2.0))
    if tabulated:
        alpha = np.radians(np.linspace(-20.0, 25.0, 91))
        polar = vt.TabulatedAirfoil(alpha=alpha, Cl_data=2 * np.pi * alpha,
                                    Cd_data=np.zeros_like(alpha), Cm_data=np.zeros_like(alpha))
    else:
        polar = vt.LinearAirfoil(a0=2 * np.pi, Cd0=0.0, Cm0=0.0)
    inviscid = vt.analyze(ac, condition, settings)
    coupled = solve_viscous(ac, condition, settings, polar, model="vlm", tol=1e-10)
    assert coupled.converged
    np.testing.assert_allclose(coupled.details["delta"], 0.0, atol=1e-10, rtol=0)
    assert coupled.totals.CL == pytest.approx(inviscid.totals.CL, abs=1e-10)
    assert coupled.totals.Cm == pytest.approx(inviscid.totals.Cm, abs=1e-10)


def test_flap_moment_retains_the_departure_from_thin_airfoil_theory():
    ac = vt.Aircraft(surfaces=[_wing(np.radians(10.0))], ref_point=np.array([0.25, 0.0, 0.0]))
    for section in ac.surfaces[0].sections:
        section.shape = None
    settings = vt.SolverSettings(solver_type="vlm", n_panels=6, n_chord=4)
    condition = vt.FlightCondition(V_inf=40.0, alpha=0.0)
    baseline = solve_viscous(ac, condition, settings, vt.LinearAirfoil(Cd0=0.0, Cm0=0.0))
    corrected = solve_viscous(ac, condition, settings, vt.LinearAirfoil(Cd0=0.0, Cm0=-0.04))
    assert corrected.totals.Cm - baseline.totals.Cm == pytest.approx(-0.04, abs=1e-12)


def test_nonzero_mach_coupling_reports_the_missing_section_rule():
    settings = vt.SolverSettings(n_panels=6, n_chord=4)
    condition = vt.FlightCondition(V_inf=50.0, alpha=0.05, mach=0.2)
    with pytest.warns(RuntimeWarning, match="section compressibility"):
        result = solve_viscous(_wing(), condition, settings, vt.LinearAirfoil())
    assert any("section compressibility" in note for note in result.details["notes"])
    assert any("section compressibility" in note for note in result.totals.trust.warnings)
    clean = solve_viscous(_wing(), replace(condition, mach=0.0), settings, vt.LinearAirfoil())
    assert not any("section compressibility" in note for note in clean.details["notes"])


def test_nonconvergence_note_uses_the_completed_iteration_count():
    note = _not_converged_note({"hist": [0.2, 0.1, 0.09]}, 100, 1e-6)
    assert "in 2 iterations" in note


@pytest.mark.parametrize("symmetric", [True, False])
@pytest.mark.parametrize("spacing", ["uniform", "cosine", "half_cosine"])
def test_panel_transition_polar_uses_the_cut_section_deflection(symmetric, spacing):
    wing = _wing(np.radians(10.0), end=0.5)
    wing.controls[0].symmetric = symmetric
    ac = vt.Aircraft(surfaces=[wing])
    settings = vt.SolverSettings(n_panels=32, n_chord=4, spacing=spacing)
    lattice = _PanelCoupling._metadata_lattice(ac, settings)
    eta = np.abs(lattice.qc_mid[:, 1]) / wing.semi_span
    expected = np.clip((0.525 - eta) / 0.05, 0.0, 1.0) * 10.0
    if not symmetric:
        expected = np.where(lattice.strip_is_right, expected, -expected)
    actual = np.array([_strip_control(lattice, ac, s)[0] for s in range(lattice.n_strips)])
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
    assert np.any((np.abs(expected) > 0.0) & (np.abs(expected) < 10.0))


@pytest.mark.parametrize("rates", [dict(r=0.5), dict(p=0.4), dict(q=0.6), {}])
def test_panel_residual_and_reynolds_use_the_reported_local_speed(rates):
    alpha_deg = np.linspace(-20.0, 20.0, 41)
    cl = np.broadcast_to(1.5 * np.pi * np.radians(alpha_deg), (2, 1, 41)).copy()
    cd = np.empty_like(cl)
    cd[0], cd[1] = 0.01, 0.04
    table = PolarTable(Re=np.array([1e5, 1e8]), flap_deg=np.array([0.0]), alpha_deg=alpha_deg,
                       Cl=cl, Cd=cd, Cm=np.zeros_like(cl))
    condition = vt.FlightCondition(V_inf=25.0, alpha=0.06, **rates)
    settings = vt.SolverSettings(n_panels=3, n_chord=8, spacing="uniform", panel_backend="numpy",
                                  panel_cache=False)
    result = solve_viscous(_wing(), condition, settings, table, model="panel3d", tol=1e-10)
    assert result.converged
    reported = np.concatenate([sw.Cl for sw in result.spanwise])
    np.testing.assert_allclose(result.details["cl_inviscid"], reported, atol=1e-10, rtol=0)
    target = (result.details["cl_polar"] - result.details["cl_section_converged"]
              + result.details["cl_section_mesh"])
    np.testing.assert_allclose(reported, target, atol=1e-9, rtol=0)
    lattice = _PanelCoupling._metadata_lattice(vt.Aircraft(surfaces=[_wing()]), settings)
    ac = vt.Aircraft(surfaces=[_wing()])
    ac.compute_reference_values()
    speed = strip_onset_speed(lattice, condition, ac.ref_point)
    reynolds = condition.rho * speed * lattice.chord / MU_SL
    expected = [float(table.at(re, 0.0).Cd(a)) for re, a in zip(reynolds, result.details["alpha_eff"])]
    np.testing.assert_allclose(result.details["cd_profile"], expected, atol=1e-14, rtol=1e-12)


def test_thin_flap_constants_have_the_same_reference():
    """Glauert lift and moment increments use the same deflection [rad]."""
    angle = np.radians(10.0)
    assert flap_effectiveness(0.75) * angle > 0.0
    assert flap_moment_derivative(0.75) * angle < 0.0


def test_panel_profile_drag_and_moment_use_local_dynamic_pressure():
    ac = vt.Aircraft(surfaces=[_wing()])
    ac.compute_reference_values()
    settings = vt.SolverSettings(n_panels=3, n_chord=8, spacing="uniform", panel_backend="numpy", panel_cache=False)
    condition = vt.FlightCondition(V_inf=25.0, alpha=0.06, r=0.5)
    clean = solve_viscous(ac, condition, settings, vt.LinearAirfoil(a0=5.0), model="panel3d", tol=1e-10)
    polar = vt.LinearAirfoil(a0=5.0, Cd0=0.02, Cm0=-0.04)
    loaded = solve_viscous(ac, condition, settings, polar, model="panel3d", tol=1e-10)
    lattice = _PanelCoupling._metadata_lattice(ac, settings)
    speed = strip_onset_speed(lattice, condition, ac.ref_point)
    area = loaded.details["strip_area"]
    from ventorum.aero.system import freestream_direction, rotation_velocity

    direction = freestream_direction(condition.alpha, condition.beta)
    onset = condition.V_inf * direction + rotation_velocity(condition, lattice.qc_mid, ac.ref_point)
    ratio = (speed / condition.V_inf)**2
    force = (area * polar.Cd0 * ratio)[:, None] * onset / speed[:, None]
    expected_drag = np.sum(force @ direction) / ac.S_ref
    assert loaded.totals.CDp == pytest.approx(expected_drag, rel=1e-12, abs=1e-14)
    lift_axis = np.array([-np.sin(condition.alpha), 0.0, np.cos(condition.alpha)])
    side_axis = np.cross(lift_axis, direction)
    assert loaded.totals.CL - clean.totals.CL == pytest.approx(np.sum(force @ lift_axis) / ac.S_ref, abs=1e-12)
    assert loaded.totals.CY - clean.totals.CY == pytest.approx(np.sum(force @ side_axis) / ac.S_ref, abs=1e-12)
    moment = np.sum(np.cross(lattice.qc_mid - ac.moment_reference(), force), axis=0)
    # The couple has the dynamic pressure of the onset in the section plane, here the
    # x-z plane of this flat wing: the yaw rate gives the onset a part along the span.
    couple_ratio = (onset[:, 0]**2 + onset[:, 2]**2) / condition.V_inf**2
    moment += np.sum((area * lattice.chord * polar.Cm0 * couple_ratio)[:, None]
                     * np.cross(lattice.normal, lattice.chord_dir), axis=0)
    assert loaded.totals.Cm - clean.totals.Cm == pytest.approx(moment[1] / (ac.S_ref * ac.c_ref), abs=1e-12)
    # The reported viscous angle keeps the geometric strip onset angle.
    geometric = np.concatenate([s.alpha_i + s.alpha_eff for s in clean.spanwise])
    np.testing.assert_allclose(np.concatenate([s.alpha_i + s.alpha_eff for s in loaded.spanwise]),
                               geometric, atol=1e-12, rtol=0)
    points = lattice.qc_mid + 0.5 * lattice.chord[:, None] * lattice.chord_dir
    local = condition.V_inf * direction + rotation_velocity(condition, points, ac.ref_point)
    expected_angle = np.arctan2(np.sum(lattice.normal * local, axis=1),
                                np.sum(lattice.chord_dir * local, axis=1))
    np.testing.assert_allclose(geometric, expected_angle, atol=1e-12, rtol=0)
