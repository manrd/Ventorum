"""Two-variable decambering of the steady lattice solvers."""

from dataclasses import replace

import numpy as np
import pytest

from ventorum.aero.loads import compute_loads, strip_onset_speed
from ventorum.aero.polar_table import PolarTable
from ventorum.core.datatypes import (
    Aircraft, ControlSurface, FlightCondition, LiftingSurface, LinearAirfoil, SolverSettings, TabulatedAirfoil, WingSection,
)
from ventorum.geometry.controls import flap_effectiveness, flap_moment_derivative
from ventorum.solvers.core import assemble_vlm
from ventorum.viscous.alpha_correction import _MomentLookup, solve_viscous


def _wing():
    return LiftingSurface(semi_span=4.0, sections=[WingSection(y, 1.0) for y in (0, 1)])


def _case(alpha_deg):
    return FlightCondition(V_inf=30.0, alpha=np.radians(alpha_deg))


def _pitch_up_polar():
    a = np.radians(np.arange(-20.0, 41.0))
    stall = np.radians(10.0)
    excess = np.maximum(a - stall, 0.0)
    return TabulatedAirfoil(
        alpha=a, Cl_data=5.8 * np.minimum(a, stall) - 0.35 * excess,
        Cd_data=0.01 + 0.1 * excess, Cm_data=-0.02 + 0.45 * excess,
    )


def _vortex_coefficients(result):
    """Integrate bound circulation [m^2/s] about each strip quarter chord."""
    lat = result.details["lattice"]
    s = lat.panel_strip
    arm = (lat.a + lat.b) / 2 - lat.qc_mid[s]
    x = np.sum(arm * lat.chord_dir[s], axis=1) / lat.chord[s]
    cl = 2 * result.details["gamma"] / (result.condition.V_inf * lat.chord[s])
    return np.bincount(s, cl), np.bincount(s, -cl * x)


@pytest.mark.parametrize("model", ["vlm", "llt"])
def test_one_variable_remains_the_default(model):
    wing, polar = _wing(), _pitch_up_polar()
    settings = SolverSettings(n_panels=6, n_chord=4)
    cases = [_case(4), _case(18)]
    default = solve_viscous(wing, cases, settings, polar, model=model)
    explicit = solve_viscous(wing, cases, settings, polar, model=model, decambering="one_variable")
    for a, b in zip(default, explicit):
        assert a.converged and b.converged
        assert a.residual_history == b.residual_history
        assert a.details.keys() == b.details.keys()
        assert "delta2" not in a.details
        for key in ("gamma", "delta", "alpha_eff"):
            assert np.array_equal(a.details[key], b.details[key])
        for name in ("CL", "CDi", "CDp", "Cm", "Cn", "Cl", "CY"):
            assert getattr(a.totals, name) == getattr(b.totals, name)


@pytest.mark.parametrize(("model", "n_chord"), [("vlm", 6), ("vlm", 1), ("llt", 1)])
def test_pitch_up_and_section_balance(model, n_chord):
    settings = SolverSettings(n_panels=6, n_chord=n_chord, wake_alignment="body")
    polar = _pitch_up_polar()
    aircraft = Aircraft(surfaces=[_wing()], ref_point=np.array([0.25, 0.0, 0.0]))
    stalled, attached = solve_viscous(
        aircraft, [_case(20), _case(4)], settings, polar, model=model, decambering="two_variable", tol=1e-11,
    )
    assert not attached.details["post_stall"]
    assert stalled.details["post_stall"]
    assert stalled.totals.Cm > attached.totals.Cm + 0.02
    for result in [attached, *stalled.details.get("branches", [stalled])]:
        d = result.details
        assert result.converged
        # The lifting-line diagonal includes the local onset direction.
        if model == "vlm":
            assert d["factorization_count"] == 1
        else:
            assert d["factorization_count"] == sum(r.details["factorized"] for r in (attached, stalled))
        assert np.max(np.abs(d["delta2"])) > 0.01
        av = d["alpha_eff"]
        cl, cm = _vortex_coefficients(result)
        np.testing.assert_allclose(cl, polar.Cl(av), rtol=0, atol=1e-11)
        np.testing.assert_allclose(av, d["alpha0_section"] + cl / d["lift_slope_section"] + d["delta"],
                                   rtol=0, atol=1e-14)
        np.testing.assert_allclose(d["cm_inviscid"], polar.Cm(av), rtol=0, atol=1e-11)
        np.testing.assert_allclose(result.spanwise[0].Cd_profile, polar.Cd(av), rtol=1e-12, atol=1e-14)
        if n_chord == 1:
            np.testing.assert_allclose(np.pi / 8 * d["delta2"], polar.Cm(av), rtol=0, atol=1e-11)
            np.testing.assert_allclose(result.spanwise[0].Cm_section, d["cm_inviscid"], rtol=1e-12, atol=1e-14)
        else:
            np.testing.assert_allclose(cm, polar.Cm(av), rtol=0, atol=1e-11)
            assert np.all(result.spanwise[0].Cm_section == 0.0)


def test_vlm_changes_the_chord_load_and_counts_the_moment_once():
    settings = SolverSettings(n_panels=6, n_chord=4)
    wing = _wing()
    polar = LinearAirfoil(Cm0=-0.045)
    one = solve_viscous(wing, _case(4), settings, polar)
    two = solve_viscous(wing, _case(4), settings, polar, decambering="two_variable", tol=1e-11)
    assert two.converged
    assert np.max(np.abs(one.details["gamma"] - two.details["gamma"])) > 0.01
    np.testing.assert_allclose(_vortex_coefficients(two)[1], polar.Cm0, rtol=0, atol=1e-11)
    d = two.details
    lat = d["lattice"]
    reference = replace(lat, airfoils=[LinearAirfoil()] * lat.n_strips, geom_cache={}, kernel_cache=None)
    loads = compute_loads(reference, d["gamma"], two.condition, 8.0, 8.0, 1.0, ref_point=d["ref_point"],
                          alpha_eff_strip=d["alpha_eff"], wake_dir=d["wake_dir"])
    assert two.totals.Cm == pytest.approx(loads.totals.Cm, rel=1e-12, abs=1e-14)
    # Reconstruct the boundary condition from the two reported angles.
    matrix, rhs, umap = assemble_vlm(lat, two.condition, None, True, d["wake_dir"], d["ref_point"])
    panels = umap.unknown_panels
    strip = lat.panel_strip[panels]
    turn = d["delta"][strip] + (lat.cp[panels, 0] - 0.5) * d["delta2"][strip]
    expected = rhs + two.condition.V_inf * np.cos(two.condition.alpha) * turn
    np.testing.assert_allclose(matrix @ d["gamma"][panels], expected, rtol=1e-12, atol=1e-14)


def test_lifting_line_uses_the_reference_moment_and_reuses_both_angles():
    wing = _wing()
    for section in wing.sections:
        section.airfoil = LinearAirfoil(Cm0=-0.03)
    polar = LinearAirfoil(Cm0=0.02)
    results = solve_viscous(wing, [_case(5), _case(5)], SolverSettings(n_panels=4), polar,
                            model="llt", decambering="two_variable", tol=1e-11)
    for result in results:
        d = result.details
        assert d["factorization_count"] == 1
        np.testing.assert_allclose(d["delta2"], (0.02 + 0.03) * 8 / np.pi, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(result.spanwise[0].Cm_section, polar.Cm0, rtol=1e-12, atol=1e-14)
    assert results[1].iterations == 0


def test_moment_lookup_derivative_and_clamp():
    polar = _pitch_up_polar()
    angles = np.radians([-30.0, 5.0, 15.5, 45.0])
    lookup = _MomentLookup([polar] * 4, np.arange(4))
    cm, slope = lookup(angles)
    np.testing.assert_array_equal(cm, polar.Cm(angles))
    np.testing.assert_allclose(slope, [0, 0, 0.45, 0], rtol=1e-12, atol=1e-14)


def test_swept_flapped_cambered_wing_matches_both_targets():
    # Swept NACA 2412 example with a prescribed section polar.
    wing = LiftingSurface(
        semi_span=4.0, sweep_le=np.radians(25), spacing="cosine",
        sections=[WingSection(y, 1.0, shape="2412") for y in (0, 1)],
        controls=[ControlSurface("flap", 0.0, 1.0, 0.75, np.radians(10.0))],
    )
    settings = SolverSettings(n_panels=10, n_chord=8, spacing="cosine")
    polar = LinearAirfoil(alpha_L0=np.radians(-2.0), Cm0=-0.05)
    results = solve_viscous(wing, [_case(a) for a in (0, 4, 8, 12)], settings, polar,
                            decambering="two_variable", tol=1e-11)
    for result in results:
        assert result.converged
        d = result.details
        cl, cm = _vortex_coefficients(result)
        cl_polar = polar.Cl(d["alpha_eff"] + flap_effectiveness(0.75) * np.radians(10))
        cm_polar = polar.Cm0 + flap_moment_derivative(0.75) * np.radians(10)
        offset = d["lift_slope_section"] * (d["alpha0_section"] - d["alpha0_thin_airfoil"])
        np.testing.assert_allclose(cl, cl_polar - offset, atol=1e-11, rtol=0)
        assert np.max(np.abs(d["cm_flap_offset"])) > 1e-4
        np.testing.assert_allclose(cm, cm_polar + d["cm_flap_offset"], atol=1e-11, rtol=0)
        assert np.mean(d["delta2"]) < 0.0


def test_flap_moment_offset_uses_the_mesh_increment():
    wing = _wing()
    phi = np.radians(10.0)
    wing.controls = [ControlSurface("flap", 0.0, 1.0, 0.75, phi)]
    result = solve_viscous(wing, _case(0), SolverSettings(n_panels=4, n_chord=4), LinearAirfoil(),
                           decambering="two_variable", tol=1e-11)
    # Flat section at unit chord and speed. Only the last panel turns.
    bound = (np.arange(4) + 0.25) / 4
    control = (np.arange(4) + 0.75) / 4
    influence = 1 / (2 * np.pi * (control[:, None] - bound))
    gamma = np.linalg.solve(influence, [0, 0, 0, phi])
    cm_mesh = -2 * gamma @ (bound - 0.25)
    offset = cm_mesh - flap_moment_derivative(0.75) * phi
    np.testing.assert_allclose(result.details["cm_flap_offset"], offset, atol=1e-14, rtol=1e-12)
    np.testing.assert_allclose(_vortex_coefficients(result)[1], cm_mesh, atol=1e-11, rtol=0)


@pytest.mark.parametrize("model", ["vlm", "llt"])
def test_two_variable_half_and_full_mesh_agree(model):
    wing = _wing()
    polar = _pitch_up_polar()
    case = _case(6)
    case.h = 1.5 if model == "llt" else 0.7
    settings = SolverSettings(n_panels=6, n_chord=4)
    half, full = [solve_viscous(wing, case, replace(settings, use_symmetry=sym), polar, model=model,
                                decambering="two_variable", tol=1e-11) for sym in (True, False)]
    assert half.symmetry_used and not full.symmetry_used
    for key in ("delta", "delta2", "gamma", "alpha_eff", "cm_inviscid"):
        np.testing.assert_allclose(half.details[key], full.details[key], rtol=1e-12, atol=1e-14)


def test_ground_polar_with_body_rates_uses_local_speed_and_circulation_lift():
    alpha_deg = np.arange(-15.0, 26.0)
    a = np.radians(alpha_deg)
    curve = np.broadcast_to(a, (2, 1, 2, a.size)).copy()
    polar = PolarTable(
        Re=np.array([1e5, 1e8]), flap_deg=np.array([0.0]), h_over_c=np.array([0.4, 1.0]),
        alpha_deg=alpha_deg, Cl=5.5 * curve, Cl_circulation=6.0 * curve,
        Cd=np.full_like(curve, 0.01), Cm=-0.04 + 0.1 * curve,
    )
    case = FlightCondition(V_inf=25.0, alpha=0.06, r=0.5, h=0.7)
    result = solve_viscous(_wing(), case, SolverSettings(n_panels=6, n_chord=4), polar,
                           decambering="two_variable", tol=1e-11)
    d = result.details
    assert result.converged and np.all(d["strip_circulation_lift"])
    assert not result.symmetry_used
    ratio = case.V_inf / strip_onset_speed(d["lattice"], case, d["ref_point"])
    assert np.ptp(ratio) > 0.01
    cl, cm = _vortex_coefficients(result)
    np.testing.assert_allclose(ratio * cl, 6.0 * d["alpha_eff"], atol=1e-11, rtol=0)
    np.testing.assert_allclose(ratio * cm, -0.04 + 0.1 * d["alpha_eff"], atol=1e-11, rtol=0)


def test_both_residuals_set_convergence():
    with pytest.warns(RuntimeWarning, match="Cl or Cm"):
        result = solve_viscous(_wing(), _case(0), SolverSettings(n_panels=4, n_chord=4),
                               LinearAirfoil(Cm0=-0.05), decambering="two_variable", max_iter=0)
    assert not result.converged
    assert result.residual_history == pytest.approx([0.05])
    assert "branches" not in result.details


def test_unconverged_lifting_line_keeps_the_computed_couple():
    with pytest.warns(RuntimeWarning, match="Cl or Cm"):
        result = solve_viscous(_wing(), _case(0), SolverSettings(n_panels=4), LinearAirfoil(Cm0=-0.05),
                               model="llt", decambering="two_variable", max_iter=0)
    assert not result.converged
    np.testing.assert_array_equal(result.details["cm_viscous"], -0.05)
    np.testing.assert_array_equal(result.details["cm_inviscid"], 0.0)
    np.testing.assert_array_equal(result.spanwise[0].Cm_section, 0.0)


def test_polar_source_must_supply_moment_data():
    class LiftOnly:
        def polar(self, **kwargs):
            return replace(_pitch_up_polar(), Cm_data=None)

    wing = _wing()
    for section in wing.sections:
        section.shape = "0012"
    with pytest.raises(ValueError, match="Cm data on strip"):
        solve_viscous(wing, _case(4), SolverSettings(n_panels=4, n_chord=4), LiftOnly(),
                      decambering="two_variable")


def test_invalid_decambering_inputs():
    args = (_wing(), _case(4), SolverSettings(n_panels=4, n_chord=4))
    with pytest.raises(ValueError, match="decambering"):
        solve_viscous(*args, LinearAirfoil(), decambering="unknown")
    with pytest.raises(ValueError, match="panel3d"):
        solve_viscous(*args, LinearAirfoil(), model="panel3d", decambering="two_variable")
    with pytest.raises(ValueError, match="Cm"):
        solve_viscous(*args, replace(_pitch_up_polar(), Cm_data=None), decambering="two_variable")
    # The flap shift alone cannot supply the missing base moment curve.
    args[0].controls = [ControlSurface("flap", 0.0, 1.0, 0.75, np.radians(5.0))]
    with pytest.raises(ValueError, match="Cm"):
        solve_viscous(*args, replace(_pitch_up_polar(), Cm_data=None), decambering="two_variable")
