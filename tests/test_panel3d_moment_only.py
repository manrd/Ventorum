"""Check the section couple at fixed pressure loads."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import brentq

from ventorum.airfoil import airfoil
from ventorum.core.datatypes import (
    Aircraft, FlightCondition, LiftingSurface, LinearAirfoil, SolverSettings,
    TabulatedAirfoil, WingSection,
)
from ventorum.panel3d.mesh import _close_trailing_edge, _resample_section, _target_x
from ventorum.solvers.factory import make_solver
from ventorum.solvers.panel3d import _morino_section_solution
from ventorum.viscous.alpha_correction import solve_viscous


def _case(shape="0012"):
    wing = LiftingSurface(
        name="Wing", semi_span=3.0, spacing="uniform",
        sections=[WingSection(0.0, 1.0, shape=shape), WingSection(1.0, 1.0, shape=shape)],
    )
    aircraft = Aircraft(surfaces=[wing], S_ref=6.0, b_ref=6.0, c_ref=1.0)
    settings = SolverSettings(n_panels=3, n_chord=10, panel_cache=False, panel_backend="numpy")
    return aircraft, FlightCondition(V_inf=30.0, alpha=np.radians(4.0)), settings


def _correct(aircraft, conditions, settings, polar):
    return solve_viscous(aircraft, conditions, settings, polar, model="panel3d", decambering="moment_only")


def _check_forces(result, base):
    assert result.converged and base.converged
    for key in ("CL", "CY", "CDi", "CDi_nearfield", "CD_total"):
        assert getattr(result.totals, key) == getattr(base.totals, key)
    assert result.totals.CDp is None
    assert result.spanwise[0].Cd_profile is None
    for key in ("cp", "mu", "sigma", "mu_w", "velocity"):
        assert np.array_equal(getattr(result.details["panel_result"], key),
                              getattr(base.details["panel_result"], key))
    for key in ("Cl", "local_lift", "gamma", "Cd_i"):
        assert np.array_equal(getattr(result.spanwise[0], key), getattr(base.spanwise[0], key))
    np.testing.assert_array_equal(result.details["delta"], np.zeros(6))


def test_constant_couple_on_part_of_a_symmetric_wing():
    """At zero incidence the symmetric section has zero inviscid moment.

    Four of the six 1 m by 1 m strips get a couple of -0.03 q m^3.
    The two outer strips have no moment data. The reference area is
    8 m^2 and the reference chord is 1.5 m. The pitch increment is -0.01.
    """
    ac, cond, settings = _case()
    ac.S_ref, ac.c_ref = 8.0, 1.5
    ac.ref_point = np.array([0.7, 0.2, 0.4])
    cond.alpha = 0.0
    alpha = np.array([-0.2, 0.0, 0.2])
    missing = TabulatedAirfoil(alpha=alpha, Cl_data=5 * alpha, Cd_data=np.full(3, 0.1))
    polars = {"default": LinearAirfoil(a0=3.0, Cm0=-0.03, Cd0=0.1), 0: missing, 5: missing}
    base = make_solver("panel3d").solve(ac, cond, settings)
    with pytest.warns(RuntimeWarning, match="missing Cm"):
        result = _correct(ac, cond, settings, polars)
    _check_forces(result, base)
    assert result.totals.Cm - base.totals.Cm == pytest.approx(-0.01, rel=0, abs=1e-14)
    np.testing.assert_array_equal(result.details["moment_applied"], [False, True, True, True, True, False])
    np.testing.assert_allclose(result.details["delta_cm"], [0, -0.03, -0.03, -0.03, -0.03, 0],
                               rtol=0, atol=1e-14)
    assert any("missing Cm" in note for note in result.totals.trust.warnings)


@pytest.mark.parametrize("kutta, backend", [("morino", "numpy"), ("pressure", "numba")])
def test_couple_uses_inviscid_section_angle_and_removes_2d_moment(kutta, backend):
    ac, cond, settings = _case("2412")
    settings = replace(settings, panel_kutta=kutta, panel_backend=backend)
    angles = np.array([-0.4, 0.0, 0.4])
    polar = TabulatedAirfoil(alpha=angles, Cl_data=3 * angles, Cd_data=np.full(3, 0.1),
                             Cm_data=0.2 * angles - 0.04)
    base = make_solver("panel3d").solve(ac, cond, settings)
    result = _correct(ac, cond, settings, polar)
    _check_forces(result, base)
    # Solve the lift equation on the rectangular cut with an independent bracket.
    x = _target_x(settings.n_chord, "cosine")
    upper, lower = _close_trailing_edge(x, *_resample_section(airfoil("2412").coords, x))
    polygon = np.column_stack([np.r_[x[::-1], x[1:]], np.r_[upper[::-1], lower[1:]]])
    lift, (a, b, c, d) = _morino_section_solution(polygon)
    alpha = np.array([brentq(lambda t, target=cl: lift(t) - target, -0.3, 0.3, xtol=1e-15)
                      for cl in base.spanwise[0].Cl])
    inv = a + b * np.cos(alpha)**2 + c * np.cos(alpha) * np.sin(alpha) + d * np.sin(alpha)**2
    change = 0.2 * alpha - 0.04 - inv
    assert np.max(abs(inv)) > 0.01
    assert np.all(result.details["moment_applied"])
    np.testing.assert_allclose(result.details["alpha_eff"], alpha, rtol=0, atol=1e-13)
    np.testing.assert_allclose(result.spanwise[0].Cm_section, base.spanwise[0].Cm_section + change,
                               rtol=1e-12, atol=1e-14)
    assert result.totals.Cm == pytest.approx(base.totals.Cm + np.mean(change), rel=1e-12, abs=1e-14)
    assert result.totals.Cl == base.totals.Cl and result.totals.Cn == base.totals.Cn
    assert any("moment-only" in note.lower() for note in result.totals.trust.warnings)


@pytest.mark.parametrize("reason", ["polar gap", "outside polar table", "post-stall"])
def test_unusable_lookup_keeps_pressure_moment(reason):
    ac, cond, settings = _case()
    alpha = np.array([-0.3, 0.0, 0.3]) * (0.01 if reason == "outside polar table" else 1.0)
    cl = (-5 if reason == "post-stall" else 5) * alpha
    polar = TabulatedAirfoil(alpha=alpha, Cl_data=cl, Cd_data=np.zeros(3), Cm_data=-0.05,
                             gap_mask=np.full(2, reason == "polar gap"))
    base = make_solver("panel3d").solve(ac, cond, settings)
    with pytest.warns(RuntimeWarning, match=reason):
        result = _correct(ac, cond, settings, polar)
    _check_forces(result, base)
    assert not np.any(result.details["moment_applied"])
    assert result.totals.Cm == base.totals.Cm
    assert np.array_equal(result.spanwise[0].Cm_section, base.spanwise[0].Cm_section)
    assert all(reason in flag for flag in result.details["strip_flags"])


def test_sweep_and_pitch_rate_keep_inviscid_forces():
    ac, cond, settings = _case()
    conditions = [cond, replace(cond, alpha=-0.05, h=1.4, q=0.4)]
    base = make_solver("panel3d").solve(ac, conditions, settings)
    clean = _correct(ac, conditions, settings, LinearAirfoil(Cm0=0.0))
    changed = _correct(ac, conditions, settings, LinearAirfoil(a0=4.0, Cm0=0.02, Cd0=0.1))
    for flight, ref, first, second in zip(conditions, base, clean, changed, strict=True):
        _check_forces(second, ref)
        assert second.condition == flight
        assert np.all(first.details["moment_applied"])
        # Pitch rate q [rad/s] about the origin gives a vertical speed q * x [m/s].
        speed_sq = (flight.V_inf * np.cos(flight.alpha))**2 + (flight.V_inf * np.sin(flight.alpha)
                                                               + flight.q * 0.25)**2
        assert second.totals.Cm - first.totals.Cm == pytest.approx(0.02 * speed_sq / flight.V_inf**2,
                                                                  rel=1e-12, abs=1e-14)


def test_ground_source_uses_the_ground_section_without_changing_lift():
    class Source:
        supports_ground = True

        def polar(self, *, section, Re, alphas_deg, flap=None, height=None):
            assert height is not None and height > 0
            alpha = np.radians(alphas_deg)
            return TabulatedAirfoil(alpha=alpha, Cl_data=4 * alpha, Cd_data=np.zeros_like(alpha),
                                    Cm_data=-0.01)

    ac, cond, settings = _case()
    cond.h = 0.9
    base = make_solver("panel3d").solve(ac, cond, settings)
    free = _correct(ac, cond, settings, LinearAirfoil(Cm0=-0.01))
    ground = _correct(ac, cond, settings, Source())
    _check_forces(ground, base)
    assert np.all(ground.details["moment_applied"])
    assert np.max(abs(ground.details["alpha_eff"] - free.details["alpha_eff"])) > 1e-6
    np.testing.assert_allclose(ground.details["delta_cm"], -0.01 - ground.details["cm_section_inviscid"],
                               rtol=1e-12, atol=1e-14)


def test_couple_uses_the_reported_chord_at_a_planform_break():
    """The chord at mid-strip can differ from the mean of the two edge chords."""
    ac, cond, settings = _case()
    ac.surfaces[0].sections.insert(1, WingSection(0.5, 0.75, shape="0012"))
    ac.surfaces[0].sections.insert(2, WingSection(0.8, 0.8, shape="0012"))
    first = _correct(ac, cond, settings, LinearAirfoil(Cm0=0.0))
    second = _correct(ac, cond, settings, LinearAirfoil(Cm0=0.03))
    chord = first.spanwise[0].chord
    assert chord[4] == pytest.approx(0.75)
    # The couple has the cosine of the sweep of the mid-chord line of each strip. The
    # leading edge is straight and the strips are 1 m wide, so this line has the slope of
    # half the chord change between the strip edges [m/m].
    edge_chord = np.interp([0.0, 1.0, 2.0, 3.0], [0.0, 1.5, 2.4, 3.0], [1.0, 0.75, 0.8, 1.0])
    cos = 1.0 / np.hypot(1.0, 0.5 * np.diff(edge_chord))
    strip = np.abs(first.spanwise[0].y).astype(int)
    expected = 0.03 * np.dot(first.details["strip_area"] * cos[strip], chord) / (ac.S_ref * ac.c_ref)
    assert second.totals.Cm - first.totals.Cm == pytest.approx(expected, rel=1e-12, abs=1e-14)


def test_asymmetric_couple_follows_the_strip_axis():
    """A pure couple on one inclined half acts in pitch and yaw."""
    ac, cond, settings = _case()
    angle = np.radians(20.0)
    ac.surfaces[0].dihedral = angle
    settings.use_symmetry = False
    zero = LinearAirfoil(Cm0=0.0)
    right = LinearAirfoil(Cm0=0.04)
    first = _correct(ac, cond, settings, zero)
    second = _correct(ac, cond, settings, {"default": right, 0: zero, 1: zero, 2: zero})
    _check_forces(second, first)
    # The dihedral puts a part of the onset along the bound vortex; the couple has the
    # dynamic pressure of the onset in the section plane.
    ratio2 = 1.0 - (np.sin(cond.alpha) * np.sin(angle)) ** 2
    couple = 0.04 * ratio2 * np.sum(second.details["strip_area"][3:]) / ac.S_ref
    assert second.totals.Cm - first.totals.Cm == pytest.approx(couple * np.cos(angle) / ac.c_ref,
                                                              rel=1e-12, abs=1e-14)
    assert second.totals.Cn - first.totals.Cn == pytest.approx(-couple * np.sin(angle) / ac.b_ref,
                                                              rel=1e-12, abs=1e-14)


@pytest.mark.parametrize("reason", ["outside attached section curve", "reverse flow at trailing edge"])
def test_invalid_inviscid_reference_keeps_pressure_moment(monkeypatch, reason):
    from ventorum.solvers import panel3d
    from ventorum.viscous.alpha_correction import _PanelCoupling

    ac, cond, settings = _case()
    base = make_solver("panel3d").solve(ac, cond, settings)
    if reason.startswith("outside"):
        def outside(self, cl, start, slope):
            return start, slope, True

        monkeypatch.setattr(panel3d._FreeSectionCurve, "invert", outside)
    else:
        finish = _PanelCoupling.finish_result

        def reverse(self, result, *args):
            result.details["panel_result"].reverse_flow_strips = (0,)
            finish(self, result, *args)

        monkeypatch.setattr(_PanelCoupling, "finish_result", reverse)
    with pytest.warns(RuntimeWarning, match=reason):
        result = _correct(ac, cond, settings, LinearAirfoil(Cm0=-0.03))
    assert result.totals.Cm == base.totals.Cm
    assert not np.any(result.details["moment_applied"])
    assert all(flag == reason for flag in result.details["strip_flags"])


def test_panel_default_keeps_one_variable_bits():
    ac, cond, settings = _case("2412")
    polar = LinearAirfoil(a0=4.0, Cm0=-0.03, Cd0=0.015)
    default = solve_viscous(ac, cond, settings, polar, model="panel3d")
    explicit = solve_viscous(ac, cond, settings, polar, model="panel3d", decambering="one_variable")
    assert default.converged and explicit.converged
    assert np.any(default.details["delta"] != 0.0)
    assert "moment_applied" not in default.details
    for key in ("cp", "delta", "alpha_eff", "cl_polar", "cm_section_pressure", "cd_profile"):
        assert np.array_equal(default.details[key], explicit.details[key])
    for key in ("CL", "CDi", "CDp", "CY", "Cl", "Cm", "Cn"):
        assert getattr(default.totals, key) == getattr(explicit.totals, key)
    assert np.array_equal(default.spanwise[0].Cm_section, explicit.spanwise[0].Cm_section)


def test_moment_only_uses_panel_coupling_backends(monkeypatch):
    from ventorum import gpu

    ac, cond, settings = _case()
    for model in ("llt", "vlm"):
        with pytest.raises(ValueError, match="panel3d"):
            solve_viscous(ac, cond, settings, LinearAirfoil(), model=model, decambering="moment_only")
    monkeypatch.setattr(gpu, "available", lambda: False)
    with pytest.raises(ValueError, match="CPU.*GPU"):
        _correct(ac, cond, replace(settings, panel_backend="gpu"), LinearAirfoil())


def test_panel_default_matches_stored_values():
    """Check the original one-variable path with the closed-edge lift reference.

    The NumPy and Morino results include the common stream-function
    equation at the sharp edge of the fine cut. With this equation the
    lift agrees with a solve on the bisected polygon. Removing both
    edge equations fails that check in test_cambered_wing_section_references.
    The same-mesh Morino inversion and moment law stay the same.
    """
    ac, cond, settings = _case("2412")
    result = solve_viscous(ac, cond, settings, LinearAirfoil(a0=4.0, Cm0=-0.03, Cd0=0.015), model="panel3d")
    assert result.converged
    # The default far ratio of the 3D panel solver changed from 5 to 6 (the
    # accuracy rule of the far-field card), so the stored values are taken
    # again with the new default.
    totals = {"CL": 0.1790031306021641, "CDi": 0.001542740736156246, "CDp": 0.015,
              "CD_total": 0.016542740736156244, "Cm": -0.07275372025987391}
    for key, value in totals.items():
        assert getattr(result.totals, key) == pytest.approx(value, rel=1e-12, abs=1e-14)
    half = {
        "Cl": [0.16750133484104174, 0.1797115115655096, 0.18979654539994098],
        "Cm_section": [-0.025731431145466388, -0.028015346528858225, -0.029179157871787244],
        "delta": [0.06501675860970789, 0.0664840403827162, 0.0676953246310489],
    }
    strips = result.spanwise[0]
    for key, values in half.items():
        actual = result.details[key] if key == "delta" else getattr(strips, key)
        np.testing.assert_allclose(actual, values + values[::-1], rtol=1e-12, atol=1e-14)
