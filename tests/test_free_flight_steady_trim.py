# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Steady trim imbalance of free flight.

The steady imbalance is the trim input of free flight. It must be the
steady load of the state that the march flies: with the control values of
``controls`` at t = 0 (absolute deflections), not the geometry deflection.
Its force must also equal the steady aerodynamic force plus the weight.
"""

from __future__ import annotations

import math
import runpy
from pathlib import Path

import numpy as np

import ventorum as vt
from ventorum.aero.system import freestream_direction, lift_direction, side_direction

_SETT = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=8, chord_spacing="uniform")
_INERTIA = np.diag([16.0, 24.0, 36.0])
_COND = vt.FlightCondition(V_inf=20.0, rho=1.225, alpha=math.radians(4.0))


def _wing_tail(deflection: float = 0.0) -> vt.Aircraft:
    wing = vt.LiftingSurface(
        name="wing", semi_span=3.0,
        sections=[vt.WingSection(y_frac=0.0, chord=1.0), vt.WingSection(y_frac=1.0, chord=1.0)],
    )
    elevator = vt.ControlSurface(name="elevator", eta_start=0.0, eta_end=1.0, hinge_x_c=0.5, deflection=deflection)
    tail = vt.LiftingSurface(
        name="tail", semi_span=1.0, position=np.array([1.8, 0.0, 0.0]),
        sections=[vt.WingSection(y_frac=0.0, chord=0.5), vt.WingSection(y_frac=1.0, chord=0.5)],
        controls=[elevator],
    )
    ac = vt.Aircraft(name="wing_tail", surfaces=[wing, tail], ref_point=np.array([-0.15, 0.0, 0.0]))
    ac.compute_reference_values()
    return ac


def test_steady_imbalance_uses_the_control_values_at_t0():
    """controls = 0 on a -3 deg elevator gives the steady imbalance of the 0 deg state, with a note."""
    run = vt.free_flight(
        _wing_tail(math.radians(-3.0)), _COND, _SETT, mass=80.0, inertia=_INERTIA, dofs=(), n_steps=1,
        controls={"elevator": lambda t: 0.0},
    )
    ref = vt.free_flight(_wing_tail(0.0), _COND, _SETT, mass=80.0, inertia=_INERTIA, dofs=(), n_steps=1)
    np.testing.assert_allclose(run.steady_moment_imbalance_body, ref.steady_moment_imbalance_body, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(run.steady_force_imbalance_body, ref.steady_force_imbalance_body, rtol=1e-9, atol=1e-9)
    assert any("control values of controls at t = 0" in note for note in run.notes)
    assert not any("control values of controls at t = 0" in note for note in ref.notes)


def test_steady_imbalance_without_controls_uses_the_geometry_deflection():
    """Without controls the steady imbalance is that of the geometry deflection, without a note."""
    defl = vt.free_flight(_wing_tail(math.radians(-3.0)), _COND, _SETT, mass=80.0, inertia=_INERTIA, dofs=(), n_steps=1)
    flat = vt.free_flight(_wing_tail(0.0), _COND, _SETT, mass=80.0, inertia=_INERTIA, dofs=(), n_steps=1)
    assert abs(defl.steady_moment_imbalance_body[1] - flat.steady_moment_imbalance_body[1]) > 1.0
    assert not any("control values of controls at t = 0" in note for note in defl.notes)


def test_steady_force_imbalance_is_aerodynamic_force_plus_weight():
    """At alpha 4 deg the body-axes steady force is qS (CD d0 + CY S0 + CL L0) - m g e_z."""
    mass, g = 80.0, 9.80665
    res = vt.free_flight(_wing_tail(), _COND, _SETT, mass=mass, inertia=_INERTIA, dofs=(), n_steps=1, gravity=g)
    tot = res.base.totals
    a, b = _COND.alpha, _COND.beta
    qS = 0.5 * _COND.rho * _COND.V_inf**2 * float(res.S_ref)
    aero = qS * (
        float(tot.CDi) * freestream_direction(a, b)
        + float(tot.CY) * side_direction(a, b)
        + float(tot.CL) * lift_direction(a)
    )
    expected = aero - mass * g * lift_direction(a)
    np.testing.assert_allclose(res.steady_force_imbalance_body, expected, rtol=1e-12, atol=1e-9)


def test_steady_trim_excludes_the_moment_of_profile_drag():
    """Profile drag must not turn a flat wing about its centre of gravity."""
    ac = _wing_tail()
    ac.ref_point = np.array([0.25, 0.0, -0.4])
    cond = vt.FlightCondition(V_inf=20.0, alpha=0.0)
    for surf in ac.surfaces:
        for section in surf.sections:
            section.airfoil = vt.LinearAirfoil(Cd0=0.015)
    args = dict(mass=80.0, inertia=_INERTIA, cg=np.array([0.25, 0.0, 0.0]), n_steps=2)
    probe = vt.free_flight(ac, cond, _SETT, dofs=(), **args)
    assert probe.base.totals.CDp > 0
    assert abs(probe.base.totals.Cm) > 0.001
    np.testing.assert_allclose(probe.steady_moment_imbalance_body, 0, atol=1e-12)
    np.testing.assert_allclose(probe.steady_force_imbalance_body[:2], 0, atol=1e-12)
    thrust = (-probe.steady_force_imbalance_body, -probe.steady_moment_imbalance_body)
    trimmed = vt.free_flight(ac, cond, _SETT, dofs=("pitch",), thrust=lambda t: thrust, **args)
    np.testing.assert_allclose(trimmed.pitch, 0, atol=1e-14)


def test_steady_trim_retains_section_moments_with_controls_at_start():
    """The steady moment [N m] keeps the free section couple when profile drag changes."""
    ac = _wing_tail()
    ac.ref_point = np.array([0.0, 0.2, 0.35])
    args = dict(mass=80.0, inertia=_INERTIA, dofs=(), n_steps=1, controls={"elevator": lambda t: 0.02})
    moments = []
    for drag in (0.0, 0.01):
        for section in ac.surfaces[1].sections:
            section.airfoil = vt.LinearAirfoil(Cd0=drag, Cm0=-0.03)
        result = vt.free_flight(ac, _COND, _SETT, **args)
        moments.append(result.steady_moment_imbalance_body)
    np.testing.assert_allclose(moments[1], moments[0], rtol=1e-12, atol=1e-12)


def test_free_flight_guide_uses_the_example_angle_and_start_load():
    """Check the lift coefficients in the guide against the example at its own incidence."""
    root = Path(__file__).resolve().parents[1]
    ex = runpy.run_path(str(root / "examples/15_free_flight.py"))
    guide = (root / "docs/user/how_to_free_flight.md").read_text(encoding="utf-8")
    assert ":::{include} ../_measured.inc" in guide
    assert ":start-after: <!-- start-load:start -->" in guide
    guide = (root / "docs/_measured.inc").read_text(encoding="utf-8")
    guide = guide.split("<!-- start-load:start -->")[1].split("<!-- start-load:end -->")[0]
    cond = vt.FlightCondition(V_inf=ex["V_INF"], rho=1.225, alpha=ex["ALPHA"])
    result = vt.free_flight(ex["_build_aircraft"](), cond, _SETT, mass=ex["MASS"], inertia=ex["INERTIA"],
                            dofs=(), n_steps=1)
    assert f"alpha = {math.degrees(cond.alpha):g} deg with 8 chordwise panels" in guide
    assert f"CL is {result.CL[0]:.3f} at t = 0 and the steady CL is {result.base.totals.CL:.3f}" in guide


def test_steady_moment_about_the_cg_does_not_depend_on_the_reference_with_profile_drag():
    """At nonzero incidence, profile drag must not change the steady moment [N m] about the CG.

    Regression: the profile-drag moment was removed only for a reference
    above or below z = 0 m. At z = 0 m the moment about the centre of
    gravity changed with Cd0 and with the x of the reference.
    """
    cond = vt.FlightCondition(V_inf=20.0, alpha=math.radians(4.0))
    cg = np.array([0.25, 0.0, 0.0])
    args = dict(mass=80.0, inertia=_INERTIA, cg=cg, dofs=(), n_steps=1)

    def moment(rp, cd0):
        ac = _wing_tail()
        ac.ref_point = np.array(rp, dtype=float)
        for surf in ac.surfaces:
            for section in surf.sections:
                section.airfoil = vt.LinearAirfoil(Cd0=cd0)
        return vt.free_flight(ac, cond, _SETT, **args).steady_moment_imbalance_body[1]

    for rp in ([0.25, 0.0, 0.0], [-0.5, 0.0, 0.0], [0.25, 0.0, 0.4]):
        np.testing.assert_allclose(moment(rp, 0.01), moment(rp, 0.0), rtol=1e-12, atol=1e-9)


def test_impulsive_trim_moment_is_independent_of_the_aircraft_reference():
    """Moving the moment reference [m] must keep the moment [N m] about the fixed CG."""
    cg = np.array([0.25, 0.0, 0.0])

    def moments(ac, rp):
        ac.ref_point = np.array(rp)
        return [
            vt.free_flight(ac, _COND, _SETT, mass=80.0, inertia=_INERTIA, cg=cg, dofs=(),
                           n_steps=1, initial_wake="impulsive", profile_drag=enabled).steady_moment_imbalance_body
            for enabled in (False, True)
        ]

    for cd0 in (0.0, 0.01):
        ac = _wing_tail()
        for surf in ac.surfaces:
            for section in surf.sections:
                section.airfoil = vt.LinearAirfoil(Cd0=cd0)
        reference = moments(ac, cg)
        if cd0 == 0.0:
            np.testing.assert_allclose(reference[1], reference[0], rtol=0, atol=1e-10)
        for rp in ([-0.5, 0.0, 0.0], [0.25, 0.0, 0.4]):
            np.testing.assert_allclose(moments(ac, rp), reference, rtol=0, atol=1e-10)
