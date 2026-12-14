"""Check exact steady identities and stated cross-model limits on small meshes."""

from dataclasses import replace

import numpy as np
import pytest

import ventorum as vt
from consistency_cases import (
    CONFIGURATIONS, LATTICE_SOLVERS, STEADY_SOLVERS, aircraft, condition, settings, steady_states,
)
from consistency_cases import cpu_float64  # noqa: F401
from ventorum.aero.system import freestream_direction, lift_direction, side_direction


@pytest.mark.parametrize("solver,height", steady_states())
@pytest.mark.parametrize("configuration", CONFIGURATIONS)
@pytest.mark.parametrize("controls", ["none", "flap", "multiple"])
def test_symmetric_state_has_no_lateral_load(solver, configuration, controls, height):
    """Reflection invariance gives zero lateral coefficients to solve round-off."""
    ac = aircraft(configuration, controls, solver=solver)
    result = vt.analyze(ac, condition(height), settings(solver))
    assert result.converged
    assert np.isfinite([result.totals.CL, result.totals.CDi, result.totals.Cm]).all()
    # 1e-10 absolute permits accumulated float64 solve and force round-off.
    np.testing.assert_allclose(
        [result.totals.CY, result.totals.Cl, result.totals.Cn], 0.0, atol=1e-10, rtol=0.0,
    )


@pytest.mark.parametrize("solver,height", steady_states(heights=(None, 0.5, 2.0)))
@pytest.mark.parametrize("configuration", CONFIGURATIONS)
def test_mirror_controls_sideslip_and_bank(solver, configuration, height):
    """Reverse lateral controls, beta [rad], and bank [rad] under reflection."""
    ac = aircraft(configuration, "multiple", solver=solver, lateral=0.02)
    mirror = aircraft(configuration, "multiple", solver=solver, lateral=-0.02)
    cond = condition(height, beta=0.03, phi=0.02)
    left = vt.analyze(ac, cond, settings(solver)).totals
    right = vt.analyze(mirror, replace(cond, beta=-cond.beta, phi=-cond.phi), settings(solver)).totals
    # This is a geometry identity, not agreement between approximate models.
    for name, parity in (("CL", 1), ("CDi", 1), ("CY", -1), ("Cl", -1), ("Cm", 1), ("Cn", -1)):
        assert getattr(right, name) == pytest.approx(parity * getattr(left, name), abs=1e-10, rel=1e-9)


@pytest.mark.parametrize("solver", STEADY_SOLVERS)
@pytest.mark.parametrize("configuration", CONFIGURATIONS)
def test_moment_reference_transfer(solver, configuration):
    """Transfer moments with M_new = M_old - delta_r cross F in geometry axes."""
    ac = aircraft(configuration, "multiple", solver=solver, lateral=0.02)
    shifted = ac.clone()
    delta = np.array([0.11, 0.07, -0.03])  # Reference displacement [m].
    shifted.ref_point = ac.ref_point + delta
    cond = condition(beta=0.03)
    first_result = vt.analyze(ac, cond, settings(solver))
    first = first_result.totals
    second = vt.analyze(shifted, cond, settings(solver)).totals
    force = (
        first.CL * lift_direction(cond.alpha)
        + first.CY * side_direction(cond.alpha, cond.beta)
        + first.CDi * freestream_direction(cond.alpha, cond.beta)
    )
    # The force coefficients use wind axes. Moments use the AVL signs.
    # Drag for this transfer is the near-field force, not Trefftz drag.
    near_drag = first_result.totals.CDi_nearfield
    force += (near_drag - first.CDi) * freestream_direction(cond.alpha, cond.beta)
    lengths = np.array([ac.b_ref, ac.c_ref, ac.b_ref])
    signs = np.array([-1.0, 1.0, -1.0])
    expected = np.array([first.Cl, first.Cm, first.Cn]) - signs * np.cross(delta, force) / lengths
    np.testing.assert_allclose([second.Cl, second.Cm, second.Cn], expected, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("solver", LATTICE_SOLVERS)
@pytest.mark.parametrize("configuration", CONFIGURATIONS)
def test_far_ground_tends_to_free_air(solver, configuration):
    """A distant image has velocity of order span squared over height squared."""
    ac = aircraft(configuration, "multiple", solver=solver, lateral=0.01)
    free = vt.analyze(ac, condition(), settings(solver)).totals
    far = vt.analyze(ac, condition(1.0e4 * ac.b_ref), settings(solver)).totals
    # At h/b = 1e4, 1e-6 absolute is above the O(1e-8) image effect.
    for name in ("CL", "CDi", "CY", "Cl", "Cm", "Cn"):
        assert getattr(far, name) == pytest.approx(getattr(free, name), abs=1e-6, rel=0.0)


@pytest.mark.parametrize("solver,height", steady_states(LATTICE_SOLVERS, heights=(None, 0.5, 2.0)))
@pytest.mark.parametrize("configuration", CONFIGURATIONS)
def test_small_control_superposition(solver, configuration, height):
    """The first variation is additive; mixed terms are O(delta squared)."""
    base = aircraft(configuration, "multiple", solver=solver, deflection=0.0)
    step = 1.0e-4  # Small control deflection [rad].
    names = ["flap", "aileron"] if configuration == "C1" else ["flap", "elevator"]
    totals = []
    for active in ((), (names[0],), (names[1],), tuple(names)):
        ac = base.clone()
        for name in active:
            ac.set_deflection(name, step)
        totals.append(vt.analyze(ac, condition(height), settings(solver)).totals)
    for name in ("CL", "CDi", "CY", "Cl", "Cm", "Cn"):
        values = [getattr(item, name) for item in totals]
        # 1e-6 absolute allows O(delta^2) geometry and force cross terms.
        assert values[3] - values[0] == pytest.approx(
            values[1] + values[2] - 2.0 * values[0], abs=1e-6, rel=0.0,
        )


@pytest.mark.parametrize("solver,height", steady_states(LATTICE_SOLVERS, heights=(None, 0.5, 2.0)))
@pytest.mark.parametrize("configuration", CONFIGURATIONS)
def test_control_derivatives_against_independent_central_difference(solver, configuration, height):
    """Compare different central steps on all controls and all six coefficients."""
    ac = aircraft(configuration, "multiple", solver=solver)
    cond, st = condition(height), settings(solver)
    derivative = vt.control_derivatives(ac, cond, st, step_deg=0.02, hinge_alpha=False)
    step = np.radians(0.01)
    for control in ac.control_names():
        plus, minus = ac.clone(), ac.clone()
        original = next(c.deflection for s in ac.surfaces for c in s.controls if c.name == control)
        plus.set_deflection(control, original + step)
        minus.set_deflection(control, original - step)
        rp, rm = vt.analyze(plus, cond, st).totals, vt.analyze(minus, cond, st).totals
        for name, total_name in (("CL", "CL"), ("CD", "CDi"), ("CY", "CY"), ("Cl", "Cl"), ("Cm", "Cm"), ("Cn", "Cn")):
            fd = (getattr(rp, total_name) - getattr(rm, total_name)) / (2.0 * step)
            # O(step^2) central truncation plus finite-difference round-off.
            assert getattr(derivative.derivatives[control], name) == pytest.approx(fd, rel=1e-5, abs=1e-6)


@pytest.mark.parametrize("solver", ["linear", "nonlinear", "fourier", "panel3d"])
def test_cross_model_thin_rectangular_wing(solver):
    """Compare attached-flow lift, allowing the stated low-order model difference."""
    ac = aircraft("C1", solver=solver)
    cond = condition(alpha=0.03)
    reference = vt.analyze(ac, cond, settings("vlm", n_panels=12, n_chord=8)).totals
    result = vt.analyze(ac, cond, settings(solver, n_panels=12, n_chord=8)).totals
    # A 15% lift budget allows lifting-line discretisation and finite thickness
    # on this small mesh. It is a model check, not a round-off parity claim.
    assert result.CL == pytest.approx(reference.CL, rel=0.15)
    assert result.CDi > 0.0


@pytest.mark.parametrize("solver", STEADY_SOLVERS)
@pytest.mark.parametrize("control,coefficient,sign", [("flap", "CL", 1), ("aileron", "Cl", -1),
                                                       ("elevator", "Cm", -1), ("rudder", "Cn", 1)])
def test_control_force_and_moment_signs(solver, control, coefficient, sign):
    """Positive hinge rotation follows x aft, y right, z up and AVL moment signs."""
    ac = aircraft("C3", "multiple", solver=solver, deflection=0.0)
    ac.set_deflection(control, 0.02)
    result = vt.analyze(ac, condition(alpha=0.0), settings(solver)).totals
    assert sign * getattr(result, coefficient) > 1e-5


@pytest.mark.parametrize("configuration", CONFIGURATIONS)
def test_panel_far_ground_with_same_wake_direction(configuration):
    """At alpha = beta = 0 the free-air and ground panel wakes have the same direction."""
    ac = aircraft(configuration, "multiple", solver="panel3d", lateral=0.01)
    free = vt.analyze(ac, condition(alpha=0.0), settings("panel3d")).totals
    far = vt.analyze(ac, condition(1e4 * ac.b_ref, alpha=0.0), settings("panel3d")).totals
    # Same 1e-6 image-effect budget as the lattice test. Nonzero-alpha panel
    # comparisons use different prescribed wakes and are kept outside this suite.
    for name in ("CL", "CDi", "CY", "Cl", "Cm", "Cn"):
        assert getattr(far, name) == pytest.approx(getattr(free, name), abs=1e-6, rel=0.0)
