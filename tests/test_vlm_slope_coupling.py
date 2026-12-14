"""Check the section lift slope in the viscous and unsteady solvers."""

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero.section_slope import lattice_rows
from ventorum.aero.system import freestream_direction, make_ground_plane
from ventorum.aero.vortex_ring import ring_normal_influence
from ventorum.core.errors import ValidityError
from ventorum.geometry import lattice as lattice_mod
from ventorum.geometry.lattice import build_lattice
from ventorum.solvers.vlm_settings import VLMSettings
from ventorum.unsteady.harmonic import _solve_harmonic_rings
from ventorum.unsteady.rings import _solve_steady_rings, build_ring_lattice
from ventorum.unsteady.timedomain import _solve_time_rings
from ventorum.viscous.alpha_correction import solve_viscous


def _case(delta=0.0, ratio=1.2, h=None):
    """Set the flap angle [rad], slope ratio [-] and ground height [m]."""
    polar = vt.LinearAirfoil(a0=ratio * 2 * np.pi)
    wing = vt.LiftingSurface(
        semi_span=4.0,
        sections=[vt.WingSection(y, 1.0, airfoil=polar) for y in (0.0, 1.0)],
        controls=[vt.ControlSurface("flap", 0.0, 1.0, 0.75, delta)],
    )
    ac = vt.Aircraft(surfaces=[wing], ref_point=np.array([0.25, 0.0, 0.0]))
    ac.compute_reference_values()
    st = VLMSettings(solver_type="vlm", fixed_control_points=True, n_chord=4, n_panels=5, use_symmetry=False)
    cond = vt.FlightCondition(V_inf=30.0, alpha=0.04, h=h)
    return ac, st, cond


def _ring_inputs(ac, st, cond):
    """Build the input geometry with no trailing edge extension."""
    lat = build_lattice(ac, st, n_chord=st.n_chord)
    ground = None if cond.h is None else make_ground_plane(
        lat, cond.h, cond.alpha, cond.beta, ref_point=ac.ref_point, height_ref="ref",
    )
    args = dict(S_ref=ac.S_ref, b_ref=ac.b_ref, c_ref=ac.c_ref, ref_point=ac.ref_point,
                te_extension_fraction=0.0, ground=ground)
    return lat, args


@pytest.fixture(params=["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def device(request):
    """Run the same checks in double precision on both devices."""
    if request.param == "gpu" and not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    old_device, old_precision = gpu.get_device(), gpu._precision
    try:
        gpu.set_device(request.param)
        gpu.set_precision("float64")
        yield request.param
    finally:
        gpu.set_device(old_device)
        gpu.set_precision(old_precision)


def test_viscous_feedback_uses_raw_fixed_mesh():
    """A thin target polar must recover the raw solution on fixed points."""
    ac, st, cond = _case()
    coupled = solve_viscous(ac, cond, st, vt.LinearAirfoil(a0=2 * np.pi), tol=1e-12)
    ref = vt.analyze(_case(ratio=1.0)[0], cond, st)
    assert coupled.converged
    np.testing.assert_array_equal(coupled.details["lattice"].cp, ref.details["lattice"].cp)
    np.testing.assert_allclose(coupled.details["lift_slope_section"], 2 * np.pi, rtol=1e-12)
    np.testing.assert_allclose(coupled.details["delta"], 0.0, atol=1e-14)
    np.testing.assert_allclose(coupled.details["gamma"], ref.details["gamma"], rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("h", [None, 0.45])
def test_ring_circulation_matches_horseshoes(monkeypatch, h):
    """Only the last ring of a strip carries its total circulation [m^2/s]."""
    monkeypatch.setattr(lattice_mod, "CORE_RADIUS_FRACTION", 0.0)
    ac, st, cond = _case(0.12, h=h)
    lat, args = _ring_inputs(ac, st, cond)
    ref = vt.analyze(ac, cond, st).details["gamma"]
    _, gamma = _solve_steady_rings(lat, cond, ground=args["ground"], te_extension_fraction=0.0)
    assert np.max(np.abs(gamma - ref)) <= 1e-12 * np.max(np.abs(ref))


@pytest.mark.parametrize("h", [None, 0.45])
def test_harmonic_flap_limit_matches_steady_derivative(monkeypatch, device, h):
    """Differentiate the calibration at a loaded and deflected mean state."""
    monkeypatch.setattr(lattice_mod, "CORE_RADIUS_FRACTION", 1.0e-4)
    delta = 0.10
    ac, st, cond = _case(delta, h=h)
    lat, args = _ring_inputs(ac, st, cond)
    # Match the control derivative step in test_unsteady_flap_mode. A
    # small core amplifies round-off in the velocity on a turning leg.
    # Use the same turn in both solves and cancel the leading truncation
    # term of the independent steady difference with a second step.
    step = np.radians(0.01)
    plus = vt.analyze(_case(delta + step)[0], cond, st).totals
    minus = vt.analyze(_case(delta - step)[0], cond, st).totals
    outer_plus = vt.analyze(_case(delta + 2 * step)[0], cond, st).totals
    outer_minus = vt.analyze(_case(delta - 2 * step)[0], cond, st).totals
    result = _solve_harmonic_rings(lat, cond, [0.0, 0.1], controls=("flap",), fd_step_delta=step, **args)
    assert result.device == device
    for name in ("CL", "Cm"):
        inner = (getattr(plus, name) - getattr(minus, name)) / (2 * step)
        outer = (getattr(outer_plus, name) - getattr(outer_minus, name)) / (4 * step)
        expected = (4 * inner - outer) / 3
        actual = getattr(result.controls["flap"], name)
        assert actual[0] == pytest.approx(expected, abs=1e-7, rel=1e-7)
        assert np.isfinite(actual[1])


def test_public_responses_keep_the_fixed_lattice():
    """Both public solvers must keep the selected points and steady circulation."""
    ac, st, cond = _case(0.1)
    ref = vt.analyze(ac, cond, st)
    march = vt.time_response(ac, cond, st, n_steps=2)
    harmonic = vt.dynamic_derivatives(ac, cond, st, controls=("flap",))
    for result in (march, harmonic):
        lat = result.base.details["lattice"]
        assert lat.fixed_control_points
        np.testing.assert_array_equal(lat.cp, ref.details["lattice"].cp)
        np.testing.assert_allclose(result.base.details["gamma"], ref.details["gamma"], rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("h,moving", [(None, True), (0.45, True), (None, False)])
def test_time_march_follows_the_current_strip(device, h, moving):
    """Rebuild the last step from the final flap geometry and actual wake."""
    ac, st, cond = _case(h=h)
    lat, args = _ring_inputs(ac, st, cond)
    delta = 0.125
    command = [0.0, 0.0, 0.0, delta / 2, delta, delta, delta] if moving else [delta] * 3
    result = _solve_time_rings(
        lat, cond, controls={"flap": command}, n_steps=len(command) - 1, rc=0.0,
        initial_wake="steady", initial_wake_length=1.0, **args,
    )
    assert result.device == device
    # The commanded rate vanishes over the last samples.
    turned = build_lattice(_case(delta)[0], st, n_chord=st.n_chord)
    rings = build_ring_lattice(turned, te_extension_fraction=0.0)
    ground = args["ground"]

    def influence(points, nodes=None, counts=None):
        def block(p, n):
            return ring_normal_influence(turned.cp, turned.normal_bc, p, 0.0, side_nodes=n, side_counts=counts)

        matrix = block(points, nodes)
        if ground is not None:
            matrix -= block(ground.reflect_points(points), None if nodes is None else ground.reflect_points(nodes))
        return matrix

    bound = influence(rings.corners, rings.side_nodes, rings.side_counts)
    wake = influence(result.wake_corners.reshape(-1, 4, 3))
    bound[np.arange(lat.n_panels), rings.te_indices[lat.panel_strip]] += lattice_rows(turned).ravel()
    rhs = -cond.V_inf * (turned.normal_bc @ freestream_direction(cond.alpha, cond.beta))
    gamma = np.linalg.solve(bound, rhs - wake @ result.gamma_wake.ravel())
    assert np.max(np.abs(result.gamma_bound - gamma)) <= 1e-12 * np.max(np.abs(gamma))


def test_ring_ground_pole():
    """Reject a post-pole solution even at zero load."""
    ac, st, cond = _case(ratio=1.8, h=0.05)
    st.n_chord = 16
    cond.alpha = 0.0
    lat, args = _ring_inputs(ac, st, cond)
    with pytest.raises(ValidityError, match="singular"):
        _solve_steady_rings(lat, cond, ground=args["ground"], te_extension_fraction=0.0)
