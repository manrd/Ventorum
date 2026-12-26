# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""The trust score reads how far the near field of a vortex lattice is from its circulation.

The near-field force of a right lattice is close to the Kutta-Joukowski force
of its circulation at the onset velocity. The known exceptions are the tip and
side-edge loads of a low aspect ratio and the ground images. A lattice can fail
where the legs of two parts come close: the near-field force is then far off,
although the circulation can still be right.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero.loads import near_field_shares
from ventorum.core import trust

RAD = math.pi / 180.0
W = vt.WingSection


@pytest.fixture(autouse=True)
def _cpu():
    before = gpu.get_device()
    gpu.set_device("cpu")
    yield
    gpu.set_device(before)


def _thin_tail(spacing="cosine"):
    """Return a cambered fin and a tailplane with anhedral. Cosine strips are a few millimetres wide at the joint."""
    c, bf, xt, ct = 1.074, 1.535, 0.419 * 1.535, 1.074 * 0.9
    fin = vt.LiftingSurface("fin", semi_span=bf, is_symmetric=False, dihedral=0.5 * math.pi, n_panels=18, spacing=spacing,
                            sections=[W(0.0, c, x_le=0.0, shape="2412"), W(1.0, ct, x_le=xt, shape="2412")])
    tail = vt.LiftingSurface("tail", semi_span=0.86, position=np.array([xt, 0.0, bf]), dihedral=-0.173, n_panels=19, spacing=spacing,
                             sections=[W(0.0, ct, x_le=0.0, shape="2412"), W(1.0, 0.736 * ct, x_le=0.449, shape="2412")])
    return vt.Aircraft(surfaces=[fin, tail], S_ref=2.0, b_ref=2.0, c_ref=1.0)


THIN_TAIL_CONDITION = vt.FlightCondition(V_inf=1.0, alpha=0.02, beta=-0.008)


def _solve(aircraft, condition, n_chord, n_panels=12):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return vt.analyze(aircraft, condition, vt.SolverSettings(solver_type="vlm", n_chord=n_chord, n_panels=n_panels))


@pytest.mark.parametrize("wing, legs, AR, h_over_c, rated", [
    (0.15, 0.05, 8.0, None, False), (0.16, 0.0, 8.0, None, True), (0.0, 0.06, 8.0, None, True),
    (0.16, 0.0, 8.0, 0.9, False), (1.1, 0.0, 8.0, 0.1, True), (0.0, 0.06, 8.0, 0.14, False), (0.0, 0.06, 8.0, 0.15, True),
    (0.9, 0.2, 1.5, None, False), (1.1, 0.0, 1.5, None, True), (0.0, 0.3, 1.5, None, True)])
def test_the_limits_of_the_near_field(wing, legs, AR, h_over_c, rated):
    """A low aspect ratio and a small ground clearance have real differences, so their limits are higher."""
    penalty, notes, advice = trust._near_field_outcome((wing, legs), AR, h_over_c)
    if not rated:
        assert penalty == 0.0 and not notes and not advice
        return
    assert penalty == pytest.approx(1.0 - trust.error_score(max(wing, legs)))
    assert len(notes) == 1 and advice and "force of the circulation" in notes[0]


def test_a_thin_strip_tail_is_rated_by_its_near_field():
    """The side force of the near field is a quarter of the right one. Before, the result was rated HIGH."""
    bad = _solve(_thin_tail(), THIN_TAIL_CONDITION, n_chord=12)
    good = _solve(_thin_tail("auto"), THIN_TAIL_CONDITION, n_chord=12)
    assert bad.totals.CY == pytest.approx(0.25 * good.totals.CY, rel=0.1)
    wing, legs = near_field_shares(bad.details["lattice"], bad.condition, bad.details["loads"])
    assert wing > 0.3 and legs == 0.0
    assert bad.totals.trust.rating == "UNRELIABLE" and bad.totals.trust.factors["near_field"] > 0.7
    assert any(note.startswith("The near-field force differs") for note in bad.totals.trust.warnings)
    assert good.totals.trust.rating == "HIGH" and "near_field" not in good.totals.trust.factors


@pytest.mark.parametrize("case", ["swept with body rates", "low aspect ratio in ground effect", "deflected controls"])
def test_a_right_near_field_has_no_penalty(case):
    """Body rates enter the circulation force. The loads of a low wing in ground effect are real."""
    if case == "swept with body rates":
        wing = vt.LiftingSurface("wing", semi_span=4.31, sweep_le=45.0 * RAD, sections=[W(0.0, 1.0), W(1.0, 0.58)])
        condition, n_chord = vt.FlightCondition(V_inf=30.0, alpha=-1.5 * RAD, p=-0.95, q=0.44, r=-0.38), 3
    elif case == "low aspect ratio in ground effect":
        wing = vt.LiftingSurface("wing", semi_span=0.5, sections=[W(0.0, 1.0, shape="4412"), W(1.0, 1.0, shape="4412")])
        condition, n_chord = vt.FlightCondition(V_inf=30.0, alpha=2.0 * RAD, h=0.2), 8
    else:
        controls = [vt.ControlSurface("flap", 0.05, 0.5, 0.75, deflection=20.0 * RAD),
                    vt.ControlSurface("aileron", 0.5, 0.95, 0.75, deflection=-10.0 * RAD)]
        wing = vt.LiftingSurface("wing", semi_span=4.0, sections=[W(0.0, 1.0, shape="2412"), W(1.0, 1.0, shape="2412")], controls=controls)
        condition, n_chord = vt.FlightCondition(V_inf=30.0, alpha=4.0 * RAD), 6
    result = _solve(vt.Aircraft(surfaces=[wing]), condition, n_chord, n_panels=14)
    assert "near_field" not in result.totals.trust.factors


def test_the_march_the_harmonic_solver_and_the_coupling_carry_the_rating():
    from ventorum.viscous.alpha_correction import solve_viscous

    angle = np.radians(np.linspace(-14.0, 18.0, 33))
    polar = vt.TabulatedAirfoil(alpha=angle, Cl_data=2.0 * np.pi * angle, Cd_data=0.008 + 0.0 * angle)
    settings = vt.SolverSettings(solver_type="vlm", n_chord=12, n_panels=12)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        march = vt.unsteady.time_response(_thin_tail(), THIN_TAIL_CONDITION, settings, n_steps=2)
        harmonic = vt.dynamic_derivatives(_thin_tail(), THIN_TAIL_CONDITION, settings, k=(0.2,))
        coupled = solve_viscous(_thin_tail(), THIN_TAIL_CONDITION, settings, polar, model="vlm")
    for score in (march.trust, harmonic.trust, coupled.totals.trust):
        assert score.factors.get("near_field", 0.0) > 0.5, score


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["warp", "torch"])
def test_the_gpu_reads_the_near_field_of_the_cpu(backend):
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    before = gpu.get_device(), gpu._precision, gpu._kernels
    condition = vt.FlightCondition(V_inf=30.0, alpha=4.0 * RAD, beta=6.0 * RAD, h=0.6, p=0.3)
    controls = [vt.ControlSurface("flap", 0.05, 0.5, 0.65, deflection=8.0 * RAD), vt.ControlSurface("aileron", 0.5, 0.95, 0.75)]
    wing = vt.LiftingSurface("wing", semi_span=4.0, sections=[W(0.0, 1.0, shape="2412"), W(1.0, 1.0, shape="2412")], controls=controls)
    cpu = _solve(vt.Aircraft(surfaces=[wing]), condition, 6, n_panels=20)
    try:
        gpu.set_kernel_backend(backend)
        gpu.set_device("gpu")
        gpu.set_precision("float64")
        other = _solve(vt.Aircraft(surfaces=[wing]), condition, 6, n_panels=20)
    finally:
        gpu.set_device(before[0])
        gpu._precision, gpu._kernels = before[1], before[2]
    assert other.details["device"] == "gpu"
    for name in ("circulation_force", "mixed_edge_force"):
        np.testing.assert_allclose(other.details["loads"].extras[name], cpu.details["loads"].extras[name], rtol=1e-10, atol=1e-9, err_msg=name)
    assert other.totals.trust.rating == cpu.totals.trust.rating
