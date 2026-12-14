"""Prandtl-Glauert scaling of the one-row vortex-lattice moments."""

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.geometry.controls import flap_effectiveness, hinge_moment_derivatives


def _wing(flap=False):
    """Put the reference point on the quarter chord of a rectangular wing."""
    controls = []
    if flap:
        controls.append(vt.ControlSurface("flap", 0.0, 1.0, hinge_x_c=0.75, deflection=np.radians(10.0)))
    wing = vt.LiftingSurface(name="Wing", semi_span=5.0, controls=controls,
                             sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)])
    return vt.Aircraft(surfaces=[wing], ref_point=np.array([0.25, 0.0, 0.0]))


def _settings(n_chord=1, n_panels=10):
    return vt.SolverSettings(solver_type="vlm", n_panels=n_panels, n_chord=n_chord)


def test_pitch_damping_section_pressure():
    """Scale the thin-airfoil moment at the local three-quarter-chord speed [m/s]."""
    flow = vt.FlightCondition(V_inf=98.7, alpha=np.radians(5.0), mach=0.29, q=0.7)
    result = vt.analyze(_wing(), flow, _settings())
    u34 = np.hypot(flow.V_inf * np.cos(flow.alpha), flow.V_inf * np.sin(flow.alpha) + 0.5 * flow.q)
    expected = -np.pi * flow.q / (8 * u34 * np.sqrt(1 - flow.mach**2))
    np.testing.assert_allclose(result.details["loads"].spanwise[0].Cm_section, expected, rtol=1e-12, atol=1e-14)


def test_hinge_section_pressure():
    """Use the compressible lift slope to recover the angle, then scale both hinge terms."""
    flow = vt.FlightCondition(V_inf=98.7, alpha=np.radians(5.0), mach=0.29)
    result = vt.analyze(_wing(flap=True), flow, _settings())
    lat = result.details["lattice"]
    beta = np.sqrt(1 - flow.mach**2)
    delta = np.radians(10.0)
    ch_a, ch_d = hinge_moment_derivatives(0.75)
    cl = result.details["loads"].spanwise[0].Cl
    alpha_fp = cl * beta / lat.a0 - flap_effectiveness(0.75) * delta
    expected = np.average(ch_a * alpha_fp + ch_d * delta, weights=lat.width) / beta
    for moment in vt.hinge_moments(result):
        assert moment.Ch == pytest.approx(expected, rel=1e-12, abs=1e-14)


@pytest.mark.slow
def test_mach_response_against_chordwise_loads():
    """Compare the changes from Mach zero on the same finite wing."""
    plain, flap = _wing(), _wing(flap=True)
    table = []
    for mach, speed in ((0.0, 50.0), (0.29, 98.7), (0.50, 170.1), (0.60, 204.2)):
        flow = vt.FlightCondition(V_inf=speed, alpha=np.radians(5.0), mach=mach)
        pitch = [vt.rate_derivatives(plain, flow, _settings(n, 30)).derivatives["Cm_q"] for n in (1, 16)]
        hinge = [vt.hinge_moments(vt.analyze(flap, flow, _settings(n, 30)))[0].Ch for n in (1, 32)]
        table.append(pitch + hinge)
    # Finite-span effects change the gain from the two-dimensional pressure rule.
    gain = np.array(table) / table[0]
    assert np.all(np.diff(gain, axis=0) > 0)
    np.testing.assert_allclose(gain[:, 0], gain[:, 1], rtol=0.02)
    np.testing.assert_allclose(gain[:, 2], gain[:, 3], rtol=0.035)


def test_pitch_damping_mach_and_rate_gradients():
    """The moment at a nonzero pitch rate depends on both Mach and the rate."""
    flow = vt.FlightCondition(V_inf=98.7, alpha=np.radians(5.0), mach=0.29, q=0.7)
    report = vt.check_gradients(_wing(), flow, _settings(), outputs=("Cm",), wrt=("mach", "q"))
    assert report["pass"], report["reasons"]
    for key in ("Cm:mach", "Cm:q"):
        assert report["details"][key]["mode"] == "relative"


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["warp", "torch"])
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_gpu_one_row_moments(backend, precision):
    """Check the pitch-rate kernel and the hinge loads of a GPU solution."""
    if not gpu.available() or (backend == "warp" and not gpu.warp_available()):
        pytest.skip("Requested GPU backend unavailable")
    old = gpu.get_device(), gpu._precision, gpu.get_kernel_backend()
    try:
        flow = vt.FlightCondition(V_inf=98.7, alpha=np.radians(5.0), mach=0.29, q=0.7)
        plain, flap = _wing(), _wing(flap=True)
        gpu.set_kernel_backend(backend)
        gpu.set_precision(precision)
        gpu.set_device("cpu")
        ref = vt.analyze(plain, flow, _settings())
        ref_flap = vt.analyze(flap, flow, _settings())
        gpu.set_device("gpu")
        actual = vt.analyze(plain, flow, _settings())
        actual_flap = vt.analyze(flap, flow, _settings())
        assert actual.details["device"] == actual_flap.details["device"] == "gpu"
        tol = 1e-12 if precision == "float64" else 1e-5
        assert actual.totals.Cm == pytest.approx(ref.totals.Cm, rel=tol, abs=1e-14)
        np.testing.assert_allclose([h.Ch for h in vt.hinge_moments(actual_flap)],
                                   [h.Ch for h in vt.hinge_moments(ref_flap)], rtol=tol, atol=1e-14)
    finally:
        gpu.set_device(old[0])
        gpu.set_precision(old[1])
        gpu.set_kernel_backend(old[2])
