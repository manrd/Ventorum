"""Check section lift in the planform and nonlinear adjoints."""

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.solvers.vlm_settings import VLMSettings


@pytest.fixture
def condition():
    """Use the float64 gradient check and restore the device and precision."""
    device, precision = gpu.get_device(), gpu._precision
    try:
        gpu.set_precision("float64")
        yield vt.FlightCondition(V_inf=50.0, alpha=np.radians(5.0))
    finally:
        gpu.set_precision(precision)
        gpu.set_device(device)


def _cambered_wing(shape, slopes, alpha_l0, station):
    sections = [
        vt.WingSection(y_frac=eta, chord=chord, shape=shape,
                       airfoil=vt.LinearAirfoil(a0=a0, alpha_L0=np.radians(alpha_l0)))
        for eta, chord, a0 in zip((0.0, station, 1.0), (1.5, 1.2, 0.8), slopes)
    ]
    return vt.LiftingSurface(name="Wing", semi_span=5.0, sections=sections)


def test_moving_camber_point(condition):
    """Move the middle section and compare both derivatives with central differences."""
    settings = VLMSettings(solver_type="vlm", n_panels=12, n_chord=4)

    def wing(station):
        return _cambered_wing("NACA 6412", (4.5, 6.3, 8.0), -6.23, station)

    x, h = 0.53, 1e-5
    grad = vt.gradients(wing(x), condition, settings, wrt=("planform",), outputs=("CL", "Cm"))
    plus = vt.analyze(wing(x + h), condition, settings).totals
    minus = vt.analyze(wing(x - h), condition, settings).totals
    for key in ("CL", "Cm"):
        actual = grad.jacobian[key]["planform"]["Wing"]["sections"][1]["y_frac"]
        expected = (getattr(plus, key) - getattr(minus, key)) / (2 * h)
        assert actual == pytest.approx(expected, rel=1e-6, abs=1e-14)


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("shape, slopes, alpha_l0", [
    ("NACA 2412", (5.8, 6.1, 6.5), -2.08),
    ("NACA 6412", (4.5, 6.3, 8.0), -6.23),
])
def test_planform_camber_and_lift_slope(condition, device, fixed, shape, slopes, alpha_l0):
    """Check the moving control point and the fixed-point slope correction."""
    if device == "gpu" and not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    gpu.set_device(device)
    wing = _cambered_wing(shape, slopes, alpha_l0, 0.53)
    settings = VLMSettings(solver_type="vlm", n_panels=12, n_chord=4, fixed_control_points=fixed)
    report = vt.check_gradients(wing, condition, settings, outputs=("CL", "Cm"),
                                wrt=("planform",), method="kernels" if device == "gpu" else "reference")
    assert report["pass"], report["reasons"]
    if device == "gpu":
        assert report["partials"] in ("kernels:warp", "kernels:torch_kernels")
    for key in ("CL", "Cm"):
        assert report["details"][f"{key}:planform.Wing.sec[1].y_frac"]["compared"]


def test_nonlinear_circulation_lift(condition):
    """Use circulation lift in the nonlinear residual, its Jacobian and input error bars."""
    alpha = np.radians(np.linspace(-10.0, 16.0, 27))
    circulation = 2 * np.pi * np.sin(alpha)
    polar = vt.TabulatedAirfoil(
        name="ViscousPolar", alpha=alpha, Cl_data=0.9 * circulation, Cl_circulation_data=circulation,
        Cd_data=0.008 + 0.015 * alpha**2, Cm_data=np.full_like(alpha, -0.05),
    )
    wing = vt.LiftingSurface(
        name="Wing", semi_span=5.0,
        sections=[vt.WingSection(y_frac=eta, chord=1.0, airfoil=polar) for eta in (0.0, 1.0)],
    )
    # check_gradients solves the nonlinear line to a Newton tolerance of at
    # most 1e-12; the error bars must use the same converged solution.
    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=20, tolerance=1e-12)
    report = vt.check_gradients(wing, condition, settings, outputs=("CL",), wrt=("alpha",))
    assert report["pass"], report["reasons"]
    entry = report["details"]["CL:alpha"]
    assert entry["compared"] and entry["grad"] > 0.0
    sigma = np.radians(0.5)
    result = vt.input_error_bars(wing, condition, settings, uncertainties={"alpha": sigma},
                                 coverage_factor=2.0)
    width = result.bars["CL"].layers["input"].half_width
    assert width == pytest.approx(2.0 * sigma * entry["grad"], rel=1e-10)
