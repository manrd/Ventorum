"""Check the adjoints of swept and cranked numerical lifting lines."""

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.solvers.linear import LLTSettings


@pytest.fixture
def float64_cpu():
    """Use float64 for the derivatives and their finite differences."""
    device, precision = gpu.get_device(), gpu._precision
    try:
        gpu.set_device("cpu")
        gpu.set_precision("float64")
        yield
    finally:
        gpu.set_device(device)
        gpu.set_precision(precision)


@pytest.mark.parametrize("solver", ["linear", "nonlinear"])
@pytest.mark.parametrize("sweep_deg", [0.0, 35.0])
@pytest.mark.filterwarnings("ignore:Lifting line with .*:RuntimeWarning")
def test_weissinger_lift_derivative(solver, sweep_deg, float64_cpu):
    """Recover the one-row vortex lattice at zero incidence and slope 2 pi per radian."""
    wing = vt.LiftingSurface(
        semi_span=3.0, sweep_le=np.radians(sweep_deg),
        sections=[vt.WingSection(eta, 1.0) for eta in (0.0, 1.0)],
    )
    condition = vt.FlightCondition(V_inf=30.0, alpha=0.0)

    def slope(name):
        settings = LLTSettings(solver_type=name, n_panels=12, n_chord=1, spacing="uniform",
                               wake_alignment="body", section_point="weissinger")
        grad = vt.gradients(wing, condition, settings, outputs=("CL",), wrt=("alpha",), method="reference")
        assert grad.symmetric
        return grad.jacobian["CL"]["alpha"]

    # The two-dimensional self term cancels the section diagonal.
    # At zero circulation the streamwise legs have no first-order lift.
    expected = slope("vlm")
    assert expected > 0.0
    assert slope(solver) == pytest.approx(expected, rel=1e-12, abs=1e-14)


@pytest.mark.filterwarnings("ignore:Lifting line with .*:RuntimeWarning")
def test_nonlinear_swept_check_default_tolerance(float64_cpu):
    """Resolve the nonlinear slope when the linear start meets the usual lift tolerance."""
    wing = vt.LiftingSurface(
        semi_span=1.5, sweep_le=np.radians(45.0),
        sections=[vt.WingSection(eta, 1.0) for eta in (0.0, 1.0)],
    )
    condition = vt.FlightCondition(V_inf=30.0, alpha=np.radians(0.2))
    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=12)
    tolerance = settings.tolerance
    report = vt.check_gradients(wing, condition, settings, outputs=("CL", "CDi", "Cm"), wrt=("alpha",))
    assert settings.tolerance == tolerance
    assert report["rtol"] == 1e-6
    assert report["compared"] == 3
    assert report["pass"], report["reasons"]


@pytest.mark.slow
@pytest.mark.parametrize("solver", ["linear", "nonlinear"])
@pytest.mark.filterwarnings("ignore:Lifting line with .*:RuntimeWarning")
@pytest.mark.filterwarnings("ignore:Lifting line in ground effect .*:RuntimeWarning")
def test_cranked_ground_derivatives(solver, float64_cpu):
    """Differentiate section points and loads on a cranked wing with a straight tail."""
    wing = vt.LiftingSurface(
        name="Wing", semi_span=5.0,
        sections=[vt.WingSection(eta, c, x_le=x - 0.25 * c) for eta, c, x in
                  ((0.0, 1.2, 0.0), (0.5, 1.0, 1.5), (1.0, 0.8, 1.5))],
    )
    tail = vt.LiftingSurface(
        name="Tail", semi_span=1.5, position=np.array([4.0, 0.0, 0.5]),
        sections=[vt.WingSection(eta, 0.6) for eta in (0.0, 1.0)],
    )
    aircraft = vt.Aircraft(surfaces=[wing, tail])
    condition = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0), beta=np.radians(2.0),
                                   p=0.15, q=0.2, r=-0.1, h=2.0)
    settings = vt.SolverSettings(solver_type=solver, n_panels=8, tolerance=1e-12)
    inputs = ("alpha", "q", "h", "nodes")
    report = vt.check_gradients(aircraft, condition, settings, outputs=("CL", "CDi", "Cm"), wrt=inputs,
                                n_directions=2, rtol=1e-6, method="kernels")
    assert report["pass"], report["reasons"]
    for name in inputs:
        assert report["groups"][name]["compared"] > 0
