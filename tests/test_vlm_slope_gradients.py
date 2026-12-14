"""Check the adjoint of the fixed-point section slope correction."""

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.solvers.vlm_settings import VLMSettings


@pytest.fixture
def settings():
    """Select double precision for the production differences and the adjoint."""
    device, precision = gpu.get_device(), gpu._precision
    try:
        gpu.set_device("cpu")
        gpu.set_precision("float64")
        yield VLMSettings(n_panels=4, n_chord=4, spacing="cosine", fixed_control_points=True)
    finally:
        gpu.set_precision(precision)
        gpu.set_device(device)


def _wing(*, shaped=False, flap=False, unity=False):
    """Use a swept wing with a varying slope or a plate with zero feedback."""
    sections = []
    for eta, ratio in ((0.0, 0.8), (1.0, 1.2)):
        foil = vt.LinearAirfoil(a0=2 * np.pi * (1.0 if unity else ratio),
                                alpha_L0=0.0 if unity else -0.036, Cd0=0.008, Cm0=-0.04)
        sections.append(vt.WingSection(y_frac=eta, chord=1.0 if unity else 1.0 - 0.3 * eta,
                                       airfoil=foil, shape="2412" if shaped else None))
    wing = vt.LiftingSurface(name="wing", semi_span=4.0, sweep_le=0.2, sections=sections)
    if flap:
        wing.controls = [vt.ControlSurface("flap", 0.0, 1.0, 0.75, np.radians(5.0))]
    return vt.Aircraft(surfaces=[wing], ref_point=np.array([0.25, 0.0, 0.0]))


_OUTPUTS = ("CL", "Cm", "CDi")


@pytest.mark.parametrize("unity", [False, True])
def test_section_derivatives(settings, unity):
    """A zero correction at the base state still has a slope derivative."""
    ac = _wing(unity=unity)
    condition = vt.FlightCondition(V_inf=30.0, alpha=0.05)
    assert vt.analyze(ac, condition, settings).details["lattice"].fixed_control_points
    report = vt.check_gradients(ac, condition, settings, wrt=("sections",), outputs=_OUTPUTS)
    assert report["pass"], report["reasons"]
    for j in range(2):
        entry = report["details"][f"CL:sections.wing[{j}].a0"]
        assert entry["compared"] and entry["grad"] > 0.0


def test_camber_flap_and_height_derivatives(settings):
    """Move the actual section and the ground plane in independent checks."""
    ac = _wing(shaped=True, flap=True)
    condition = vt.FlightCondition(V_inf=30.0, alpha=0.035, h=0.35)
    report = vt.check_gradients(ac, condition, settings, outputs=_OUTPUTS,
                                wrt=("alpha", "nodes", "controls", "h"), method="reference")
    assert report["pass"], report["reasons"]
    assert report["groups"]["controls"]["compared"] == len(_OUTPUTS)
    assert report["groups"]["h"]["compared"] == len(_OUTPUTS)


@pytest.mark.slow
def test_planform_derivatives(settings):
    """Check the chord, normal and point projection on a tapered mean surface."""
    ac = _wing(shaped=True)
    condition = vt.FlightCondition(V_inf=30.0, alpha=0.05)
    report = vt.check_gradients(ac, condition, settings, outputs=_OUTPUTS, wrt=("planform",))
    assert report["pass"], report["reasons"]
    assert report["details"]["CL:planform.wing.sec[1].chord"]["compared"]


@pytest.mark.gpu
def test_gpu_slope_adjoint(settings):
    """Compare the compiled GPU adjoint with the CPU reference in free air."""
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    ac = _wing(shaped=True, flap=True)
    condition = vt.FlightCondition(V_inf=30.0, alpha=0.05)
    inputs = ("alpha", "controls")
    cpu = vt.gradients(ac, condition, settings, outputs=_OUTPUTS, wrt=inputs, method="reference")
    gpu.set_device("gpu")
    cuda = vt.gradients(ac, condition, settings, outputs=_OUTPUTS, wrt=inputs, method="kernels")
    assert cuda.device == "cuda" and cuda.partials.startswith("kernels:")
    for name in _OUTPUTS:
        for key in inputs:
            ref, got = cpu.jacobian[name][key], cuda.jacobian[name][key]
            if key == "controls":
                ref, got = ref["flap"], got["flap"]
            np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-14)
