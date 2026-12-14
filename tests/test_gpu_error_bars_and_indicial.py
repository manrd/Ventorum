"""Check the precision information of small GPU solves."""

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu

pytestmark = pytest.mark.gpu


@pytest.fixture
def wing():
    """Select float32 on the GPU and restore the previous settings after the test."""
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    old_device, old_precision = gpu.get_device(), gpu._precision
    try:
        gpu.set_device("gpu")
        gpu.set_precision("float32")
        yield vt.LiftingSurface(
            semi_span=3.0,
            sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 0.75)],
            controls=[vt.ControlSurface("flap", hinge_x_c=0.75)],
        )
    finally:
        gpu.release()
        gpu.set_device(old_device)
        gpu.set_precision(old_precision)


def test_float32_symmetry_bar(wing):
    """A coefficient that vanishes by symmetry has a round-off bar."""
    settings = vt.SolverSettings(n_panels=16, n_chord=4, use_symmetry=False)
    bars = vt.numerical_error_bars(wing, vt.FlightCondition(alpha=0.05), settings)
    assert all(res.details["dispatch"]["precision"] == "float32" for res in bars.results)
    for name in ("CY", "Cl", "Cn"):
        assert bars.bars[name].state == "roundoff"
        assert bars.bars[name].half_width >= 1e-6


@pytest.mark.parametrize("kind", ["gust", "control"])
def test_float32_indicial_roundoff_note(wing, kind):
    """A unit step on a loaded wing can amplify float32 round-off."""
    settings = vt.SolverSettings(n_panels=6, n_chord=4, chord_spacing="uniform")
    cond = vt.FlightCondition(alpha=0.05, V_inf=20.0)
    kw = {"kind": kind, "s_end": 3.0, "control": "flap" if kind == "control" else None}
    result = vt.indicial_response(wing, cond, settings, **kw)
    assert result.device == "gpu" and result.precision == "float32"
    assert any("float32 round-off" in n and "amplitude" in n for n in result.notes)
    unit = "[-]" if kind == "gust" else "[rad]"
    assert any(f"{result.amplitude:g} {unit}" in n and "float32 round-off" in n for n in result.notes)
    other = vt.indicial_response(wing, cond, settings, amplitude=0.002, **kw)
    assert other.device == "gpu" and other.precision == "float32"
    assert any(f"0.002 {unit}" in n and "float32 round-off" in n for n in other.notes)
    gpu.set_device("cpu")
    ref = vt.indicial_response(wing, cond, settings, **kw)
    for name in ("CL", "Cm", "strip_cl"):
        values = getattr(ref, name)
        assert np.max(np.abs(getattr(result, name) - values)) <= 0.02 * max(1.0, np.max(np.abs(values)))
