"""Check the wake core note of a VLM case on a shared lattice."""

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.core.trust import _wake_core_warning
from ventorum.solvers import lattice_base
from ventorum.solvers.horseshoe import VortexLatticeSolver
from ventorum.solvers.vlm_settings import VLMSettings


def _wing_and_tail():
    """Place the tail 0.01 m above the wake of the level wing."""
    wing = vt.LiftingSurface("Wing", semi_span=1.0,
                             sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)])
    tail = vt.LiftingSurface("Tail", semi_span=0.6, position=np.array([2.0, 0.0, 0.01]),
                             sections=[vt.WingSection(0.0, 0.4), vt.WingSection(1.0, 0.4)])
    return vt.Aircraft(surfaces=[wing, tail])


@pytest.mark.filterwarnings("error:VLM wake ray:RuntimeWarning")
@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("jump", [None, 1.15])
def test_wake_note_follows_each_case_and_direction(device, jump, monkeypatch):
    """Check each case once, even when two cases have the same wake direction."""
    if device == "gpu" and not gpu.available():
        pytest.skip("No CUDA GPU.")
    scans = []

    def record(lattice, direction):
        scans.append(direction.copy())
        return _wake_core_warning(lattice, direction)

    monkeypatch.setattr(lattice_base, "_wake_core_warning", record)
    aircraft = _wing_and_tail()
    if jump is not None:
        for section in aircraft.surfaces[0].sections:
            section.shape = "2412"
        monkeypatch.setattr(lattice_base, "mean_line_strip_jump", lambda lattice, strips: jump)
    settings = VLMSettings(n_panels=8, n_chord=4, spacing="uniform")
    condition = vt.FlightCondition(V_inf=30.0, alpha=np.radians(10.0))
    old, precision = gpu.get_device(), gpu._precision
    try:
        gpu.set_device(device)
        gpu.set_precision("float64")
        results = VortexLatticeSolver().solve_sweep(
            aircraft, condition, settings, np.radians([0.0, 10.0, 0.0])
        )
        settings.wake_alignment = "body"
        results.append(vt.analyze(aircraft, condition, settings))
    finally:
        gpu.set_device(old)
        gpu.set_precision(precision)

    np.testing.assert_array_equal(scans, [r.details["wake_dir"] for r in results])
    assert len({id(r.details["notes"]) for r in results}) == len(results)
    for result, hits in zip(results, (1, 0, 1, 1), strict=True):
        assert result.details.get("device", "cpu") == device
        notes = [m for m in result.details["notes"] if "VLM wake ray" in m]
        assert len(notes) == hits
        if jump is None:
            assert not any("VLM wake ray" in m for m in result.totals.trust.warnings)
        else:
            assert result.totals.trust.rating == "UNRELIABLE"
            assert notes == [m for m in result.totals.trust.warnings if "VLM wake ray" in m]
