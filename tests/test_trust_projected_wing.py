"""The trust score uses the projected wing even with other coefficient references."""

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu


@pytest.mark.parametrize("solver", ["linear", "nonlinear", "fourier", "vlm"])
def test_reference_changes_keep_the_physical_aspect_ratio_for_trust(solver):
    wing = vt.LiftingSurface(semi_span=0.75, sections=[vt.WingSection(0, 1.0), vt.WingSection(1, 1.0)])
    st = vt.SolverSettings(solver_type=solver, n_panels=16, n_chord=4)
    fc = vt.FlightCondition(V_inf=30.0, alpha=np.radians(11.0 if solver == "vlm" else 4.0))
    auto = vt.analyze(wing, fc, st).totals
    scaled = vt.analyze(vt.Aircraft(surfaces=[wing], b_ref=3.0, S_ref=0.375), fc, st).totals
    assert scaled.AR == 24.0
    assert scaled.CL == pytest.approx(4 * auto.CL, rel=1e-12, abs=1e-14)
    assert scaled.CDi == pytest.approx(4 * auto.CDi, rel=1e-12, abs=1e-14)
    assert scaled.trust.score == auto.trust.score
    assert scaled.trust.warnings == auto.trust.warnings


def _check_projected_wing_batch():
    # Dihedral reduces the projected span from 2.2 m to less than 2 m.
    wing = vt.LiftingSurface(semi_span=1.1, dihedral=np.radians(30.0),
                             sections=[vt.WingSection(0, 1.0), vt.WingSection(1, 1.0)])
    aircraft = vt.Aircraft(surfaces=[wing], b_ref=3.0, S_ref=2.0)
    results = vt.VortexLatticeSolver().solve_sweep(
        aircraft, vt.FlightCondition(V_inf=30.0), vt.SolverSettings(n_panels=8, n_chord=4),
        np.radians([3.0, 11.0]),
    )
    assert not any("side edges" in w for w in results[0].totals.trust.warnings)
    assert any("side edges" in w for w in results[1].totals.trust.warnings)
    return results


def test_lattice_batch_uses_the_projected_span():
    _check_projected_wing_batch()


@pytest.mark.gpu
def test_gpu_lattice_batch_uses_the_projected_span():
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    old = gpu.get_device()
    try:
        gpu.set_device("gpu")
        results = _check_projected_wing_batch()
        assert all(r.details["device"] == "gpu" for r in results)
    finally:
        gpu.set_device(old)
