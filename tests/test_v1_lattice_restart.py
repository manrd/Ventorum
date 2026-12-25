# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""The restarts of a failed vortex-lattice coupling with strips past the stall.

Past the maximum of a lift curve, two section angles have the same lift. The strip equations then have many roots,
and the Newton iteration can stop where the Jacobian is nearly singular, at a minimum of the residual norm that is
not a root. The coupling then restarts from zero correction with the nonmonotone line search of Grippo, Lampariello
and Lucidi (1986) and from the stalled and attached starts.
"""

from __future__ import annotations

import dataclasses
import math
import warnings

import numpy as np
import pytest

import ventorum as vt
from validation import v1_panel_short_table as study
from ventorum import gpu
from ventorum.viscous import alpha_correction

#: The loads of a result.
LOADS = ("CL", "CDi", "CDp", "CD_total", "Cm", "Cl", "Cn", "CY")
#: The mesh: 24 strips per semi-span with uniform spacing and 4 chordwise panels.
MESH = vt.SolverSettings(n_panels=24, n_chord=4, spacing="uniform")


def _solve(alpha_deg, h_over_c=0.5, polar_height=0.5, flap_deg=10.0, device="cpu", **options):
    """Solve a rectangular wing of aspect ratio 8 (NACA 0012, chord 1 m) with a flap on 60 % of the span.

    The complete polar of the study has a maximum near 13 deg. With *polar_height* [chord] it is a ground polar of
    this height. *h_over_c* is the height of the wing over the chord [-] (None: free air). *alpha_deg* is one angle
    [deg] or a sweep.
    """
    flap = vt.ControlSurface(name="flap", eta_start=0.0, eta_end=0.6, hinge_x_c=0.75, deflection=math.radians(flap_deg))
    wing = vt.LiftingSurface(name="Wing", semi_span=4.0, controls=[flap], sections=[
        vt.WingSection(y_frac=eta, chord=1.0, airfoil=vt.LinearAirfoil(), shape="0012") for eta in (0.0, 1.0)])
    polar = study.section_polar(-20.0, 20.0)
    if polar_height is not None:
        polar = dataclasses.replace(polar, h_over_c=polar_height, Cl_circulation_data=polar.Cl_data)
    conditions = [vt.FlightCondition(V_inf=30.0, alpha=math.radians(a), h=h_over_c) for a in np.atleast_1d(alpha_deg)]
    previous = gpu.get_device()
    try:
        gpu.set_device(device)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return alpha_correction.solve_viscous(wing, conditions if np.ndim(alpha_deg) else conditions[0], MESH, polar,
                                                  **options)
    finally:
        gpu.set_device(previous)


def _without_restarts(monkeypatch, *args, **kwargs):
    """Solve with the lattice restarts switched off."""
    with monkeypatch.context() as patch:
        patch.setattr(alpha_correction, "_restart_lattice", lambda primary, *values: primary)
        return _solve(*args, **kwargs)


def _restart_notes(result) -> list[str]:
    return [note for note in result.details["notes"] if "post-stall restart" in note]


def test_a_flapped_wing_near_the_ground_converges_past_a_fold(monkeypatch):
    """Regression: residual 2.7e-6 after 12 iterations, at a minimum of the residual norm that is not a root.

    The inner strips are just past the maximum of their lift curve.
    """
    former = _without_restarts(monkeypatch, 8.0)
    result = _solve(8.0)
    assert not former.converged and former.residual_history[-1] < 1e-5
    assert result.converged and result.residual_history[-1] < 1e-6 and result.details["post_stall_strips"].any()
    assert result.totals.trust.rating == "UNRELIABLE" and result.details["recovery_runs"] == 1
    note, = _restart_notes(result)
    assert note.startswith("The vortex lattice converged after a post-stall restart with half Newton steps in ")
    assert result.totals.CL == pytest.approx(former.totals.CL, abs=2e-3)


@pytest.mark.parametrize(("alpha_deg", "h_over_c", "polar_height", "flap_deg"), [
    (8.5, 0.5, 0.5, 10.0), (9.0, 0.5, 0.5, 15.0), (11.0, 0.4, 0.5, 10.0), (8.1, 0.5, 1.0, 15.0), (10.0, 0.5, None, 15.0),
    (8.5, None, None, 15.0), (11.0, None, 0.5, 10.0)])
def test_neighbouring_cases_converge(monkeypatch, alpha_deg, h_over_c, polar_height, flap_deg):
    """Other angles, flaps, heights and polars with strips past the stall."""
    former = _without_restarts(monkeypatch, alpha_deg, h_over_c, polar_height, flap_deg)
    result = _solve(alpha_deg, h_over_c, polar_height, flap_deg)
    assert not former.converged and result.converged and result.residual_history[-1] < 1e-6
    assert result.details["recovery_runs"] >= 1 and len(_restart_notes(result)) == 1


def test_a_failed_solve_keeps_its_state(monkeypatch):
    """When no restart converges, the result has the loads of the failed solve and says that the restarts failed."""
    former = _without_restarts(monkeypatch, 7.0, 0.5, None, 15.0)
    result = _solve(7.0, 0.5, None, 15.0)
    assert not result.converged and result.details["recovery_runs"] == 4
    for name in LOADS:
        assert getattr(result.totals, name) == getattr(former.totals, name), name
    np.testing.assert_array_equal(result.details["delta"], former.details["delta"])
    assert _restart_notes(result) == ["No post-stall restart gave a usable root. Do not use these loads."]
    assert result.totals.trust.rating == "UNRELIABLE"


@pytest.mark.parametrize("hysteresis", [False, True])
def test_a_restarted_angle_does_not_start_another_solve(monkeypatch, hysteresis):
    """Every angle that converged before keeps every bit and its rating, also in the pass down of a hysteresis sweep."""
    angles = [6.0, 7.5, 8.0, 9.0]
    former = _without_restarts(monkeypatch, angles, hysteresis=hysteresis)
    results = _solve(angles, hysteresis=hysteresis)
    assert [r.converged for r in former] == [True, True, False, True] and all(r.converged for r in results)
    for i in (0, 1, 3):
        for name in LOADS:
            assert getattr(results[i].totals, name) == getattr(former[i].totals, name), (angles[i], name)
        np.testing.assert_array_equal(results[i].details["delta"], former[i].details["delta"])
        assert results[i].residual_history == former[i].residual_history
        assert results[i].totals.trust == former[i].totals.trust
        if hysteresis:
            old, new = former[i].details["hysteresis"], results[i].details["hysteresis"]
            assert (old["differ"], old["difference"], old["start"]) == (new["differ"], new["difference"], new["start"])


@pytest.mark.gpu
def test_the_gpu_restarts_to_the_same_state():
    """In float64, the restart of the flapped wing finds the same solution on the GPU."""
    if not gpu.available():
        pytest.skip("Needs CUDA.")
    host = _solve(8.0)
    precision = gpu._precision
    try:
        gpu.set_precision("float64")
        result = _solve(8.0, device="gpu")
    finally:
        gpu.set_precision(precision)
        gpu.release()
    assert result.details["dispatch"]["device"] == "gpu" and result.converged
    assert result.totals.CL == pytest.approx(host.totals.CL, abs=1e-6)
    np.testing.assert_allclose(result.details["delta"], host.details["delta"], atol=1e-5)
