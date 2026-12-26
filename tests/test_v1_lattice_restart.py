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


def _wide_polar():
    """A table from -90 to 90 deg: a stall near 10 deg, then a flat plate that reaches 1.1 at 45 deg."""
    deg = np.arange(-90.0, 91.0)
    x = np.radians(deg)
    stalled = 1.0 / (1.0 + np.exp(-(np.abs(deg) - 10.0) / 0.5))
    lift = (1.0 - stalled) * 5.7 * x + stalled * 1.1 * np.sin(2.0 * x)
    return vt.TabulatedAirfoil(name="wide", alpha=x, Cl_data=lift, Cd_data=0.01 + 1.8 * stalled * np.sin(x) ** 2,
                               Re=2.0e5)


def _dipped_polar(last_deg):
    """A table that loses lift past 6 deg, rises again and reaches its largest lift near 16 deg or at its end."""
    deg = np.arange(-24.0, last_deg + 0.25, 0.5)
    x = np.radians(deg)
    stalled = 1.0 / (1.0 + np.exp(-(np.abs(deg) - 16.0)))
    past = np.abs(deg) - 6.0
    lift = (1.0 - stalled) * 5.9 * x + stalled * 1.09 * np.sin(2.0 * x)
    lift -= np.sign(deg) * 0.3 / (1.0 + np.exp(-past / 0.175)) * np.exp(-np.clip(past, 0.0, None) / 3.0)
    return vt.TabulatedAirfoil(name="dipped", alpha=x, Cl_data=lift, Cd_data=0.008 + 0.05 * x**2, Re=1.0e6)


def _blended_polar(first_deg, last_deg, step_deg, width_deg=0.6):
    """A lift line of 5.9 per rad that a logistic weight blends into a stalled flat plate past 13 deg."""
    deg = np.arange(first_deg, last_deg + 1e-9, step_deg)
    x = np.radians(deg)
    stalled = 1.0 / (1.0 + np.exp(-(np.abs(deg) - 13.0) / width_deg))
    lift = (1.0 - stalled) * 5.9 * x + stalled * 0.95 * np.sin(2.0 * x) * 1.15
    drag = 0.007 + 0.1 * x**2 + stalled * 1.4 * np.sin(x) ** 2
    return vt.TabulatedAirfoil(name="blended", alpha=x, Cl_data=lift, Cd_data=drag, Re=1.0e6)


def _solve_plain(alpha_deg, polar, seed_deg=None, **options):
    """Solve a rectangular wing of aspect ratio 8 without a flap (chord 1 m, 16 strips per semi-span).

    *alpha_deg* is one angle [deg] or a sweep. *seed_deg* is the asymmetric seed [deg] of the solve.
    """
    wing = vt.LiftingSurface(name="Wing", semi_span=4.0, sections=[
        vt.WingSection(y_frac=eta, chord=1.0, airfoil=vt.LinearAirfoil()) for eta in (0.0, 1.0)])
    seed = {} if seed_deg is None else {"asymmetric_seed": seed_deg}
    settings = vt.SolverSettings(n_panels=16, n_chord=4, spacing="uniform", **seed)
    conditions = [vt.FlightCondition(V_inf=30.0, alpha=math.radians(a)) for a in np.atleast_1d(alpha_deg)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return alpha_correction.solve_viscous(wing, conditions if np.ndim(alpha_deg) else conditions[0], settings, polar,
                                              **options)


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


@pytest.mark.parametrize(("alpha_deg", "polar"), [
    (11.25, _wide_polar()), (8.5, _dipped_polar(30.0)), (8.5, _dipped_polar(9.0))],
    ids=["wide table", "lift loss below the maximum", "largest lift at the table end"])
def test_a_restarted_state_past_a_lift_peak_is_not_better_than_low(alpha_deg, polar):
    """The strips past an earlier lift peak count as past the stall, although the largest lift of the table is later.

    Regression: the trust limits of a polar take the largest lift of its table as its stall, so these restarted
    states had the rating HIGH.
    """
    result = _solve_plain(alpha_deg, polar)
    assert result.converged and result.details["recovery_runs"] >= 1
    trust = result.totals.trust
    assert trust.rating in ("LOW", "UNRELIABLE") and trust.factors["stall_proximity"] >= 0.5
    warning, = [w for w in trust.warnings if "are past the stall of their polar" in w]
    assert "nan" not in warning and "peak section Cl=" in warning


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


@pytest.mark.parametrize(("table", "angles"), [
    ((-20.0, 14.0, 1.0), (14.5, 14.75, 15.0)), ((-24.0, 30.0, 3.0), (18.0, 18.25))],
    ids=["table just past the stall", "coarse table"])
def test_a_restart_stays_near_the_branch_of_the_sweep(table, angles):
    """A restart starts first from the corrections of the angle before.

    Regression: the restarts started from zero correction, and the state jumped to another branch, with strip angles
    4 to 8 deg (rms) from those of the angle before.
    """
    results = _solve_plain(list(angles), _blended_polar(*table))
    restarted = [i for i, r in enumerate(results) if i and r.details.get("recovery_runs")]
    assert restarted and all(r.converged for r in results)
    for i in restarted:
        change = results[i].details["alpha_eff"] - results[i - 1].details["alpha_eff"]
        assert np.degrees(np.sqrt(np.mean(change**2))) < 1.0
        note, = _restart_notes(results[i])
        assert "from the neighbour condition" in note


@pytest.mark.parametrize("solve", [
    lambda: _solve([7.0, 7.5, 8.5], hysteresis=True),
    lambda: _solve_plain(np.arange(8.0, 16.0), _blended_polar(-24.0, 30.0, 1.0), hysteresis=True)],
    ids=["restarted top", "restarted angle that would differ"])
def test_restarts_do_not_change_the_hysteresis_comparison(monkeypatch, solve):
    """The range, the differing angles, the start and the pass down are those without restarts.

    The pass down does not restart, and a restarted state does not start it or widen the range.
    """
    with monkeypatch.context() as patch:
        patch.setattr(alpha_correction, "_restart_lattice", lambda primary, *values: primary)
        former = solve()
    results = solve()
    assert any(r.details.get("recovery_runs") for r in results)
    for old, new in zip(former, results, strict=True):
        before, after = old.details["hysteresis"], new.details["hysteresis"]
        for key in ("differ", "range_deg", "differing_deg", "start", "other"):
            assert after[key] == before[key], key


@pytest.mark.parametrize(("alpha_deg", "width_deg", "converged"), [(15.0, 1.4, False), (16.75, 0.6, True)],
                         ids=["seeded solve fails", "unseeded comparison fails"])
def test_a_seeded_solve_does_not_restart(monkeypatch, alpha_deg, width_deg, converged):
    """A restart starts without the asymmetric seed, so neither the seeded solve nor its comparison restarts.

    Regression: the restart of a failed seeded solve gave the exactly symmetric root, rated LOW, with a note that the
    start had a left-right part.
    """
    polar = _blended_polar(-24.0, 30.0, 1.0, width_deg=width_deg)
    with monkeypatch.context() as patch:
        patch.setattr(alpha_correction, "_restart_lattice", lambda primary, *values: primary)
        former = _solve_plain(alpha_deg, polar, seed_deg=0.3)
    result = _solve_plain(alpha_deg, polar, seed_deg=0.3)
    assert result.converged == converged and result.details["asymmetry"] > 0.01 and "recovery_runs" not in result.details
    for name in LOADS:
        assert getattr(result.totals, name) == getattr(former.totals, name), name
    np.testing.assert_array_equal(result.details["delta"], former.details["delta"])
    assert len(result.details.get("branches", [])) == len(former.details.get("branches", []))
    assert result.totals.trust == former.totals.trust and result.details["notes"] == former.details["notes"]


def test_the_two_stall_starts_are_past_and_before_the_stall():
    """The first seed puts every strip past the stall, the second before it."""
    polar = _blended_polar(-24.0, 30.0, 1.0)
    peak = alpha_correction._alpha_cl_extremum(polar, False, negative=False)
    margin = math.radians(alpha_correction.STALL_START_MARGIN_DEG)
    state = {"delta": np.array([0.01, 0.02]), "alpha_v": np.radians([8.0, 20.0])}
    stalled, attached = alpha_correction._stall_seeds(state, [polar, polar], np.zeros(2, dtype=bool))
    assert np.all(state["alpha_v"] + stalled - state["delta"] >= peak + margin - 1e-12)
    assert np.all(state["alpha_v"] + attached - state["delta"] <= peak - margin + 1e-12)


def test_a_restart_skips_a_root_that_the_correction_limit_refuses():
    """The first root that the limit does not refuse is the result."""
    polar = _blended_polar(-24.0, 30.0, 1.0)
    primary = {"delta": np.zeros(2), "alpha_v": np.radians([20.0, 20.0]), "m": np.array([-1.0, -1.0]),
               "converged": False, "hist": [1.0, 0.5]}
    roots = []

    def newton(start, budget, **options):
        roots.append({"delta": np.full(2, 1.0 + len(roots)), "converged": True, "hist": [1.0, 0.0]})
        return roots[-1]

    result = alpha_correction._restart_lattice(primary, newton, 10, [polar, polar], np.zeros(2, dtype=bool),
                                               lambda state: state is roots[0])
    assert result is roots[1] and len(roots) == 2
    assert result["recovery_method"] == "full Newton steps" and result["total_iterations"] == 3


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
