"""Check trip placement and the evidence for use of the section loads."""

from types import SimpleNamespace
import warnings

import numpy as np
import pytest
import torch

from ventorum.airfoil import airfoil
from ventorum.panel2d import vii, viscous
from ventorum.panel2d.viscous_batch import ViscousCase, solve_viscous_batch


def _side(request, last, w, cf=(1., -1., 1., 1., 1.)):
    """Build an upper side in flow order. Omit the stagnation node at x/c = 0."""
    x = np.array([0.2, 0.1, 0.3, 0.6, 0.9])
    system = SimpleNamespace(x_over_c=np.r_[x[::-1], 0.], chord_ref=2., s=np.arange(6) * 0.5)
    setup = SimpleNamespace(sys=system, n=6, xtr=(request, 1.), re_l=1e5)
    state = vii.CaseState(np.zeros((6, 3)), i_s=5, drop=5, itr=[last, 0])
    nodes = vii._sides(setup, state)[0]
    achieved = x[last] + np.clip(w, 0., 1.) * (x[last + 1] - x[last]) if last < 4 else 1.
    out = dict(xtr=(achieved, 1.), transition_fraction=(w, np.nan), Cf=np.r_[cf[::-1], np.nan],
               theta=np.array([0.005, 0.004, 0.003, 0.002, 0.001, np.nan]),
               delta_star=np.array([0.01, 0.008, 0.006, 0.03, 0.002, np.nan]))
    result = SimpleNamespace(state=state, ue=np.array([1., 1., 0.5, 0.25, 0.1, 0.]))
    return viscous._side_diagnostics(setup, result, out, 0, nodes)


@pytest.mark.parametrize("request_x, status", [
    (np.nextafter(0.1, 0.), "displaced"), (0.1, "forced"), (np.nextafter(0.1, 1.), "forced"),
])
def test_trip_either_side_of_station_minimum(request_x, status):
    """A trip exactly at the minimum has zero fraction but no displacement."""
    w = max(request_x - 0.1, 0.) / (0.3 - 0.1)
    trip, _ = _side(request_x, 1, w)
    assert trip["requested"] == request_x and trip["side_min"] == 0.1
    assert trip["achieved"] == max(0.1, request_x)
    assert trip["raw_fraction"] == w and trip["status"] == status


def test_trip_uses_the_actual_transition_interval():
    """Read the march output at the lower side minimum with a displaced stagnation point."""
    setup = viscous.prepare_case(airfoil("0012", n_points=81), 4., 1e6, ncrit=9., xtr=(1., 1.),
                                 height=None, height_reference="pivot", wake_length=1., n_wake=12)
    lower = vii._sides(setup, vii.initial_state(setup))[1]
    minimum = setup.sys.x_over_c[lower].min()
    assert minimum > 0.
    for x, status in [(np.nextafter(minimum, 0.), "displaced"), (minimum, "forced"),
                      (np.nextafter(minimum, 1.), "forced")]:
        setup.xtr = (1., x)
        state = vii.initial_state(setup)
        ue = vii.host_edge(setup, state)[0]
        out = vii.case_outputs(setup, state, ue)
        trip, _ = viscous._side_diagnostics(setup, SimpleNamespace(state=state, ue=ue), out, 1, lower)
        assert trip["side_min"] == minimum and trip["status"] == status
        assert trip["achieved"] == max(x, minimum)
        assert (trip["raw_fraction"] > 0.) == (x > minimum)


def test_unused_trip_and_laminar_side():
    """The trailing edge can end before x/c = 1. Free transition can also be absent."""
    with pytest.warns(UserWarning, match="downstream of the last station"):
        trip, loads = _side(0.95, 4, np.nan)
    assert trip["status"] == "unused" and trip["last_station"] == 0.9
    assert np.isnan(trip["achieved"]) and np.isnan(trip["raw_fraction"])
    assert np.isnan(loads["onset_Re_theta"]) and not loads["turbulent"].any()
    assert np.isnan(loads["min_turbulent_Re_theta"])
    assert _side(1., 4, np.nan)[0]["status"] == "free"


@pytest.mark.parametrize("request_x", [0.25, 0.7])
def test_natural_transition_precedes_a_trip(request_x):
    """Check a trip in the same interval and one in a later interval."""
    trip, loads = _side(request_x, 1, 0.5)
    assert trip["status"] == "earlier_natural" and trip["achieved"] == 0.2
    # Interpolate both factors at onset. Exclude laminar stations from the turbulent minimum.
    assert loads["onset_Re_theta"] == pytest.approx(0.0025 * 0.375 * 1e5)
    np.testing.assert_allclose(loads["Re_theta"], [10., 50., 150., 400., 500.])
    np.testing.assert_array_equal(loads["turbulent"], [False, False, True, True, True])
    assert loads["min_turbulent_Re_theta"] == pytest.approx(150.)


def test_recovery_and_open_tail_can_coexist():
    """A high H in a closed region must not mask a second reversal at the edge."""
    trip, loads = _side(1., 1, -0.25, cf=(1., -1., 1., -1., -1.))
    assert trip["raw_fraction"] == -0.25 and trip["achieved"] == 0.1
    assert loads["onset_Re_theta"] == pytest.approx(50.)
    assert loads["closed_recovery"] and loads["open_tail"]
    assert loads["tail_start"] == 0.6 and loads["tail_length_over_c"] == 0.25
    assert loads["max_delta_star_over_c"] == 0.015 and loads["te_delta_star_over_c"] == 0.005
    assert _side(1., 1, 0.5)[1]["closed_recovery"]
    attached = _side(1., 1, 0.5, cf=(1., 0., 1., 1., 1.))[1]
    assert not attached["closed_recovery"] and not attached["open_tail"]
    assert attached["tail_length_over_c"] == 0. and np.isnan(attached["tail_start"])
    tip = _side(1., 1, 0.5, cf=(1., 1., 1., 1., -1.))[1]
    assert tip["open_tail"] and not tip["closed_recovery"] and tip["tail_start"] == 0.9
    full = _side(1., 1, 0.5, cf=(-1., -1., -1., -1., 0.))[1]
    assert full["open_tail"] and not full["closed_recovery"] and full["tail_length_over_c"] == 1.


@pytest.mark.parametrize("error, reason", [
    (None, "touches the ground"),
    (np.linalg.LinAlgError(), "singular"),
    (viscous._BudgetUsedUp(), "work budget"),
    (viscous.cp.WakeGroundError("wake reaches the ground"), "wake reaches the ground"),
])
def test_finish_angle_keeps_requested_trips_on_early_failure(monkeypatch, error, reason):
    """Keep both input positions when the angle fails before the first solve."""
    shape = airfoil("0012", n_points=121)
    xtr = (0.23, 0.47)
    kw = dict(ncrit=9., xtr=xtr, height=0.05, height_reference="pivot", wake_length=1., n_wake=12)
    if error is not None:
        def fail(*args, **kwargs):
            raise error

        kw["height"] = None
        monkeypatch.setattr(viscous, "_cold_path", fail)

    row, state = viscous.finish_angle(shape, 8., 1e6, None, 1e-6, 50, kw)
    assert state is None and not row["converged"] and reason in row["reason"]
    assert row["load_suitability"] == {} and np.isnan(row["Cl"])
    for side, requested in zip(("upper", "lower"), xtr):
        trip = row["trip_diagnostics"][side]
        assert trip["status"] == "failed" and np.isnan(trip["achieved"])
        assert trip["requested"] == requested


@pytest.mark.slow
def test_failed_row_and_repeated_angles_keep_their_place():
    """Never treat a failed iterate as evidence of attached flow."""
    with pytest.warns(UserWarning, match="did not converge"):
        result = viscous.solve_viscous(airfoil("0012").repanel(100), [8., 0., 0.], 1e6, height=0.1)
    assert result.converged.tolist() == [False, True, True]
    assert result.reason[0] and np.isnan(result.Cl[0])
    assert result.load_suitability[0] == {}
    assert result.trip_diagnostics[0]["upper"]["status"] == "failed"
    for i in (1, 2):
        assert result.trip_diagnostics[i]["upper"]["achieved"] == result.transition_positions[i][0]
        assert result.load_suitability[i]["history"] == result.load_suitability[i]["mesh"] == {}
        wake = result.wake[i]
        np.testing.assert_allclose(result.load_suitability[i]["wake_Re_theta"], 1e6 * wake["theta"] * wake["ue"])


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_batch_reports_trips_on_the_solve_mesh(device):
    """Use the same evidence in a scalar result and each independent batch row."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    shape = airfoil("0012", n_points=121)
    case = ViscousCase(shape, 2., 1e6, xtr=(0.3, 0.95))
    rows = solve_viscous_batch([case, case], device=device)
    assert rows.converged.all()
    for row in rows:
        assert row.trip_diagnostics["upper"]["status"] == "forced"
        assert row.trip_diagnostics["upper"]["achieved"] == pytest.approx(0.3)
        assert row.trip_diagnostics["lower"]["status"] == "earlier_natural"
        assert row.load_suitability["upper"]["onset_Re_theta"] > 0.
    assert not np.shares_memory(*(r.load_suitability["upper"]["Re_theta"] for r in rows))


@pytest.mark.slow
def test_flap_result_and_failed_trip():
    """Keep the final state only and retain the input request on a failed solve."""
    shape = airfoil("0012", n_points=121)
    row = viscous.solve_viscous_flapped(shape, [0., 2.], 1e6, x_hinge=0.75, deflection_deg=0., hinge_treatment="none")
    assert row.converged.all()
    assert row.load_suitability[1]["warm_from_deg"] == 0.
    assert row.trip_diagnostics[1]["lower"]["status"] == "free"
    with pytest.warns(UserWarning, match="did not converge"):
        failed = viscous.solve_viscous(shape, 2., 1e6, xtr=(0.2, 0.3), work_budget=1)
    assert not failed.converged and failed.reason and failed.load_suitability == {}
    assert failed.trip_diagnostics["lower"]["requested"] == 0.3
    assert np.isnan(failed.trip_diagnostics["lower"]["achieved"])


def test_a4_oscillation_measures_a_repeated_alternation():
    """A4 is the largest smallest step of a run of four alternating differences (zero without a run)."""
    assert vii.a4_oscillation([0.0, 0.0, 0.0]) == 0.0
    assert vii.a4_oscillation(np.arange(6.0)) == 0.0
    assert vii.a4_oscillation([0.0, 1.0, 0.0, 1.0]) == 0.0        # three differences: no run of four
    assert vii.a4_oscillation([0.0, 1.0, 0.0, 1.0, 0.0]) == 1.0
    assert vii.a4_oscillation([0.0, 3.0, 1.0, 2.0, 0.0]) == 1.0    # one run, smallest step 1


def test_near_wake_oscillation_keeps_the_traces():
    """The diagnostic reads the first ten wake stations and normalizes theta and ue by the join value."""
    n = vii.WAKE_A4_STATIONS
    theta = np.full(n, 0.004)
    ue = np.full(n, 0.9)
    # Exact binary values: the mass defect falls by exactly one step per station.
    mass = (100 - np.arange(n)) * 2.0 ** -13
    lengths = np.full(n - 1, 2.0 ** -10)
    out = vii.near_wake_oscillation(theta, ue, mass, lengths)
    assert out["source"].shape == (n - 1,) and out["theta"].shape == (n,) and out["ue"].shape == (n,)
    np.testing.assert_array_equal(out["theta"], theta)
    assert out["source_A4"] == 0.0 and out["theta_A4"] == 0.0 and out["ue_A4"] == 0.0
    # An alternating mass defect gives an alternating source.
    mass = 0.01 + 0.001 * np.array([0., 1., 0., 1., 0., 1., 0., 1., 0., 1.])
    out = vii.near_wake_oscillation(theta, ue, mass, lengths)
    assert out["source_A4"] > 0.0
    assert out["theta_A4"] == 0.0
    # A short wake keeps the values it has.
    short = vii.near_wake_oscillation(theta[:3], ue[:3], mass[:3], lengths[:2])
    assert short["theta"].size == 3 and short["source"].size == 2


def test_near_wake_diagnostic_of_converged_angles():
    """A converged angle carries A4 in details: a repeated source alternation on 4412, none on a sharp 0012."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rough = viscous.solve_viscous(airfoil("4412", n_points=161), 2.0, 1e6)
        calm = viscous.solve_viscous(airfoil("0012", n_points=161, closed_te=True), 0.0, 1e6)
        sweep = viscous.solve_viscous(airfoil("0012", n_points=161, closed_te=True), [0.0], 1e6)
    assert rough.converged and calm.converged
    a = rough.details["near_wake"]
    b = calm.details["near_wake"]
    assert a["source_A4"] > 0.0
    assert b["source_A4"] == 0.0 and b["theta_A4"] == 0.0 and b["ue_A4"] == 0.0
    assert a["source"].shape == (vii.WAKE_A4_STATIONS - 1,)
    assert a["theta"].shape == a["ue"].shape == (vii.WAKE_A4_STATIONS,)
    # An array result gives one details dict per angle, with the same values as the scalar solve.
    assert isinstance(sweep.details, list) and len(sweep.details) == 1
    assert sweep.details[0]["near_wake"]["source_A4"] == b["source_A4"]
