"""The ground effect note of the numerical lifting lines states the measured lift difference from the lattice."""

import math
import warnings

import pytest

import ventorum as vt
from validation import lifting_line_ground as measurement
from ventorum.ground_effect import solver as ground_solver
from ventorum.solvers import lattice_base


def _note(result):
    """Return the ground effect note of a lifting-line result."""
    note, = [text for text in result.totals.trust.warnings if text.startswith("Lifting line in ground effect")]
    assert note in result.details["notes"]
    return note


@pytest.mark.parametrize("solver", measurement.SOLVERS)
def test_note_states_the_measured_difference(solver):
    """The linear solver agrees with the lattice; the nonlinear solver gives a larger lift increment."""
    condition = vt.FlightCondition(V_inf=30.0, alpha=math.radians(4.0), h=1.5 + math.sin(math.radians(4.0)))
    aircraft = measurement.make_aircraft(8.0, 1.0)
    settings = vt.SolverSettings(solver_type=solver, n_panels=8)
    with pytest.warns(RuntimeWarning, match="^Lifting line in ground effect") as recorded:
        note = _note(vt.analyze(aircraft, condition, settings))
    assert note in [str(w.message) for w in recorded]
    assert f"h_min/c = {condition.h - 0.75 * math.sin(condition.alpha):.2f}" in note
    assert "under-predict" not in note
    assert "keeps the section lift at the quarter chord" in note
    assert "Use the VLM for the pitching moment near the ground." in note
    value = lattice_base._LLT_GE_LIFT_DIFFERENCE_PERCENT[solver]
    if solver == "linear":
        assert f"agreed with the VLM within {value:g} % of CL" in note
    else:
        assert "over-predicts" in note and f"up to about {value:g} % of CL" in note
    # The cases of the note are the cases of the script.
    low, high = min(measurement.AR_VALUES), max(measurement.AR_VALUES)
    assert f"AR {low:g} to {high:g}" in note
    low, high = min(measurement.ALPHA_VALUES_DEG), max(measurement.ALPHA_VALUES_DEG)
    assert f"alpha {low:g} to {high:g} deg" in note
    assert "on unswept wings without camber (" in note
    assert note.endswith("With camber, the difference can be larger.")


def test_no_note_at_the_warning_height_and_for_the_lattice():
    """The note stops at h_min/c = 2, and the vortex lattice never gives it."""
    aircraft, alpha = measurement.make_aircraft(8.0, 1.0), math.radians(4.0)
    cases = (("linear", 2.01), ("nonlinear", 2.01), ("vlm", 1.5))
    for solver, gap in cases:
        condition = vt.FlightCondition(V_inf=30.0, alpha=alpha, h=gap + 0.75 * math.sin(alpha))
        result = vt.analyze(aircraft, condition, vt.SolverSettings(solver_type=solver, n_panels=8))
        assert not any("Lifting line in ground effect" in text for text in result.totals.trust.warnings)


def test_measured_difference_on_two_wings():
    """Sign and size [% of CL]: near zero for the linear solver, positive and larger for the nonlinear solver."""
    rows = measurement.measure(ar_values=(4.0, 8.0), taper_values=(1.0,), alphas_deg=(4.0, 8.0), gaps=(1.0, 2.0),
                               mesh=(16, 4))
    assert len(rows) == 8
    stated = lattice_base._LLT_GE_LIFT_DIFFERENCE_PERCENT
    for row in rows:
        assert row["lattice_increment"] > 0.0
        assert abs(row["linear"]) <= stated["linear"]
        assert row["linear"] < row["nonlinear"] <= stated["nonlinear"]
    # The difference of the nonlinear solver increases with CL and decreases with the height.
    by_case = {(row["ar"], row["alpha_deg"], row["gap"]): row["nonlinear"] for row in rows}
    for ar in (4.0, 8.0):
        assert by_case[ar, 8.0, 1.0] > 1.5 * by_case[ar, 4.0, 1.0]
        assert by_case[ar, 8.0, 1.0] > 1.5 * by_case[ar, 8.0, 2.0]


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_camber_makes_the_difference_larger():
    """The stated values hold for sections without camber: with camber, both lifting lines differ more."""
    alpha = math.radians(4.0)
    h = 1.0 + 1e-9 + 0.75 * math.sin(alpha)

    def differences(alpha_l0_deg):
        aircraft = measurement.make_aircraft(8.0, 1.0)
        for section in aircraft.surfaces[0].sections:
            section.airfoil = vt.LinearAirfoil(alpha_L0=math.radians(alpha_l0_deg))
        free, near = ({solver: measurement._solve(aircraft, solver, alpha, height, (16, 4)).totals.CL
                       for solver in ("vlm", *measurement.SOLVERS)} for height in (None, h))
        gain = {solver: 100.0 * (near[solver] - free[solver]) / free["vlm"] for solver in free}
        return [gain[solver] - gain["vlm"] for solver in measurement.SOLVERS]

    stated = lattice_base._LLT_GE_LIFT_DIFFERENCE_PERCENT
    (linear, nonlinear), (cambered_linear, cambered_nonlinear) = differences(0.0), differences(-4.0)
    assert abs(linear) <= stated["linear"] < 0.5 * cambered_linear
    assert 1.5 * nonlinear < cambered_nonlinear


def test_lifting_lines_keep_the_section_lift_at_the_quarter_chord():
    """The moment about the quarter chord does not change near the ground; the lattice moves the lift aft."""
    rows = measurement.measure(ar_values=(8.0,), taper_values=(1.0, 0.5), alphas_deg=(4.0,), gaps=(1.0, 1.5),
                               mesh=(16, 4))
    for solver in measurement.SOLVERS:
        assert max(abs(row["cm"][solver]) for row in rows) < 1e-12
        assert max(map(abs, measurement.height_centres(rows, solver))) < 1e-9
    lattice = measurement.height_centres(rows, "vlm")
    assert len(lattice) == 2
    # The definition of the theory page: x_h = -dCm/dCL at constant angle of attack, in reference chords.
    first, second = rows[:2]
    expected = -100.0 * ((first["cm"]["vlm"] - second["cm"]["vlm"]) / (first["cl"]["vlm"] - second["cl"]["vlm"]))
    assert lattice[0] == pytest.approx(expected, rel=1e-12)
    assert min(lattice) > 3.0


def test_margin_of_the_lifting_lines_is_not_on_the_safe_side():
    """The Irodov margin of a lifting line is larger than that of the lattice, also above the height of the note."""
    rows = measurement.irodov_margins(gaps=(1.2, 2.5), mesh=(8, 4))
    assert [(row["name"], row["gap"]) for row in rows] == [
        (name, gap) for name, *_ in measurement.MARGIN_WINGS for gap in (1.2, 2.5)]
    low, high = measurement.margin_excess(rows)
    assert low == min(row[solver] - row["vlm"] for row in rows for solver in measurement.SOLVERS)
    assert 0.01 < low < high < 0.5
    for row in rows[:2]:  # the straight wing alone
        assert row["vlm"] < -0.03
        assert max(abs(row[solver]) for solver in measurement.SOLVERS) < 1e-9
    swept = rows[2]
    assert swept["vlm"] < 0.0 < min(swept[solver] for solver in measurement.SOLVERS)
    table = measurement.margin_table(rows)
    assert table.count("\n") == len(rows) + 1
    assert "-0.000" not in table


def test_margin_of_the_lifting_lines_can_be_too_small_with_strong_sweep():
    """With 45 deg of sweep or more, the margin of a lifting line can also be smaller than that of the lattice."""
    wings = (("45 deg", 45.0, None), ("60 deg", 60.0, None))
    low, high = measurement.margin_excess(measurement.irodov_margins(wings, gaps=(4.0,), mesh=(8, 4)))
    assert low < high < -0.001


def test_margin_text_needs_the_stated_trend(monkeypatch):
    """The text of the manual is refused when a lifting line gives the smaller margin."""
    from validation import document_numbers

    rows = [{"name": "Wing", "gap": 1.5, "vlm": -0.05, "linear": 0.0, "nonlinear": 0.01}]
    monkeypatch.setattr(measurement, "irodov_margins", lambda: rows)
    text = document_numbers._lifting_line_irodov()
    assert "| Wing | 1.5 | -0.050 | 0.000 | 0.010 |" in text
    assert "0.05 to 0.06 larger" in text
    rows[0]["linear"] = -0.06
    with pytest.raises(RuntimeError, match="margin"):
        document_numbers._lifting_line_irodov()


def test_measurement_keeps_the_device_setting():
    """The script solves on the CPU and restores the device."""
    previous = vt.gpu.get_device()
    vt.gpu.set_device("auto")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # the script hides the notes that it measures
            row, = measurement.measure((4.0,), (1.0,), (2.0,), (1.5,), mesh=(4, 2))
        assert vt.gpu.get_device() == "auto"
    finally:
        vt.gpu.set_device(previous)
    assert row["device"] == "cpu"


def test_module_text_does_not_state_the_old_claim():
    """The ground-effect module names the script and gives no typed percentage."""
    text = " ".join(ground_solver.__doc__.split())
    assert "under-predict" not in text
    assert "validation/lifting_line_ground.py" in text
    assert "refused below h_min/c = 1" in text
    assert "without camber" in text


@pytest.mark.slow
def test_stated_values_match_the_measurement():
    """The full sweep of the script gives the values of the notes."""
    rows = measurement.measure()
    assert len(rows) == (len(measurement.AR_VALUES) * len(measurement.TAPER_VALUES)
                         * len(measurement.ALPHA_VALUES_DEG) * len(measurement.GAP_RATIOS))
    assert measurement.stated_values(rows) == lattice_base._LLT_GE_LIFT_DIFFERENCE_PERCENT
