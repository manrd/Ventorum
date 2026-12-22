"""The thickness note of the thin solvers in ground effect starts below h/c 0.3."""

import pytest

from ventorum.core.trust import evaluate_aerodynamic_trust

THIN_SOLVERS = (
    "vlm",
    "viscous_vlm",
    "linear",
    "linear_llt",
    "llt",
    "nonlinear",
    "fourier",
    "viscous_llt",
)
PANEL_SOLVERS = ("panel3d", "3dp", "viscous_panel3d")
GAPS = (0.05, 0.2, 0.29, 0.31, 0.5)
THICK_SENTENCE = "At low lift, a real thick section gains less lift here, or loses lift."
THIN_LIMIT = "The ground model uses thin-wing theory without thickness or viscous effects in the gap."


def _trust(solver, gap):
    """Return the trust score of one solver at one clearance ratio."""
    return evaluate_aerodynamic_trust(
        AR=8.0, CL=0.5, CDi=0.012, solver_type=solver, h_over_c=gap, n_chord=64)


def _proximity_notes(trust):
    """Return the ground proximity warnings of a trust score."""
    return [w for w in trust.warnings
            if w.startswith("Extreme ground proximity") or w.startswith("Strong ground effect")]


def _thin_note(gap):
    """Return the expected thin-solver proximity warning at one gap ratio."""
    if gap < 0.1:
        head = f"Extreme ground proximity (h_min/c_max={gap:.3f} < 0.1)."
    else:
        head = f"Strong ground effect (h_min/c_max={gap:.3f} < 0.3)."
    return f"{head} {THIN_LIMIT} {THICK_SENTENCE}"


def _panel_note(gap):
    """Return the expected unchanged 3D panel proximity warning at one gap ratio."""
    if gap < 0.1:
        head = f"Extreme ground proximity (h_min/c_max={gap:.3f} < 0.1)."
        tail = (" Viscous effects in the gap, which this method does not model, "
                "can change the loads here.")
    else:
        head = f"Strong ground effect (h_min/c_max={gap:.3f} < 0.3)."
        tail = ""
    return (f"{head} The 3D panel method includes section thickness. It does not model viscous flow "
            f"in the gap. Check the loads with a finer mesh near the ground.{tail}")


@pytest.mark.parametrize("solver", THIN_SOLVERS)
@pytest.mark.parametrize("gap", GAPS)
def test_thin_solver_thickness_note_per_gap(solver, gap):
    """Below h/c 0.3 the thin solvers say what a thick section does at low lift."""
    trust = _trust(solver, gap)
    notes = _proximity_notes(trust)
    if gap < 0.3:
        assert notes == [_thin_note(gap)]
        assert notes[0].endswith(THICK_SENTENCE)
    else:
        assert notes == []


@pytest.mark.parametrize("solver", PANEL_SOLVERS)
@pytest.mark.parametrize("gap", GAPS)
def test_panel_solver_text_is_unchanged(solver, gap):
    """The 3D panel solvers do not get the thin-solver thickness note."""
    trust = _trust(solver, gap)
    notes = _proximity_notes(trust)
    if gap < 0.3:
        assert notes == [_panel_note(gap)]
        assert "loses lift" not in notes[0]
        assert THICK_SENTENCE not in notes[0]
    else:
        assert notes == []


@pytest.mark.parametrize("solver", (*THIN_SOLVERS, *PANEL_SOLVERS))
@pytest.mark.parametrize("gap, penalty", [(0.05, 0.45), (0.2, 0.20), (0.29, 0.20),
                                          (0.3, 0.0), (0.31, 0.0), (0.5, 0.0)])
def test_ground_proximity_penalty_does_not_change(solver, gap, penalty):
    """The warning sentence does not change the ground proximity penalty."""
    trust = _trust(solver, gap)
    assert trust.factors["ground_proximity"] == penalty
    assert bool(_proximity_notes(trust)) == (gap < 0.3)
