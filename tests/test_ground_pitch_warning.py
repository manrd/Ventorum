"""Checks for the pitch trend warning in ground effect."""

import numpy as np
import pytest

from ventorum.core.datatypes import FlightCondition
from ventorum.core.trust import _evaluate_aerodynamic_trust_batch, evaluate_aerodynamic_trust


def _case(solver, ar, alpha_deg, gap):
    """Set incidence [deg] and minimum clearance in chords."""
    return dict(
        solver_type=solver, AR=ar, h_over_c=gap, CL=0.8, CDi=0.03, n_chord=20,
        condition=FlightCondition(alpha=np.radians(alpha_deg), h=None if gap is None else 0.2),
    )


def _pitch_notes(trust):
    return [note for note in trust.warnings if "Fink and Lastinger" in note]


@pytest.mark.parametrize("solver", ["vlm", "panel3d", "3dp", "viscous_vlm", "viscous_panel3d"])
@pytest.mark.parametrize("ar", [1.0, 2.0, 4.0, 6.0])
def test_pitch_warning_preserves_rating(solver, ar):
    """Warn on the observed planforms. Keep the score and the drag warning."""
    case = _case(solver, ar, 15.0, 0.03)
    high = evaluate_aerodynamic_trust(**case)
    (note,) = _pitch_notes(high)
    assert "Cm" in note and "height" in note and "sign" in note
    assert any("Drag rating" in w for w in high.warnings)
    # At negative incidence the same absolute angle sets the vortex penalty.
    other = evaluate_aerodynamic_trust(**_case(solver, ar, -15.0, 0.03))
    assert not _pitch_notes(other)
    assert high.factors == other.factors
    assert high.score == other.score
    assert high.rating == other.rating


@pytest.mark.parametrize("solver", ["vlm", "panel3d"])
def test_pitch_warning_is_local_to_each_case(solver):
    """Use the actual clearance and incidence of each case in a sweep."""
    cases = [_case(solver, 4.0, alpha, gap) for alpha, gap in [
        (15.0, None), (15.0, 0.3), (15.0, 0.2), (10.0, 0.2), (7.7, 0.03),
    ]]
    results = _evaluate_aerodynamic_trust_batch(cases)
    assert [bool(_pitch_notes(t)) for t in results] == [False, False, True, False, False]
    for case, result in zip(cases, results, strict=True):
        assert result.warnings == evaluate_aerodynamic_trust(**case).warnings


@pytest.mark.parametrize("solver, ar", [("vlm", 8.0), ("panel3d", 0.0), ("linear", 1.0)])
def test_pitch_warning_scope(solver, ar):
    """Keep the warning specific to the relevant solvers and aspect ratios."""
    assert not _pitch_notes(evaluate_aerodynamic_trust(**_case(solver, ar, 15.0, 0.03)))


def test_pitch_warning_needs_incidence():
    """Do not infer high incidence from small clearance alone."""
    trust = evaluate_aerodynamic_trust(AR=2.0, solver_type="vlm", h_over_c=0.03)
    assert not _pitch_notes(trust)
