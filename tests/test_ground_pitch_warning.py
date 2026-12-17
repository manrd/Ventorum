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
@pytest.mark.parametrize("gap", [0.03, 0.2])
@pytest.mark.parametrize("batch", [False, True], ids=["single", "batch"])
def test_pitch_warning_preserves_rating(solver, ar, gap, batch):
    """Keep the trust values at both small and moderate clearances."""
    # At negative incidence the same absolute angle sets the vortex penalty.
    cases = [_case(solver, ar, alpha, gap) for alpha in (15.0, -15.0)]
    if batch:
        high, other = _evaluate_aerodynamic_trust_batch(cases)
    else:
        high, other = [evaluate_aerodynamic_trust(**case) for case in cases]
    (note,) = _pitch_notes(high)
    assert "Cm" in note and "height" in note and "sign" in note
    assert any("Drag rating" in w for w in high.warnings) == (gap == 0.03)
    assert not _pitch_notes(other)
    assert high.score == other.score
    assert high.factors == other.factors
    assert high.rating == other.rating
    assert high.drag_rating == other.drag_rating
    assert high.uncertainty_CL == other.uncertainty_CL
    assert high.uncertainty_CDi == other.uncertainty_CDi
    assert high.uncertainty_LD == other.uncertainty_LD


@pytest.mark.parametrize("solver", ["vlm", "panel3d"])
def test_pitch_warning_is_local_to_each_case(solver):
    """Check the warning limits in a sweep and in individual calls."""
    # Aspect ratio, incidence [deg], clearance in chords, expected warning.
    samples = [
        (4.0, 15.0, None, False),
        (4.0, 15.0, 0.3, False),
        (4.0, 15.0, np.nextafter(0.3, 0.0), True),
        (4.0, 15.0, 0.2, True),
        (4.0, 10.0, 0.2, False),
        (4.0, np.nextafter(10.0, np.inf), 0.2, True),
        (4.0, 7.7, 0.03, False),
        (0.0, 15.0, 0.2, False),
        (6.0, 15.0, 0.2, True),
        (np.nextafter(6.0, np.inf), 15.0, 0.2, False),
    ]
    cases = [_case(solver, ar, alpha, gap) for ar, alpha, gap, _ in samples]
    results = _evaluate_aerodynamic_trust_batch(cases)
    for case, result, (_, _, _, expected) in zip(cases, results, samples, strict=True):
        assert bool(_pitch_notes(result)) == expected
        assert result.warnings == evaluate_aerodynamic_trust(**case).warnings


@pytest.mark.parametrize("solver, ar", [("vlm", 8.0), ("panel3d", 0.0), ("linear", 1.0)])
def test_pitch_warning_scope(solver, ar):
    """Keep the warning specific to the relevant solvers and aspect ratios."""
    assert not _pitch_notes(evaluate_aerodynamic_trust(**_case(solver, ar, 15.0, 0.03)))


def test_pitch_warning_needs_incidence():
    """Do not infer high incidence from small clearance alone."""
    trust = evaluate_aerodynamic_trust(AR=2.0, solver_type="vlm", h_over_c=0.03)
    assert not _pitch_notes(trust)
