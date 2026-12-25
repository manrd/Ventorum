# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""The rating of a score at exactly a limit: HIGH from 0.85, MODERATE from 0.65 and LOW from 0.40, as in the manual."""

import itertools
import re
from fractions import Fraction
from pathlib import Path

import pytest

from ventorum.core import trust as tr
from ventorum.core.datatypes import TrustScore
from ventorum.unsteady import derivatives, response
from ventorum.viscous import strip_ibl

PACKAGE = Path(tr.__file__).resolve().parents[1]
#: Scores of 0.40 with round-off. The sum of the first penalties is 0.6000000000000001. The round-off of
#: ``sum`` depends on the Python version.
AT_LOW = (1.0 - (0.20 + 0.40), 1.0 - (0.25 + 0.15 + 0.20), 1.0 - (0.35 + 0.25), 0.40, 0.40 + 1e-16)


def _manual(score):
    """Return the rating of the manual for an exact score."""
    return next((name for limit, name in (("0.85", "HIGH"), ("0.65", "MODERATE"), ("0.40", "LOW"))
                 if score >= Fraction(limit)), "UNRELIABLE")


def _trust(*penalties, **extra):
    """Return a score with these penalties [-]."""
    factors = {f"rule {i}": value for i, value in enumerate(penalties)}
    score = 1.0 - sum(penalties)
    return TrustScore(score=score, rating=tr._rating_from_score(score), factors={**factors, **extra})


def test_a_strong_ground_effect_with_a_saw_tooth_is_low():
    """The penalties are 0.20 and 0.40. Regression: the rating was UNRELIABLE, because the sum has round-off."""
    stats = {"max_local_cl": 0.5, "max_alpha_eff_deg": 4.0, "sign_change_run": 5}
    trust = tr.evaluate_aerodynamic_trust(AR=8.0, CL=0.5, CDi=0.01, solver_type="vlm", h_over_c=0.2, n_chord=64,
                                          n_panels=64, spanwise_stats=stats)
    assert (trust.factors["ground_proximity"], trust.factors["numerical"]) == (0.20, 0.40)
    assert trust.score == pytest.approx(0.40, abs=1e-15)
    assert trust.rating == "LOW"


@pytest.mark.parametrize("score", AT_LOW)
def test_the_round_off_of_a_sum_does_not_change_the_rating(score):
    assert min(AT_LOW) < 0.40
    assert tr._rating_from_score(score) == "LOW"


def test_each_sum_of_penalties_gets_the_rating_of_the_exact_sum():
    """All sums of up to four penalties of the rules, in each order of the code."""
    values = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60)
    limits = 0
    for size in (1, 2, 3, 4):
        for penalties in itertools.product(values, repeat=size):
            exact = 1 - sum(Fraction(str(value)) for value in penalties)
            assert tr._rating_from_score(max(0.0, 1.0 - sum(penalties))) == _manual(max(exact, 0)), penalties
            limits += exact in (Fraction("0.85"), Fraction("0.65"), Fraction("0.40"))
    assert limits > 20


@pytest.mark.parametrize("score, rating", [(0.85, "HIGH"), (0.8499999, "MODERATE"), (0.65, "MODERATE"), (0.6499999, "LOW"),
                                           (0.40, "LOW"), (0.3999999, "UNRELIABLE"), (float("nan"), "UNRELIABLE")])
def test_a_score_below_a_limit_keeps_the_lower_rating(score, rating):
    """The rounding removes round-off only. A score that is one part in ten million too low stays below the limit."""
    assert tr._rating_from_score(score) == rating


@pytest.mark.parametrize("score", AT_LOW)
def test_the_steps_of_one_band_use_the_same_limit(score):
    """A score of 0.40 with round-off is LOW, so one band lower is UNRELIABLE with the score of an exact 0.40."""
    factors = {}
    lower = tr._lower_rating_one_step(score, factors, "step")
    assert lower == pytest.approx(tr._lower_rating_one_step(0.40, {}, "step"), abs=1e-15)
    assert lower == tr._lower_band_keep_order(score) == pytest.approx(0.40 * 0.40 / 0.65, abs=1e-15)
    assert factors["step"] == score - lower
    assert tr._rating_from_score(lower) == "UNRELIABLE"
    # The same for the limits of the other bands.
    assert tr._lower_rating_one_step(0.85 - 1e-16 - 1e-16, {}, "step") == 0.65
    assert tr._lower_band_keep_order(0.65 - 1.2e-16) == 0.40


def _reverse_flow_pair(cl, h_over_c):
    """Return the trust of a 3D panel wing without and with a strip of reverse flow (pressure Kutta condition)."""
    case = dict(AR=8.0, CL=cl, CDi=0.01, n_panels=80, n_chord=80, solver_type="panel3d", h_over_c=h_over_c)
    return tr.evaluate_aerodynamic_trust(**case), tr.evaluate_aerodynamic_trust(**case, reverse_flow_strips=(79,))


def _flagged_polar_pair(cl, h_over_c):
    """Return the trust of a viscous coupling without and with a strip that reads a two-solution flag."""
    ratio = cl / 1.5
    polar = dict(n_strips=80, n_tabulated=80, n_out_of_table=0, max_excess_deg=0.0, n_past_stall=int(ratio > 1.0),
                 stall_ratio=ratio, peak_cl=cl, cl_max_at_peak=1.5, all_with_stall=True)
    case = dict(AR=8.0, CL=cl, CDi=0.01, n_panels=80, n_chord=80, solver_type="viscous_panel3d", h_over_c=h_over_c)
    flag = {"flagged_reads": 4, "hard_span": 0.0, "hard_lift": 0.0, "note": "A strip reads a flagged angle."}
    return (tr.evaluate_aerodynamic_trust(**case, polar=polar),
            tr.evaluate_aerodynamic_trust(**case, polar={**polar, "two_solution": flag}))


def _hysteresis_pair(cl, h_over_c):
    """Return the trust of a lifting line without and with a second converged solution near the first one."""
    clear = tr.evaluate_aerodynamic_trust(AR=40.0, CL=cl, CDi=0.01, n_panels=80, solver_type="nonlinear", h_over_c=h_over_c)
    near = {"spread": {"CL": 1e-4}, "limits": {"CL": 0.01}, "unreliable": False, "rating": "MODERATE"}
    return clear, tr._apply_two_solution_trust(clear, near, cl, 0.01, None)


@pytest.mark.parametrize("pair", [_reverse_flow_pair, _flagged_polar_pair, _hysteresis_pair])
def test_a_rule_of_one_band_keeps_the_order_of_the_scores(pair):
    """The rules of two solutions and of reverse flow never give a better result the lower score.

    The stall rule and the ground rule give the scores before the step.
    Regression: every LOW score became 0, but an UNRELIABLE score did not
    change. A LOW result thus ended below an UNRELIABLE one, with wider
    uncertainty bands.
    """
    order = tr.TRUST_RATING_ORDER
    pairs = [pair(cl, h) for h in (None, 0.2, 0.05) for cl in (0.5, *(1.21 + 0.03 * i for i in range(28)))]
    pairs.sort(key=lambda two: two[0].score)
    assert {clear.rating for clear, _ in pairs} >= {"UNRELIABLE", "LOW", "MODERATE"}
    scores = [flagged.score for _, flagged in pairs]
    assert all(low <= high + 1e-15 for low, high in zip(scores, scores[1:]))
    for clear, flagged in pairs:
        assert flagged.rating == order[max(0, order.index(clear.rating) - 1)]
        name = next(iter(set(flagged.factors) - set(clear.factors)), None)
        change = clear.score - flagged.score
        assert change == pytest.approx(0.0 if name is None else flagged.factors[name], abs=1e-15)
        assert clear.score == 0.0 or change > 0.0


def test_a_later_penalty_gives_the_rating_of_the_manual():
    """The functions that add a penalty to a finished score: branches, no convergence, history and separation."""
    for first in (0.05, 0.10, 0.15, 0.20, 0.25):
        for second in (0.0, 0.05, 0.10, 0.20):
            start = Fraction(str(first)) + Fraction(str(second))
            branch = tr._apply_post_stall_branch_trust(_trust(first, second), 0.5, 0.01, 0.02)
            assert branch.rating == _manual(1 - start - Fraction("0.35"))
            failed = tr.cap_nonconvergence_trust(_trust(first, second), 0.5, 0.01, 0.02)
            assert failed.rating == _manual(1 - start - Fraction("0.55"))


def test_one_function_turns_a_score_into_a_rating():
    """No other module compares a score with the limits, so all results have the same rule."""
    for path in sorted(PACKAGE.rglob("*.py")):
        if path.name != "trust.py":
            assert not re.search(r"RATING_SCORE_(HIGH|MODERATE|LOW)", path.read_text(encoding="utf-8")), path
    assert derivatives._rating_from_score is response._rating_from_score is tr._rating_from_score
    assert strip_ibl.trust is tr
