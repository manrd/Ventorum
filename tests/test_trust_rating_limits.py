# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""The rating of a score at exactly a limit: HIGH from 0.85, MODERATE from 0.65 and LOW from 0.40, as in the manual."""

import itertools
import math
import re
import warnings
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import ventorum as vt
from ventorum.core import trust as tr
from ventorum.core.datatypes import TrustScore
from ventorum.unsteady import derivatives, response
from ventorum.unsteady.dynamic_stall import LOCAL_MACH_NOTE, NOT_CONVERGED_NOTE
from ventorum.viscous import strip_ibl
from ventorum.viscous.alpha_correction import solve_viscous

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


#: Drag coefficients [-] of the states below: induced and total.
DRAG = (0.02, 0.035)


def _finished_states(solver):
    """Yield the lift coefficient [-] and the trust of finished steady states with all combinations of the flags.

    The mesh sets the score of the error model. The other flags are the
    ground (also the drag limit of a small clearance), sideslip, stall, no
    convergence, two solutions of a polar at both levels, reverse flow at a
    trailing edge and an ill-conditioned matrix.
    """
    viscous, panel = solver.startswith("viscous"), solver.endswith("panel3d")
    flags = (None, 0.0, 0.4) if viscous else (None,)
    for n, ground, cl, converged, beta, hard, reverse, condition_number in itertools.product(
            (8, 24, 80), ((None, None), (0.25, 0.25), (0.09, 0.08)), (0.4, 1.3, 1.6), (True, False), (0.0, 0.12),
            flags, (None, (3,)) if panel else (None,), (None, 1e13) if solver.endswith("vlm") else (None,)):
        ratio = cl / 1.5
        polar = dict(n_strips=80, n_tabulated=80, n_out_of_table=0, max_excess_deg=0.0, n_past_stall=int(ratio > 1.0),
                     stall_ratio=ratio, peak_cl=cl, cl_max_at_peak=1.5, all_with_stall=True)
        if hard is not None:
            polar["two_solution"] = {"flagged_reads": 4, "hard_span": hard, "hard_lift": hard, "note": "A flagged angle."}
        yield cl, tr.evaluate_aerodynamic_trust(
            AR=8.0, CL=cl, CDi=DRAG[0], CD_total=DRAG[1], n_panels=n, n_chord=n, solver_type=solver, converged=converged,
            condition=vt.FlightCondition(V_inf=30.0, alpha=0.07, beta=beta), h_over_c=ground[0], te_clearance=ground[1],
            polar=polar if viscous else None, reverse_flow_strips=reverse, condition_number=condition_number)


def _in_place(rule, cl, trust):
    """Apply a rule that changes the trust of a history in place to a copy of *trust*."""
    copy = trust.clone()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rule(copy, SimpleNamespace(CL=cl, CDi=DRAG[0], CD_total=DRAG[1]))
    return copy


def _branch(cl, trust):
    return tr._apply_post_stall_branch_trust(trust, cl, *DRAG)


def _no_convergence(cl, trust):
    return tr.cap_nonconvergence_trust(trust, cl, *DRAG)


def _refinement(residual):
    return lambda cl, trust: tr.cap_refinement_trust(trust, residual, 1e-8, cl, *DRAG)


def _second_solution(unreliable):
    comparison = {"unreliable": unreliable, "rating": "UNRELIABLE" if unreliable else "MODERATE"}
    return lambda cl, trust: tr._apply_two_solution_trust(trust, comparison, cl, *DRAG)


def _separation(cl, trust):
    totals = SimpleNamespace(trust=trust, CL=cl, CDi=DRAG[0], CD_total=DRAG[1])
    strip_ibl._separation_trust(totals, np.array([True]))
    return totals.trust


def _stall_in_the_history(peak):
    def rule(cl, trust):
        return derivatives._build_unsteady_trust(
            trust, n_chord=16, dx_te_ratio=np.ones(1), k_values=np.zeros(1), wake_chords=10.0,
            history_time=np.array([0.0, 1.0]), strip_cl=np.array([[0.3], [peak]]),
            base_totals=SimpleNamespace(CL=cl, CDi=DRAG[0], CD_total=DRAG[1]))[0]
    return rule


def _local_mach(mach):
    return lambda cl, trust: _in_place(
        lambda copy, totals: derivatives._apply_local_mach_trust(copy, [], totals, mach, 0.5), cl, trust)


def _strip_notes(*notes):
    return lambda cl, trust: _in_place(
        lambda copy, totals: response._add_viscous_notes(copy, [], [f"{note} x" for note in notes], totals, 0.32), cl, trust)


#: The rules that change a finished trust, in each order of the code: the viscous coupling (float32 refinement, then
#: the branch search and the hysteresis pass), the lifting line (one or two pairs of solutions), the strip layers on
#: the panels (separation, then the refinement), and the histories of the lattice and of the panels.
LATER_RULES = [
    *[(solver, rules) for solver in ("viscous_llt", "viscous_vlm", "viscous_panel3d") for rules in (
        [_refinement(1e-5), _branch, _branch], [_refinement(1e-2), _branch], [_branch])],
    ("nonlinear", [_second_solution(False), _second_solution(True)]),
    ("nonlinear", [_second_solution(True)]),
    ("viscous_panel3d", [_separation, _refinement(1e-5)]),
    ("vlm", [_stall_in_the_history(1.4), _local_mach(0.32), _strip_notes(LOCAL_MACH_NOTE, NOT_CONVERGED_NOTE)]),
    ("vlm", [_stall_in_the_history(1.8), _strip_notes(NOT_CONVERGED_NOTE)]),
    ("vlm", [_strip_notes(LOCAL_MACH_NOTE)]),
    ("panel3d", [_no_convergence, _refinement(1e-5), _local_mach(0.32)]),
    ("panel3d", [_refinement(1e-2), _local_mach(0.32)]),
]


@pytest.mark.parametrize("solver, rules", LATER_RULES)
def test_a_later_rule_never_improves_a_finished_trust(solver, rules):
    """A rule on a finished trust never gives a higher score, a higher rating or a narrower band.

    Regression: the branch rule built the score again from the factors. After
    the step of one rating band the new score was higher. The stall rule of a
    history gave an ill-conditioned lattice, which is UNRELIABLE, the rating
    of its score. The separation rule lost the drag band of a small ground
    clearance.
    """
    order = tr.TRUST_RATING_ORDER.index
    states = list(_finished_states(solver))
    changed = 0
    for cl, trust in states:
        for rule in rules:
            new = rule(cl, trust)
            assert new.score <= trust.score
            assert order(new.rating) <= order(trust.rating)
            assert order(new.rating) <= order(tr._rating_from_score(new.score))
            for band in ("uncertainty_CL", "uncertainty_CDi", "uncertainty_LD"):
                assert getattr(new, band) >= getattr(trust, band), band
            assert new._drag_limited == trust._drag_limited
            changed += new.score < trust.score
            trust = new
    assert changed > len(states) // 8


def test_the_branch_rule_after_a_flagged_polar_does_not_raise_the_score():
    """One real solve: a polar with two solutions gives the step, and the hysteresis pass then finds two branches.

    Regression: with the second flag the score rose from 0.293 to 0.467, and
    the bands became narrower.
    """
    angles = np.radians(np.arange(-20.0, 41.0))
    lift = np.where(angles <= np.radians(12.0), 6.3 * angles, 0.5)
    flagged = np.array([None] * len(angles), dtype=object)
    flagged[(np.degrees(angles) >= 3.0) & (np.degrees(angles) <= 20.0)] = "MODERATE"
    polar = vt.TabulatedAirfoil(alpha=angles, Cl_data=lift, Cd_data=np.full_like(lift, 0.01), two_solution_rating=flagged)
    wing = vt.LiftingSurface(semi_span=4.0, sections=[vt.WingSection(y_frac=y, chord=1.0, airfoil=polar) for y in (0.0, 1.0)])
    settings = vt.SolverSettings(solver_type="vlm", n_panels=16, n_chord=1)
    conditions = [vt.FlightCondition(V_inf=30.0, alpha=math.radians(a)) for a in range(6, 21, 2)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain, both = (solve_viscous(wing, conditions, settings, polar, model="llt", hysteresis=hysteresis, max_iter=80)
                       for hysteresis in (False, True))
    second = 0
    for first, result in zip(plain, both):
        old, new = first.totals.trust, result.totals.trust
        assert result.totals.CL == pytest.approx(first.totals.CL, abs=1e-12)
        assert "two_solution_rating" in old.factors
        second += new.factors["post_stall_branch"] > old.factors["post_stall_branch"]
        assert new.score <= old.score
        for band in ("uncertainty_CL", "uncertainty_CDi", "uncertainty_LD"):
            assert getattr(new, band) >= getattr(old, band), band
        assert new.rating == "UNRELIABLE" == tr._rating_from_score(new.score)
    assert second >= 2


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
    """No other module compares a score with the limits or adds the factors to a score, so all results have the same rule."""
    for path in sorted(PACKAGE.rglob("*.py")):
        if path.name != "trust.py":
            text = path.read_text(encoding="utf-8")
            assert not re.search(r"RATING_SCORE_(HIGH|MODERATE|LOW)", text), path
            assert '!= "error_model"' not in text, path
    assert derivatives._later_score is response._later_score is tr._later_score
    assert strip_ibl.trust is tr
