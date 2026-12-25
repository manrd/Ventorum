# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests of the 90 deg limit on the strip corrections of the coupling by angle-of-attack correction.

A final state with a correction of 90 deg or more on a strip closes the strip
equations, but the coupling reports it as not converged. The limit does not
change the iteration: the tests compare each case with the same solve without
the limit, to the bit. An attached wing with a polar table that is too short is
an exception: it keeps its result with the rating UNRELIABLE. In the
two-variable mode the correction of a strip is its largest turn on the chord.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.core import trust as trust_rules
from ventorum.core.datatypes import (
    Aircraft,
    FlightCondition,
    LiftingSurface,
    LinearAirfoil,
    SolverSettings,
    TabulatedAirfoil,
    WingSection,
)
from ventorum.viscous import alpha_correction
from ventorum.viscous.alpha_correction import solve_viscous

MODELS = ("vlm", "llt", "panel3d")
#: The vortex lattice with two variables on each strip.
TWO_MODES = "vlm two-variable"
COUPLINGS = (*MODELS, TWO_MODES)
TOLERANCE = 1e-6
NOT_CONVERGED = "The alpha-correction coupling did not converge"


def _table(name: str, deg: np.ndarray, lift: np.ndarray, moment: float = 0.0) -> TabulatedAirfoil:
    """Return a polar with the lift *lift* [-] at the angles *deg* [deg] and the constant moment *moment* [-]."""
    return TabulatedAirfoil(name=name, alpha=np.radians(deg), Cl_data=lift,
                            Cd_data=0.01 + 0.5 * np.sin(np.radians(deg)) ** 2, Cm_data=np.full(len(deg), moment), Re=1e6)


def _plateau(end: float) -> TabulatedAirfoil:
    """Return a polar from -end to end [deg] with a constant lift of 0.9 past the stall."""
    deg = np.arange(-end, end + 1.0, 2.0)
    return _table("plateau", deg, np.clip(2.0 * np.pi * np.radians(deg), -0.9, 0.9))


def _no_lift(moment: float = 0.0) -> TabulatedAirfoil:
    """Return a polar from -180 to 180 deg without lift, with the constant moment *moment* [-]."""
    return _table("no lift", np.array([-180.0, 0.0, 180.0]), np.zeros(3), moment)


def _drop(level: float) -> TabulatedAirfoil:
    """Return a polar from -180 to 180 deg with the constant lift *level* [-] past a stall at 10 deg."""
    deg = np.unique(np.r_[np.arange(-180.0, 181.0, 10.0), -14.0, 14.0])
    lift = np.where(np.abs(deg) <= 10.0, 2.0 * np.pi * np.radians(deg), np.sign(deg) * level)
    return _table("drop", deg, lift)


def _flat_plate() -> TabulatedAirfoil:
    """Return a polar from -180 to 180 deg: attached to 14 deg, then proportional to sin(2 alpha)."""
    deg = np.arange(-180.0, 181.0, 2.0)
    angle = np.radians(deg)
    attached = 1.0 / (1.0 + np.exp(np.abs(deg) - 14.0))
    return _table("flat plate", deg, attached * 6.0 * angle + (1.0 - attached) * 1.05 * np.sin(2.0 * angle))


def _stalling(start: float, moment: float = 0.0) -> TabulatedAirfoil:
    """Return a polar from *start* to 30 deg: zero lift at -3 deg, the lift maximum at 12 deg, then a constant lift."""
    deg = np.arange(start, 31.0)
    return _table(f"from {start:g} deg", deg, np.where(deg <= 12.0, 5.5 * np.radians(deg + 3.0), 0.9), moment)


def _cut(polar: TabulatedAirfoil, start: float, end: float) -> TabulatedAirfoil:
    """Return the part of a polar from *start* to *end* [deg]."""
    deg = np.degrees(polar.alpha)
    use = (deg > start - 1e-6) & (deg < end + 1e-6)
    return _table(f"{polar.name}, {start:g} to {end:g} deg", deg[use], polar.Cl_data[use])


#: A case just below the limit for each coupling: polar and angle of attack [deg].
#: The largest correction is 88.95 deg (vlm), 88.93 deg (llt), 88.1 deg (panel3d) and 87.8 deg (two variables).
BELOW = {"vlm": (_plateau(20.0), 62.0), "llt": (_plateau(20.0), 62.0), "panel3d": (_no_lift(), 20.0),
         TWO_MODES: (_no_lift(-0.3), 40.0)}
#: Cases above the limit: the polar reads are outside the table.
OUTSIDE = {"vlm": (_plateau(20.0), 66.0), "llt": (_plateau(20.0), 66.0), "panel3d": (_plateau(20.0), 58.0),
           TWO_MODES: (_plateau(20.0), 66.0)}
#: Cases above the limit: the polar reads are inside a table from -180 to 180 deg. With two
#: variables the uniform turn is 71.7 deg, and the largest turn on the chord is 95.1 deg.
INSIDE = {"vlm": (_plateau(180.0), 66.0), "llt": (_plateau(180.0), 66.0), "panel3d": (_no_lift(), 46.0),
          TWO_MODES: (_no_lift(-0.3), 44.0)}


def _case(model: str, twist: float = 0.0) -> tuple[LiftingSurface, SolverSettings]:
    """Return a rectangular wing with the root twist [deg] and a small mesh."""
    shape = "0012" if model == "panel3d" else None
    wing = LiftingSurface(name="Wing", semi_span=4.0, sections=[
        WingSection(y_frac=0.0, chord=1.0, twist=np.radians(twist), shape=shape),
        WingSection(y_frac=1.0, chord=1.0, shape=shape),
    ])
    return wing, SolverSettings(n_panels=4, n_chord={"vlm": 4, "llt": 1, "panel3d": 10}[model])


def _solve(model: str, polar: TabulatedAirfoil, alpha, *, twist: float = 0.0, h: float | None = None,
           settings: dict | None = None, **options):
    """Solve one angle [deg] or a list of angles without the runtime warnings."""
    if model == TWO_MODES:
        model, options["decambering"] = "vlm", "two_variable"
    wing, mesh = _case(model, twist)
    for name, value in (settings or {}).items():
        setattr(mesh, name, value)
    single = np.isscalar(alpha)
    conditions = [FlightCondition(V_inf=30.0, alpha=np.radians(a), h=h) for a in np.atleast_1d(alpha)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return solve_viscous(wing, conditions[0] if single else conditions, mesh, polar, model=model,
                             tol=TOLERANCE, **options)


def _without_limit(monkeypatch, *args, **kwargs):
    """Solve a case with the limit switched off."""
    with monkeypatch.context() as patch:
        patch.setattr(alpha_correction, "_CORRECTION_LIMIT", np.inf)
        return _solve(*args, **kwargs)


def _turn(result) -> np.ndarray:
    """Return the absolute correction [rad] of each strip. With two variables it is the largest turn on the chord."""
    turn = np.abs(result.details["delta"])
    return turn + 0.5 * np.abs(result.details["delta2"]) if "delta2" in result.details else turn


def _largest(result) -> float:
    """Return the largest absolute correction [deg]."""
    return float(np.degrees(np.max(_turn(result))))


def _assert_same_solution(result, reference) -> None:
    """Check that two results have the same iteration and the same loads, to the bit."""
    assert result.iterations == reference.iterations
    assert result.residual_history == reference.residual_history
    for name in ("CL", "CDi", "CDp", "CD_total", "CY", "Cl", "Cm", "Cn"):
        assert getattr(result.totals, name) == getattr(reference.totals, name), name
    for name in ("delta", "delta2", "alpha_eff", "gamma", "cp", "cm_inviscid", "cm_expected", "cm_viscous",
                 "post_stall_strips", "outside_table_strips"):
        if name in reference.details:
            np.testing.assert_array_equal(result.details[name], reference.details[name], err_msg=name)
    for strip, other in zip(result.spanwise, reference.spanwise):
        for name in ("Cl", "Cm_section", "Cd_profile", "alpha_eff"):
            np.testing.assert_array_equal(getattr(strip, name), getattr(other, name), err_msg=name)


def _assert_refused(result) -> None:
    """Check the report of a state above the limit."""
    size = _turn(result)
    count = int(np.count_nonzero(size >= 0.5 * np.pi))
    assert count > 0
    assert result.converged is False
    # The strip equations are closed: only the limit refuses the state.
    assert result.residual_history[-1] < TOLERANCE
    notes = [note for note in result.details["notes"] if note.startswith(NOT_CONVERGED)]
    assert len(notes) == 1
    assert f"{count} of {size.size} strips have a correction of 90 deg or more" in notes[0]
    assert f"(largest {np.degrees(size.max()):.1f} deg)" in notes[0]
    # The rule of a solve that did not converge: a trust penalty, finite
    # loads of the last iterate and no branch verdict.
    assert notes[0] in result.totals.trust.warnings
    assert result.totals.trust.factors["numerical"] >= trust_rules.NONCONVERGENCE_PENALTY
    assert np.isfinite([result.totals.CL, result.totals.CD_total, result.totals.Cm]).all()
    assert result.details["non_unique"] is False
    assert "branches" not in result.details


def _refuse(state, delta, stalled, outside, width=None, surfaces=None) -> bool:
    """Apply the limit to the corrections [rad] of one surface of equal strips, or of the given surfaces."""
    delta = np.asarray(delta, dtype=float)
    return alpha_correction._refuse_large_correction(
        state, delta, np.array(stalled, bool), np.array(outside, bool),
        np.ones(delta.size) if width is None else np.asarray(width, dtype=float),
        [slice(0, delta.size)] if surfaces is None else surfaces)


@pytest.mark.parametrize(("size", "refused"), [
    (np.nextafter(0.5 * np.pi, 0.0), False), (0.5 * np.pi, True), (-0.5 * np.pi, True), (np.nan, False)])
def test_the_limit_includes_90_deg_exactly(size, refused):
    """A correction of exactly 90 deg is refused in both directions."""
    state = {"converged": True}
    inside = np.zeros(3, dtype=bool)
    assert _refuse(state, [0.1, size, 0.2], inside, inside) is refused
    assert state["converged"] is not refused


@pytest.mark.parametrize(("converged", "post", "outside", "kept"), [
    (True, [0, 0, 0, 0], [0, 0, 1, 1], True),    # two held tip strips, half of the span inside
    (True, [0, 0, 0, 0], [0, 1, 1, 1], False),   # the table does not describe most of the wing
    (True, [1, 0, 0, 0], [0, 0, 0, 1], False),   # another strip is past the stall
    (True, [0, 0, 0, 0], [0, 0, 1, 0], False),   # the large correction is on a strip inside its table
    (False, [0, 0, 0, 0], [0, 0, 1, 1], False),  # the strip equations are not closed
])
def test_only_held_strips_of_an_attached_wing_are_an_exception(converged, post, outside, kept):
    """The limit keeps a closed attached state whose large corrections are only on held strips."""
    state = {"converged": converged}
    refused = _refuse(state, [0.0, 0.1, 0.2, -3.0], post, outside)
    assert refused is not kept
    assert ("short_table" in state) is kept and ("large_correction" in state) is not kept
    assert state["converged"] is kept


@pytest.mark.parametrize(("outside", "width", "surfaces", "kept"), [
    ([0, 1, 1, 1], [6, 1, 2, 2], [slice(0, 4)], True),                 # three of four strips on 5/11 of the span
    ([0, 0, 0, 1], [1, 1, 1, 4], [slice(0, 4)], False),                # one of four strips on 4/7 of the span
    ([0, 1, 1], [0.3, 0.1, 0.2], [slice(0, 3)], True),                 # one half of the span: 0.4999999999999999
    ([0, 0, 1, 1], [1, 1, 1, 1], [slice(0, 2), slice(2, 4)], False),   # all strips of the second surface
    ([1, 1, 1, 0, 0, 1], [1] * 6, [slice(0, 2), slice(2, 6)], True),   # the first surface has no strip above the limit
])
def test_the_share_of_held_strips_is_the_span_of_each_surface(outside, width, surfaces, kept):
    """The held strips can take one half of the span of each surface that has a strip above the limit."""
    state = {"converged": True}
    delta = np.zeros(len(outside))
    delta[-1] = -3.0
    assert _refuse(state, delta, np.zeros(len(outside)), outside, width, surfaces) is not kept
    assert state["converged"] is kept


@pytest.mark.parametrize("model", ["vlm", "llt"])
def test_a_tail_does_not_keep_a_wing_outside_its_table(model):
    """A wing whose strips are all outside the table is refused, also when a tail reads inside its table.

    Regression: the strips of all surfaces counted together. The tail has as many
    strips as the wing, so one half of the strips read inside a table.
    """
    wing, settings = _case(model)
    settings.n_panels = 20
    tail = LiftingSurface(name="Tail", semi_span=1.5, position=np.array([5.0, 0.0, 0.5]), sections=[
        WingSection(y_frac=0.0, chord=0.7), WingSection(y_frac=1.0, chord=0.7)])
    condition = FlightCondition(V_inf=30.0, alpha=np.radians(2.0))
    polars = {"Wing": _stalling(4.0), "Tail": _stalling(-15.0)}
    results = []
    for aircraft, table in ((Aircraft(name="wing and tail", surfaces=[wing, tail]), polars), (wing, polars["Wing"])):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results.append(solve_viscous(aircraft, condition, settings, table, model=model, tol=TOLERANCE))
    both, alone = results
    held = both.details["outside_table_strips"]
    assert held[:40].all() and not held[40:].any() and held.size == 80
    for result in (both, alone):
        _assert_refused(result)


@pytest.mark.parametrize("n_panels", [10, 40])
@pytest.mark.parametrize("model", ["vlm", "llt"])
def test_the_verdict_for_a_short_table_does_not_depend_on_the_strip_count(model, n_panels):
    """More than one half of the strips, but less than one half of the span, hold the end value.

    The strips of the cosine mesh are narrow at the tips, where the wing is
    outside its table.
    """
    result = _solve(model, _stalling(3.0), 4.0, settings={"n_panels": n_panels})
    held = result.details["outside_table_strips"]
    assert np.mean(held) > 0.5 and np.average(held, weights=result.details["lattice"].width) < 0.45
    assert _largest(result) > 90.0 and result.converged


@pytest.mark.parametrize(("polar", "angle", "past"), [
    (_flat_plate(), 10.0, False),
    (_flat_plate(), 15.0, True),                        # on the falling part
    (_flat_plate(), 30.0, True),                        # the lift rises again after the stall
    (_flat_plate(), 100.0, True),
    (_flat_plate(), 170.0, True),                       # reverse flow: a rising lift from the zero at 180 deg
    (_flat_plate(), -10.0, False),
    (_flat_plate(), -30.0, True),
    (_cut(_flat_plate(), 4.0, 60.0), 8.0, False),       # the table starts above the zero-lift angle
    (_cut(_flat_plate(), 4.0, 60.0), 30.0, True),
    (_cut(_flat_plate(), 4.0, 60.0), 70.0, True),       # the end value past the stall
    (_cut(_flat_plate(), 4.0, 10.0), 70.0, False),      # the end value of a table that stops before the stall
    (_cut(_flat_plate(), 8.0, 60.0), -100.0, False),    # the lift minimum of this table is the dip after the stall
    (_cut(_flat_plate(), -60.0, -8.0), 100.0, False),
    (_cut(_flat_plate(), -20.0, 10.0), -100.0, True),   # the end value past the negative stall
    (_cut(_flat_plate(), 4.0, 180.0), 8.0, False),      # the only zero of this table is in reverse flow
    (_cut(_flat_plate(), -180.0, -4.0), -8.0, False),
    (_cut(_flat_plate(), -180.0, -4.0), -30.0, True),
    (_plateau(20.0), 15.0, True),                       # a constant lift past the maximum
    (_plateau(20.0), 7.0, False),
    (LinearAirfoil(), 70.0, False),                     # no table: the slope decides
])
def test_a_strip_is_past_the_stall_when_the_lift_falls_before_its_angle(polar, angle, past):
    """The lift curve from the zero-lift angle to the angle of the strip decides, not only the local slope."""
    angles = np.radians([angle])
    slope = np.atleast_1d(polar.Cl_slope(angles)) if isinstance(polar, TabulatedAirfoil) else np.array([polar.a0])
    np.testing.assert_array_equal(alpha_correction._past_lift_peak([polar], angles, slope, np.zeros(1)), [past])


@pytest.mark.parametrize(("start", "end", "angle"), [(-180.0, 180.0, 5.0), (-30.0, -2.0, -5.0), (-6.0, 30.0, 5.0)])
def test_the_zero_lift_angle_of_the_polar_starts_the_lift_curve(start, end, angle):
    """The zero lift of the polar counts, not the zero-lift angle of the wing section.

    With a large flap angle the zero-lift angle of thin-airfoil theory can be past
    the negative stall of the polar.
    """
    polar, slope, section = _cut(_flat_plate(), start, end), np.ones(1), np.radians([-25.0])
    np.testing.assert_array_equal(alpha_correction._past_lift_peak([polar], np.radians([angle]), slope, section), [False])


@pytest.mark.parametrize(("model", "start", "n_panels"), [("vlm", 4.0, 12), ("llt", 4.0, 12), (TWO_MODES, 6.0, 8)])
def test_a_strip_on_the_rising_lift_after_the_stall_is_no_exception(monkeypatch, model, start, n_panels):
    """A post-stall state is refused, also when its strips have a positive section slope.

    Regression: the lift of a flat plate rises again up to 45 deg. The strips on
    this part counted as attached, so the wing at 35 deg kept its result.
    """
    case = (model, _cut(_flat_plate(), start, 60.0), 35.0)
    settings = {"n_panels": n_panels}
    result = _solve(*case, settings=settings)
    held = result.details["outside_table_strips"]
    # Only the first condition of the exception does not hold.
    assert held.sum() == 2 and not result.details["post_stall_strips"].any()
    assert np.all(_turn(result)[~held] < 0.5 * np.pi)
    _assert_refused(result)
    _assert_same_solution(result, _without_limit(monkeypatch, *case, settings=settings))


@pytest.mark.parametrize("model", ["vlm", "llt"])
def test_a_lift_dip_after_the_stall_does_not_refuse_an_attached_wing(model):
    """A strip below the start of the table is not past a negative stall.

    Regression: the lift minimum of a table that starts at 8 deg is the dip after
    the stall. The held tip strips are below its angle, so they counted as stalled.
    """
    result = _solve(model, _cut(_flat_plate(), 8.0, 60.0), 12.0, settings={"n_panels": 10})
    held = result.details["outside_table_strips"]
    assert held.sum() == 6 and _largest(result) > 90.0
    assert np.degrees(result.details["alpha_eff"][~held]).max() < 11.0
    assert result.converged


@pytest.mark.parametrize(("start", "alpha", "kept"), [(4.0, 8.0, True), (6.0, 14.0, False)],
                         ids=["attached", "one stalled strip on each side"])
def test_the_panel_coupling_has_the_conditions_of_the_exception(monkeypatch, start, alpha, kept):
    """The 3D panel model keeps an attached wing with held tip strips, but not a wing with a stalled strip.

    The held strips of these small cases need a correction of 8 deg, so the test lowers the limit to 6 deg.
    """
    monkeypatch.setattr(alpha_correction, "_CORRECTION_LIMIT", np.radians(6.0))
    result = _solve("panel3d", _cut(_flat_plate(), start, 60.0), alpha)
    size = np.degrees(np.abs(result.details["delta"]))
    held = result.details["outside_table_strips"]
    assert held.sum() == 2 and size[held].min() > 6.0 > size[~held].max()
    assert result.converged is kept


def test_a_state_below_the_limit_does_not_need_the_masks(monkeypatch):
    """The solve reads the lift curves of the strips only for a state above the limit."""
    def fail(*args):
        pytest.fail("No correction is above the limit.")

    monkeypatch.setattr(alpha_correction, "_past_lift_peak", fail)
    for model in COUPLINGS:
        assert _solve(model, *BELOW[model]).converged


@pytest.mark.parametrize("model", ["vlm", "llt"])
def test_attached_wing_with_a_short_table_keeps_its_result(monkeypatch, model):
    """An attached wing with held tip strips stays converged and gets the advice to extend the table.

    The table starts at 0 deg and the wing is at 4 deg. The narrow tip strips
    of the cosine mesh read below the table and need a correction above
    90 deg. A table that starts at -10 deg needs only a small correction.
    """
    def polar(start):
        deg = np.arange(start, 13.0)
        return _table(f"from {start:g} deg", deg, 5.5 * np.radians(deg + 3.0))

    settings = {"n_panels": 20}
    result = _solve(model, polar(0.0), 4.0, settings=settings)
    held = result.details["outside_table_strips"]
    assert _largest(result) > 90.0 and held.any() and not result.details["post_stall_strips"].any()
    assert result.converged and result.totals.trust.rating == "UNRELIABLE"
    reference = _without_limit(monkeypatch, model, polar(0.0), 4.0, settings=settings)
    assert reference.converged
    _assert_same_solution(result, reference)
    full_table = _solve(model, polar(-10.0), 4.0, settings=settings)
    assert _largest(full_table) < 10.0
    assert not any("does not contain their angle" in note for note in full_table.details["notes"])


def _short_table_case(monkeypatch, model):
    """Return the case and the settings of an attached wing that keeps its result. The polars contain the stall.

    The held strips of the small 3D panel case need a correction of 8 deg only, so the limit goes to 6 deg.
    """
    if model == "panel3d":
        monkeypatch.setattr(alpha_correction, "_CORRECTION_LIMIT", np.radians(6.0))
        return (model, _cut(_flat_plate(), 4.0, 60.0), 8.0), {}
    if model == TWO_MODES:
        return (model, _stalling(0.0, -0.05), 4.0), {"n_panels": 10}
    return (model, _stalling(0.0), 4.0), {"n_panels": 20}


@pytest.mark.parametrize("model", COUPLINGS)
def test_a_kept_state_names_the_held_strips_and_the_unusable_drag(monkeypatch, model):
    """The note gives the advice and says what the result is worth, in all couplings."""
    case, settings = _short_table_case(monkeypatch, model)
    result = _solve(*case, settings=settings)
    size = np.degrees(_turn(result))
    count = np.count_nonzero(size >= np.degrees(alpha_correction._CORRECTION_LIMIT))
    assert result.converged and result.details["outside_table_strips"].sum() >= count > 0
    notes = [note for note in result.details["notes"] if "does not contain their angle" in note]
    assert len(notes) == 1 and notes[0] in result.totals.trust.warnings
    assert notes[0].startswith(f"{count} of {size.size} strips hold the end value of a polar table")
    assert f"(largest {size.max():.1f} deg)" in notes[0]
    assert "The induced drag and the total drag of this result are not usable" in notes[0]
    assert "Extend the polar table past the zero-lift angle" in notes[0]


@pytest.mark.parametrize("model", ["vlm", "llt"])
@pytest.mark.parametrize("alpha", [2.0, 8.0])
def test_a_table_from_the_zero_lift_angle_holds_no_strip(model, alpha):
    """The advice of the note: the lift goes to zero at a tip, so the tip strips are near the zero-lift angle."""
    result = _solve(model, _stalling(-3.0), alpha, settings={"n_panels": 40})
    assert result.converged and not result.details["outside_table_strips"].any()
    assert -3.0 < np.degrees(result.details["alpha_eff"].min()) < -2.5
    assert _largest(result) < 10.0


@pytest.mark.parametrize("model", COUPLINGS)
def test_a_kept_state_is_rated_unreliable(monkeypatch, model):
    """The rating of a kept state is UNRELIABLE, also when the polar contains its lift maximum.

    Regression: the held end values lower the score by 0.30 only. With a polar
    that contains its stall, the rating was MODERATE or LOW.
    """
    case, settings = _short_table_case(monkeypatch, model)
    result = _solve(*case, settings=settings)
    reference = _without_limit(monkeypatch, *case, settings=settings)
    assert result.converged and reference.converged
    _assert_same_solution(result, reference)
    trust, former = result.totals.trust, reference.totals.trust
    assert former.rating in ("MODERATE", "LOW") and "short_polar_table" not in former.factors
    assert trust.rating == "UNRELIABLE" and 0.0 < trust.score < trust_rules.RATING_SCORE_LOW
    assert {name: value for name, value in trust.factors.items() if name != "short_polar_table"} == former.factors
    # The band of the lift follows the score. A held end value gives the bands of the drag a score of zero in both cases.
    assert trust.uncertainty_CL > former.uncertainty_CL
    _, drag, ratio = trust_rules.uncertainty_bands(result.totals.CL, result.totals.CDi, result.totals.CD_total, 0.0)
    for value in (trust, former):
        assert (value.uncertainty_CDi, value.uncertainty_LD) == (drag, ratio) and value.drag_rating == "UNRELIABLE"
    # The same state does not get a better score when it is refused.
    monkeypatch.setattr(alpha_correction, "_SHORT_TABLE_INSIDE", 1.0)
    refused = _solve(*case, settings=settings)
    assert not refused.converged and refused.totals.trust.rating == "UNRELIABLE"
    assert refused.totals.trust.score < trust.score


def test_the_trust_page_gives_the_penalty_of_a_short_table():
    """The table of the rules has the factor with the penalty of the code. The public trust entry does not take it."""
    page = (Path(__file__).resolve().parents[1] / "docs" / "theory" / "trust_score.md").read_text(encoding="utf-8")
    row, = [line for line in page.splitlines() if line.startswith("| `short_polar_table` |")]
    assert f"The penalty is {trust_rules._SHORT_TABLE_PENALTY:.2f}." in row
    with pytest.raises(TypeError):
        trust_rules.evaluate_aerodynamic_trust(AR=8.0, short_table=True)


@pytest.mark.parametrize("cases", [OUTSIDE, INSIDE], ids=["outside the table", "inside the table"])
@pytest.mark.parametrize("model", COUPLINGS)
def test_state_above_the_limit_is_not_converged(monkeypatch, model, cases):
    """A closed state with a correction of 90 deg or more is reported as not converged."""
    polar, alpha = cases[model]
    result = _solve(model, polar, alpha)
    _assert_refused(result)
    assert bool(np.any(result.details["outside_table_strips"])) is (cases is OUTSIDE)
    reference = _without_limit(monkeypatch, model, polar, alpha)
    assert reference.converged
    _assert_same_solution(result, reference)


@pytest.mark.parametrize("model", COUPLINGS)
def test_state_below_the_limit_keeps_every_bit(monkeypatch, model):
    """A state just below the limit does not change."""
    polar, alpha = BELOW[model]
    result = _solve(model, polar, alpha)
    assert result.converged
    assert 85.0 < _largest(result) < 90.0
    reference = _without_limit(monkeypatch, model, polar, alpha)
    _assert_same_solution(result, reference)
    assert reference.converged
    assert result.details["notes"] == reference.details["notes"]
    assert result.totals.trust.score == reference.totals.trust.score
    assert result.totals.trust.warnings == reference.totals.trust.warnings


def test_the_largest_turn_on_the_chord_has_the_limit_of_two_variables():
    """The uniform turn alone does not decide. The camber turn of the section moment counts too."""
    result = _solve(TWO_MODES, *INSIDE[TWO_MODES])
    assert np.degrees(np.max(np.abs(result.details["delta"]))) < 75.0 and _largest(result) > 95.0
    _assert_refused(result)


@pytest.mark.parametrize("alpha", [2.0, 4.0, 6.0, 8.0])
def test_strips_that_the_guard_of_two_variables_holds_count_as_90_deg(alpha):
    """A trial turn above 180 deg limits the turns to 90 deg. The note counts the strips at this limit.

    The guard scales the two variables, so a held turn is 90 deg to round-off only.
    """
    result = _solve(TWO_MODES, _stalling(0.0, -0.05), alpha, settings={"n_panels": 20})
    size = _turn(result)
    count = int(np.count_nonzero(size > 0.5 * np.pi - 1e-12))
    assert count > 0 and size.max() < 0.5 * np.pi + 1e-12
    assert not result.converged and result.residual_history[-1] > TOLERANCE
    note, = [note for note in result.details["notes"] if note.startswith(NOT_CONVERGED)]
    assert f"{count} of {size.size} strips have a correction of 90 deg or more (largest 90.0 deg)" in note
    assert any("A trial turn exceeded 180 deg" in note for note in result.details["notes"])


@pytest.mark.parametrize("model", ["vlm", "llt"])
def test_correction_without_lift_is_the_tangent_of_the_incidence(model):
    """A planar wing without lift needs the correction tan(alpha), so 90 deg is reached at 57.5 deg."""
    angles = [5.0, 20.0, 57.0, 58.0]
    results = _solve(model, _no_lift(), angles)
    for alpha, result in zip(angles, results):
        np.testing.assert_allclose(result.details["delta"], np.tan(np.radians(alpha)), rtol=1e-9)
    assert [result.converged for result in results] == [True, True, True, False]


@pytest.mark.parametrize(("model", "decambering"), [
    ("vlm", "one_variable"), ("llt", "one_variable"), ("vlm", "two_variable")])
def test_lattice_models_warn_about_the_refused_state(model, decambering):
    """The runtime warning names the largest correction and the number of strips."""
    polar, alpha = OUTSIDE[model]
    wing, settings = _case(model)
    with pytest.warns(RuntimeWarning, match=r"6 of 8 strips have a correction of 90 deg or more \(largest 107\.1 deg\)"):
        solve_viscous(wing, FlightCondition(V_inf=30.0, alpha=np.radians(alpha)), settings, polar, model=model,
                      decambering=decambering)


@pytest.mark.parametrize("model", COUPLINGS)
def test_state_that_misses_the_tolerance_also_names_the_corrections(model):
    """The note of a state above the tolerance keeps its text and names the corrections."""
    polar, alpha = OUTSIDE[model]
    result = _solve(model, polar, alpha, max_iter=2)
    size = _turn(result)
    count = int(np.count_nonzero(size >= 0.5 * np.pi))
    assert not result.converged and result.residual_history[-1] > TOLERANCE and count > 0
    notes = [note for note in result.details["notes"] if note.startswith(NOT_CONVERGED)]
    assert len(notes) == 1
    residual = "Cl or Cm" if model == TWO_MODES else "Cl"
    assert notes[0].startswith(f"{NOT_CONVERGED} in {result.iterations} iterations (largest strip {residual} residual ")
    assert f"{count} of {size.size} strips have a correction of 90 deg or more" in notes[0]


@pytest.mark.parametrize("model", COUPLINGS)
def test_half_and_full_mesh_count_the_strips_of_the_full_span(model):
    """The strip count does not depend on the symmetric half solve."""
    polar, alpha = INSIDE[model]
    half = _solve(model, polar, alpha)
    full = _solve(model, polar, alpha, settings={"use_symmetry": False})
    assert half.symmetry_used and not full.symmetry_used
    for result in (half, full):
        _assert_refused(result)
    np.testing.assert_allclose(half.details["delta"], full.details["delta"], atol=1e-5)


@pytest.mark.parametrize(("model", "polar", "alphas"), [
    ("vlm", _plateau(20.0), (62.0, 66.0, 70.0)),
    ("llt", _plateau(20.0), (62.0, 66.0, 70.0)),
    ("panel3d", _no_lift(), (20.0, 46.0, 50.0)),
    (TWO_MODES, _plateau(20.0), (62.0, 66.0, 70.0)),
])
def test_refused_state_does_not_start_the_next_angle(monkeypatch, model, polar, alphas):
    """The angle after a refused state starts from the last converged state.

    This is the rule of every solve that did not converge. The sweep without
    the refused angle thus gives the same bits.
    """
    first, refused, last = _solve(model, polar, list(alphas))
    assert first.converged
    _assert_refused(refused)
    _, reference = _solve(model, polar, [alphas[0], alphas[2]])
    _assert_same_solution(last, reference)
    # Without the limit the refused state starts the next angle.
    other = _without_limit(monkeypatch, model, polar, list(alphas))[2]
    assert other.residual_history != last.residual_history


@pytest.mark.parametrize("model", ["vlm", "llt", TWO_MODES])
def test_hysteresis_with_a_refused_top_starts_from_the_highest_converged_angle(model):
    """A refused top result is not the start of the down branch and gives no second branch."""
    polar = _plateau(20.0)
    results = _solve(model, polar, [58.0, 62.0, 66.0], hysteresis=True)
    assert [result.converged for result in results] == [True, True, False]
    _assert_refused(results[-1])
    for result in results:
        entry = result.details["hysteresis"]
        assert entry["start"] == "cold"
        assert entry["differ"] is False
        assert entry["other"]["converged"] == result.converged
    _assert_refused(results[-1].details["hysteresis"]["other_result"])


@pytest.mark.parametrize(("model", "polar", "alpha", "options"), [
    ("vlm", _drop(-0.8), 40.0, {}),
    ("llt", _drop(-0.8), 41.0, {}),
    ("panel3d", _flat_plate(), 46.0, {"twist": 5.0, "h": 2.0, "settings": {"n_chord": 12}}),
    (TWO_MODES, _drop(-0.8), 40.0, {}),
])
def test_branch_above_the_limit_is_not_a_branch(monkeypatch, model, polar, alpha, options):
    """Only a state below the limit is a branch. The primary state keeps its bits."""
    reference = _without_limit(monkeypatch, model, polar, alpha, **options)
    assert reference.converged and _largest(reference) < 85.0
    branches = reference.details["branches"]
    kept = [branch for branch in branches if _largest(branch) < 90.0]
    assert len(kept) < len(branches)
    result = _solve(model, polar, alpha, **options)
    assert result.converged
    _assert_same_solution(result, reference)
    assert [branch.totals.CL for branch in result.details.get("branches", [result])] == [b.totals.CL for b in kept]
    assert result.details["non_unique"] is (len(kept) > 1)


@pytest.mark.parametrize(("model", "polar", "alpha"), [
    ("vlm", _drop(-1.2), 40.0), ("panel3d", _drop(-0.6), 20.0), (TWO_MODES, _drop(-1.2), 40.0)])
def test_refused_primary_has_no_branch_verdict(monkeypatch, model, polar, alpha):
    """A refused primary state has no branches, as every solve that did not converge."""
    reference = _without_limit(monkeypatch, model, polar, alpha)
    assert reference.converged and reference.details["non_unique"] and _largest(reference) >= 90.0
    result = _solve(model, polar, alpha)
    _assert_refused(result)
    _assert_same_solution(result, reference)


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("model", COUPLINGS)
def test_gpu_reports_the_refused_state(model, precision):
    """The GPU paths refuse the same states and keep the state below the limit."""
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    device, previous = gpu.get_device(), gpu._precision  # the setting, which can be "auto"
    results = {}
    try:
        for name in ("cpu", "gpu"):
            gpu.set_device(name)
            gpu.set_precision(precision if name == "gpu" else previous)
            results[name] = [_solve(model, *cases[model]) for cases in (BELOW, OUTSIDE, INSIDE)]
    finally:
        gpu.set_device(device)
        gpu.set_precision(previous)
        gpu.release()
    assert [host.converged for host in results["cpu"]] == [True, False, False]
    for host, result in zip(results["cpu"], results["gpu"]):
        assert result.details["dispatch"]["device"] == "gpu"
        assert result.details["dispatch"]["precision"] == precision
        assert result.converged == host.converged
        np.testing.assert_allclose(result.details["delta"], host.details["delta"], atol=1e-3)
        if not host.converged:
            _assert_refused(result)


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("model", COUPLINGS)
def test_gpu_keeps_and_rates_an_attached_wing_with_a_short_table(monkeypatch, model, precision):
    """The GPU paths keep the same state as the CPU, with the same rating and the note."""
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    case, settings = _short_table_case(monkeypatch, model)
    host = _solve(*case, settings=settings)
    device, previous = gpu.get_device(), gpu._precision  # the setting, which can be "auto"
    try:
        gpu.set_device("gpu")
        gpu.set_precision(precision)
        result = _solve(*case, settings=settings)
    finally:
        gpu.set_device(device)
        gpu.set_precision(previous)
        gpu.release()
    assert result.details["dispatch"]["device"] == "gpu" and result.details["dispatch"]["precision"] == precision
    assert host.converged and result.converged
    np.testing.assert_array_equal(result.details["outside_table_strips"], host.details["outside_table_strips"])
    np.testing.assert_allclose(result.details["delta"], host.details["delta"], rtol=1e-3, atol=1e-3)
    assert result.totals.trust.rating == host.totals.trust.rating == "UNRELIABLE"
    assert any("does not contain their angle" in note for note in result.details["notes"])


@pytest.mark.parametrize("model", MODELS)
def test_fixed_lift_mode_has_the_limit(model):
    """The fixed-lift mode uses the solve of the one-variable mode, so it has the same limit."""
    assert _solve(model, *BELOW[model], decambering="fixed_lift").converged
    result = _solve(model, *INSIDE[model], decambering="fixed_lift")
    _assert_refused(result)
    default = _solve(model, *INSIDE[model])
    np.testing.assert_array_equal(result.details["delta"], default.details["delta"])
    assert result.residual_history == default.residual_history


def test_moment_only_mode_has_no_correction_to_limit():
    """The moment-only mode does not solve for a correction. The limit does not apply."""
    result = _solve("panel3d", *OUTSIDE["panel3d"], decambering="moment_only")
    assert result.converged
    assert not np.any(result.details["delta"])
    assert not any(note.startswith(NOT_CONVERGED) for note in result.details["notes"])


@pytest.mark.parametrize(("model", "solver_type"), [("vlm", "vlm"), ("llt", "linear")])
def test_gradients_refuse_a_state_above_the_limit(model, solver_type):
    """The check of the gradients for a solve that did not converge refuses the state."""
    wing, settings = _case(model)
    settings.solver_type = solver_type
    options = dict(outputs=("CL",), wrt=("alpha",), coupling="v1")
    polar, alpha = _plateau(180.0), BELOW[model][1]
    below = vt.gradients(wing, FlightCondition(V_inf=30.0, alpha=np.radians(alpha)), settings, polars=polar, **options)
    assert np.isfinite(below.jacobian["CL"]["alpha"])
    polar, alpha = INSIDE[model]
    condition = FlightCondition(V_inf=30.0, alpha=np.radians(alpha))
    for call in (vt.gradients, vt.check_gradients):
        with pytest.warns(RuntimeWarning, match="strips have a correction of 90 deg or more"):
            with pytest.raises(vt.GradientScopeError, match="The V1 coupling did not converge"):
                call(wing, condition, settings, polars=polar, **options)


@pytest.mark.parametrize(("model", "solver_type"), [("vlm", "vlm"), ("llt", "linear")])
def test_gradients_of_a_kept_state_are_those_of_its_result(model, solver_type):
    """A wing with a short table gives gradients. They agree with central differences of the kept result.

    The held strips do not change their lift with the angle, so the lift slope is
    below the one of the complete table.
    """
    wing, settings = _case(model)
    settings.solver_type, settings.n_panels = solver_type, 20
    condition = FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    options = dict(outputs=("CL", "CDi"), wrt=("alpha",), coupling="v1", tol=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = vt.check_gradients(wing, condition, settings, polars=_stalling(2.0), **options)
        complete = vt.gradients(wing, condition, settings, polars=_stalling(-12.0), **options)
        kept = vt.gradients(wing, condition, settings, polars=_stalling(2.0), **options)
    assert report["pass"], report["reasons"]
    assert any(note.startswith("Table end: ") for note in kept.notes)
    assert 0.0 < float(kept.jacobian["CL"]["alpha"]) < float(complete.jacobian["CL"]["alpha"])
