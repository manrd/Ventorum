# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""The rating of the coupling of the 3D panel method with a section polar table that is too short.

The strips outside the table hold its end lift. The lift of the wing can then be
wrong while the coupling converges and all corrections are small. The rule estimates
this error. The angle of the correction does not show it.
"""

from __future__ import annotations

import dataclasses
import math
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

import ventorum as vt
from validation import v1_panel_short_table as study
from ventorum import gpu
from ventorum.aero.polar_table import PolarTable
from ventorum.core import trust as trust_rules
from ventorum.viscous import alpha_correction
from ventorum.viscous.alpha_correction import solve_viscous

DOCS = Path(__file__).resolve().parents[1] / "docs"
#: Aspect ratio, strips per semi-span, angle of attack [deg], short table [deg] and chordwise panels.
#: The tip strips turn by 0.6 deg and the lift is 6 % too large.
SMALL_TURN = (8.0, 4, 4.0, (3.0, 20.0), 30)
#: The tip strips turn by 6.6 deg and the lift is 3.8 % too large.
LARGE_TURN = (5.0, 12, 8.0, (3.0, 20.0), 16)
#: The inner strips turn by 2.6 deg and the lift is 8.8 % too small.
INNER_STRIPS = (8.0, 4, 8.0, (-20.0, 6.0), 16)
COMPLETE = study.section_polar(*study.COMPLETE_DEG)
#: Points of the NACA 4412 past its maximum lift, from 16 to 20 deg (the 2D solver of Ventorum).
PAST_STALL_4412 = vt.TabulatedAirfoil(
    name="4412 past the stall", alpha=np.radians(np.arange(16.0, 20.1, 0.5)),
    Cl_data=np.array([1.4556, 1.4473, 1.4476, 1.4169, 1.3853, 1.3523, 1.3188, 1.2924, 1.2674]),
    Cd_data=np.array([0.0675, 0.0754, 0.0821, 0.0941, 0.1068, 0.1200, 0.1335, 0.1465, 0.1591]), Cm_data=np.zeros(9))


def _solve(case, table=None):
    """Return the result of a case and the estimate of the lift error [-], with the short or another table."""
    ar, strips, alpha_deg, short, n_chord = case
    return study.solve(ar, strips, alpha_deg, study.section_polar(*(table or short)), n_chord)


def _without_rule(monkeypatch, solve, *args):
    """Solve with the rule switched off."""
    with monkeypatch.context() as patch:
        patch.setattr(alpha_correction, "_HELD_LIFT_LIMIT", np.inf)
        return solve(*args)


def _notes(result) -> list[str]:
    return [note for note in result.details["notes"] if "does not contain their angle (largest correction" in note]


def _estimated_lift(result) -> float:
    """Return the lift coefficient [-] of the note, and check the lift of the result in it."""
    note, = _notes(result)
    given, estimated = map(float, re.search(r"changes CL from (-?\d+\.\d{3}) to (-?\d+\.\d{3})\.", note).groups())
    assert given == pytest.approx(result.totals.CL, abs=5.1e-4)
    return estimated


#: 6 strips per semi-span with the default spacing and 12 chordwise panels per side. With this mesh, some solves
#: with strips past a short table fail without the continuation.
CONTINUED = vt.SolverSettings(solver_type="panel3d", n_panels=6, n_chord=12, panel_backend="numba")
#: The loads of a result.
LOADS = ("CL", "CDi", "CDp", "CD_total", "Cm", "Cl", "Cn", "CY")


def _coarse_solve(alpha_deg, table, ar=8.0, h=None, h_over_c=None, device="cpu"):
    """Solve a rectangular wing of NACA 0012 with the study polar at one angle or a sweep [deg], chord 1 m."""
    wing = vt.LiftingSurface(name="Wing", semi_span=0.5 * ar, sections=[
        vt.WingSection(y_frac=eta, chord=1.0, shape="0012") for eta in (0.0, 1.0)])
    polar = study.section_polar(*table)
    if h_over_c is not None:
        polar = dataclasses.replace(polar, h_over_c=h_over_c, Cl_circulation_data=polar.Cl_data)
    conditions = [vt.FlightCondition(V_inf=30.0, alpha=math.radians(a), h=h) for a in np.atleast_1d(alpha_deg)]
    settings = CONTINUED if device == "cpu" else dataclasses.replace(CONTINUED, panel_backend="gpu")
    previous = gpu.get_device()
    try:
        gpu.set_device(device)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return solve_viscous(wing, conditions if np.ndim(alpha_deg) else conditions[0], settings, polar,
                                 model="panel3d")
    finally:
        gpu.set_device(previous)


def _without_continuation(monkeypatch, *args, **kwargs):
    """Solve with the continuation past the table ends switched off."""
    with monkeypatch.context() as patch:
        patch.setattr(alpha_correction, "_continue_past_table_ends", lambda *values: (None, 0, []))
        return _coarse_solve(*args, **kwargs)


def _names_the_unchecked_values(result) -> bool:
    """Return True when a warning of the result says that the rule does not check the drag, the side force and the moments."""
    return any("An end value hides a stall past the end of the table. The drag, the side force and the moments can be far wrong, "
               "also when the lift is right." in warning for warning in result.totals.trust.warnings)


def _largest_turn(result) -> float:
    """Return the largest absolute correction [deg] of the strips outside their table."""
    return float(np.degrees(np.max(np.abs(result.details["delta"][result.details["outside_table_strips"]]))))


@pytest.mark.parametrize(("case", "error"), [(SMALL_TURN, 0.061), (INNER_STRIPS, -0.088)], ids=["tips", "inner strips"])
def test_a_wrong_lift_is_rated_unreliable(monkeypatch, case, error):
    """A converged result with a lift error above 5 % has the rating UNRELIABLE and a note.

    Regression: the held strips lowered the score by 0.30 only, so the rating could be LOW or
    MODERATE. The rule of the correction starts at 90 deg.
    """
    result, estimate = _solve(case)
    complete, none = _solve(case, study.COMPLETE_DEG)
    former, _ = _without_rule(monkeypatch, _solve, case)
    assert result.converged and _largest_turn(result) < 3.0
    assert result.totals.CL / complete.totals.CL - 1.0 == pytest.approx(error, abs=5e-4)
    assert estimate == pytest.approx(error, abs=2e-3) and none == 0.0
    trust, old = result.totals.trust, former.totals.trust
    assert trust.rating == trust.drag_rating == "UNRELIABLE" and trust.score < old.score
    assert old.rating == ("LOW" if error > 0.0 else "UNRELIABLE")
    assert {**old.factors, "short_polar_table": trust_rules._SHORT_TABLE_PENALTY} == trust.factors
    # The note names the held strips, the largest correction, the estimated lift and the advice.
    note, = _notes(result)
    held = result.details["outside_table_strips"]
    assert note in trust.warnings and not _notes(former) and not _notes(complete)
    assert note.startswith(f"{held.sum()} of {held.size} strips hold the end value of a polar table that does not contain "
                           f"their angle (largest correction {_largest_turn(result):.1f} deg).")
    assert "It does not see a stall past the end of the table." in note
    assert "The lift, the drag, the side force and the moments of this result are not usable. Extend the polar table" in note
    assert _estimated_lift(result) == pytest.approx(complete.totals.CL, rel=3e-3)
    # The rule reads the final state: the solution and the loads keep every bit.
    assert result.residual_history == former.residual_history
    for name in ("CL", "CDi", "CDp", "CD_total", "Cm", "Cl", "Cn", "CY"):
        assert getattr(result.totals, name) == getattr(former.totals, name), name
    np.testing.assert_array_equal(result.details["delta"], former.details["delta"])


def test_a_large_turn_of_a_narrow_strip_can_be_harmless(monkeypatch):
    """The lift error is below the limit, so the result does not change, although its correction is larger."""
    result, estimate = _solve(LARGE_TURN)
    complete, _ = _solve(LARGE_TURN, study.COMPLETE_DEG)
    former, _ = _without_rule(monkeypatch, _solve, LARGE_TURN)
    assert _largest_turn(result) > 6.0
    assert 0.03 < estimate == pytest.approx(result.totals.CL / complete.totals.CL - 1.0, abs=1e-3)
    assert result.totals.trust == former.totals.trust and result.totals.trust.rating == "LOW"
    assert result.details["notes"] == former.details["notes"]


def test_the_note_gives_the_correction_of_the_strips_outside_the_table():
    """Near the maximum lift, a strip inside its table can have a larger correction."""
    result, _ = _solve((8.0, 3, 12.0, (10.0, 20.0), 16))
    note, = _notes(result)
    turn = np.degrees(np.abs(result.details["delta"]))
    held = result.details["outside_table_strips"]
    assert turn[held].max() < 1.7 and turn[~held].max() > 2.0
    assert f"(largest correction {turn[held].max():.1f} deg)" in note


def test_the_note_with_the_lift_replaces_the_note_of_the_correction_limit(monkeypatch):
    """A state that the limit of the correction keeps gets one note. Its lift is wrong, not approximate.

    The held strips of this case need a correction of 8 deg, so the test lowers the limit to 6 deg.
    """
    monkeypatch.setattr(alpha_correction, "_CORRECTION_LIMIT", np.radians(6.0))
    case = (5.0, 6, 8.0, (5.0, 20.0), 16)
    result, estimate = _solve(case)
    former, _ = _without_rule(monkeypatch, _solve, case)
    assert result.converged and estimate > 0.1
    assert [sum("does not contain their angle" in n for n in r.details["notes"]) for r in (result, former)] == [1, 1]
    assert _notes(result) and "its lift is approximate" in " ".join(former.details["notes"])
    assert result.totals.trust.score == former.totals.trust.score and result.totals.trust.rating == "UNRELIABLE"


@pytest.mark.parametrize("limit", ["_HELD_LIFT_LIMIT", "_HELD_LIFT_FLOOR"])
def test_the_rating_changes_at_the_larger_limit(monkeypatch, limit):
    """One limit is a part of the lift with the longer table. The other one is a change of the lift coefficient."""
    result, estimate = _solve(LARGE_TURN)
    # The estimate is relative to the lift with the longer table.
    value = estimate if limit == "_HELD_LIFT_LIMIT" else result.totals.CL * estimate / (1.0 + estimate)
    monkeypatch.setattr(alpha_correction, "_HELD_LIFT_LIMIT", 0.0)
    monkeypatch.setattr(alpha_correction, "_HELD_LIFT_FLOOR", 0.0)
    for factor, rating in ((0.9999, "UNRELIABLE"), (1.0001, "LOW")):
        monkeypatch.setattr(alpha_correction, limit, factor * value)
        assert _solve(LARGE_TURN)[0].totals.trust.rating == rating


@pytest.mark.parametrize(("twist_deg", "alpha_deg", "p", "strips", "n_chord", "table"), [
    (0.0, 0.0, 0.2, 6, 24, (-0.5, 0.5)), (-6.0, 2.6, 0.0, 10, 32, (-1.0, 22.0))], ids=["antisymmetric load", "washout"])
def test_a_small_error_near_zero_lift_keeps_the_rating(monkeypatch, twist_deg, alpha_deg, p, strips, n_chord, table):
    """The lift error is smaller than the smallest uncertainty band, so the result does not change.

    Regression: the limit was a part of the lift only. The lift of a wing with a roll rate at zero incidence is
    round-off, and so was its rating. The wing with washout had the rating UNRELIABLE for an error of 0.002 in CL.
    """
    wing = vt.LiftingSurface(name="Wing", semi_span=4.0, sections=[
        vt.WingSection(y_frac=eta, chord=1.0, shape="0012", twist=eta * math.radians(twist_deg)) for eta in (0.0, 1.0)])

    def solve(polar):
        return _panel(wing, _condition(alpha_deg, p=p), dict(n_panels=strips, n_chord=n_chord, spacing="uniform"), polar)

    result, complete = solve(study.section_polar(*table)), solve(COMPLETE)
    former = _without_rule(monkeypatch, solve, study.section_polar(*table))
    assert result.converged and result.details["outside_table_strips"].any()
    error = abs(result.totals.CL - complete.totals.CL)
    lift = abs(complete.totals.CL)
    assert error < 0.003
    # A limit of 5 % of the lift acts here. With no lift, the lift and its error are both round-off.
    assert lift < 1e-12 if twist_deg == 0.0 else error >= 0.05 * lift
    assert result.totals.trust == former.totals.trust and result.totals.trust.rating == "LOW"
    assert result.details["notes"] == former.details["notes"] and not _notes(result)


def test_the_limit_is_the_smallest_band():
    """The uncertainty band of each rating contains an error that the rule accepts near zero lift."""
    assert alpha_correction._HELD_LIFT_FLOOR == trust_rules.uncertainty_bands(0.0, 0.0, None, 1.0)[0]


def test_the_estimate_shows_the_error_and_the_correction_does_not():
    """The cases of the manual: the estimate is within 0.3 % of the lift, and no limit of the angle separates the errors."""
    rows = study.measure()
    error, estimate, turn = (np.array([row[key] for row in rows]) for key in ("CL", "estimate", "turn_deg"))
    assert np.max(np.abs(estimate - error)) < 0.3
    wrong = np.abs(error) > 100.0 * alpha_correction._HELD_LIFT_LIMIT
    np.testing.assert_array_equal([bool(_notes(row["short"])) for row in rows], wrong)
    assert all(row["short"].totals.trust.rating == "UNRELIABLE" for row in rows if abs(row["CL"]) > 5.0)
    # Each limit of the angle flags a good result or passes a wrong one, and mostly both.
    assert turn[wrong].min() < 1.0 and turn[~wrong].max() > 9.0
    missed = [np.count_nonzero(~wrong & (turn >= limit)) + np.count_nonzero(wrong & (turn < limit)) for limit in turn]
    assert min(missed) >= 3


def _panel(aircraft, conditions, settings, polars, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return solve_viscous(aircraft, conditions, vt.SolverSettings(solver_type="panel3d", panel_backend="numba", **settings),
                             polars, model="panel3d", **options)


def _wing(semi_span=2.5, **values):
    return vt.LiftingSurface(name="Wing", semi_span=semi_span, sections=[
        vt.WingSection(y_frac=eta, chord=1.0, shape="0012") for eta in (0.0, 1.0)], **values)


def _condition(alpha_deg=8.0, **values):
    return vt.FlightCondition(V_inf=30.0, alpha=math.radians(alpha_deg), **values)


GRID = dict(n_panels=6, n_chord=12, spacing="uniform")
SHORT = study.section_polar(5.0, 20.0)


@pytest.mark.parametrize("change", [
    dict(settings=dict(use_symmetry=False)),
    dict(settings=dict(panel_kutta="pressure")),
    dict(wing=dict(dihedral=math.radians(25.0))),
    dict(condition=dict(p=1.0, beta=math.radians(4.0))),
    dict(condition=dict(q=-1.0)),
    dict(wing=dict(is_symmetric=False), condition=dict(r=-5.0)),
    dict(condition=dict(h=0.8)),
    dict(options=dict(decambering="fixed_lift")),
], ids=["full mesh", "pressure Kutta", "dihedral", "roll rate and sideslip", "pitch rate", "one side with yaw rate",
        "ground", "fixed lift"])
def test_the_estimate_holds_in_each_mode(change):
    """The estimated lift is that of the complete table with other meshes, Kutta conditions, wings and flight states."""
    wing, condition = _wing(**change.get("wing", {})), _condition(**change.get("condition", {}))
    results = [_panel(wing, condition, {**GRID, **change.get("settings", {})}, polar, **change.get("options", {}))
               for polar in (SHORT, COMPLETE)]
    short, complete = results
    assert short.converged and complete.converged and not _notes(complete)
    assert short.totals.CL / complete.totals.CL > 1.07
    assert _estimated_lift(short) == pytest.approx(complete.totals.CL, rel=0.012)
    assert short.totals.trust.rating == "UNRELIABLE" and complete.totals.trust.rating != "UNRELIABLE"


def test_the_estimate_near_the_ground_uses_the_local_slope(monkeypatch):
    """At 0.12 chord from the ground, the 2D lift curve of a strip is about 25 % flatter than its section line.

    The section angle of a strip follows this curve, so the Newton step needs its slope. The slope of the line gave
    a change of the lift with an error of 6 %.
    """
    def ground_polar(first_deg):
        angle, height = np.arange(first_deg, 16.25, 0.5), np.array([0.08, 0.12, 0.2, 0.35, 0.6, 1.0, 2.0, 5.0])
        # The ground adds lift and slope to the free-air curve of the study.
        curve = study.section_polar(-20.0, 40.0)
        lift = np.array([(1.0 + 0.04 / h) * curve.Cl(np.radians((1.0 + 0.05 / h) * angle)) for h in height])
        lift = np.broadcast_to(lift, (2, 1, *lift.shape)).copy()
        return PolarTable(Re=np.array([1.0e5, 1.0e8]), flap_deg=np.array([0.0]), alpha_deg=angle, Cl=lift,
                          Cd=0.008 + 0.01 * lift**2, Cm=0.0 * lift, h_over_c=height)

    changes, slopes = [], []
    original = alpha_correction._held_lift_change

    def record(state, *args):
        changes.append(original(state, *args)[0])
        slopes.append(np.max(state["local_slope"] / state["section_slope"]))
        return original(state, *args)

    monkeypatch.setattr(alpha_correction, "_held_lift_change", record)
    short, complete = (_panel(_wing(4.0), _condition(2.0, h=0.12), dict(n_panels=8, n_chord=32, spacing="uniform"), ground_polar(first))
                       for first in (1.5, -10.0))
    assert short.converged and complete.converged and slopes[0] < 0.8 and len(changes) == 1
    # Two halves of the wing, and a reference area of 8 m^2.
    assert complete.totals.CL - short.totals.CL == pytest.approx(2.0 * changes[0] / 8.0, rel=0.03)
    assert complete.totals.CL - short.totals.CL < -0.003


def test_a_sweep_rates_each_angle_alone():
    """The held strips disappear at a higher angle of attack. The rule does not stay on."""
    angles = (6.0, 8.0, 12.0)
    results = _panel(_wing(), [_condition(a) for a in angles], GRID, SHORT)
    errors = [r.totals.CL / c.totals.CL - 1.0
              for r, c in zip(results, _panel(_wing(), [_condition(a) for a in angles], GRID, COMPLETE), strict=True)]
    assert errors[0] > errors[1] > 0.05 > errors[2]
    assert [bool(_notes(r)) for r in results] == [True, True, False]


@pytest.mark.parametrize(("start_deg", "wrong"), [(5.0, False), (5.5, True)])
def test_a_tail_counts_with_its_part_of_the_lift(start_deg, wrong):
    """The limit belongs to the lift of the aircraft. The load of a tail can have a larger error."""
    tail = vt.LiftingSurface(name="Tail", semi_span=1.2, position=np.array([5.0, 0.0, 0.4]), sections=[
        vt.WingSection(y_frac=eta, chord=0.6, shape="0012") for eta in (0.0, 1.0)])
    aircraft = vt.Aircraft(name="wing and tail", surfaces=[_wing(4.0), tail])
    short, complete = (_panel(aircraft, _condition(), dict(GRID, n_panels=4), {"Wing": COMPLETE, "Tail": polar})
                       for polar in (study.section_polar(start_deg, 20.0), COMPLETE))
    held = short.details["outside_table_strips"]
    assert short.converged and complete.converged and held[8:].sum() == 4 and not held[:8].any()
    assert short.spanwise[1].local_lift.sum() > 1.35 * complete.spanwise[1].local_lift.sum()
    assert (short.totals.CL > 1.05 * complete.totals.CL) is wrong
    assert bool(_notes(short)) is wrong
    # The pitching moment has a much larger error than the lift.
    assert abs(short.totals.Cm) > 1.2 * abs(complete.totals.Cm)
    assert _names_the_unchecked_values(short) and not _names_the_unchecked_values(complete)
    if wrong:
        assert _estimated_lift(short) == pytest.approx(complete.totals.CL, rel=3e-3)


def test_the_side_force_of_a_fin_is_not_lift():
    """A fin with a short table has a wrong side force in sideslip. The lift of the aircraft is right."""
    fin = vt.LiftingSurface(name="Fin", semi_span=1.2, is_symmetric=False, dihedral=0.5 * math.pi,
                            position=np.array([5.0, 0.0, 0.5]), sections=[
                                vt.WingSection(y_frac=eta, chord=0.8, shape="0012") for eta in (0.0, 1.0)])
    aircraft = vt.Aircraft(name="wing and fin", surfaces=[_wing(4.0), fin])
    condition = _condition(beta=math.radians(8.0))
    short, complete = (_panel(aircraft, condition, dict(GRID, n_panels=4), {"Wing": COMPLETE, "Fin": polar})
                       for polar in (study.section_polar(6.0, 20.0), COMPLETE))
    assert short.converged and complete.converged and short.details["outside_table_strips"][8:].any()
    assert short.spanwise[1].local_lift.sum() > 1.9 * complete.spanwise[1].local_lift.sum()
    assert short.totals.CL == pytest.approx(complete.totals.CL, rel=3e-3)
    assert not _notes(short)
    assert abs(short.totals.CY) > 1.9 * abs(complete.totals.CY) and _names_the_unchecked_values(short)


def _flat_start(polar, slope=0.1):
    """Return the points of *polar* with a first interval of the lift slope *slope* [1/rad]."""
    alpha, lift, drag, moment = polar.tables()
    lift = np.r_[lift[1] - slope * (alpha[1] - alpha[0]), lift[1:]]
    return vt.TabulatedAirfoil(name="flat start", alpha=alpha, Cl_data=lift, Cd_data=drag, Cm_data=moment)


def test_a_flat_first_interval_does_not_hide_the_error():
    """The first two points of a table can have nearly the same lift. The lift still goes to zero below them.

    Regression: the estimate used the slope of this interval only. It gave 1 % for an error of more than 10 %.
    """
    polar = _flat_start(SHORT)
    alpha, lift, drag, moment = COMPLETE.tables()
    below = alpha < SHORT.alpha[0] - 1e-9
    complete = vt.TabulatedAirfoil(name="complete", alpha=np.r_[alpha[below], polar.alpha], Cl_data=np.r_[lift[below], polar.Cl_data],
                                   Cd_data=np.r_[drag[below], polar.Cd_data], Cm_data=np.r_[moment[below], polar.Cm_data])
    short, reference = (_panel(_wing(), _condition(), GRID, p) for p in (polar, complete))
    assert short.converged and reference.converged and short.details["outside_table_strips"].any()
    assert short.totals.CL / reference.totals.CL > 1.1
    assert _estimated_lift(short) == pytest.approx(reference.totals.CL, rel=0.05)


@pytest.mark.parametrize(("shape", "semi_span", "alpha_deg", "mesh", "polar", "right"), [
    ("0012", 4.0, 8.0, dict(n_panels=8, n_chord=16), study.section_polar(15.0, 22.0), 0.588),
    ("0012", 4.0, 8.0, dict(n_panels=8, n_chord=16, panel_kutta="pressure"), study.section_polar(15.0, 22.0), 0.591),
    ("4412", 4.0, 2.0, dict(n_panels=8, n_chord=32), PAST_STALL_4412, 0.509),
    ("0012", 2.5, 12.0, dict(n_panels=4, n_chord=10), study.section_polar(10.0, 40.0), 0.755),
], ids=["0012", "0012 pressure Kutta", "4412", "peak inside the table"])
def test_an_estimate_past_a_stall_gives_no_lift(monkeypatch, shape, semi_span, alpha_deg, mesh, polar, right):
    """The Newton step shows that the lift is wrong, but it has no meaning as a lift coefficient. The factor stays.

    The first three tables start past the stall. The last one has a second, higher maximum at its end, so the
    strip past the first one is not past the stall of the table. *right* is the CL of a complete table.

    Regression: the note gave impossible values, for example a change of CL from 1.08 to 79 at 8 deg.
    """
    steps = []
    original = alpha_correction._held_lift_change

    def record(*args):
        steps.append(original(*args)[0])
        return original(*args)

    monkeypatch.setattr(alpha_correction, "_held_lift_change", record)
    wing = vt.LiftingSurface(name="Wing", semi_span=semi_span, sections=[
        vt.WingSection(y_frac=eta, chord=1.0, shape=shape) for eta in (0.0, 1.0)])
    result = _panel(wing, _condition(alpha_deg), dict(mesh, spacing="uniform"), polar)
    assert result.converged and result.totals.CL > 1.2 * right
    assert not 0.5 < (result.totals.CL + steps[0] / semi_span) / right < 1.5
    trust = result.totals.trust
    assert trust.rating == "UNRELIABLE" and trust.factors["short_polar_table"] == 0.35
    note, = _notes(result)
    assert "changes CL" not in note and "so the lift with a longer table is not known. The lift, the drag, " in note


def test_only_held_strips_add_the_limits_to_the_coverage_note():
    """A strip that reads an interval of dropped angles is inside its table."""
    coverage = dict(held_span=0.0, held_lift=0.0, gap_span=0.25, gap_lift=0.3)
    note = trust_rules.polar_coverage_note(coverage)
    assert note.endswith("Reads in a gap cover 25.000% of span and 30.000% of absolute lift.")
    held = trust_rules.polar_coverage_note({**coverage, "held_span": 0.1})
    assert held.endswith("far wrong, also when the lift is right.") and "End values held on 10.000% of span" in held


def _affine_state(slopes, ends):
    """Return a state of two strips with linear equations, its polars and the exact lift without the held value.

    The strip lift is ``c0 + dc x``, and the target lift is a line of the slope *slopes* [1/rad] through zero.
    The table of the first strip starts at *ends* [rad].
    """
    dc = np.array([[-4.0, 0.7], [0.5, -3.5]])
    c0, section = np.array([0.35, 0.8]), np.array([6.4, 6.1])
    slopes = np.asarray(slopes, dtype=float)
    # alpha_v = (c0 + dc x) / section + x and c0 + dc x = target(alpha_v).
    full = np.linalg.solve(dc - slopes[:, None] * (dc / section[:, None] + np.eye(2)), slopes * c0 / section - c0)
    active = np.array([0.0, slopes[1]])
    held = np.array([slopes[0] * ends, 0.0])
    matrix = dc - active[:, None] * (dc / section[:, None] + np.eye(2))
    x = np.linalg.solve(matrix, held + active * c0 / section - c0)
    lift = c0 + dc @ x
    state = {"jac": matrix, "dc": dc, "cl": lift, "alpha_v": lift / section + x, "local_slope": section,
             "section_zero": np.zeros(2), "m": active}
    angles = np.linspace(ends, ends + 0.4, 9)
    polars = [vt.TabulatedAirfoil(name=str(k), alpha=angles if k == 0 else np.linspace(-0.4, 0.4, 9),
                                  Cl_data=s * (angles if k == 0 else np.linspace(-0.4, 0.4, 9)),
                                  Cd_data=np.full(9, 0.01), Cm_data=np.zeros(9)) for k, s in enumerate(slopes)]
    return state, polars, c0 + dc @ full


@pytest.mark.parametrize("zero", [0.0, -0.05], ids=["same zero lift", "flatter line to zero lift"])
def test_the_estimate_is_exact_for_linear_polars(zero):
    """One Newton step solves the linear strip equations with the longer table. The state does not change.

    The zero-lift angle of the inviscid section can differ from that of the polar. The line to this angle is then
    flatter than the table, and the estimate keeps the slope of the table.
    """
    state, polars, exact = _affine_state((5.5, 5.2), 0.2)
    state["section_zero"][:] = zero
    assert state["alpha_v"][0] < 0.2 and state["alpha_v"][1] > -0.4
    before = {key: value.copy() for key, value in state.items()}
    area = np.array([0.3, 1.7])
    change, known = alpha_correction._held_lift_change(state, polars, area)
    assert change == pytest.approx(area @ (exact - state["cl"]), rel=1e-12) and abs(change) > 0.05 and known is True
    for key, value in before.items():
        np.testing.assert_array_equal(state[key], value)


def test_the_angle_of_a_strip_past_its_2d_curve_does_not_follow_its_lift():
    """The inverse of the 2D curve holds its end angle, so only the correction turns this strip."""
    state, polars, _ = _affine_state((5.5, 5.2), 0.2)
    state["local_slope"] = np.array([0.0, 6.1])
    change, known = alpha_correction._held_lift_change(state, polars, np.array([1.0, 0.0]))
    slope = polars[0].tables()[1][0] / 0.2
    matrix = state["jac"] - np.array([[slope, 0.0], [0.0, 0.0]])
    step = np.linalg.solve(matrix, [slope * (state["alpha_v"][0] - 0.2), 0.0])
    assert known and change == pytest.approx(state["dc"][0] @ step, rel=1e-12) and abs(change) > 0.01


def test_a_peak_below_the_angle_of_a_strip_leaves_the_lift_unknown():
    """The lift of the second table falls between two points below the angle of its strip, which is inside the table."""
    state, polars, exact = _affine_state((5.5, 5.2), 0.2)
    area, delta, CL = np.array([0.3, 1.7]), np.array([0.3, -0.4]), float(np.array([0.3, 1.7]) @ state["cl"])

    def found():
        return alpha_correction._wrong_held_lift(state, polars, area, delta, CL, 1.0, np.asarray)

    assert found() == {"largest": 0.3, "strips": 1, "of": 2, "CL": (CL, pytest.approx(area @ exact, rel=1e-12))}
    lift = polars[1].Cl_data.copy()
    lift[4] = lift[5] + 0.1
    polars[1] = vt.TabulatedAirfoil(name="dip", alpha=polars[1].alpha, Cl_data=lift, Cd_data=np.full(9, 0.01))
    assert polars[1].alpha[4] == 0.0 < state["alpha_v"][1]
    assert found() == {"largest": 0.3, "strips": 1, "of": 2, "CL": None}


def test_a_singular_matrix_keeps_the_result():
    """The continued lift curve can make the strip equations singular. The state then has no estimate, and its lift is not usable.

    Regression: the error of the linear solve ended a coupling that had converged.
    """
    polar = vt.TabulatedAirfoil(name="line", alpha=np.array([0.5, 0.75, 1.0]), Cl_data=np.array([1.0, 1.5, 2.0]),
                                Cd_data=np.full(3, 0.01))
    # The slope 2 per rad takes 2 / 8 of the response and 2 on the diagonal: the first row becomes zero.
    state = {"jac": np.array([[1.0, 0.0], [0.0, -4.0]]), "dc": np.diag([-4.0, -4.0]), "cl": np.array([1.0, 1.4]),
             "alpha_v": np.array([0.25, 0.7]), "m": np.array([0.0, 2.0]), "local_slope": np.full(2, 8.0),
             "section_zero": np.zeros(2)}
    change, known = alpha_correction._held_lift_change(state, [polar, polar], np.ones(2))
    assert math.isnan(change) and known is False
    found = alpha_correction._wrong_held_lift(state, [polar, polar], np.ones(2), np.array([0.1, 0.0]), 1.2, 1.0, np.asarray)
    assert found == {"largest": 0.1, "strips": 1, "of": 2, "CL": None}


@pytest.mark.parametrize(("zero", "known"), [(-0.45, True), (-0.6, False)])
def test_a_strip_far_past_the_other_end_leaves_the_lift_unknown(zero, known):
    """No section is attached 30 deg from its zero-lift angle. The table of the strip ends before its stall."""
    state, polars, _ = _affine_state((5.5, 5.2), 0.2)
    angles = np.linspace(-0.8, -0.1, 8)
    polars[0] = vt.TabulatedAirfoil(name="short", alpha=angles, Cl_data=5.5 * (angles - zero), Cd_data=np.full(8, 0.01))
    state["section_zero"][0] = zero
    turned = math.degrees(state["alpha_v"][0] - zero)
    assert state["alpha_v"][0] > -0.1 and 20.0 < turned < 40.0 and bool(turned < 30.0) is known
    change, found = alpha_correction._held_lift_change(state, polars, np.ones(2))
    assert found is known and change != 0.0


def test_an_end_past_a_stall_has_no_longer_curve():
    """A strip past the falling end of its table, a strip inside its table and a polar without a table give no change."""
    state, polars, _ = _affine_state((5.5, 5.2), 0.2)
    angles = np.linspace(-0.6, -0.2, 9)
    assert state["alpha_v"][0] > angles[-1]
    falling = vt.TabulatedAirfoil(name="falling", alpha=angles, Cl_data=0.2 - angles, Cd_data=np.full(9, 0.01))
    state["section_zero"][0] = -0.7
    area = np.ones(2)
    assert alpha_correction._held_lift_change(state, [falling, polars[1]], area)[0] == 0.0
    assert alpha_correction._held_lift_change(state, [polars[1], polars[1]], area) == (0.0, True)
    assert alpha_correction._held_lift_change(state, [vt.LinearAirfoil(), polars[1]], area) == (0.0, True)


@pytest.mark.parametrize("fall", [0.2, -0.05], ids=["falling", "nearly flat"])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_table_that_starts_past_a_stall_goes_to_zero_lift(sign, fall):
    """The lift of such a table falls from its first point, or it has nearly the same value at the first two points.

    The curve then goes straight to the zero-lift angle.
    """
    state, polars, exact = _affine_state((5.5, 5.2), 0.2)
    first = polars[0].tables()[1][0]
    for key in ("cl", "alpha_v"):
        state[key] *= sign
    angles = np.sort(sign * np.linspace(0.2, 0.6, 9))
    falling = vt.TabulatedAirfoil(name="falling", alpha=angles, Cl_data=sign * (first + fall * (0.2 - np.abs(angles)) / 0.2),
                                  Cd_data=np.full(9, 0.01))
    area = np.array([0.3, 1.7])
    # The line from the first point to zero lift at zero angle is the linear polar of the exact solution.
    change, known = alpha_correction._held_lift_change(state, [falling, polars[1]], area)
    assert change == pytest.approx(area @ (sign * exact - state["cl"]), rel=1e-12) and abs(change) > 0.05
    assert known is (fall < 0.0)


def test_a_table_past_the_maximum_lift_is_too_short():
    """A table that starts at the maximum lift does not contain the angles of an attached wing.

    Regression: its lift does not rise at the first point, so the held strips had no longer curve and
    the rating stayed LOW with a lift error of more than 10 %.
    """
    results = [_panel(_wing(5.0), _condition(12.0), dict(n_panels=4, n_chord=16, spacing="uniform"), polar)
               for polar in (study.section_polar(15.0, 30.0), COMPLETE)]
    short, complete = results
    assert short.converged and complete.converged and short.details["outside_table_strips"].any()
    assert abs(short.totals.CL / complete.totals.CL - 1.0) > 0.1
    assert short.totals.trust.rating == "UNRELIABLE" and _notes(short)


@pytest.mark.parametrize(("case", "converged"), [
    ((8.0, 8, 4.0, "cosine", 2.0), True), ((5.0, 6, 3.0, "auto", 3.0), False)], ids=["past a stall", "not converged"])
def test_other_rules_rate_a_state_without_an_estimate(case, converged):
    """Past a stall the estimate has no meaning. The stall rule or the convergence rule gives UNRELIABLE."""
    ar, strips, alpha_deg, spacing, start = case
    result = _panel(_wing(0.5 * ar), _condition(alpha_deg), dict(n_panels=strips, n_chord=16, spacing=spacing),
                    study.section_polar(start, 20.0))
    trust = result.totals.trust
    assert result.converged is converged and result.details["outside_table_strips"].any()
    assert not _notes(result) and "short_polar_table" not in trust.factors
    assert trust.rating == "UNRELIABLE" and trust.factors["polar_range"] == 0.30
    assert trust.factors["stall_proximity" if converged else "numerical"] >= 0.50
    assert "Extend the section polars over the range of alpha_eff." in trust.recommendations


def test_each_branch_has_its_own_estimate():
    """The rule reads each branch alone.

    The section loses 65 % of its lift at once past 11 deg, so the wing has more than one solution. On the first
    one, inner strips are past the stall and the estimate has no meaning. On another one, all inner strips are
    attached and the tip strips hold the first value of the table: only this lift can be estimated.
    """
    def polar(first_deg):
        deg = np.arange(first_deg, 22.5)
        lift = 5.9 * np.radians(np.where(deg <= 11.0, deg, 0.35 * 11.0))
        return vt.TabulatedAirfoil(name="sharp stall", alpha=np.radians(deg), Cl_data=lift, Cd_data=np.full(deg.size, 0.01))

    result, complete = (_panel(_wing(), _condition(7.0), dict(n_panels=4, n_chord=10, spacing="uniform"), polar(first))
                        for first in (5.0, -10.0))
    branches = result.details["branches"]
    assert result.converged and len(branches) > 1 and not _notes(result) and not _notes(branches[0])
    noted = [branch for branch in branches if _notes(branch)]
    assert noted and all(branch.totals.CL == pytest.approx(0.538, abs=0.002) for branch in noted)
    for branch in noted:
        held = branch.details["outside_table_strips"]
        assert held.sum() < result.details["outside_table_strips"].sum()
        assert _notes(branch)[0].startswith(f"{held.sum()} of 8 strips hold")
        assert f"(largest correction {_largest_turn(branch):.1f} deg)" in _notes(branch)[0]
        assert _estimated_lift(branch) == pytest.approx(complete.totals.CL, rel=0.01)
        assert "short_polar_table" in branch.totals.trust.factors


@pytest.mark.parametrize(("h", "h_over_c"), [
    (None, None), pytest.param(0.6, 0.6, marks=pytest.mark.slow), pytest.param(0.6, 1.0, marks=pytest.mark.slow),
    pytest.param(1.0, 0.6, marks=pytest.mark.slow)],
    ids=["free air", "polar of the wing height", "polar of a larger height", "polar of a smaller height"])
def test_a_failed_solve_with_held_strips_continues_to_a_solution(monkeypatch, h, h_over_c):
    """Past a table end, the target lift of a strip falls as its angle rises, and the line search stops at the end.

    Regression: with one polar of a ground height near the ground, and also in free air, the coupling did not converge
    (largest strip Cl residual 2e-3 to 6e-3). The strip equations have a solution, and the continuation in the section
    correction past the table ends finds it.
    """
    former = _without_continuation(monkeypatch, 8.0, (-20.0, 5.0), h=h, h_over_c=h_over_c)
    result = _coarse_solve(8.0, (-20.0, 5.0), h=h, h_over_c=h_over_c)
    complete = _coarse_solve(8.0, study.COMPLETE_DEG, h=h, h_over_c=h_over_c)
    assert not former.converged and result.converged and result.residual_history[-1] < 1e-6
    assert any("converged with a continuation past the ends of the polar tables" in note
               for note in result.details["notes"])
    assert _estimated_lift(result) == pytest.approx(complete.totals.CL, rel=0.01)
    assert result.totals.trust.rating == "UNRELIABLE"


def test_the_continuation_gives_the_estimate_of_a_tip_table():
    """The tip strips hold the first value of a table from 4 deg, and the lift is 56 % too high.

    Regression: the coupling did not converge. The estimate of the continued solution is that of the complete table.
    """
    short, complete = (_panel(_wing(), _condition(4.0), dict(n_panels=6, n_chord=16, spacing="uniform"), polar)
                       for polar in (study.section_polar(4.0, 20.0), COMPLETE))
    assert short.converged and complete.converged and not _notes(complete)
    assert short.totals.CL / complete.totals.CL > 1.5 and short.totals.trust.rating == "UNRELIABLE"
    assert _estimated_lift(short) == pytest.approx(complete.totals.CL, rel=0.005)


def test_a_continued_angle_does_not_change_the_start_of_the_next(monkeypatch):
    """The angle after a continued one starts as before, so a state that converged before keeps every bit."""
    angles = [6.0, 8.0, 10.0]
    former = _without_continuation(monkeypatch, angles, (-20.0, 5.0))
    results = _coarse_solve(angles, (-20.0, 5.0))
    assert [r.converged for r in former] == [True, False, True] and all(r.converged for r in results)
    for i in (0, 2):
        for name in LOADS:
            assert getattr(results[i].totals, name) == getattr(former[i].totals, name), (angles[i], name)
        np.testing.assert_array_equal(results[i].details["delta"], former[i].details["delta"])
        assert results[i].residual_history == former[i].residual_history


def test_a_state_without_a_solution_keeps_its_loads_and_says_why(monkeypatch):
    """The tip strips hold the first value of a table from 3 deg, and the continuation finds no solution."""
    former = _without_continuation(monkeypatch, 3.0, (3.0, 20.0), ar=5.0)
    result = _coarse_solve(3.0, (3.0, 20.0), ar=5.0)
    assert not result.converged and not former.converged
    for name in LOADS:
        assert getattr(result.totals, name) == getattr(former.totals, name), name
    np.testing.assert_array_equal(result.details["delta"], former.details["delta"])
    note, = [note for note in result.details["notes"] if "did not converge" in note]
    held = result.details["outside_table_strips"]
    assert f"{held.sum()} of {held.size} strips are outside their polar table." in note
    assert "the strip equations can then have no solution. Extend the polar table" in note
    assert note in result.totals.trust.warnings


def test_a_state_refused_for_a_large_turn_does_not_say_that_no_solution_exists():
    """The strip equations of this state are closed, and the correction limit refuses it.

    Regression: the note added that the strip equations can then have no solution.
    """
    flap = vt.ControlSurface(name="flap", eta_start=0.0, eta_end=0.6, hinge_x_c=0.75, deflection=math.radians(10.0))
    wing = vt.LiftingSurface(name="Wing", semi_span=4.0, controls=[flap], sections=[
        vt.WingSection(y_frac=eta, chord=1.0, shape="0012") for eta in (0.0, 1.0)])
    result = _panel(wing, _condition(1.5), dict(n_panels=6, n_chord=12, spacing="uniform"), study.section_polar(-20.0, 5.0))
    note, = [note for note in result.details["notes"] if "90 deg or more" in note]
    assert not result.converged and result.details["outside_table_strips"].any()
    assert "below the tolerance" in note and "no solution" not in note


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_the_gpu_continues_to_the_same_solution(precision):
    """The continuation uses the GPU evaluation of the pressures."""
    if not gpu.available():
        pytest.skip("Needs CUDA.")
    host = _coarse_solve(8.0, (-20.0, 5.0))
    previous = gpu._precision
    try:
        gpu.set_precision(precision)
        result = _coarse_solve(8.0, (-20.0, 5.0), device="gpu")
    finally:
        gpu.set_precision(previous)
        gpu.release()
    assert result.details["dispatch"]["device"] == "gpu" and result.converged
    assert result.totals.CL == pytest.approx(host.totals.CL, rel=1e-5)
    np.testing.assert_allclose(result.details["delta"], host.details["delta"], atol=1e-4)


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("case", [SMALL_TURN, LARGE_TURN, INNER_STRIPS], ids=["small turn", "large turn", "inner strips"])
def test_the_gpu_gives_the_same_rating(case, precision):
    """The rule reads the strip equations of the GPU solve."""
    if not gpu.available() or not gpu.has_kernels("panel3d"):
        pytest.skip("Needs CUDA and the panel kernels.")
    ar, strips, alpha_deg, table, n_chord = case
    wing, condition = _wing(0.5 * ar), _condition(alpha_deg)
    settings = vt.SolverSettings(solver_type="panel3d", n_panels=strips, n_chord=n_chord, spacing="uniform")
    host, _ = _solve(case)
    device, previous = gpu.get_device(), gpu._precision
    try:
        gpu.set_device("gpu")
        gpu.set_precision(precision)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = solve_viscous(wing, condition, settings, study.section_polar(*table), model="panel3d")
    finally:
        gpu.set_device(device)
        gpu.set_precision(previous)
        gpu.release()
    assert result.details["dispatch"]["device"] == "gpu" and result.details["dispatch"]["precision"] == precision
    assert result.totals.trust.rating == host.totals.trust.rating
    assert bool(_notes(result)) == bool(_notes(host)) == (case is not LARGE_TURN)
    if _notes(host):
        assert _estimated_lift(result) == pytest.approx(_estimated_lift(host), abs=1.1e-3)


def test_the_study_runs_on_the_cpu_and_restores_the_device():
    """The script does not leave a changed device or a changed function."""
    device, function = gpu.get_device(), alpha_correction._held_lift_change
    with pytest.raises(RuntimeError, match="has no converged result with held strips"):
        study.measure(((5.0, 6, 4.0, -10.0, 20.0),))
    assert gpu.get_device() == device and alpha_correction._held_lift_change is function


def test_the_pages_give_the_limit_of_the_code():
    """The theory page includes the measured table. The include file and the trust page name the limit."""
    limit, floor = f"{100.0 * alpha_correction._HELD_LIFT_LIMIT:g} %", f"{alpha_correction._HELD_LIFT_FLOOR:g}"
    page = (DOCS / "theory" / "trust_score.md").read_text(encoding="utf-8")
    row, = [line for line in page.splitlines() if line.startswith("| `short_polar_table` |")]
    texts = {"theory/trust_score": row}
    for name in ("theory/viscous_alpha_correction", "user/solvers"):
        texts[name] = " ".join((DOCS / f"{name}.md").read_text(encoding="utf-8").split())
    for name, text in texts.items():
        assert f"above {limit} of the lift" in text and floor in text, name
        # The limits of the rule.
        assert "does not see a stall past the end of the table" in text, name
        assert "the drag, the side force and the moments" in text, name
