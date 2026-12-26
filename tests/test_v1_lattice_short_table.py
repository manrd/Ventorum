# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""The rating of the V1 coupling of the vortex lattice and the lifting line with a section polar table that is too short.

The strips outside the table hold its end lift. The coupling estimates the lift with a longer
table, as the coupling of the 3D panel method does (tests/test_v1_panel_short_table.py).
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
MODELS = pytest.mark.parametrize("model", ["vlm", "llt"])
COMPLETE = (-20.0, 22.0)


def _polar(first_deg, last_deg, zero_deg=0.0, circulation=None, cm=0.0, cm_slope=0.0):
    """Return the section curve of the study with another zero-lift angle [deg], a circulation lift and a moment curve."""
    points = study.section_polar(first_deg - zero_deg, last_deg - zero_deg)
    extra = {} if circulation is None else {"Cl_circulation_data": circulation * points.Cl_data}
    return vt.TabulatedAirfoil(name=f"{first_deg:g} to {last_deg:g}", alpha=points.alpha + math.radians(zero_deg),
                               Cl_data=points.Cl_data, Cd_data=points.Cd_data, Cm_data=cm + cm_slope * points.alpha, Re=1.0e6, **extra)


def _wing(semi_span=4.0, zero_deg=0.0, tip_chord=1.0, sweep_deg=0.0, twist_deg=0.0, **values):
    airfoil = vt.LinearAirfoil(alpha_L0=math.radians(zero_deg))
    return vt.LiftingSurface(name="Wing", semi_span=semi_span, sections=[
        vt.WingSection(y_frac=0.0, chord=1.0, airfoil=airfoil),
        vt.WingSection(y_frac=1.0, chord=tip_chord, airfoil=airfoil, twist=math.radians(twist_deg),
                       x_le=semi_span * math.tan(math.radians(sweep_deg)))], **values)


def _flap(deflection_deg, start=0.0, end=0.6):
    return [vt.ControlSurface(name="flap", eta_start=start, eta_end=end, hinge_x_c=0.75, deflection=math.radians(deflection_deg))]


def _solve(model, wing, alpha_deg, polars, *, settings=None, options=None, **condition):
    """Solve one condition or a list of angles [deg]."""
    angles = np.atleast_1d(alpha_deg)
    conditions = [vt.FlightCondition(V_inf=30.0, alpha=math.radians(a), **condition) for a in angles]
    values = dict(n_panels=12, n_chord=4 if model == "vlm" else None, spacing="uniform")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return solve_viscous(wing, conditions if np.ndim(alpha_deg) else conditions[0],
                             vt.SolverSettings(**{**values, **(settings or {})}), polars, model=model, **(options or {}))


def _without_rule(monkeypatch, *args, **kwargs):
    """Solve with the rule switched off."""
    with monkeypatch.context() as patch:
        patch.setattr(alpha_correction, "_HELD_LIFT_LIMIT", np.inf)
        return _solve(*args, **kwargs)


def _continued(polar):
    """Return the table continued past both ends with the slope of its last interval."""
    alpha, step = polar.alpha, math.radians(1.5)
    low, high = alpha[0] - step * np.arange(20, 0, -1), alpha[-1] + step * np.arange(1, 21)

    def extended(values):
        first, last = (values[1] - values[0]) / (alpha[1] - alpha[0]), (values[-1] - values[-2]) / (alpha[-1] - alpha[-2])
        return np.concatenate([values[0] + first * (low - alpha[0]), values, values[-1] + last * (high - alpha[-1])])

    fields = {key: extended(getattr(polar, key)) for key in ("Cl_data", "Cm_data", "Cl_circulation_data")
              if getattr(polar, key) is not None}
    new = np.concatenate([low, alpha, high])
    return dataclasses.replace(polar, name="continued", alpha=new, Cd_data=np.interp(new, alpha, polar.Cd_data), **fields)


def _record_estimates(monkeypatch) -> list:
    """Record the entry ``short_table`` of each wrong lift."""
    found = []
    original = alpha_correction._wrong_held_lift

    def record(*args):
        entry = original(*args)
        if entry is not None:
            found.append(entry)
        return entry

    monkeypatch.setattr(alpha_correction, "_wrong_held_lift", record)
    return found


def _notes(result) -> list[str]:
    return [note for note in result.details["notes"] if "does not contain their angle (largest correction" in note]


def _estimated_lift(result) -> float:
    """Return the lift coefficient [-] of the note, and check the lift of the result in it."""
    note, = _notes(result)
    given, estimated = map(float, re.search(r"changes CL from (-?\d+\.\d{3}) to (-?\d+\.\d{3})\.", note).groups())
    assert given == pytest.approx(result.totals.CL, abs=5.1e-4)
    return estimated


@MODELS
@pytest.mark.parametrize(("alpha_deg", "table", "error", "spacing"), [
    (10.0, (-20.0, 6.0), -0.22, "auto"), (6.0, (5.0, 22.0), 0.12, "uniform")], ids=["inner strips", "tips"])
def test_a_wrong_lift_is_rated_unreliable(monkeypatch, model, alpha_deg, table, error, spacing):
    """A result with a lift error above 5 % has the rating UNRELIABLE and a note with the estimated lift.

    Regression: the held strips capped the rating at MODERATE only. The inner strips of the default mesh hold the end
    of a table that stops at 6 deg, and the wing had the rating MODERATE with 22 % too little lift.
    """
    settings = dict(n_panels=40, spacing=spacing)
    result = _solve(model, _wing(), alpha_deg, _polar(*table), settings=settings)
    complete = _solve(model, _wing(), alpha_deg, _polar(*COMPLETE), settings=settings)
    former = _without_rule(monkeypatch, model, _wing(), alpha_deg, _polar(*table), settings=settings)
    assert result.converged and result.totals.CL / complete.totals.CL - 1.0 == pytest.approx(error, abs=0.025)
    trust, old = result.totals.trust, former.totals.trust
    assert trust.rating == trust.drag_rating == "UNRELIABLE" and old.rating == ("MODERATE" if model == "vlm" else "LOW")
    assert {**old.factors, "short_polar_table": trust_rules._SHORT_TABLE_PENALTY} == trust.factors
    note, = _notes(result)
    held = result.details["outside_table_strips"]
    turn = np.degrees(np.max(np.abs(result.details["delta"][held])))
    assert note in trust.warnings and not _notes(complete) and not _notes(former)
    assert note.startswith(f"{held.sum()} of {held.size} strips hold the end value of a polar table that does not contain "
                           f"their angle (largest correction {turn:.1f} deg).")
    assert _estimated_lift(result) == pytest.approx(complete.totals.CL, rel=0.012)
    # The rule reads the final state: the solution and the loads keep every bit.
    assert result.residual_history == former.residual_history
    for name in ("CL", "CDi", "CDp", "CD_total", "Cm", "Cl", "Cn", "CY"):
        assert getattr(result.totals, name) == getattr(former.totals, name), name
    np.testing.assert_array_equal(result.details["gamma"], former.details["gamma"])


@MODELS
def test_a_right_lift_keeps_the_rating(monkeypatch, model):
    """The lift error is 3.6 %, so the result does not change."""
    wing, settings, table = _wing(8.0), dict(n_panels=24), _polar(3.0, 22.0)
    result = _solve(model, wing, 4.0, table, settings=settings)
    complete = _solve(model, wing, 4.0, _polar(*COMPLETE), settings=settings)
    former = _without_rule(monkeypatch, model, wing, 4.0, table, settings=settings)
    assert result.converged and result.details["outside_table_strips"].any()
    assert 0.03 < result.totals.CL / complete.totals.CL - 1.0 < 0.05
    assert result.totals.trust == former.totals.trust and result.totals.trust.rating != "UNRELIABLE"
    assert result.details["notes"] == former.details["notes"]


@pytest.mark.parametrize(("table", "change"), [
    ((5.0, 22.0), dict(settings=dict(use_symmetry=False))),
    ((5.0, 22.0), dict(wing=dict(is_symmetric=False))),
    ((-22.0, -5.0), dict(alpha=-6.0)),
    ((5.0, 22.0), dict(condition=dict(p=1.0))),
    ((5.0, 22.0), dict(alpha=4.0, condition=dict(q=2.0))),
    ((5.0, 22.0), dict(condition=dict(r=3.0))),
    ((5.0, 22.0), dict(wing=dict(dihedral=math.radians(15.0)), condition=dict(beta=math.radians(10.0)))),
    ((5.0, 22.0), dict(wing=dict(dihedral=math.radians(40.0)))),
    ((-20.0, 4.0), dict(alpha=7.0, wing=dict(sweep_deg=25.0), condition=dict(beta=math.radians(8.0)))),
    ((4.0, 22.0), dict(wing=dict(tip_chord=0.4, twist_deg=-3.0))),
    ((3.0, 22.0), dict(wing=dict(controls=_flap(-10.0, 0.5, 1.0)))),
    ((-20.0, 4.0), dict(alpha=7.0, condition=dict(h=1.5))),
    ((-20.0, 4.0), dict(alpha=7.0, options=dict(decambering="fixed_lift"))),
], ids=["full mesh", "one side", "negative lift", "roll rate", "pitch rate", "yaw rate", "sideslip and dihedral", "dihedral",
        "swept wing in sideslip", "taper and twist", "flap", "ground", "fixed lift"])
@MODELS
def test_the_estimate_holds_in_each_mode(model, table, change):
    """The estimated lift is that of the complete table with other meshes, wings, flight states and load rules."""
    wing = _wing(**change.get("wing", {}))
    short, complete = (_solve(model, wing, change.get("alpha", 6.0), _polar(*t), settings=change.get("settings"),
                              options=change.get("options"), **change.get("condition", {})) for t in (table, COMPLETE))
    assert short.converged and complete.converged and not _notes(complete)
    assert abs(short.totals.CL / complete.totals.CL - 1.0) > 0.05
    assert _estimated_lift(short) == pytest.approx(complete.totals.CL, rel=0.015)
    assert short.totals.trust.rating == "UNRELIABLE"
    assert complete.totals.trust.score > short.totals.trust.score


@pytest.mark.parametrize(("table", "cm", "cm_slope", "circulation", "controls"), [
    ((5.0, 22.0), 0.0, 0.0, None, []), ((-20.0, 4.0), -0.05, 0.1, None, []), ((5.0, 22.0), 0.02, -0.1, None, []),
    ((-20.0, 4.0), 0.0, 0.0, 0.8, []), ((-20.0, 4.0), 0.0, 0.0, None, _flap(10.0))],
    ids=["tips", "rising moment", "falling moment", "circulation lift", "flap"])
def test_the_two_variable_mode_has_the_estimate(monkeypatch, table, cm, cm_slope, circulation, controls):
    """The Newton step has the lift and the moment rows. Both curves continue past the end of the table.

    Regression: a lift error of 27 % kept the rating MODERATE.
    """
    wing, alpha, options = _wing(controls=controls), 4.0 if controls else 6.5, dict(decambering="two_variable")
    values = dict(cm=cm, cm_slope=cm_slope, circulation=circulation)
    short, complete = (_solve("vlm", wing, alpha, _polar(*t, **values), options=options) for t in (table, COMPLETE))
    former = _without_rule(monkeypatch, "vlm", wing, alpha, _polar(*table, **values), options=options)
    assert short.converged and complete.converged and abs(short.totals.CL / complete.totals.CL - 1.0) > 0.08
    assert _estimated_lift(short) == pytest.approx(complete.totals.CL, rel=0.015)
    assert short.totals.trust.rating == "UNRELIABLE" and former.totals.trust.rating in ("MODERATE", "LOW")
    turn = np.abs(short.details["delta"]) + 0.5 * np.abs(short.details["delta2"])
    assert f"(largest correction {np.degrees(turn[short.details['outside_table_strips']].max()):.1f} deg)" in _notes(short)[0]


@pytest.mark.parametrize("table", [(5.0, 22.0), (-20.0, 4.0)], ids=["tips", "inner strips"])
@pytest.mark.parametrize(("model", "options"), [("vlm", {}), ("llt", {}), ("vlm", dict(decambering="two_variable"))],
                         ids=["lattice", "line", "two-variable"])
def test_the_estimate_is_exact_for_straight_curves(monkeypatch, model, options, table):
    """One Newton step solves the strip equations when the lift and the moment are straight lines."""
    def polar(first_deg, last_deg):
        alpha = np.radians(np.arange(first_deg, last_deg + 0.5))
        return vt.TabulatedAirfoil(name="line", alpha=alpha, Cl_data=5.6 * alpha, Cd_data=np.full(alpha.size, 0.01),
                                   Cm_data=-0.04 + 0.4 * alpha)

    found = []
    original = alpha_correction._held_lift_change

    def record(state, polars, lift_area, *args):
        change, known = original(state, polars, lift_area, *args)
        found.append((lift_area, lift_area @ state["cl"], change, known))
        return change, known

    monkeypatch.setattr(alpha_correction, "_held_lift_change", record)
    options = dict(options, tol=1e-11, max_iter=100)
    short, complete = (_solve(model, _wing(tip_chord=0.6), 6.0, polar(*t), options=options) for t in (table, COMPLETE))
    assert short.converged and complete.converged and short.details["outside_table_strips"].any()
    (lift_area, before, change, known), = found
    lift = float(lift_area @ complete.spanwise[0].Cl[-len(lift_area):])
    assert known and before + change == pytest.approx(lift, rel=1e-8) and abs(change) > 0.02 * lift


@pytest.mark.parametrize(("alpha_deg", "table"), [(4.0, (5.0, 22.0)), (6.0, (-20.0, 4.0))], ids=["tips", "inner strips"])
@pytest.mark.parametrize(("model", "height", "options"), [
    ("vlm", 0.3, {}), ("llt", 1.2, {}), ("vlm", 0.5, dict(decambering="two_variable"))], ids=["lattice", "line", "two-variable"])
def test_the_estimate_is_exact_for_straight_curves_near_the_ground(monkeypatch, model, height, options, alpha_deg,
                                                                  table):
    """One Newton step solves the strip equations, and the loads at the step give the lift near the ground.

    Regression: the estimate added the change of the circulation lift. The images of the bound vortices lower the
    speed along the chord, so the change of the force is smaller. The estimate of the change was up to 26 % too large.
    """
    def polar(first_deg, last_deg):
        alpha = np.radians(np.arange(first_deg, last_deg + 0.5))
        return vt.TabulatedAirfoil(name="line", alpha=alpha, Cl_data=5.6 * alpha, Cd_data=np.full(alpha.size, 0.01),
                                   Cm_data=-0.04 + 0.4 * alpha)

    found = _record_estimates(monkeypatch)
    options = dict(options, tol=1e-11, max_iter=100)
    short, complete = (_solve(model, _wing(tip_chord=0.6), alpha_deg, polar(*t), options=options, h=height)
                       for t in (table, COMPLETE))
    assert short.converged and complete.converged and short.details["outside_table_strips"].any()
    entry, = found
    CL, estimated = entry["CL"]
    assert CL == short.totals.CL and abs(estimated - CL) > 0.02 * CL
    assert estimated == pytest.approx(complete.totals.CL, rel=1e-8)


@pytest.mark.parametrize(("model", "height", "h_over_c", "alpha_deg", "table"), [
    ("vlm", 0.3, 0.3, 10.0, (-20.0, 6.0)), ("vlm", 0.3, 0.3, 6.0, (5.0, 22.0)), ("vlm", 0.6, None, 10.0, (-20.0, 6.0)),
    ("llt", 1.3, 1.3, 10.0, (-20.0, 6.0))], ids=["inner strips", "tips", "free-air polar", "lifting line"])
def test_the_estimate_is_close_to_the_continued_table_near_the_ground(monkeypatch, model, height, h_over_c, alpha_deg,
                                                                     table):
    """The estimated change of CL is within 2 % of the change that the table gives when its ends continue."""
    polar = _polar(*table)
    if h_over_c is not None:
        polar = dataclasses.replace(polar, h_over_c=h_over_c, Cl_circulation_data=polar.Cl_data)
    found = _record_estimates(monkeypatch)
    short = _solve(model, _wing(), alpha_deg, polar, settings=dict(n_panels=16), h=height)
    entry, = found
    continued = _solve(model, _wing(), alpha_deg, _continued(polar), settings=dict(n_panels=16), h=height)
    assert short.converged and continued.converged and short.totals.trust.rating == "UNRELIABLE"
    CL, estimated = entry["CL"]
    assert estimated - CL == pytest.approx(continued.totals.CL - CL, rel=0.02)


def test_the_estimate_near_the_ground_reads_no_new_section_data():
    """The loads of the estimate keep the section angles of the state, so they give no gap warning of their own.

    The polar bridges the interval at 3.25 deg, and no strip of the result reads there.
    Regression: a read at the angles of the estimate gave the gap warning of the polar.
    """
    deg = np.unique(np.r_[np.arange(-20.0, 5.5), 3.25, 3.5])
    deg = deg[deg <= 5.0]
    lift = study.section_polar(-20.0, 20.0).Cl(np.radians(deg))
    polar = vt.TabulatedAirfoil(name="gap", alpha=np.radians(deg), Cl_data=lift, Cd_data=0.008 + 0.01 * lift**2,
                                Cl_circulation_data=lift.copy(), h_over_c=0.5, Re=1.0e6,
                                gap_mask=np.abs(deg[:-1] - 3.25) < 1e-6)
    wing, settings = _wing(), vt.SolverSettings(n_panels=16, n_chord=4, spacing="uniform")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = solve_viscous(wing, vt.FlightCondition(V_inf=30.0, alpha=math.radians(8.0), h=0.5), settings, polar)
    assert result.converged and _notes(result) and not result.details["polar_gap_strips"].any()
    assert not any("a lookup is inside an angle interval" in str(w.message) for w in caught)


def test_a_right_lift_near_the_ground_keeps_the_rating(monkeypatch):
    """The lift error is 4.4 %, below the limit of the rule.

    Regression: the estimate from the circulation lift gave 5.3 %, and the result had the rating UNRELIABLE.
    """
    wing, settings, polar = _wing(), dict(n_panels=16), _polar(5.0, 22.0)
    result = _solve("vlm", wing, 6.0, polar, settings=settings, h=0.3)
    former = _without_rule(monkeypatch, "vlm", wing, 6.0, polar, settings=settings, h=0.3)
    continued = _solve("vlm", wing, 6.0, _continued(polar), settings=settings, h=0.3)
    assert result.converged and result.details["outside_table_strips"].any()
    assert 0.04 < result.totals.CL / continued.totals.CL - 1.0 < 0.05
    assert result.totals.trust == former.totals.trust and result.totals.trust.rating != "UNRELIABLE"
    assert result.details["notes"] == former.details["notes"]


@pytest.mark.parametrize("factor", [0.94, 0.7])
@pytest.mark.parametrize(("alpha_deg", "table"), [(6.0, (5.0, 22.0)), (7.0, (-20.0, 4.0))], ids=["tips", "inner strips"])
@MODELS
def test_the_estimate_reads_the_circulation_lift(model, alpha_deg, table, factor):
    """The coupling reads the circulation lift of a polar that has one, so the estimate continues this curve.

    Regression: a trial version continued the pressure lift. It gave a CL of 0.446 in place of 0.403.
    """
    short, complete = (_solve(model, _wing(), alpha_deg, _polar(*t, circulation=factor)) for t in (table, COMPLETE))
    assert short.converged and abs(short.totals.CL / complete.totals.CL - 1.0) > 0.05
    assert _estimated_lift(short) == pytest.approx(complete.totals.CL, rel=0.01)


@pytest.mark.parametrize("circulation", [None, 1.08])
@pytest.mark.parametrize("zero_deg", [0.0, -3.0])
def test_the_estimate_holds_with_a_ground_polar(zero_deg, circulation):
    """Near the ground, the section relation of a strip has the images of its vortices, with another slope."""
    def polar(first_deg, last_deg):
        angle, height = np.arange(first_deg, last_deg + 0.25, 0.5), np.array([0.2, 0.35, 0.6, 1.0, 2.0, 5.0])
        # The ground adds lift and slope to the free-air curve of the study.
        curve = study.section_polar(-30.0, 40.0)
        lift = np.array([(1.0 + 0.04 / h) * curve.Cl(np.radians((1.0 + 0.05 / h) * angle)) for h in height])
        lift = np.broadcast_to(lift, (2, 1, *lift.shape)).copy()
        extra = {} if circulation is None else {"Cl_circulation": circulation * lift}
        return PolarTable(Re=np.array([1.0e5, 1.0e8]), flap_deg=np.array([0.0]), alpha_deg=angle + zero_deg, Cl=lift,
                          Cd=0.008 + 0.01 * lift**2, Cm=0.0 * lift, h_over_c=height, **extra)

    short, complete = (_solve("vlm", _wing(zero_deg=zero_deg), 6.0 + zero_deg, polar(*t), h=0.6) for t in ((4.5, 16.0), (-14.0, 20.0)))
    assert short.converged and complete.converged and not complete.details["outside_table_strips"].any()
    assert short.totals.CL / complete.totals.CL > 1.06
    assert _estimated_lift(short) == pytest.approx(complete.totals.CL, rel=0.01)


@pytest.mark.parametrize("n_chord", [1, 4])
def test_a_flapped_strip_uses_the_zero_lift_angle_of_its_polar(monkeypatch, n_chord):
    """The lattice section and the polar of a strip with a flap have different zero-lift angles.

    The line to zero lift starts at the end of the table, so it needs the angle of the polar.
    """
    states = []
    original = alpha_correction._held_lift_change

    def record(state, polars, *args):
        states.append((state["section_zero"], polars))
        return original(state, polars, *args)

    monkeypatch.setattr(alpha_correction, "_held_lift_change", record)
    result = _solve("vlm", _wing(controls=_flap(20.0)), 2.0, _polar(4.0, 22.0), settings=dict(n_chord=n_chord))
    assert result.converged and result.details["outside_table_strips"].any()
    (angles, polars), = states
    # The table of a flapped strip has the lift of the clean section at an angle that the flap shifts.
    shift = [math.degrees(polar.alpha[0]) - 4.0 for polar in polars]
    assert min(shift) < -10.0 and max(shift) == pytest.approx(0.0, abs=1e-9)
    np.testing.assert_allclose(np.degrees(angles), shift, atol=1e-9)
    if n_chord > 1:
        # The zero-lift angle of the lattice section differs.
        flapped = np.array(shift) < -1.0
        section = np.degrees(result.details["alpha0_section"][-len(polars):])
        assert np.min(np.abs(section[flapped] - np.array(shift)[flapped])) > 0.1


@MODELS
@pytest.mark.parametrize(("twist_deg", "alpha_deg", "p", "table"), [
    (0.0, 0.0, 1.5, (-2.0, 2.0)), (-6.0, 2.5, 0.0, (-1.0, 22.0))], ids=["antisymmetric load", "washout"])
def test_a_small_error_near_zero_lift_keeps_the_rating(monkeypatch, model, twist_deg, alpha_deg, p, table):
    """The lift of an antisymmetric load is round-off, and so is its estimated change. The rating does not change."""
    wing, polar = _wing(twist_deg=twist_deg), _polar(*table)
    result = _solve(model, wing, alpha_deg, polar, p=p)
    complete = _solve(model, wing, alpha_deg, _polar(*COMPLETE), p=p)
    former = _without_rule(monkeypatch, model, wing, alpha_deg, polar, p=p)
    assert result.converged and result.details["outside_table_strips"].any()
    error = abs(result.totals.CL - complete.totals.CL)
    assert 0.05 * abs(complete.totals.CL) <= error < 0.015 or abs(complete.totals.CL) < 1e-12
    assert result.totals.trust == former.totals.trust and not _notes(result)


@MODELS
def test_a_table_past_the_stall_gives_no_lift(model):
    """The lift falls from the first point of the table. The factor stays, and the note gives no lift coefficient."""
    result, complete = (_solve(model, _wing(), 10.0, _polar(*table)) for table in ((16.0, 22.0), COMPLETE))
    note, = _notes(result)
    assert result.converged and result.totals.CL > 1.3 * complete.totals.CL
    assert result.totals.trust.rating == "UNRELIABLE" and "changes CL" not in note
    assert "so the lift with a longer table is not known." in note


@MODELS
def test_a_sweep_rates_each_angle_alone(model):
    """The held strips disappear at a higher angle of attack. The rule does not stay on, up or down the sweep."""
    angles = [6.0, 8.0, 12.0]
    polar = _polar(5.0, 22.0)
    up = _solve(model, _wing(), angles, polar)
    down = _solve(model, _wing(), angles[::-1], polar)[::-1]
    complete = _solve(model, _wing(), angles, _polar(*COMPLETE))
    wrong = [r.totals.CL / c.totals.CL > 1.05 for r, c in zip(up, complete, strict=True)]
    assert wrong[0] and not wrong[-1]
    for results in (up, down):
        assert [bool(_notes(r)) for r in results] == wrong
        assert [r.totals.trust.rating == "UNRELIABLE" for r in results] == wrong
    single = [_solve(model, _wing(), a, polar) for a in angles]
    np.testing.assert_allclose([r.totals.CL for r in up], [r.totals.CL for r in single], rtol=1e-7)


@MODELS
def test_a_solve_that_did_not_converge_has_no_estimate(model):
    """The equations of the strips are not closed, so a linear step from this state has no meaning."""
    result = _solve(model, _wing(), 10.0, _polar(-20.0, 6.0), options=dict(max_iter=1))
    assert not result.converged and result.details["outside_table_strips"].any()
    assert not _notes(result) and "short_polar_table" not in result.totals.trust.factors
    assert result.totals.trust.rating == "UNRELIABLE" and result.totals.trust.factors["numerical"] >= 0.5


def test_each_branch_has_its_own_estimate():
    """The section loses 65 % of its lift at once past 11 deg, so the wing has more than one solution.

    On the first one, some strips are past the stall and the estimate has no meaning. On another one, the inner strips
    are attached and the tip strips hold the first value of the table: only this lift can be estimated.
    """
    deg = np.arange(6.0, 22.5)
    lift = 5.9 * np.radians(np.where(deg <= 11.0, deg, 0.35 * 11.0))
    polar = vt.TabulatedAirfoil(name="sharp stall", alpha=np.radians(deg), Cl_data=lift, Cd_data=np.full(deg.size, 0.01))
    result = _solve("llt", _wing(2.5), 11.0, polar)
    branches = result.details["branches"]
    assert result.converged and len(branches) > 1 and not _notes(result) and not _notes(branches[0])
    noted = [branch for branch in branches if _notes(branch)]
    assert noted
    for branch in noted:
        held = branch.details["outside_table_strips"]
        assert branch.totals.CL == pytest.approx(0.785, abs=0.002) and _estimated_lift(branch) == pytest.approx(0.733, abs=0.003)
        assert held.sum() < result.details["outside_table_strips"].sum()
        assert _notes(branch)[0].startswith(f"{held.sum()} of 24 strips hold")
        assert "short_polar_table" in branch.totals.trust.factors


@MODELS
def test_a_fin_and_a_tail_count_with_their_lift(model):
    """A fin with a short table changes the side force and not the lift. A tail changes the lift by its part."""
    def surface(name, **values):
        return vt.LiftingSurface(name=name, semi_span=1.2, position=np.array([5.0, 0.0, 0.5]), sections=[
            vt.WingSection(y_frac=eta, chord=0.8, airfoil=vt.LinearAirfoil()) for eta in (0.0, 1.0)], **values)

    full = _polar(*COMPLETE)
    fin = vt.Aircraft(name="fin", surfaces=[_wing(), surface("Fin", is_symmetric=False, dihedral=0.5 * math.pi)])
    short, complete = (_solve(model, fin, 6.0, {"Wing": full, "Fin": polar}, beta=math.radians(8.0))
                       for polar in (_polar(8.0, 22.0), full))
    assert short.converged and short.details["outside_table_strips"].any()
    assert abs(short.totals.CY) > 1.5 * abs(complete.totals.CY)
    assert short.totals.CL == pytest.approx(complete.totals.CL, rel=5e-3) and not _notes(short)
    tail = vt.Aircraft(name="tail", surfaces=[_wing(), surface("Tail")])
    for start, wrong in ((3.0, False), (5.0, True)):
        short, complete = (_solve(model, tail, 6.0, {"Wing": full, "Tail": polar}) for polar in (_polar(start, 22.0), full))
        assert short.converged and short.details["outside_table_strips"].any()
        assert (short.totals.CL > 1.05 * complete.totals.CL) is wrong and bool(_notes(short)) is wrong
        if wrong:
            assert _estimated_lift(short) == pytest.approx(complete.totals.CL, rel=5e-3)


@MODELS
def test_the_estimate_replaces_the_note_of_the_correction_limit(monkeypatch, model):
    """A narrow tip strip needs a correction of more than 90 deg. The state gets one note."""
    settings = dict(n_panels=40, spacing="auto")
    wrong, right = (_solve(model, _wing(), alpha, _polar(first, 22.0), settings=settings) for alpha, first in ((6.0, 5.0), (8.0, 4.0)))
    for result, estimated in ((wrong, True), (right, False)):
        held = result.details["outside_table_strips"]
        assert result.converged and np.degrees(np.max(np.abs(result.details["delta"][held]))) > 90.0
        assert sum("does not contain their angle" in note for note in result.details["notes"]) == 1
        assert bool(_notes(result)) is estimated
        assert result.totals.trust.rating == "UNRELIABLE" and result.totals.trust.factors["short_polar_table"] == 0.35


def test_the_estimate_shows_the_error_and_the_correction_does_not():
    """The cases of the manual: the estimate is within 0.7 % of the lift, and no limit of the angle separates the errors."""
    for model in ("vlm", "llt"):
        rows = study.measure(study.LATTICE_CASES, model)
        error, estimate, turn = (np.array([row[key] for row in rows]) for key in ("CL", "estimate", "turn_deg"))
        assert np.max(np.abs(estimate - error)) < 0.8
        wrong = np.abs(error) > 100.0 * alpha_correction._HELD_LIFT_LIMIT
        np.testing.assert_array_equal([bool(_notes(row["short"])) for row in rows], wrong)
        assert turn[wrong].min() < 2.0 and turn[~wrong].max() > 25.0
        # The error of the induced drag is larger, also with a right lift.
        assert max(abs(row["CDi"]) for row, bad in zip(rows, wrong, strict=True) if not bad) > 20.0


def test_the_pages_describe_the_rule_for_all_models():
    """The section of the theory page has no solver in its title, and the pages do not exclude the lattice."""
    page = (DOCS / "theory" / "viscous_alpha_correction.md").read_text(encoding="utf-8")
    text = " ".join(page.split())
    assert "### Lift error of a short table\n" in page.replace("\r\n", "\n")
    assert "The vortex lattice, the lifting line and the 3D panel method use the same rule." in text
    assert "do not make this estimate" not in text and "does not make this estimate" in text  # The time history.
    assert "A time history with section polars does not make this check." in " ".join(
        (DOCS / "user" / "solvers.md").read_text(encoding="utf-8").split())


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
@MODELS
def test_the_gpu_gives_the_same_estimate_near_the_ground(model, precision):
    """The loads of the step come from the GPU solve of the strip responses."""
    if not gpu.available():
        pytest.skip("Needs CUDA.")
    settings, height = dict(n_panels=40, spacing="uniform"), 0.3 if model == "vlm" else 1.3
    polar = _polar(-20.0, 6.0)
    host = _solve(model, _wing(), 10.0, polar, settings=settings, h=height)
    device, previous = gpu.get_device(), gpu._precision
    try:
        gpu.set_device("gpu")
        gpu.set_precision(precision)
        result = _solve(model, _wing(), 10.0, polar, settings=settings, h=height)
    finally:
        gpu.set_device(device)
        gpu.set_precision(previous)
        gpu.release()
    assert result.details["dispatch"]["device"] == "gpu"
    assert result.totals.trust.rating == host.totals.trust.rating == "UNRELIABLE"
    assert _estimated_lift(result) == pytest.approx(_estimated_lift(host), abs=1.1e-3)


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize(("alpha_deg", "table", "p"), [(10.0, (-20.0, 6.0), 0.0), (4.0, (3.0, 22.0), 0.0), (0.0, (-2.0, 2.0), 1.5)],
                         ids=["inner strips", "tips", "antisymmetric load"])
@MODELS
def test_the_gpu_gives_the_same_rating(model, alpha_deg, table, p, precision):
    """The rule reads the strip response of the GPU solve."""
    if not gpu.available():
        pytest.skip("Needs CUDA.")
    settings = dict(n_panels=40, spacing="uniform")
    host = _solve(model, _wing(), alpha_deg, _polar(*table), settings=settings, p=p)
    device, previous = gpu.get_device(), gpu._precision
    try:
        gpu.set_device("gpu")
        gpu.set_precision(precision)
        result = _solve(model, _wing(), alpha_deg, _polar(*table), settings=settings, p=p)
    finally:
        gpu.set_device(device)
        gpu.set_precision(previous)
        gpu.release()
    assert result.details["dispatch"]["device"] == "gpu"
    assert result.totals.trust.rating == host.totals.trust.rating and bool(_notes(result)) == bool(_notes(host)) == (alpha_deg > 0.0)
    if _notes(host):
        assert _estimated_lift(result) == pytest.approx(_estimated_lift(host), abs=1.1e-3)
