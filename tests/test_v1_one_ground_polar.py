# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""One section polar of a ground height in the viscous coupling.

``PolarTable.at(..., h_over_c=...)`` gives such a polar, with the field
``h_over_c``. It holds the 2D ground effect of the section at this height, and
the images of the wing hold it too. The coupling must count it once, and the
change of the lift with the height must come from the images of the wing. The
ideal polars come from ``validation/v1_ground_camber.py``.
"""

from __future__ import annotations

import dataclasses
import math
import warnings

import numpy as np
import pytest

import ventorum as vt
from test_thick_wing_ground_trust import _condition as thick_condition
from test_thick_wing_ground_trust import _wing as thick_wing
from test_v1_ground_lift_definition import _linear_free_polar, _wing_and_fin
from validation.v1_ground_camber import SECTIONS, ideal_polar, make_wing, middle_lift, one_polar, section_lift, thick_polar
from ventorum import LLTSettings, gpu
from ventorum.aero.polar_table import PolarTable
from ventorum.aero.system import ground_plane_from_condition
from ventorum.core.datatypes import FlightCondition, SolverSettings
from ventorum.core.errors import InputError
from ventorum.solvers.factory import make_solver
from ventorum.viscous import _strip_reads
from ventorum.viscous.alpha_correction import (
    _GROUND_LIFT_NOTE,
    _POLAR_HEIGHT_NOTE,
    _level_flap_factor,
    _section_flap_shift,
    _StripPolars,
    solve_viscous,
)

FLAT, TURNED, LINE = SECTIONS.values()
#: Names of the sections in the test output.
NAMES = {FLAT: "flat", TURNED: "turned normal", LINE: "mean line"}
HINGE = 0.75


@pytest.fixture(autouse=True)
def _cpu():
    previous = gpu.get_device()
    gpu.set_device("cpu")
    yield
    gpu.set_device(previous)


def _case(h, alpha_deg=4.0, **state):
    return FlightCondition(V_inf=30.0, alpha=math.radians(alpha_deg), h=h, **state)


SETTINGS = {
    "vlm": SolverSettings(solver_type="vlm", n_panels=8, n_chord=8),
    "llt": LLTSettings(solver_type="linear", n_panels=8),
    "panel3d": SolverSettings(solver_type="panel3d", n_panels=6, n_chord=12),
}


def _solve(wing, case, polar, model="vlm", settings=None, **options):
    """Return the coupled result and the texts of its runtime warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = solve_viscous(wing, case, settings or SETTINGS[model], polar, model=model, **options)
    return result, [str(w.message) for w in caught]


def _height_notes(texts):
    return [text for text in texts if text.startswith(_POLAR_HEIGHT_NOTE)]


# ── The same result as the table ─────────────────────────────────────────────

@pytest.mark.parametrize("model, section, decambering", [
    ("vlm", FLAT, "one_variable"), ("vlm", TURNED, "one_variable"), ("vlm", LINE, "one_variable"),
    ("vlm", TURNED, "two_variable"), ("vlm", TURNED, "fixed_lift"),
    ("llt", FLAT, "one_variable"), ("llt", TURNED, "one_variable"),
], ids=NAMES.get)
def test_one_polar_gives_the_result_of_the_table(model, section, decambering):
    """The lift gain near the ground was up to 3.7 % of CL larger than with the table."""
    h = 1.2 if model == "llt" else 0.5
    wing = make_wing(section, 8.0)
    table, _ = _solve(wing, _case(h), ideal_polar(section, h), model, decambering=decambering, tol=1e-11)
    one, texts = _solve(wing, _case(h), one_polar(section, h), model, decambering=decambering, tol=1e-11)
    for key in ("lift_slope_section", "alpha0_section", "delta", "alpha_eff", "gamma"):
        np.testing.assert_allclose(one.details[key], table.details[key], rtol=1e-8, atol=1e-10, err_msg=key)
    for name in ("CL", "CDi", "Cm"):
        assert getattr(one.totals, name) == pytest.approx(getattr(table.totals, name), rel=1e-8, abs=1e-10)
    assert one.totals.trust.rating == table.totals.trust.rating
    assert not _height_notes(texts)


@pytest.mark.slow
def test_the_panel_coupling_reads_one_polar_as_the_table_too():
    """The three models share the polar resolver."""
    wing, case, table = thick_wing("0012"), thick_condition(0.55), _thick_table((0.1, 0.4, 0.8, 2.0))
    expected, _ = _solve(wing, case, table, "panel3d")
    h = float(expected.details["strip_h_over_c"][0])
    one, texts = _solve(wing, case, table.at(Re=1e6, flap_deg=0.0, h_over_c=h), "panel3d")
    assert one.totals.CL == pytest.approx(expected.totals.CL, rel=1e-8)
    assert not _height_notes(texts)


@pytest.mark.slow
@pytest.mark.parametrize("h", [0.5, None])
def test_the_panel_coupling_follows_the_panel_method_with_a_polar_of_any_height(h):
    """The panels have the thickness, so the inviscid polar of a thick section gives the inviscid result at each height."""
    wing = make_wing(FLAT, 6.0)
    for section in wing.surfaces[0].sections:
        section.shape = "0012"
    plain = vt.analyze(wing, _case(h), SETTINGS["panel3d"]).totals.CL
    for made in (0.5, 1.5):
        result, texts = _solve(wing, _case(h), thick_polar("0012", made), "panel3d", tol=1e-8)
        assert result.totals.CL == pytest.approx(plain, rel=1e-2), made
        assert len(_height_notes(texts)) == (made != h)


def _thick_table(heights):
    """Return a smooth ground table with drag for the thick sections."""
    angles = np.arange(-8.0, 14.1, 1.0)
    lift = np.array([[6.0 * math.radians(a) * (1.0 + 0.06 / h**2) for a in angles] for h in heights])
    lift = np.stack([lift, lift])[:, None]
    return PolarTable(Re=np.array([1e4, 1e9]), flap_deg=np.array([0.0]), alpha_deg=angles, Cl=lift,
                         Cd=np.full_like(lift, 0.01), Cm=np.zeros_like(lift), h_over_c=np.array(heights), Cl_circulation=lift)


def test_a_polar_without_circulation_lift_has_the_note_of_the_ground_table():
    polar = dataclasses.replace(one_polar(FLAT, 0.5), Cl_circulation_data=None)
    result, _ = _solve(make_wing(FLAT, 8.0), _case(0.5), polar)
    assert _GROUND_LIFT_NOTE in result.totals.trust.warnings


# ── Another height ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("h", [0.4, 1.2, 3.0])
@pytest.mark.parametrize("section", [FLAT, TURNED, LINE], ids=NAMES.get)
def test_a_long_wing_has_the_lift_of_its_own_height(section, h):
    """The polar holds the ground effect of h/c 0.6 only. With the images at the strip, the lift was that of 0.6.

    The polar is read at the angle of its own height, up to 0.7 deg from the angle of the wing. The pitch of its
    section gives the rest of the difference.
    """
    settings = dataclasses.replace(SETTINGS["vlm"], n_panels=24, spacing="uniform")
    result, texts = _solve(make_wing(section, 150.0), _case(h), one_polar(section, 0.6), settings=settings, tol=1e-10)
    assert middle_lift(result) == pytest.approx(section_lift(section.line, math.radians(4.0), h), rel=8e-3)
    note, = _height_notes(texts)
    assert f"24 of 24 strips are at h/c {h:g}, but" in note and "made at h/c 0.6." in note
    assert "a polar table with a height axis" in note
    assert note in result.totals.trust.warnings and note in result.details["notes"]


def _height_slope(wing, h, polar, model="vlm"):
    """Return CL and its derivative with h/c."""
    step = 0.05 * h
    low, middle, high = (_solve(wing, _case(x), polar, model, tol=1e-11)[0].totals.CL for x in (h - step, h, h + step))
    return middle, (high - low) / (2.0 * step)


@pytest.mark.parametrize("aspect_ratio", [8.0, 20.0])
@pytest.mark.parametrize("made", [0.4, 0.6, 1.0, 2.0])
def test_one_polar_follows_the_table_in_a_height_sweep(aspect_ratio, made):
    """Before, dCL/dh had the wrong sign at aspect ratio 20 and h/c 0.4, and CL was up to 13 % wrong."""
    wing, polar = make_wing(TURNED, aspect_ratio), one_polar(TURNED, made)
    for h in (0.4, 0.6, 1.0, 2.0):
        lift, slope = _height_slope(wing, h, polar)
        expected, table_slope = _height_slope(wing, h, ideal_polar(TURNED, h))
        assert lift == pytest.approx(expected, rel=1.2e-2), h
        assert slope == pytest.approx(table_slope, rel=0.1), h


def test_the_lifting_line_follows_the_table_too():
    wing, polar = make_wing(TURNED, 20.0), one_polar(TURNED, 1.3)
    for h in (1.3, 2.5):
        lift, slope = _height_slope(wing, h, polar, "llt")
        expected, table_slope = _height_slope(wing, h, ideal_polar(TURNED, h), "llt")
        assert lift == pytest.approx(expected, rel=5e-3), h
        assert slope == pytest.approx(table_slope, rel=0.15), h


def test_the_moment_changes_with_the_height_as_in_the_lattice():
    """With the moment at a fixed lift, the ground effect counts once in Cm too."""
    wing, polar, step = make_wing(TURNED, 8.0), _with_moment(TURNED, 1.0), 0.01

    def slope(h, solve):
        return (solve(h + step).totals.Cm - solve(h - step).totals.Cm) / (2.0 * step)

    for h in (0.4, 0.6, 1.0):
        expected = slope(h, lambda x: vt.analyze(wing, _case(x), SETTINGS["vlm"]))
        got = slope(h, lambda x: _solve(wing, _case(x), polar, decambering="fixed_lift", tol=1e-11)[0])
        assert got == pytest.approx(expected, rel=0.03), h


def _with_moment(section, h):
    """Return the ideal polar with the quarter-chord moment of the same section: a long wing without polars gives it."""
    polar = one_polar(section, h)
    wing, settings = make_wing(section, 150.0), dataclasses.replace(SETTINGS["vlm"], n_panels=24, spacing="uniform")
    moment = [vt.analyze(wing, _case(h, math.degrees(a)), settings).totals.Cm for a in polar.alpha]
    return dataclasses.replace(polar, Cm_data=np.array(moment))


@pytest.mark.parametrize("dihedral_deg, h", [(5.0, 0.6), (10.0, 0.5), (10.0, 1.0)])
def test_a_wing_with_dihedral_follows_the_table(dihedral_deg, h):
    """Each strip has another height. The table has the heights of all strips."""
    wing = make_wing(TURNED, 8.0)
    wing.surfaces[0].dihedral = math.radians(dihedral_deg)
    parts = [ideal_polar(TURNED, x) for x in (0.6, 1.0, 1.7)]
    table = dataclasses.replace(parts[0], h_over_c=np.concatenate([p.h_over_c for p in parts]), **{
        name: np.concatenate([getattr(p, name) for p in parts], axis=2) for name in ("Cl", "Cd", "Cm", "Cl_circulation")})
    expected, _ = _solve(wing, _case(h), table, tol=1e-10)
    result, texts = _solve(wing, _case(h), one_polar(TURNED, 0.8), tol=1e-10)
    assert result.totals.CL == pytest.approx(expected.totals.CL, rel=5e-3)
    assert len(_height_notes(texts)) == 1


@pytest.mark.parametrize("h", [1.0, None])
def test_a_sweep_gives_the_same_bits_as_single_solves(h):
    """The lattice keeps its section relations, and the ground line of the polar turns with alpha, also in free air."""
    wing, polar, cases = make_wing(TURNED, 8.0), one_polar(TURNED, 0.5), [_case(h, a) for a in (0.0, 4.0, 8.0)]
    swept, _ = _solve(wing, cases, polar, tol=1e-11)
    for case, result in zip(cases, swept):
        single, _ = _solve(wing, case, polar, tol=1e-11)
        np.testing.assert_array_equal(result.details["lift_slope_section"], single.details["lift_slope_section"])
        np.testing.assert_array_equal(result.details["alpha0_section"], single.details["alpha0_section"])


@pytest.mark.parametrize("height", [0.0, -0.5, math.nan, math.inf])
@pytest.mark.parametrize("model", ["vlm", "llt"])
def test_a_polar_height_that_is_not_positive_and_finite_is_refused(model, height):
    """A flap with a polar of the height 0 gave CL 1.36 in place of 0.98 without a message."""
    polar = dataclasses.replace(one_polar(FLAT, 1.2), h_over_c=height)
    with pytest.raises(InputError, match="h_over_c"):
        _solve(make_wing(FLAT, 8.0, 5.0), _case(1.2), polar, model)


def test_a_section_below_the_ground_of_its_polar_is_refused():
    with pytest.raises(ValueError, match="An edge of this section is below the ground of the polar"):
        _solve(make_wing(FLAT, 8.0), _case(None, 14.0), one_polar(FLAT, 0.15))


def test_a_sweep_of_heights_warns_once():
    results, texts = _solve(make_wing(FLAT, 8.0), [_case(h) for h in (0.6, 0.7, 0.8)], one_polar(FLAT, 0.6))
    assert [bool(_height_notes(r.totals.trust.warnings)) for r in results] == [False, True, True]
    assert len(_height_notes(texts)) == 1


@pytest.mark.parametrize("model", ["vlm", "llt"])
@pytest.mark.parametrize("section", [FLAT, TURNED], ids=NAMES.get)
def test_free_air_does_not_get_the_ground_effect_of_the_polar(model, section):
    """The polar of h/c 0.8 gave 3 to 5 % too much lift."""
    wing, polar = make_wing(section, 8.0), one_polar(section, 0.8)
    result, texts = _solve(wing, _case(None), polar, model, tol=1e-11)
    expected, silent = _solve(wing, _case(None), one_polar(section, None), model, tol=1e-11)
    assert result.totals.CL == pytest.approx(expected.totals.CL, rel=8e-3)
    note, = _height_notes(texts)
    assert "in free air" in note and note.endswith("Use a free-air polar.")
    assert not _height_notes(silent)


def test_the_thick_wing_rule_stays_when_the_polar_has_another_height():
    """Only a polar at the height of the strips holds the thickness effect of the gap."""
    wing, case = thick_wing("0018"), thick_condition(0.1)
    height = float(_solve(wing, case, _thick_table((0.05, 5.0)))[0].details["strip_h_over_c"][0])
    factors = []
    for h in (height, 2.0):
        polar = _thick_table((0.9 * h, h, 1.1 * h)).at(Re=1e6, flap_deg=0.0, h_over_c=h)
        trust = _solve(wing, case, polar)[0].totals.trust
        factors.append("thick_wing_ground" in trust.factors)
        text, = [w for w in trust.warnings if w.startswith(("Strong ground effect", "Extreme ground proximity"))]
        assert ("include 2D thickness" in text) == (h == height)
    assert factors == [False, True]


@pytest.mark.parametrize("h", [0.6, None])
def test_a_fin_reads_a_polar_of_one_ground_height(h):
    """The rule needs no ground plane, so a steep strip has the side force of its free-air polar."""
    aircraft, case = _wing_and_fin(), _case(h, beta=math.radians(5.0))
    wing_name = aircraft.surfaces[0].name
    wing_polar = one_polar(FLAT, h)
    expected, _ = _solve(aircraft, case, {wing_name: wing_polar, "fin": one_polar(FLAT, None)}, tol=1e-10)
    result, texts = _solve(aircraft, case, {wing_name: wing_polar, "fin": one_polar(FLAT, 0.6)}, tol=1e-10)
    for name in ("CY", "Cn"):
        assert getattr(result.totals, name) == pytest.approx(getattr(expected.totals, name), rel=2e-2)
    note, = _height_notes(texts)
    assert ("steeper than 60 deg" in note and "a free-air polar for the steep strips" in note) == (h is not None)


def test_a_steep_strip_still_refuses_a_ground_table():
    aircraft = _wing_and_fin()
    with pytest.raises(ValueError, match="'fin' has a strip at 86.0 deg .* a table with a height axis"):
        _solve(aircraft, _case(0.6), ideal_polar(FLAT, 0.6))
    result, _ = _solve(aircraft, _case(0.6), {aircraft.surfaces[0].name: ideal_polar(FLAT, 0.6), "fin": _linear_free_polar()})
    assert result.converged


# ── Flap ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("h", [0.3, 0.8])
def test_the_level_flap_factor_is_that_of_the_strip_section(h):
    wing, case = make_wing(FLAT, 8.0, 5.0), _case(h, 0.0)
    lattice = make_solver("vlm").build(wing, SETTINGS["vlm"], case, None, wing.moment_reference())
    ground = ground_plane_from_condition(lattice, case, wing.moment_reference())
    expected = _section_flap_shift(lattice, 0, HINGE, ground) / _section_flap_shift(lattice, 0, HINGE, None)
    assert _level_flap_factor(HINGE, h) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("h", [0.3, 0.6, 1.2])
@pytest.mark.parametrize("section", [FLAT, TURNED, LINE], ids=NAMES.get)
def test_a_flap_on_one_ground_polar_gives_the_lift_of_the_lattice(section, h):
    """The coupling adds the flap to the ideal polar of the clean section and reads it at a larger angle.

    The polar then holds the ground effect of the clean section at that angle, and the coupling takes this out.
    """
    wing, settings = make_wing(section, 8.0, 10.0), dataclasses.replace(SETTINGS["vlm"], n_panels=16)
    result, _ = _solve(wing, _case(h), one_polar(section, h), settings=settings, tol=1e-10)
    assert result.totals.CL == pytest.approx(vt.analyze(wing, _case(h), settings).totals.CL, rel=4e-3)


@pytest.mark.parametrize("h", [0.5, 1.5, None])
def test_a_flap_on_one_polar_of_another_height_gives_the_lift_of_the_lattice(h):
    wing = make_wing(TURNED, 8.0, 10.0)
    result, _ = _solve(wing, _case(h), one_polar(TURNED, 0.7), tol=1e-10)
    assert result.totals.CL == pytest.approx(vt.analyze(wing, _case(h), SETTINGS["vlm"]).totals.CL, rel=1.2e-2)


@pytest.mark.parametrize("h", [0.3, 0.6])
def test_an_ideal_polar_with_a_flap_gives_no_correction(h):
    """A long wing reads its ideal polar at its own angle. The rest is the small-angle form of the relation."""
    settings = dataclasses.replace(SETTINGS["vlm"], n_panels=24, spacing="uniform")
    result, _ = _solve(make_wing(FLAT, 150.0, 10.0), _case(h), one_polar(FLAT, h), settings=settings, tol=1e-10)
    middle = np.argmin(np.abs(result.spanwise[0].y))
    assert abs(result.details["delta"][middle]) < math.radians(0.06)


@pytest.mark.parametrize("zeros", [False, True], ids=["no Cm data", "Cm zeros"])
@pytest.mark.parametrize("h", [0.4, 1.0, None])
def test_the_flap_moment_of_one_polar_counts_once(h, zeros):
    """The coupling adds the moment of the flap to the clean polar, and the loads take the same out.

    The ideal polar has a column of zeros as its moment, which is not that of the section near the ground. Without
    moment data, the coupling keeps the lattice moment. A column of zeros is a moment: the section has none, so the
    coupling takes the ground moment of the section out, and a note says so.
    """
    wing = make_wing(FLAT, 8.0, 10.0)
    polar = one_polar(FLAT, h) if zeros else dataclasses.replace(one_polar(FLAT, h), Cm_data=None)
    result, _ = _solve(wing, _case(h), polar, tol=1e-10)
    plain = vt.analyze(wing, _case(h), SETTINGS["vlm"]).totals.Cm
    notes = [note for note in result.details["notes"] if "whose Cm values are all zero" in note]
    if zeros and h is not None:
        assert len(notes) == 1 and "8 of 8 strips" in notes[0]
        assert abs(result.totals.Cm - plain) > 5e-3
    else:
        assert not notes
        assert result.totals.Cm == pytest.approx(plain, abs=1e-3)


def test_a_flap_that_puts_the_polar_section_below_its_ground_is_refused():
    """The strip is above the line at 6 deg. The polar is read at a larger angle, and its section is not."""
    with pytest.raises(ValueError, match="reads its polar with the section at"):
        _solve(make_wing(FLAT, 8.0, 20.0), _case(None, 6.0), one_polar(FLAT, 0.15))


# ── Unsteady run and gradients ───────────────────────────────────────────────

def test_an_unsteady_run_reads_one_polar_as_the_steady_coupling():
    from ventorum.unsteady.response import time_response

    wing, settings = make_wing(TURNED, 8.0), SETTINGS["vlm"]

    def run(h, polar):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return time_response(wing, _case(h), settings, n_steps=2, initial_wake="steady", polars=polar)

    table, one = run(0.6, ideal_polar(TURNED, 0.6)), run(0.6, one_polar(TURNED, 0.6))
    np.testing.assert_allclose(one.CL, table.CL, rtol=1e-8)
    assert not _height_notes(one.trust.warnings)
    for h in (0.6, None):
        polar = one_polar(TURNED, 1.0)
        other = run(h, polar)
        assert len(_height_notes(other.trust.warnings)) == 1
        free = run(h, one_polar(TURNED, None))
        # The march has two modes, because the polars have moment data.
        steady, steady_free = (_solve(wing, _case(h), p, decambering="two_variable", tol=1e-11)[0].totals.CL
                               for p in (polar, one_polar(TURNED, None)))
        assert other.CL[-1] / free.CL[-1] == pytest.approx(steady / steady_free, rel=2e-4)


@pytest.mark.parametrize("h", [0.5, None])
@pytest.mark.parametrize("section", [FLAT, TURNED], ids=NAMES.get)
def test_a_commanded_flap_with_one_polar_gives_the_result_of_a_built_flap(section, h):
    """The lattice of a control that starts at 0 deg has no separate normals of the clean section."""
    from ventorum.unsteady.response import time_response

    settings, lift = dataclasses.replace(SETTINGS["vlm"], n_panels=4, n_chord=4), []
    for built_deg in (6.0, 0.0):
        wing = make_wing(section, 6.0, 6.0)
        wing.surfaces[0].controls[0].deflection = math.radians(built_deg)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lift.append(time_response(wing, _case(h), settings, n_steps=2, initial_wake="steady", polars=one_polar(section, 0.5),
                                      controls={"flap": np.full(3, math.radians(6.0))}).CL)
    np.testing.assert_allclose(lift[1], lift[0], rtol=1e-9)


def test_a_motion_in_height_gives_one_note():
    """The note names the heights of the strips. Each step of the motion had its own note."""
    from ventorum.unsteady.response import time_response

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = time_response(make_wing(FLAT, 8.0), _case(0.8), SETTINGS["vlm"], n_steps=5, motion={"z": np.linspace(0.0, 0.2, 6)},
                               initial_wake="steady", polars=one_polar(FLAT, 0.8))
    note, = _height_notes(result.trust.warnings)
    assert "made at h/c 0.8." in note


def test_the_ground_line_of_the_polar_follows_a_pitch_motion(monkeypatch):
    """The unsteady reads keep their values while the inputs do not change. The attitude is such an input."""
    from ventorum.unsteady.response import time_response

    angles, real = [], _strip_reads._polar_ground_lines

    def record(*args):
        lines = real(*args)
        angles.append(np.arctan2(-lines[:, 0], lines[:, 1]))
        return lines

    monkeypatch.setattr(_strip_reads, "_polar_ground_lines", record)
    pitch = np.linspace(0.0, 0.05, 5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        time_response(make_wing(FLAT, 8.0), _case(None, 2.0), SETTINGS["vlm"], n_steps=4, motion={"pitch": pitch},
                      initial_wake="steady", polars=one_polar(FLAT, 0.6))
    np.testing.assert_allclose(angles[0], math.radians(2.0), rtol=1e-9)
    np.testing.assert_allclose(angles[-1], math.radians(2.0) + pitch[-1], rtol=1e-9)


@pytest.mark.parametrize("model, h, made, flap_deg, rates", [
    ("vlm", 0.6, 0.6, 0.0, False), ("vlm", 0.6, 0.4, 6.0, False), ("vlm", 0.9, 0.4, 0.0, True), ("vlm", None, 0.4, 6.0, False),
    ("llt", 1.3, 1.3, 0.0, False), ("llt", 1.3, 0.8, 0.0, True), ("llt", None, 0.8, 0.0, False),
])
def test_gradients_with_one_ground_polar_match_differences(model, h, made, flap_deg, rates):
    """The ground line of the polar turns with the onset of the strip, also in free air and with body rates.

    A polar with another slope than the section makes the terms of the coupling visible. The dihedral gives beta a part
    in the angle of the sections.
    """
    wing, settings = make_wing(TURNED, 6.0, flap_deg), dataclasses.replace(SETTINGS[model], n_panels=6)
    wing.surfaces[0].dihedral = math.radians(5.0)
    ideal = one_polar(TURNED, made)
    polar = dataclasses.replace(ideal, Cl_data=0.85 * ideal.Cl_data, Cl_circulation_data=0.85 * ideal.Cl_circulation_data,
                                Cd_data=0.01 + 0.02 * ideal.alpha**2)
    turn = {"p": 0.8, "q": 0.5, "r": 0.3} if rates else {}
    case = _case(h, 4.0, beta=math.radians(2.0), phi=0.0 if h is None else math.radians(3.0), **turn)
    outputs = ("CL", "CD", "Cm", "Cl")
    inputs = ("alpha", "beta", "V_inf", "reference", *(() if h is None else ("h",)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = vt.gradients(wing, case, settings, outputs=outputs, wrt=inputs, coupling="v1", polars=polar, tol=1e-13)

        def totals(**change):
            aircraft = wing.clone()
            if "z" in change:
                aircraft.ref_point = np.asarray(wing.moment_reference(), dtype=float) + [0.0, 0.0, change.pop("z")]
            got = solve_viscous(aircraft, dataclasses.replace(case, **change), settings, polar, model=model, tol=1e-13).totals
            return np.array([got.CL, got.CD_total, got.Cm, got.Cl])

        step = 1e-5
        for name in ("z", *(name for name in inputs if name != "reference")):
            start = 0.0 if name == "z" else getattr(case, name)
            expected = (totals(**{name: start + step}) - totals(**{name: start - step})) / (2 * step)
            got = [result.jacobian[o]["reference"]["ref_point"][2] if name == "z" else result.jacobian[o][name] for o in outputs]
            np.testing.assert_allclose(got, expected, rtol=2e-6, atol=2e-8, err_msg=name)


def test_the_gradients_of_a_flapped_table_with_one_height_match_differences(monkeypatch):
    """The table does not change with the height, and the images of its section relation do not either.

    The section relation moved with the strip before, so ``dCL/dh`` lost its 2D part. The ground factor of the flap
    shift turns with ``alpha``.
    """
    h, flap_deg, wing = 0.6, 6.0, make_wing(TURNED, 6.0, 6.0)
    table = ideal_polar(TURNED, h, flap_deg)
    at = slice(2, 3)
    one = dataclasses.replace(table, Cl=0.85 * table.Cl[:, :, at], Cd=table.Cd[:, :, at] + 0.01, Cm=table.Cm[:, :, at] - 0.03,
                              h_over_c=table.h_over_c[at], Cl_circulation=0.85 * table.Cl_circulation[:, :, at])
    case, settings = _case(h, 4.0, beta=math.radians(2.0)), dataclasses.replace(SETTINGS["vlm"], n_panels=6)
    lattice_lift = [vt.analyze(wing, _case(x), settings).totals.CL for x in (h + 0.01, h - 0.01)]
    outputs = ("CL", "Cm", "Cl")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = vt.gradients(wing, case, settings, outputs=outputs, wrt=("alpha", "h"), coupling="v1", polars=one, tol=1e-13)
        # The differences read the polar at the height of the table too.
        read = _StripPolars._from_table
        monkeypatch.setattr(_StripPolars, "_from_table", staticmethod(
            lambda table, re_s, flap, hinge, h_over_c, ground: read(table, re_s, flap, hinge, h, ground)))
        step = 1e-5
        for key in ("alpha", "h"):
            plus, minus = (solve_viscous(wing, dataclasses.replace(case, **{key: getattr(case, key) + x}), settings, one,
                                         tol=1e-13).totals for x in (step, -step))
            for name in outputs:
                expected = (getattr(plus, name) - getattr(minus, name)) / (2 * step)
                assert result.jacobian[name][key] == pytest.approx(expected, rel=2e-6, abs=1e-9), (key, name)
    # The polar has 85 % of the ideal slope. This loss stays that of its height: a long wing has 0.85**2 of the change.
    lattice_slope = (lattice_lift[0] - lattice_lift[1]) / 0.02
    assert 0.6 < result.jacobian["CL"]["h"] / lattice_slope < 0.85
