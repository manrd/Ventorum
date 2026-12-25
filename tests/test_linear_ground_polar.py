# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""The linear lifting line counts the 2D ground effect of a section polar of a ground height once.

The solver takes the image of the section out of such a polar, at the height of
the polar, and fits its line after that. The ground images of the wing then give
the 2D ground effect at the height of each strip. The checks use the ideal
polars of thin sections (``validation/nonlinear_line_speed.py``). These polars
have the lift of the force, as a polar of the 2D solver has, and the
circulation lift.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import warnings

import numpy as np
import pytest

import ventorum as vt
from test_v1_ground_lift_definition import _wing_and_fin
from test_viscous_gpu import cuda  # noqa: F401
from validation import nonlinear_line_speed as measurement
from validation.nonlinear_line_speed import CAMBER, MEAN_LINE, PLATE, ideal_sections
from ventorum import gpu
from ventorum.aero.polars import blend_tabulated, complete_post_stall
from ventorum.aero.section_speed import ground_polar_points, line_without_image, section_axis
from ventorum.aero.system import ground_plane_from_condition
from ventorum.bodies import SlenderBody
from ventorum.geometry.controls import deflected_airfoil
from ventorum.solvers import core
from ventorum.solvers.factory import make_solver
from ventorum.solvers.lattice_base import (
    _POLAR_HEIGHT_LIMIT,
    _POLAR_HEIGHT_LIMIT_QUARTER,
    assemble_system_matrix,
)
from ventorum.solvers.relaxed_wake import relax_wake
from ventorum.viscous.alpha_correction import solve_viscous

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

ALPHA = math.radians(4.0)
#: Text that only the notes about a ground polar have.
NOTE = "section polar of a ground height"
RULES = ("weissinger", "quarter_chord")


@pytest.fixture(autouse=True)
def _cpu():
    """Run on the CPU, and restore the device, the precision and the GPU kernels."""
    previous = gpu.get_device(), gpu.get_precision(), gpu.get_kernel_backend()
    gpu.set_device("cpu")
    yield
    gpu.set_device(previous[0])
    gpu.set_precision(previous[1])
    gpu.set_kernel_backend(previous[2])


def _polar(height: float | None, section: str = CAMBER) -> vt.TabulatedAirfoil:
    """Return the ideal polar of a section at *height* [chord] (None: free air)."""
    return ideal_sections(1.0, section)["free"] if height is None else ideal_sections(height, section)["ground"]


def _wing(*airfoils, **options) -> vt.Aircraft:
    """Return a wing with sweep, dihedral, taper and twist, and the *airfoils* at equal distances along the span."""
    stations = np.linspace(0.0, 1.0, len(airfoils))
    aircraft = vt.Aircraft(surfaces=[vt.LiftingSurface(
        name="w", semi_span=4.0, sweep_le=math.radians(15.0), dihedral=math.radians(8.0),
        sections=[vt.WingSection(y, 1.2 - 0.4 * y, twist=math.radians(1.0 - 3.0 * y), airfoil=airfoil)
                  for y, airfoil in zip(stations, airfoils)], **options)])
    aircraft.compute_reference_values()
    return aircraft


def _mixed() -> vt.Aircraft:
    """Return a wing with two ground polars and a free-air polar at the tip."""
    return _wing(_polar(1.2), _polar(1.5), _polar(None))


def _condition(h: float | None = 1.6, **state) -> vt.FlightCondition:
    return vt.FlightCondition(V_inf=30.0, alpha=ALPHA, h=h, **state)


def _settings(rule: str = "weissinger", **options) -> vt.LLTSettings:
    return vt.LLTSettings(**{"solver_type": "linear", "n_panels": 8, "section_point": rule, **options})


def _lift(aircraft: vt.Aircraft, condition: vt.FlightCondition, settings=None) -> float:
    return float(vt.analyze(aircraft, condition, settings or _settings()).totals.CL)


def _loads(result) -> np.ndarray:
    totals = result.totals
    return np.array([totals.CL, totals.CDi, totals.CY, totals.Cl, totals.Cm, totals.Cn])


def _notes(result) -> list[str]:
    return [note for note in result.details["notes"] if NOTE in note]


CONDITIONS = {
    "level": {}, "sideslip": {"beta": math.radians(5.0)}, "rates": {"p": 0.4, "q": 0.3, "r": 0.2},
    "bank": {"phi": math.radians(4.0)},
}


# ── The lift ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("section", [PLATE, CAMBER])
@pytest.mark.parametrize("ar, alpha_deg", [(8.0, 2.0), (16.0, 4.0), (4.0, 8.0)])
def test_increment_is_that_of_the_free_air_polar(section, ar, alpha_deg):
    """The ground lift increment does not depend on the polar that holds the 2D ground effect.

    Before, it was up to 2.9 % of CL larger and up to 1.5 % smaller. When only
    the image is removed from the influence and the line of the polar stays, it
    is up to 5.3 % smaller.
    """
    for row in measurement.ground_polar_rows((ar,), (alpha_deg,), (1.0, 1.5, 2.0), section, solver="linear"):
        assert abs(row["ground"] - row["free"]) < measurement.GROUND_POLAR_LIMIT, row


def test_increment_with_polars_of_a_mean_line_is_that_of_the_lattice():
    """The polar gives the ground effect of the mean line, which one vortex per strip does not have."""
    for alpha_deg in (2.0, 8.0):
        row, = measurement.ground_polar_rows((8.0,), (alpha_deg,), (1.0,), MEAN_LINE, solver="linear")
        assert abs(row["ground"] - row["lattice"]) < 0.4, row
        assert row["free"] - row["lattice"] > 1.0, row


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("section", [PLATE, CAMBER])
def test_very_long_wing_has_the_lift_of_the_ground_polar(section, rule):
    """At mid-span of a very long wing the lift is that of the polar, for each section point."""
    error, twice = (measurement.ground_polar_long_wing(name, rule, 8.0, "linear", section)
                    for name in ("ground", "twice"))
    assert abs(error) < 0.3
    assert abs(twice) > 0.4


def test_one_polar_at_other_heights():
    """The image is at the height of the polar, so the lift follows the height of the wing.

    With the image at the height of the strip, the error is more than 3 % of
    CL for the polar of one chord at three chords.
    """
    for errors in measurement.one_polar_errors("linear", heights=(1.0, 2.0)).values():
        assert max(map(abs, errors)) < 0.4
        assert np.ptp(errors) < 0.05


def test_lift_changes_with_the_height_as_with_a_free_air_polar():
    """``dCL/dh`` with one ground polar is that of the wing with a free-air polar."""
    settings = _settings()

    def slope(polar, h):
        aircraft = _wing(polar, polar)
        return (_lift(aircraft, _condition(h + 0.01), settings) - _lift(aircraft, _condition(h - 0.01), settings)) / 0.02

    for h in (1.6, 2.5):
        assert slope(_polar(1.5), h) == pytest.approx(slope(_polar(None), h), rel=0.02)


@pytest.mark.parametrize("section", [PLATE, CAMBER])
def test_blend_along_the_span(section):
    """With a ground polar at the root and another polar at the tip, the lift is that of free-air polars."""
    height = 1.1
    near, high = ideal_sections(height, section), ideal_sections(2.0 * height, section)

    def lift(root, tip):
        level = measurement.straight_wing(8.0)
        for station, polar in zip(level.surfaces[0].sections, (root, tip), strict=True):
            station.airfoil = polar
        return _lift(level, _condition(height))

    free = lift(near["free"], near["free"])
    for tip in (near["free"], high["ground"]):
        assert lift(near["ground"], tip) == pytest.approx(free, rel=0.004)


def test_flap_in_section_mode():
    """The polar of a deflected control loses the image of the same points, so the flap has its lift once."""
    flap = [vt.ControlSurface(name="flap", eta_start=0.2, eta_end=0.7, hinge_x_c=0.75, deflection=math.radians(8.0))]
    ground, free = (_lift(_wing(polar, polar, controls=flap), _condition()) for polar in (_polar(1.4), _polar(None)))
    assert ground == pytest.approx(free, rel=0.005)


# ── The line of the polar ────────────────────────────────────────────────────

def _one_vortex_polar(slope: float, zero_lift: float, height: float, offset: float, alpha: np.ndarray) -> np.ndarray:
    """Return the circulation lift of a section with one vortex and its image, from the law of Biot and Savart.

    The lift on the local speed is ``slope (angle - zero_lift)`` at the
    distance *offset* [chord] behind the vortex.
    """
    lift = np.zeros_like(alpha)
    # Vector from the image (opposite circulation) to the section point, along and normal to the ground [chord].
    x, z = offset * np.cos(alpha), 2.0 * height - offset * np.sin(alpha)
    for _ in range(200):
        gamma = 0.5 * lift / (2.0 * math.pi * (x * x + z * z))
        u, w = 1.0 - gamma * z, gamma * x
        lift = slope * np.hypot(u, w) * (alpha + np.arctan2(w, u) - zero_lift)
    return lift


@pytest.mark.parametrize("offset", [0.0, 0.5])
@pytest.mark.parametrize("height", [0.5, 1.0, 4.0])
def test_line_without_image_is_the_line_of_free_air(height, offset):
    """The function gives back the line of the section at each height, also as PyTorch tensors for several strips."""
    torch = pytest.importorskip("torch")
    alpha = np.radians(np.arange(-7.0, 4.0))
    lift = _one_vortex_polar(5.9, -0.05, height, offset, alpha)
    # The line through the polar itself is another one.
    direct = np.polyfit(alpha, lift, 1)
    assert abs(-direct[1] / direct[0] + 0.05) > 1e-5 or abs(direct[0] / 5.9 - 1.0) > 1e-3
    np.testing.assert_allclose(line_without_image(alpha, lift, height, offset, np), (5.9, -0.05), rtol=1e-10)
    shift = np.array([0.0, 0.02])
    lifts = np.stack([lift, _one_vortex_polar(5.9, -0.05 - 0.02, height, offset, alpha - 0.02)])
    slopes, angles = line_without_image(torch.as_tensor(alpha - shift[:, None]), torch.as_tensor(lifts), height,
                                        torch.full((2, 1), offset, dtype=torch.float64), torch)
    np.testing.assert_allclose(slopes, 5.9, rtol=1e-10)
    np.testing.assert_allclose(angles, -0.05 - shift, rtol=1e-10)


def test_points_of_the_line():
    """Each copy of a polar keeps the points of its linear fit, and a polar without the data has no line."""
    polar = _polar(1.3)
    alpha, lift = ground_polar_points(polar)
    assert alpha.size == 10 and np.degrees(alpha[0]) == pytest.approx(-7.75) and np.all(np.isin(lift, polar.Cl_circulation_data))
    np.testing.assert_array_equal(ground_polar_points(polar.clone()), (alpha, lift))
    flap = deflected_airfoil(polar, math.radians(20.0), 0.75)
    tau = (polar.alpha_L0 - flap.alpha_L0) / math.radians(20.0)
    for copy in (flap, flap.clone()):
        np.testing.assert_allclose(ground_polar_points(copy), (alpha - tau * math.radians(20.0), lift), rtol=1e-13)
    # New data give new points.
    flap.alpha = flap.alpha + 0.01
    assert ground_polar_points(flap)[0][0] == pytest.approx(alpha[0] - tau * math.radians(20.0) + 0.01, abs=1e-12)

    def part(keep):
        return vt.TabulatedAirfoil(alpha=polar.alpha[keep], Cl_data=polar.Cl_data[keep], Cd_data=polar.Cd_data[keep] + 0.01,
                                   Cl_circulation_data=polar.Cl_circulation_data[keep], h_over_c=1.3)

    # Without the zero-lift angle in the table, the range of the fit depends on the angles, and a flap moves them.
    lifting = part(polar.alpha > math.radians(-3.0))
    points = ground_polar_points(lifting)
    flap = deflected_airfoil(lifting, math.radians(20.0), 0.75)
    for copy in (flap, flap.clone()):
        np.testing.assert_allclose(ground_polar_points(copy), (points[0] - tau * math.radians(20.0), points[1]), rtol=1e-13)
    # The points of a post-stall completion are those of the input, also when the input ends inside the range of the fit.
    completed = complete_post_stall(part(polar.alpha < math.radians(1.0)), aspect_ratio=8.0, blend_deg=10.0)
    for copy in (completed, completed.clone()):
        np.testing.assert_array_equal(ground_polar_points(copy), (alpha[:-1], lift[:-1]))
    polar.Cl_circulation_data = None
    assert ground_polar_points(polar) is None
    assert ground_polar_points(_polar(None)) is None and ground_polar_points(vt.LinearAirfoil()) is None


# ── The paths of the solver ──────────────────────────────────────────────────

def _assert_relation(result, offset) -> int:
    """Assert the linear section relation of each strip with the line of its polar without image.

    *offset* [chord] is the distance of the section point of each strip from
    the bound vortex. Return the number of strips with a ground polar.
    """
    lattice, ground, ref_point = (result.details[name] for name in ("lattice", "ground", "ref_point"))
    condition = result.condition
    offset = np.broadcast_to(offset, lattice.n_strips)
    slope, zero_lift = lattice.a0.copy(), lattice.alpha_L0.copy()
    changed = 0
    for i, airfoil in enumerate(lattice.airfoils):
        points = ground_polar_points(airfoil)
        if points is not None:
            slope[i], zero_lift[i] = line_without_image(*points, airfoil.h_over_c, offset[i], np)
            changed += 1
    umap = core._unknown_map(lattice, condition, ground, False)
    tensor, = core.llt_velocity_tensors(lattice, umap, result.details["wake_dir"][None], [ground])
    onset = core.llt_onset(lattice, umap, condition, ref_point)
    if onset is None:
        onset = condition.V_inf * core.freestream_direction(condition.alpha, condition.beta)[None]
    gamma = result.details["gamma"]
    flow = onset + np.einsum("ijk,j->ik", tensor, gamma)
    direction = lattice.normal - zero_lift[:, None] * section_axis(lattice.chord_dir, lattice.dl)
    np.testing.assert_allclose(2.0 * gamma / (slope * lattice.chord), (flow * direction).sum(1), rtol=1e-11)
    return changed


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("state", CONDITIONS)
def test_every_path_on_the_cpu(state, rule):
    """The relation has the line without image, and a sweep and a mixed batch give the single solves."""
    aircraft, condition, settings = _mixed(), _condition(**CONDITIONS[state]), _settings(rule)
    single = vt.analyze(aircraft, condition, settings)
    lattice, ground, ref_point = (single.details[name] for name in ("lattice", "ground", "ref_point"))
    assert _assert_relation(single, 0.5 if rule == "weissinger" else 0.0) >= lattice.n_strips - 2

    solver, reference = make_solver("linear"), (aircraft.S_ref, aircraft.b_ref, aircraft.c_ref)
    sweep = solver.solve_sweep(aircraft, condition, settings, np.array([0.5 * ALPHA, ALPHA]))
    np.testing.assert_array_equal(_loads(sweep[1]), _loads(single))
    # A batch with a free-air case between two heights.
    others = [dataclasses.replace(condition, h=h) for h in (2.4, None, condition.h)]
    batch = solver.solve_batch(lattice, others, settings, *reference, ref_point=ref_point)
    for case, result in zip(others, batch, strict=True):
        np.testing.assert_array_equal(_loads(result), _loads(vt.analyze(aircraft, case, settings)))
    if state == "level" and rule == "weissinger":
        # The diagnostic of the matrix uses the default section point.
        folded = core._unknown_map(lattice, condition, ground, True)
        expected, _ = core.linear_llt_system(
            lattice, condition, folded, core.llt_velocity_tensors(lattice, folded, single.details["wake_dir"][None],
                                                                  [ground])[0], ref_point, ground)
        np.testing.assert_allclose(assemble_system_matrix(aircraft, condition, settings), expected, rtol=1e-11, atol=1e-13)


def test_each_surface_takes_the_line_of_its_section_point():
    """With "auto", one polar on a swept wing and an unswept tail loses the image at both section points."""
    polar = _polar(1.5)
    tail = vt.LiftingSurface(name="tail", semi_span=1.5, position=np.array([4.5, 0.0, 0.7]),
                             sections=[vt.WingSection(y, 0.7, airfoil=polar) for y in (0.0, 1.0)])
    aircraft = vt.Aircraft(surfaces=[*_wing(polar, polar).surfaces, tail])
    aircraft.compute_reference_values()
    result = vt.analyze(aircraft, _condition(), _settings("auto"))
    lattice = result.details["lattice"]
    # The swept wing has the three-quarter chord point, the unswept tail the quarter-chord point.
    offset = np.where(lattice.strip_surface == 0, 0.5, 0.0)
    assert _assert_relation(result, offset) == lattice.n_strips == 32


def _with_body(airfoil) -> vt.Aircraft:
    """Return a wing and a tail in the wash of a slender body. This path makes its own velocity tensor near the ground."""
    tail = vt.LiftingSurface(name="tail", semi_span=1.5, position=np.array([4.5, 0.0, 0.7]),
                             sections=[vt.WingSection(y, 0.7, airfoil=airfoil) for y in (0.0, 1.0)])
    body = SlenderBody(x=[-2.0, 0.0, 5.5], width=[0.0, 0.4, 0.0], height=[0.0, 0.4, 0.0])
    aircraft = vt.Aircraft(surfaces=[*_wing(airfoil, airfoil).surfaces, tail], bodies=[body])
    aircraft.compute_reference_values()
    return aircraft


@pytest.mark.parametrize("path", ["body", "relaxed wake"])
def test_a_body_and_a_relaxed_wake_use_the_same_relation(path):
    """The ground lift with a ground polar stays near that of the free-air polar in these paths too."""
    polars, condition = ideal_sections(1.7, CAMBER), _condition(1.7)

    def lift(name):
        result = vt.analyze(_with_body(polars[name]) if path == "body" else _wing(polars[name], polars[name]),
                            condition, _settings())
        if path == "body":
            assert result.details["lattice"].geom_cache["body_model"].tail.any()
            return result.totals.CL
        # The totals of the state give the lift of the last wake shape.
        return relax_wake(result, length=1.0, max_iterations=2).totals.CL

    assert lift("ground") == pytest.approx(lift("free"), rel=0.002)


def test_fin_with_a_ground_polar():
    """The image is taken out of the polar itself, so the rule does not need a section above the ground: a fin is right too."""
    aircraft, condition = _wing_and_fin(), _condition(1.8, beta=math.radians(5.0))

    def loads(polar):
        for surface in aircraft.surfaces:
            for section in surface.sections:
                section.airfoil = polar
        return _loads(vt.analyze(aircraft, condition, _settings()))

    ground, free = (loads(ideal_sections(1.2, PLATE)[name]) for name in ("ground", "free"))
    np.testing.assert_allclose(ground[[0, 2, 5]], free[[0, 2, 5]], rtol=0.003)


def test_free_air_and_the_nonlinear_solver_do_not_change():
    """Without a ground, the solver reads the line of the polar. The nonlinear solver has its own rule."""
    ground, plain = _polar(1.5), _polar(1.5)
    plain.h_over_c = None
    condition = _condition(None)
    np.testing.assert_array_equal(_loads(vt.analyze(_wing(ground, ground), condition, _settings())),
                                  _loads(vt.analyze(_wing(plain, plain), condition, _settings())))
    aircraft = _mixed()
    lattice = make_solver("nonlinear").build(aircraft, _settings(solver_type="nonlinear"), _condition(), None,
                                             aircraft.moment_reference())
    umap = core._unknown_map(lattice, _condition(), None, True)
    direction, diagonal, _ = core._linear_llt_terms(lattice, _condition(), umap, None)
    data = core._llt_strip_data(lattice, umap)
    np.testing.assert_array_equal(diagonal, 2.0 / (data["a0"] * data["chord"]))
    assert direction is data["zero_lift"]


def test_viscous_coupling_does_not_read_the_polar_of_the_wing_section():
    """The coupling takes its lift from its own polars. The system and the section relation have one line."""
    table = _coupling_table()
    lifts = [float(solve_viscous(_wing(polar, polar), _condition(1.8), _settings(), table, model="llt").totals.CL)
             for polar in (_polar(None, PLATE), _polar(1.2, PLATE))]
    assert lifts[1] == pytest.approx(lifts[0], rel=1e-3)


def _coupling_table():
    from validation.v1_line_ground_polar import plate_polar

    return plate_polar((1.0, 1.5, 2.0, 3.0))


# ── The notes ────────────────────────────────────────────────────────────────

#: Each section point and the limit of its note on ``|1/h_p^2 - 1/h^2|`` [-].
LIMITS = [("weissinger", _POLAR_HEIGHT_LIMIT), ("quarter_chord", _POLAR_HEIGHT_LIMIT_QUARTER)]


def _polar_height(strip_height: float, difference: float) -> float:
    """Return the height h_p [chord] with ``1/h_p^2 - 1/h^2`` equal to *difference* [-] on a strip at h [chord]."""
    return (strip_height ** -2 + difference) ** -0.5


@pytest.mark.parametrize("rule, limit", LIMITS)
def test_no_note_where_the_count_is_right(rule, limit):
    """Polars within the limit give no note and no run-time warning, and the rating is that of free-air polars."""
    level = measurement.straight_wing(8.0)

    def solve(height):
        for section in level.surfaces[0].sections:
            section.airfoil = _polar(height)
        return vt.analyze(level, _condition(1.5), _settings(rule))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        near = solve(1.5)
        inside = [solve(_polar_height(1.5, sign * 0.99 * limit)) for sign in (1.0, -1.0)]
    assert not _notes(near) and not any(map(_notes, inside)) and not [w for w in caught if NOTE in str(w.message)]
    assert all(_notes(solve(_polar_height(1.5, sign * 1.01 * limit))) for sign in (1.0, -1.0))
    free = solve(None)
    assert near.totals.trust.rating == free.totals.trust.rating
    assert near.totals.trust.score == pytest.approx(free.totals.trust.score, rel=0.01)
    # The height of a polar is in chords of its own section, also between the sections of a tapered wing.
    tapered = measurement.straight_wing(8.0, taper=0.5)
    for section, chord in zip(tapered.surfaces[0].sections, (1.0, 0.5), strict=True):
        section.airfoil = _polar(1.6 / chord)
    assert not _notes(vt.analyze(tapered, _condition(1.6), _settings(rule)))


def test_no_note_on_a_tapered_wing_with_the_right_polars_at_its_stations():
    """A limit on the height ratio gave a note on the strips between two stations with exactly right polars."""
    wing = measurement.straight_wing(8.0, dihedral_deg=5.0, taper=0.5)
    chords = [section.chord for section in wing.surfaces[0].sections]
    condition = vt.FlightCondition(V_inf=30.0, alpha=ALPHA, h=1.75)
    half_span = 0.25 * 8.0 * 1.5
    for section, chord, y in zip(wing.surfaces[0].sections, chords, (0.0, half_span), strict=True):
        # The height of the quarter chord of the station over its chord.
        section.airfoil = _polar((1.75 + y * math.tan(math.radians(5.0))) / chord)
    assert not _notes(vt.analyze(wing, condition, _settings()))


def test_note_for_a_polar_of_another_height():
    """The note gives the number of the strips and their lowest polar. A sweep gives it for each case."""
    aircraft = _wing(_polar(0.6), _polar(1.5), _polar(None))
    with pytest.warns(RuntimeWarning, match=NOTE):
        result = vt.analyze(aircraft, _condition(1.8), _settings())
    note, = _notes(result)
    assert note in result.totals.trust.warnings
    assert "16 strips" in note and "(lowest h/c 0.6" in note and "at the height of the strip" in note
    assert "a second time" not in note and "solve_viscous" in note
    for case in make_solver("linear").solve_sweep(aircraft, _condition(1.8), _settings(), np.array([ALPHA, 1.2 * ALPHA])):
        assert len(_notes(case)) == 1
    assert not _notes(vt.analyze(aircraft, _condition(None), _settings()))


def test_note_takes_the_height_in_the_section_plane():
    """With dihedral and bank, the note compares the height of a polar with the height in the section plane."""
    polar = _polar(2.5)
    surface = vt.LiftingSurface(name="v", semi_span=4.0, dihedral=math.radians(40.0),
                                sections=[vt.WingSection(y, 1.0, airfoil=polar) for y in (0.0, 1.0)])
    aircraft = vt.Aircraft(surfaces=[surface])
    aircraft.compute_reference_values()
    result = vt.analyze(aircraft, _condition(2.0, phi=math.radians(20.0)), _settings())
    lattice, ground = result.details["lattice"], result.details["ground"]
    # The section plane of a strip without sweep is normal to its bound vortex. The ground line in this plane is at
    # the height over the length of the part of the ground normal in the plane.
    axis = lattice.dl / np.linalg.norm(lattice.dl, axis=1)[:, None]
    across = np.sqrt(1.0 - (axis @ ground.normal) ** 2)

    def count(factor):
        heights = ground.height(lattice.qc_mid) / (lattice.chord * factor)
        return np.count_nonzero(np.abs(2.5 ** -2 - heights ** -2) > _POLAR_HEIGHT_LIMIT)

    assert count(across) != count(1.0) and count(across) > 0
    note, = _notes(result)
    assert note.startswith(f"{count(across)} of {lattice.n_strips} strips")


def test_note_with_the_section_point_at_the_quarter_chord():
    """At the quarter chord, the ground images give no upwash, so the note says that the upwash stays at h_p."""
    tail = vt.LiftingSurface(name="tail", semi_span=1.5, position=np.array([4.5, 0.0, 0.7]),
                             sections=[vt.WingSection(y, 0.7, airfoil=_polar(0.6)) for y in (0.0, 1.0)])
    aircraft = vt.Aircraft(surfaces=[*_wing(_polar(0.6), _polar(0.6)).surfaces, tail])
    aircraft.compute_reference_values()
    # "auto" puts the unswept tail at the quarter chord and keeps the swept wing at the three-quarter chord.
    notes = {}
    for rule in ("auto", "quarter_chord", "weissinger"):
        notes[rule], = _notes(vt.analyze(aircraft, _condition(1.8), _settings(rule)))
    assert "once, at the height of the strip." in notes["weissinger"] and "upwash" not in notes["weissinger"]
    assert "On these strips, the section point is at the quarter chord" in notes["quarter_chord"]
    assert "On 16 of these strips" in notes["auto"] and "On the others, both are at" in notes["auto"]
    for rule in ("auto", "quarter_chord"):
        assert "the upwash stays that of the height of the polar" in notes[rule]
        assert "once, at the height of the strip." not in notes[rule]


def test_polar_without_circulation_lift_keeps_the_double_count_and_its_note():
    """The image needs the circulation. Without it, the solver reads the line of the polar and says so."""
    polar, plain = _polar(1.5), _polar(1.5)
    polar.Cl_circulation_data = plain.Cl_circulation_data = plain.h_over_c = None
    result = vt.analyze(_wing(polar, polar), _condition(), _settings())
    np.testing.assert_array_equal(_loads(result), _loads(vt.analyze(_wing(plain, plain), _condition(), _settings())))
    note, = _notes(result)
    assert note.startswith("16 of 16 strips") and "without circulation lift (lowest h/c 1.50)" in note
    assert "a second time" in note and "free-air section polars" in note
    # A blend of such polars has no circulation lift either. A wing with both kinds of polars has both notes.
    tail = _wing(blend_tabulated(polar, polar.clone(), 0.5), polar).surfaces[0]
    tail.name, tail.position = "tail", np.array([5.0, 0.0, 0.0])
    aircraft = vt.Aircraft(surfaces=[*_wing(_polar(0.6), _polar(0.6)).surfaces, tail])
    aircraft.compute_reference_values()
    note, = _notes(vt.analyze(aircraft, _condition(2.2), _settings()))
    assert note.count("16 of 32 strips") == 2 and "a second time" in note and "not the height of the strip" in note


@pytest.mark.parametrize("rule", RULES)
def test_polar_with_a_circulation_lift_of_the_wrong_sign(rule):
    """A circulation lift that falls with the angle gives no lift slope. The solver takes about zero and says so."""
    alpha = np.radians(np.arange(-10.0, 11.0))
    lift = 2.0 * math.pi * np.sin(alpha)
    polar = vt.TabulatedAirfoil(alpha=alpha, Cl_data=lift, Cd_data=0.01 + 0.0 * alpha, Cl_circulation_data=-lift,
                                h_over_c=1.5)
    with pytest.warns(RuntimeWarning, match="circulation lift does not rise with the angle of attack"):
        result = vt.analyze(_wing(polar, polar), _condition(), _settings(rule))
    assert abs(result.totals.CL) < 1e-4
    assert np.max(np.abs(result.details["gamma"])) < 1e-3
    note, = _notes(result)
    assert note.startswith("16 of 16 strips") and "Check the sign" in note and note in result.totals.trust.warnings
    # A strip without lift has no ground effect to count, so it is not in the note about the height.
    assert "not the height of the strip" not in note
    assert not _notes(vt.analyze(_wing(polar, polar), _condition(None), _settings(rule)))
    # Only the strips of the polar with the wrong sign.
    note, = _notes(vt.analyze(_wing(polar, _polar(1.5)), _condition(), _settings(rule)))
    assert 0 < int(note.split()[0]) < 16


def test_polar_without_lift():
    """A ground polar without lift gives a wing without lift."""
    alpha = np.radians(np.arange(-10.0, 11.0))
    polar = vt.TabulatedAirfoil(alpha=alpha, Cl_data=0.0 * alpha, Cd_data=0.01 + 0.0 * alpha,
                                Cl_circulation_data=0.0 * alpha, h_over_c=1.5)
    assert abs(_lift(_wing(polar, polar), _condition())) < 1e-5


@pytest.mark.parametrize("rule, limit", LIMITS)
def test_the_limit_of_the_note_is_a_small_part_of_the_lift(rule, limit):
    """At the limit of the note, the lift of thin sections changes by at most 0.35 % of CL.

    At twice the limit, the lift of the section with a mean line changes by more
    than 0.3 %.
    """
    level = measurement.straight_wing(16.0)

    def lift(section, polar_height, alpha_deg, height):
        polar = _polar(polar_height, section)
        for station in level.surfaces[0].sections:
            station.airfoil = polar
        condition = vt.FlightCondition(V_inf=30.0, alpha=math.radians(alpha_deg), h=height)
        return _lift(level, condition, _settings(rule))

    for section, alpha_deg, height in itertools.product((PLATE, CAMBER, MEAN_LINE), (2.0, 8.0), (1.12, 2.0)):
        reference = lift(section, height, alpha_deg, height)
        for factor, sign in itertools.product((1.0, 2.0), (1.0, -1.0)):
            difference = sign * factor * limit
            if height ** -2 + difference <= 0.0:
                continue   # No height of a polar gives this difference.
            error = abs(lift(section, _polar_height(height, difference), alpha_deg, height) / reference - 1.0)
            if factor == 1.0:
                assert error < 0.0035, (section, alpha_deg, height, sign)
            elif section == MEAN_LINE:
                assert error > 0.003, (alpha_deg, height, sign)


# ── Gradients ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("rule", RULES)
def test_gradients(rule):
    """The adjoint gradients agree with differences of the solver. The polar and its height are data."""
    gpu.set_precision("float64")    # The precision of the adjoint, also on the CPU.
    flap = [vt.ControlSurface(name="flap", eta_start=0.2, eta_end=0.8, hinge_x_c=0.7, deflection=math.radians(5.0))]
    polars = [_polar(1.2), _polar(1.5), _polar(None)]
    for polar in polars:
        # A constant drag. The kinks of an interpolated drag would be in the differences.
        polar.Cd_data = np.full_like(polar.Cd_data, 0.01)
    aircraft = _wing(*polars, controls=flap)
    condition = _condition(beta=math.radians(3.0), phi=math.radians(2.0))
    settings, outputs = _settings(rule), ("CL", "CDi", "Cm", "Cl")
    inputs = ("alpha", "beta", "phi", "h")
    jacobian = vt.gradients(aircraft, condition, settings, outputs=outputs, wrt=inputs).jacobian

    def values(name, change):
        state = dataclasses.replace(condition, **{name: getattr(condition, name) + change})
        totals = vt.analyze(aircraft, state, settings).totals
        return np.array([getattr(totals, output) for output in outputs])

    step = 1e-3
    for name in inputs:
        # Central differences of fourth order.
        slope = (8.0 * (values(name, step) - values(name, -step)) - values(name, 2.0 * step)
                 + values(name, -2.0 * step)) / (12.0 * step)
        np.testing.assert_allclose([jacobian[output][name] for output in outputs], slope, rtol=1e-8, atol=1e-10,
                                   err_msg=name)
    checked = vt.check_gradients(aircraft, condition, settings, outputs=("CL", "CDi"), wrt=("nodes", "controls"))
    assert checked["pass"], checked["details"]


def test_gradient_of_the_coupling_keeps_the_line_of_the_wing_section():
    """The gradient of the viscous coupling differentiates its own system, with ground polars in the wing and in the coupling."""
    gpu.set_precision("float64")
    aircraft, polar = _wing(_polar(1.2, PLATE), _polar(1.2, PLATE)), _polar(1.5, PLATE)
    condition, settings = _condition(1.8), _settings()
    result = vt.gradients(aircraft, condition, settings, coupling="v1", polars=polar, outputs=("CL",), wrt=("h",),
                          tol=1e-12)

    def lift(h):
        return float(solve_viscous(aircraft, _condition(h), settings, polar, model="llt", tol=1e-12).totals.CL)

    step = 1e-3
    slope = (8.0 * (lift(1.8 + step) - lift(1.8 - step)) - lift(1.8 + 2.0 * step) + lift(1.8 - 2.0 * step)) / (12.0 * step)
    assert result.jacobian["CL"]["h"] == pytest.approx(slope, rel=1e-6)


# ── GPU ──────────────────────────────────────────────────────────────────────

@pytest.mark.gpu
@pytest.mark.parametrize("precision, limit", [("float64", 1e-12), ("float32", 2e-6)])
@pytest.mark.parametrize("kernels", ["warp", "torch"])
def test_gpu_gives_the_cpu_result(cuda, kernels, precision, limit):  # noqa: F811
    """Each GPU path has the line without image, for one case, a sweep and a batch with a free-air case."""
    aircraft, angles = _mixed(), np.array([0.5 * ALPHA, ALPHA, 1.5 * ALPHA])
    reference = (aircraft.S_ref, aircraft.b_ref, aircraft.c_ref)
    solver = make_solver("linear")
    for rule in RULES:
        settings = _settings(rule)
        for state in CONDITIONS.values():
            condition = _condition(**state)
            cases = [dataclasses.replace(condition, h=h) for h in (2.4, None, 1.6, 1.8)]
            runs = []
            for device in ("cpu", "gpu"):
                gpu.set_device(device)
                gpu.set_precision(precision)
                gpu.set_kernel_backend(kernels)
                single = vt.analyze(aircraft, condition, settings)
                lattice = single.details["lattice"]
                runs.append([single, *solver.solve_sweep(aircraft, condition, settings, angles),
                             *solver.solve_batch(lattice, cases, settings, *reference,
                                                 ref_point=aircraft.moment_reference())])
            for on_cpu, on_gpu in zip(*runs, strict=True):
                assert on_gpu.details["dispatch"]["device"] == "gpu"
                np.testing.assert_allclose(_loads(on_gpu), _loads(on_cpu), rtol=0.0, atol=limit)
                assert _notes(on_gpu) == _notes(on_cpu)
    aircraft = _with_body(_polar(1.7))
    runs = []
    for device in ("cpu", "gpu"):
        gpu.set_device(device)
        runs.append(vt.analyze(aircraft, _condition(1.7), _settings()))
    assert runs[1].details["dispatch"]["device"] == "gpu"
    np.testing.assert_allclose(_loads(runs[1]), _loads(runs[0]), rtol=0.0, atol=limit)


@pytest.mark.gpu
def test_gpu_keeps_both_lines_of_a_lattice(cuda):  # noqa: F811
    """The device data of the ground cases do not change the free-air solves and the coupling on the same lattice."""
    gpu.set_precision("float64")
    aircraft, settings = _wing(_polar(1.2, PLATE), _polar(1.2, PLATE)), _settings()
    table = _coupling_table()
    runs = []
    for device in ("cpu", "gpu"):
        gpu.set_device(device)
        runs.append([_loads(vt.analyze(aircraft, _condition(h), settings)) for h in (None, 1.8, None, 1.8)]
                    + [_loads(solve_viscous(aircraft, _condition(1.8), settings, table, model="llt"))])
    np.testing.assert_allclose(runs[1], runs[0], rtol=0.0, atol=1e-11)


def test_ground_plane_of_the_note_is_that_of_the_case():
    """An explicit ground plane gives the note too."""
    aircraft = _wing(_polar(1.2), _polar(1.2))
    lattice = make_solver("linear").build(aircraft, _settings(), _condition(None), None, aircraft.moment_reference())
    plane = ground_plane_from_condition(lattice, _condition(2.4), aircraft.moment_reference())
    result = make_solver("linear").solve(aircraft, _condition(None), _settings(), ground=plane)
    assert len(_notes(result)) == 1
