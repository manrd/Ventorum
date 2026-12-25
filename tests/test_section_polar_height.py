# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""A section polar of a ground height counts the 2D ground effect of a wing once, or a note says so.

Such a polar knows its height. The nonlinear lifting line removes the image
velocity of the polar from its section relation. The vortex lattice gives a
note. ``tests/test_linear_ground_polar.py`` checks the linear lifting line. The
checks use the inviscid polar of a thin flat plate near the ground
(``validation/v1_line_ground_polar.py``), as the checks of the viscous coupling
do.
"""

from __future__ import annotations

import dataclasses
import math
import warnings

import numpy as np
import pytest

import ventorum as vt
from test_v1_ground_lift_definition import _wing_and_fin
from test_viscous_gpu import cuda  # noqa: F401
from validation import nonlinear_line_speed as measurement
from validation.v1_line_ground_polar import plate_polar
from ventorum import gpu
from ventorum.aero.polar_cache import PolarCache
from ventorum.aero.polar_source_v2d import Ventorum2DPolarSource
from ventorum.aero.polar_table import PolarTable, _SourcePolar
from ventorum.aero.polars import blend_tabulated, complete_post_stall
from ventorum.aero.section_speed import image_velocity, polar_ground_heights
from ventorum.aero.system import ground_plane_from_condition
from ventorum.bodies import SlenderBody
from ventorum.core.datatypes import _airfoil_from_dict, _airfoil_to_dict
from ventorum.core.errors import InputError
from ventorum.geometry.controls import deflected_airfoil
from ventorum.solvers import core
from ventorum.solvers.factory import make_solver
from ventorum.solvers.relaxed_wake import relax_wake
from ventorum.viscous.alpha_correction import _llt_section_slopes, _polar_read_heights, solve_viscous

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

ALPHA = math.radians(4.0)
#: Text that only the note about a ground polar has.
NOTE = "section polar of a ground height"


@pytest.fixture(autouse=True)
def _cpu():
    """Run on the CPU, and restore the device, the precision and the GPU kernels."""
    previous = gpu.get_device(), gpu.get_precision(), gpu.get_kernel_backend()
    gpu.set_device("cpu")
    yield
    gpu.set_device(previous[0])
    gpu.set_precision(previous[1])
    gpu.set_kernel_backend(previous[2])


def _ground_section(height: float) -> vt.TabulatedAirfoil:
    return plate_polar((0.95 * height, height, 1.05 * height)).at(Re=1e6, flap_deg=0.0, h_over_c=height)


def _free_section() -> vt.TabulatedAirfoil:
    return measurement.ideal_sections(1.0)["free"]


def _wing(*airfoils, **options) -> vt.Aircraft:
    """Return a wing with sweep, dihedral, taper and twist, and the *airfoils* at equal distances along the span."""
    stations = np.linspace(0.0, 1.0, len(airfoils))
    aircraft = vt.Aircraft(surfaces=[vt.LiftingSurface(
        name="w", semi_span=4.0, sweep_le=math.radians(15.0), dihedral=math.radians(8.0),
        sections=[vt.WingSection(y, 1.2 - 0.4 * y, twist=math.radians(1.0 - 3.0 * y), airfoil=airfoil)
                  for y, airfoil in zip(stations, airfoils)], **options)])
    aircraft.compute_reference_values()
    return aircraft


def _condition(h: float | None = 1.6, **state) -> vt.FlightCondition:
    return vt.FlightCondition(V_inf=30.0, alpha=ALPHA, h=h, **state)


def _sweep(aircraft: vt.Aircraft, condition: vt.FlightCondition, settings: vt.SolverSettings, alphas) -> list:
    """Solve the angles of attack *alphas* [rad] as one sweep."""
    return make_solver(settings.solver_type).solve_sweep(aircraft, condition, settings, np.asarray(alphas))


def _nonlinear(**options) -> vt.LLTSettings:
    return vt.LLTSettings(**{"solver_type": "nonlinear", "n_panels": 12, "tolerance": 1e-11, **options})


# ── The height of a polar ────────────────────────────────────────────────────

def test_a_table_and_every_copy_of_its_polar_keep_the_height():
    """``PolarTable.at`` writes the height, and each operation on the polar keeps it."""
    near = _ground_section(1.3)
    assert near.h_over_c == 1.3
    free_table = PolarTable(Re=np.array([1e4, 1e9]), flap_deg=np.array([0.0]), alpha_deg=np.array([-5.0, 0.0, 5.0]),
                            Cl=np.zeros((2, 1, 3)), Cd=np.zeros((2, 1, 3)), Cm=np.zeros((2, 1, 3)))
    assert free_table.at(Re=1e6, flap_deg=0.0).h_over_c is None
    assert near.clone().h_over_c == 1.3
    assert _airfoil_from_dict(_airfoil_to_dict(near)).h_over_c == 1.3
    assert deflected_airfoil(near, math.radians(5.0), 0.7).h_over_c == 1.3
    wrapped = _SourcePolar.wrap(near, None, np.degrees(near.alpha))
    assert wrapped.h_over_c == wrapped.clone().h_over_c == 1.3
    near.Cd_data = near.Cd_data + 0.01
    completed = complete_post_stall(near, aspect_ratio=8.0, blend_deg=10.0)
    assert completed.h_over_c == completed.clone().h_over_c == 1.3
    # A file of an older version has no height.
    old = _airfoil_to_dict(near)
    del old["h_over_c"]
    assert _airfoil_from_dict(old).h_over_c is None


def test_blend_height_has_the_mean_image():
    """The blend has the mean of ``1/h^2``, as the normal velocity of the image has, and free air is an infinite height."""
    low, high, free = _ground_section(1.0), _ground_section(2.0), _free_section()
    assert blend_tabulated(low, high, 0.5).h_over_c == pytest.approx(0.625**-0.5, rel=1e-14)
    assert blend_tabulated(low, free, 0.75).h_over_c == pytest.approx(2.0, rel=1e-14)
    assert blend_tabulated(free, free.clone(), 0.5).h_over_c is None
    # A blend with a completed polar goes another way.
    low.Cd_data = low.Cd_data + 0.01
    mixed = blend_tabulated(complete_post_stall(low, aspect_ratio=8.0, blend_deg=10.0), high, 0.5)
    assert mixed.h_over_c == pytest.approx(0.625**-0.5, rel=1e-14)


@pytest.mark.parametrize("alpha_deg", [2.0, 4.0, 8.0])
def test_blend_of_a_ground_polar_and_a_free_air_polar_counts_the_ground_once(alpha_deg):
    """With a ground polar at the root and a free-air polar at the tip, the lift is that of free-air polars.

    With a blend height that is linear in ``1/h``, the lift is 0.7 % of CL too high.
    """
    height = 1.0001 + 0.75 * math.sin(math.radians(alpha_deg))
    sections = measurement.ideal_sections(height)

    def lift(root):
        wing = vt.LiftingSurface(name="w", semi_span=4.0, sections=[
            vt.WingSection(y, 1.0, x_le=-0.25, airfoil=sections[name]) for y, name in ((0.0, root), (1.0, "free"))])
        condition = vt.FlightCondition(V_inf=30.0, alpha=math.radians(alpha_deg), h=height)
        return vt.analyze(wing, condition, _nonlinear()).totals.CL

    assert abs(100.0 * (lift("ground") / lift("free") - 1.0)) < 0.5


@pytest.mark.parametrize("height", [0.0, -1.0, math.nan, math.inf])
def test_a_height_that_is_not_valid_stops_the_solve(height):
    polar = _ground_section(1.3)
    polar.h_over_c = height
    with pytest.raises(InputError, match="h_over_c"):
        vt.analyze(_wing(polar, polar), _condition(), _nonlinear())


@pytest.mark.parametrize("height", [None, 1.0])
def test_live_source_and_its_cache_give_the_height(tmp_path, height):
    """The polar of the live 2D source has the height of the request, also when it comes from the cache."""
    solved = []
    for _ in range(2):
        source = Ventorum2DPolarSource(cache=PolarCache(tmp_path), n_panels=60)
        polar = source.polar("0012", 1.0e6, [0.0, 2.0, 4.0], height=height)
        assert polar.h_over_c == height
        solved.append(polar)
    np.testing.assert_array_equal(solved[0].Cl_data, solved[1].Cl_data)
    assert list(tmp_path.rglob("*.json"))


# ── The note ─────────────────────────────────────────────────────────────────

def _notes(result) -> list[str]:
    return [note for note in result.details["notes"] if NOTE in note]


def test_each_solver_gives_its_own_note():
    """The linear and the nonlinear lifting line share the cached lattice, but not the text."""
    aircraft, condition = _wing(_ground_section(1.0), _ground_section(1.5), _free_section()), _condition()
    texts = {}
    for solver in ("nonlinear", "linear", "vlm", "nonlinear"):
        settings = vt.SolverSettings(solver_type=solver, n_panels=8)
        with pytest.warns(RuntimeWarning, match=NOTE):
            result = vt.analyze(aircraft, condition, settings)
        note, = _notes(result)
        assert note in result.totals.trust.warnings
        assert texts.setdefault(solver, note) == note
        # The strips between the last two sections have a blend with the free-air polar.
        assert "of 16 strips" in note and "(lowest h/c 1.0" in note
        assert "solve_viscous" in note
        if solver != "linear":
            assert note.startswith("16 of") and "free-air section polars" in note
        # A sweep passes the same way. The note of the linear line counts the strips of each case, and a strip can
        # cross the limit of the height between two angles of attack.
        for alpha, case in zip((ALPHA, 1.5 * ALPHA), _sweep(aircraft, condition, settings, [ALPHA, 1.5 * ALPHA])):
            single = vt.analyze(aircraft, dataclasses.replace(condition, alpha=alpha), settings)
            assert _notes(case) == _notes(single)
            if solver != "linear":
                assert _notes(case) == [note]
    assert "a second time" in texts["vlm"]
    assert "removes the 2D image velocity" in texts["nonlinear"] and "second time" not in texts["nonlinear"]
    # The linear line names the strips whose polar has another height.
    assert "not the height of the strip" in texts["linear"] and "second time" not in texts["linear"]


@pytest.mark.parametrize("solver", ["vlm", "linear", "nonlinear"])
def test_no_note_without_the_double_count(solver):
    """Free air, free-air polars and the viscous coupling give no note."""
    settings = vt.SolverSettings(solver_type=solver, n_panels=6)
    ground, free = _ground_section(1.3), _free_section()
    assert not _notes(vt.analyze(_wing(ground, ground), _condition(None), settings))
    assert not _notes(vt.analyze(_wing(free, free), _condition(), settings))
    if solver != "nonlinear":
        aircraft = _wing(free, free)
        for surface in aircraft.surfaces:
            for section in surface.sections:
                section.shape = "0012"
        coupled = solve_viscous(aircraft, _condition(), settings, plate_polar((1.0, 1.5, 2.0, 3.0)),
                                model="llt" if solver == "linear" else "vlm")
        assert coupled.converged and not _notes(coupled)


@pytest.mark.parametrize("solver", ["linear", "nonlinear"])
def test_only_the_strips_with_such_a_polar_count(solver):
    """The note gives the number of the strips and their lowest height."""
    wing, tail = _wing(_ground_section(1.0), _ground_section(1.0)), _wing(_free_section(), _free_section())
    tail.surfaces[0].name, tail.surfaces[0].position = "tail", np.array([5.0, 0.0, 0.0])
    aircraft = vt.Aircraft(surfaces=[wing.surfaces[0], tail.surfaces[0]])
    aircraft.compute_reference_values()
    note, = _notes(vt.analyze(aircraft, _condition(2.2), vt.SolverSettings(solver_type=solver, n_panels=6)))
    assert note.startswith("12 of 24 strips") and "(lowest h/c 1.00)" in note


# ── The relation of the nonlinear lifting line ───────────────────────────────

@pytest.mark.parametrize("ar, alpha_deg", [(8.0, 4.0), (4.0, 8.0), (16.0, 2.0)])
def test_ideal_ground_polar_gives_the_lift_of_the_free_air_polar(ar, alpha_deg):
    """The ground lift increment does not depend on the polar that holds the 2D ground effect.

    Without the removal, the increment is 1.5 to 5 % of CL larger at the
    lowest height.
    """
    rows = measurement.ground_polar_rows((ar,), (alpha_deg,), gaps=(1.0, 1.5, 1.95))
    for row in rows:
        assert abs(row["ground"] - row["free"]) < measurement.GROUND_POLAR_LIMIT, row
    assert rows[0]["twice"] - rows[0]["free"] > 1.5


@pytest.mark.parametrize("rule", ["weissinger", "quarter_chord", "auto"])
def test_very_long_wing_has_the_lift_of_the_ground_polar(rule):
    """At mid-span of a very long wing the lift is that of the polar, for each section point."""
    assert abs(measurement.ground_polar_long_wing("ground", rule)) < measurement.GROUND_POLAR_LONG_LIMIT
    assert abs(measurement.ground_polar_long_wing("twice", rule)) > 1.0


@pytest.mark.parametrize("rule", ["weissinger", "quarter_chord"])
def test_image_velocity_is_that_of_the_viscous_coupling(rule):
    """The removed velocity is that of the coupling along the zero-lift direction, with camber, dihedral, twist and bank.

    The coupling reads a polar at the distance of the bound vortex from the
    ground line in the section plane, so a strip with dihedral has a larger
    distance than its height.
    """
    aircraft = _wing(vt.LinearAirfoil(alpha_L0=math.radians(-4.0)), vt.LinearAirfoil(a0=5.9))
    aircraft.surfaces[0].dihedral = math.radians(30.0)
    condition = _condition(5.0, phi=math.radians(6.0), beta=math.radians(3.0))
    settings = _nonlinear(section_point=rule)
    lattice = make_solver("nonlinear").build(aircraft, settings, condition, None, aircraft.moment_reference())
    ground = ground_plane_from_condition(lattice, condition, aircraft.moment_reference())
    strips = np.arange(lattice.n_strips)
    slopes = _llt_section_slopes(lattice, strips, ground, np.ones(lattice.n_strips, dtype=bool))
    # The coupling has the slope a0 / (1 - a0 c (K - alpha_L0 K_a) / 2), with K along the normal and K_a along the chord.
    upwash = (1.0 - lattice.a0 / slopes) * 2.0 / (lattice.a0 * lattice.chord)
    vertical = ground.height(lattice.qc_mid) / lattice.chord
    read = _polar_read_heights(lattice, strips, ground, vertical)
    assert np.all(read / vertical > 1.05)
    velocity = image_velocity(lattice.chord_dir, lattice.normal, ground.normal,
                              (0.5 if rule == "weissinger" else 0.0) * lattice.chord, read * lattice.chord, np)
    normal, chordwise = (velocity * lattice.normal).sum(1), (velocity * lattice.chord_dir).sum(1)
    np.testing.assert_allclose(normal - lattice.alpha_L0 * chordwise, upwash, rtol=1e-9, atol=1e-15)
    # The velocity lies in the section plane, and the image lowers the chordwise speed.
    np.testing.assert_allclose((velocity * np.cross(lattice.normal, lattice.chord_dir)).sum(1), 0.0, atol=1e-16)
    assert np.all(chordwise < 0.0)


def test_only_flat_strips_with_a_ground_polar_lose_an_image():
    """A strip with a free-air polar and a steep strip keep their velocity, and free air has no image."""
    aircraft = _wing_and_fin()
    for surface in aircraft.surfaces:
        for section in surface.sections:
            section.airfoil = _ground_section(1.5)
    condition = _condition(1.5, beta=math.radians(3.0))
    lattice = make_solver("nonlinear").build(aircraft, _nonlinear(), condition, None, aircraft.moment_reference())
    ground = ground_plane_from_condition(lattice, condition, aircraft.moment_reference())
    umap = core._unknown_map(lattice, condition, ground, False)
    fin = lattice.strip_surface == 1
    images = core.polar_image_velocity(lattice, umap, ground)
    assert np.all(images[fin] == 0.0) and np.all(np.linalg.norm(images[~fin], axis=1) > 1e-3)
    assert core.polar_image_velocity(lattice, umap, None) is None
    assert vt.analyze(aircraft, condition, _nonlinear()).converged
    for surface in aircraft.surfaces:
        for section in surface.sections:
            section.airfoil = _free_section()
    lattice = make_solver("nonlinear").build(aircraft, _nonlinear(), condition, None, aircraft.moment_reference())
    assert polar_ground_heights(lattice.airfoils) is None and core.polar_image_velocity(lattice, umap, ground) is None


def _mixed() -> vt.Aircraft:
    """Return a wing with two ground polars and a free-air polar at the tip."""
    return _wing(_ground_section(1.2), _ground_section(1.5), _free_section())


def _loads(result) -> np.ndarray:
    totals = result.totals
    return np.array([totals.CL, totals.CDi, totals.CY, totals.Cl, totals.Cm, totals.Cn])


CONDITIONS = {
    "level": {}, "sideslip": {"beta": math.radians(5.0)}, "rates": {"p": 0.4, "q": 0.3, "r": 0.2},
    "bank": {"phi": math.radians(4.0)},
}


@pytest.mark.parametrize("rule", ["weissinger", "quarter_chord"])
@pytest.mark.parametrize("state", CONDITIONS)
def test_every_path_on_the_cpu_removes_the_image(state, rule):
    """The low-memory path, a sweep and a batch give the single solve, and the relation holds with the image removed."""
    aircraft, condition = _mixed(), _condition(**CONDITIONS[state])
    single = vt.analyze(aircraft, condition, _nonlinear(section_point=rule))
    assert single.converged
    low = vt.analyze(aircraft, condition, _nonlinear(section_point=rule, nonlinear_low_memory=True))
    np.testing.assert_allclose(_loads(low), _loads(single), rtol=0.0, atol=1e-15)
    sweep = _sweep(aircraft, condition, _nonlinear(section_point=rule), [0.5 * ALPHA, ALPHA])
    np.testing.assert_allclose(_loads(sweep[1]), _loads(single), rtol=0.0, atol=1e-10)
    # The section relation with the velocity of the images of the polars taken out.
    lattice = single.details["lattice"]
    ground = single.details["ground"]
    umap = core._unknown_map(lattice, condition, ground, False)
    tensor, = core.remove_polar_images(
        core.llt_velocity_tensors(lattice, umap, single.details["wake_dir"][None], [ground]), lattice, umap, [ground])
    data = core._llt_strip_data(lattice, umap)
    onset = core.llt_onset(lattice, umap, condition, single.details["ref_point"])
    if onset is None:
        onset = condition.V_inf * core.freestream_direction(condition.alpha, condition.beta)[None]
    flow = onset + np.einsum("ijk,j->ik", tensor, single.details["gamma"])
    normal, along = (flow * data["normal"]).sum(1), (flow * data["axis"]).sum(1)
    lift = [float(af.Cl_circulation(angle) if af.has_circulation_lift else af.Cl(angle))
            for af, angle in zip(lattice.airfoils, np.arctan2(normal, along))]
    np.testing.assert_allclose(single.details["gamma"], 0.5 * lattice.chord * np.hypot(normal, along) * lift, rtol=1e-9)


def _with_body(airfoil) -> vt.Aircraft:
    """Return a wing and a tail in the wash of a slender body. This path makes its own velocity tensor near the ground."""
    tail = vt.LiftingSurface(name="tail", semi_span=1.5, position=np.array([4.5, 0.0, 0.7]),
                             sections=[vt.WingSection(y, 0.7, airfoil=airfoil) for y in (0.0, 1.0)])
    body = SlenderBody(x=[-2.0, 0.0, 5.5], width=[0.0, 0.4, 0.0], height=[0.0, 0.4, 0.0])
    aircraft = vt.Aircraft(surfaces=[*_wing(airfoil, airfoil).surfaces, tail], bodies=[body])
    aircraft.compute_reference_values()
    return aircraft


def test_a_body_and_a_relaxed_wake_use_the_same_relation():
    """The ground lift with a ground polar stays near that of the free-air polar in these paths too."""
    sections, condition = measurement.ideal_sections(1.7), _condition(1.7)

    def lift(name, path):
        aircraft = _with_body(sections[name]) if path == "body" else _wing(sections[name], sections[name])
        result = vt.analyze(aircraft, condition, _nonlinear(n_panels=8, tolerance=1e-12))
        assert result.converged
        if path == "body":
            assert result.details["lattice"].geom_cache["body_model"].tail.any()
        if path == "relaxed wake":
            # The totals of the state give the lift of the last wake shape.
            return relax_wake(result, length=1.0, max_iterations=2).totals.CL
        return result.totals.CL

    for path in ("rigid wake", "body", "relaxed wake"):
        free, near, twice = (lift(name, path) for name in ("free", "ground", "twice"))
        assert abs(near / free - 1.0) < 0.006, (path, near, free)
        assert twice / free - 1.0 > 0.007, (path, twice, free)


# ── Gradients ────────────────────────────────────────────────────────────────

def _linear_section(height: float | None) -> vt.TabulatedAirfoil:
    """Return a linear polar, which has no kink of the interpolation for the differences."""
    alpha = np.radians(np.linspace(-20.0, 25.0, 46))
    lift = 5.9 * (alpha + 0.03)
    return vt.TabulatedAirfoil(name="linear", alpha=alpha, Cl_data=lift, Cd_data=0.01 + 0.0 * alpha,
                               Cm_data=-0.02 + 0.0 * alpha, Cl_circulation_data=lift, h_over_c=height)


@pytest.mark.parametrize("rule", ["weissinger", "quarter_chord"])
def test_gradients_have_the_image_of_the_polar(rule):
    """The adjoint gradients agree with central differences. The polar and its height are data."""
    gpu.set_precision("float64")    # The precision of the adjoint, also on the CPU.
    aircraft = _wing(_linear_section(1.2), _linear_section(1.5), _linear_section(None))
    condition = _condition(beta=math.radians(3.0), phi=math.radians(2.0))
    settings = _nonlinear(n_panels=8, section_point=rule, tolerance=1e-13)
    outputs, inputs = ("CL", "CDi", "Cm", "Cl"), ("alpha", "beta", "phi", "h")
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
    checked = vt.check_gradients(aircraft, condition, settings, outputs=("CL", "CDi"), wrt=("nodes",))
    assert checked["pass"], checked["details"]


# ── GPU ──────────────────────────────────────────────────────────────────────

@pytest.mark.gpu
@pytest.mark.parametrize("precision, limit", [("float64", 1e-13), ("float32", 2e-6)])
@pytest.mark.parametrize("kernels", ["warp", "torch"])
def test_gpu_gives_the_cpu_result_with_ground_polars(cuda, kernels, precision, limit):  # noqa: F811
    """Each GPU path removes the images of the polars, for one case and for a batch with different ground planes."""
    aircraft = _mixed()
    for rule in ("weissinger", "quarter_chord"):
        settings = _nonlinear(section_point=rule, tolerance=1e-11 if precision == "float64" else 1e-6)
        for state in CONDITIONS.values():
            condition = _condition(**state)
            gpu.set_device("cpu")
            expected = vt.analyze(aircraft, condition, _nonlinear(section_point=rule))
            angles = [0.5 * ALPHA, ALPHA, 1.5 * ALPHA]
            sweep = _sweep(aircraft, condition, _nonlinear(section_point=rule), angles)
            gpu.set_device("gpu")
            gpu.set_precision(precision)
            gpu.set_kernel_backend(kernels)
            result = vt.analyze(aircraft, condition, settings)
            assert result.details["device"] == "gpu" and result.converged
            np.testing.assert_allclose(_loads(result), _loads(expected), rtol=0.0, atol=limit)
            assert _notes(result) == _notes(expected) != []
            for on_gpu, on_cpu in zip(_sweep(aircraft, condition, settings, angles), sweep):
                assert on_gpu.details["device"] == "gpu"
                np.testing.assert_allclose(_loads(on_gpu), _loads(on_cpu), rtol=0.0, atol=max(limit, 1e-10))
    aircraft = _with_body(_ground_section(1.7))
    result = vt.analyze(aircraft, _condition(1.7), settings)
    assert result.details["device"] == "gpu"
    gpu.set_device("cpu")
    expected = vt.analyze(aircraft, _condition(1.7), _nonlinear(section_point="quarter_chord"))
    np.testing.assert_allclose(_loads(result), _loads(expected), rtol=0.0, atol=limit)


def test_the_note_is_a_run_time_warning_once_per_case():
    """The warning of one case names the polars once."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        vt.analyze(_mixed(), _condition(), _nonlinear())
    assert sum(NOTE in str(item.message) for item in caught) == 1
