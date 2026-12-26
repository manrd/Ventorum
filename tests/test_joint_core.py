# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""One vortex core for all the strips at a joint of surfaces.

The circulation continues across a joint, so the trailing legs of the two
strips there must cancel except for the change of the circulation. The code
sums each leg with the full circulation of its strip. Two legs with different
core radii leave a rest that is proportional to the full circulation. So all
strips at a joint have the core of the narrowest strip there.

The checks:

* the two legs at a joint cancel, and only the strips at a joint change,
* a single surface, equal strips at a joint and surfaces that do not meet keep
  their core bit for bit, also after a rigid motion,
* a wing in parts with an explicit spacing agrees with the wing as one
  surface, and the lift of a wing with winglets rises with the mesh,
* the near field and the Trefftz plane use the same core, also with a small
  gap at the joint,
* all CPU and GPU kernels, the ground images, the batches, the march in time
  and the harmonic solver use it,
* the node gradients follow it, and they stay smooth at equal strips.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import replace

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero import loads, vortex
from ventorum.aero.system import build_sources, make_unknown_map
from ventorum.core import trust
from ventorum.geometry import lattice as L
from ventorum.geometry import lattice_cache
from ventorum.geometry.lattice import build_lattice
from ventorum.geometry.transform import transform_lattice
from ventorum.solvers.factory import make_solver

HALF_PI = 0.5 * math.pi
SOLVERS = ("vlm", "linear", "nonlinear")
TOTALS = ("CL", "CDi", "Cm", "CY", "Cl", "Cn", "CDi_nearfield")


def _surface(name, semi_span, position=(0.0, 0.0, 0.0), symmetric=True, root=1.0, tip=1.0, **kw):
    return vt.LiftingSurface(name=name, semi_span=semi_span, position=np.array(position, dtype=float),
                             is_symmetric=symmetric, sections=[vt.WingSection(0.0, root), vt.WingSection(1.0, tip)], **kw)


def _pair(surface):
    return [surface, surface.mirrored()]


def _aircraft(*surfaces):
    return vt.Aircraft(surfaces=list(surfaces), S_ref=6.0, b_ref=6.0, c_ref=1.0, ref_point=np.array([0.3, 0.0, 0.0]))


def _one_wing(**kw):
    return _aircraft(_surface("wing", 3.0, **kw))


def _cut_wing(left, right, gap=0.0, sweep=0.0):
    """Return a rectangular wing of span 6 m in two parts, with even strips on each part and a gap [m] between them."""
    slope = math.radians(sweep)
    a = _surface("left", 3.0, (0.0, -3.0, 0.0), False, n_panels=left, spacing="uniform", sweep_le=slope)
    b = _surface("right", 3.0, (3.0 * math.tan(slope), gap, 0.0), False, n_panels=right, spacing="uniform", sweep_le=slope)
    return _aircraft(a, b)


def _three_parts(spacing="half-cosine", inner=1.5, sweep=0.0, **kw):
    slope = math.radians(sweep)
    outer = _surface("outer", 3.0 - inner, (inner * math.tan(slope), inner, 0.0), False, sweep_le=slope, spacing=spacing)
    return _aircraft(_surface("inner", inner, sweep_le=slope, spacing=spacing, **kw), *_pair(outer))


def _winglets(spacing="half-cosine", **kw):
    winglet = _surface("winglet", 0.45, (0.0, 3.0, 0.0), False, 1.0, 0.6, dihedral=HALF_PI, spacing=spacing)
    return _aircraft(_surface("wing", 3.0, spacing=spacing, **kw), *_pair(winglet))


def _t_tail(spacing="half-cosine", sweep=20.0):
    slope = math.radians(sweep)
    fin = _surface("fin", 1.5, symmetric=False, tip=0.8, sweep_le=slope, dihedral=HALF_PI, spacing=spacing)
    top = (1.5 * math.tan(slope), 0.0, 1.5)
    return _aircraft(fin, _surface("tail", 1.6, top, root=0.8, tip=0.6, sweep_le=slope, spacing=spacing))


def _build(aircraft, n_panels=12, collocation="vlm", n_chord=2, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build_lattice(aircraft, vt.SolverSettings(n_panels=n_panels, **kw), collocation=collocation, n_chord=n_chord)


def _solve(aircraft, solver="vlm", n_panels=12, n_chord=2, settings=None, **condition):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return vt.analyze(aircraft, vt.FlightCondition(**{"alpha": 0.05, **condition}),
                          vt.SolverSettings(solver_type=solver, n_panels=n_panels,
                                            n_chord=n_chord if solver == "vlm" else None, **(settings or {})))


def _own_core(lattice):
    """Return the core radius from the width of each strip alone [m]."""
    return L.CORE_RADIUS_FRACTION * np.minimum(lattice.width[lattice.panel_strip], lattice.panel_length)


def _own_wake_cores(lattice):
    """Return the core radii of the Trefftz plane from the strip widths alone [m], right ends first.

    The lattice has one core per wake node, from the narrowest strip there.
    """
    ends = np.tile(lattice.width, 2)
    if lattice.collocation == "vlm":
        node = L._wake_nodes(lattice.te_right, lattice.te_left, lattice.strip_core_group, lattice.strip_surface, lattice.width)
        ends = np.array([ends[node == k].min() for k in node])
    return L.CORE_RADIUS_FRACTION * ends


def _at_a_joint(lattice):
    """Return the strips with an edge at a joint."""
    return np.flatnonzero(lattice.strip_joint.max(axis=1) >= 0)


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("collocation", ["vlm", "llt"])
@pytest.mark.parametrize("ratio", [2, 10, 30])
def test_the_two_legs_at_a_joint_cancel(ratio, collocation):
    """Two strips with one circulation: only the bound vortices and the outer legs induce a velocity.

    With the core of each strip the rest at the control point of the narrow
    strip was 0.1 %, 4 % and 26 % of the velocity of one leg.
    """
    lattice = _build(_cut_wing(4, 4 * ratio), collocation=collocation, n_chord=1)
    wide, narrow = 3, 4
    sources = build_sources(lattice, np.array([1.0, 0.0, 0.0]), make_unknown_map(lattice, False))
    points = lattice.cp[[narrow]]
    velocity = vortex.horseshoe_velocity_tensor(points, sources)[0, [wide, narrow]].sum(axis=0)

    def pick(array):
        return array[[wide, narrow]]

    rc = pick(sources.rc)
    expected = vortex.segment_velocity(points, pick(sources.a), pick(sources.b), rc)[0].sum(axis=0)
    left, right = (vortex.segment_velocity(points, p, q, rc)[0] + sign * vortex.ray_velocity(points, te, pick(sources.wake_dir), rc)[0]
                   for p, q, te, sign in ((pick(sources.a_te), pick(sources.a), pick(sources.a_te), -1.0),
                                          (pick(sources.b), pick(sources.b_te), pick(sources.b_te), 1.0)))
    expected = expected + left[0] + right[1]
    leg = np.linalg.norm(left[1])
    assert np.linalg.norm(velocity - expected) < 1e-12 * leg


def test_the_strips_at_a_joint_have_the_core_of_the_narrowest_one():
    lattice = _build(_cut_wing(4, 40), n_chord=3)
    np.testing.assert_array_equal(_at_a_joint(lattice), [3, 4])
    # The joint is at the right edge of strip 3 and at the left edge of strip 4.
    np.testing.assert_array_equal(np.argwhere(lattice.strip_joint >= 0), [[3, 1], [4, 0]])
    assert lattice.width[3] == pytest.approx(10 * lattice.width[4])
    np.testing.assert_array_equal(lattice.core_width[[3, 4]], lattice.width[4])
    rest = np.setdiff1d(np.arange(lattice.n_strips), [3])
    np.testing.assert_array_equal(lattice.core_width[rest], lattice.width[rest])
    np.testing.assert_array_equal(lattice.rc, L.CORE_RADIUS_FRACTION * np.minimum(
        lattice.core_width[lattice.panel_strip], lattice.panel_length))


@pytest.mark.parametrize("collocation", ["vlm", "llt"])
def test_only_the_closest_edges_of_a_swept_joint_share_a_core(collocation):
    """On a swept surface the join tolerance also accepts the next strip edge. Its strips keep their core."""
    lattice = _build(_cut_wing(20, 40, sweep=30.0), collocation=collocation)
    pairs = L._mark_joins(lattice.surfaces, mark=False)[2]
    assert len(pairs) > 1
    np.testing.assert_array_equal(_at_a_joint(lattice), [19, 20])


@pytest.mark.parametrize("angles", [(175.0, 165.0, -165.0), (0.0, 10.0)])
def test_the_strips_of_two_surfaces_with_a_small_angle_keep_their_core(angles):
    """Near the common root the strip edges of the surfaces are less than one strip width apart. Only the root is a joint."""
    lattice = _build(_aircraft(*(_surface(f"fin {k}", 0.8, symmetric=False, dihedral=math.radians(angle), spacing="cosine")
                                 for k, angle in enumerate(angles))), 8)
    assert len(L._mark_joins(lattice.surfaces, mark=False)[2]) > len(angles)
    np.testing.assert_array_equal(_at_a_joint(lattice), 8 * np.arange(len(angles)))
    np.testing.assert_array_equal(lattice.rc, _own_core(lattice))


def test_two_surfaces_with_a_constant_gap_have_one_joint():
    """All their edges are joined pairs with one gap. The rule takes the first pair, where the strips are equal."""
    lattice = _build(_aircraft(_surface("low", 3.0, spacing="cosine", symmetric=False),
                               _surface("high", 3.0, (0.0, 0.0, 0.004), False, spacing="cosine")), 10)
    assert len(L._mark_joins(lattice.surfaces, mark=False)[2]) >= 11
    np.testing.assert_array_equal(_at_a_joint(lattice), [0, 10])
    np.testing.assert_array_equal(lattice.rc, _own_core(lattice))


@pytest.mark.parametrize("sweep", [0.0, 35.0])
def test_a_t_tail_joint_has_three_strips(sweep):
    """The fin tip meets the root edge of the tail, which has a strip on each side."""
    lattice = _build(_t_tail(sweep=sweep), 10)
    fin, tail = lattice.surfaces
    expected = [fin.strips.stop - 1, tail.strips.start + 9, tail.strips.start + 10]
    np.testing.assert_array_equal(_at_a_joint(lattice), expected)
    np.testing.assert_array_equal(lattice.core_width[expected], np.min(lattice.width[expected]))


@pytest.mark.parametrize("sweep", [0.0, 30.0])
def test_a_joint_on_an_interior_edge(sweep):
    """Two tail halves meet the fin at half of its height: two strips of the fin and one strip of each half."""
    slope = math.radians(sweep)
    fin = _surface("fin", 2.0, symmetric=False, dihedral=HALF_PI, sweep_le=slope, n_panels=10, spacing="uniform")
    half = _surface("tail", 1.0, (math.tan(slope), 0.0, 1.0), False, sweep_le=slope, n_panels=20, spacing="uniform")
    lattice = _build(_aircraft(fin, *_pair(half)))
    left = lattice.surfaces[2].strips
    np.testing.assert_array_equal(_at_a_joint(lattice), [4, 5, 10, left.stop - 1])
    np.testing.assert_allclose(lattice.width[[4, 5, 10, left.stop - 1]], [0.2, 0.2, 0.05, 0.05], rtol=1e-12)
    np.testing.assert_allclose(lattice.core_width[[4, 5, 10, left.stop - 1]], 0.05, rtol=1e-12)


def test_two_joints_are_separate_and_a_common_strip_connects_them():
    middle = _surface("middle", 1.0, (0.0, 1.0, 0.0), False, n_panels=3, spacing="uniform")
    outer = _surface("outer", 1.0, (0.0, 2.0, 0.0), False, n_panels=20, spacing="uniform")
    inner = _surface("inner", 1.0, symmetric=False, n_panels=10, spacing="uniform")
    lattice = _build(_aircraft(inner, middle, outer))
    np.testing.assert_array_equal(_at_a_joint(lattice), [9, 10, 12, 13])
    number = lattice.strip_joint.max(axis=1)
    assert number[9] == number[10] != number[12] == number[13]
    np.testing.assert_allclose(lattice.core_width[[9, 10, 12, 13]], [0.1, 0.1, 0.05, 0.05], rtol=1e-12)
    middle.n_panels = 1
    lattice = _build(_aircraft(inner, middle, outer))
    np.testing.assert_array_equal(_at_a_joint(lattice), [9, 10, 11])
    np.testing.assert_allclose(lattice.core_width[[9, 10, 11]], 0.05, rtol=1e-12)


def _unchanged():
    half = _surface("half", 3.0, symmetric=False, sweep_le=0.4)
    apart = _three_parts("auto")
    for surface in apart.surfaces[1:]:
        surface.position = surface.position + np.array([0.0, 0.2, 0.0])
    return {
        "one surface": _one_wing(sweep_le=0.4), "one surface with cosine spacing": _one_wing(spacing="cosine"),
        "two halves": _aircraft(*_pair(half)), "wing in parts": _three_parts("auto"),
        "swept wing in parts": _three_parts("auto", sweep=30.0), "short outer part": _three_parts("auto", inner=2.4),
        "winglets": _winglets("auto"), "t-tail": _t_tail("auto"), "swept t-tail": _t_tail("auto", 35.0),
        "even strips": _cut_wing(20, 20), "surfaces with a gap": apart,
        "wing and tail": _aircraft(_surface("wing", 3.0), _surface("tail", 1.0, (5.0, 0.0, 0.5))),
    }


@pytest.mark.parametrize("collocation", ["vlm", "llt"])
@pytest.mark.parametrize("n_panels", [20, 80])
def test_equal_strips_and_surfaces_without_a_joint_keep_their_core_bit_for_bit(n_panels, collocation):
    for name, aircraft in _unchanged().items():
        lattice = _build(aircraft, n_panels, collocation)
        assert lattice.core_width is lattice.width, name
        np.testing.assert_array_equal(lattice.rc, _own_core(lattice))
        prepared = loads._trefftz_core_data(lattice, False)[0]
        np.testing.assert_array_equal(prepared, _own_wake_cores(lattice) ** 2)


def test_a_moved_lattice_keeps_the_core():
    lattice = _build(_t_tail(), 10)
    turn = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(0.3), -math.sin(0.3)], [0.0, math.sin(0.3), math.cos(0.3)]])
    moved = transform_lattice(lattice, rotation=turn, translation=np.array([1.0, 2.0, 3.0]))
    np.testing.assert_array_equal(moved.rc, lattice.rc)
    assert np.any(moved.rc != _own_core(moved))


def test_the_wake_core_check_reads_the_core_of_the_joint():
    """The rows that the check keeps on the lattice belong to one set of core radii."""
    lattice = _build(_cut_wing(4, 40))
    groups = lattice.strip_core_group
    squared = lattice.rc[::2] ** 2
    np.testing.assert_array_equal(trust._wake_core_selection(lattice, True, groups)[0], squared)
    lattice.strip_joint = np.full_like(lattice.strip_joint, -1)
    own = trust._wake_core_selection(lattice, True, groups)[0]
    np.testing.assert_array_equal(own, _own_core(lattice)[::2] ** 2)
    assert own[3] > 40.0 * squared[3]


# ---------------------------------------------------------------------------
# The loads
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("spacing, inner", [("half-cosine", 1.5), ("cosine", 2.0)])
def test_a_wing_in_parts_agrees_with_one_surface(spacing, inner, solver):
    """80 strips on each part. With half-cosine spacing the lift was 4 % and the drag of the lattice 20 % too low."""
    one = _solve(_one_wing(), solver, 128).totals
    parts = _solve(_three_parts(spacing, inner), solver, 80)
    width = parts.details["lattice"].width
    ratio = width[160] / width[159]
    assert ratio > 100.0 if spacing == "half-cosine" else ratio == pytest.approx(0.5, rel=1e-9)
    assert parts.totals.CL == pytest.approx(one.CL, rel=1e-3)
    assert parts.totals.CDi == pytest.approx(one.CDi, rel=5e-3)


@pytest.mark.parametrize("solver", SOLVERS)
def test_the_error_of_a_width_step_falls_with_the_strip_width(solver):
    one = _solve(_one_wing(), solver, 128).totals
    errors = [_solve(_three_parts(), solver, count).totals.CL / one.CL - 1.0 for count in (8, 16, 32)]
    assert -0.01 < errors[0] < 0.0
    assert errors[1] == pytest.approx(errors[0] / 2.0, rel=0.1)
    assert errors[2] == pytest.approx(errors[0] / 4.0, rel=0.2)


@pytest.mark.parametrize("solver", SOLVERS)
def test_the_error_of_a_width_step_hardly_grows_with_the_ratio(solver):
    """The outer parts keep their strips. With the core of each strip the lift was 0.4 %, 0.9 % and 2.5 % low."""
    one = _solve(_one_wing(), solver, 96, n_chord=1).totals
    outer = _surface("outer", 1.5, (0.0, 1.5, 0.0), False, n_panels=12, spacing="half-cosine")
    errors = []
    for even, ratio in ((31, 4.0), (77, 10.0), (230, 30.0)):
        parts = _solve(_aircraft(_surface("inner", 1.5, n_panels=even, spacing="uniform"), *_pair(outer)), solver, n_chord=1)
        width = parts.details["lattice"].width
        assert width[2 * even] / width[2 * even - 1] == pytest.approx(ratio, rel=0.02)
        errors.append((parts.totals.CL / one.CL - 1.0, parts.totals.CDi / one.CDi - 1.0))
    errors = np.abs(errors)
    assert np.all(errors < 5e-3)
    assert np.all(errors[-1] < 1.35 * errors[0])


def test_the_lift_of_a_wing_with_winglets_rises_with_the_mesh():
    """Before, the lift fell again from 32 to 64 strips."""
    lift = [_solve(_winglets(), n_panels=count, alpha=0.07).totals.CL for count in (8, 16, 32, 64)]
    assert np.all(np.diff(lift) > 0.0)
    assert np.all(np.diff(lift, 2) < 0.0)
    assert lift[-1] == pytest.approx(_solve(_winglets("auto"), n_panels=64, alpha=0.07).totals.CL, rel=2e-3)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("gap", [0.0, 0.02, 0.5])
def test_the_near_field_and_the_trefftz_plane_use_one_core(gap, solver):
    """The two drags agree, also with a gap between the edges, in units of the narrow strip.

    The lattice has two wake nodes at a joint with a gap. A new core in the
    near field alone makes the drag of the Trefftz plane 8 % larger than the
    drag of the near field there, and 10 % larger for a lifting line without
    a gap.
    """
    totals = _solve(_cut_wing(8, 240, gap=gap * 3.0 / 240), solver).totals
    even = _solve(_cut_wing(8, 8), solver).totals
    assert totals.CDi_nearfield / totals.CDi == pytest.approx(even.CDi_nearfield / even.CDi, rel=1e-3)


@pytest.mark.parametrize("gap", [0.0, 0.1])
def test_the_wake_nodes_of_the_lattice_change_only_at_a_joint_with_a_gap(gap, monkeypatch):
    """The strips at a joint without a gap share a wake node, which already has the core of the narrowest one.

    The lattice closes a gap of the definition (tests/test_joint_lines.py). Here it stays open, as the gap at a deflected control.
    """
    if gap:
        monkeypatch.setattr(L, "joint_lines", lambda surfaces: [])
    lattice = _build(_cut_wing(4, 40, gap=gap * 3.0 / 40))
    prepared = np.sqrt(loads._trefftz_core_data(lattice, False)[0])
    expected = _own_wake_cores(lattice)
    if gap:
        assert expected[3] == pytest.approx(10.0 * expected[lattice.n_strips + 4])
        expected[3] = expected[lattice.n_strips + 4]
    np.testing.assert_allclose(prepared, expected, rtol=1e-15)


@pytest.mark.parametrize("solver", SOLVERS)
def test_ground_effect_and_sideslip(solver):
    """The images take the core of their source."""
    for condition in ({"h": 1.5}, {"beta": 0.1}):
        one = _solve(_one_wing(), solver, 96, **condition).totals
        parts = _solve(_three_parts(), solver, 48, **condition).totals
        assert parts.CL == pytest.approx(one.CL, rel=2e-3)
        assert parts.CDi == pytest.approx(one.CDi, rel=5e-3)


@pytest.mark.parametrize("solver", SOLVERS)
def test_a_batch_gives_the_result_of_single_solves(solver):
    """The batch keeps matrices of the lattice for all its cases."""
    aircraft, settings = _three_parts(), vt.SolverSettings(n_panels=10, n_chord=2 if solver == "vlm" else None)
    alphas = np.array([0.02, 0.05, 0.08])
    for height in (None, 1.5):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            batch = make_solver(solver).solve_sweep(aircraft, vt.FlightCondition(h=height), settings, alphas)
        for alpha, got in zip(alphas, batch):
            expected = _solve(aircraft, solver, 10, alpha=float(alpha), h=height).totals
            for name in TOTALS:
                assert getattr(got.totals, name) == pytest.approx(getattr(expected, name), rel=1e-9, abs=1e-12), name


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("backend", ["numba", "cython", "torch", "tenuon"])
def test_every_kernel_backend_uses_the_core(backend, solver):
    before = vortex._kernel_backend
    results = []
    try:
        for name in ("numpy", backend):
            try:
                vortex.set_kernel_backend(name)
            except (ValueError, RuntimeError) as reason:
                pytest.skip(str(reason))
            results.append(_solve(_winglets(), solver, 8, beta=0.05, h=1.5).totals)
    finally:
        vortex.set_kernel_backend(before)
    scale = abs(results[0].CL)
    for name in TOTALS:
        assert getattr(results[1], name) == pytest.approx(getattr(results[0], name), rel=1e-9, abs=1e-11 * scale), name


# ---------------------------------------------------------------------------
# The unsteady solvers
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_the_march_in_time_uses_the_core():
    """The start of a wing in parts agrees with the start of the wing as one surface. The lift was up to 6 % low."""
    condition = vt.FlightCondition(V_inf=30.0, alpha=0.05)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        one, parts = (vt.unsteady.time_response(aircraft, condition, vt.SolverSettings(n_panels=count, n_chord=4), n_steps=12)
                      for aircraft, count in ((_one_wing(), 48), (_three_parts(), 24)))
    np.testing.assert_allclose(parts.CL, one.CL, rtol=4e-3)


@pytest.mark.slow
def test_the_harmonic_solver_uses_the_core():
    condition = vt.FlightCondition(V_inf=30.0, alpha=0.05)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        one, parts = (vt.unsteady.dynamic_derivatives(aircraft, condition, vt.SolverSettings(n_panels=count, n_chord=4),
                                                      k=(0.0, 0.3)).derivatives
                      for aircraft, count in ((_one_wing(), 48), (_three_parts(), 24)))
    for name in ("CL_alpha", "CL_q", "Cm_q"):
        np.testing.assert_allclose(parts[name], one[name], rtol=4e-3)


# ---------------------------------------------------------------------------
# The gradients
# ---------------------------------------------------------------------------

@pytest.fixture
def float64_gradients():
    pytest.importorskip("torch")
    before = gpu._precision
    gpu.set_precision("float64")
    yield
    gpu.set_precision(before)


def _joint_nodes(aircraft, solver, moves):
    """Return the gradient of CL and CDi along node displacements at the joint and the central differences.

    *moves* gives per surface name the edge index and the direction [m]. The
    step is a small part of the smallest core radius.
    """
    from ventorum.core.datatypes import NodeDisplacements
    from ventorum.geometry.deformation import undeformed_nodes

    settings = vt.SolverSettings(solver_type=solver, n_panels=5, n_chord=2 if solver == "vlm" else None)
    condition = vt.FlightCondition(alpha=0.07, beta=0.02)
    nodes = undeformed_nodes(aircraft, settings, solver=solver)

    def moved(step):
        shifted = aircraft.clone()
        for surface in shifted.surfaces:
            if surface.name in moves:
                edge, direction = moves[surface.name]
                field = np.zeros_like(nodes[surface.name]["le"])
                field[edge] = step * np.asarray(direction, dtype=float)
                surface.node_displacements = NodeDisplacements(le=field, te=field.copy(), eta=nodes[surface.name]["eta"].copy())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            totals = vt.analyze(shifted, condition, settings).totals
        return np.array([totals.CL, totals.CDi])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = vt.gradients(aircraft, condition, settings, outputs=("CL", "CDi"), wrt=("nodes",))
        radius = float(vt.analyze(aircraft, condition, settings).details["lattice"].rc.min())
    adjoint = np.array([sum(float(np.dot(got.jacobian[name]["nodes"][surface][side][edge], direction))
                            for surface, (edge, direction) in moves.items() for side in ("le", "te"))
                        for name in ("CL", "CDi")])
    step = 1e-2 * radius
    differences = [(moved(h) - moved(-h)) / (2.0 * h) for h in (step, 0.5 * step)]
    return adjoint, (4.0 * differences[1] - differences[0]) / 3.0


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("spacing", ["half-cosine", "uniform"])
@pytest.mark.parametrize("direction", [(0.0, 1.0, 0.0), (0.0, 0.0, 1.0)])
def test_the_node_gradients_follow_the_core(direction, spacing, solver, float64_gradients):
    """Move the joint, and open it. With even strips the two widths are equal at the start."""
    aircraft = _three_parts(spacing)
    for moves in ({"inner": (-1, direction), "outer": (0, direction), "outer (mirror)": (0, direction)},
                  {"outer": (0, direction)}):
        adjoint, differences = _joint_nodes(aircraft, solver, moves)
        np.testing.assert_allclose(adjoint, differences, rtol=2e-6, atol=1e-9)


@pytest.mark.parametrize("solver", ["vlm", "linear"])
@pytest.mark.parametrize("fin, tail", [(5, 8), (8, 5), (5, 5)])
def test_the_gradients_of_a_t_tail_follow_the_narrowest_strip(fin, tail, solver, float64_gradients):
    """Three strips meet. The narrowest ones are the two strips of the tail, the strip of the fin, or all of them."""
    aircraft = _t_tail("uniform")
    for surface, count in zip(aircraft.surfaces, (fin, tail)):
        surface.semi_span, surface.n_panels = 1.5, count
    for name, edge, direction in (("fin", -2, (0.0, 0.0, 1.0)), ("tail", 1, (0.0, 1.0, 0.0))):
        adjoint, differences = _joint_nodes(aircraft, solver, {name: (edge, direction)})
        np.testing.assert_allclose(adjoint, differences, rtol=1e-7, atol=2e-9)


@pytest.mark.parametrize("solver", ["vlm", "linear"])
def test_the_gradients_share_the_least_width_of_two_surfaces(solver, float64_gradients):
    """Two winglets with equal strips set the core of the wide wing strip. The least width has a kink there."""
    wing = _surface("wing", 3.0, symmetric=False, n_panels=5, spacing="uniform")
    winglets = [_surface(name, 1.0, (0.0, 3.0, 0.0), False, dihedral=math.radians(angle), n_panels=8, spacing="uniform")
                for name, angle in (("up", 60.0), ("down", -60.0))]
    for direction in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
        adjoint, differences = _joint_nodes(_aircraft(wing, *winglets), solver, {"up": (1, direction)})
        np.testing.assert_allclose(adjoint, differences, rtol=1e-6, atol=2e-8)


@pytest.mark.parametrize("solver", ["vlm", "linear"])
def test_the_gradients_share_the_least_width_by_surface(solver, float64_gradients):
    """The two strips at the root of a symmetric tail change together. They count once, against the strip of the fin."""
    fins = [_surface(name, 1.5, symmetric=False, dihedral=sign * HALF_PI, n_panels=count, spacing="uniform")
            for name, sign, count in (("fin", 1.0, 8), ("wide fin", -1.0, 5))]
    aircraft = _aircraft(_surface("tail", 1.5, n_panels=8, spacing="uniform"), *fins)
    for name, direction in (("tail", (0.0, 1.0, 0.0)), ("fin", (0.0, 0.0, 1.0))):
        adjoint, differences = _joint_nodes(aircraft, solver, {name: (1, direction)})
        np.testing.assert_allclose(adjoint, differences, rtol=1e-6, atol=1e-9)


def test_strips_with_nearly_one_width_keep_their_core():
    """Below a difference of 1 % each strip has its own core. Above it all have the core of the narrowest one."""
    for left, right, core in ((100, 100, (0.03, 0.03)), (200, 201, (0.015, 3.0 / 201)), (50, 51, (3.0 / 51, 3.0 / 51))):
        lattice = _build(_cut_wing(left, right))
        np.testing.assert_allclose(lattice.core_width[[left - 1, left]], core, rtol=1e-12)
        assert (lattice.core_width is lattice.width) is (left != 50)


# ---------------------------------------------------------------------------
# The GPU
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("solver", SOLVERS)
def test_the_limit_of_equal_strips_changes_the_loads_very_little(solver, monkeypatch):
    """The widths of the narrow strips at the joint differ by 0.9 %. One core or two cores there give about the same loads."""
    aircraft, results = _three_parts("cosine", 1.507), []
    for limit in (L.JOINT_WIDTH_RTOL, 1e-9):
        monkeypatch.setattr(L, "JOINT_WIDTH_RTOL", limit)
        lattice_cache.clear()  # a cached lattice keeps the cores of its Trefftz plane
        result = _solve(aircraft, solver, 24)
        results.append(result.totals)
        lattice = result.details["lattice"]
        assert (lattice.core_width is lattice.width) is (limit > 1e-3)
    assert results[0].CL == pytest.approx(results[1].CL, rel=1e-5)
    assert results[0].CDi == pytest.approx(results[1].CDi, rel=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["warp", "torch", "tenuon"])
@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("aircraft", [_winglets(), _three_parts("half-cosine", 1.137)], ids=["winglets", "wing in parts"])
def test_the_gpu_kernels_use_the_core(aircraft, solver, backend):
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    before = gpu.get_device(), gpu._precision, gpu._kernels
    try:
        try:
            gpu.set_kernel_backend(backend)
        except (ValueError, RuntimeError) as reason:
            pytest.skip(str(reason))
        for condition in ({}, {"h": 1.5, "beta": 0.05}):
            gpu.set_device("cpu")
            reference = _solve(aircraft, solver, 10, **condition).totals
            gpu.set_device("gpu")
            for precision, tolerance in (("float64", 1e-10), ("float32", 2e-5)):
                gpu.set_precision(precision)
                got = _solve(aircraft, solver, 10, **condition)
                assert got.details["device"] == "gpu"
                for name in TOTALS:
                    scale = abs(reference.CL) if name not in ("CDi", "CDi_nearfield") else 0.0
                    assert getattr(got.totals, name) == pytest.approx(
                        getattr(reference, name), rel=tolerance, abs=tolerance * scale), (name, precision)
    finally:
        gpu.set_device(before[0])
        gpu.set_precision(before[1])
        gpu.set_kernel_backend(before[2])


@pytest.mark.gpu
@pytest.mark.parametrize("solver", ["vlm", "linear"])
def test_the_gpu_gradients_use_the_core(solver, float64_gradients):
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    settings = vt.SolverSettings(solver_type=solver, n_panels=6, n_chord=2 if solver == "vlm" else None)
    device, results = gpu.get_device(), []
    try:
        for name in ("cpu", "gpu"):
            gpu.set_device(name)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                results.append(vt.gradients(_three_parts(), vt.FlightCondition(alpha=0.07), settings, outputs=("CL", "CDi"),
                                            wrt=("alpha", "nodes")))
    finally:
        gpu.set_device(device)
    assert [r.device for r in results] == ["cpu", "cuda"]
    for output in ("CL", "CDi"):
        for surface, sides in results[0].jacobian[output]["nodes"].items():
            for side, expected in sides.items():
                np.testing.assert_allclose(results[1].jacobian[output]["nodes"][surface][side], expected,
                                           rtol=0.0, atol=1e-8 * np.max(np.abs(expected)))


def test_a_copy_with_other_widths_gets_its_own_core():
    """The core follows the strip widths and the joints of the copy, not those of the first lattice."""
    lattice = _build(_cut_wing(4, 40))
    wider = replace(lattice, width=lattice.width * np.where(np.arange(lattice.n_strips) == 4, 2.0, 1.0))
    np.testing.assert_allclose(wider.core_width[[3, 4]], 2.0 * lattice.width[4])
    no_joint = replace(lattice, strip_joint=np.full_like(lattice.strip_joint, -1))
    np.testing.assert_array_equal(no_joint.rc, _own_core(lattice))
