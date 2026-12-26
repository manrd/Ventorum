# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Joints of surfaces with different chords (vortex lattice), see ventorum.geometry.chord_joints.

Before these rules such surfaces were not joined. The end-plate effect was lost, and the loads had a step of several
percent when the difference of the chords passed about one strip width. The reference of the loads is the ring
lattice of ring_reference.py, which has no core and no join rule.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
import ring_reference

import ventorum as vt
from ventorum import gpu
from ventorum.aero.joint_legs import force_and_edge_points, lattice_leg_lines, open_pairs
from ventorum.aero.loads import LEG_FREE, LEG_KINK, leg_force_rules, mixed_edge_leg_rows
from ventorum.geometry import chord_joints
from ventorum.geometry import lattice as lattice_module
from ventorum.geometry.lattice import build_lattice, lattice_to_discretized

RAD = math.pi / 180.0
W, L = vt.WingSection, vt.LiftingSurface
CONDITION = vt.FlightCondition(V_inf=30.0, alpha=4.0 * RAD, beta=5.0 * RAD)


@pytest.fixture(autouse=True)
def _cpu():
    before = gpu.get_device()
    gpu.set_device("cpu")
    yield
    gpu.set_device(before)


def _winglets(chord, start, shapes=(None, None), controls=(), wing_strips=24, strips=4, tip_chord=0.5):
    """Return a wing with vertical winglets. Their root chord *chord* [m] starts at the station *start* of the tip chord of 1 m."""
    wing = L("wing", semi_span=3.0, n_panels=wing_strips, spacing="uniform", controls=list(controls),
             sections=[W(0.0, 1.0, shape=shapes[0]), W(1.0, 1.0, shape=shapes[0])])
    winglet = L("winglet", semi_span=0.6, n_panels=strips, spacing="uniform", is_symmetric=False, dihedral=0.5 * math.pi,
                position=np.array([start, 3.0, 0.0]),
                sections=[W(0.0, chord, shape=shapes[1]), W(1.0, tip_chord * chord, x_le=0.5 * (1.0 - tip_chord) * chord, shape=shapes[1])])
    return vt.Aircraft(surfaces=[wing, winglet, winglet.mirrored()], S_ref=6.0, b_ref=6.0, c_ref=1.0)


def _tail(chord, start, controls=((), ()), shapes=(None, None)):
    """Return a tailplane on the top edge of a fin with a chord of 1 m."""
    fin = L("fin", semi_span=1.5, n_panels=8, spacing="uniform", is_symmetric=False, dihedral=0.5 * math.pi, controls=list(controls[0]),
            sections=[W(0.0, 1.0, shape=shapes[0]), W(1.0, 1.0, shape=shapes[0])])
    tail = L("tail", semi_span=1.5, n_panels=16, spacing="uniform", position=np.array([start, 0.0, 1.5]), controls=list(controls[1]),
             sections=[W(0.0, chord, shape=shapes[1]), W(1.0, chord, shape=shapes[1])])
    return vt.Aircraft(surfaces=[fin, tail], S_ref=3.0, b_ref=3.0, c_ref=1.0)


def _split(ratio, start, shapes=(None, None)):
    """Return a flat wing in two parts with a chord step at half of the span of 8 m."""
    inner = L("inner", semi_span=2.0, n_panels=16, spacing="uniform", sections=[W(0.0, 1.0, shape=shapes[0]), W(1.0, 1.0, shape=shapes[0])])
    outer = L("outer", semi_span=2.0, n_panels=8, spacing="uniform", is_symmetric=False, position=np.array([start, 2.0, 0.0]),
              sections=[W(0.0, ratio, shape=shapes[1]), W(1.0, 0.8 * ratio, shape=shapes[1])])
    return vt.Aircraft(surfaces=[inner, outer, outer.mirrored()], S_ref=8.0, b_ref=8.0, c_ref=1.0)


def _three(first, second, strips=4):
    """Return a wing with a winglet up and a winglet down, each with ``(chord, start)`` at the tip chord of 1 m."""
    aircraft = _winglets(*first, strips=strips)
    down = L("down", semi_span=0.4, n_panels=strips, spacing="uniform", is_symmetric=False, dihedral=-80.0 * RAD,
             position=np.array([second[1], 3.0, 0.0]), sections=[W(0.0, second[0]), W(1.0, 0.6 * second[0])])
    return vt.Aircraft(surfaces=[*aircraft.surfaces, down, down.mirrored()], S_ref=6.0, b_ref=6.0, c_ref=1.0)


def _solve(aircraft, n_chord=8, condition=CONDITION, **settings):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return vt.analyze(aircraft, condition, vt.SolverSettings(solver_type="vlm", n_chord=n_chord, **settings))


def _lattice(aircraft, n_chord=8):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build_lattice(aircraft, vt.SolverSettings(solver_type="vlm", n_chord=n_chord), collocation="vlm", n_chord=n_chord)


# ---------------------------------------------------------------------------
# Loads
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("chord, start", [(0.5, 0.0), (0.5, 0.25), (0.5, 0.5), (0.75, 0.5), (2.0, -0.5), (2.0, 0.0), (1.5, -0.5)])
@pytest.mark.parametrize("make, reference, limit", [(_winglets, ring_reference.wing_with_winglets, 0.010),
                                                    (_tail, ring_reference.tail_on_fin, 0.030)])
def test_the_loads_agree_with_closed_rings(make, reference, limit, chord, start):
    """The limits are those of equal chords on this coarse mesh (0.4 % and 2.3 %). Without the join the error was 3 to 16 %."""
    got, expected = _solve(make(chord, start)).totals, reference(chord, start, incidence=4.0, sideslip=5.0)
    force = math.hypot(expected["CL"], expected["CY"])
    assert abs(got.CL - expected["CL"]) < limit * force
    assert abs(got.CY - expected["CY"]) < 0.01 * force
    assert got.CDi == pytest.approx(expected["CDi"], rel=0.02)
    assert got.trust.rating == "HIGH"


@pytest.mark.parametrize("make, shift", [(_winglets, 0.0), (_winglets, 1.0), (_tail, 0.5)])
def test_the_loads_are_smooth_in_the_chord_ratio(make, shift):
    """No step from a ratio of 0.3 to 3, and the loads go continuously into those of equal chords."""
    ratios = np.geomspace(0.3, 3.0, 25)
    loads = np.array([[t.CL, t.CY] for t in (_solve(make(r, shift * (1.0 - r)), 4).totals for r in ratios)])
    force = np.hypot(*loads.T)
    # The part of each difference that the mean slope of its two neighbours does not give.
    steps = np.diff(loads, axis=0)
    rest = steps[1:-1] - 0.5 * (steps[:-2] + steps[2:])
    assert np.max(np.abs(rest) / force[1:-2, None]) < 0.01
    equal, near = (_solve(make(r, shift * (1.0 - r)), 4).totals for r in (1.0, 1.0 - 1e-5))
    assert np.hypot(near.CL - equal.CL, near.CY - equal.CY) < 2e-5 * math.hypot(equal.CL, equal.CY)


def test_equal_chords_have_no_part_of_the_rules():
    """The lattice of equal chords has no run of the wake, no node and no moved control point, so its loads keep their bits."""
    for aircraft in (_winglets(1.0, 0.0), _tail(1.0, 0.0), _three((1.0, 0.0), (1.0, 0.0))):
        lattice = _lattice(aircraft)
        assert lattice.strip_joint.max() >= 0
        assert chord_joints.uneven_edges(lattice) is None
        assert lattice.wake_run is None and lattice.flow_frac is None and lattice.a_kink is None
        assert lattice.wake_left is lattice.te_left


def test_a_small_difference_at_equal_chords_has_no_step_of_the_loads(monkeypatch):
    """A shift of 1 mm along the chord makes the edges of two equal chords a little uneven. Surfaces in two core groups have no rule.

    An incidence step does not make them uneven: the lattice puts both edges on one line, with the same ends.
    """
    def split(step, shift=0.0):
        inner = L("inner", semi_span=2.0, n_panels=12, spacing="uniform", sections=[W(0.0, 1.0), W(1.0, 1.0)])
        outer = L("outer", semi_span=2.0, n_panels=6, spacing="uniform", is_symmetric=False, position=np.array([shift, 2.0, 0.0]),
                  dihedral=8.0 * RAD, incidence=step * RAD, sections=[W(0.0, 1.0), W(1.0, 1.0)])
        return vt.Aircraft(surfaces=[inner, outer, outer.mirrored()], S_ref=8.0, b_ref=8.0, c_ref=1.0)

    equal, step, shifted = (_solve(aircraft, 4).totals for aircraft in (split(0.0), split(0.01), split(0.0, 1e-4)))
    assert step.CL == pytest.approx(equal.CL, rel=2e-3) and step.CL > equal.CL
    assert shifted.CL == pytest.approx(equal.CL, rel=1e-4) and shifted.CDi == pytest.approx(equal.CDi, rel=1e-4)
    assert chord_joints.uneven_edges(_lattice(split(2.0), 4)) is None
    assert 0.0 < chord_joints.uneven_edges(_lattice(split(0.0, 1e-3), 4)).fade.max() < 8e-3
    monkeypatch.setattr(lattice_module, "core_groups", lambda surfaces: np.arange(len(surfaces)))
    assert chord_joints.uneven_edges(_lattice(split(0.0, 1e-3), 4)) is None


def test_the_circulation_continues_in_the_other_surface():
    """On the common part the circulations of the two narrow strips at the joint agree to the part of one row.

    Behind the last row, where the wakes leave together, they agree much closer. Ahead of the winglet the
    circulation of the wing tip goes to zero with the strip width (free edge).
    """
    result = _solve(_winglets(0.5, 0.375, wing_strips=80, strips=20), 12)
    lattice = result.details["lattice"]
    gamma = np.asarray(result.details["gamma"]).reshape(lattice.n_strips, -1)
    edges = chord_joints.uneven_edges(lattice)
    at = edges.joint == edges.joint[0]
    (tip, tip_side), (root, _) = ((int(edges.strip[i]), int(edges.side[i])) for i in np.flatnonzero(at))
    ahead, other = np.cumsum(gamma[tip]), np.cumsum(gamma[root])
    x_tip = np.asarray((lattice.a, lattice.b)[tip_side]).reshape(lattice.n_strips, -1, 3)[tip, :, 0]
    x_root = lattice.a.reshape(lattice.n_strips, -1, 3)[root, :, 0]
    inner = tip - 1 if tip_side else tip + 1
    free = x_tip < x_root[0]
    first = x_tip < x_root[0] - 1.0 / 12.0
    assert np.all(np.abs(ahead[first]) < 0.75 * np.abs(np.cumsum(gamma[inner])[first]))
    behind = other[np.searchsorted(x_root, x_tip[~free], side="right") - 1]
    row = max(np.max(np.abs(gamma[tip][~free])), np.max(np.abs(gamma[root])))
    assert np.max(np.abs(ahead[~free] - behind)) < 1.2 * row
    assert abs(ahead[-1] - other[-1]) < 0.1 * abs(ahead[-1])


# ---------------------------------------------------------------------------
# The parts of the rules
# ---------------------------------------------------------------------------

def test_the_wakes_leave_the_joint_at_the_last_trailing_edge():
    for chord, start in ((0.5, 0.2), (1.5, -0.2)):
        lattice = _lattice(_winglets(chord, start))
        edges = chord_joints.uneven_edges(lattice)
        ends = np.stack([lattice.wake_left, lattice.wake_right], axis=1)[edges.strip, edges.side]
        for number in np.unique(edges.joint):
            here = ends[edges.joint == number]
            assert np.ptp(here, axis=0).max() < 1e-12
            assert here[0, 0] == pytest.approx(max(1.0, start + chord))
        assert np.array_equal(lattice.a_te, lattice.wake_left[lattice.panel_strip])


def test_only_the_free_part_of_an_edge_has_a_leg_force():
    """The legs of the wing tip have the rule of a free edge ahead of the winglet and no force behind its leading edge."""
    lattice = _lattice(_winglets(0.4, 0.6))
    normal, scale, kind = leg_force_rules(lattice)
    edges = chord_joints.uneven_edges(lattice)
    assert sorted(set(np.round(edges.begin, 9))) == [0.0, 0.6]
    first = edges.side * lattice.n_panels + edges.strip * lattice.n_chord
    for i, row in enumerate(first):
        rows = row + np.arange(lattice.n_chord)
        if edges.begin[i] == 0.0:
            assert np.all(scale[rows] == 0.0) and np.all(kind[rows] == LEG_KINK)
            continue
        x = np.asarray((lattice.a, lattice.b)[edges.side[i]])[edges.strip[i] * lattice.n_chord + np.arange(lattice.n_chord), 0]
        assert np.all(kind[rows[x < 0.6]] == LEG_FREE) and not np.any(normal[rows[x < 0.6]])
        # The scale makes the forward segment as long as the free part of the leg.
        start, node = x[:3], np.asarray((lattice.a_kink, lattice.b_kink)[edges.side[i]])[edges.strip[i] * lattice.n_chord + np.arange(3), 0]
        np.testing.assert_allclose(scale[rows[:3]] * (node - start), 0.6 - start, atol=1e-12)
        assert np.all(scale[rows[x >= 0.6]] == 0.0)
    # This force is not one between two divisions of one vortex, so the trust score does not count it as such.
    assert not np.isin(np.flatnonzero(scale[:2 * lattice.n_panels] * (kind[:2 * lattice.n_panels] == LEG_FREE)), mixed_edge_leg_rows(lattice)).any()


def test_the_scales_of_the_free_part_give_its_length():
    """Straight legs and leg chains share the free length in the same way, continuously in the start of the common part."""
    x, end = np.array([0.1, 0.3, 0.55, 0.75]), 1.0
    lengths = []
    for begin in np.linspace(0.11, 0.99, 400):
        nodes = chord_joints.free_leg_rows(begin, x, end)
        straight = chord_joints.FreeLegs(0, np.empty(0), np.empty(0), nodes, -1)
        own, _ = chord_joints.free_leg_scales(straight, begin, x, end, None)
        stations = np.append(x, end)
        free = np.array([scale * (stations[node] - stations[row]) for scale, (row, node) in zip(own, nodes)])
        chain = chord_joints.FreeLegs(0, np.empty(0), np.empty(0), None, len(nodes) - 1)
        first = 0.5 * np.diff(stations)[chain.split]
        parts, _ = chord_joints.free_leg_scales(chain, begin, x, end, first)
        segments = np.r_[parts[:chain.split] * np.diff(stations)[:chain.split], parts[chain.split] * first]
        np.testing.assert_allclose(np.cumsum(segments[::-1])[::-1], free, atol=1e-12)
        assert np.all(free[:-1] == pytest.approx(begin - x[:len(free) - 1]))
        lengths.append(np.pad(free, (0, 4 - len(free))))
    assert np.max(np.abs(np.diff(lengths, axis=0))) < 3.0 * 0.88 / 399


def test_a_node_lies_midway_between_two_bound_points():
    """The middle of a forward segment is in the middle between two bound points, where their discrete sum has no error."""
    x = 0.125 * (np.arange(8) + 0.25)
    for begin in np.linspace(0.05, 0.95, 19):
        for row, node in chord_joints.free_leg_rows(begin, x, 1.0):
            assert node == 8 or (node - row) % 2 == 1


def test_the_legs_read_the_other_rows_between_their_bound_points():
    """At a flat joint a leg takes the velocity of the other strip midway between two of its bound points, at about its own station."""
    lattice = _lattice(_split(0.6, 0.3))
    legs = lattice_leg_lines(lattice)
    pairs = open_pairs(lattice, legs)
    assert len(pairs) == 4
    for pair in pairs:
        strip, side, other, other_side = pair
        points, others, _ = force_and_edge_points(np, legs, pair)
        bound = np.asarray((lattice.a, lattice.b)[other_side])[other * 8:other * 8 + 8, 0]
        behind = others[:, 0] > bound[0]
        stations = np.r_[bound, 1.0]
        middle = 0.5 * (stations[1:] + stations[:-1])
        assert np.max(np.min(np.abs(others[behind, 0, None] - middle), axis=1)) < 1e-12
        assert np.max(np.abs(others[behind, 0] - points[behind, 0])) <= 0.5 * np.max(np.diff(stations)) + 1e-12
        assert np.all(others[~behind, 0] <= bound[0] - 0.5 * (bound[1] - bound[0]) + 1e-12)


def test_two_leading_edges_at_one_station_give_no_kink():
    """The free part of a longer edge ends at the first leading edge of the others. A minimum has two slopes where two of them are equal."""
    def halves(move):
        fin = L("fin", semi_span=1.5, n_panels=8, spacing="uniform", is_symmetric=False, dihedral=0.5 * math.pi, sections=[W(0.0, 1.0), W(1.0, 1.0)])
        right, left = (L(name, semi_span=1.5, n_panels=8, spacing="uniform", is_symmetric=False, position=np.array([at, 0.0, 1.5]),
                         sections=[W(0.0, 0.7), W(1.0, 0.5)]) for name, at in (("right", 0.2 + move), ("left", 0.2)))
        return vt.Aircraft(surfaces=[fin, right, left.mirrored()], S_ref=3.0, b_ref=3.0, c_ref=1.0)

    step = 1e-5
    middle, ahead, behind = (np.array([totals.CL, totals.CY]) for totals in (_solve(halves(move), 6).totals for move in (0.0, step, -step)))
    np.testing.assert_allclose((ahead - middle) / step, (middle - behind) / step, rtol=2e-3)


def test_a_joint_that_is_slightly_off_gives_the_same_loads():
    exact = _solve(_winglets(0.5, 0.45)).totals
    moved = _winglets(0.5, 0.45)
    right = moved.surfaces[1]
    right.position[1] += 3e-4
    off = _solve(vt.Aircraft(surfaces=[moved.surfaces[0], right, right.mirrored()], S_ref=6.0, b_ref=6.0, c_ref=1.0)).totals
    assert off.CL == pytest.approx(exact.CL, rel=1e-3) and off.CY == pytest.approx(exact.CY, rel=1e-2)


@pytest.mark.parametrize("shapes", [("0012", "0012"), ("2412", "2412"), ("4412", "0012")])
def test_the_near_field_of_a_chord_step_agrees_with_the_circulation(shapes):
    """The bound vortices of the other rows must not act on the legs with their large velocity, also when camber inclines them."""
    for ratio, start in ((0.6, 0.0), (0.6, 0.3), (1.5, -0.2)):
        result = _solve(_split(ratio, start, shapes), 6)
        lattice = result.details["lattice"]
        gamma = np.asarray(result.details["gamma"]).reshape(lattice.n_strips, -1).sum(axis=1)
        alpha, beta, speed = CONDITION.alpha, CONDITION.beta, CONDITION.V_inf
        wind = speed * np.array([math.cos(alpha) * math.cos(beta), -math.sin(beta), math.sin(alpha) * math.cos(beta)])
        force = (np.cross(wind, lattice.wake_right - lattice.wake_left) * gamma[:, None]).sum(axis=0) @ [-math.sin(alpha), 0.0, math.cos(alpha)]
        assert result.totals.CL == pytest.approx(force / (0.5 * speed**2 * 8.0), rel=3e-3)


# ---------------------------------------------------------------------------
# Three chord grids at one joint
# ---------------------------------------------------------------------------

def test_narrow_strips_at_a_joint_of_three_chord_grids():
    """Without the rule for the control points the system of such joints can be close to singular.

    With 80 strips on each winglet these rows gave a lift of -1.03 and 1.71 times the free-stream pressure. The
    reference is the same aircraft with wide strips.
    """
    for first, second in (((1.0, 0.669), (0.803, 0.215)), ((0.98, 0.3), (0.72, 0.12)), ((0.6, 0.2), (0.4, 0.45))):
        narrow, wide = (_solve(_three(first, second, strips), 4) for strips in (80, 6))
        assert narrow.details["lattice"].flow_frac is not None
        assert narrow.totals.CL == pytest.approx(wide.totals.CL, rel=0.01)
        assert narrow.totals.CY == pytest.approx(wide.totals.CY, abs=0.01 * wide.totals.CL)


def test_the_control_points_move_only_next_to_three_grids():
    """The rule needs three different grids and strips narrower than a part of a row, and it starts continuously."""
    assert _lattice(_three((0.6, 0.2), (0.6, 0.2), 40), 4).flow_frac is None
    assert _lattice(_winglets(0.6, 0.2, strips=40), 4).flow_frac is None
    lattice = _lattice(_three((0.6, 0.2), (0.4, 0.45), 40), 4)
    moved = lattice.flow_frac != lattice.cp_frac
    names = np.array([s.name.split(" (")[0] for s in lattice.surfaces])[lattice.strip_surface]
    # The wing starts ahead of the two winglets. Its circulation goes to zero there, so its points stay.
    assert set(names[moved]) == {"winglet", "down"}
    right = np.flatnonzero(moved & (names == "winglet") & (lattice.qc_mid[:, 1] > 0.0))
    assert np.all(np.diff(lattice.flow_frac[right]) < 0.0) and lattice.flow_frac[right[0]] < chord_joints.FOLLOW_FRACTION
    rows = lattice.cp.reshape(lattice.n_strips, -1, 3)
    for part, surface in zip(lattice.surfaces, lattice_to_discretized(lattice)):
        np.testing.assert_allclose(surface.control_points[:, 1:], rows[part.strips, 0, 1:], atol=1e-12)
    # The forces and the wake plane keep the middle of the strips.
    np.testing.assert_allclose(lattice.force_points, 0.5 * (lattice.a + lattice.b), atol=1e-14)
    small = _lattice(_three((0.6, 0.2), (0.6, 0.2 + 1e-4), 40), 4).flow_frac
    assert small is None or np.max(np.abs(small - 0.5)) < 1e-3


# ---------------------------------------------------------------------------
# Camber and controls
# ---------------------------------------------------------------------------

def test_cambered_edges_lie_on_the_chord_line_of_the_joint():
    """The heights of the mean lines go to zero at the joint. Next to equal chords the change is smooth."""
    lattice = _lattice(_winglets(0.6, 0.3, shapes=("4412", "2412")))
    edges = chord_joints.uneven_edges(lattice)
    for strip, side in zip(edges.strip, edges.side):
        points = np.asarray((lattice.a, lattice.b)[side])[strip * 8:strip * 8 + 8]
        np.testing.assert_allclose(points[:, 2], 0.0, atol=1e-12)
    loads = [_solve(_winglets(1.0 - d, 0.0, shapes=("4412", "4412")), 6).totals.CL for d in (0.0, 1e-6, 1e-4)]
    assert abs(loads[1] - loads[0]) < 1e-5 * loads[0] and abs(loads[2] - loads[0]) < 2e-4 * loads[0]


def test_a_control_holds_its_edge_at_a_joint_of_different_chords():
    """The rudder does not turn the top edge of the fin, and the same deflection as a command in the march gives the same loads."""
    def rudder(angle):
        return _tail(0.6, 0.2, ((vt.ControlSurface("rudder", 0.0, 1.0, 0.7, deflection=angle * RAD),), ()))

    lattice = _lattice(rudder(8.0), 5)
    edges = chord_joints.uneven_edges(lattice)
    assert edges is not None
    field = lattice.geom_cache["flap_field"]
    assert np.max(np.abs(field["angle"])) == pytest.approx(8.0 * RAD)
    assert not np.any(field["angle"][edges.strip, edges.side])
    settings = vt.SolverSettings(solver_type="vlm", n_chord=5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        built = vt.unsteady.time_response(rudder(8.0), CONDITION, settings, n_steps=3)
        moved = vt.unsteady.time_response(rudder(0.0), CONDITION, settings, n_steps=3, controls={"rudder": lambda t: 8.0 * RAD})
    np.testing.assert_allclose(moved.CY, built.CY, rtol=1e-8)


@pytest.mark.parametrize("ratio", [1.0, 0.97, 0.9])
@pytest.mark.parametrize("strips", [4, 40])
def test_a_control_goes_on_or_holds_its_edge_as_the_edges_join(ratio, strips):
    """With matching chords the join of a flap goes on over the joint, else the flap holds its edge. Each joint has one set of rules."""
    flap = vt.ControlSurface("flap", 0.5, 1.0, 0.75, deflection=6.0 * RAD)
    aircraft = _winglets(ratio, 0.0, controls=(flap,), wing_strips=5 * strips, strips=strips)
    lattice = _lattice(aircraft, 4)
    field, joint = lattice.geom_cache["flap_field"], lattice.strip_joint >= 0
    turns, uneven = np.any(field["angle"][joint]), chord_joints.uneven_edges(lattice)
    assert turns == (ratio == 1.0 or strips == 4 and ratio > 0.95)
    assert (uneven is None) == turns
    assert not any("does not resolve this junction" in w for w in lattice.join_warnings)


# ---------------------------------------------------------------------------
# All paths
# ---------------------------------------------------------------------------

CASES = {"winglets": lambda: _winglets(0.5, 0.35), "tail": lambda: _tail(1.4, -0.3), "camber": lambda: _winglets(0.6, 0.4, shapes=("2412", "0012")),
         "three": lambda: _three((0.6, 0.2), (0.4, 0.45), 12)}


@pytest.mark.parametrize("name", CASES)
def test_the_unsteady_solvers_and_the_coupling_use_the_joint(name):
    """A march from the steady wake, the harmonic solver at zero frequency and a polar with the slope 2 pi give the steady lattice."""
    from ventorum.unsteady.rings import build_ring_lattice
    from ventorum.viscous.alpha_correction import solve_viscous

    aircraft, settings = CASES[name](), vt.SolverSettings(solver_type="vlm", n_chord=5)
    steady = _solve(aircraft, 5).totals
    lattice = _lattice(aircraft, 5)
    for extension in (0.0, 0.25):
        rings = build_ring_lattice(lattice, te_extension_fraction=extension)
        ends = np.stack([rings.te_left, rings.te_right], axis=1)
        for number in range(lattice.strip_joint.max() + 1):
            at = lattice.strip_joint == number
            assert not at.any() or np.ptp(ends[at], axis=0).max() < 1e-12
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        march = vt.unsteady.time_response(aircraft, CONDITION, settings, n_steps=2, initial_wake="steady")
        slope = vt.unsteady.dynamic_derivatives(aircraft, CONDITION, settings, k=(0.0,)).derivatives["CL_alpha"]
        lift = [vt.analyze(aircraft, vt.FlightCondition(V_inf=30.0, alpha=CONDITION.alpha + d, beta=CONDITION.beta), settings).totals.CL
                for d in (-1e-3, 1e-3)]
    assert march.CL[-1] == pytest.approx(steady.CL, rel=5e-3) and march.CY[-1] == pytest.approx(steady.CY, abs=5e-3 * steady.CL)
    assert float(np.ravel(slope)[0]) == pytest.approx((lift[1] - lift[0]) / 2e-3, rel=5e-3)
    if name != "camber":
        angle = np.radians(np.linspace(-14.0, 18.0, 33))
        polar = vt.TabulatedAirfoil(alpha=angle, Cl_data=2.0 * np.pi * angle, Cd_data=0.0 * angle + 1e-6)
        coupled = solve_viscous(aircraft, CONDITION, settings, polar, model="vlm").totals
        assert coupled.CL == pytest.approx(steady.CL, rel=1e-5) and coupled.CY == pytest.approx(steady.CY, rel=1e-4)


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["warp", "torch"])
@pytest.mark.parametrize("name", CASES)
def test_the_gpu_gives_the_loads_of_the_cpu(name, backend):
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    before = gpu.get_device(), gpu._precision, gpu._kernels
    try:
        try:
            gpu.set_kernel_backend(backend)
        except (ValueError, RuntimeError) as reason:
            pytest.skip(str(reason))
        for extra in ({}, {"h": 1.2}, {"mach": 0.25}):
            condition = vt.FlightCondition(V_inf=30.0, alpha=CONDITION.alpha, beta=CONDITION.beta, **extra)
            gpu.set_device("cpu")
            expected = _solve(CASES[name](), 5, condition)
            force = expected.details["loads"].strip_force
            gpu.set_device("gpu")
            for precision, tolerance in (("float64", 1e-10), ("float32", 2e-3)):
                gpu.set_precision(precision)
                got = _solve(CASES[name](), 5, condition)
                assert got.details["device"] == "gpu"
                np.testing.assert_allclose(got.details["loads"].strip_force, force, atol=tolerance * np.max(np.abs(force)))
                assert got.totals.CDi == pytest.approx(expected.totals.CDi, rel=10.0 * tolerance)
    finally:
        gpu.set_device(before[0])
        gpu.set_precision(before[1])
        gpu.set_kernel_backend(before[2])


@pytest.mark.slow
@pytest.mark.parametrize("make", [
    lambda: _winglets(1.0, 0.0, wing_strips=8), lambda: _winglets(0.6, 0.3, wing_strips=8),
    lambda: _winglets(0.99, 0.0, ("2412", "2412"), wing_strips=8), lambda: _tail(0.7, 0.3), lambda: _split(0.7, 0.2), lambda: _three((0.6, 0.2), (0.4, 0.45), 6)],
    ids=["equal", "different", "between with camber", "tail", "chord step", "three grids"])
def test_the_gradients_agree_with_differences(make):
    """Also at equal chords, where the last trailing edge of the joint changes from one surface to the other."""
    from ventorum.sensitivity import check_gradients

    before = gpu._precision
    try:
        gpu.set_precision("float64")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            report = check_gradients(make(), CONDITION, vt.SolverSettings(solver_type="vlm", n_chord=4), outputs=("CL", "CY", "CD"),
                                     wrt=("alpha", "planform"), rtol=3e-6)
            gpu.set_precision("float32")
            single = vt.gradients(make(), CONDITION, vt.SolverSettings(solver_type="vlm", n_chord=4), outputs=("CL",), wrt=("alpha",))
    finally:
        gpu.set_precision(before)
    assert float(np.ravel(single.jacobian["CL"]["alpha"])[0]) == pytest.approx(report["details"]["CL:alpha"]["ref"], rel=1e-4)
    failed = {key: (item["grad"], item["ref"]) for key, item in report["details"].items() if item.get("compared") and not item["passed"]}
    assert report["pass"], failed


def test_a_rigid_motion_keeps_the_loads():
    """The moved lattice has the run of the wakes and the moved control points of the original."""
    from ventorum.aero.loads import trefftz_induced_drag
    from ventorum.geometry.transform import transform_lattice

    lattice = _lattice(_three((0.6, 0.2), (0.4, 0.45), 20), 4)
    c, s = math.cos(0.3), math.sin(0.3)
    turn = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    moved = transform_lattice(lattice, rotation=turn, translation=np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(moved.wake_left, lattice.wake_left @ turn.T + [1.0, 2.0, 3.0], atol=1e-12)
    np.testing.assert_array_equal(moved.flow_frac, lattice.flow_frac)
    np.testing.assert_allclose(leg_force_rules(moved)[1], leg_force_rules(lattice)[1], atol=1e-9)
    gamma, axis = np.linspace(-0.5, 1.0, lattice.n_strips), np.array([1.0, 0.0, 0.0])
    assert trefftz_induced_drag(moved, gamma, turn @ axis, 1.0)[0] == pytest.approx(trefftz_induced_drag(lattice, gamma, axis, 1.0)[0], rel=1e-9)
