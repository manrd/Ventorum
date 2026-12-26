# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""The edges of the surfaces at a joint are on one line (:mod:`ventorum.geometry.joint_lines`).

The join rule accepts edges up to one strip width apart: a tailplane with an
incidence on a fin, a winglet on a wing with washout, rounded coordinates. The
large circulations of the strips there cancel only on one line. With each edge
on its own chord line a tail incidence of 0.5 deg gave a negative induced drag
on the default mesh.

The reference is :mod:`ring_reference`, a lattice of closed vortex rings
without a core and without a join rule. There the edge of the fin or of the
winglet follows the chord line of the other surface.
"""

import math
import warnings

import numpy as np
import pytest
import ring_reference as rings

import ventorum as vt
from ventorum import gpu
from ventorum.core.datatypes import NodeDisplacements
from ventorum.geometry import joint_lines, lattice_cache
from ventorum.geometry import lattice as lattice_module
from ventorum.geometry.deformation import undeformed_nodes
from ventorum.geometry.lattice import build_lattice, surface_edge_geometry

W, L, RAD = vt.WingSection, vt.LiftingSurface, math.pi / 180.0
CONDITION = vt.FlightCondition(V_inf=30.0, alpha=4.0 * RAD, beta=5.0 * RAD)


@pytest.fixture(autouse=True)
def _cpu():
    before = gpu.get_device()
    gpu.set_device("cpu")
    yield
    gpu.set_device(before)


def _tail(angle=0.0, height=0.0, chord=1.0, start=0.0, strips=8, controls=((), ()), shape=None, dihedral=0.0, taper=1.0, spacing="uniform"):
    """Return a fin of 1 m x 1.5 m and a tailplane with an incidence *angle* [deg], *height* [m] above the top of the fin."""
    fin = L("fin", semi_span=1.5, n_panels=strips, spacing=spacing, is_symmetric=False, dihedral=0.5 * math.pi, controls=list(controls[0]),
            sections=[W(0.0, 1.0), W(1.0, 1.0)])
    tail = L("tail", semi_span=1.5, n_panels=strips, spacing=spacing, position=np.array([start, 0.0, 1.5 + height]), incidence=angle * RAD,
             dihedral=dihedral * RAD, controls=list(controls[1]), sections=[W(0.0, chord, shape=shape), W(1.0, taper * chord, shape=shape)])
    return vt.Aircraft(surfaces=[fin, tail], S_ref=3.0, b_ref=3.0, c_ref=1.0)


def _wing(washout=0.0, height=0.0, chord=1.0, start=0.0, strips=12, cant=90.0, lower=None, shape=None, out=0.0):
    """Return a wing of 6 m x 1 m with washout [deg] and winglets, *height* [m] above the wing plane and *out* [m] past the tip."""
    wing = L("wing", semi_span=3.0, n_panels=strips, spacing="uniform", sections=[W(0.0, 1.0, shape=shape), W(1.0, 1.0, twist=-washout * RAD, shape=shape)])
    parts = [L("winglet", semi_span=0.6, n_panels=strips // 3, spacing="uniform", is_symmetric=False, dihedral=cant * RAD,
               position=np.array([start, 3.0 + out, height]), sections=[W(0.0, chord), W(1.0, 0.5 * chord, x_le=0.25 * chord)])]
    if lower is not None:
        parts.append(L("lower", semi_span=0.4, n_panels=strips // 4, spacing="uniform", is_symmetric=False, dihedral=-80.0 * RAD,
                       position=np.array([lower[1], 3.0, 0.0]), sections=[W(0.0, lower[0]), W(1.0, 0.6 * lower[0])]))
    return vt.Aircraft(surfaces=[wing, *(item for part in parts for item in (part, part.mirrored()))], S_ref=6.0, b_ref=6.0, c_ref=1.0)


def _break(fold, step, ratio=1.0, strips=10):
    """Return a wing in two parts with a dihedral break *fold* and an incidence *step* of the outer part [deg]."""
    inner = L("inner", semi_span=2.0, n_panels=strips, spacing="uniform", sections=[W(0.0, 1.0), W(1.0, 1.0)])
    outer = L("outer", semi_span=2.0, n_panels=strips, spacing="uniform", is_symmetric=False, dihedral=fold * RAD, incidence=step * RAD,
              position=np.array([0.1 * (ratio < 1.0), 2.0, 0.0]), sections=[W(0.0, ratio), W(1.0, 0.8 * ratio)])
    return vt.Aircraft(surfaces=[inner, outer, outer.mirrored()], S_ref=8.0, b_ref=8.0, c_ref=1.0)


def _fins_at_the_tips(height=0.0, strips=60):
    """Return a tailplane with a fin above and a fin below each tip. The two fins start *height* [m] above the tailplane."""
    upright = {"is_symmetric": False, "spacing": "uniform"}
    plane = L("tail", semi_span=1.5, n_panels=2 * strips, spacing="uniform", sections=[W(0.0, 1.0), W(1.0, 1.0)])
    upper = L("upper", semi_span=0.75, n_panels=strips, dihedral=90.0 * RAD, position=np.array([0.0, 1.5, height]), sections=[W(0.0, 1.0), W(1.0, 0.6)], **upright)
    under = L("under", semi_span=0.5, n_panels=2 * strips // 3, dihedral=-90.0 * RAD, position=np.array([0.0, 1.5, height]), sections=[W(0.0, 1.0), W(1.0, 0.7)], **upright)
    return vt.Aircraft(surfaces=[plane, upper, upper.mirrored(), under, under.mirrored()], S_ref=3.0, b_ref=3.0, c_ref=1.0)


def _solve(aircraft, n_chord=8, condition=CONDITION, solver_type="vlm"):
    lattice_cache.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return vt.analyze(aircraft, condition, vt.SolverSettings(solver_type=solver_type, n_chord=n_chord))


def _lattice(aircraft, n_chord=4):
    lattice_cache.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build_lattice(aircraft, vt.SolverSettings(solver_type="vlm"), collocation="vlm", n_chord=n_chord)


def _forces(totals):
    return np.array([totals.CL, totals.CY])


# ---------------------------------------------------------------------------
# Loads against closed vortex rings
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("chord, start", [(1.0, 0.0), (0.75, 0.25)])
@pytest.mark.parametrize("angle, height", [(0.0, 0.0), (0.3, 0.0), (-1.0, 0.0), (3.0, 0.0), (-3.0, 0.0), (0.0, 0.02), (0.0, -0.02)])
@pytest.mark.parametrize("make, reference, key, strips", [(_tail, rings.tail_on_fin, "tail_incidence", 16), (_wing, rings.wing_with_winglets, "washout", 24)],
                         ids=["tail", "winglet"])
def test_the_loads_agree_with_closed_rings(make, reference, key, strips, angle, height, chord, start):
    """The error is that of a joint without an offset. With each edge on its own line it was up to 40 % for these cases."""
    closed = reference(chord, start, incidence=4.0, sideslip=5.0, strips=strips, **{key: angle, "height": height})
    totals = _solve(make(angle, height, chord, start, strips)).totals
    force = np.array([closed["CL"], closed["CY"]])
    assert np.max(np.abs(_forces(totals) - force)) < 0.012 * np.linalg.norm(force)
    assert totals.CDi == pytest.approx(closed["CDi"], rel=5e-3)


@pytest.mark.parametrize("chord, start", [(1.0, 0.0), (0.8, 0.1)])
def test_narrow_strips_keep_the_loads(chord, start):
    """With strips of 19 mm, as on the default mesh, an incidence of 0.5 deg turned the drag negative, and 3 mm cost 37 % of the force."""
    aircraft = {angle: _solve(_tail(angle, 0.0, chord, start, 80), 4).totals for angle in (-0.5, 0.0, 0.5)}
    exact = aircraft[0.0]
    force = np.linalg.norm(_forces(exact))
    # The lift is linear in the incidence, and the side force hardly changes.
    assert abs(aircraft[0.5].CL + aircraft[-0.5].CL - 2.0 * exact.CL) < 2e-3 * force
    for angle in (-0.5, 0.5):
        assert abs(aircraft[angle].CY - exact.CY) < 0.02 * force
        assert aircraft[angle].CDi == pytest.approx(aircraft[angle].CDi_nearfield, rel=0.05)
        assert aircraft[angle].trust.rating == exact.trust.rating
    for height in (-0.006, 0.003):
        # The fin is shorter or longer by this height.
        totals = _solve(_tail(0.0, height, chord, start, 80), 4).totals
        np.testing.assert_allclose(_forces(totals), _forces(exact), atol=0.01 * force)
        assert totals.CDi == pytest.approx(exact.CDi, rel=5e-3)


@pytest.mark.parametrize("solver", ["linear", "nonlinear"])
def test_the_lifting_lines_use_the_line(solver):
    exact, moved = (_solve(_tail(0.0, height, strips=60), 1, solver_type=solver).totals for height in (0.0, -0.01))
    np.testing.assert_allclose(_forces(moved), _forces(exact), atol=0.01 * np.linalg.norm(_forces(exact)))


# ---------------------------------------------------------------------------
# The line
# ---------------------------------------------------------------------------

JOINTS = {
    "tail": lambda: _tail(1.5, 0.0),
    "tail with dihedral": lambda: _tail(-2.0, 0.004, 0.7, 0.2, dihedral=8.0),
    "winglet": lambda: _wing(2.0, 0.0),
    "canted winglet": lambda: _wing(-1.0, 0.003, 0.6, 0.4, cant=60.0, out=0.004),
    "two winglets": lambda: _wing(1.5, 0.0, 0.6, 0.3, 16, lower=(0.5, 0.1)),
    "camber": lambda: _wing(2.0, 0.0, shape="4412"),
    "small fold": lambda: _break(8.0, 1.0),
    "flat joint": lambda: _break(0.0, -1.0, 0.7),
}


@pytest.mark.parametrize("name", JOINTS)
def test_all_edges_and_all_wakes_of_a_joint_are_on_one_line(name):
    lattice = _lattice(JOINTS[name]())
    surfaces = lattice.surfaces
    lines = lattice_module.joint_lines(surfaces)
    assert lines and any(surface.edge_le_given is not None for surface in surfaces)
    for line in lines:
        start, end = (getattr(surfaces[line[0][0]], ends)[line[0][1]] for ends in ("edge_le_chord", "edge_te_chord"))
        direction = (end - start) / np.linalg.norm(end - start)
        wakes = []
        for s, e in line:
            for point in (surfaces[s].edge_le_chord[e], surfaces[s].edge_te_chord[e]):
                assert np.linalg.norm(np.cross(point - start, direction)) < 1e-12
            for k, wake in ((e - 1, lattice.wake_right), (e, lattice.wake_left)):
                if 0 <= k < len(surfaces[s].edge_le) - 1:
                    wakes.append(wake[surfaces[s].strips.start + k])
        assert np.ptp(wakes, axis=0).max() < 1e-9
    assert _narrowest(surfaces) > 0.49


def _narrowest(surfaces):
    """Return the smallest width of a strip at its leading or trailing edge over the width of the definition [-]."""
    out = [1.0]
    for surface in surfaces:
        if surface.edge_le_given is not None:
            for nodes, given in ((surface.edge_le_chord, surface.edge_le_given), (surface.edge_te_chord, surface.edge_te_given)):
                strips, before = np.diff(nodes, axis=0), np.diff(given, axis=0)
                out.append(np.min(np.sum(strips * before, axis=1) / np.sum(before * before, axis=1)))
    return min(out)


@pytest.mark.parametrize("aircraft", [lambda: _tail(0.0, 0.0365, strips=40), lambda: _wing(0.0, 0.029, strips=60), lambda: _break(20.0, 2.2, strips=66)],
                         ids=["tail", "winglet", "fold"])
def test_no_strip_loses_more_than_half_of_its_width(aircraft):
    """Near the end of the join a move is as long as a strip is wide. The next nodes then take a part of it."""
    lattice = _lattice(aircraft())
    moved = [np.flatnonzero(np.any(surface.edge_te_chord != surface.edge_te_given, axis=1)) for surface in lattice.surfaces if surface.edge_te_given is not None]
    assert max(len(nodes) for nodes in moved) >= 2 and _narrowest(lattice.surfaces) > 0.49
    assert lattice.strip_joint.max() >= 0


def test_a_long_move_ends_at_the_next_line():
    """The part of the neighbour nodes falls to zero at two lengths of the move or at an edge on another line. A free end that is closer moves too."""
    le = np.array([[0.0, 0.1 * k, 0.0] for k in range(6)])
    te, move = le + [1.0, 0.0, 0.0], (np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.12, 0.0]))
    np.testing.assert_allclose([share for _, share in sorted(joint_lines.move_shares(np, le, te, 0, move, {0}))], [1.0, 1.0 - 0.1 / 0.24, 1.0 - 0.2 / 0.24])
    assert dict(joint_lines.move_shares(np, le, te, 0, move, {0, 2})) == pytest.approx({0: 1.0, 1: 0.5})
    assert dict(joint_lines.move_shares(np, le, te, 0, (move[0], 0.4 * move[1]), {0})) == {0: 1.0}
    long = (move[0], 5.0 * move[1])
    assert dict(joint_lines.move_shares(np, le, te, 0, long, {0})) == pytest.approx({k: 1.0 - k / 12 for k in range(6)})


@pytest.mark.parametrize("angle", [30.0, 45.0, 80.0])
def test_a_tip_past_the_root_of_a_winglet_belongs_to_the_root(angle):
    """The planes meet at the root. With a small cant the tip is closer to the next strip edge of the winglet."""
    exact = _solve(_wing(0.0, 0.0, strips=60, cant=angle), 4).totals
    for past in (0.012, 0.022, 0.0245):
        result = _solve(_wing(0.0, 0.0, strips=60, cant=angle, out=-past), 4)
        surfaces = result.details["lattice"].surfaces
        assert sorted(lattice_module.joint_lines(surfaces)) == [[(0, 0), (2, 20)], [(0, 120), (1, 0)]]
        assert _narrowest(surfaces) > 0.49
        np.testing.assert_allclose(_forces(result.totals), _forces(exact), atol=0.02 * np.linalg.norm(_forces(exact)))


def test_each_surface_moves_in_its_own_plane():
    """The fin follows the tailplane, and the winglet follows the wing. The surface across them keeps its incidence."""
    tail = _lattice(_tail(3.0)).surfaces
    offset = 0.75 * math.sin(3.0 * RAD)
    assert np.linalg.norm(tail[0].edge_te_chord[-1] - tail[0].edge_te_given[-1]) == pytest.approx(offset, rel=0.05)
    root = len(tail[1].edge_le) // 2
    assert np.linalg.norm(tail[1].edge_te_chord[root] - tail[1].edge_te_given[root]) < 0.05 * offset
    wing = _lattice(_wing(3.0)).surfaces
    assert np.linalg.norm(wing[1].edge_te_chord[0] - wing[1].edge_te_given[0]) == pytest.approx(offset, rel=0.1)
    assert np.linalg.norm(wing[0].edge_te_chord[-1] - wing[0].edge_te_given[-1]) < 0.1 * offset
    # The nodes that move along the span stay in the plane of the fin.
    assert abs(tail[0].edge_te_chord[-1, 1]) < 1e-15


def test_the_line_depends_on_no_order_and_is_symmetric():
    aircraft = _wing(1.5, 0.003, 0.6, 0.3, lower=(0.5, 0.1))
    nodes = {}
    for order in ((0, 1, 2, 3, 4), (4, 1, 3, 0, 2)):
        lattice = _lattice(vt.Aircraft(surfaces=[aircraft.surfaces[i] for i in order], S_ref=6.0, b_ref=6.0, c_ref=1.0))
        for surface in lattice.surfaces:
            nodes.setdefault(surface.name, []).append(np.stack([surface.edge_le_chord, surface.edge_te_chord]))
    for first, second in nodes.values():
        np.testing.assert_allclose(second, first, atol=1e-14)
    mirror = np.array([1.0, -1.0, 1.0])
    for name in ("winglet", "lower"):
        np.testing.assert_allclose(nodes[f"{name} (mirror)"][0][:, ::-1] * mirror, nodes[name][0], atol=1e-14)
    np.testing.assert_allclose(nodes["wing"][0][:, ::-1] * mirror, nodes["wing"][0], atol=1e-14)


def test_the_line_is_continuous_from_a_fold_to_a_flat_joint():
    """At a flat joint the line is the mean of the edges, with a fold the intersection. No strip turns over between them."""
    offset, width = 0.95, 1.0
    last = None
    for fold in np.radians(np.linspace(0.0, 180.0, 721)[:-1]):
        # Two strips of the width 1 at an edge along x. The second one goes up by the fold, and its edge is lower.
        away = np.array([[0.0, -1.0, 0.0], [0.0, math.cos(fold), math.sin(fold)]])
        normal = np.array([[0.0, 0.0, 1.0], [0.0, -math.sin(fold), math.cos(fold)]])
        start = np.array([[0.0, 0.0, 0.0], -offset * width * normal[1]])
        le = [np.stack([start[k], start[k] + width * away[k]]) for k in (0, 1)]
        te = [points + np.array([4.0, 0.0, 0.0]) for points in le]
        moves = joint_lines.joint_moves(np, le, te, [(0, 0), (1, 0)])
        for k, (front, back) in enumerate(moves):
            np.testing.assert_allclose(front, back, atol=1e-13)
            assert front @ away[k] < 0.9 * width
        np.testing.assert_allclose(le[0][0] + moves[0][0], le[1][0] + moves[1][0], atol=1e-13)
        point = le[0][0] + moves[0][0]
        assert last is None or np.linalg.norm(point - last) < 0.02
        last = point
    flat = joint_lines.joint_moves(np, [np.array([[0.0, 0.0, 0.0], [0.0, -1.0, 0.0]]), np.array([[0.0, 0.0, 0.2], [0.0, 1.0, 0.2]])],
                                   [np.array([[1.0, 0.0, 0.0], [1.0, -1.0, 0.0]]), np.array([[1.0, 0.0, 0.2], [1.0, 1.0, 0.2]])], [(0, 0), (1, 0)])
    np.testing.assert_allclose(flat[0][0], [0.0, 0.0, 0.1], atol=1e-14)


def test_the_join_rule_compares_the_given_edges():
    """The upper plate moves 25 mm down to the wing. A lower plate 90 mm below the wing stays separate, also after this move."""
    wing = L("wing", semi_span=3.0, n_panels=100, spacing="uniform", sections=[W(0.0, 1.0), W(1.0, 1.0)])
    plates = [L(name, semi_span=0.6, n_panels=4, spacing="uniform", is_symmetric=False, dihedral=angle * RAD, position=np.array([0.0, 3.0, z]),
                sections=[W(0.0, 1.0), W(1.0, 1.0)]) for name, angle, z in (("upper", 90.0, 0.025), ("lower", -90.0, -0.09))]
    lattice = _lattice(vt.Aircraft(surfaces=[wing, *(item for plate in plates for item in (plate, plate.mirrored()))], S_ref=6.0, b_ref=6.0, c_ref=1.0))
    group = {surface.name: int(lattice.strip_core_group[surface.strips.start]) for surface in lattice.surfaces}
    assert group["wing"] == group["upper"] == group["upper (mirror)"]
    assert len({group["wing"], group["lower"], group["lower (mirror)"]}) == 3
    assert lattice.surfaces[1].edge_le_given is not None and lattice.surfaces[3].edge_le_given is None


def test_two_joints_next_to_each_other_do_not_depend_on_their_order():
    """The strip between two joints has both of its edges on a line. Each line comes from the nodes of the definition."""
    def edges(*points):
        return np.array([[0.0, y, z] for y, z in points])

    front = [edges((-1.0, 0.0), (0.0, 0.0)), edges((0.0, 0.1), (0.5, 0.1), (1.5, 0.1)), edges((0.5, 0.0), (0.7, 1.0))]
    back = [points + [1.0, 0.0, 0.0] for points in front]
    joints = [[(0, 1), (1, 0)], [(1, 1), (2, 0)]]
    results = [joint_lines.close_edges(np, front, back, order) for order in (joints, joints[::-1])]
    for first, second in zip(results[0][0] + results[0][1], results[1][0] + results[1][1]):
        np.testing.assert_array_equal(first, second)
    np.testing.assert_allclose(results[0][0][0][1], results[0][0][1][0], atol=1e-15)
    np.testing.assert_allclose(results[0][0][1][1], results[0][0][2][0], atol=1e-15)


@pytest.mark.parametrize("name, aircraft", [("tail", _tail()), ("winglet", _wing()), ("chords", _wing(0.0, 0.0, 0.6, 0.3)), ("break", _break(8.0, 0.0))])
def test_edges_on_one_line_keep_every_bit(name, aircraft, monkeypatch):
    lattice = _lattice(aircraft)
    assert all(surface.edge_le_given is None and surface.edge_te_given is None for surface in lattice.surfaces)
    first = _solve(aircraft, 4)
    monkeypatch.setattr(lattice_module, "_close_joints", lambda *args: None)
    second = _solve(aircraft, 4)
    np.testing.assert_array_equal(first.details["gamma"], second.details["gamma"])
    assert first.totals.CL == second.totals.CL and first.totals.CDi == second.totals.CDi


def test_a_gap_above_round_off_is_closed():
    """The loads have a step where the rule starts. It must be far below the steps of finite differences."""
    exact = _solve(_tail(), 4).totals
    for height in (1e-11, 1e-9, 1e-7):
        result = _solve(_tail(0.0, height), 4)
        surfaces = result.details["lattice"].surfaces
        assert surfaces[0].edge_te_given is not None
        np.testing.assert_allclose(surfaces[0].edge_te[-1], surfaces[1].edge_te[surfaces[1].edge_te.shape[0] // 2 if surfaces[1].edge_te[0, 1] < 0 else 0], atol=1e-15)
        np.testing.assert_allclose(_forces(result.totals), _forces(exact), atol=0.1 * height + 1e-14)


def test_a_line_has_one_edge_of_each_surface():
    """The lower fin ends 8 mm above the tailplane, and the upper fin starts there. Both of its first edges are near the tailplane."""
    exact, moved = _solve(_fins_at_the_tips(), 4), _solve(_fins_at_the_tips(0.008), 4)
    lattice = moved.details["lattice"]
    lines = lattice_module.joint_lines(lattice.surfaces)
    assert len(lines) == 4 and all(len({s for s, _ in line}) == len(line) == 2 for line in lines)
    assert lattice.width.min() > 0.4 * exact.details["lattice"].width.min()
    np.testing.assert_allclose(_forces(moved.totals), _forces(exact.totals), atol=0.01 * np.linalg.norm(_forces(exact.totals)))
    assert moved.totals.CDi == pytest.approx(exact.totals.CDi, rel=0.01)


# ---------------------------------------------------------------------------
# Controls, camber, ground, rates
# ---------------------------------------------------------------------------

def _by_hand(aircraft, settings):
    """Return the aircraft with the top edge of the fin moved to the root chord line of the tailplane by the user."""
    moved = aircraft.clone()
    nodes = undeformed_nodes(aircraft, settings)
    fin, tail = nodes["fin"], nodes["tail"]
    le, te = np.zeros_like(fin["le"]), np.zeros_like(fin["te"])
    slope = (tail["te"][0, 2] - tail["le"][0, 2]) / (tail["te"][0, 0] - tail["le"][0, 0])
    for move, points in ((le, fin["le"]), (te, fin["te"])):
        move[-1, 2] = tail["le"][0, 2] + slope * (points[-1, 0] - tail["le"][0, 0]) - points[-1, 2]
    moved.surfaces[0].node_displacements = NodeDisplacements(le=le, te=te, eta=np.array(fin["eta"]))
    return moved


@pytest.mark.parametrize("name, options", [
    ("camber", dict(shape="2412")), ("rudder", dict(controls=((vt.ControlSurface("rudder", 0.0, 1.0, 0.7, deflection=8.0 * RAD),), ()))),
    ("elevator", dict(controls=((), (vt.ControlSurface("elevator", 0.0, 1.0, 0.7, deflection=-6.0 * RAD),))))])
@pytest.mark.parametrize("condition", [dict(), dict(h=2.5), dict(p=1.0, q=0.5, r=1.0), dict(V_inf=100.0, mach=0.3)], ids=["free air", "ground", "rates", "Mach"])
def test_the_joint_equals_a_joint_that_the_user_closes(name, options, condition):
    aircraft, settings = _tail(1.0, 0.0, strips=24, **options), vt.SolverSettings(solver_type="vlm", n_chord=6)
    state = vt.FlightCondition(**{"V_inf": 30.0, "alpha": 3.0 * RAD, "beta": 4.0 * RAD, **condition})
    given, closed = (_solve(item, 6, state).totals for item in (aircraft, _by_hand(aircraft, settings)))
    force = np.linalg.norm(_forces(closed))
    np.testing.assert_allclose(_forces(given), _forces(closed), atol=4e-3 * force)
    np.testing.assert_allclose([given.Cl, given.Cm, given.Cn], [closed.Cl, closed.Cm, closed.Cn], atol=6e-3 * force)
    assert given.CDi == pytest.approx(closed.CDi, rel=4e-3)


@pytest.mark.parametrize("offset", [2e-4, 2e-3])
def test_the_slit_of_a_deflected_flap_stays_open(offset):
    """The step comes before the turn of the controls. A slit that the deflection opens keeps its size and its rating."""
    from test_join_across_joint import _wing as wing_in_parts

    controls = dict(inner=[("flap", 10.0, 0.2, 1.0, 0.75)], outer=[("aileron", -5.0, 0.01, 0.8, 0.6, False)])
    exact, moved = (_solve(wing_in_parts(2, offset=at, **controls), 8) for at in (0.0, offset))
    slits, others = (result.details["lattice"].geom_cache["flap_field"]["slits"] for result in (exact, moved))
    assert len(slits) == len(others) > 0
    for slit, other in zip(slits, others):
        assert other.gap == pytest.approx(slit.gap, rel=1e-2) and slit.gap > 0.05
    assert moved.totals.trust.factors["joint_slit"] == pytest.approx(exact.totals.trust.factors["joint_slit"], rel=1e-2)
    assert moved.totals.CL == pytest.approx(exact.totals.CL, rel=2e-3)


# ---------------------------------------------------------------------------
# The other paths
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_the_unsteady_solvers_use_the_line():
    """The offset changes the loads of the march as those of the steady solver. The harmonic solver gives the steady slopes."""
    settings = vt.SolverSettings(solver_type="vlm", n_chord=4)
    for exact, moved in ((_tail(strips=16), _tail(1.0, -0.01, strips=16)), (_wing(0.0, strips=24), _wing(1.0, 0.01, strips=24))):
        steady = [_solve(item, 4).totals for item in (exact, moved)]
        histories = [vt.unsteady.time_response(item, CONDITION, settings, n_steps=3, initial_wake="steady") for item in (exact, moved)]
        for key in ("CL", "CY"):
            change = np.asarray(getattr(histories[1], key)) - np.asarray(getattr(histories[0], key))
            np.testing.assert_allclose(change, getattr(steady[1], key) - getattr(steady[0], key), atol=1.5e-3 * np.linalg.norm(_forces(steady[0])))
        derivatives = vt.unsteady.dynamic_derivatives(moved, CONDITION, settings, k=(0.0,)).derivatives
        slopes = np.array([np.ravel(derivatives[key])[0] for key in ("CL_alpha", "CY_alpha")])
        up, down = (_forces(_solve(moved, 4, vt.FlightCondition(V_inf=30.0, alpha=4.0 * RAD + step, beta=5.0 * RAD)).totals) for step in (1e-3, -1e-3))
        np.testing.assert_allclose(slopes, (up - down) / 2e-3, atol=3e-3 * slopes[0])


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["tail with dihedral", "two winglets", "camber"])
def test_the_gpu_gives_the_loads_of_the_cpu(name):
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    before = gpu.get_device(), gpu._precision
    try:
        gpu.set_precision("float64")
        expected = _solve(JOINTS[name](), 4).totals
        gpu.set_device("gpu")
        got = _solve(JOINTS[name](), 4)
        assert got.details["device"] == "gpu"
        for key in ("CL", "CY", "CDi", "Cl", "Cm", "Cn"):
            assert getattr(got.totals, key) == pytest.approx(getattr(expected, key), rel=1e-9, abs=1e-11)
    finally:
        gpu.set_device(before[0])
        gpu.set_precision(before[1])


@pytest.mark.slow
@pytest.mark.parametrize("make", [
    lambda: _tail(strips=5), lambda: _tail(1.0, strips=5, taper=0.7), lambda: _tail(-1.0, 0.003, 0.7, 0.2, 5, dihedral=5.0), lambda: _wing(1.0, strips=16),
    lambda: _wing(1.0, 0.002, 0.6, 0.3, 16, lower=(0.5, 0.1), out=0.002), lambda: _break(8.0, -1.0, strips=5), lambda: _break(0.0, 1.0, 0.7, 5),
    lambda: _tail(0.5, 0.08, strips=14)],
    ids=["one line", "incidence", "offset and dihedral", "washout", "three grids", "small fold", "flat joint", "long move"])
def test_the_gradients_agree_with_differences(make):
    """The nodes at the joint depend on both surfaces, also where the edges are on one line."""
    from ventorum.sensitivity import check_gradients

    before = gpu._precision
    try:
        gpu.set_precision("float64")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            report = check_gradients(make(), CONDITION, vt.SolverSettings(solver_type="vlm", n_chord=4), outputs=("CL", "CY", "Cn"),
                                     wrt=("alpha", "planform"), rtol=3e-6)
    finally:
        gpu.set_precision(before)
    failed = {key: (item["grad"], item["ref"]) for key, item in report["details"].items() if item.get("compared") and not item["passed"]}
    assert report["compared"] > 60 and not failed


def test_the_gradient_copy_keeps_the_values_of_edges_on_one_line():
    """A move of one unit of round-off would decide a tie, for example between a strip width and a panel length.

    The derivative of the move stays: the root of the tailplane follows the plane of the fin.
    """
    torch = pytest.importorskip("torch")
    surfaces = _lattice(_tail(dihedral=7.0)).surfaces
    le, te = ([torch.tensor(np.asarray(getattr(surface, key)), dtype=torch.float64, requires_grad=True) for surface in surfaces] for key in ("edge_le", "edge_te"))
    lines = lattice_module.joint_lines(surfaces)
    new_le, new_te, moved = joint_lines.close_edges(torch, le, te, lines)
    assert moved == lines and all(torch.equal(new, old) for new, old in zip(new_le + new_te, le + te))
    (fin, top), (tail, root) = lines[0]
    slope = torch.autograd.grad(new_te[tail][root, 1], te[fin])[0]
    assert 0.8 < float(slope[top, 1]) < 1.0 and float(slope[:top].abs().max()) < 0.1


# ---------------------------------------------------------------------------
# Notes, rigid motion
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("gap", [0.05, 0.001])
def test_the_tips_of_a_biplane_with_a_small_gap_stay_apart(gap):
    """Two wings side by side have no common line: their tips keep their nodes, and a gap [m] of a core is accepted."""
    wings = [L(name, semi_span=2.0, n_panels=12, spacing="uniform", position=np.array([0.0, 0.0, z]),
               sections=[W(0.0, 1.0), W(1.0, 1.0)]) for name, z in (("Lower", 0.0), ("Upper", gap))]
    lattice = _lattice(vt.Aircraft(surfaces=wings, S_ref=4.0, b_ref=4.0, c_ref=1.0))
    lower, upper = lattice.surfaces
    # The join rule still accepts these edges, so the two wings share the cores.
    assert lattice_module.core_groups(lattice.surfaces)[0] == lattice_module.core_groups(lattice.surfaces)[1]
    assert lattice_module.joint_lines(lattice.surfaces) == []
    assert lower.edge_le_given is None and upper.edge_le_given is None
    np.testing.assert_allclose(upper.edge_le - lower.edge_le, np.tile([0.0, 0.0, gap], (lower.edge_le.shape[0], 1)), atol=1e-14)
    assert not any("closes this gap" in note for note in lattice.geom_cache.get("notes", []))


def test_the_note_gives_the_gap():
    text = [note for note in _lattice(_tail(2.0)).join_warnings if "on one line" in note]
    gap = 0.75 * math.sin(2.0 * RAD)
    assert len(text) == 1 and "'fin', 'tail'" in text[0] and f"{1e3 * gap:.1f} mm" in text[0] and f"{100.0 * gap:.1f} % of the chord" in text[0]
    assert "2 joints" in next(note for note in _lattice(_wing(2.0)).join_warnings if "on one line" in note)
    # A gap of 0.5 % of the chord or less is a small error of the coordinates.
    assert not any("on one line" in note for item in (_tail(), _tail(0.0, 0.004), _tail(0.3)) for note in _lattice(item).join_warnings)


def test_a_note_tells_when_control_points_move():
    narrow = _lattice(_wing(0.0, 0.0, 0.6, 0.3, 120, lower=(0.5, 0.1)))
    note = [text for text in narrow.join_warnings if "control points" in text]
    assert len(note) == 1 and f"{int(np.sum(narrow.flow_frac != narrow.cp_frac))} strips" in note[0] and "'lower', 'wing', 'winglet'" in note[0]
    assert not any("control points" in text for text in _lattice(_wing(0.0, 0.0, 0.6, 0.3, lower=(0.5, 0.1))).join_warnings)


def test_a_rigid_motion_keeps_the_line_and_the_given_nodes():
    from ventorum.geometry.transform import transform_lattice

    lattice = _lattice(_tail(1.5))
    angle = 0.3
    turn = np.array([[math.cos(angle), 0.0, math.sin(angle)], [0.0, 1.0, 0.0], [-math.sin(angle), 0.0, math.cos(angle)]])
    moved = transform_lattice(lattice, turn, translation=np.array([1.0, 0.0, 2.0]))
    for before, after in zip(lattice.surfaces, moved.surfaces):
        np.testing.assert_allclose(after.edge_te_given, before.edge_te_given @ turn.T + [1.0, 0.0, 2.0], atol=1e-13)
    assert lattice_module.joint_lines(moved.surfaces) == lattice_module.joint_lines(lattice.surfaces)
    np.testing.assert_array_equal(moved.strip_joint, lattice.strip_joint)


def test_the_nodes_of_the_definition_stay_available():
    aircraft = _tail(1.0)
    lattice = _lattice(aircraft)
    fin = lattice.surfaces[0]
    geometry = surface_edge_geometry(aircraft.surfaces[0], np.linspace(0.0, 1.0, len(fin.edge_le)))
    np.testing.assert_allclose(fin.edge_te_given, geometry["te"], atol=1e-14)
