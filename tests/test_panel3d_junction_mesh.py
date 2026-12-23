"""Tests of the closed wing-body mesh of the 3D panel method (ventorum.panel3d.junction).

The wing and the body form one closed surface: the nodes of the wing root
section are body nodes, and the body has no panel inside the root section.
The tests count the edges with their own code, compare the enclosed volume
with a quadrature of the exact geometry, and check the jump line behind the
wing, the grading of the body rings and the refusals outside the envelope.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from ventorum.airfoil import airfoil
from ventorum.bodies import SlenderBody
from ventorum.core.datatypes import Aircraft, ControlSurface, LiftingSurface, WingSection
from ventorum.core.errors import InputError, ValidityError
from ventorum.panel3d.body_mesh import mesh_body
from ventorum.panel3d.images import _reconstruct_full_mesh_reference, reconstruct_full_mesh
from ventorum.panel3d.junction import (
    JUNCTION_RING_GROWTH,
    JUNCTION_ROOT_STRIP_LIMIT,
    check_junction,
    mesh_wing_body,
)
from ventorum.panel3d.mesh import check_mesh, combine_panel_meshes, mesh_lifting_surface

#: Systematic mesh levels: body rings, panels around the body, chordwise and spanwise counts.
_LEVELS = {k: dict(n_rings=8 * k, n_circ=8 * k, n_chord=4 * k, n_span=3 * k) for k in (2, 3, 4)}
_TAUS = (0.1, 1.0 / 6.0, 0.2, 0.3)
_RADIUS = 0.5


def _body(**changes) -> SlenderBody:
    """Return a spheroid of length 8 m and diameter 1 m on the x axis."""
    values = dict(name="Fuselage", x=[0.0, 4.0, 8.0], width=[0.0, 1.0, 0.0], height=[0.0, 1.0, 0.0],
                  profile="spheroid")
    values.update(changes)
    return SlenderBody(**values)


def _wing(tau: float = 1.0 / 6.0, **changes) -> LiftingSurface:
    """Return a rectangular NACA 0012 mid wing of chord 1 m with body radius over semi-span *tau* [-]."""
    values = dict(
        name="Wing", semi_span=_RADIUS / tau,
        sections=[WingSection(y_frac=0.0, chord=1.0, shape="0012"),
                  WingSection(y_frac=1.0, chord=1.0, shape="0012")],
        is_symmetric=True, position=np.array([3.5, 0.0, 0.0]),
    )
    values.update(changes)
    return LiftingSurface(**values)


def _swept_wing() -> LiftingSurface:
    """Return a swept, tapered and cambered mid wing with a planform kink."""
    return LiftingSurface(
        name="Swept", semi_span=3.0,
        sections=[WingSection(y_frac=0.0, chord=1.6, x_le=0.0, shape="2412"),
                  WingSection(y_frac=0.4, chord=1.1, x_le=0.6, shape="2412"),
                  WingSection(y_frac=1.0, chord=0.6, x_le=1.4, shape="0010")],
        is_symmetric=True, position=np.array([3.2, 0.0, 0.0]),
    )


def _coords(surface: LiftingSurface) -> list[np.ndarray]:
    """Return the section coordinates [chord units] of a surface."""
    return [np.asarray(airfoil(sec.shape or "0012").coords) for sec in surface.sections]


def _mesh(surface=None, body=None, *, half=False, k=2, **changes):
    """Return the wing-body mesh of a systematic level."""
    surface = _wing() if surface is None else surface
    body = _body() if body is None else body
    counts = dict(_LEVELS[k])
    counts.update(changes)
    return mesh_wing_body(surface, _coords(surface), body, half=half, **counts)


def _loop(row) -> list[int]:
    """Return the distinct corners of one panel in loop order."""
    out: list[int] = []
    for v in row:
        v = int(v)
        if not out or (v != out[-1] and v != out[0]):
            out.append(v)
    return out


def _edges(panels) -> tuple[dict, dict]:
    """Return the panels of each undirected edge and the count of each directed edge."""
    owners: dict[tuple[int, int], list[int]] = {}
    directed: dict[tuple[int, int], int] = {}
    for i, row in enumerate(np.asarray(panels)):
        loop = _loop(row)
        for a, b in zip(loop, loop[1:] + loop[:1]):
            owners.setdefault((min(a, b), max(a, b)), []).append(i)
            directed[(a, b)] = directed.get((a, b), 0) + 1
    return owners, directed


def _volume(mesh) -> float:
    """Return the signed volume [m^3] of the panels of a mesh (two tetrahedra per panel)."""
    p = np.asarray(mesh.nodes)[np.asarray(mesh.panels)]
    return float(np.sum(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2]))
                        + np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 2], p[:, 3]))) / 6.0)


# --------------------------------------------------------------------------
# Closed volume, symmetry and enclosed volume
# --------------------------------------------------------------------------

@pytest.mark.parametrize("k", sorted(_LEVELS))
@pytest.mark.parametrize("tau", _TAUS)
def test_wing_and_body_form_one_closed_volume(tau, k):
    """The mesh has no open edge, no edge with more than two panels and no orientation conflict."""
    mesh = _mesh(_wing(tau), k=k)
    owners, directed = _edges(mesh.panels)
    assert sum(len(ps) == 1 for ps in owners.values()) == 0
    assert sum(len(ps) > 2 for ps in owners.values()) == 0
    assert sum(count > 1 for count in directed.values()) == 0
    # One connected surface: every panel is reached from the first one.
    parent = list(range(len(mesh.panels)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in owners.values():
        parent[root(a)] = root(b)
    assert len({root(i) for i in range(len(mesh.panels))}) == 1
    info = check_mesh(mesh)
    assert info["watertight"] and info["orientation_consistent"] and info["outward"]
    assert info["n_open_edges"] == 0 and info["n_nonconvex"] == 0 and info["n_self_intersections"] == 0
    assert info["min_area"] > 0.0 and info["valid_panels"]


@pytest.mark.parametrize("surface", [_wing(), _swept_wing()], ids=["rectangular", "swept"])
def test_half_mesh_is_open_on_the_plane_of_symmetry_only(surface):
    """The half mesh has open edges only on y = 0, and its mirror closes it to the full mesh."""
    half = _mesh(surface, half=True)
    full = _mesh(surface)
    assert half.half is True and full.half is False
    owners, _ = _edges(half.panels)
    open_nodes = np.unique([v for key, ps in owners.items() if len(ps) == 1 for v in key])
    assert open_nodes.size > 0
    np.testing.assert_array_equal(half.nodes[open_nodes, 1], 0.0)
    assert not any(len(ps) > 2 for ps in owners.values())
    assert check_mesh(half)["watertight"]
    assert len(full.panels) == 2 * len(half.panels)
    np.testing.assert_array_equal(full.nodes[:len(half.nodes)], half.nodes)
    np.testing.assert_array_equal(full.panels[:len(half.panels)], half.panels)


def test_mesh_is_mirror_symmetric():
    """The nodes are mirror images in y = 0, and in z = 0 for a symmetric section, bit for bit."""
    mesh = _mesh(k=3)
    nodes = {tuple(p) for p in np.asarray(mesh.nodes) + 0.0}
    for flip in ([1.0, -1.0, 1.0], [1.0, 1.0, -1.0]):
        assert {tuple(p) for p in np.asarray(mesh.nodes) * np.array(flip) + 0.0} == nodes


def _exact_volume(tau: float, n: int = 4001) -> float:
    """Return the volume [m^3] of the spheroid and the exposed NACA 0012 halves by quadrature.

    The exposed half wing between the body side y = sqrt(r(x)^2 - z^2) and the
    plane tip has the volume of the integral of (s - y) over the section.
    """
    semi = _RADIUS / tau
    # Substitution x = sin^2: smooth integrand at the rounded nose.
    angle = (np.arange(n) + 0.5) / n * 0.5 * math.pi
    xc = np.sin(angle) ** 2
    weight = 0.5 * math.pi / n * 2.0 * np.sin(angle) * np.cos(angle)
    zt = 0.6 * (0.2969 * np.sqrt(xc) - 0.1260 * xc - 0.3516 * xc**2 + 0.2843 * xc**3 - 0.1036 * xc**4)
    r2 = _RADIUS**2 * (1.0 - ((3.5 + xc - 4.0) / 4.0) ** 2)
    # Integral of sqrt(r^2 - z^2) dz from -zt to zt, exact in z.
    side = zt * np.sqrt(r2 - zt**2) + r2 * np.arcsin(zt / np.sqrt(r2))
    half_wing = float(np.sum(weight * (2.0 * zt * semi - side)))
    return 4.0 / 3.0 * math.pi * 4.0 * _RADIUS**2 + 2.0 * half_wing


@pytest.mark.parametrize("tau", [0.1, 0.3])
def test_enclosed_volume_converges_to_the_exact_volume(tau):
    """The enclosed volume is below the exact volume and its error falls at second order."""
    exact = _exact_volume(tau)
    errors = []
    for k in (2, 4):
        volume = _volume(_mesh(_wing(tau), k=k))
        errors.append(volume / exact - 1.0)
        # A regular polygon with n sides has sin(2 pi / n) / (2 pi / n) of the area of its circle;
        # the chords along the axis lose less than half of that again.
        angle = 2.0 * math.pi / _LEVELS[k]["n_circ"]
        assert 1.5 * (math.sin(angle) / angle - 1.0) < errors[-1] < 0.0
    assert 3.4 < errors[0] / errors[1] < 4.6


# --------------------------------------------------------------------------
# The junction: shared nodes, hole of the body, rings and grading
# --------------------------------------------------------------------------

@pytest.mark.parametrize("surface", [_wing(), _swept_wing()], ids=["rectangular", "swept"])
def test_root_section_nodes_are_body_nodes_on_the_body_surface(surface):
    """The wing and the body share the root section nodes, which lie on the exact body surface."""
    k = 3
    mesh = _mesh(surface, half=True, k=k)
    wing = set(np.unique(mesh.panels[mesh.component == 0]))
    body = set(np.unique(mesh.panels[mesh.component == 1]))
    shared = np.array(sorted(wing & body))
    assert shared.size == 2 * _LEVELS[k]["n_chord"]
    x, y, z = np.asarray(mesh.nodes)[shared].T
    radius = _RADIUS * np.sqrt(1.0 - ((x - 4.0) / 4.0) ** 2)
    np.testing.assert_allclose(np.hypot(y, z), radius, rtol=0.0, atol=1e-13)
    # Every edge of the root loop joins one wing panel and one body panel.
    owners, _ = _edges(mesh.panels)
    loop = [ps for key, ps in owners.items() if set(key) <= set(shared.tolist())
            and len({int(mesh.component[p]) for p in ps}) == 2]
    assert len(loop) == shared.size


def test_body_has_no_panel_inside_the_root_section():
    """No body panel centre lies inside the wing root section, at any level."""
    for k in _LEVELS:
        mesh = _mesh(_wing(0.1), k=k)
        body = np.asarray(mesh.component) == 1
        centre = np.asarray(mesh.nodes)[mesh.panels[body]].mean(axis=1)
        xc = centre[:, 0] - 3.5
        inside = (xc > 0.0) & (xc < 1.0)
        zt = np.zeros(len(xc))
        s = xc[inside]
        zt[inside] = 0.6 * (0.2969 * np.sqrt(s) - 0.1260 * s - 0.3516 * s**2 + 0.2843 * s**3 - 0.1036 * s**4)
        assert np.any(inside)
        assert np.all(np.abs(centre[inside, 2]) > zt[inside])


def _ring_x(mesh) -> np.ndarray:
    """Return the ring stations x [m] of the body of a mesh (nodes on the top meridian)."""
    ids = np.unique(mesh.panels[(mesh.component == 1) & (mesh.kind == "body")])
    p = np.asarray(mesh.nodes)[ids]
    top = (np.abs(p[:, 1]) < 1e-12) & (p[:, 2] > 0.0)
    return np.sort(p[top, 0])


@pytest.mark.parametrize("growth", [1.5, JUNCTION_RING_GROWTH, 3.0])
@pytest.mark.parametrize("k", sorted(_LEVELS))
def test_body_rings_are_at_the_root_chord_stations_and_graded_outside(k, growth):
    """The body has a ring at each root chord station, and the ring steps grow by at most *growth*."""
    mesh = _mesh(half=True, k=k, growth=growth)
    rings = _ring_x(mesh)
    n_chord = _LEVELS[k]["n_chord"]
    chord = 3.5 + 0.5 * (1.0 - np.cos(np.pi * np.arange(n_chord + 1) / n_chord))
    inside = rings[(rings > 3.5 - 1e-9) & (rings < 4.5 + 1e-9)]
    np.testing.assert_allclose(inside, chord, rtol=0.0, atol=1e-12)
    # The step grows by at most the ratio from the root chord to each end of the body, with no
    # ring nearer to the root chord than its end step, and it reaches the body stations.
    base = 8.0 * 0.5 * (1.0 - np.cos(np.pi * np.arange(8 * k + 1) / (8 * k)))
    for steps in (np.diff(rings[rings <= 3.5 + 1e-9])[::-1], np.diff(rings[rings >= 4.5 - 1e-9])):
        ratio = steps / np.append(chord[1] - chord[0], steps[:-1])
        assert 1.0 - 1e-6 <= ratio[0]
        assert np.all(ratio <= growth * (1.0 + 1e-6))
        assert np.max(steps) == pytest.approx(np.max(np.diff(base)[base[1:] < 3.5]), rel=0.35)


def test_mesh_far_from_the_wing_is_the_mesh_of_the_body_alone():
    """The body rings outside the graded zone are the rings of mesh_body with the same counts."""
    mesh = _mesh(half=True, k=4)
    alone = mesh_body(_body(), n_rings=32, n_circ=32, half=True)
    far = _ring_x(mesh)
    ref = np.sort(alone.nodes[(np.abs(alone.nodes[:, 1]) < 1e-12) & (alone.nodes[:, 2] > 1e-6), 0])
    for x in ref[(ref < 2.5) | (ref > 5.5)]:
        assert np.min(np.abs(far - x)) < 1e-12


def test_wing_keeps_the_geometry_of_the_input_surface():
    """The exposed wing nodes are the nodes of the input wing: the tip station is the same bit for bit."""
    surface = _swept_wing()
    k = 3
    mesh = _mesh(surface, half=True, k=k)
    alone = mesh_lifting_surface(surface, _coords(surface), n_chord=_LEVELS[k]["n_chord"], half=True,
                                 n_span=_LEVELS[k]["n_span"])
    n_station = _LEVELS[k]["n_span"]
    wing_nodes = np.unique(mesh.panels[mesh.component == 0])
    tip = wing_nodes[np.asarray(mesh.node_station)[wing_nodes] == n_station]
    tip_alone = np.flatnonzero(np.asarray(alone.node_station) == n_station)
    np.testing.assert_array_equal(np.asarray(mesh.nodes)[tip], np.asarray(alone.nodes)[tip_alone])
    # The planform kink at 40 % of the semi-span stays on a strip edge.
    y_kink = 0.4 * surface.semi_span
    assert np.min(np.abs(np.asarray(mesh.nodes)[wing_nodes, 1] - y_kink)) < 1e-12


# --------------------------------------------------------------------------
# Width of the root strip against the body panel beside it
# --------------------------------------------------------------------------

def _highly_swept_wing(tau: float = 0.1, x_le: float = 2.5, sweep_deg: float = 45.0, **changes) -> LiftingSurface:
    """Return a tapered mid wing with a leading-edge sweep [deg] whose automatic spacing alone clusters at the root."""
    semi = _RADIUS / tau
    return _wing(tau, position=np.array([x_le, 0.0, 0.0]), sections=[
        WingSection(y_frac=0.0, chord=1.3, x_le=0.0, shape="0012"),
        WingSection(y_frac=1.0, chord=0.5, x_le=semi * math.tan(math.radians(sweep_deg)), shape="0012"),
    ], **changes)


def _edge_stations(mesh) -> np.ndarray:
    """Return the trailing-edge stations y [m] of the right half wing, from the body side to the tip."""
    ids = np.unique(np.asarray(mesh.wake_edges)[:, 2:])
    y = np.asarray(mesh.nodes)[ids, 1]
    return np.sort(y[y > 0.0])


def _panel_beside_the_root(mesh, n_circ: int) -> float:
    """Return the largest width [m] of a body panel around the body at the root chord."""
    root = np.unique(mesh.panels[mesh.component == 0])
    shared = np.intersect1d(root, np.unique(mesh.panels[mesh.component == 1]))
    return 2.0 * math.pi * float(np.max(np.asarray(mesh.nodes)[shared, 1])) / n_circ


def test_automatic_spacing_limits_the_root_strip_of_a_swept_wing_against_the_body_panels():
    """The root strip never gets much narrower than the body panel beside it, at any strip or panel count.

    The automatic spacing of a swept wing alone clusters at the root. The
    exposed wing keeps it while the root strip is at least the limit times
    the body panel, and has the half-cosine stations below that.
    """
    surface = _highly_swept_wing()
    kept = 0
    for n_span, n_circ in ((8, 16), (16, 16), (16, 32), (16, 64), (24, 32), (40, 32), (80, 32), (80, 64)):
        counts = dict(half=True, n_chord=4, n_rings=16, n_span=n_span, n_circ=n_circ)
        clustered = _edge_stations(_mesh(surface, spacing="cosine", **counts))
        wide = _edge_stations(_mesh(surface, spacing="half-cosine", **counts))
        mesh = _mesh(surface, **counts)
        used = _edge_stations(mesh)
        panel = _panel_beside_the_root(mesh, n_circ)
        keep = (clustered[1] - clustered[0]) / panel >= JUNCTION_ROOT_STRIP_LIMIT
        kept += keep
        np.testing.assert_array_equal(used, clustered if keep else wide)
        assert (used[1] - used[0]) / panel > JUNCTION_ROOT_STRIP_LIMIT * 0.98
    assert 0 < kept < 8


def test_root_strip_limit_does_not_change_a_straight_wing_or_a_given_spacing():
    """The rule acts on the automatic spacing only: a straight wing and a wing with its own spacing keep their strips."""
    counts = dict(half=True, n_chord=4, n_rings=16, n_circ=16, n_span=60)
    np.testing.assert_array_equal(np.asarray(_mesh(_wing(0.2), **counts).nodes),
                                  np.asarray(_mesh(_wing(0.2), spacing="half-cosine", **counts).nodes))
    own = _edge_stations(_mesh(_highly_swept_wing(spacing="cosine"), **counts))
    given = _edge_stations(_mesh(_highly_swept_wing(), spacing="cosine", **counts))
    np.testing.assert_array_equal(own, given)
    # The cosine rule of the exposed span, written out: a root strip of about 3 mm beside a panel of 196 mm.
    side = own[0]
    cosine = side + (5.0 - side) * 0.5 * (1.0 - np.cos(np.pi * np.arange(61) / 60))
    np.testing.assert_allclose(own, cosine, atol=2e-3)
    assert own[1] - own[0] < 0.02 * _panel_beside_the_root(_mesh(_highly_swept_wing(), **counts), 16)


@pytest.mark.parametrize("surface", [_wing(0.1), _wing(0.3), _swept_wing()], ids=["tau01", "tau03", "swept"])
def test_panel_metadata(surface):
    """Check components, kinds, strips and wake edges of the wing and of the body panels."""
    k = 2
    mesh = _mesh(surface, k=k)
    n_span, n_chord = _LEVELS[k]["n_span"], _LEVELS[k]["n_chord"]
    wing, body = mesh.component == 0, mesh.component == 1
    assert np.all(wing | body)
    assert set(np.unique(mesh.kind[wing])) == {"surface", "tip"}
    assert set(np.unique(mesh.kind[body])) == {"body", "base"}
    assert np.all(mesh.strip[body] == -1) and np.all(mesh.side[body] == 0)
    skin = wing & (mesh.kind == "surface")
    np.testing.assert_array_equal(np.unique(mesh.strip[skin]), np.arange(2 * n_span))
    assert np.count_nonzero(skin) == 4 * n_chord * n_span
    assert mesh.wake_edges.shape == (2 * n_span, 4)
    assert np.all(wing[mesh.wake_edges[:, :2]])
    np.testing.assert_array_equal(mesh.chord_index[mesh.wake_edges[:, 0]], n_chord - 1)


# --------------------------------------------------------------------------
# The jump line behind the trailing edge
# --------------------------------------------------------------------------

@pytest.mark.parametrize("half", [True, False])
@pytest.mark.parametrize("surface", [_wing(), _swept_wing()], ids=["rectangular", "swept"])
def test_jump_line_runs_from_the_trailing_edge_to_the_axis(surface, half):
    """The cut edges form one body edge line per side, from the root trailing edge to the tail centre."""
    mesh = _mesh(surface, half=half)
    cut = np.asarray(mesh.cut_edges)
    assert cut.ndim == 2 and cut.shape[1] == 2
    owners, _ = _edges(mesh.panels)
    for a, b in cut:
        ps = owners[(min(a, b), max(a, b))]
        assert len(ps) == 2
        assert all(mesh.component[p] == 1 for p in ps)
        # One panel above and one below the line.
        z = [np.mean(np.asarray(mesh.nodes)[_loop(mesh.panels[p]), 2]) for p in ps]
        assert min(z) < 0.0 < max(z)
    after = {int(a): int(b) for a, b in cut}
    assert len(after) == len(cut)
    starts = sorted(set(cut[:, 0].tolist()) - set(cut[:, 1].tolist()))
    root_te = [int(n) for n in mesh.wake_edges[:, 2:].ravel() if int(n) in after]
    assert sorted(root_te) == starts and len(starts) == (1 if half else 2)
    for start in starts:
        line = [start]
        while line[-1] in after:
            line.append(after[line[-1]])
        p = np.asarray(mesh.nodes)[line]
        assert np.all(np.diff(p[:, 0]) >= 0.0)
        np.testing.assert_array_equal(p[1:, 2], 0.0)
        # The wing mesher puts the closed trailing edge of a cambered section within 1e-5 chord of the chord line.
        assert abs(p[0, 2]) < 1e-5 * 1.6
        assert p[-1, 1] == 0.0 and p[-2, 1] != 0.0
        assert p[-1, 0] == p[-2, 0] == np.max(np.asarray(mesh.nodes)[:, 0])
        np.testing.assert_allclose(np.hypot(p[:-1, 1], p[:-1, 2]),
                                   _RADIUS * np.sqrt(1.0 - ((p[:-1, 0] - 4.0) / 4.0) ** 2), atol=1e-13)


def test_full_mesh_reconstruction_mirrors_the_jump_line():
    """reconstruct_full_mesh mirrors the cut edges and keeps the root trailing-edge station of the wing."""
    half = _mesh(half=True, k=3)
    for build in (reconstruct_full_mesh, _reconstruct_full_mesh_reference):
        full = build(half)
        assert len(full.cut_edges) == 2 * len(half.cut_edges)
        n = len(half.cut_edges)
        right, left = np.asarray(full.nodes)[full.cut_edges[:n]], np.asarray(full.nodes)[full.cut_edges[n:]]
        np.testing.assert_array_equal(left, right * np.array([1.0, -1.0, 1.0]))
        # The junction nodes keep the wing station, not a body ring number.
        root = np.asarray(full.node_station)[full.wake_edges[:, 2:]]
        assert root.min() == 0 and root.max() == 2 * _LEVELS[3]["n_span"]
        assert np.asarray(full.node_station)[full.cut_edges[0, 0]] == _LEVELS[3]["n_span"]
    np.testing.assert_array_equal(np.asarray(_mesh(k=3).cut_edges), np.asarray(reconstruct_full_mesh(half).cut_edges))


def test_meshes_without_a_junction_have_no_cut_edges():
    """A wing alone and a body alone carry no cut edges, and a merge offsets the cut edges of a junction."""
    wing = mesh_lifting_surface(_wing(), _coords(_wing()), n_chord=4, n_span=3)
    body = mesh_body(_body(), n_rings=8, n_circ=16)
    assert wing.cut_edges is None and body.cut_edges is None
    assert reconstruct_full_mesh(mesh_body(_body(), n_rings=8, n_circ=16, half=True)).cut_edges is None
    assert combine_panel_meshes([wing, body]).cut_edges is None
    junction = _mesh()
    far = mesh_body(_body(name="Pod", position=np.array([0.0, 0.0, 9.0])), n_rings=8, n_circ=16)
    both = combine_panel_meshes([far, junction])
    np.testing.assert_array_equal(both.cut_edges, np.asarray(junction.cut_edges) + len(far.nodes))


# --------------------------------------------------------------------------
# The envelope
# --------------------------------------------------------------------------

def _aircraft(surfaces=None, bodies=None) -> Aircraft:
    """Return an aircraft with one wing and one body by default."""
    return Aircraft(name="A", surfaces=[_wing()] if surfaces is None else surfaces,
                    bodies=[_body()] if bodies is None else bodies)


def test_check_junction_accepts_the_envelope_and_a_clear_body():
    """The check returns the pair for a mid wing through a body, and None for a clear body."""
    for surface in (_wing(0.1), _wing(0.3), _swept_wing()):
        assert check_junction(_aircraft([surface])) == (0, 0)
    assert check_junction(_aircraft([_wing(position=np.array([3.5, 0.0, 2.0]))])) is None
    assert check_junction(Aircraft(name="A", surfaces=[], bodies=[_body()])) is None
    assert check_junction(Aircraft(name="A", surfaces=[_wing()])) is None
    # The envelope does not depend on the place of the aircraft.
    moved = _aircraft([_wing(position=np.array([13.5, 0.0, 2.0]))], [_body(position=np.array([10.0, 0.0, 2.0]))])
    assert check_junction(moved) == (0, 0)


def _twisted(twist_root: float, twist_tip: float) -> LiftingSurface:
    """Return the test wing with root and tip twist [rad]."""
    return _wing(sections=[WingSection(y_frac=0.0, chord=1.0, twist=twist_root, shape="0012"),
                           WingSection(y_frac=1.0, chord=1.0, twist=twist_tip, shape="0012")])


def _bulge_body() -> SlenderBody:
    """Return a slender body that is three times wider from x = 3.5 m to 5.5 m than ahead of it."""
    width = [0.0, 0.4, 1.2, 1.2, 0.0]
    return _body(profile="linear", x=[0.0, 3.0, 3.5, 5.5, 8.0], width=width, height=width)


def _wing_beside_a_bulge(sweep_deg: float) -> LiftingSurface:
    """Return a tapered wing ahead of the bulge of :func:`_bulge_body` with its leading-edge sweep [deg]."""
    x_tip = 3.0 * math.tan(math.radians(sweep_deg))
    return _wing(semi_span=3.0, position=np.array([1.9, 0.0, 0.0]), sections=[
        WingSection(y_frac=0.0, chord=1.0, x_le=0.0, shape="0010"),
        WingSection(y_frac=1.0, chord=0.6, x_le=x_tip, shape="0010"),
    ])


_OUTSIDE = {
    "elliptic": (None, [_body(profile="linear", height=[0.0, 0.8, 0.0])], "circular"),
    "blunt_tail": (None, [_body(profile="linear", width=[0.0, 1.0, 0.4], height=[0.0, 1.0, 0.4])], "blunt"),
    "blunt_nose": (None, [_body(profile="linear", width=[0.4, 1.0, 0.0], height=[0.4, 1.0, 0.0])], "blunt"),
    "bent_axis": (None, [_body(profile="linear", centerline_z=[0.0, 0.1, 0.0])], "straight"),
    "pitched": (None, [_body(pitch=0.02)], "parallel"),
    "yawed": (None, [_body(yaw=0.02)], "parallel"),
    "body_off_plane": (None, [_body(position=np.array([0.0, 0.1, 0.0]))], "y = 0"),
    "high_wing": ([_wing(position=np.array([3.5, 0.0, 0.2]))], None, "mid wing"),
    "root_twist": ([_twisted(0.03, 0.03)], None, "root twist"),
    "linear_washout": ([_twisted(0.0, -0.05)], None, "root twist"),
    "incidence": ([_wing(incidence=0.02)], None, "root twist"),
    "dihedral": ([_wing(dihedral=0.05)], None, "root dihedral"),
    "two_surfaces": ([_wing(), _wing(name="Tail", semi_span=1.0, position=np.array([7.0, 0.0, 2.0]))], None,
                     "one lifting surface"),
    "two_bodies": (None, [_body(), _body(name="Pod", position=np.array([0.0, 0.0, 5.0]))], "one body"),
    "one_sided": ([_wing(is_symmetric=False)], None, "symmetric"),
    "flap": ([_wing(controls=[ControlSurface(name="flap", eta_start=0.5, eta_end=0.9, deflection=0.1)])], None,
             "deflected control"),
    "ahead_of_the_nose": ([_wing(position=np.array([-0.4, 0.0, 0.0]))], None, "root chord"),
    "at_the_nose": ([_wing(position=np.array([0.0, 0.0, 0.0]))], None, "root chord"),
    "behind_the_tail": ([_wing(position=np.array([7.4, 0.0, 0.0]))], None, "root chord"),
    "thick_root": ([_wing(sections=[WingSection(y_frac=0.0, chord=3.0, shape="0021"),
                                    WingSection(y_frac=1.0, chord=3.0, shape="0021")],
                          position=np.array([2.5, 0.0, 0.0]))], None, "height of the root section"),
    "short_wing": ([_wing(semi_span=0.4)], None, "outside the body"),
    "second_entry": ([_wing_beside_a_bulge(60.0)], [_bulge_body()], "enter the body again.*span fraction 0\\.08"),
}


@pytest.mark.parametrize("case", sorted(_OUTSIDE))
def test_a_junction_outside_the_envelope_is_refused_with_its_reason(case):
    """Each case outside the envelope is refused with both names and its own reason."""
    surfaces, bodies, reason = _OUTSIDE[case]
    ac = _aircraft(surfaces, bodies)
    with pytest.raises(InputError, match=reason) as exc:
        check_junction(ac)
    message = str(exc.value)
    assert "junction" in message and "Fuselage" in message and "Wing" in message
    # Callers of the former refusal catch ValidityError.
    assert isinstance(exc.value, ValidityError)


def test_wing_may_leave_the_body_only_once():
    """A swept wing that enters a bulge outboard of its root is refused by the mesher too, and one that clears it is not.

    The exact test: every node of the exposed wing of the accepted mesh is
    on the body surface or outside it.
    """
    body = _bulge_body()
    with pytest.raises(InputError, match="enter the body again"):
        _mesh(_wing_beside_a_bulge(60.0), body, half=True, k=3)
    clear = _wing_beside_a_bulge(50.0)
    assert check_junction(_aircraft([clear], [body])) == (0, 0)
    mesh = _mesh(clear, body, half=True, k=4)
    x, y, z = np.asarray(mesh.nodes)[np.unique(mesh.panels[mesh.component == 0])].T
    assert np.min(np.hypot(y, z) - 0.5 * np.interp(x, body.x, body.width)) > -1e-12


def test_washout_that_starts_outboard_of_the_junction_is_accepted():
    """A twist that starts at a section outboard of the body side is inside the envelope."""
    surface = _wing(sections=[
        WingSection(y_frac=0.0, chord=1.0, shape="0012"),
        WingSection(y_frac=0.3, chord=1.0, shape="0012"),
        WingSection(y_frac=1.0, chord=1.0, twist=-0.05, shape="0012"),
    ])
    assert check_junction(_aircraft([surface])) == (0, 0)
    assert check_mesh(_mesh(surface))["valid_panels"]


def test_mesher_refuses_bad_counts():
    """The mesher needs a panel count around the body that is a multiple of four, and valid counts."""
    with pytest.raises(InputError, match="multiple of 4"):
        _mesh(n_circ=18)
    with pytest.raises(InputError, match="n_chord"):
        _mesh(n_chord=1)
    with pytest.raises(ValueError, match="growth"):
        _mesh(growth=1.0)
    with pytest.raises(InputError, match="mid wing"):
        _mesh(_wing(position=np.array([3.5, 0.0, 0.2])))


def test_linear_body_of_revolution_with_a_station_inside_the_root_chord():
    """A cone-cylinder-cone body gives a closed mesh; its corner inside the root chord is cut by one chord step."""
    body = _body(profile="linear", x=[0.0, 2.0, 4.1, 8.0], width=[0.0, 1.0, 1.0, 0.0], height=[0.0, 1.0, 1.0, 0.0])
    mesh = _mesh(body=body, k=4)
    info = check_mesh(mesh)
    assert info["watertight"] and info["orientation_consistent"] and info["valid_panels"]
    assert check_junction(_aircraft(None, [body])) == (0, 0)
    # The rings of the body stations outside the root chord are kept.
    assert np.min(np.abs(_ring_x(mesh) - 2.0)) < 1e-12


def test_mesh_dataclass_replace_keeps_the_cut_edges():
    """dataclasses.replace of a junction mesh keeps the jump line."""
    mesh = _mesh(half=True)
    moved = dataclasses.replace(mesh, nodes=np.array(mesh.nodes) + 1.0)
    np.testing.assert_array_equal(moved.cut_edges, mesh.cut_edges)
