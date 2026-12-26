# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Joints of strip edges with different chords (vortex lattice).

Two surfaces can share only a part of a chordwise line, for example a wing
tip and a winglet with a shorter root chord. Let ``mu_k(x)`` [m^2/s] be the
potential jump of sheet ``k`` at this line. It is the circulation of the
strip of this sheet ahead of the station ``x`` [m]. The vorticity has no
source, so at each station the sheets and the wakes that touch the line obey

    sum_k s_k mu_k(x) = 0,

with ``s_k = +1`` or ``-1`` for a sheet on the right or on the left of the
line (H. Helmholtz; J. Katz and A. Plotkin, Low-Speed Aerodynamics, 2nd ed.,
2001, chapters 2 and 12). A longer edge then has three parts:

* ahead of the first other surface it is a free edge: ``mu = 0`` at the edge,
  and the side-edge suction acts on it;
* on the common part the circulation of each strip continues in the other
  sheets;
* behind the trailing edge of a shorter surface its wake is on the edge. The
  jump of the wake is constant, so this part is not a free edge.

The lattice has this condition when three rules hold. All legs at the joint
are on one line with one core. The wake leg of a shorter edge runs along the
line up to the last trailing edge of the joint and leaves the surface there.
The forces on the legs ahead of the first other surface use the rule of the
own surface, and all other forces use the rule of the joint.

The rows of the surfaces do not match. The sum of the circulations at the
line is then a sawtooth of at most the circulation of one row. This is an
error of the mesh and it goes to zero with more rows.

Three or more different chord grids at one joint need one more rule, see
:func:`follow_outer_strips`. The derivation and the checks are in "Joints of
surfaces with different chords" in docs/theory/vortex_lattice.md. We found no
published statement of these rules for a lattice.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

import numpy as np

#: Difference of two chord lines at a joint that is round-off, over the chord
#: [-]. The loads of a joint of equal chords keep their bits.
_SAME_CHORD_REL = 1e-9

#: Difference of two chord lines at a joint, over the shortest chord there [-],
#: at which the rules of this module act in full. Below it they fade in with a
#: smooth step (:func:`smooth_step`), so that the loads and their derivatives
#: are continuous at equal chords and at trailing edges on one point. The value
#: is far above the steps of finite differences. It is a code setting with no
#: published source.
CHORD_FADE = 0.02

#: Largest distance of the control point from the joint line, over the strip
#: width [-], at a joint of three or more chord grids. See
#: :func:`follow_outer_strips`. It is a mesh setting with no published source.
FOLLOW_FRACTION = 0.9
#: Reach of this rule from the joint, over the longest row at the joint [-].
FOLLOW_REACH_ROWS = 0.25


def smooth_step(t: Any, xp: Any = np) -> Any:
    """Return the smooth step ``3 t^2 - 2 t^3`` of *t* between 0 and 1 [-]. *xp* is ``numpy`` or ``torch``."""
    t = xp.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def common_start(xp: Any, ahead: Any, shortest: Any) -> Any:
    """Return the start of the common part from the stations *ahead* of the leading edges of the other surfaces [m].

    This is the smallest station. A minimum has a kink where two leading
    edges are at one station. So a leading edge less than ``CHORD_FADE`` of
    the *shortest* chord [m] behind the first one still has a weight in a
    mean, which fades with this distance (as the trailing edges in
    :func:`wake_runs`). *ahead* has the shape (n,), *xp* is ``numpy`` or
    ``torch``.
    """
    weight = 1.0 - smooth_step((ahead - xp.amin(ahead, 0)) / (CHORD_FADE * shortest), xp)
    return (weight * ahead).sum(0) / weight.sum(0)


def common_part(le: np.ndarray, te: np.ndarray, other_le: np.ndarray, other_te: np.ndarray) -> tuple[Any, Any]:
    """Return the common part of two strip edges and the distance of their lines there.

    Parameters
    ----------
    le, te : numpy.ndarray
        Leading-edge and trailing-edge points of the first edge [m], shape (..., 3).
    other_le, other_te : numpy.ndarray
        The same for the second edge [m], shape (..., 3).

    Returns
    -------
    part : numpy.ndarray
        Length of the common part over the shorter chord [-], shape (...).
        Zero without a common part, and for edges with opposite directions.
    gap : numpy.ndarray
        Largest distance of the two lines over the common part [m], shape (...).
    """
    line, other = np.asarray(te - le, dtype=float), np.asarray(other_te - other_le, dtype=float)
    length, other_length = np.linalg.norm(line, axis=-1), np.linalg.norm(other, axis=-1)
    u = line / np.maximum(length, 1e-300)[..., None]
    v = other / np.maximum(other_length, 1e-300)[..., None]

    def distance(p: np.ndarray, origin: np.ndarray, unit: np.ndarray) -> np.ndarray:
        d = p - origin
        return np.linalg.norm(d - np.sum(d * unit, axis=-1)[..., None] * unit, axis=-1)

    first, last = np.sum((other_le - le) * u, axis=-1), np.sum((other_te - le) * u, axis=-1)
    # Each end of the common part is an end of one of the two edges.
    ahead = np.where(first >= 0.0, distance(other_le, le, u), distance(le, other_le, v))
    behind = np.where(last <= length, distance(other_te, le, u), distance(te, other_le, v))
    common = np.minimum(length, last) - np.maximum(0.0, first)
    shorter = np.minimum(length, other_length)
    part = np.where((last > first) & (shorter > 0.0), np.maximum(common, 0.0) / np.maximum(shorter, 1e-300), 0.0)
    return part, np.maximum(ahead, behind)


@dataclass(slots=True)
class UnevenEdges:
    """Strip edges at the joints of surfaces with different chord lines.

    Attributes
    ----------
    strip, side : numpy.ndarray
        The strip and its edge, 0 left and 1 right, shape (m,) int.
    joint : numpy.ndarray
        Joint number of each edge (``VortexLattice.strip_joint``), shape (m,) int.
    begin : numpy.ndarray
        Length of the edge ahead of all other surfaces of the joint [m],
        shape (m,) (:func:`common_start`). Zero when another surface starts at
        or ahead of its leading edge.
    aft : numpy.ndarray
        Distance from its trailing edge to the last trailing edge of the
        joint along its line [m], shape (m,).
    fade : numpy.ndarray
        Smooth step of the largest difference of the chord lines at the joint
        [-], shape (m,): 1 above ``CHORD_FADE``.
    """

    strip: np.ndarray
    side: np.ndarray
    joint: np.ndarray
    begin: np.ndarray
    aft: np.ndarray
    fade: np.ndarray

    def joints(self) -> list[np.ndarray]:
        """Return the strip and the side of the edges of each joint, shape (n_edges, 2) int each."""
        edges = np.stack([self.strip, self.side], axis=1)
        return [edges[self.joint == number] for number in np.unique(self.joint)]


def strip_chord_ends(surfaces: list, n_strips: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the leading-edge and trailing-edge points of the strip edges, without camber and flap turns [m].

    Both arrays have the shape (n_strips, 2, 3): left edge, then right edge.
    """
    le, te = np.zeros((n_strips, 2, 3)), np.zeros((n_strips, 2, 3))
    for surface in surfaces:
        ends = (surface.edge_le if surface.edge_le_chord is None else surface.edge_le_chord,
                surface.edge_te if surface.edge_te_chord is None else surface.edge_te_chord)
        for out, points in zip((le, te), ends):
            out[surface.strips] = np.stack([points[:-1], points[1:]], axis=1)
    return le, te


def find_uneven_edges(strip_joint: np.ndarray, strip_surface: np.ndarray, le: np.ndarray, te: np.ndarray,
                      core_group: np.ndarray | None = None) -> UnevenEdges | None:
    """Return the strip edges at the joints where the chord lines of the surfaces differ, or None.

    Parameters
    ----------
    strip_joint : numpy.ndarray
        Joint number at each strip edge, -1 without a joint, shape (n_strips, 2) int.
    strip_surface : numpy.ndarray
        Surface of each strip, shape (n_strips,) int.
    le, te : numpy.ndarray
        Points of :func:`strip_chord_ends` [m], shape (n_strips, 2, 3).
    core_group : numpy.ndarray or None
        Core group of each strip, shape (n_strips,) int. Surfaces in different
        groups are not one vortex sheet, so their edges do not count.

    Returns
    -------
    UnevenEdges or None
        All edges of these joints. None when all surfaces have equal chords
        at their joints.
    """
    if strip_joint.max(initial=-1) < 0:
        return None
    rows = []
    for number in np.unique(strip_joint[strip_joint >= 0]):
        at = np.argwhere(strip_joint == number)
        s, k = at[:, 0], at[:, 1]
        if core_group is not None and np.any(core_group[s] != core_group[s[0]]):
            continue
        surface = strip_surface[s]
        line = te[s, k] - le[s, k]
        length = np.linalg.norm(line, axis=1)
        unit = line / np.maximum(length, 1e-300)[:, None]
        # Stations of the ends of edge j on the line of edge i [m].
        ahead = np.einsum("ijx,ix->ij", le[s, k][None] - le[s, k][:, None], unit)
        behind = np.einsum("ijx,ix->ij", te[s, k][None] - te[s, k][:, None], unit)
        limit = _SAME_CHORD_REL * float(length.max())
        apart = max(np.abs(ahead).max(), np.abs(behind).max())
        if apart <= limit:
            continue
        fade = float(smooth_step(apart / (CHORD_FADE * float(length.min()))))
        for i in range(len(s)):
            others = np.flatnonzero(surface != surface[i])
            if not others.size:
                continue
            begin = float(common_start(np, ahead[i, others], length.min()))
            aft = float(behind[i].max())
            rows.append((s[i], k[i], number, max(begin, 0.0), aft if aft > limit else 0.0, fade))
    if not rows:
        return None
    q = list(zip(*rows))
    return UnevenEdges(*(np.array(v, dtype=np.int64) for v in q[:3]), *(np.array(v, dtype=float) for v in q[3:]))


def uneven_edges(lattice: Any) -> UnevenEdges | None:
    """Return the :class:`UnevenEdges` of a built lattice, or None."""
    cache = lattice.geom_cache
    if lattice.strip_joint.max(initial=-1) < 0:
        # Such a lattice keeps its cache unchanged.
        return None
    if "uneven_edges" not in cache:
        cache["uneven_edges"] = find_uneven_edges(
            turned_joints(lattice.strip_joint, cache.get("flap_field")), np.asarray(lattice.strip_surface),
            *strip_chord_ends(lattice.surfaces, lattice.n_strips), lattice.strip_core_group)
    return cache["uneven_edges"]


def wake_runs(xp: Any, joints: list, le: Any, te: Any) -> Any:
    """Return the part of the wake legs along the joint lines, from the trailing edge [m], shape (n_strips, 2, 3).

    The wake leg of a shorter edge first runs along its own chord line up to
    the last trailing edge of the joint. All wake legs of a joint leave its
    line at one point, so that their large circulations cancel there. The last
    trailing edge is a maximum, and it has a kink where two trailing edges
    are on one point. So trailing edges less than ``CHORD_FADE`` of the
    shortest chord ahead of the last one still have a weight in a mean, which
    fades with their distance. The loads and their derivatives are thus
    continuous there. All other vectors are zero.

    Parameters
    ----------
    xp : module
        ``numpy`` or ``torch``, the module of the points.
    joints : list
        Strip and side of the edges of each joint (:meth:`UnevenEdges.joints`).
    le, te : array
        Points of :func:`strip_chord_ends` [m], shape (n_strips, 2, 3).
    """
    out = xp.zeros_like(te)
    for joint in joints:
        s, k = (xp.asarray(q) for q in np.asarray(joint, dtype=np.int64).T)
        line = te[s, k] - le[s, k]
        length = (line * line).sum(-1)**0.5
        unit = line / length[:, None]
        # Distances from each trailing edge to the others along its own line [m].
        behind = ((te[s, k][None] - te[s, k][:, None]) * unit[:, None]).sum(-1)
        early = (xp.amax(behind, 1)[:, None] - behind) / (CHORD_FADE * xp.amin(length, 0))
        weight = 1.0 - smooth_step(early, xp)
        run = (weight * behind).sum(1) / weight.sum(1)
        if xp is np:
            out[s, k] = run[:, None] * unit
        else:
            out = out.index_put((s, k), run[:, None] * unit)
    return out


def free_leg_rows(begin: float, x: np.ndarray, end: float) -> list[tuple[int, int]]:
    """Return the rows with a leg ahead of all other surfaces of a joint, and the row of the leg node of each one.

    A leg gets one node, so that its force has one point on the free part and
    one point behind it. The velocity of the own bound vortices at a point of
    the edge has the error ``(gamma / 4) cot(pi u)`` of the discrete sum, with
    ``u`` the position between two bound points [-]. It is zero in the middle.
    So the node is a bound point of the own strip an odd number of rows
    behind, the one that is nearest to the start of the common part. The
    middle of the forward segment is then in the middle between two bound
    points.

    Parameters
    ----------
    begin : float
        Length of the free part from the leading edge [m].
    x : numpy.ndarray
        Stations of the bound points on the edge [m], in increasing order.
    end : float
        Station of the start of the wake leg [m].

    Returns
    -------
    list of tuple
        ``(row, node row)`` for each bound point ahead of *begin*. The node
        row is ``len(x)`` when the node is the start of the wake leg.
    """
    n = len(x)
    out = []
    for row in np.flatnonzero(x < begin - _SAME_CHORD_REL * end):
        behind = np.arange(row + 1, n, 2)
        out.append((int(row), int(behind[np.argmin(np.abs(x[behind] - begin))]) if behind.size else n))
    return out


@dataclass(slots=True)
class FreeLegs:
    """Legs of one strip edge that start ahead of all other surfaces of a joint of different chords.

    Attributes
    ----------
    edge : int
        Entry of :class:`UnevenEdges`.
    rows : numpy.ndarray
        Rows of ``leg_segments`` with a force on the free part, shape (m,) int.
    joint_rows : numpy.ndarray
        Other rows with a part of their length on the common part, shape (n,) int.
    nodes : list of tuple or None
        Result of :func:`free_leg_rows`. None for a leg chain.
    split : int
        On a leg chain the row whose segment holds the start of the common
        part, else -1.
    """

    edge: int
    rows: np.ndarray
    joint_rows: np.ndarray
    nodes: list[tuple[int, int]] | None
    split: int


def free_joint_legs(lattice: Any, edges: UnevenEdges) -> list[FreeLegs]:
    """Return the legs of a lattice with leg nodes on the free parts of *edges*."""
    if lattice.a_kink is None:
        return []
    n_p, n_c = lattice.n_panels, lattice.n_chord
    out = []
    for i in np.flatnonzero(edges.begin > 0.0):
        legs = FreeLegs(int(i), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), None, -1)
        begin, x, end, _ = free_leg_stations(np, lattice, edges, legs)
        found = free_leg_rows(begin, x, end)
        if not found:
            continue
        panels = int(edges.strip[i]) * n_c + np.arange(n_c)
        ahead = int(edges.side[i]) * n_p + panels
        if lattice.leg_next is None or not lattice.leg_next[panels].any():
            legs.nodes = found
            legs.rows = ahead[[row for row, _ in found]]
            legs.joint_rows = legs.rows + 2 * n_p
        else:
            # Both parts of the chain segments ahead of the common part, and the segment with its start.
            legs.split = len(found) - 1
            legs.rows = np.r_[ahead[:legs.split + 1], ahead[:legs.split] + 2 * n_p]
            legs.joint_rows = ahead[[legs.split]] + 2 * n_p
        out.append(legs)
    return out


def free_leg_stations(xp: Any, lattice: Any, edges: UnevenEdges, legs: FreeLegs) -> tuple:
    """Return the arguments of :func:`free_leg_scales` from the points of a lattice [m]."""
    i, n_c = legs.edge, lattice.n_chord
    strip, side = int(edges.strip[i]), int(edges.side[i])
    panels = slice(strip * n_c, (strip + 1) * n_c)
    le = strip_chord_ends(lattice.surfaces, lattice.n_strips)[0][strip, side]
    x, end = edge_stations(le, (lattice.a, lattice.b)[side][panels], (lattice.a_te, lattice.b_te)[side][panels.start])
    node = (lattice.a_kink, lattice.b_kink)[side][panels][max(legs.split, 0)]
    first = xp.linalg.norm(node - (lattice.a, lattice.b)[side][panels][max(legs.split, 0)])
    return float(edges.begin[i]), x, end, first


def free_leg_scales(legs: FreeLegs, begin: Any, x: Any, end: Any, first: Any, xp: Any = np) -> tuple[Any, Any]:
    """Return the scales of the leg forces ahead of and behind the start of the common part [-].

    A straight leg has two segments. The forward segment gives the force on
    the free part. Its scale makes its length equal to the free length of the
    leg. A segment that ends at the next bound point, behind the start of the
    common part, takes part only when its middle is ahead of this start. The
    scale of the aft segment does the same for the common part.

    On a leg chain (``VortexLattice.leg_next``) the segment between two bound
    points has the circulation of all rows ahead of it. The lengths of the
    segments have the same sum for each row as those of the straight legs.
    The first part of the segment with the start of the common part takes the
    rule of the own surface, and its second part the rule of the joint.

    The scales are continuous in the chords. The function works on numpy
    arrays and on torch tensors.

    Parameters
    ----------
    legs : FreeLegs
        The legs of one edge.
    begin, end : float or tensor
        Stations of the start of the common part and of the wake leg [m].
    x : array
        Stations of the bound points [m], shape (n_chord,).
    first : float or tensor
        Length of the first part of the segment *split* of a chain [m].
    xp : module
        ``numpy`` or ``torch``.

    Returns
    -------
    own, joint : array
        Scales on ``legs.rows`` and on ``legs.joint_rows``.
    """
    stations = np.append(x, end) if xp is np else xp.cat((x, xp.reshape(end, (1,))))

    def late(share: Any) -> Any:
        # The part of an interval that takes part: zero until its middle, then linear to its end.
        return xp.where(share < 0.5, 0.0 * share, xp.where(share < 1.0, 2.0 * share - 1.0, share))

    if legs.nodes is not None:
        start, node = (stations[[pair[k] for pair in legs.nodes]] for k in (0, 1))
        share = (begin - start) / (node - start)
        near = np.array([b == a + 1 for a, b in legs.nodes])
        own = xp.where(near if xp is np else xp.as_tensor(near, device=x.device), late(share), share)
        rest = end - node
        empty = rest <= _SAME_CHORD_REL * end
        return own, xp.where(empty, 0.0 * rest, (end - begin) / xp.where(empty, 0.0 * rest + 1.0, rest))
    split = legs.split
    length = stations[1:] - stations[:-1]
    part = (begin - stations[split]) / length[split]
    last = late(part)
    whole = [0.0 * part + 1.0] * split
    if split:
        # The free length that the split segment leaves out goes to the segment ahead of it.
        whole[-1] = whole[-1] + (part - last) * length[split] / length[split - 1]
    own = xp.stack([*whole, last * length[split] / first, *whole])
    return own, xp.stack([(1.0 - part) * length[split] / (length[split] - first)])


def place_free_nodes(edges: UnevenEdges, nodes: tuple, bound: tuple, starts: np.ndarray, le: np.ndarray,
                     chain: np.ndarray, n_chord: int) -> tuple:
    """Return the first nodes of the legs with those of :func:`free_leg_rows` on the free parts [m].

    Parameters
    ----------
    edges : UnevenEdges
        The edges at the joints.
    nodes : tuple
        Left and right nodes [m], shape (n_panels, 3) each, or None when no
        leg has a node.
    bound : tuple
        Left and right bound points [m], shape (n_panels, 3) each.
    starts : numpy.ndarray
        Points where the wake legs leave the strip edges [m], shape (n_strips, 2, 3).
    le : numpy.ndarray
        Leading-edge points of the strip edges [m], shape (n_strips, 2, 3).
    chain : numpy.ndarray
        True for the strips with a leg chain, shape (n_strips,). The chain has
        its own nodes.
    n_chord : int
        Chordwise panels per strip.

    Returns
    -------
    tuple
        The left and right nodes, or *nodes* itself when there is no leg on a
        free part.
    """
    out = nodes
    for strip, side, begin in zip(edges.strip, edges.side, edges.begin):
        if chain[strip]:
            continue
        rows = strip * n_chord + np.arange(n_chord)
        x, end = edge_stations(le[strip, side], bound[side][rows], starts[strip, side])
        found = free_leg_rows(float(begin), x, end)
        if found and out is nodes:
            straight = [np.repeat(starts[:, k], n_chord, axis=0) for k in (0, 1)]
            out = tuple(straight) if nodes[0] is None else tuple(points.copy() for points in nodes)
        for row, node in found:
            out[side][rows[row]] = starts[strip, side] if node == n_chord else bound[side][rows[node]]
    return out


def edge_stations(le: np.ndarray, bound: np.ndarray, start: np.ndarray) -> tuple[np.ndarray, float]:
    """Return the stations of the bound points and of the start of the wake leg on the line of a strip edge [m]."""
    line = start - le
    end = float(np.linalg.norm(line))
    return (bound - le) @ (line / max(end, 1e-300)), end


def turned_joints(strip_joint: np.ndarray, flap_field: dict | None) -> np.ndarray:
    """Return *strip_joint* without the joints whose edges turn with a control.

    A control continues across a joint only when the chords of the two
    surfaces match. At a joint of different chords it holds its edge.
    *flap_field* is the entry of this name in ``VortexLattice.geom_cache``.
    """
    if flap_field is None or not flap_field["coef"]:
        return strip_joint
    turns = np.any([values != 0.0 for values in flap_field["coef"].values()], axis=0)
    out = strip_joint.copy()
    out[np.isin(strip_joint, strip_joint[turns & (strip_joint >= 0)])] = -1
    return out


def follow_outer_strips(fraction: np.ndarray, strip_joint: np.ndarray, strip_surface: np.ndarray, le: np.ndarray,
                        te: np.ndarray, width: np.ndarray, n_chord: int) -> np.ndarray:
    """Return the span fractions of the control points with the rule for three or more chord grids at a joint [-].

    Take narrow strips at a joint, with the control point at the fraction
    ``f`` of the width from the joint line. The flow condition of the strip
    ``i`` is then ``D_i = -g sum_k D_k + (1 - g) D_next``, with ``D`` the
    circulation ahead of the control point with its sign at the joint, the
    sum over the other strips there and ``g = 1 - f``. With ``N`` narrow
    strips side by side the gain ``g`` rises to ``g N / (g N + f)``. The rows
    do not match, so each strip reads the others at another station. With two
    chord grids the system stays regular for each gain below 1. With three or
    more grids it can become singular when the gains are not small: for equal
    gains of three strips the limit is 1/2.

    The rows cannot resolve the flow closer to the joint than a part of their
    length. So here each strip in this range follows its outer neighbour: its
    control point moves away from the joint, up to ``FOLLOW_FRACTION`` of its
    width. The move fades with the distance and is zero at
    ``FOLLOW_REACH_ROWS`` of the longest row at the joint, so wide strips keep
    their control points. The surface that starts ahead of all others keeps
    its control points too. Its circulation goes to zero at its free part.
    One such surface does not make the system singular when the gains of the
    others are small. The rule is a Ventorum rule.

    Parameters
    ----------
    fraction : numpy.ndarray
        Span fraction of the control point from the left edge of each strip
        [-], shape (n_strips,).
    strip_joint, strip_surface, le, te : numpy.ndarray
        As for :func:`find_uneven_edges`.
    width : numpy.ndarray
        Strip widths [m], shape (n_strips,).
    n_chord : int
        Chordwise panels per strip.

    Returns
    -------
    numpy.ndarray
        New fractions [-], or *fraction* itself without such a joint.
    """
    edges = find_uneven_edges(strip_joint, strip_surface, le, te)
    if edges is None:
        return fraction
    out = fraction
    for joint in follow_joints(edges, strip_surface):
        for strips, side, shift in follow_shifts(np, joint, le, te, width, n_chord):
            move = shift > 0.0
            if np.any(move):
                out = fraction.copy() if out is fraction else out
                out[strips[move]] = 0.5 + shift[move] if side == 0 else 0.5 - shift[move]
    return out


def follow_joints(edges: UnevenEdges, strip_surface: np.ndarray) -> list[list[tuple]]:
    """Return the edges of each joint with three or more edges for :func:`follow_shifts`.

    An edge has its strip and side, the numbers of the edges of the other
    surfaces in this list, and the strips of its surface from the joint
    outwards.
    """
    out = []
    for number in np.unique(edges.joint):
        at = np.flatnonzero(edges.joint == number)
        if len(at) < 3:
            continue
        joint = []
        for i in at:
            strip, side = int(edges.strip[i]), int(edges.side[i])
            strips = np.flatnonzero(strip_surface == strip_surface[strip])
            strips = strips[strips >= strip] if side == 0 else strips[strips <= strip][::-1]
            others = np.flatnonzero(strip_surface[edges.strip[at]] != strip_surface[strip])
            joint.append((strip, side, others.tolist(), strips.copy()))
        out.append(joint)
    return out


def follow_shifts(xp: Any, joint: list[tuple], le: Any, te: Any, width: Any, n_chord: int) -> list[tuple]:
    """Return the moves of the control points of :func:`follow_outer_strips` at one joint, over the strip width.

    Parameters
    ----------
    xp : module
        ``numpy`` or ``torch``, the module of the arrays.
    joint : list of tuple
        One item of :func:`follow_joints`.
    le, te : array
        Points of :func:`strip_chord_ends` [m], shape (n_strips, 2, 3).
    width : array
        Strip widths [m], shape (n_strips,).
    n_chord : int
        Chordwise panels per strip.

    Returns
    -------
    list of tuple
        ``(strips, side, shift)`` for each edge that has the rule, with the
        moves away from the joint [-] from the middle of each strip.
    """
    ends = [(le[q[0], q[1]], te[q[0], q[1]]) for q in joint]
    chords = [((b - a) @ (b - a))**0.5 for a, b in ends]
    weight = _third_grid(xp, ends, chords, n_chord)
    if float(weight) == 0.0:
        return []
    longest = shortest = chords[0]
    for chord in chords[1:]:
        longest, shortest = xp.maximum(longest, chord), xp.minimum(shortest, chord)
    reach = FOLLOW_REACH_ROWS * longest / n_chord
    out = []
    for (_, side, others, strips), (a, b), chord in zip(joint, ends, chords):
        begin = common_start(xp, xp.stack([(ends[k][0] - a) @ (b - a) / chord for k in others]), shortest)
        # The first bound point is at 1/4 and the first control point at 3/4 of the first row.
        own = weight * (1.0 - smooth_step(2.0 * (begin * n_chord / chord - 0.25), xp))
        outer = xp.cumsum(width[strips], 0)
        out.append((strips, side, (FOLLOW_FRACTION - 0.5) * own * (1.0 - smooth_step((outer - 0.5 * width[strips]) / reach, xp))))
    return out


def _third_grid(xp: Any, ends: list[tuple], chords: list, n_chord: int) -> Any:
    """Return 1 when the edges at a joint have three chord grids, 0 with two grids, and a value between them [-].

    The distance of two grids is the largest distance of their ends over the
    longer row. Take the largest of the smallest distances in all sets of
    three edges. The value is 1 above a tenth of a row, so the loads are
    continuous when a third grid moves away from another one. *ends* are the
    end points of the edges [m] and *chords* their lengths [m].
    """
    unit = (ends[0][1] - ends[0][0]) / chords[0]
    stations = [((a - ends[0][0]) @ unit, (b - ends[0][0]) @ unit) for a, b in ends]
    apart = {}
    for i, j in itertools.combinations(range(len(ends)), 2):
        largest = xp.maximum(abs(stations[i][0] - stations[j][0]), abs(stations[i][1] - stations[j][1]))
        apart[i, j] = largest * n_chord / xp.maximum(chords[i], chords[j])
    best = 0.0 * chords[0]
    for i, j, k in itertools.combinations(range(len(ends)), 3):
        best = xp.maximum(best, xp.minimum(xp.minimum(apart[i, j], apart[i, k]), apart[j, k]))
    return smooth_step(best / 0.1, xp) if float(best) > _SAME_CHORD_REL else 0.0
