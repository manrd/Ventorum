# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Velocity on the chordwise legs at a joint of two surfaces (vortex lattice).

The same rule acts at a strip edge inside a surface where the chord grids of
the two strips cannot give the legs one set of nodes, for example where two
controls with other hinge fractions meet on a cambered wing (``leg_split``).

The strips of two surfaces that share an edge have their chordwise legs on
one line. Together these legs are one vortex, and its circulation is the
difference of the circulations of the strips. The force between two parts
of one vortex is internal: the exact line integrals of the two forces are
equal and opposite, so they do not change the load.

The lattice takes each force at one point per leg segment. The sum of the
internal forces is then zero only when the two edges coincide, or when the
legs on both sides have the same cores, the same force points and the same
chordwise distribution of the circulation. At a distance of one core radius
``rc`` [m] a leg with the circulation ``Gamma`` [m^2/s] induces about
``Gamma / (4 pi rc)`` [m/s], which is many times the flight speed on a usual
mesh. Therefore two legs that part by a fraction of a millimetre can have a
large false force on each of the two strips and a false total force. The
lattice puts the edges of a joint on one line
(:mod:`ventorum.geometry.joint_lines`). But the legs can still part where
the rows of the two strips do not match: at a flat joint of different chords,
and where two controls have different hinge lines.

Rule
----
A strip of another surface at the joint acts on a leg at the joint with its
velocity at the corresponding point of its own edge::

    W(x_r) = V + v(x_r) - sum_j Gamma_j [u_j(x_r) - u_j(x'_r)]

``x_r`` is the force point of the leg segment ``r`` [m] and ``v`` the
induced velocity of all vortices [m/s]. ``x'_r`` is the point on the leg line
of the other strip at the same fraction of the length of the line. At a joint
of different chords it is the point at the same distance from the end of the
lines, because both end at the last trailing edge of the joint
(:mod:`ventorum.geometry.chord_joints`), and then in the middle of its interval
between two bound points of the other strip: the rows do not match, and the
velocity next to a bound vortex is very large. For small differences of the
chords the first rule fades into the second one. The point can be ahead of the
first bound point of the other strip, on the straight extension of the line. ``u_j``
[1/m] is the velocity for unit circulation of the vortices of the horseshoe
``j`` of the other strip that touch the joint: its leg at the joint, its
wake leg there and its bound vortex. A leg induces no velocity on its own
line, so the rule removes the singular part of the velocity only.

With equal rows on both sides, ``x'_r`` is the force point of the same row of
the other strip. The regular velocities are then the same on both legs, and
the sum of the two forces is ``rho (Gamma_1 - Gamma_2) W x l``, the
Kutta-Joukowski force on one vortex. When the two edges coincide,
``x'_r = x_r`` and the rule changes nothing. A strip of the same surface
shares its nodes with its neighbour, so it needs no rule, except at the edges
of ``leg_split``.

This rule is a Ventorum rule. We found no published statement of it. The
velocity of a vortex segment and the force on it are from J. Katz and
A. Plotkin, "Low-Speed Aerodynamics", 2nd ed., Cambridge University Press,
2001, chapters 2 and 12. The derivation and the checks are in "Legs at a
joint of two surfaces" in docs/theory/forces_and_moments.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ventorum.aero.vortex import ray_velocity, segment_velocity
from ventorum.geometry.chord_joints import uneven_edges

#: Offset of the two leg lines at a joint that is round-off, as a fraction of
#: the chord and of the coordinates [-]. The loads of such a joint do not use
#: the rule, so they keep their bits. It is a code setting.
ROUNDOFF_OFFSET = 1e-12


@dataclass(slots=True)
class LegLines:
    """Own leg segments ``start -> node -> end`` of every panel at the two edges of its strip.

    The arrays are numpy arrays or torch tensors.

    Attributes
    ----------
    start, node, end : tuple
        Points at the left and at the right edge [m], shape (n_panels, 3)
        each: the bound point, the leg node and the aft end of the own
        segments (:func:`ventorum.aero.loads.leg_segments`).
    chain : numpy.ndarray or None
        True where the leg of a panel continues with the leg of the next
        panel (``VortexLattice.leg_next``), shape (n_panels,).
    n_chord : int
        Chordwise panels per strip.
    sets : int
        Segments per leg: 1 without leg nodes (``node`` is ``end``), or 2.
    uneven : numpy.ndarray or None
        Weight of the rule for different chords at each strip edge [-]
        (:func:`uneven_weights`), shape (n_strips, 2). None without such a
        joint.
    """

    start: tuple
    node: tuple
    end: tuple
    chain: np.ndarray | None
    n_chord: int
    sets: int
    uneven: np.ndarray | None = None

    def panels(self, strip: int) -> slice:
        """Return the panels of a strip."""
        return slice(strip * self.n_chord, (strip + 1) * self.n_chord)

    def is_chain(self, strip: int) -> bool:
        """Return True when the legs of the strip form a chain."""
        return self.chain is not None and bool(np.any(self.chain[self.panels(strip)]))

    def rows(self, strip: int, side: int) -> np.ndarray:
        """Return the rows of ``leg_segments`` of one strip edge (0 left, 1 right): forward segments, then aft ones."""
        n_panels = self.start[0].shape[0]
        first = strip * self.n_chord + np.arange(self.n_chord)
        return np.concatenate([first + (side + 2 * k) * n_panels for k in range(self.sets)])


def uneven_weights(lattice: Any) -> np.ndarray | None:
    """Return the smooth step of the difference of the chords at the joint of each strip edge [-], or None without one.

    The shape is (n_strips, 2). The value is 0 at all other edges and 1 above
    ``CHORD_FADE`` (:class:`ventorum.geometry.chord_joints.UnevenEdges`).
    """
    edges = uneven_edges(lattice)
    if edges is None:
        return None
    weights = np.zeros((lattice.n_strips, 2))
    weights[edges.strip, edges.side] = edges.fade
    return weights


def lattice_leg_lines(lattice: Any) -> LegLines:
    """Return the leg lines of a :class:`~ventorum.geometry.lattice.VortexLattice` [m]."""
    from ventorum.aero.loads import leg_ends

    if lattice.a_kink is None:
        end = (lattice.a_te, lattice.b_te)
        return LegLines((lattice.a, lattice.b), end, end, None, lattice.n_chord, 1, uneven_weights(lattice))
    return LegLines((lattice.a, lattice.b), (lattice.a_kink, lattice.b_kink), leg_ends(lattice),
                    lattice.leg_next, lattice.n_chord, 2, uneven_weights(lattice))


def joint_edge_pairs(lattice: Any, leg_scale: np.ndarray) -> np.ndarray:
    """Return the pairs of strip edges of two surfaces at one joint where the first edge has a leg force.

    The two strips are in one core group, as all joined surfaces are. So the
    vortices of the other strip act with their own core.

    Parameters
    ----------
    lattice : VortexLattice
        The lattice.
    leg_scale : numpy.ndarray
        Scale of the leg force of each row of ``leg_segments`` [-]
        (:func:`ventorum.aero.loads.leg_force_rules`). A fold has the scale 0.

    Returns
    -------
    numpy.ndarray
        Rows ``(strip, side, other strip, other side)``, shape (m, 4) int,
        with side 0 for the left and 1 for the right edge.
    """
    joint = lattice.strip_joint
    edges = np.argwhere(joint >= 0)
    if edges.shape[0] < 2:
        return np.empty((0, 4), dtype=np.int64)
    number = joint[edges[:, 0], edges[:, 1]]
    surface = np.asarray(lattice.strip_surface)[edges[:, 0]]
    group = surface if lattice.strip_core_group is None else np.asarray(lattice.strip_core_group)[edges[:, 0]]
    first, other = np.nonzero((number[:, None] == number[None, :]) & (group[:, None] == group[None, :])
                              & (surface[:, None] != surface[None, :]))
    scale = np.asarray(leg_scale)[:2 * lattice.n_panels].reshape(2, lattice.n_strips, lattice.n_chord)
    loaded = np.any(scale[edges[first, 1], edges[first, 0]] != 0.0, axis=1)
    return np.hstack([edges[first], edges[other]])[loaded]


def has_leg_rule(lattice: Any) -> bool:
    """Return True when the lattice has a joint of two surfaces or a strip edge where the legs cannot coincide."""
    return lattice.strip_joint.max(initial=-1) >= 0 or "leg_split" in lattice.geom_cache


def leg_rule_pairs(lattice: Any, leg_scale: np.ndarray) -> np.ndarray:
    """Return the edge pairs where the rule of the joint legs can act (rows of :func:`joint_edge_pairs`).

    These are the edges at the joints of two surfaces, and the edges where the
    chord grids of two strips cannot give the legs one set of nodes
    (``leg_split``, see :func:`ventorum.geometry.lattice.build_lattice`). The
    first edge of each pair has a leg force. *leg_scale* is as for
    :func:`joint_edge_pairs`.
    """
    pairs = joint_edge_pairs(lattice, leg_scale)
    split = lattice.geom_cache.get("leg_split")
    if split is None:
        return pairs
    scale = np.asarray(leg_scale)[:2 * lattice.n_panels].reshape(2, lattice.n_strips, lattice.n_chord)
    split = split[np.any(scale[split[:, 1], split[:, 0]] != 0.0, axis=1)]
    return np.unique(np.vstack((pairs, split)), axis=0)


def _host(x: Any) -> np.ndarray:
    """Return a numpy copy of the values of a numpy array or a torch tensor."""
    return x if isinstance(x, np.ndarray) else x.detach().cpu().numpy()


def _length(xp: Any, vector: Any) -> Any:
    """Return the length of the rows of *vector* [m]. The derivative at zero length is zero."""
    square = (vector * vector).sum(-1)
    empty = square <= 0.0
    return xp.where(empty, square, xp.sqrt(xp.where(empty, xp.ones_like(square), square)))


def _leg_line(xp: Any, legs: LegLines, strip: int, side: int) -> tuple:
    """Return the force points of one strip edge, their arcs, those of the bound points and the segments (trailing edge first).

    An arc [m] is the length of the leg line from its aft end. A
    segment has its aft end, its forward end, its length and its row of
    ``leg_segments``.
    """
    p = legs.panels(strip)
    rows = legs.rows(strip, side).reshape(legs.sets, -1)[[-1, 0]]
    start, node, end = legs.start[side][p], legs.node[side][p], legs.end[side][p]
    forward = _length(xp, start - node)
    aft = _length(xp, node - end)
    own = forward + aft
    if legs.is_chain(strip):
        behind = xp.flip(xp.cumsum(xp.flip(own, (0,)), 0), (0,)) - own
        base = xp.stack((xp.flip(end, (0,)), xp.flip(node, (0,))), 1).reshape(-1, 3)
        head = xp.stack((xp.flip(node, (0,)), xp.flip(start, (0,))), 1).reshape(-1, 3)
        length = xp.stack((xp.flip(aft, (0,)), xp.flip(forward, (0,))), 1).reshape(-1)
        holder = rows[:, ::-1].T.ravel()
    else:
        # The legs of all rows end at the trailing edge, and they lie on the leg of the first row.
        behind = xp.zeros_like(own)
        base = xp.stack((end[0], node[0]))
        head = xp.stack((node[0], start[0]))
        length = xp.stack((aft[0], forward[0]))
        holder = rows[:, 0]
    points = [0.5 * (start + node)]
    arcs = [behind + aft + 0.5 * forward]
    if legs.sets == 2:
        # A segment without a length has no force. It takes the point of the other segment, away from the end of the line.
        empty = aft <= 0.0
        points.append(xp.where(empty[:, None], points[0], 0.5 * (node + end)))
        arcs.append(xp.where(empty, arcs[0], behind + 0.5 * aft))
    used = np.flatnonzero(_host(length) > 0.0)
    return (xp.concatenate(points, 0), xp.concatenate(arcs, 0), behind + own,
            base[used], head[used], length[used], holder[used])


def _middle_arcs(xp: Any, arcs: Any, bound: Any) -> Any:
    """Return for each arc the middle of its interval between two bound points of the other line [m].

    *bound* are the arcs of the bound points, in decreasing order [m]. The
    velocity of discrete bound vortices is right in the middle between them,
    and it is very large next to each one. Behind the last bound point the
    interval ends at the end of the line. A point ahead of the first bound
    point keeps its place, at least half a row ahead of it.
    """
    ends = xp.concatenate((bound, 0.0 * bound[:1]), 0)
    middle = 0.5 * (ends[1:] + ends[:-1])
    row = np.searchsorted(-_host(bound), -_host(arcs), side="right") - 1
    ahead = bound[0] + 0.5 * (ends[0] - ends[1])
    front = row < 0
    if xp is not np:
        front = xp.as_tensor(front, device=arcs.device)
    return xp.where(front, xp.maximum(arcs, ahead * xp.ones_like(arcs)), middle[np.maximum(row, 0)])


def force_and_edge_points(xp: Any, legs: LegLines, pair: np.ndarray) -> tuple:
    """Return the force points of the first edge of *pair* and the corresponding points of the other edge [m].

    Parameters
    ----------
    xp : module
        ``numpy`` or ``torch``, the module of the arrays of *legs*.
    legs : LegLines
        The leg lines.
    pair : numpy.ndarray
        One row of :func:`joint_edge_pairs`.

    Returns
    -------
    points, others : array
        Shape (n_rows, 3) each, in the order of :meth:`LegLines.rows`.
    holder : numpy.ndarray
        Row of ``leg_segments`` that holds each corresponding point, shape
        (n_rows,).
    """
    strip, side, other, other_side = (int(k) for k in pair)
    points, arcs, bound = _leg_line(xp, legs, strip, side)[:3]
    _, _, other_bound, base, head, length, holder = _leg_line(xp, legs, other, other_side)
    weight = 0.0 if legs.uneven is None else legs.uneven[strip, side]
    if isinstance(weight, float) and weight == 0.0:
        arcs = arcs * (other_bound[0] / bound[0])
    else:
        arcs = (1.0 - weight) * (arcs * (other_bound[0] / bound[0])) + weight * _middle_arcs(xp, arcs, other_bound)
    begin = xp.cumsum(length, 0) - length
    k = np.clip(np.searchsorted(_host(begin), _host(arcs), side="right") - 1, 0, None)
    fraction = (arcs - begin[k]) / length[k]
    return points, base[k] + fraction[:, None] * (head[k] - base[k]), holder[k]


def horseshoe_tensor(xp: Any, segment: Any, legs: LegLines, aft: tuple, rc: Any, strip: int, side: int,
                     points: Any, keep: Any = None) -> Any:
    """Return the velocity of the bound vortices of a strip and of their legs at one of its edges, for unit circulation.

    Parameters
    ----------
    xp : module
        ``numpy`` or ``torch``.
    segment : callable
        Kernel ``segment(points, A, B, rc)`` of the module, as
        :func:`ventorum.aero.vortex.segment_velocity`.
    legs : LegLines
        The leg lines [m].
    aft : tuple
        Start points of the wake legs of every panel at the left and at the
        right edge [m], shape (n_panels, 3) each.
    rc : array
        Core of every panel, in the form that *segment* takes, shape (n_panels,).
    strip, side : int
        The strip, and its edge (0 left, 1 right).
    points : array
        Evaluation points [m], shape (m, 3).
    keep : array or None
        0 for a leg segment that gives no velocity at a point because it
        holds the point, else 1, shape (m, sets, n_chord): forward segments,
        then aft segments. None keeps all.

    Returns
    -------
    array
        Velocity for unit circulation of each horseshoe of the strip [1/m],
        shape (m, n_chord, 3), without the wake legs.
    """
    p = legs.panels(strip)
    core = rc[p]
    chain = legs.is_chain(strip)
    start, node, end = legs.start[side][p], legs.node[side][p], legs.end[side][p]
    if chain:
        end = xp.concatenate((end[:-1], aft[side][p][-1:]), 0)
    else:
        end = aft[side][p]
    if legs.sets == 1:
        node = end
    # The circulation runs aft on the right leg and forward on the left leg.
    v = segment(points, start, node, core) if side else segment(points, node, start, core)
    if keep is not None:
        v = v * keep[:, 0, :, None]
    if legs.sets == 2:
        tail = segment(points, node, end, core) if side else segment(points, end, node, core)
        v = v + (tail if keep is None else tail * keep[:, 1, :, None])
    if chain:
        # The own segments of a panel carry the circulation of every panel before it.
        v = xp.flip(xp.cumsum(xp.flip(v, (1,)), 1), (1,))
    return v + segment(points, legs.start[0][p], legs.start[1][p], core)


def wake_tensor(ray: Any, legs: LegLines, aft: tuple, rc: Any, strip: int, side: int, points: Any,
                directions: Any) -> Any:
    """Return the velocity of the wake legs of a strip at one of its edges for unit circulation [1/m].

    *ray* is the kernel ``ray(points, A, d, rc)`` of the module, as
    :func:`ventorum.aero.vortex.ray_velocity`, and *directions* the unit
    directions of the wake legs, shape (n_chord, 3). The other arguments
    and the shape of the result are those of :func:`horseshoe_tensor`.
    """
    p = legs.panels(strip)
    v = ray(points, aft[side][p], directions, rc[p])
    return v if side else -v


class JointLegs:
    """The velocity [m/s] that the legs at the joints of a lattice leave out, for given circulations (numpy).

    Parameters
    ----------
    pairs : numpy.ndarray
        Rows of :func:`joint_edge_pairs`.
    legs : LegLines
        The leg lines [m].
    n_rows : int
        Number of leg segments of the lattice (rows of ``leg_segments``).
    tensor : callable
        ``tensor(strip, side, points)`` gives the velocity of the vortices
        of a strip that touch its edge, for unit values of the circulations
        of the strip [1/m], shape (m, n_chord, 3).
    """

    def __init__(self, pairs: np.ndarray, legs: LegLines, n_rows: int, tensor: Any) -> None:
        self.n_rows = n_rows
        self.pairs = pairs
        self.rows = [legs.rows(int(q[0]), int(q[1])) for q in pairs]
        self.panels = [legs.panels(int(q[2])) for q in pairs]
        #: Force points, then the corresponding points of the other strip [m], per pair.
        self.points = [np.vstack(force_and_edge_points(np, legs, q)[:2]) for q in pairs]
        self.tensors = [self._difference(tensor(int(q[2]), int(q[3]), x)) for q, x in zip(pairs, self.points)]

    @staticmethod
    def _difference(values: np.ndarray) -> np.ndarray:
        """Subtract the values at the corresponding points from those at the force points."""
        n = values.shape[0] // 2
        return values[:n] - values[n:]

    def velocity(self, gamma: np.ndarray) -> np.ndarray:
        """Return the velocity to leave out at every leg segment [m/s], shape (..., n_rows, 3).

        *gamma* are the circulations of the tensors [m^2/s], shape
        (..., n_panels), real or complex.
        """
        out = np.zeros((*gamma.shape[:-1], self.n_rows, 3), dtype=gamma.dtype)
        for rows, panels, t in zip(self.rows, self.panels, self.tensors):
            out[..., rows, :] += np.einsum("rjx,...j->...rx", t, gamma[..., panels])
        return out

    def matrix(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the leg rows, the panels and the tensor [1/m] of all pairs as one block matrix.

        The shape of the tensor is (rows, panels, 3). A row or a panel can
        occur more than once: add the parts of the same row.
        """
        shape = np.array([t.shape[:2] for t in self.tensors])
        out = np.zeros((*shape.sum(axis=0), 3))
        for (m, n), (m0, n0), t in zip(shape, np.cumsum(shape, axis=0) - shape, self.tensors):
            out[m0:m0 + m, n0:n0 + n] = t
        panels = [np.arange(p.start, p.stop) for p in self.panels]
        return np.concatenate(self.rows), np.concatenate(panels), out


class HorseshoeJointLegs(JointLegs):
    """:class:`JointLegs` of a horseshoe lattice. The wake direction is a value of each case."""

    def __init__(self, pairs: np.ndarray, legs: LegLines, aft: tuple, rc: np.ndarray) -> None:
        super().__init__(
            pairs, legs, 2 * legs.sets * legs.start[0].shape[0],
            lambda strip, side, x: horseshoe_tensor(np, segment_velocity, legs, aft, rc, strip, side, x))
        self.legs = legs
        self.aft = aft
        self.rc = rc

    def velocity(self, gamma: np.ndarray, wake_dir: np.ndarray) -> np.ndarray:
        """Return the velocity to leave out at every leg segment of one case [m/s], shape (n_rows, 3).

        *gamma* are the circulations of the horseshoes [m^2/s], shape
        (n_panels,), and *wake_dir* is the unit direction of the wake legs.
        """
        out = super().velocity(gamma)
        directions = np.tile(np.asarray(wake_dir, dtype=float), (self.legs.n_chord, 1))
        for q, rows, panels, x in zip(self.pairs, self.rows, self.panels, self.points):
            wake = self._difference(
                wake_tensor(ray_velocity, self.legs, self.aft, self.rc, int(q[2]), int(q[3]), x, directions))
            out[rows] += np.einsum("rjx,j->rx", wake, gamma[panels])
        return out


def open_pairs(lattice: Any, legs: LegLines) -> np.ndarray:
    """Return the edge pairs whose leg lines do not coincide (rows of :func:`joint_edge_pairs`).

    *legs* are the leg lines of *lattice* [m], or the ones after a motion of
    its controls. A lattice without a joint and without split edges has no
    pairs, and the function stores nothing in its cache.
    """
    from ventorum.aero.loads import leg_force_rules

    if not has_leg_rule(lattice):
        return np.empty((0, 4), dtype=np.int64)
    key = ("joint_legs", "edges")
    pairs = lattice.geom_cache.get(key)
    if pairs is None:
        pairs = lattice.geom_cache[key] = leg_rule_pairs(lattice, leg_force_rules(lattice)[1])
    keep = np.zeros(len(pairs), dtype=bool)
    for k, pair in enumerate(pairs):
        points, others, _ = force_and_edge_points(np, legs, pair)
        limit = ROUNDOFF_OFFSET * max(float(lattice.chord[pair[0]]), float(np.max(np.abs(points))))
        keep[k] = np.max(np.abs(points - others)) > limit
    return pairs[keep]


def joint_legs(lattice: Any, to_solver_axes: Any = None) -> HorseshoeJointLegs | None:
    """Return the joint legs of a horseshoe lattice, or None when the leg lines at all its joints coincide.

    Parameters
    ----------
    lattice : VortexLattice
        The lattice.
    to_solver_axes : callable or None
        Map of points [m] to the axes of the solver, for example the
        stretched axes of the compressibility correction. None uses the
        geometry axes, and the lattice keeps the result.

    Returns
    -------
    HorseshoeJointLegs or None
        The data for :meth:`HorseshoeJointLegs.velocity`.
    """
    if not has_leg_rule(lattice):
        # Such a lattice keeps its cache and its stored arrays unchanged.
        return None
    cache = lattice.geom_cache
    pairs = cache.get(("joint_legs", "pairs"))
    if pairs is None:
        pairs = cache[("joint_legs", "pairs")] = open_pairs(lattice, lattice_leg_lines(lattice))
    if not len(pairs):
        return None
    if to_solver_axes is None:
        found = cache.get(("joint_legs", "tensors"))
        if found is None:
            found = HorseshoeJointLegs(pairs, lattice_leg_lines(lattice), (lattice.a_te, lattice.b_te), lattice.rc)
            cache[("joint_legs", "tensors")] = found
        return found
    legs = lattice_leg_lines(lattice)
    mapped = LegLines(*(tuple(to_solver_axes(x) for x in points) for points in (legs.start, legs.node, legs.end)),
                      legs.chain, legs.n_chord, legs.sets, legs.uneven)
    return HorseshoeJointLegs(pairs, mapped, (to_solver_axes(lattice.a_te), to_solver_axes(lattice.b_te)), lattice.rc)


def leave_out_joint_legs(lattice: Any, velocity: np.ndarray, eval_panels: np.ndarray, gamma: np.ndarray,
                         wake_dir: np.ndarray, to_solver_axes: Any = None) -> None:
    """Apply the rule of the joint legs to the velocities of the load points of one case, in place.

    Parameters
    ----------
    lattice : VortexLattice
        The lattice.
    velocity : numpy.ndarray
        Induced velocity [m/s] at the force points of the bound vortices of
        *eval_panels* and then at their leg points, set by set (the order of
        ``leg_segments``), shape ((1 + sets) * n_eval, 3), in the axes of
        the solver.
    eval_panels : numpy.ndarray
        The evaluated panels, shape (n_eval,).
    gamma : numpy.ndarray
        Circulation of every horseshoe [m^2/s], shape (n_panels,).
    wake_dir : numpy.ndarray
        Unit direction of the wake legs in the axes of the solver, shape (3,).
    to_solver_axes : callable or None
        See :func:`joint_legs`.
    """
    legs = joint_legs(lattice, to_solver_axes)
    if legs is None:
        return
    left_out = legs.velocity(gamma, wake_dir).reshape(-1, lattice.n_panels, 3)[:, eval_panels]
    velocity[eval_panels.size:] -= left_out.reshape(-1, 3)
