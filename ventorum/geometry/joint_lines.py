# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""One line for the strip edges at a joint of two or more surfaces.

The join rule of the lattice accepts edges that are up to one strip width
apart (:func:`ventorum.geometry.lattice.core_groups`): a tailplane with an
incidence on a fin, a winglet on a wing with washout, or rounded coordinates.
Each strip at the joint has a leg with its full circulation ``G`` [m^2/s] on
its edge. These legs cancel, except for the change of the circulation, only on
one line. Let two of them be ``d`` [m] apart, normal to a strip of the width
``w`` [m]. By the Biot-Savart law (J. Katz and A. Plotkin, Low-Speed
Aerodynamics, 2nd ed., 2001, chapter 2) the control point in the middle of the
strip then has the false normal velocity

    G / (pi w) * (2 d / w)^2 / (1 + (2 d / w)^2)   [m/s].

It grows without a limit with narrower strips. The wakes of the strips have the
same error. So all edges of a joint must be on one line, and all its wakes must
leave this line at one point.

**The common line.** Let ``u`` be the direction of the line, ``x`` [m] the
station on it and ``p(x)`` its points. The strip ``k`` at the joint has the
edge ``L_k(x)``. It leaves the edge in the direction ``s_k``, at right angles
to ``u``, and has the normal ``n_k = u x s_k``. The line has the least value of

    sum_k integral ( (n_k . (p - L_k))^2 + e^2 (s_k . (p - L_k))^2 ) dx,

with each integral over the chord of the strip ``k``. The first term is zero on
the intersection of the surfaces. So each surface is trimmed or extended in its
own plane, and it keeps its incidence. For a tailplane on a fin this is the
root chord line of the tailplane. At a flat joint the surfaces have no
intersection, and ``p`` is the mean of the edges. The second term makes the
solution regular there and continuous between the two cases. With the weight
``e`` = :data:`SPAN_WEIGHT` the move along the span is at most ``1 / (4 e)`` =
0.83 times the distance of two edges with a small fold, and less than this
distance with a large fold. At a right angle the line is 4 to 15 % of the
distance away from the intersection.

The line does not depend on the order of the surfaces. It is symmetric for
mirrored surfaces, and it is a smooth function of all nodes. The leading-edge
and the trailing-edge nodes of the strips at the joint move to it, each at its
own station. When a move is longer than half of a strip width, the next nodes
of the surface take a part of it, which falls linearly to zero over two times
the length of the move (:func:`move_shares`). So no strip loses more than half
of its width, except a strip between two joints that are next to each other.
The bound vortices, the legs, the control points and the wake follow the nodes.
A control turns the edges after this step, so the slit of a deflected flap
stays open. The rule is a Ventorum rule. We found no published source for it.
The checks are in "Edges of a joint on one line" in
docs/theory/vortex_lattice.md.
"""

from __future__ import annotations

from typing import Any

import numpy as np

#: Weight ``e`` [-] of the distance along the span of a strip against the
#: distance normal to it. A smaller value keeps the incidence of coarse strips
#: better, and it gives longer moves along the span at a small fold.
SPAN_WEIGHT = 0.3

#: Largest move of the nodes that is round-off, over the shortest chord at the
#: joint [-]. Edges on one line keep their nodes, bit for bit. The loads have a
#: step of this order at this move, so it must be far below the steps of
#: finite differences.
ONE_LINE_REL = 1e-12


def joint_moves(xp: Any, le: list, te: list, members: list[tuple[int, int]]) -> list[tuple[Any, Any]] | None:
    """Return the moves of the nodes of one joint to the common line of its edges.

    Parameters
    ----------
    xp : module
        ``numpy`` or ``torch``, the module of the points.
    le, te : list of array
        Leading-edge and trailing-edge nodes of each surface on the chord
        lines [m], shape (n_edges, 3).
    members : list of tuple
        The edges (surface, edge) of the joint.

    Returns
    -------
    list of tuple or None
        The moves of the leading-edge and of the trailing-edge node of each
        member [m]. None when two edges have opposite directions.
    """
    ends = [(le[s][e], te[s][e]) for s, e in members]
    chords = [b - a for a, b in ends]
    if any(float(chord @ chords[0]) <= 0.0 for chord in chords):
        return None
    total = sum(chords[1:], chords[0])
    size = (total @ total)**0.5
    u = total / size
    middle = sum((a + b for a, b in ends[1:]), ends[0][0] + ends[0][1]) / (2 * len(ends))
    eye = xp.eye(3) if xp is np else xp.eye(3, dtype=u.dtype, device=u.device)
    # The unknowns are the point and the slope of the line at the middle, with the stations over *size*. The part of
    # the weights along u is 1, so the two vectors have no part along u.
    left, right, lines = 0.0, 0.0, []
    for (s, e), (a, b) in zip(members, ends):
        a, b = a - middle, b - middle
        xa, xb = (a @ u) / size, (b @ u) / size
        a, b = a - (a @ u) * u, b - (b @ u) * u
        slope = (b - a) / (xb - xa)
        point = a - xa * slope
        moments = xp.stack([xb - xa, (xb**2 - xa**2) / 2, (xb**2 - xa**2) / 2, (xb**3 - xa**3) / 3]).reshape(2, 2)
        lines.append((xa, xb, a, b))
        quarter = 0.75 * le[s][e] + 0.25 * te[s][e]
        for k in (e - 1, e + 1):
            if not 0 <= k < len(le[s]):
                continue
            away = 0.75 * le[s][k] + 0.25 * te[s][k] - quarter
            away = away - (away @ u) * u
            length = (away @ away)**0.5
            away = away / (length if float(length) > 0.0 else 1.0)
            weight = eye - (1.0 - SPAN_WEIGHT**2) * away[:, None] * away[None, :]
            left = left + moments[:, None, :, None] * weight[None, :, None, :]
            right = right + moments @ xp.stack([point, slope]) @ weight
    if xp is np:
        solve = np.linalg.solve
    else:
        # The lock of the package for the dense solves on the GPU.
        from ventorum.gpu.linalg import solve
    point, slope = solve(left.reshape(6, 6), right.reshape(6)).reshape(2, 3)
    return [(point + xa * slope - a, point + xb * slope - b) for xa, xb, a, b in lines]


def pair_distance(le: list, te: list, members: list[tuple[int, int]]) -> float:
    """Return the distance of the edges of a joint from their common line [m].

    This is the root of the quantity that the line minimises, as a mean over
    the chord and over the strips at each edge, summed over the edges. A
    distance normal to a strip has the weight 1 and a distance along its span
    the weight :data:`SPAN_WEIGHT`. It is infinite when two edges have opposite
    directions. The arguments are those of :func:`joint_moves`.
    """
    moves = joint_moves(np, le, te, members)
    if moves is None:
        return np.inf
    total = 0.0
    for (s, e), (first, last) in zip(members, moves):
        unit = (te[s][e] - le[s][e]) / np.linalg.norm(te[s][e] - le[s][e])
        steps = [0.75 * (le[s][k] - le[s][e]) + 0.25 * (te[s][k] - te[s][e]) for k in (e - 1, e + 1) if 0 <= k < len(le[s])]
        for step in steps:
            away = step - (step @ unit) * unit
            away = away / max(float(np.linalg.norm(away)), 1e-300)
            # The move is linear along the chord.
            a, b = (move - (1.0 - SPAN_WEIGHT) * (move @ away) * away for move in (first, last))
            total += float(a @ a + a @ b + b @ b) / (3.0 * len(steps))
    return total**0.5


def move_shares(xp: Any, le: Any, te: Any, edge: int, move: tuple, lines: set[int]) -> list[tuple[int, Any]]:
    """Return the nodes of a surface that move with an edge at a joint, and their parts of the move [-].

    The part falls linearly from 1 at the *edge* to zero at two times the
    length of the move, or at the next edge on a line. A free end of the
    surface that is closer takes its part of the move.
    The distance is that along the span, at right angles to the chord. So the
    neighbour nodes stay when the move is shorter than half of the strip width.
    The parts are continuous. Their slope has a step where a node starts to
    move.

    Parameters
    ----------
    xp : module
        ``numpy`` or ``torch``.
    le, te : array
        Nodes of the surface [m], shape (n_edges, 3).
    edge : int
        The edge at the joint.
    move : tuple of array
        Moves of its leading-edge and its trailing-edge node [m].
    lines : set of int
        The edges of this surface that are on a line.
    """
    shares = [(edge, 1.0)]
    lengths = [(part @ part)**0.5 for part in move]
    longest = lengths[0] if float(lengths[0]) >= float(lengths[1]) else lengths[1]
    chord = te[edge] - le[edge]
    chord = chord / (chord @ chord)**0.5
    for step in (-1, 1):
        distance, nodes, k = 0.0, [], edge + step
        while 0 <= k < len(le) and (not nodes or float(nodes[-1][1]) < 2.0 * float(longest)) and k - step not in lines - {edge}:
            along = 0.75 * (le[k] - le[k - step]) + 0.25 * (te[k] - te[k - step])
            along = along - (along @ chord) * chord
            distance = distance + (along @ along)**0.5
            nodes.append((k, distance))
            k += step
        if not nodes or not float(nodes[0][1]) < 2.0 * float(longest):
            continue
        # Without another line within two lengths of the move, the last node is beyond them or it is the end of the surface.
        reach = nodes[-1][1] if nodes[-1][0] in lines and float(nodes[-1][1]) < 2.0 * float(longest) else 2.0 * longest
        shares += [(k, 1.0 - distance / reach) for k, distance in nodes if float(distance) < float(reach)]
    return shares


def close_edges(xp: Any, le: list, te: list, joints: list[list[tuple[int, int]]]) -> tuple[list, list, list]:
    """Put the edges of each joint on one line.

    All moves come from the given nodes, so the order of the joints has no
    effect.

    Parameters
    ----------
    xp, le, te
        As for :func:`joint_moves`.
    joints : list of list of tuple
        The edges of each line (:func:`ventorum.geometry.lattice.joint_lines`).

    Returns
    -------
    le, te : list of array
        The new nodes [m]. A surface without a move keeps its arrays.
    moved : list of list of tuple
        The joints whose nodes moved. The gradients need the derivatives of
        all joints, so with ``torch`` these are all joints.
    """
    le_out, te_out, moved = list(le), list(te), []
    on_lines: dict[int, set[int]] = {}
    for s, e in (edge for members in joints for edge in members):
        on_lines.setdefault(s, set()).add(e)
    for members in joints:
        moves = joint_moves(xp, le, te, members)
        if moves is None:
            continue
        shortest = min(float((te[s][e] - le[s][e]) @ (te[s][e] - le[s][e]))**0.5 for s, e in members)
        if max(float(abs(move).max()) for pair in moves for move in pair) <= ONE_LINE_REL * shortest:
            if xp is np:
                continue
            # The nodes keep their values, bit for bit, as in the lattice. The derivative of the moves stays. A move of
            # one unit of round-off would decide a tie, for example between a strip width and a panel length.
            moves = [tuple(move - move.detach() for move in pair) for pair in moves]
        moved.append(members)
        for (s, e), pair in zip(members, moves):
            shares = move_shares(xp, le[s], te[s], e, pair, on_lines[s])
            for out, given, move in ((le_out, le, pair[0]), (te_out, te, pair[1])):
                if xp is np and out[s] is given[s]:
                    out[s] = given[s].copy()
                for k, share in shares:
                    if xp is np:
                        out[s][k] += share * move
                    else:
                        out[s] = out[s].index_add(0, xp.tensor([k], device=move.device), (share * move)[None])
    return le_out, te_out, moved
