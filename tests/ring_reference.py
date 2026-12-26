# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Small vortex-ring lattice for tests, independent of the package.

It follows J. Katz and A. Plotkin, Low-Speed Aerodynamics, 2nd ed., 2001,
chapters 10 (vortex segment) and 12 (vortex rings). It has no vortex core
and no join rules, so its surfaces must meet at mesh lines.

:func:`tail` builds a fin and a tailplane with a deflected rudder and
elevator, and :func:`twin_tail` a tailplane with a fin at each tip. The top
edge of a deflected rudder slides along the lower side of the tailplane, so it
stays in the plane of the tailplane. The mesh line of the tailplane follows it
there. In the same way the edge of the fin follows the edge of a deflected
elevator in the plane of the fin. So the surfaces meet at each deflection, and
no mesh line crosses a control point. :func:`wing_with_fins` does the same for a
flap that ends at a fin on the wing.

:func:`wing_with_winglets` and :func:`tail_on_fin` build surfaces that meet
along a part of a chord line. All rows have one length, so the mesh points of
the two surfaces on this line coincide. The wake of a surface that ends first
stays on the edge of the other one up to its trailing edge. A tailplane with an
incidence and a wing with washout keep their chord lines there. The edge of the
fin or of the plate follows this line in its own plane, so the joint is closed.
"""

from __future__ import annotations

import numpy as np

_FOUR_PI = 4.0 * np.pi


def _segment(points: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Return the velocity [1/m] at *points* of straight vortices with unit circulation, shape (n_points, n_vortices, 3)."""
    r1, r2 = points[:, None] - start[None], points[:, None] - end[None]
    n1, n2 = np.linalg.norm(r1, axis=-1), np.linalg.norm(r2, axis=-1)
    below = n1 * n2 + np.sum(r1 * r2, axis=-1)
    # A point on the line of the segment gets no velocity.
    factor = np.divide(1.0 / np.maximum(n1, 1e-300) + 1.0 / np.maximum(n2, 1e-300), _FOUR_PI * below,
                       out=np.zeros_like(below), where=below > 1e-12 * n1 * n2)
    return factor[..., None] * np.cross(r1, r2)


def _ray(points: np.ndarray, start: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Return the velocity [1/m] at *points* of vortices with unit circulation from *start* to infinity along *direction*."""
    r = points[:, None] - start[None]
    n = np.linalg.norm(r, axis=-1)
    below = n * (n - r @ direction)
    factor = np.divide(1.0, _FOUR_PI * below, out=np.zeros_like(below), where=below > 1e-12 * n * n)
    return factor[..., None] * np.cross(direction, r)


class RingLattice:
    """Vortex rings on point grids of shape (chordwise + 1, spanwise + 1, 3) [m], with a straight wake along the free stream.

    *ends* are the points where the wake leaves each grid [m], shape
    (spanwise + 1, 3), on the lines of the chords. The default is the trailing edge.
    """

    def __init__(self, grids: list[np.ndarray], velocity: np.ndarray, ends: list[np.ndarray] | None = None) -> None:
        self.velocity = np.asarray(velocity, dtype=float)
        self.wake = self.velocity / np.linalg.norm(self.velocity)
        corners, points, normals, last = [[], [], [], []], [], [], []
        for grid, end in zip(grids, [grid[-1] for grid in grids] if ends is None else ends):
            # The rings start at one quarter of each panel. The last one ends at the trailing edge, and the wake goes on.
            ring = np.concatenate([grid[:-1] + 0.25 * (grid[1:] - grid[:-1]), end[None]])
            for item, part in zip(corners, (ring[:-1, :-1], ring[:-1, 1:], ring[1:, 1:], ring[1:, :-1])):
                item.append(part.reshape(-1, 3))
            middle = 0.5 * (grid[:, :-1] + grid[:, 1:])
            points.append((middle[:-1] + 0.75 * (middle[1:] - middle[:-1])).reshape(-1, 3))
            normal = np.cross(grid[1:, 1:] - grid[:-1, :-1], grid[:-1, 1:] - grid[1:, :-1])
            normals.append((normal / np.linalg.norm(normal, axis=-1, keepdims=True)).reshape(-1, 3))
            row = np.zeros((grid.shape[0] - 1, grid.shape[1] - 1), dtype=bool)
            row[-1] = True
            last.append(row.ravel())
        self.corners = [np.concatenate(item) for item in corners]
        self.points, self.normals, self.last = np.concatenate(points), np.concatenate(normals), np.concatenate(last)
        matrix = np.einsum("mni,mi->mn", self._influence(self.points), self.normals)
        self.circulation = np.linalg.solve(matrix, -self.normals @ self.velocity)

    def _influence(self, points: np.ndarray) -> np.ndarray:
        a, b, c, d = self.corners
        velocity = _segment(points, a, b) + _segment(points, b, c) + _segment(points, d, a)
        velocity[:, ~self.last] += _segment(points, c[~self.last], d[~self.last])
        velocity[:, self.last] += _ray(points, c[self.last], self.wake) - _ray(points, d[self.last], self.wake)
        return velocity

    def induced_drag(self) -> float:
        """Return the induced drag over the density [m^4/s^2] from the wake in the Trefftz plane (Katz and Plotkin 2001, chapter 8).

        The near field of the rings has a larger mesh error in the drag.
        """
        _, _, right, left = (corner[self.last] for corner in self.corners)
        gamma = self.circulation[self.last]

        def flat(points: np.ndarray) -> np.ndarray:
            return points - np.outer(points @ self.wake, self.wake)

        right, left = flat(right), flat(left)
        middle, velocity = 0.5 * (left + right), np.zeros((len(gamma), 3))
        for vortex, strength in ((right, gamma), (left, -gamma)):
            r = middle[:, None] - vortex[None]
            square = np.maximum(np.sum(r * r, axis=-1), 1e-20)
            velocity += np.sum(np.cross(self.wake, r) * (strength[None, :] / (2.0 * np.pi * square))[..., None], axis=1)
        return float(-0.5 * np.sum(gamma * np.sum(velocity * np.cross(self.wake, right - left), axis=1)))

    def force(self) -> np.ndarray:
        """Return the force over the density [m^4/s^2]: the Kutta-Joukowski law on each segment of the rings."""
        a, b, c, d = self.corners
        total = np.zeros(3)
        for start, end, use in ((a, b, slice(None)), (b, c, slice(None)), (d, a, slice(None)), (c, d, ~self.last)):
            start, end, circulation = start[use], end[use], self.circulation[use]
            velocity = self.velocity + np.einsum("mni,n->mi", self._influence(0.5 * (start + end)), self.circulation)
            total += np.sum(circulation[:, None] * np.cross(velocity, end - start), axis=0)
        return total


def _loads(grids: list[np.ndarray], alpha: float, beta: float, area: float = 3.0, ends: list[np.ndarray] | None = None) -> dict[str, float]:
    """Return ``CL``, ``CY`` and ``CDi`` [-] in wind axes for a speed of 1 m/s (angles in rad, reference *area* in m^2).

    ``CL`` and ``CY`` come from the near field, ``CDi`` from the Trefftz plane.
    """
    velocity = np.array([np.cos(alpha) * np.cos(beta), -np.sin(beta), np.sin(alpha) * np.cos(beta)])
    lattice = RingLattice(grids, velocity, ends)
    force = lattice.force() / (0.5 * area)
    lift, side = np.array([-np.sin(alpha), 0.0, np.cos(alpha)]), np.array([np.cos(alpha) * np.sin(beta), np.cos(beta), np.sin(alpha) * np.sin(beta)])
    return {"CL": float(force @ lift), "CY": float(force @ side), "CDi": lattice.induced_drag() / (0.5 * area)}


def tail(rudder: float = 0.0, elevator: float = 0.0, *, sideslip: float = 0.0, incidence: float = 0.0, strips: int = 8, rows: int = 10,
         hinge: float = 0.7, above: int = 0) -> dict[str, float]:
    """Return the loads of a fin and a tailplane that meet, with a chord of 1 m.

    The fin has a span of 1.5 m below the tailplane with *strips* strips, and
    *above* strips of the same width above it. The tailplane has *strips*
    strips on each side of 1.5 m. The free stream has a speed of 1 m/s.

    Parameters
    ----------
    rudder, elevator, sideslip, incidence : float
        Angles [deg].
    strips, rows, above : int
        Strips and chordwise panels.
    hinge : float
        Hinge fraction of both controls [-].

    Returns
    -------
    dict
        ``CL``, ``CY`` and ``CDi`` [-] in wind axes with a reference area of 3 m^2.
    """
    rudder, elevator, beta, alpha = np.radians([rudder, elevator, sideslip, incidence])
    x, width = np.linspace(0.0, 1.0, rows + 1), 1.5 / strips
    z, y = width * np.arange(strips + above + 1), np.linspace(-1.5, 1.5, 2 * strips + 1)
    aft = np.maximum(x - hinge, 0.0)
    fin = np.stack([*np.broadcast_arrays((x + aft * (np.cos(rudder) - 1.0))[:, None], (aft * np.sin(rudder))[:, None], z)], axis=-1)
    plane = np.stack([*np.broadcast_arrays((x + aft * (np.cos(elevator) - 1.0))[:, None], y, (1.5 - aft * np.sin(elevator))[:, None])], axis=-1)
    # The mesh lines of each surface follow the edge of the other one in their own plane, and less so away from it.
    share = (1.0 - np.abs(y) / 1.5)[None]
    plane[..., 0] += aft[:, None] * (np.cos(rudder) - 1.0) * share
    plane[..., 1] += aft[:, None] * np.sin(rudder) * share
    share = np.where(z <= 1.5, z / 1.5, 1.0 - (z - 1.5) / max(z[-1] - 1.5, 1e-9))[None]
    fin[..., 0] += aft[:, None] * (np.cos(elevator) - 1.0) * share
    fin[..., 2] -= aft[:, None] * np.sin(elevator) * share
    return _loads([fin, plane], alpha, beta)


def twin_tail(rudder: float = 0.0, elevator: float = 0.0, *, sideslip: float = 0.0, strips: int = 8, half: int = 4, rows: int = 10,
              hinge: float = 0.7) -> dict[str, float]:
    """Return the loads of a tailplane with a fin at each tip. Both rudders turn to the same side.

    The tailplane is that of :func:`tail`. Each fin has *half* strips of the
    same width above and below the tailplane.
    """
    rudder, elevator, beta = np.radians([rudder, elevator, sideslip])
    x, width = np.linspace(0.0, 1.0, rows + 1), 1.5 / strips
    y, z, aft = np.linspace(-1.5, 1.5, 2 * strips + 1), width * np.arange(-half, half + 1), np.maximum(x - hinge, 0.0)
    plane = np.stack([*np.broadcast_arrays((x + aft * (np.cos(elevator) - 1.0))[:, None], y, (-aft * np.sin(elevator))[:, None])], axis=-1)
    share = (np.abs(y) / 1.5)[None]
    plane[..., 0] += aft[:, None] * (np.cos(rudder) - 1.0) * share
    plane[..., 1] += aft[:, None] * np.sin(rudder) * share
    share, fins = (1.0 - np.abs(z) / (width * half))[None], []
    for tip in (-1.5, 1.5):
        fin = np.stack([*np.broadcast_arrays((x + aft * (np.cos(rudder) - 1.0))[:, None], (tip + aft * np.sin(rudder))[:, None], z)], axis=-1)
        fin[..., 0] += aft[:, None] * (np.cos(elevator) - 1.0) * share
        fin[..., 2] -= aft[:, None] * np.sin(elevator) * share
        fins.append(fin)
    return _loads([plane, *fins], 0.0, beta)


def wing_with_fins(flap: float, fins: float | None = None, *, width: float = 0.2, rows: int = 8, hinge: float = 0.75,
                   below: bool = False) -> dict[str, float]:
    """Return the loads of a flat wing of 8 m x 1 m at 4 deg. A flap goes from the root to 2 m on each half, and it turns by *flap* [deg] down.

    With *fins*, a fin of 0.4 m stands on each half at this distance [m] from
    the root. With *below*, a second fin of the same size hangs under each half.
    A flap that ends at a fin and turns towards it keeps its full angle, and its
    edge slides along the fin. In all other cases the sheet of the wing goes on
    past the end of the flap: the angle falls to zero over 0.1 m on each side,
    and the root of the fin follows the sheet.
    """
    angle, x = np.radians(flap), np.linspace(0.0, 1.0, rows + 1)
    aft = np.maximum(x - hinge, 0.0)

    def line(y: float, turn: float) -> np.ndarray:
        return np.stack([x + aft * (np.cos(turn) - 1.0), np.full_like(x, y), -aft * np.sin(turn)], axis=-1)

    def sheet(stations: np.ndarray, turn) -> np.ndarray:
        return np.stack([line(y, turn(y)) for y in stations], axis=1)

    y = np.linspace(-4.0, 4.0, round(8.0 / width) + 1)
    if fins != 2.0 or (flap >= 0.0 and not below):
        def turn(at: float) -> float:
            return angle * float(np.clip((2.1 - abs(at)) / 0.2, 0.0, 1.0))
        grids = [sheet(y, turn)]
    else:
        def turn(at: float) -> float:
            return angle
        grids = [sheet(y[np.abs(y) < 2.0 + 1e-9], turn), *(sheet(y[side * y > 2.0 - 1e-9], lambda at: 0.0) for side in (-1.0, 1.0))]
        # The part of each fin between the edge of the wing outboard of it and the edge of the flap.
        grids += [np.stack([line(at, 0.0), line(at, angle)], axis=1)[np.searchsorted(x, hinge):] for at in (-2.0, 2.0)]
    if fins is not None:
        for at in (-fins, fins):
            for side in (1.0, -1.0) if below else (1.0,):
                # The fin on the side that the flap turns to stands on the edge of the flap, the other on the wing.
                edge = turn(at) if not below or side * flap < 0.0 else 0.0
                rest = [np.stack([x, np.full_like(x, at), np.full_like(x, side * z)], axis=-1) for z in np.linspace(0.0, 0.4, 5)[1:]]
                grids.append(np.stack([line(at, edge), *rest], axis=1))
    return _loads(grids, np.radians(4.0), 0.0, 8.0)


def _plate(first: tuple, last: tuple, strips: int, row: float) -> np.ndarray:
    """Return the grid [m] of a flat plate between two chord lines along x, with rows of the length *row* [m].

    *first* and *last* are ``(x, y, z, chord)`` [m]. The chords are equal or the plate has the number of rows of the first one.
    """
    rows, share = round(first[3] / row), np.linspace(0.0, 1.0, strips + 1)
    x0, x1 = first[0] + first[3] * np.linspace(0.0, 1.0, rows + 1), last[0] + last[3] * np.linspace(0.0, 1.0, rows + 1)
    grid = np.empty((rows + 1, strips + 1, 3))
    grid[..., 0] = x0[:, None] + share * (x1 - x0)[:, None]
    grid[..., 1], grid[..., 2] = (a + share * (b - a) for a, b in zip(first[1:3], last[1:3]))
    return grid


def _ends(grids: list[np.ndarray], joints: list[tuple]) -> list[np.ndarray]:
    """Return the points where the wakes leave the *grids*: at each joint ``(grid, column)`` the last trailing edge [m]."""
    ends = [grid[-1].copy() for grid in grids]
    for joint in joints:
        last = max((grids[g][-1, k] for g, k in joint), key=lambda point: point[0]).copy()
        for g, k in joint:
            ends[g][k] = last
    return ends


def _turn(grid: np.ndarray, angles: np.ndarray, quarter: np.ndarray, height: float = 0.0) -> None:
    """Turn the chord line of each column nose up by *angles* [rad] about its point at x = *quarter* [m], and move the grid up [m]."""
    s = grid[..., 0] - quarter
    grid[..., 0], grid[..., 2] = quarter + s * np.cos(angles), grid[..., 2] - s * np.sin(angles) + height


def _follow(grid: np.ndarray, column: int, angle: float, quarter: float, z: float) -> None:
    """Move an edge of a vertical grid to a chord line at the height *z* [m] with the *angle* [rad] about x = *quarter* [m].

    The other columns move less, down to zero at the other edge.
    """
    s = grid[:, column, 0] - quarter
    move = np.stack([quarter + s * np.cos(angle), grid[:, column, 1], z - s * np.sin(angle)], axis=-1) - grid[:, column]
    share = np.linspace(1.0, 0.0, grid.shape[1])
    grid += move[:, None] * (share if column == 0 else share[::-1])[None, :, None]


def wing_with_winglets(chord: float, start: float, *, incidence: float = 0.0, sideslip: float = 0.0, strips: int = 12, rows: int = 8,
                       washout: float = 0.0, height: float = 0.0) -> dict[str, float]:
    """Return the loads of a wing (span 6 m, chord 1 m) with a vertical plate of 0.6 m at each tip.

    The plate has the root chord *chord* from the station *start* on the tip chord [m] and a tip chord of
    half of it at its middle. The wing has 2 *strips* strips and each plate *strips* / 3. Angles in deg, reference area 6 m^2.
    The twist of the wing falls from zero at the root to minus *washout* [deg] at the tip, about the quarter chord. The
    plate starts *height* [m] above the wing plane, and its lower edge is on the wing.
    """
    row, alpha, beta = 1.0 / rows, *np.radians([incidence, sideslip])
    wing = _plate((0.0, -3.0, 0.0, 1.0), (0.0, 3.0, 0.0, 1.0), 2 * strips, row)
    root, tip = (start, 0.0, chord), (start + 0.25 * chord, 0.6, 0.5 * chord)
    right, left = (_plate((root[0], y, height, chord), (tip[0], y, tip[1] + height, tip[2]), strips // 3, row) for y in (3.0, -3.0))
    if washout or height:
        _turn(wing, -np.radians(washout) * np.abs(wing[0, :, 1]) / 3.0, 0.25)
        for plate in (right, left):
            _follow(plate, 0, -np.radians(washout), 0.25, 0.0)
    grids = [wing, right, left]
    return _loads(grids, alpha, beta, 6.0, _ends(grids, [[(0, -1), (1, 0)], [(0, 0), (2, 0)]]))


def tail_on_fin(chord: float, start: float, *, incidence: float = 0.0, sideslip: float = 0.0, strips: int = 8, rows: int = 8,
                tail_incidence: float = 0.0, height: float = 0.0) -> dict[str, float]:
    """Return the loads of a fin (chord 1 m, span 1.5 m) with a tailplane (semi-span 1.5 m) on its top edge.

    The tailplane has the constant chord *chord* from the station *start* on the top edge [m]. The fin has *strips* strips
    and the tailplane 2 *strips*. Angles in deg, reference area 3 m^2. The tailplane has its own incidence
    *tail_incidence* [deg] about its quarter chord, and it is *height* [m] above the top edge. The fin ends at the tailplane.
    """
    row, alpha, beta = 1.0 / rows, *np.radians([incidence, sideslip])
    grids = [_plate((0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 1.5, 1.0), strips, row),
             _plate((start, -1.5, 1.5, chord), (start, 1.5, 1.5, chord), 2 * strips, row)]
    if tail_incidence or height:
        _turn(grids[1], np.radians(tail_incidence), start + 0.25 * chord, height)
        _follow(grids[0], -1, np.radians(tail_incidence), start + 0.25 * chord, 1.5 + height)
    return _loads(grids, alpha, beta, 3.0, _ends(grids, [[(0, -1), (1, strips)]]))
