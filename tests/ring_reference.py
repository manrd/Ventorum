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
    """Vortex rings on point grids of shape (chordwise + 1, spanwise + 1, 3) [m], with a straight wake along the free stream."""

    def __init__(self, grids: list[np.ndarray], velocity: np.ndarray) -> None:
        self.velocity = np.asarray(velocity, dtype=float)
        self.wake = self.velocity / np.linalg.norm(self.velocity)
        corners, points, normals, last = [[], [], [], []], [], [], []
        for grid in grids:
            # The rings start at one quarter of each panel. The last one ends at the trailing edge, and the wake goes on.
            ring = np.concatenate([grid[:-1] + 0.25 * (grid[1:] - grid[:-1]), grid[-1:]])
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


def _loads(grids: list[np.ndarray], alpha: float, beta: float, area: float = 3.0) -> dict[str, float]:
    """Return ``CL``, ``CY`` and ``CDi`` [-] in wind axes for a speed of 1 m/s (angles in rad, reference *area* in m^2).

    ``CL`` and ``CY`` come from the near field, ``CDi`` from the Trefftz plane.
    """
    velocity = np.array([np.cos(alpha) * np.cos(beta), -np.sin(beta), np.sin(alpha) * np.cos(beta)])
    lattice = RingLattice(grids, velocity)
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
