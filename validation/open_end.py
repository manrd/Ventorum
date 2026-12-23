# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Compare the loads of round bodies with an open end or a flat front face with a boundary solution.

Run from the repository root::

    python validation/open_end.py

:func:`ventorum.bodies.isolated_loads` uses slender-body theory for a body
alone in the stream. At an open end, or at a separation station, the force
is the slender limit, and the finite-length factor ``k2 - k1`` acts on the
moment about the middle of the body. A flat front face has no transverse
momentum ahead of it. This script solves the potential flow about the same
bodies without a slender-body assumption and compares the loads.

The boundary solution has sources on the skin, with a constant density along
each conical panel and the control point at its middle. This is the base
method in J. L. Hess and R. P. Martin, Improved Solution for Potential Flow
about Arbitrary Axisymmetric Bodies by the Use of a Higher-Order Surface
Source Method, Part 1, NASA CR-134694 (1974),
https://ntrs.nasa.gov/citations/19740025678. The flow at a small angle of
attack is the sum of an axial stream and a cross stream. The density of the
second one changes with the cosine of the angle about the axis. The part of
the pressure that is linear in the angle of attack gives the load of the
skin ahead of the end. Two meshes and their Richardson extrapolation give
the value in the table.

Dead water is behind the end. Its model is a cylinder with the section of the
end and a length of 20 diameters. The solution has no viscosity and no wake.
The flow also stays on the body behind the sharp rim of a front face. A real
flow separates there.

The first row of the table is a closed spheroid. Its moment has a closed form
(H. Lamb, Hydrodynamics, 1932, article 114), so this row shows the error of
the boundary solution. The last rows are bodies with a front face.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.special import ellipe, ellipkm1

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ventorum import FlightCondition  # noqa: E402
from ventorum.bodies import SlenderBody, isolated_loads, lamb_factor  # noqa: E402

#: Mesh count [-] of the coarse mesh, see :func:`meridian`. The fine mesh has two times this number.
MESH = 10

#: Length [end diameters] of the cylinder of dead water.
DEAD_WATER = 20.0

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(6)

#: Bodies with a largest diameter of 1 m: the shape of the nose, the diameter of its front face, the
#: length of the nose, the length of the cylinder, the length of the conical tail and its end diameter
#: [m]. The last value is the separation station divided by the length of a body with a pointed end.
#: A front face of 1 m is the flat end of a cylinder.
BODIES = (
    ("cone", 0.0, 3.0, 0.0, 0.0, 1.0, None),
    ("ogive", 0.0, 2.5, 1.5, 0.0, 1.0, None),
    ("ogive", 0.0, 2.5, 3.5, 0.0, 1.0, None),
    ("elliptic", 0.0, 1.0, 5.0, 0.0, 1.0, None),
    ("elliptic", 0.0, 1.5, 8.5, 0.0, 1.0, None),
    ("ogive", 0.0, 2.0, 4.0, 2.0, 0.6, None),
    ("elliptic", 0.0, 1.5, 3.5, 2.0, 0.5, None),
    ("elliptic", 0.0, 1.0, 4.0, 3.0, 0.0, 0.6),
    ("elliptic", 0.0, 1.0, 4.0, 3.0, 0.0, 0.8),
    ("ogive", 0.3, 2.0, 4.0, 0.0, 1.0, None),
    ("cone", 0.6, 1.0, 7.0, 0.0, 1.0, None),
    ("cone", 1.0, 1.0, 5.0, 0.0, 1.0, None),
)


def ring_velocity(x, r, xi, rho) -> tuple[np.ndarray, np.ndarray]:
    """Return the velocity of source rings at points of the meridian plane, per unit length along the meridian.

    The density of a ring is one (first row), or the cosine of the angle
    from the plane (second row). The integrals over the angle are complete
    elliptic integrals.

    Parameters
    ----------
    x, r : numpy.ndarray
        Axial station and distance from the axis of the points [m].
    xi, rho : numpy.ndarray
        Axial station and radius of the rings [m].

    Returns
    -------
    axial, radial : numpy.ndarray
        Velocity components [-] with the two densities on the first axis.
    """
    # The square of the distance is c - d cos(angle).
    c, d = (x - xi) ** 2 + r**2 + rho**2, 2.0 * r * rho
    near, far = (x - xi) ** 2 + (r - rho) ** 2, c + d
    # The parameter of the second integral can be above one by round-off.
    first, second = ellipkm1(near / far), ellipe(np.minimum(2.0 * d / far, 1.0))
    root = np.sqrt(far)
    # Integrals of cos(k angle) / distance and of cos(k angle) / distance^3.
    i0, j0 = 4.0 * first / root, 4.0 * second / (near * root)
    i1, j1 = (c * i0 - 4.0 * second * root) / d, (c * j0 - i0) / d
    j2 = 2.0 * (c * j1 - i1) / d - j0
    scale = rho / (4.0 * math.pi)
    axial = scale * (x - xi) * np.stack((j0, j1))
    return axial, scale * np.stack((r * j0 - rho * j1, r * j1 - 0.5 * rho * (j0 + j2)))


def skin_speeds(x: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the speed along the meridian at the middle of each panel [-].

    Parameters
    ----------
    x, r : numpy.ndarray
        Nodes of the meridian of a closed body from the nose to the tail [m].

    Returns
    -------
    axial, cross : numpy.ndarray
        Speed in a unit axial stream, and speed in a unit cross stream in the
        plane of this stream. The second one changes with the cosine of the
        angle from the plane.
    """
    dx, dr = np.diff(x), np.diff(r)
    length, n = np.hypot(dx, dr), len(dx)
    tangent, normal = np.array([dx, dr]) / length, np.array([-dr, dx]) / length
    middle = np.array([x[1:] + x[:-1], r[1:] + r[:-1]]) / 2.0
    velocity = np.zeros((2, 2, n, n))

    def add(i, j, t, weight):
        """Add the velocity of the panels j at the points i with the rule t, weight on the unit panel."""
        ring = x[j, None] + t * dx[j, None], r[j, None] + t * dr[j, None]
        for part, value in zip(velocity, ring_velocity(middle[0, i, None], middle[1, i, None], *ring)):
            part[:, i, j] = value @ weight * length[j]

    # A panel close to the point needs more parts. The rule on the own panel has its nodes on both
    # sides of the middle, close to it: the singular parts cancel.
    distance = np.hypot(*(middle[:, :, None] - middle[:, None])) / length
    own = np.eye(n, dtype=bool)
    for pairs, parts in ((distance >= 5.0, 1), ((distance < 5.0) & ~own, 12)):
        start = np.arange(parts)[:, None]
        add(*np.nonzero(pairs), ((start + 0.5 + 0.5 * _NODES) / parts).ravel(), np.tile(0.5 * _WEIGHTS / parts, parts))
    u, weight = np.polynomial.legendre.leggauss(16)
    u = 0.5 * (1.0 + u)
    add(np.arange(n), np.arange(n), np.append(0.5 - 0.5 * u**2, 0.5 + 0.5 * u**2), np.tile(0.5 * weight * u, 2))

    speeds = []
    for k in range(2):
        through = np.einsum("ci,cij->ij", normal, velocity[:, k]) + 0.5 * np.eye(n)
        density = np.linalg.solve(through, -normal[k])
        speeds.append(tangent[k] + np.einsum("ci,cij->ij", tangent, velocity[:, k]) @ density)
    return speeds[0], speeds[1]


def end_loads(x: np.ndarray, r: np.ndarray, stop: int) -> np.ndarray:
    """Return the load of the skin ahead of one node of a closed body, divided by ``rho V^2`` and the angle of attack.

    Parameters
    ----------
    x, r : numpy.ndarray
        Nodes of the meridian from the nose to the tail [m].
    stop : int
        Index of the last node of the loaded skin [-].

    Returns
    -------
    numpy.ndarray
        Normal force [m^2], and moment about x = 0 [m^3], nose up.
    """
    axial, cross = skin_speeds(x, r)
    # The linear part of the pressure is -rho V^2 times the product of the speeds times the cosine.
    dx, dr = np.diff(x), np.diff(r)
    middle, radius = (x[1:] + x[:-1]) / 2.0, (r[1:] + r[:-1]) / 2.0
    load = (math.pi * radius * axial * cross)[:stop]
    return np.array([load @ dx[:stop], -load @ (middle * dx + radius * dr)[:stop]])


def _cosine(start: float, end: float, n: int) -> np.ndarray:
    """Return n + 1 cosine-spaced points."""
    return start + 0.5 * (end - start) * (1.0 - np.cos(np.linspace(0.0, math.pi, n + 1)))


def meridian(shape: str, front: float, nose: float, middle: float, tail: float, end: float,
             mesh: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the nodes of the skin of a body with a largest diameter of 1 m, without its front face.

    Parameters
    ----------
    shape : {"cone", "ogive", "elliptic"}
        Shape of the nose. The ogive is a circular arc with the slope zero at its base.
    front : float
        Diameter of the front face [m]. The nose grows from this diameter with the same shape.
    nose, middle, tail : float
        Lengths of the nose, of the cylinder and of the conical tail [m].
    end : float
        Diameter of the end of the tail [m].
    mesh : int
        Mesh count [-]. The nose and the tail have 3 times, the cylinder 4 times this number of panels.

    Returns
    -------
    x, r : numpy.ndarray
        Axial stations and radii [m].
    """
    x = _cosine(0.0, nose, 3 * mesh)
    u = 1.0 - x / nose
    if shape == "cone":
        r = 0.5 * (1.0 - u)
    elif shape == "ogive":
        arc = nose**2 + 0.25
        r = np.sqrt(arc**2 - (nose * u) ** 2) + 0.5 - arc
    else:
        r = 0.5 * np.sqrt((1.0 - u) * (1.0 + u))
    r[0] = 0.0
    r = 0.5 * front + (1.0 - front) * r
    if middle:
        x = np.append(x, _cosine(nose, nose + middle, 4 * mesh)[1:])
        r = np.append(r, np.full(4 * mesh, 0.5))
    if tail:
        stations = _cosine(0.0, 1.0, 3 * mesh)[1:]
        x = np.append(x, nose + middle + tail * stations)
        r = np.append(r, 0.5 + 0.5 * (end - 1.0) * stations)
    return x, r


def with_front_face(x: np.ndarray, r: np.ndarray, mesh: int) -> tuple[np.ndarray, np.ndarray]:
    """Add a flat face between the axis and the first node. A pointed nose stays the same."""
    radii = _cosine(0.0, r[0], 2 * mesh)[:-1] if r[0] > 0.0 else r[:0]
    return np.concatenate((np.full(len(radii), x[0]), x)), np.concatenate((radii, r))


def with_dead_water(x: np.ndarray, r: np.ndarray, mesh: int, length: float = DEAD_WATER) -> tuple[np.ndarray, np.ndarray]:
    """Add the cylinder of dead water behind the last node, with a closed end."""
    diameter = 2.0 * r[-1]
    stations = x[-1] + length * diameter * np.linspace(0.0, 1.0, 5 * mesh + 1)[1:] ** 1.6
    angle = np.linspace(0.0, 0.5 * math.pi, 2 * mesh + 1)[1:]
    closure = r[-1] * np.cos(angle)
    closure[-1] = 0.0
    return (np.concatenate((x, stations, stations[-1] + 2.0 * diameter * np.sin(angle))),
            np.concatenate((r, np.full(len(stations), r[-1]), closure)))


def _extrapolated(load: Callable[[int], np.ndarray], mesh: int) -> np.ndarray:
    """Return the Richardson extrapolation of *load* from two meshes. The error is of the first order."""
    return 2.0 * load(2 * mesh) - load(mesh)


def boundary_loads(row: tuple, mesh: int = MESH, length: float = DEAD_WATER) -> np.ndarray:
    """Return the load ahead of the end of one row of :data:`BODIES`, as :func:`end_loads`."""
    *shape, station = row

    def load(count):
        x, r = meridian(*shape, count)
        if station is not None:
            # End the body on the straight line between two nodes.
            cut = station * x[-1]
            keep = x < cut - 1e-9
            x, r = np.append(x[keep], cut), np.append(r[keep], np.interp(cut, x, r))
        x, r = with_front_face(x, r, count)
        return end_loads(*with_dead_water(x, r, count, length), len(x) - 1)

    return _extrapolated(load, mesh)


def _slender(body: SlenderBody) -> np.ndarray:
    """Return the load of ``isolated_loads`` as :func:`end_loads` does."""
    alpha = 1e-4
    condition = FlightCondition(alpha=alpha)
    load = isolated_loads(body, condition, 1.0, 1.0, 1.0)
    return np.array([load.force[2], load.moment[1]]) / (condition.rho * condition.V_inf**2 * alpha)


def compare(bodies: tuple = BODIES, mesh: int = MESH) -> list[dict]:
    """Return one record per body, with a closed spheroid of fineness 8 as the first one.

    ``lift`` is the normal force of the boundary solution divided by the
    slender limit [-] (NaN for the closed body). ``moment`` and ``code`` are
    the slopes of the moment coefficient about the middle of the body
    [1/rad] of the boundary solution and of ``isolated_loads``, with the
    largest section area and the length of the body.
    """
    def spheroid(count):
        angle = np.linspace(0.0, math.pi, 12 * count + 1)
        return end_loads(-4.0 * np.cos(angle), np.append(0.5 * np.sin(angle[:-1]), 0.0), 12 * count)

    def record(name, body, reference, area):
        # The moments about the middle of the body.
        code, centre, scale = _slender(body), 0.5 * (body.x[0] + body.x[-1]), 2.0 / (0.25 * math.pi * body.length)
        return dict(name=name, fineness=body.fineness(), lift=reference[0] / area,
                    moment=scale * (reference[1] + centre * reference[0]), code=scale * (code[1] + centre * code[0]))

    closed = SlenderBody([-4.0, 0.0, 4.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], profile="spheroid")
    rows = [record("closed spheroid", closed, _extrapolated(spheroid, mesh), math.nan)]
    for row in bodies:
        shape, front, nose, middle, tail, end, station = row
        x, r = meridian(*row[:-1], 2 * mesh)
        cut = None if station is None else station * x[-1]
        parts = [f"front face {front:g} D"] if front else []
        if front < 1.0:
            parts.append(f"{shape} nose {nose:g}")
        cylinder = middle if front < 1.0 else nose + middle
        if cylinder:
            parts.append(f"cylinder {cylinder:g}")
        if tail:
            parts.append(f"conical tail {tail:g} to {end:g} D" if end else f"pointed tail {tail:g}")
        if cut is not None:
            parts.append(f"separation at {100.0 * station:g} %")
        body = SlenderBody(x, 2.0 * r, 2.0 * r, separation_x=cut)
        rows.append(record(", ".join(parts), body, boundary_loads(row, mesh), float(body.area(x[-1] if cut is None else cut))))
    return rows


def table(rows: list[dict]) -> str:
    """Return the Markdown table of the records of :func:`compare`."""
    lines = ["| Body, lengths in diameters | Fineness | $k_2-k_1$ | Lift / slender limit "
             "| Moment, boundary solution [1/rad] | Moment, `isolated_loads` [1/rad] | Difference |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        lift = "no lift" if math.isnan(row["lift"]) else f"{row['lift']:.3f}"
        # The sum with zero removes the sign of a rounded zero.
        difference = round(100.0 * (row["code"] / row["moment"] - 1.0), 1) + 0.0
        lines.append(f"| {row['name']} | {row['fineness']:.1f} | {lamb_factor(row['fineness']):.3f} | {lift} "
                     f"| {row['moment']:+.3f} | {row['code']:+.3f} | {difference:+.1f} % |")
    return "\n".join(lines)


def main() -> int:
    """Print the table."""
    print(table(compare()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
