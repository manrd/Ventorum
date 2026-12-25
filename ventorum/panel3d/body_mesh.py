# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Closed quadrilateral surface meshes of slender bodies for the 3D panel method.

The body input is :class:`ventorum.bodies.SlenderBody`: elliptic sections
normal to a local x axis, with full width and height, an optional centreline
offset, a body frame (position, roll, pitch, yaw, mirror) and a profile
("linear" or "spheroid"). The builder lays rings of section nodes along the
axis and joins neighbour rings with quadrilateral panels. Every panel is a
plane quad or triangle with outward corner order. The panels carry the kind
"body" on the lateral surface and "base" on a flat end, so no body edge is a
lifting trailing edge and the surface gradient cuts only at the flat ends.

Axial stations
--------------
The base distribution is a cosine (clustered at the nose and the tail) or a
uniform distribution over the body length, with ``n_rings`` intervals. The
stations of the body input are always kept, because the width and the height
are only piecewise linear between them, except that stations closer than
``_STATION_MERGE_REL`` times the body length are merged into one ring. Such
a band has an axial length far below its circumferential size (an aspect
ratio above 1e7 for a gap of 1e-9 of the length), and its influence matrix
amplifies round-off. The first and the last station are always kept. So a
body with many input stations gets at least one ring per station, and
``n_rings`` counts the base intervals only. Next to a pointed end, an interval
of the zone where the section still grows away from the tip is split while
its aspect ratio is above ``_TIP_BAND_ASPECT``: at a cone tip the cosine step
shrinks like 1 / n while the circumference shrinks like 1 / n, and without
the split the last rings would be very long and thin.

Circumferential nodes
---------------------
Each ring has ``n_circ`` panels around the full section, with equal arc
length on the ellipse. Equal arc length keeps the panel aspect ratio of a
wide, shallow section bounded. An even count keeps the section symmetric
about its two axes, so the panel layout of a symmetric body is symmetric too
and a closed body in uniform flow gives exactly zero lift.

Closure of the ends
-------------------
A pointed end (zero width and height at the end station) is not closed by a
pole fan; this is a choice of this mesher. A pole fan whose panels have a
positive area gives a regular panel system. Only a mesh with zero-area
panels at the pole (a ring of zero radius fanned to the pole) makes the
system singular. A sequence of rings with geometric size fractions
(``_CAP_FRACTIONS``) follows the body shape toward the tip, and a flat disk
of triangles closes the smallest ring. The disk is small enough for its
stagnation pressure to match the exact tip value. A blunt end (positive
section at the end station) is closed by a flat base disk at that station
with n_base rings at the radius fractions cos(pi i / (2 n_base)), clustered
at the rim, and a fan of triangles at the centre. The surface gradient cuts
the rim, so a single fan cannot carry a radial change of the doublet: its
panels keep the stagnation pressure and give a false thrust of about q times
the base area. All disks carry the kind "base".

Half mesh
---------
A body whose plane of symmetry is y = 0 (position y zero, zero roll and yaw,
no mirror) can be meshed as its right half, open on y = 0, with ``half=True``.
The solver mirrors it. A body off the centreline, rolled, yawed or mirrored
uses the full mesh.

Published sources
-----------------
* Hess, J. L. and Smith, A. M. O., 1967, Calculation of potential flow about
  arbitrary bodies, Progress in Aeronautical Sciences, Vol. 8, pp. 1-138
  (panel layout of closed bodies).
* Lamb, H., 1932, Hydrodynamics, 6th edition, Cambridge University Press,
  articles 105 and 114 (exact potential flow around spheroids and
  ellipsoids, inertia coefficients), used through
  :mod:`ventorum.reference.analytic3d`.
"""

from __future__ import annotations

import math

import numpy as np

from ventorum.bodies.aerodynamics import lamb_factor
from ventorum.bodies.geometry import SlenderBody, validate_body
from ventorum.core.errors import InputError
from ventorum.panel3d.mesh import PanelMesh

__all__ = ["BODY_MIN_BASE_RINGS", "BODY_MIN_N_CIRC", "BODY_MIN_N_RINGS", "BODY_N_CIRC", "BODY_N_RINGS", "mesh_body"]

#: Default circumferential panels of a full body ring [-]. Chosen by a
#: convergence study of the Munk moment and the enclosed volume (see the
#: theory page): the 32 x 32 default mesh keeps the spheroid Munk moment
#: error below 1 % of the exact Lamb value (validation/panel3d_body_mesh.py
#: measures the fineness range; tests/test_panel3d_body_mesh.py checks a
#: spheroid of fineness 8).
BODY_N_CIRC = 32
#: Default axial base intervals of the cosine station distribution [-].
BODY_N_RINGS = 32
#: Smallest body mesh counts [-] that the 3D panel solver accepts in its
#: settings panel_body_n_rings and panel_body_n_circ. Below 16
#: circumferential panels or 4 axial base intervals the measured spheroid
#: Munk moment error leaves the band of the coarse mesh rule (above about 5 %
#: at 12 panels or 3 intervals). mesh_body itself accepts smaller counts.
BODY_MIN_N_RINGS = 4
BODY_MIN_N_CIRC = 16
#: Smallest number of radial base rings [-] of the flat disk at a blunt end.
#: The disk has max(BODY_MIN_BASE_RINGS, n_rings // 2) rings at the radius
#: fractions cos(pi i / (2 n_base)), clustered at the rim. A one-panel fan
#: cannot carry a radial variation of the doublet, so its panels kept the
#: stagnation pressure and gave a false thrust of about q times the base area.
BODY_MIN_BASE_RINGS = 8
#: Samples of the ellipse parameter for the equal-arc-length nodes [-].
_ARC_SAMPLES = 2048
#: Section size fractions of the rounded closure rings at a pointed end,
#: from the last regular ring to the tiny flat disk. A geometric sequence
#: keeps the aspect ratio of every closure band at about n_circ / (2 pi).
#: The disk at 1 / 16 is small enough for its stagnation pressure to match
#: the exact tip value.
_CAP_FRACTIONS = (0.5, 0.25, 0.125, 0.0625)
#: Band aspect ratio (axial length over the smallest circumferential edge)
#: above which an interval of the tip zone is split [-]. The panels of a
#: cosine ring mesh have an aspect ratio of about n_circ / (2 pi) anyway, so
#: this limit only refines cone-like tips, where the axial step would
#: otherwise grow much faster than the shrinking circumference.
_TIP_BAND_ASPECT = 10.0
#: Largest number of splits of the tip intervals of one mesh [-].
_TIP_SPLIT_LIMIT = 40
#: Accepted axial distributions.
_SPACING_OPTIONS = ("cosine", "uniform")
#: Relative tolerance [-] that decides a plateau of the section size.
_SIZE_PLATEAU = 1e-9
#: Smallest station spacing as a fraction of the body length [-]. Two
#: stations closer than this are merged into one ring. A band below 1e-6 of
#: the body length has an aspect ratio above about 1e4 at the default ring
#: count (the axial step is far below the circumferential edge) and gives
#: near-degenerate panels that amplify round-off in the influence matrix.
_STATION_MERGE_REL = 1e-6


def _section_axes(body: SlenderBody, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the section semi-axes [m] and the centre offset [m] at stations x [m].

    Parameters
    ----------
    body : SlenderBody
        Body definition.
    x : numpy.ndarray
        Local axial stations [m] between the first and the last station.

    Returns
    -------
    tuple of numpy.ndarray
        Semi-axis along the local y axis [m], semi-axis along the local z
        axis [m] and centre offset along the local z axis [m], each of
        shape (len(x),). The "spheroid" profile uses the exact spheroid
        section; the "linear" profile interpolates the station table.
    """
    x = np.asarray(x, dtype=float)
    if body.profile == "spheroid":
        radius_mid = 0.5 * float(body.width[1])
        centre = 0.5 * (float(body.x[-1]) + float(body.x[0]))
        half = 0.5 * (float(body.x[-1]) - float(body.x[0]))
        u = np.clip((x - centre) / half, -1.0, 1.0)
        radius = radius_mid * np.sqrt(np.maximum(1.0 - u * u, 0.0))
        z = np.zeros_like(x)
        if body.centerline_z is not None:
            z = np.full_like(x, float(body.centerline_z[0]))
        return radius, radius.copy(), z
    a = 0.5 * np.interp(x, body.x, body.width)
    b = 0.5 * np.interp(x, body.x, body.height)
    z = np.zeros_like(x)
    if body.centerline_z is not None:
        z = np.interp(x, body.x, body.centerline_z)
    return a, b, z


def _ellipse_angles(a: float, b: float, n: int, half: bool) -> np.ndarray:
    """Return the parameter angles [rad] of equal-arc-length ring nodes.

    Parameters
    ----------
    a : float
        Semi-axis along the local y axis [m], positive.
    b : float
        Semi-axis along the local z axis [m], positive.
    n : int
        Circumferential panels of the full ring [-].
    half : bool
        True for the right half of the ring (y >= 0), which has n / 2
        panels and n / 2 + 1 nodes from the bottom to the top of the
        section.

    Returns
    -------
    numpy.ndarray
        Parameter angles [rad] of the ring nodes, in increasing order. The
        full ring has n nodes from 0 to 2 pi (the last one excluded); the
        half ring has n / 2 + 1 nodes from -pi / 2 to pi / 2.
    """
    if half:
        t_lo, t_hi = -0.5 * math.pi, 0.5 * math.pi
    else:
        t_lo, t_hi = 0.0, 2.0 * math.pi
    t = np.linspace(t_lo, t_hi, _ARC_SAMPLES + 1)
    points = np.column_stack([a * np.cos(t), b * np.sin(t)])
    segment = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(segment)))
    count = n // 2 + 1 if half else n
    target = float(cumulative[-1]) * np.arange(count, dtype=float) / float(n // 2 if half else n)
    return np.interp(target, cumulative, t)


def _ellipse_perimeter(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return the perimeter [m] of ellipses with semi-axes a and b [m].

    Uses the Ramanujan approximation, with a relative error below 1e-9 for
    the section ratios of the bodies (it is exact for a circle).

    Parameters
    ----------
    a, b : numpy.ndarray
        Semi-axes [m], positive.

    Returns
    -------
    numpy.ndarray
        Perimeter [m] of each ellipse.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.pi * (3.0 * (a + b) - np.sqrt((3.0 * a + b) * (a + 3.0 * b)))


def _merge_near_stations(stations: np.ndarray, tolerance: float) -> np.ndarray:
    """Return sorted stations [m] with near-coincident stations merged.

    The first and the last station are always kept. An interior station is
    dropped when it is no more than *tolerance* [m] from the previous kept
    station or from the last station.

    Parameters
    ----------
    stations : numpy.ndarray
        Stations [m] in any order.
    tolerance : float
        Smallest kept spacing [m], non-negative.

    Returns
    -------
    numpy.ndarray
        Increasing stations [m].
    """
    values = np.unique(np.asarray(stations, dtype=float))
    if values.size <= 2:
        return values
    keep = [float(values[0])]
    for value in values[1:-1]:
        value = float(value)
        if value - keep[-1] <= tolerance:
            continue
        if float(values[-1]) - value <= tolerance:
            continue
        keep.append(value)
    keep.append(float(values[-1]))
    return np.asarray(keep, dtype=float)


#: Least fineness [-] in the scale of the corner sum (:func:`_body_corners`). A
#: sphere has no Munk moment, so the relative error of a body near a sphere has
#: no limit. This value keeps the sum finite.
_CORNER_SUM_MIN_FINENESS = 1.2


def _corner_turns(body: SlenderBody) -> tuple[np.ndarray, np.ndarray]:
    """Return the corners at each inner station of a body with straight lines between its stations [rad].

    A corner is the turn of a generator from one segment to the next one, the
    largest at the side, at the top and at the bottom of the body. The rim of
    a blunt end is not at an inner station.

    Parameters
    ----------
    body : SlenderBody
        Body definition [m].

    Returns
    -------
    tuple of (numpy.ndarray, numpy.ndarray)
        The largest convex corner (a turn toward the axis) and the largest
        concave corner (a turn away from it) at each inner station [rad].
    """
    zero, a, b = np.zeros(len(body.x)), 0.5 * body.width, 0.5 * body.height
    centre = zero if body.centerline_z is None else body.centerline_z
    convex, concave = np.zeros(len(body.x) - 2), np.zeros(len(body.x) - 2)
    # Local y and z [m] of each generator, and the y and z parts of its outward direction.
    for y, z, outward in ((a, centre, (1.0, 0.0)), (zero, centre + b, (0.0, 1.0)), (zero, centre - b, (0.0, -1.0))):
        direction = np.column_stack([np.diff(body.x), np.diff(y), np.diff(z)])
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        before, after = direction[:-1], direction[1:]
        turn = np.arctan2(np.linalg.norm(np.cross(before, after), axis=1), np.sum(before * after, axis=1))
        inward = (after - before)[:, 1:] @ np.array(outward) < 0.0
        convex = np.maximum(convex, np.where(inward, turn, 0.0))
        concave = np.maximum(concave, np.where(inward, 0.0, turn))
    return convex, concave


def _body_corners(body: SlenderBody, n_rings: int, n_circ: int) -> dict[str, float]:
    """Return what the trust rules of a body mesh read of the corners of a body with straight lines.

    At a convex corner with the turn d [rad] the exact speed grows like
    s^(-d / (pi + d)) with the distance s to the corner. The error of the
    load on a panel ring near the corner thus goes like d^2 l^q with
    q = (pi - d) / (pi + d) and the axial length l of the ring. Each convex
    corner adds (d / 45 deg)^2 (A / A_max) (l / D)^q to a sum, with
    the area A [m^2] and the equivalent diameter D [m] of the section at the
    corner. The ring is the longest one that is not farther from the corner
    than its own length, so a short ring at the corner does not hide a long
    one behind it. At a concave corner (the start of a flare, the end of a
    rear step) the exact speed is zero, and the error of the load is small.

    The sum is for a relative error of the Munk moment. This moment goes like
    the apparent-mass difference k2 - k1 [-], which is small for a short body.
    ``corner_sum`` is thus the sum over k2 - k1 of a spheroid with the
    fineness of the body (H. Lamb, Hydrodynamics, 1932, article 114). The
    fineness is the length over the equivalent diameter of the largest
    section, and at least :data:`_CORNER_SUM_MIN_FINENESS`.

    Parameters
    ----------
    body : SlenderBody
        Body definition [m].
    n_rings : int
        Base intervals of the axial station distribution of the mesh [-].
    n_circ : int
        Circumferential panels of a full ring [-].

    Returns
    -------
    dict
        ``corner_deg`` and ``concave_deg``: the largest convex and the largest
        concave corner [deg]. ``corner_sum``: the sum over the convex corners
        over k2 - k1 [-]. All are zero for a spheroid.
    """
    if body.profile == "spheroid" or len(body.x) < 3:
        return {"corner_deg": 0.0, "concave_deg": 0.0, "corner_sum": 0.0}
    convex, concave = _corner_turns(body)
    rings = _ring_stations(body, n_rings, n_circ, "cosine")[0]
    rings = np.unique(np.concatenate([[body.x[0]], rings, [body.x[-1]]]))
    start, end, corner = rings[:-1], rings[1:], body.x[1:-1, None]
    gap = np.maximum(np.maximum(start - corner, corner - end), 0.0)
    # The splits of the tip zones make equal distances, so the comparison needs a margin for round-off.
    length = np.max(np.where(gap <= (end - start) * (1.0 + 1e-9), end - start, 0.0), axis=1)
    area, largest = body.width[1:-1] * body.height[1:-1], np.max(body.width * body.height)
    order = (np.pi - convex) / (np.pi + convex)
    parts = (convex / np.radians(45.0)) ** 2 * area / largest * (length / np.sqrt(area)) ** order
    couple = lamb_factor(max(body.length / math.sqrt(largest), _CORNER_SUM_MIN_FINENESS))
    return {"corner_deg": float(np.degrees(np.max(convex))), "concave_deg": float(np.degrees(np.max(concave))),
            "corner_sum": float(np.sum(parts)) / couple}


def _pointed_ends(body: SlenderBody) -> tuple[bool, bool]:
    """Return True for each end (nose, tail) whose end section is a point.

    An end with zero width and height is pointed: the mesh closes it with
    closure rings and a tiny disk. An end with a positive width and height
    is blunt: the mesh closes it with a flat base disk at the end station.
    The test reads the given dimensions of the end stations. The computed
    radius at a tip of a spheroid has round-off (about 1e-8 times the
    diameter), so it is not always zero.

    Parameters
    ----------
    body : SlenderBody
        Body definition [m].

    Returns
    -------
    tuple of (bool, bool)
        Pointed flags of the nose (first station) and of the tail (last
        station).

    Raises
    ------
    InputError
        If an end section has one zero semi-axis (it collapses to a line).
    """
    pointed = []
    for width, height in ((body.width[0], body.height[0]), (body.width[-1], body.height[-1])):
        if width == 0.0 and height == 0.0:
            pointed.append(True)
        elif width == 0.0 or height == 0.0:
            raise InputError(
                f"Body {body.name!r}: the section at the end has one zero semi-axis "
                "(it collapses to a line), so the ring is degenerate. Use a positive "
                "width and height there, or a pointed end with both zero."
            )
        else:
            pointed.append(False)
    return pointed[0], pointed[1]


def _axial_stations(body: SlenderBody, n_rings: int, spacing: str) -> tuple[np.ndarray, bool, bool]:
    """Return the ring stations [m] and the pointed flags of the two ends.

    Parameters
    ----------
    body : SlenderBody
        Body definition.
    n_rings : int
        Base intervals of the cosine or uniform distribution [-].
    spacing : str
        "cosine" or "uniform".

    Returns
    -------
    tuple
        Ring stations [m], increasing, and two flags: True when the nose or
        the tail is pointed. A pointed end station is removed, because the
        closure rings follow the body shape toward the tip. The stations of
        the body input are kept.
    """
    x0, x1 = float(body.x[0]), float(body.x[-1])
    k = np.arange(n_rings + 1, dtype=float)
    if spacing == "cosine":
        s = 0.5 * (1.0 - np.cos(np.pi * k / float(n_rings)))
    else:
        s = k / float(n_rings)
    stations = x0 + (x1 - x0) * s
    # Snap a base station to a body station at the same place. The cosine
    # value at a half interval is not exactly 0.5, and two rings 1e-16 m
    # apart would make overlapping panels.
    stations_at = np.asarray(body.x, dtype=float)
    for value in stations_at:
        stations[np.abs(stations - value) <= 1e-9 * max(x1 - x0, 1.0)] = value
    stations = _merge_near_stations(
        np.concatenate([stations, stations_at[1:-1]]),
        _STATION_MERGE_REL * (x1 - x0),
    )
    pointed = _pointed_ends(body)
    if pointed[0]:
        stations = stations[stations > x0]
    if pointed[1]:
        stations = stations[stations < x1]
    if stations.size < 2:
        raise ValueError(
            f"n_rings={n_rings} gives fewer than two rings for body {body.name!r}; "
            "increase n_rings."
        )
    return stations, pointed[0], pointed[1]


def _refine_tip_bands(body: SlenderBody, stations: np.ndarray, n_circ: int) -> np.ndarray:
    """Split the intervals of the tip zones while their aspect ratio is high.

    The tip zone of an end holds the intervals where the section still grows
    away from the tip (until the first plateau or maximum). The band aspect
    ratio is the axial length over the smallest circumferential edge of its
    two rings (equal-arc-length rings have edges of about the perimeter over
    ``n_circ``). A split adds the middle station of the worst interval. The
    cosine distribution clusters like 1 / n at a rounded tip but like
    1 / n^2 at a cone tip, and the circumference shrinks like 1 / n, so a
    cone tip needs the extra rings.

    Parameters
    ----------
    body : SlenderBody
        Body definition.
    stations : numpy.ndarray
        Ring stations [m], increasing, without the pointed end stations.
    n_circ : int
        Circumferential panels of a full ring [-].

    Returns
    -------
    numpy.ndarray
        Refined ring stations [m], increasing.
    """
    for _ in range(_TIP_SPLIT_LIMIT):
        a, b, _ = _section_axes(body, stations)
        size = np.maximum(a, b)
        edge = _ellipse_perimeter(a, b) / float(n_circ)
        aspect = np.diff(stations) / np.minimum(edge[:-1], edge[1:])
        zone = []
        grow = np.diff(size)
        j = 0
        while j < grow.size and grow[j] > _SIZE_PLATEAU * max(float(size[j]), 1e-300):
            zone.append(j)
            j += 1
        j = grow.size - 1
        while j >= 0 and -grow[j] > _SIZE_PLATEAU * max(float(size[j + 1]), 1e-300):
            zone.append(j)
            j -= 1
        if not zone:
            break
        worst = max(zone, key=lambda k: aspect[k])
        if aspect[worst] <= _TIP_BAND_ASPECT:
            break
        stations = np.insert(stations, worst + 1, 0.5 * (stations[worst] + stations[worst + 1]))
    return stations


def _cap_stations(body: SlenderBody, x_tip: float, x_near: float) -> list[float]:
    """Return the stations of the rounded closure rings at a pointed end.

    The section size at a station is the larger semi-axis over the larger
    semi-axis of the ring at *x_near*. Each closure ring has one of the
    fractions of ``_CAP_FRACTIONS``, solved by bisection on the body shape
    between the tip and *x_near*. A cone and a rounded tip both stay on the
    body surface.

    Parameters
    ----------
    body : SlenderBody
        Body definition.
    x_tip : float
        Local axial station [m] of the pointed tip.
    x_near : float
        Local axial station [m] of the last regular ring.

    Returns
    -------
    list of float
        Stations [m] of the closure rings.
    """
    a_near, b_near, _ = _section_axes(body, np.array([x_near]))
    lo, hi = min(x_tip, x_near), max(x_tip, x_near)
    tip_first = x_tip < x_near

    def excess(x: float, fraction: float) -> float:
        a, b, _ = _section_axes(body, np.array([x]))
        return max(a[0] / a_near[0], b[0] / b_near[0]) - fraction

    out = []
    for fraction in _CAP_FRACTIONS:
        left, right = lo, hi
        for _ in range(60):
            mid = 0.5 * (left + right)
            positive = excess(mid, fraction) > 0.0
            # From the tip to the middle of the body the section grows: with
            # the tip first the excess grows with x, else it falls.
            if positive == tip_first:
                right = mid
            else:
                left = mid
        out.append(0.5 * (left + right))
    return out


def _ring_stations(body: SlenderBody, n_rings: int, n_circ: int, spacing: str) -> tuple[np.ndarray, int, int]:
    """Return all ring stations [m] of a body mesh, with the closure rings of its pointed ends.

    Parameters
    ----------
    body : SlenderBody
        Body definition.
    n_rings : int
        Base intervals of the axial station distribution [-].
    n_circ : int
        Circumferential panels of a full ring [-].
    spacing : str
        "cosine" or "uniform".

    Returns
    -------
    tuple
        Local ring stations [m], increasing, and the number of closure rings
        [-] at the nose and at the tail (zero at a blunt end).

    Raises
    ------
    InputError
        If a section between the ends collapses to a line.
    """
    stations, nose_pointed, tail_pointed = _axial_stations(body, n_rings, spacing)
    a_sec, b_sec, _ = _section_axes(body, stations)
    bad = np.flatnonzero((a_sec == 0.0) | (b_sec == 0.0))
    if bad.size:
        j = int(bad[0])
        raise InputError(
            f"Body {body.name!r}: the section at x = {stations[j]:g} m collapses to a "
            "line (one zero semi-axis), so the ring is degenerate."
        )
    stations = _refine_tip_bands(body, stations, n_circ)
    first, last = float(stations[0]), float(stations[-1])
    caps = []
    if nose_pointed:
        caps.extend(_cap_stations(body, float(body.x[0]), stations[0]))
    if tail_pointed:
        caps.extend(_cap_stations(body, float(body.x[-1]), stations[-1]))
    if caps:
        stations = _merge_near_stations(
            np.concatenate([stations, np.asarray(caps, dtype=float)]),
            _STATION_MERGE_REL * (float(body.x[-1]) - float(body.x[0])),
        )
    return stations, int(np.count_nonzero(stations < first)), int(np.count_nonzero(stations > last))


def _half_supported(body: SlenderBody) -> bool:
    """Return True when the plane of symmetry of the body is y = 0."""
    return (
        float(body.position[1]) == 0.0
        and float(body.roll) == 0.0
        and float(body.yaw) == 0.0
        and not bool(body.mirror_y)
    )


def mesh_body(
    body: SlenderBody,
    n_rings: int = BODY_N_RINGS,
    n_circ: int = BODY_N_CIRC,
    *,
    spacing: str = "cosine",
    half: bool = False,
    n_base: int | None = None,
    _stations: np.ndarray | None = None,
) -> PanelMesh:
    """Build a closed quadrilateral mesh of one slender body.

    Parameters
    ----------
    body : SlenderBody
        Body definition. Its frame (position, roll, pitch, yaw, mirror [rad]
        and [m]) places the rings in geometry axes.
    n_rings : int
        Base intervals of the axial station distribution [-]. The stations
        of the body input are kept in addition, and the tip zones can get
        more rings (see the module notes).
    n_circ : int
        Circumferential panels of a full ring [-]. An even count keeps the
        symmetry of the section. A half mesh needs an even count.
    spacing : str
        "cosine" (default, clusters the rings at the nose and the tail) or
        "uniform" in x.
    half : bool
        True keeps only the right half (y >= 0), open on the plane y = 0.
        The body must be symmetric about that plane (position y zero, zero
        roll and yaw, no mirror).
    n_base : int or None
        Radial rings [-] of the flat disk at a blunt end, at least 2. None
        (default) gives ``max(BODY_MIN_BASE_RINGS, n_rings // 2)``. A
        pointed end does not use it.

    Returns
    -------
    PanelMesh
        Closed mesh (open only on y = 0 for a half mesh) with outward
        panels, no wake edges, kind "body" on the lateral surface and "base"
        on the flat end disks, strip index -1 and chord index -1 for every
        panel.

    Raises
    ------
    InputError
        If the body has a section that collapses to a line, or if a half
        mesh is requested for a body that is not symmetric about y = 0.
    ValueError
        For bad counts or an unknown spacing.

    Notes
    -----
    A pointed end is closed by a tiny flat disk and a few rings that follow
    the body shape, not by a pole fan (see the module notes). The enclosed
    volume converges to :meth:`ventorum.bodies.SlenderBody.volume` from
    inside the body, because the flat panels lie inside the curved surface.
    The private argument *_stations* gives all local ring stations [m] (with
    the closure rings) in place of the station rule: the body alone on the
    ring stations of a wing-body mesh.
    """
    validate_body(body)
    n_rings = int(n_rings)
    n_circ = int(n_circ)
    if n_rings < 1:
        raise ValueError(f"n_rings must be at least 1, got {n_rings}.")
    if n_circ < 3:
        raise ValueError(f"n_circ must be at least 3, got {n_circ}.")
    if spacing not in _SPACING_OPTIONS:
        raise ValueError(f"Unknown spacing {spacing!r}; use 'cosine' or 'uniform'.")
    half = bool(half)
    if half and not _half_supported(body):
        raise InputError(
            f"Body {body.name!r} is not symmetric about y = 0 (position y, roll, yaw "
            "or mirror), so it has no half mesh; use the full mesh."
        )
    if half and n_circ % 2:
        raise ValueError(f"A half body mesh needs an even n_circ, got {n_circ}.")
    n_base = max(BODY_MIN_BASE_RINGS, n_rings // 2) if n_base is None else int(n_base)
    if n_base < 2:
        raise ValueError(f"n_base must be at least 2, got {n_base}.")

    if _stations is None:
        stations, _, _ = _ring_stations(body, n_rings, n_circ, spacing)
    else:
        stations = np.asarray(_stations, dtype=float)
    nose_pointed, tail_pointed = _pointed_ends(body)
    a_sec, b_sec, z_sec = _section_axes(body, stations)

    origin, axes = body._frame()
    n_ring_nodes = n_circ // 2 + 1 if half else n_circ
    n_band = n_circ // 2 if half else n_circ
    rings = np.empty((stations.size, n_ring_nodes, 3))
    for j in range(stations.size):
        angles = _ellipse_angles(float(a_sec[j]), float(b_sec[j]), n_circ, half)
        local = np.column_stack([
            np.full(angles.size, stations[j]),
            a_sec[j] * np.cos(angles),
            z_sec[j] + b_sec[j] * np.sin(angles),
        ])
        rings[j] = local @ axes.T + origin

    def node(j: int, k: int) -> int:
        """Index of ring node k of ring j."""
        return j * n_ring_nodes + (k % n_ring_nodes)

    panels: list[list[int]] = []
    kinds: list[str] = []
    for j in range(stations.size - 1):
        for k in range(n_band):
            panels.append([node(j, k), node(j, k + 1), node(j + 1, k + 1), node(j + 1, k)])
            kinds.append("body")

    node_station = np.repeat(np.arange(stations.size, dtype=np.int64), n_ring_nodes)
    centres: list[np.ndarray] = []
    centre_station: list[int] = []

    def add_cap(j: int, downstream: bool) -> None:
        """Close ring j with a flat disk of triangles, outward toward downstream or not."""
        centre = int(stations.size * n_ring_nodes + len(centres))
        centres.append(origin + stations[j] * axes[:, 0] + z_sec[j] * axes[:, 2])
        centre_station.append(j)
        for k in range(n_band):
            p = node(j, k)
            q = node(j, k + 1)
            tri = [centre, p, q] if downstream else [centre, q, p]
            panels.append([tri[0], tri[1], tri[2], tri[2]])
            kinds.append("base")

    base_nodes: list[np.ndarray] = []
    base_station: list[int] = []

    def add_base(j: int, downstream: bool) -> None:
        """Close the blunt end ring j with a flat disk of n_base rings clustered at the rim.

        The inner ring i has the nodes of ring j scaled toward the section
        centre by cos(pi i / (2 n_base)). Quadrilaterals join the rings, and
        a fan of triangles closes the innermost ring. The corner order
        gives the outward normal of add_cap.
        """
        centre_point = origin + stations[j] * axes[:, 0] + z_sec[j] * axes[:, 2]
        fractions = np.cos(0.5 * math.pi * np.arange(1, n_base) / n_base)
        first = int(stations.size * n_ring_nodes + 2 + sum(len(part) for part in base_nodes))
        ring_points = rings[j]
        for fraction in fractions:
            base_nodes.append(centre_point + fraction * (ring_points - centre_point))
            base_station.extend([j] * n_ring_nodes)

        def ring_node(i: int, k: int) -> int:
            """Index of node k of base ring i (0 is the end ring j)."""
            if i == 0:
                return node(j, k)
            return first + (i - 1) * n_ring_nodes + (k % n_ring_nodes)

        for i in range(n_base - 1):
            for k in range(n_band):
                outer_p, outer_q = ring_node(i, k), ring_node(i, k + 1)
                inner_p, inner_q = ring_node(i + 1, k), ring_node(i + 1, k + 1)
                if downstream:
                    panels.append([inner_p, outer_p, outer_q, inner_q])
                else:
                    panels.append([inner_q, outer_q, outer_p, inner_p])
                kinds.append("base")
        centre = int(stations.size * n_ring_nodes + len(centres))
        centres.append(centre_point)
        centre_station.append(j)
        for k in range(n_band):
            p = ring_node(n_base - 1, k)
            q = ring_node(n_base - 1, k + 1)
            tri = [centre, p, q] if downstream else [centre, q, p]
            panels.append([tri[0], tri[1], tri[2], tri[2]])
            kinds.append("base")

    # A pointed end keeps the small fan of its closure rings; a blunt end gets
    # the radially resolved base disk.
    (add_cap if nose_pointed else add_base)(0, downstream=False)
    (add_cap if tail_pointed else add_base)(stations.size - 1, downstream=True)

    nodes = np.concatenate([rings.reshape(-1, 3), np.asarray(centres, dtype=float).reshape(-1, 3)]
                           + [part.reshape(-1, 3) for part in base_nodes])
    node_station = np.concatenate([node_station, np.asarray(centre_station, dtype=np.int64),
                                   np.asarray(base_station, dtype=np.int64)])
    panel_array = np.asarray(panels, dtype=np.int64).reshape(-1, 4)
    n_panels = panel_array.shape[0]
    return PanelMesh(
        nodes=nodes,
        panels=panel_array,
        component=np.zeros(n_panels, dtype=np.int64),
        kind=np.asarray(kinds, dtype=str),
        wake_edges=np.empty((0, 4), dtype=np.int64),
        half=half,
        tip="flat",
        strip=np.full(n_panels, -1, dtype=np.int64),
        chord_index=np.full(n_panels, -1, dtype=np.int64),
        side=np.zeros(n_panels, dtype=np.int64),
        node_station=node_station,
        root_scale_warning=False,
        wake_cp_frac=None,
    )


def _base_rings_from_mesh(body: SlenderBody, mesh: PanelMesh, spacing: str = "cosine") -> int | None:
    """Return the base axial interval count [-] of a body mesh from its ring stations.

    The built mesh has more ring stations than the ``n_rings`` argument of
    :func:`mesh_body` when closure rings or tip splits are present. The base
    stations of the candidate count are generated with :func:`_axial_stations`
    and matched against the ring stations of *mesh*. The largest matching
    count is returned, or None when no count matches.

    Parameters
    ----------
    body : SlenderBody
        Body definition [m].
    mesh : PanelMesh
        Body mesh from :func:`mesh_body`.
    spacing : str, optional
        Axial spacing of the body mesh, "cosine" (default) or "uniform".

    Returns
    -------
    int or None
        Base axial interval count [-] or None.
    """
    node_station = getattr(mesh, "node_station", None)
    if node_station is None:
        return None
    station_ids = np.asarray(node_station, dtype=np.int64)
    nodes = np.asarray(mesh.nodes, dtype=float)
    origin, axes = body._frame()
    local_x = (nodes - origin) @ axes[:, 0]
    ids = np.unique(station_ids)
    x_mesh = np.array([local_x[np.flatnonzero(station_ids == sid)[0]] for sid in ids], dtype=float)
    x_mesh.sort()
    length = float(body.x[-1] - body.x[0])
    tol = 1.0e-9 * max(length, 1.0)
    for count in range(int(x_mesh.size) + 1, 0, -1):
        base, _, _ = _axial_stations(body, count, spacing)
        if base.size == 0:
            continue
        distance = np.min(np.abs(base[:, None] - x_mesh[None, :]), axis=1)
        if bool(np.all(distance <= tol)):
            return int(count)
    return None
