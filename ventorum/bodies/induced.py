"""Load of a slender body in the velocity field of the lifting surfaces.

The vortices outside a body give an upwash ``w`` [m/s] on the body axis. To
first order in ``w / V`` the load per unit length [N/m], up positive, is::

    dF/dx = rho V [(k2 - k1) d(A w)/dx + (1 + k1) A dw/dx]

The first term is the momentum of the added mass, as in H. Multhopp (NACA
TM 1036, equation 3.3). The second term is the buoyancy of the displaced
volume in the pressure field of the vortices. ``A`` is the section area
[m^2]. ``k1`` and ``k2`` are the axial and transverse inertia factors of the
complete body (H. Lamb, Hydrodynamics, 1932, article 114). Integration by
parts removes the derivatives of ``w``::

    F = -rho V int w (1 + k1) A' dx
    M(P) = rho V int w [(1 + k2) A + (1 + k1) (x - x_P) A'] dx

A lattice surface that passes through the body has strips inside it. The
flow outside the body does not depend on the path of a vortex line inside
the body or on its skin. So each chordwise row is cut at the skin, and the
covered part goes around the body on the skin (the ring closure). The
wrapped vortex has a regular field on the axis and a Kutta-Joukowski force
normal to the skin. The covered strips of the lattice already carry the
force of the body. So the surface adds only the couple ``K M(P) - M_c(P)``:
``M_c`` is the moment of the covered strips, ``P`` is the quarter-chord point
at the body side, and ``K`` is the factor K_W(B) of J. R. Spreiter (NACA
Report 962) and W. C. Pitts, J. N. Nielsen and G. E. Kaattari (NACA Report
1307). A surface that clears the body has no covered strips. It adds the
force and the moment of the two integrals with ``K = 1``. The covered strips
of a vertical surface beside the body axis, such as one of two fins, do not
span the body. This surface adds the force and the moment with ``K = 1``
minus those of its covered strips. If an end of the body is inside the chord
of a wing, the wing adds the part of the force for the chord outside the body.

Every term is linear in the circulation. Thus one row of coefficients per
body gives the load of each case. The functions here have no side effects,
and all geometry is in their arguments. See the theory chapter on bodies for
the derivation and the limits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numba import njit

from ventorum.aero.system import GroundPlane
from ventorum.aero.vortex import chain_ends, chain_prefix, chain_suffix
from ventorum.bodies.aerodynamics import interference_factors
from ventorum.bodies.geometry import SlenderBody
from ventorum.reference.analytic3d import ellipsoid_coefficients

#: Number of cosine-spaced cells [-] of the integration rule on the body axis.
#: The joints of the body give more cell edges. 60 cells give the moment in a
#: uniform upwash within 0.2 % (tests/test_body_induced.py).
AXIS_CELLS = 60

#: Gauss points [-] on the part of a section that a wrapped vortex follows.
_ARC_NODES, _ARC_WEIGHTS = np.polynomial.legendre.leggauss(24)

#: Uniform samples [-] of a bound segment in the search for its covered part.
_SEARCH = np.linspace(0.0, 1.0, 33)

#: Length [body lengths] of the segment that replaces a wake ray. Its end
#: changes the field by the square of the inverse, which is below round-off.
_RAY_LENGTH = 1.0e9

#: Least inclination [deg] of a vertical surface, such as a fin or a pylon, from
#: the lateral direction of a body. At about this inclination, the force of the
#: outer panels of a gull wing on the body changes from up to down: the wing is
#: then above the body, not beside it (tests/test_body_induced.py).
_VERTICAL_DEG = 60.0

#: Largest distance [body lengths] from the plane of the body axis of a surface
#: that is in this plane. A fin with a dihedral of 1.57 rad is in the plane.
_CENTRAL = 1.0e-3

_LEFT, _RIGHT = 0, 1


@njit(cache=True, error_model="numpy")
def _wash_sums(points, up, weights, start, end):
    """Return the weighted sums of the wash of unit segments over the stations.

    The wash [1/m] is the velocity along *up* of the Biot-Savart law without
    a core (Katz and Plotkin 2001). A station on the line of a segment gets
    no wash. The loop is serial: a thread team costs more than it saves.

    Parameters
    ----------
    points : numpy.ndarray
        Stations [m], shape (m, 3).
    up : numpy.ndarray
        Unit direction of the wash [-], shape (3,).
    weights : numpy.ndarray
        Weights of the stations, shape (m, 2).
    start, end : numpy.ndarray
        Ends of the segments [m], shape (n, 3). The circulation runs from
        *start* to *end*.

    Returns
    -------
    numpy.ndarray
        Sum over the stations of weight times wash, shape (n, 2).
    """
    m = points.shape[0]
    px, py, pz = points[:, 0].copy(), points[:, 1].copy(), points[:, 2].copy()
    ux, uy, uz = up[0], up[1], up[2]
    out, wash = np.empty((start.shape[0], 2)), np.empty(m)
    for j in range(start.shape[0]):
        ax, ay, az = start[j, 0], start[j, 1], start[j, 2]
        dx, dy, dz = end[j, 0] - ax, end[j, 1] - ay, end[j, 2] - az
        for i in range(m):
            x1, y1, z1 = px[i] - ax, py[i] - ay, pz[i] - az
            x2, y2, z2 = x1 - dx, y1 - dy, z1 - dz
            # r1 x r2 = d x r1, with d from start to end.
            cx, cy, cz = dy * z1 - dz * y1, dz * x1 - dx * z1, dx * y1 - dy * x1
            cross2 = cx * cx + cy * cy + cz * cz
            n1, n2 = math.sqrt(x1 * x1 + y1 * y1 + z1 * z1), math.sqrt(x2 * x2 + y2 * y2 + z2 * z2)
            both, dot = n1 * n2, x1 * x2 + y1 * y2 + z1 * z2
            # (|r1||r2| - r1.r2)(|r1||r2| + r1.r2) = |r1 x r2|^2. Use the sum without cancellation.
            top = (n1 + n2) * (1.0 if dot > 0.0 else both - dot)
            low = both * (both + dot if dot > 0.0 else cross2)
            wash[i] = (cx * ux + cy * uy + cz * uz) * top / (low if low > 0.0 else 1.0)
        force = moment = 0.0
        for i in range(m):
            force += weights[i, 0] * wash[i]
            moment += weights[i, 1] * wash[i]
        out[j, 0], out[j, 1] = force, moment
    return out / (4.0 * math.pi)


# --- geometry ----------------------------------------------------------------


@dataclass(frozen=True)
class SurfaceVortices:
    """Bent horseshoes and quarter-chord lines of the lifting surfaces in geometry axes [m].

    Attributes
    ----------
    nodes : numpy.ndarray
        Points of the n horseshoes [m], shape (6, n, 3): the left and the
        right end of the bound vortex, the first node of the left and the
        right leg, and the aft ends of the own leg segments.
    wake : numpy.ndarray
        Left, then right trailing-edge points of the strips [m], shape (2 n_strips, 3).
    chain : numpy.ndarray or None
        True where the legs continue on the legs of the next panel, shape (n,).
    row, strip, surface : numpy.ndarray
        Chordwise row, strip and surface of each panel [-], shape (n,).
    quarter_chord : tuple of numpy.ndarray
        Quarter-chord nodes of each surface [m], left to right, shape (m, 3).
    chord : tuple of numpy.ndarray
        Chord at these nodes [m], shape (m,).
    group : numpy.ndarray
        Join group of each surface [-], shape (n_surfaces,).
    """

    nodes: np.ndarray
    wake: np.ndarray
    chain: np.ndarray | None
    row: np.ndarray
    strip: np.ndarray
    surface: np.ndarray
    quarter_chord: tuple[np.ndarray, ...]
    chord: tuple[np.ndarray, ...]
    group: np.ndarray


def surface_vortices(lattice) -> SurfaceVortices:
    """Return the vortices of a lattice for :func:`outer_vortices`.

    Parameters
    ----------
    lattice : VortexLattice
        Lattice of the lifting surfaces [m].

    Returns
    -------
    SurfaceVortices
        The bound vortices, the legs and the quarter-chord lines [m].
    """
    strip = np.asarray(lattice.panel_strip)
    ends, chain = (lattice.a_te, lattice.b_te), None
    if lattice.leg_next is not None and np.any(lattice.leg_next):
        chain = np.asarray(lattice.leg_next, dtype=bool)
        ends = chain_ends(lattice.a, lattice.b, *ends, chain)
    nodes = ends if lattice.a_kink is None else (lattice.a_kink, lattice.b_kink)
    groups = lattice.strip_surface if lattice.strip_core_group is None else lattice.strip_core_group
    first = slice(None, None, lattice.n_chord)
    return SurfaceVortices(
        nodes=np.stack((lattice.a, lattice.b, *nodes, *ends)),
        wake=np.concatenate((lattice.a_te[first], lattice.b_te[first])), chain=chain,
        row=np.arange(lattice.n_panels) - strip * lattice.n_chord, strip=strip,
        surface=np.asarray(lattice.strip_surface)[strip],
        quarter_chord=tuple(s.edge_le + 0.25 * (s.edge_te - s.edge_le) for s in lattice.surfaces),
        chord=tuple(np.asarray(s.edge_chord) for s in lattice.surfaces),
        group=np.array([groups[s.strips.start] for s in lattice.surfaces]),
    )


def _upward(axes: np.ndarray) -> np.ndarray:
    """Return the upward unit vector normal to the body axis in local axes [-].

    It is in the plane of the body axis and the geometry z axis. Without
    roll it is the local z axis. A vertical body keeps the local z axis.
    """
    s, c = float(axes[2, 1]), float(axes[2, 2])
    norm = math.hypot(s, c)
    return np.array([0.0, s / norm, c / norm] if norm > 0.0 else [0.0, 0.0, 1.0])


def _section(body: SlenderBody, x: np.ndarray) -> tuple[np.ndarray, ...]:
    """Return half width and half height [m], their slopes [-] and the centre height [m] at x [m].

    A station outside the ends has no section: the half sizes are zero. At a
    joint the slopes are those of the interval aft of it.
    """
    stations = body.x
    centre = np.zeros_like(x) if body.centerline_z is None else np.interp(x, stations, body.centerline_z)
    if body.profile == "spheroid":
        u = np.clip((2.0 * x - stations[0] - stations[-1]) / body.length, -1.0, 1.0)
        root = np.sqrt((1.0 - u) * (1.0 + u))
        slope = -u * body.width[1] / body.length / np.where(root > 0.0, root, np.inf)
        return 0.5 * body.width[1] * root, 0.5 * body.width[1] * root, slope, slope, centre
    k = np.clip(np.searchsorted(stations, x, side="right") - 1, 0, len(stations) - 2)
    dx = np.diff(stations)
    return (0.5 * np.interp(x, stations, body.width, 0.0, 0.0), 0.5 * np.interp(x, stations, body.height, 0.0, 0.0),
            (0.5 * np.diff(body.width) / dx)[k], (0.5 * np.diff(body.height) / dx)[k], centre)


def _lateral(body: SlenderBody, up: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the lateral and the upward distance [m] of local points from the centre of their section."""
    z = points[..., 2]
    if body.centerline_z is not None:
        z = z - np.interp(points[..., 0], body.x, body.centerline_z)
    return up[2] * points[..., 1] - up[1] * z, up[1] * points[..., 1] + up[2] * z


def _level(body: SlenderBody, points: np.ndarray) -> np.ndarray:
    """Return a value [m^4] that is negative strictly inside a section of the body.

    It is zero on the skin and infinite beyond the ends.
    """
    a, b, _, _, centre = _section(body, points[..., 0])
    y, z = points[..., 1], points[..., 2] - centre
    return np.where((a > 0.0) & (b > 0.0), (b * y) ** 2 + (a * z) ** 2 - (a * b) ** 2, np.inf)


def _fraction(body: SlenderBody, points: np.ndarray) -> np.ndarray:
    """Return the distance of local points [m] from the centre of their section, divided by the radius in this direction [-].

    It is exactly one on the skin. It is smaller for a point on an end face.
    """
    a, b, _, _, centre = _section(body, points[:, 0])
    s = np.hypot(points[:, 1] / a, (points[:, 2] - centre) / b)
    return np.where(s < 1.0 - 1e-6, s, 1.0)


def _covered(body: SlenderBody, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Return the ends t0, t1 [-] of the part of each segment inside the body, shape (n, 2).

    t0 > t1 marks a segment without such a part. The samples include the
    body stations and the nearest point to the axis, so that a body between
    two uniform samples is found. The method of false position gives the
    ends to round-off. Bisection does so at an end of the body, and the part
    then stops inside the body: each end is at a station with a section.
    """
    cut = np.tile([1.0, 0.0], (len(start), 1))
    centre = np.zeros(1) if body.centerline_z is None else body.centerline_z
    a, b = 0.5 * np.max(body.width), 0.5 * np.max(body.height)
    low = np.array([body.x[0], -a, np.min(centre) - b])
    high = np.array([body.x[-1], a, np.max(centre) + b])
    near = np.flatnonzero(np.all((np.minimum(start, end) <= high) & (np.maximum(start, end) >= low), axis=1))
    if not near.size:
        return cut
    p, d = start[near], end[near] - start[near]
    with np.errstate(divide="ignore", invalid="ignore"):
        joints = np.nan_to_num(np.clip((body.x - p[:, :1]) / d[:, :1], 0.0, 1.0))
    # The nearest point to the axis, then the nearest point in the metric of its section.
    z0, z1 = (point[:, 2] - _section(body, point[:, 0])[4] for point in (p, p + d))
    a = b = np.ones(len(p))
    nearest = []
    for _ in range(2):
        length = (b * d[:, 1]) ** 2 + (a * (z1 - z0)) ** 2
        along = b * b * p[:, 1] * d[:, 1] + a * a * z0 * (z1 - z0)
        nearest.append(np.clip(-along / np.where(length > 0.0, length, 1.0), 0.0, 1.0))
        a, b = _section(body, p[:, 0] + nearest[-1] * d[:, 0])[:2]
    t = np.sort(np.column_stack((np.tile(_SEARCH, (len(p), 1)), joints, *nearest)), axis=1)
    level = _level(body, p[:, None] + t[..., None] * d[:, None])
    hit = np.flatnonzero(np.any(level < 0.0, axis=1))
    t, level, wet = t[hit], level[hit], level[hit] < 0.0
    stop = t.shape[1] - 1
    ends = np.column_stack((np.argmax(wet, axis=1), stop - np.argmax(wet[:, ::-1], axis=1)))
    cut[near[hit]] = np.take_along_axis(t, ends, axis=1)

    # The skin is between the last sample inside and the next one outside.
    row, side = np.nonzero(ends != [0, stop])
    i, j = ends[row, side], ends[row, side] + np.array([-1, 1])[side]
    inner, outer, below, above = t[row, i], t[row, j], level[row, i], level[row, j]
    p, d, last = p[hit[row]], d[hit[row]], np.full(len(row), np.nan)
    before = np.zeros(len(row))
    for _ in range(100):
        guess = np.where(np.isinf(above), 0.5 * (inner + outer), inner + (outer - inner) * below / (below - above))
        if np.array_equal(guess, last):
            break
        last, value = guess, _level(body, p + guess[:, None] * d)
        inside = value < 0.0
        # Halve the value of an end that stays for a second time (Illinois rule).
        above = np.where(inside, np.where(before < 0.0, 0.5 * above, above), value)
        below = np.where(inside, value, np.where(before > 0.0, 0.5 * below, below))
        inner, outer = np.where(inside, guess, inner), np.where(inside, outer, guess)
        before = np.where(inside, -1.0, 1.0)
    # At an end of the body, keep the last point inside: behind the end there is no section to go around.
    cut[near[hit[row]], side] = np.where(np.isinf(above), inner, last)
    return cut


def inertia_factors(body: SlenderBody) -> tuple[float, float, float]:
    """Return the inertia factors k1, ky and kz [-] of the complete body.

    H. Lamb (1932), article 114: the added mass divided by the displaced mass
    of the ellipsoid with the body length and the largest width and height.
    ``k1`` is for a stream along the axis, ``ky`` and ``kz`` for a stream
    along the width and the height. A body of revolution has ``ky = kz``.
    """
    integrals = ellipsoid_coefficients(0.5 * body.length, 0.5 * np.max(body.width), 0.5 * np.max(body.height))
    k1, ky, kz = (value / (2.0 - value) for value in integrals)
    return k1, ky, kz


def axis_rule(body: SlenderBody, cells: int = AXIS_CELLS) -> tuple[np.ndarray, np.ndarray]:
    """Return the stations and the weights of the two body integrals for a given upwash.

    With the upwash ``w`` [m/s] at the stations, the force and the moment
    about the axial station ``x_P`` [m] are ``-rho V sum(W0 w)`` and
    ``rho V sum((W1 - x_P W0) w)``. The rule is the midpoint rule on
    cosine-spaced cells with an edge at each joint of the body. The slope of
    the area comes from the areas at the cell edges. An open end or
    ``separation_x`` adds the end terms of the integration by parts. A first
    station with a size is a solid front face. There is no momentum of the
    added mass ahead of it, so its term has the step of the area only. If the
    shape of the section changes along the body, the added mass has the
    square of the local width (for a vertical stream) and not the area, as in
    :func:`ventorum.bodies.isolated_loads`.

    Parameters
    ----------
    body : SlenderBody
        Body geometry [m].
    cells : int, optional
        Number of cosine-spaced cells [-].

    Returns
    -------
    points : numpy.ndarray
        Stations on the centre line in local axes [m], shape (m, 3).
    weights : numpy.ndarray
        W0 [m^2] and W1 [m^3], shape (m, 2).
    """
    k1, ky, kz = inertia_factors(body)
    _, s, c = _upward(body._frame()[1])
    first, last = body.x[0], body.x[-1] if body.separation_x is None else body.separation_x
    edges = first + 0.5 * (last - first) * (1.0 - np.cos(np.linspace(0.0, np.pi, cells + 1)))
    edges[-1] = last
    edges = np.union1d(edges, body.x[(body.x > first) & (body.x < last)])
    # The two last stations carry the terms of the front face and of the end. They are zero at a pointed end.
    x = np.concatenate((0.5 * (edges[1:] + edges[:-1]), [first, last]))
    area = body.area(x)
    # The displaced area and the added mass of the doublets. The width sets the added mass for a vertical stream
    # and the height for a lateral stream. For a section shape that is constant along the body, the last two terms are zero.
    doublet = (1.0 + ky * s * s + kz * c * c) * area
    if body.profile == "linear":
        width, height = (np.interp(x, body.x, size) for size in (body.width, body.height))
        ratio = np.max(body.height) / np.max(body.width)
        doublet += (kz - k1) * c * c * (ratio * (np.pi / 4 * width * width) - area)
        doublet += (ky - k1) * s * s * (np.pi / 4 * height * height / ratio - area)
    w0 = np.concatenate(((1.0 + k1) * np.diff(body.area(edges)), [(1.0 + k1) * area[-2], -doublet[-1]]))
    w1 = doublet * np.concatenate((np.diff(edges), np.zeros(2))) + x * w0
    return np.column_stack((x, np.zeros_like(x), _section(body, x)[4])), np.column_stack((w0, w1))


@dataclass(frozen=True)
class OuterVortices:
    """The vortex system outside one body, cut at its skin, with the axis rule.

    All points are in the local axes of the body [m]. The n panels have one
    part each: the complete horseshoe, or the part on the left of the body.
    The parts on the right of the body of the cut panels follow them.

    Attributes
    ----------
    body : SlenderBody
        The body.
    points, weights : numpy.ndarray
        Axis stations [m] and weights of :func:`axis_rule`.
    up : numpy.ndarray
        Upward unit vector normal to the body axis [-].
    start, end : numpy.ndarray
        Segments [m]: the bound vortices of the parts, the left legs, the
        right legs and the aft segments of the bent legs.
    wake : numpy.ndarray
        Left, then right start points of the wake rays of the strips [m].
    bent : numpy.ndarray
        Legs that have an aft segment [-]. The right leg of panel j is n + j.
    chain, strip : numpy.ndarray
        Leg chains and strips of the panels, as in :class:`SurfaceVortices`.
    skin : numpy.ndarray
        Points where the cut panels leave the body [m], on the left, then on
        the right. They are on the skin or on an end face.
    left, right : numpy.ndarray
        Panels [-] of the left and the right skin points.
    whole : numpy.ndarray
        True for a panel without a covered part, shape (n,).
    clears : numpy.ndarray
        True for a panel of a surface that clears the body, shape (n,).
    pushes : numpy.ndarray
        True for a panel of a surface that gives the body a force, shape (n,).
    exposed : numpy.ndarray
        Part e of the force of each part that the covered strips do not
        carry [-]. It is one for a surface that clears the body and for an
        upright surface. For a wing it is the part of its chord outside the
        ends of the body (see :func:`_beyond_ends`): zero for a wing that
        passes through the body.
    gain, station : numpy.ndarray
        K [-] and (1 - e) x_P [m] of each part. A couple about P and the part
        e of the force at P have the moment about this station.
    lift : numpy.ndarray
        Lateral width of the covered part of each panel times e [m], shape
        (n,): the lift per unit density, speed and circulation.
    carried : numpy.ndarray
        Moment of the covered lift about the station per unit circulation [m^2], shape (n,).
    junction : numpy.ndarray
        The values of :class:`Junction` per surface and body side, shape
        (n_surfaces, 2, 6). They are NaN for a surface that does not cross.
    partial : numpy.ndarray
        True for a surface that crosses with a part of its chord: an end of
        the body is inside its chord. Shape (n_surfaces,).
    carries : numpy.ndarray
        True for a surface that crosses the body and is not vertical. Its
        covered strips carry the lift of the body. Shape (n_surfaces,).
    upright : numpy.ndarray
        True for a vertical surface that crosses the body beside its axis.
        Its covered strips do not span the body. Shape (n_surfaces,).
    central : numpy.ndarray
        True for a surface in the plane of the body axis, such as a fin. It
        gives no load. Shape (n_surfaces,).
    """

    body: SlenderBody
    points: np.ndarray
    weights: np.ndarray
    up: np.ndarray
    start: np.ndarray
    end: np.ndarray
    wake: np.ndarray
    bent: np.ndarray
    chain: np.ndarray | None
    strip: np.ndarray
    skin: np.ndarray
    left: np.ndarray
    right: np.ndarray
    whole: np.ndarray
    clears: np.ndarray
    pushes: np.ndarray
    exposed: np.ndarray
    gain: np.ndarray
    station: np.ndarray
    lift: np.ndarray
    carried: np.ndarray
    junction: np.ndarray
    partial: np.ndarray
    carries: np.ndarray
    upright: np.ndarray
    central: np.ndarray


class Junction(NamedTuple):
    """The quarter-chord point P of a surface at the side of a body.

    Attributes
    ----------
    gain : float
        Factor K of the couple [-].
    station : float
        Axial station of P in local axes [m].
    ratio : float
        Half width of the full section at P over the semi-span of the surface [-].
    height : float
        Height of P above the centre of the section over its half height [-].
    chord : float
        Chord of the surface at P [m].
    aspect : float
        Aspect ratio of the surface with its joined surfaces [-]: two
        semi-spans over the mean chord.
    """

    gain: float
    station: float
    ratio: float
    height: float
    chord: float
    aspect: float


@dataclass(frozen=True)
class InducedRows:
    """Load of one body per unit circulation of each panel.

    With the circulation ``G`` [m^2/s] of the panels, the normal force is
    ``rho V (force @ G)`` [N] and the moment about the local origin of the
    body is ``rho V (moment @ G)`` [N m], nose up. ``force`` is zero for each
    panel of a wing that crosses the body: its moment is a pure couple.

    Attributes
    ----------
    force : numpy.ndarray
        Coefficients of the force [m], shape (n,).
    moment : numpy.ndarray
        Coefficients of the moment [m^2], shape (n,).
    """

    force: np.ndarray
    moment: np.ndarray


def _spans(lateral: np.ndarray, upward: np.ndarray) -> np.ndarray:
    """Return the span [m] of a line on the left and the right of the plane of the body axis.

    *lateral* and *upward* are the distances [m] of its nodes from the axis,
    left to right. A line that starts beside the plane counts from the plane.
    """
    length = np.hypot(np.diff(lateral), np.diff(upward))
    h0, h1 = lateral[:-1], lateral[1:]
    crosses = (h0 < 0.0) & (h1 > 0.0)
    part = np.where(crosses, h0 / np.where(crosses, h0 - h1, 1.0), np.where(h0 < 0.0, 1.0, 0.0))
    return np.array([part @ length + max(-lateral[-1], 0.0), (1.0 - part) @ length + max(lateral[0], 0.0)])


def _beyond_ends(body, line, lateral, chord) -> float:
    """Return the part [-] of the chord of a surface at the body axis that is ahead of the nose or behind the tail.

    *line* has the quarter-chord nodes of the surface in local axes [m],
    *lateral* their distance from the plane of the body axis [m] and *chord*
    the chord there [m]. A surface beside this plane uses its nearest node.
    """
    order = np.argsort(lateral, kind="stable")
    place = np.clip(0.0, lateral[order[0]], lateral[order[-1]])
    quarter, size = (float(np.interp(place, lateral[order], values[order])) for values in (line[:, 0], chord))
    front = quarter - 0.25 * size
    return min(max(body.x[0] - front, 0.0) + max(front + size - body.x[-1], 0.0), size) / size


def _gain(ratio: float) -> float:
    """Return K_W(B) [-] of NACA Reports 962 and 1307 at the half width over the semi-span [-]."""
    return interference_factors(min(float(ratio), 0.999))[0]


def _junction(body, up, line, chord, cut, extent, mean_chord, exposed) -> tuple[Junction, Junction]:
    """Return the left and the right junction of one surface with the body.

    *line* has the quarter-chord nodes of the surface in local axes [m],
    *chord* the chord at these nodes [m] and *cut* the covered parts of its
    segments (see :func:`_covered`). P is the point where this line leaves
    the skin. K is K_W(B) of NACA Reports 962 and 1307 at the ratio of the
    half width of the full section at P to the semi-span of the surface.
    *extent* is the lateral extent [m] of the two sides with the joined
    surfaces: a wing with a break has the semi-span of the complete wing. A
    side without a point P takes the values of the other side, and a side
    without a span takes the span of the other side: a fin beside the plane
    of the body axis has one side only. *mean_chord* is the mean chord [m] of
    these surfaces. If the line does not enter the body, P is in the plane of
    the body axis, the section there has no width and K is one. If the line
    leaves through an end face, K changes from the value at the rim to one at
    the centre: the half width has the fraction of the section radius of P as
    a factor. *exposed* is the part of the chord outside the ends of the body
    (:func:`_beyond_ends`). If it is not zero, it takes the place of this
    fraction: K - 1 has the factor ``1 - exposed``, and a line beyond an end
    uses the section of this end. So K has no step while a surface leaves the
    body.
    """
    lateral, upward = _lateral(body, up, line)
    span = np.maximum(_spans(lateral, upward), extent)
    span = np.where(span > 0.0, span, span[::-1])
    inside = np.flatnonzero(cut[:, 0] < cut[:, 1])
    if not inside.size:
        order = np.argsort(lateral, kind="stable")
        station, height, width = (float(np.interp(0.0, lateral[order], values[order]))
                                  for values in (line[:, 0], upward, chord))
        gain, end = 1.0, np.clip(station, body.x[0], body.x[-1])
        if exposed and end != station:
            a, b = (size[0] for size in _section(body, np.array([end]))[:2])
            gain += (1.0 - exposed) * (_gain(np.hypot(up[2] * a, up[1] * b) / np.mean(span)) - 1.0)
        return (Junction(gain, station, 0.0, height / (0.5 * float(np.max(body.height))), width,
                         2.0 * float(np.mean(span)) / mean_chord),) * 2
    k = inside[[0, -1]]
    t = cut[k, (_LEFT, _RIGHT)]
    station, height, width = (values[k] + t * (values[k + 1] - values[k]) for values in (line[:, 0], upward, chord))
    found = np.array([k[0] + t[0] > 0.0, k[1] + t[1] < len(line) - 1])
    a, b = _section(body, station)[:2]
    ratio = np.hypot(up[2] * a, up[1] * b) / (np.mean(span[found]) if found.any() else np.inf)
    level = height / np.hypot(up[1] * a, up[2] * b)
    aspect = 2.0 * float(np.mean(span[found] if found.any() else span)) / mean_chord
    if exposed:
        gains = [1.0 + (1.0 - exposed) * (_gain(wide) - 1.0) for wide in ratio]
    else:
        gains = [_gain(wide) for wide in ratio * _fraction(body, line[k] + t[:, None] * (line[k + 1] - line[k]))]
    sides = [Junction(gain, float(x), float(tau), float(z), float(c), aspect)
             for gain, tau, x, z, c in zip(gains, ratio, station, level, width)]
    left, right = found
    return (sides[0] if left or not right else sides[1]), (sides[1] if right or not left else sides[0])


def _carried_moment(body, up, start, end, station) -> np.ndarray:
    """Return the moment of the covered lift about P per unit circulation [m^2].

    The lattice carries the lift ``rho V G dh`` of the lateral width ``dh``
    of a covered part at its bound vortex. *start* and *end* are the ends of
    the covered parts [m]. *station* has x_P [m] of the left and the right
    side. A part that passes the plane of the body axis is split there.
    """
    h0, h1 = _lateral(body, up, start)[0], _lateral(body, up, end)[0]
    opposite = h0 * h1 < 0.0
    split = np.where(opposite, h0 / np.where(opposite, h0 - h1, 1.0), 1.0)
    moment = np.zeros(len(start))
    for t0, t1 in ((np.zeros_like(split), split), (split, np.ones_like(split))):
        mean = 0.5 * (t0 + t1)
        side = np.where(h0 + mean * (h1 - h0) < 0.0, _LEFT, _RIGHT)
        arm = start[:, 0] + mean * (end[:, 0] - start[:, 0]) - station[np.arange(len(start)), side]
        moment -= (t1 - t0) * (h1 - h0) * arm
    return moment


def outer_vortices(body: SlenderBody, vortices: SurfaceVortices, crosses, cells: int = AXIS_CELLS) -> OuterVortices:
    """Cut the vortices of the surfaces at the skin of one body.

    The surfaces of one join group are one surface: the outer panels of a
    wing with a break, or a winglet, use the gain and the moment station of
    the part that crosses the body. A vertical surface is an exception: the
    covered strips of a fin or a pylon have no lateral width, so they do not
    carry the lift of the body. The tail plane or the wing that it holds
    clears the body. If a vertical surface is beside the body axis, it also
    gives the body the force that its covered strips do not carry. A steep
    V-tail with its root on the axis does not: its covered strips meet there
    and span the body, as those of a wing.

    If an end of the body is inside the chord of a wing, the covered strips
    carry the lift of the body only for the part of the chord between the
    ends. The wing gives the body the other part of the force of the model
    minus the lift of the covered strips. So the load has no step when the
    wing leaves the body.

    Parameters
    ----------
    body : SlenderBody
        Body geometry [m].
    vortices : SurfaceVortices
        Vortices of all lifting surfaces in geometry axes [m].
    crosses : array_like of bool
        True for each surface that passes through the body, shape (n_surfaces,).
    cells : int, optional
        Number of cosine-spaced cells [-] of the axis rule.

    Returns
    -------
    OuterVortices
        The cut system for :func:`direct_rows` and :func:`image_rows`.
    """
    origin, axes = body._frame()
    up = _upward(axes)
    crosses = np.asarray(crosses, dtype=bool)
    surface, group = vortices.surface, vortices.group
    a, b, a_node, b_node, a_end, b_end = (vortices.nodes - origin) @ axes
    n, n_surfaces = len(a), len(group)

    # The covered parts of the bound vortices and of the quarter-chord lines.
    member = np.flatnonzero(crosses[surface])
    lines = [(line - origin) @ axes for line in vortices.quarter_chord]
    crossing = np.flatnonzero(crosses)
    found = _covered(body, np.concatenate([a[member]] + [lines[k][:-1] for k in crossing]),
                     np.concatenate([b[member]] + [lines[k][1:] for k in crossing]))
    cut = np.tile([1.0, 0.0], (n, 1))
    cut[member] = found[:len(member)]
    parts = np.split(found[len(member):], np.cumsum([len(lines[k]) - 1 for k in crossing])[:-1])

    # One gain and one moment station per surface and side.
    junction = np.full((n_surfaces, 2, len(Junction._fields)), np.nan)
    gains, stations, exposed = np.ones((n_surfaces, 2)), np.zeros((n_surfaces, 2)), np.ones(n_surfaces)
    lateral, upward = zip(*(_lateral(body, up, line) for line in lines))
    extent = np.maximum([[-np.min(h), np.max(h)] for h in lateral], 0.0)
    central = np.max(extent, axis=1) <= _CENTRAL * body.length
    width, rise = (np.array([np.abs(np.diff(h)).sum() for h in side]) for side in (lateral, upward))
    vertical = rise >= math.tan(math.radians(_VERTICAL_DEG)) * (1.0 - 1e-9) * width
    carries = crosses & ~vertical
    # The ends of the covered parts of the bound vortices. All of them are on one side of the axis for an upright surface.
    whole = cut[:, 0] > cut[:, 1]
    covered = np.flatnonzero(~whole)
    ends = a[covered, None] + cut[covered, :, None] * (b - a)[covered, None]
    reach = _lateral(body, up, ends)[0]
    low, high = np.full(n_surfaces, np.inf), np.full(n_surfaces, -np.inf)
    np.minimum.at(low, surface[covered], np.min(reach, axis=1))
    np.maximum.at(high, surface[covered], np.max(reach, axis=1))
    upright = crosses & vertical & ~central & (np.maximum(low, -high) > _CENTRAL * body.length)
    # Length [m] and area [m^2] of each surface along its quarter-chord line. The small term keeps their ratio finite.
    steps = [np.hypot(np.diff(h), np.diff(v)) + 1e-12 * body.length for h, v in zip(lateral, upward)]
    size = np.array([[step.sum(), 0.5 * step @ (c[1:] + c[:-1])] for step, c in zip(steps, vortices.chord)])
    for k, part in zip(crossing, parts):
        one = group == group[k]
        length, area = size[one & (vertical == vertical[k])].sum(axis=0)
        beyond = _beyond_ends(body, lines[k], lateral[k], vortices.chord[k])
        junction[k] = _junction(body, up, lines[k], vortices.chord[k], part, np.max(extent[one], axis=0), area / length, beyond)
        if not upright[k]:
            gains[k], stations[k], exposed[k] = junction[k, :, 0], (1.0 - beyond) * junction[k, :, 1], beyond
    joined = ~crosses & np.isin(group, group[carries])
    for k in np.flatnonzero(joined):
        members = np.flatnonzero(carries & (group == group[k]))
        main = members[np.argmax(extent[members].sum(axis=1))]
        gains[k], stations[k], exposed[k] = gains[main], stations[main], exposed[main]
    exposed[central] = 0.0
    clears = ~(crosses | joined | central)

    lift, carried = np.zeros(n), np.zeros(n)
    lift[covered] = exposed[surface[covered]] * (reach[:, 1] - reach[:, 0])
    carried[covered] = _carried_moment(body, up, ends[:, 0], ends[:, 1], stations[surface[covered]])
    # A surface with no part outside the body has no body side: no load.
    outside = np.bincount(surface, whole | (cut[:, 0] > 0.0) | (cut[:, 1] < 1.0), n_surfaces) > 0
    gains[~outside], lift[~outside[surface]], carried[~outside[surface]] = 0.0, 0.0, 0.0

    to_left, to_right = cut[covered, 0] > 0.0, cut[covered, 1] < 1.0
    left, right = covered[to_left], covered[to_right]
    skin = np.concatenate((ends[to_left, 0], ends[to_right, 1]))
    stop = np.where(whole[:, None], b, a)
    stop[left] = skin[:len(left)]
    aft = np.concatenate((a_end, b_node)), np.concatenate((a_node, b_end))
    bent = np.flatnonzero(np.any(aft[0] != aft[1], axis=1))

    # A complete panel takes the side of the middle of its bound vortex.
    side = np.where(whole & (_lateral(body, up, 0.5 * (a + b))[0] >= 0.0), _RIGHT, _LEFT)
    rows = int(vortices.row.max()) + 1
    key = surface * rows + vortices.row
    free = np.bincount(key, ~whole, n_surfaces * rows) == 0.0
    points, weights = axis_rule(body, cells)
    return OuterVortices(
        body=body, points=points, weights=weights, up=up,
        start=np.concatenate((a, skin[len(left):], a_node, b, aft[0][bent])),
        end=np.concatenate((stop, b[right], a, b_node, aft[1][bent])),
        wake=(vortices.wake - origin) @ axes, bent=bent, chain=vortices.chain, strip=vortices.strip,
        skin=skin, left=left, right=right, whole=whole, clears=clears[surface],
        pushes=(outside & (exposed > 0.0))[surface], exposed=np.concatenate((exposed[surface], exposed[surface[right]])),
        gain=np.concatenate((gains[surface, side], gains[surface[right], _RIGHT])),
        station=np.concatenate((stations[surface, side], stations[surface[right], _RIGHT])), lift=lift, carried=carried,
        junction=junction, partial=crosses & (free.reshape(n_surfaces, rows).any(axis=1) | carries & (exposed > 0.0)),
        carries=carries, upright=upright, central=central,
    )


# --- rows --------------------------------------------------------------------


def _legs(outer: OuterVortices, own: np.ndarray, wake: np.ndarray) -> np.ndarray:
    """Return the sums of the complete left and right legs of each panel, shape (2, n, 2).

    *own* has the sums of the two leg segments and of the aft segments, and
    *wake* the sums of the rays.
    """
    n = len(outer.whole)
    legs = own[:2 * n].copy()
    legs[outer.bent] += own[2 * n:]
    legs = legs.reshape(2, n, 2)
    if outer.chain is not None:
        legs = legs + chain_suffix(legs, outer.chain, axis=1)
    wake = wake.reshape(2, -1, 2)
    return legs + np.stack((-wake[0, outer.strip], wake[1, outer.strip]))


def _part_sums(outer: OuterVortices, points, up, ahead, core: bool) -> np.ndarray:
    """Return the weighted wash sums of the kept vortices of each part, shape (n + n_right, 2).

    *points*, *up* and *ahead* are the stations [m], the direction of the
    wash and the direction of the wake rays [-]. With *core*, the vortices
    close to the axis have a core (see :func:`_core_factors`).
    """
    n, parts = len(outer.whole), len(outer.gain)
    start = np.concatenate((outer.start, outer.wake))
    end = np.concatenate((outer.end, outer.wake + _RAY_LENGTH * outer.body.length * ahead))
    sums = _wash_sums(points, up, outer.weights, start, end)
    if core:
        for j, factor in zip(*_core_factors(outer, start, end)):
            sums[j] = _wash_sums(points, up, outer.weights * factor[:, None], start[j:j + 1], end[j:j + 1])[0]
    split = len(outer.start)
    legs, total = _legs(outer, sums[parts:split], sums[split:]), sums[:parts]
    kept = outer.whole.copy()
    kept[outer.left] = True
    total[:n] += np.where(kept[:, None], legs[0], 0.0) + np.where(outer.whole[:, None], legs[1], 0.0)
    total[n:] += legs[1, outer.right]
    return total


def _distance(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Return the distance of m points from k segments, shape (k, m)."""
    line, arm = (end - start)[:, None], point - start[:, None]
    square = np.sum(line * line, axis=2)
    t = np.clip(np.sum(arm * line, axis=2) / np.where(square > 0.0, square, 1.0), 0.0, 1.0)
    return np.linalg.norm(arm - t[..., None] * line, axis=2)


def _end_faces(body: SlenderBody) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return the centre and the radii of the front face and of the open end in local axes [m], shape (3,) each.

    A pointed end has no face. The radius along the axis is the geometric
    mean of the two radii of the section. No radius is less than the
    difference of the two radii of the section: a flat end tends to an edge,
    which has half its length as each radius.
    """
    ends = body.x[[0, -1]]
    a, b, _, _, centre = _section(body, ends)
    centres = np.column_stack((ends, np.zeros(2), centre))
    radii = np.maximum(np.column_stack((np.sqrt(a * b), a, b)), np.abs(a - b)[:, None])
    return [(centres[k], radii[k]) for k in np.flatnonzero(radii[:, 0])]


def _end_core(outer: OuterVortices, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Return the factors of the wash of k segments at the m stations with each end face as their core, shape (k, m)."""
    factor = np.ones((len(start), len(outer.points)))
    for centre, radii in _end_faces(outer.body):
        close = np.flatnonzero(np.abs(outer.points[:, 0] - centre[0]) < radii[0])
        s = _distance(outer.points[close] / radii, start / radii, end / radii)
        factor[:, close] = np.minimum(factor[:, close], s * s)
    return factor


def _core_factors(outer: OuterVortices, start: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the segments that need a core and the factors of their wash at the m stations, shape (k,) and (k, m).

    A vortex close to the axis has the section of the body as its core: at
    the fraction s < 1 of the section radius, its wash has the factor s^2, as
    in a vortex with a constant vorticity. There are two kinds. Each leg has
    this core where it runs inside the body: in the flow, the body moves the
    leg outward to its skin. Without the core, the load of a body with its
    nose inside the chord of a swept surface does not converge with the
    spanwise mesh. An end face of the body has a load in the wash at its
    centre, and a bound vortex can pass close to this point outside the body.
    So the end section is the core of each vortex near an end face, at the
    stations within one radius of the face.
    """
    body, x, parts = outer.body, outer.points[:, 0], len(outer.gain)
    a, b, _, _, centre = _section(body, x)
    # The own segments of the kept legs, the segments that continue these legs, and their rays.
    own = np.stack((outer.whole, outer.whole))
    own[_LEFT, outer.left] = own[_RIGHT, outer.right] = True
    if outer.chain is not None:
        own = chain_prefix(own.astype(int), outer.chain, axis=1) > 0
    rays = [np.bincount(outer.strip, side, len(outer.wake) // 2) > 0.0 for side in own]
    leg = np.concatenate((np.zeros(parts, dtype=bool), own.ravel(), own.ravel()[outer.bent], *rays))
    low, high = np.minimum(start, end), np.maximum(start, end)
    leg &= (low[:, 0] < high[:, 0]) & (low[:, 1] < np.max(a)) & (high[:, 1] > -np.max(a))
    leg &= (low[:, 2] < np.max(centre + b)) & (high[:, 2] > np.min(centre - b))

    near = leg.copy()
    for point, radii in _end_faces(body):
        near[:parts] |= _distance(point[None] / radii, start[:parts] / radii, end[:parts] / radii)[:, 0] < 2.0
    index = np.flatnonzero(near)
    leg, start, end = leg[index], start[index], end[index]
    factor = _end_core(outer, start, end)

    line = end - start
    t = (x - start[:, :1]) / np.where(leg, line[:, 0], 1.0)[:, None]
    y, z = (start[:, k, None] + t * line[:, k, None] for k in (1, 2))
    within = leg[:, None] & (t >= 0.0) & (t <= 1.0) & (a > 0.0) & (b > 0.0)
    level = (y / np.where(a > 0.0, a, 1.0)) ** 2 + ((z - centre) / np.where(b > 0.0, b, 1.0)) ** 2
    factor = np.where(within, np.minimum(level, 1.0), factor)
    changed = np.any(factor < 1.0, axis=1)
    return index[changed], factor[changed]


def _wrapped(outer: OuterVortices) -> tuple[np.ndarray, np.ndarray]:
    """Return the wash on the axis and the force of the wrapped unit vortices.

    A vortex runs from left to right: from a left skin point to the plane of
    the body axis, and from this plane to a right skin point. It goes over
    the nearer side of the section, to the crown or to the keel. Its
    Kutta-Joukowski force comes from the surface stream (1 + k1) V along the
    skin. The force is normal to the skin, so its line of action is inclined.

    At an end that is an edge, or nearly an edge, the skin comes down to the
    axis. There a wrapped vortex passes through the centre of the end, where
    the wash gives a load, and its field is singular. So it has a core, as
    the other vortices near an end face. The radius of the core is the half
    width of the end minus its half height: it is the half width for an edge
    and zero for a round end.

    Returns
    -------
    wash : numpy.ndarray
        Upwash of each vortex at the axis stations [1/m], shape (k, m).
    load : numpy.ndarray
        Force [m] and moment about the local origin [m^2], shape (k, 2).
    """
    body, skin, (_, s, c) = outer.body, outer.skin, outer.up
    a, b, da, db, centre = (value[:, None] for value in _section(body, skin[:, 0]))
    rise = skin[:, 2:] - centre
    # The polar angle of the ellipse is the parameter of the path.
    first = np.arctan2(rise / b, skin[:, 1:2] / a)
    above = s * skin[:, 1:2] + c * rise >= 0.0
    last = np.arctan2(c * a, s * b) + np.where(above, 0.0, np.pi)
    half = 0.5 * ((last - first + np.pi) % (2.0 * np.pi) - np.pi)
    angle = first + half * (1.0 + _ARC_NODES)
    step = half * _ARC_WEIGHTS
    step[len(outer.left):] *= -1.0
    cos, sin = np.cos(angle), np.sin(angle)
    y, z = a * cos, b * sin
    lateral = -(c * a * sin + s * b * cos) * step
    # Biot-Savart law on the axis: w = -xi / (4 pi) times the integral of dh / d^3.
    xi = outer.points[:, 0] - skin[:, :1]
    d2 = (xi[..., None] ** 2 + (y * y)[:, None] + (outer.points[:, 2, None] - (centre + z)[:, None]) ** 2)
    wash = -xi / (4.0 * np.pi) * np.sum(lateral[:, None] / (d2 * np.sqrt(d2)), axis=2)
    ends = body.x[[0, -1]]
    wide, tall = _section(body, ends)[:2]
    # The least distance from the axis is at the crown or at the keel. The nodes of the rule do not reach this point.
    crown = np.minimum(np.min(y * y + z * z, axis=1), (s * a[:, 0]) ** 2 + (c * b[:, 0]) ** 2)
    for end, radius in zip(ends, np.hypot(c * wide, s * tall) - np.hypot(s * wide, c * tall)):
        if radius > 0.0:
            near = np.abs(outer.points[:, 0] - end) < radius
            wash[:, near] *= np.minimum((xi[:, near] ** 2 + crown[:, None]) / radius**2, 1.0)
    stream = (1.0 + inertia_factors(body)[0]) / (1.0 + (da * cos) ** 2 + (db * sin) ** 2)
    axial = (da * b * cos * cos + db * a * sin * sin) * step
    force = np.sum(stream * lateral, axis=1)
    moment = np.sum(stream * (s * y + c * z) * axial, axis=1) - skin[:, 0] * force
    return wash, np.column_stack((force, moment))


def _through_face(outer: OuterVortices, around: np.ndarray) -> np.ndarray:
    """Return the sums of the vortices that close the rows at the skin points, also on an end face, shape (k, 2).

    *around* has the sums of the wrapped vortices (:func:`_wrapped`): force
    [m] and moment about the local origin [m^2]. A swept row can leave the
    body through an end face, at the fraction s < 1 of the section radius. A
    vortex on this face can go out to the rim and then around the body, or
    straight to the plane of the body axis. The part s^2 takes the first path
    and the part 1 - s^2 the second one. So the load has no step when the row
    changes to a row through the skin (s = 1), or to a row outside the end
    (s = 0). A vortex on the face has the end section as its core and the
    force of the stream (1 + k1) V, as the covered strip has its lift there.
    """
    body, m = outer.body, len(outer.left)
    s = _fraction(body, outer.skin)
    face = np.flatnonzero(s < 1.0)
    if not face.size:
        return around
    s, point = s[face, None], outer.skin[face]
    centre = point * [1.0, 0.0, 0.0]
    centre[:, 2] = _section(body, point[:, 0])[4]
    rim = centre + (point - centre) / np.where(s > 0.0, s, 1.0)
    # From left to right: the straight paths, then the paths between the points and the rim.
    left = (face < m)[:, None]
    start, end = (np.concatenate((straight[face], np.where(left == side, point, rim)))
                  for straight, side in zip(straight_closure(outer), (True, False)))
    width = _lateral(body, outer.up, end)[0] - _lateral(body, outer.up, start)[0]
    lift = (1.0 + inertia_factors(body)[0]) * width
    sums = np.column_stack((lift, -lift * start[:, 0]))
    for j, factor in enumerate(_end_core(outer, start, end)):
        weights = outer.weights * factor[:, None] * [-1.0, 1.0]
        sums[j] += _wash_sums(outer.points, outer.up, weights, start[j:j + 1], end[j:j + 1])[0]
    inward, outward = np.split(sums, 2)
    around = around.copy()
    around[face] = s**2 * (around[face] + outward) + (1.0 - s**2) * inward
    return around


def _finish(outer: OuterVortices, force: np.ndarray, moment: np.ndarray) -> InducedRows:
    """Apply the gain and the moment station of each part. Add the two parts of a cut panel."""
    n = len(outer.whole)
    couple = outer.gain * (moment + outer.station * force)
    couple[outer.right] += couple[n:]
    force = outer.exposed * outer.gain * force
    force[outer.right] += force[n:]
    return InducedRows(np.where(outer.pushes, force[:n], 0.0), np.where(outer.clears, moment[:n], couple[:n]))


def direct_rows(outer: OuterVortices) -> InducedRows:
    """Return the rows of one body in the direct field of the vortices.

    The wake rays run along the body axis, so the rows do not depend on the
    flight condition. A surface that crosses the body gives ``K M(P) -
    M_c(P)``, and the part of the force that belongs to the chord outside the
    ends of the body. A surface that clears it gives the force and the
    moment. An upright surface gives both minus those of its covered strips.
    """
    sums = _part_sums(outer, outer.points, outer.up, np.array([1.0, 0.0, 0.0]), core=True) * [-1.0, 1.0]
    if len(outer.skin):
        wash, load = _wrapped(outer)
        part = np.concatenate((outer.left, len(outer.whole) + np.arange(len(outer.right))))
        sums[part] += _through_face(outer, load + (wash @ outer.weights) * [-1.0, 1.0])
    rows = _finish(outer, sums[:, 0], sums[:, 1])
    return InducedRows(rows.force - outer.lift, rows.moment - outer.carried)


def straight_closure(outer: OuterVortices) -> tuple[np.ndarray, np.ndarray]:
    """Return the ends [m] of the straight vortices between the skin and the plane of the body axis.

    They are at the height of the skin points and run from left to right.
    """
    lateral = _lateral(outer.body, outer.up, outer.skin)[0]
    plane = outer.skin - lateral[:, None] * [0.0, outer.up[2], -outer.up[1]]
    m = len(outer.left)
    return np.concatenate((outer.skin[:m], plane[m:])), np.concatenate((plane[:m], outer.skin[m:]))


def image_rows(outer: OuterVortices, ground: GroundPlane) -> InducedRows:
    """Return the rows of one body in the field of the ground images of the vortices.

    Mirror each axis station in the plane, evaluate the vortices there and
    mirror the velocity (Katz and Plotkin 2001, section 6.8). The wrapped
    vortices stay straight between the skin and the plane of the body axis.
    The wake rays run parallel to the ground, as the wake of the lattice.

    Parameters
    ----------
    outer : OuterVortices
        The cut vortex system of the body.
    ground : GroundPlane
        Ground plane in geometry axes [m].

    Returns
    -------
    InducedRows
        The rows to add to :func:`direct_rows`.
    """
    origin, axes = outer.body._frame()
    normal = ground.normal @ axes
    height = outer.points @ normal - (ground.offset - ground.normal @ origin)
    points = outer.points - 2.0 * height[:, None] * normal
    up = outer.up - 2.0 * (outer.up @ normal) * normal
    ahead = np.array([1.0, 0.0, 0.0]) - normal[0] * normal
    sums = _part_sums(outer, points, up, ahead / np.linalg.norm(ahead), core=False)
    closure = _wash_sums(points, up, outer.weights, *straight_closure(outer))
    sums[outer.left] += closure[:len(outer.left)]
    sums[len(outer.whole):] += closure[len(outer.left):]
    return _finish(outer, -sums[:, 0], sums[:, 1])


def pitch_plane(body: SlenderBody, ref_point: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Return the direction of the normal force and the terms of the pitching moment of a body.

    The model has the vertical part only. The load is in the plane of the
    body axis and the geometry z axis.

    Parameters
    ----------
    body : SlenderBody
        The body.
    ref_point : numpy.ndarray
        Moment reference point in geometry axes [m], shape (3,).

    Returns
    -------
    up : numpy.ndarray
        Direction of the normal force in geometry axes [-], shape (3,).
    turn : float
        Part of the moment about the geometry y axis [-].
    arm : float
        Station of the reference point on the body axis [m].
    """
    origin, axes = body._frame()
    up = axes @ _upward(axes)
    return up, float(np.cross(up, axes[:, 0])[1]), float((ref_point - origin) @ axes[:, 0])
