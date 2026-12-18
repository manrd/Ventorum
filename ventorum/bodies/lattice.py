"""Add slender-body loads and tail onset to a continuous lifting surface."""

from __future__ import annotations

from collections import OrderedDict
from copy import copy
from dataclasses import dataclass, replace

import numpy as np
from numpy.polynomial import Polynomial
from scipy.spatial import cKDTree

from ventorum.aero.system import GroundPlane, freestream_direction, rotation_velocity
from ventorum.bodies.aerodynamics import _body_loads, isolated_loads, line_velocity
from ventorum.bodies.geometry import SlenderBody, validate_body
from ventorum.core.datatypes import Aircraft, FlightCondition
from ventorum.geometry.lattice import VortexLattice
from ventorum.utils.validation import _check_type

#: Quadrature results, keyed by every input value (bounded LRU).
_QUADRATURE_CACHE: OrderedDict = OrderedDict()
#: Largest number of quadrature results in the cache.
_QUADRATURE_CACHE_ENTRIES = 64

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(16)


def _linear(values):
    """Interpolate two end values on the unit interval."""
    return Polynomial([values[0], values[1] - values[0]])


def _crosses_sections(body, centres, x, start, end):
    """Check a family of parallel segments against one body interval [m].

    At each x the triangle cuts the section plane along a segment.
    Its two ends vary linearly between the limits of the interval.
    Contact without penetration leaves the surface exposed.
    """
    zc = np.interp(x, body.x, centres)
    if body.profile == "spheroid":
        station = _linear(x)
        a2 = b2 = (body.width[1] / body.length)**2 * (station - body.x[0]) * (body.x[-1] - station)
    else:
        a2 = _linear(np.interp(x, body.x, body.width) / 2)**2
        b2 = _linear(np.interp(x, body.x, body.height) / 2)**2

    y, z = _linear(start[:, 0]), _linear(start[:, 1] - zc)
    v, w = _linear(end[:, 0]), _linear(end[:, 1] - zc)
    # A first crossing is at a segment end or at a tangent to its line.
    # Test the extrema of both end residuals and the line residual.
    # The line direction is constant, even when a segment shrinks to a point.
    dy, dz = (end - start).sum(axis=0)
    residuals = (b2*y*y + a2*z*z - a2*b2, b2*v*v + a2*w*w - a2*b2,
                 (dz*y - dy*z)**2 - (dz*dz*a2 + dy*dy*b2))
    candidates = [0., 1.]
    for residual in residuals:
        candidates.extend(r.real for r in residual.deriv().roots() if np.isreal(r) and 0 < r.real < 1)

    # Clamp the closest point in the ellipse metric to the finite segment.
    t = np.asarray(candidates)
    aa, bb = a2(t), b2(t)
    py, pz = y(t), z(t)
    sy, sz = v(t) - py, w(t) - pz
    length2 = bb*sy*sy + aa*sz*sz
    u = np.clip(-(bb*py*sy + aa*pz*sz) / np.where(length2 > 0, length2, 1.), 0, 1)
    return np.any((aa > 0) & (bb > 0) & (bb*(py + u*sy)**2 + aa*(pz + u*sz)**2 < aa*bb))


def _crosses_body(surface, body):
    """Check the full strip faces [m] in body axes, including gaps between lattice nodes."""
    origin, axes = body._frame()
    le = (surface.edge_le - origin) @ axes
    te = (surface.edge_te - origin) @ axes
    centres = np.zeros_like(body.x) if body.centerline_z is None else body.centerline_z
    a, b = body.width.max() / 2, body.height.max() / 2
    lower = [body.x[0], -a, centres.min() - b]
    upper = [body.x[-1], a, centres.max() + b]
    faces = np.stack((le[:-1], le[1:], te[1:], te[:-1]), axis=1)
    overlap = np.all((faces.max(axis=1) > lower) & (faces.min(axis=1) < upper), axis=1)
    for face in faces[overlap]:
        for tri in (face[[0, 1, 2]], face[[0, 2, 3]]):
            # Split at the middle vertex. Each half has a base at fixed x.
            p, q, r = tri[np.argsort(tri[:, 0])]
            if p[0] == r[0]:
                halves = [(p, q, r)]
            else:
                mid = p + (r - p) * ((q[0] - p[0]) / (r[0] - p[0]))
                halves = [(tip, q, mid) for tip in (p, r) if tip[0] != q[0]]
            for tip, left, right in halves:
                dx = left[0] - tip[0]
                if dx == 0:
                    cuts = np.array([0., 1.])
                else:
                    cuts = np.unique(np.clip((body.x - tip[0]) / dx, 0, 1))
                for lo, hi in zip(cuts[:-1], cuts[1:]):
                    t = np.array([lo, hi])
                    start = tip[1:] + t[:, None] * (left[1:] - tip[1:])
                    end = tip[1:] + t[:, None] * (right[1:] - tip[1:])
                    if _crosses_sections(body, centres, tip[0] + t * dx, start, end):
                        return True
    return False


def _quadrature(body, targets, z, ground=None):
    """Return local stations, weights [m] and centre slopes [-] for exterior targets [m].

    Reuse the result while every input keeps the same values. Do not edit
    the returned arrays: the cache shares them.
    """
    heights = None if ground is None else ground.height(body.centers())
    # Key on the exact bytes of every input, so an in-place edit, a copy
    # with other values or a replaced body cannot hit. The module nodes
    # and weights are inputs too.
    key = (body.x.shape, body.x.tobytes(), z.shape, z.tobytes(),
           None if targets is None else (targets.shape, targets.dtype.str, targets.tobytes()),
           None if heights is None else (heights.shape, heights.tobytes()),
           body.separation_x, _NODES.tobytes(), _WEIGHTS.tobytes())
    entry = _QUADRATURE_CACHE.get(key)
    if entry is not None:
        _QUADRATURE_CACHE.move_to_end(key)
        return entry
    value = _quadrature_build(body, targets, z, ground, heights)
    for array in value:
        array.flags.writeable = False
    _QUADRATURE_CACHE[key] = value
    if len(_QUADRATURE_CACHE) > _QUADRATURE_CACHE_ENTRIES:
        _QUADRATURE_CACHE.popitem(last=False)
    return value


def _quadrature_build(body, targets, z, ground, heights):
    """Build the quadrature of :func:`_quadrature` without the cache."""
    # Resolve the line kernel even on a long interval beside a small tail.
    # Bisect until the interval is shorter than the nearest target distance.
    tree = cKDTree(targets) if targets is not None else None
    edges = body.x
    if ground is not None and body.separation_x is not None:
        edges = np.union1d(edges, [body.separation_x])
    while True:
        mid = (edges[1:] + edges[:-1]) / 2
        height = np.interp(mid, body.x, z)
        if tree is not None:
            distance, _ = tree.query(np.column_stack((mid, np.zeros_like(mid), height)))
        else:
            # All image points are below the wall. The height of each
            # real point bounds its distance to the entire image line.
            distance = np.interp(mid, body.x, heights)
        length = np.hypot(np.diff(edges), np.diff(np.interp(edges, body.x, z)))
        split = (length > distance) & (mid > edges[:-1]) & (mid < edges[1:])
        if not np.any(split):
            break
        edges = np.sort(np.concatenate((edges, mid[split])))
    half = np.diff(edges)[:, None] / 2
    x = (mid[:, None] + half * _NODES).ravel()
    slope = np.diff(z) / np.diff(body.x)
    return x, (half * _WEIGHTS).ravel(), slope[np.searchsorted(body.x[1:-1], x)]


def _transverse_velocity(
    body: SlenderBody, targets: np.ndarray, condition: FlightCondition, ref_point: np.ndarray | None,
    ground: GroundPlane | None = None,
) -> np.ndarray:
    """Return the body sidewash and upwash [m/s] at tail points [m].

    Use the sources and doublets of J. Katz and A. Plotkin (2001).
    The dipole area of each elliptic section is its displaced area plus
    its transverse added mass divided by density (J. N. Newman, Marine
    Hydrodynamics, chapter 4). Use the local incidence [rad] of Munk's
    cross flow, including rotation about the moment reference point [m].
    Only tails clear of all body sections receive this external field.
    """
    origin, axes = body._frame()
    local = (targets - origin) @ axes
    x, y, z = local.T
    centres = np.zeros_like(body.x) if body.centerline_z is None else body.centerline_z
    dz = z - np.interp(x, body.x, centres)
    outside = (x < body.x[0]) | (x > body.x[-1])
    if body.profile == "spheroid":
        outside |= np.pi * (y*y + dz*dz) > body.area(np.clip(x, body.x[0], body.x[-1]))
    else:
        a = np.interp(x, body.x, body.width) / 2
        b = np.interp(x, body.x, body.height) / 2
        outside |= (b*y)**2 + (a*dz)**2 > (a*b)**2
        outside |= (np.abs(y) > a) | (np.abs(dz) > b)
    velocity = np.zeros_like(local)
    if not np.any(outside):
        return velocity

    velocity[outside] = _body_velocity(body, targets[outside], condition, ref_point, ground)
    velocity[:, 0] = 0.
    return velocity


def _line_elements(body, condition, ref_point, targets=None, ground=None):
    """Return weighted line elements in local axes for the tail or the image interaction.

    Use the sources [m^3/s] of J. Katz and A. Plotkin (2001) and the
    dipole areas [m^2] of J. N. Newman (2018, equations 129 and 130).
    Include the local cross flow [m/s] and the rotation about ref_point [m].
    """
    origin, axes = body._frame()
    centres = np.zeros_like(body.x) if body.centerline_z is None else body.centerline_z
    x, weight, slope = _quadrature(body, targets, centres, ground)
    points = np.column_stack((x, np.zeros_like(x), np.interp(x, body.x, centres)))
    area = body.area(x)
    if body.profile == "spheroid":
        added = np.column_stack((area, area))
    else:
        a = np.interp(x, body.x, body.width) / 2
        b = np.interp(x, body.x, body.height) / 2
        added = np.pi * np.column_stack((b*b, a*a))
    direction = freestream_direction(condition.alpha, condition.beta) @ axes
    cross = np.zeros_like(points)
    cross[:, 1] = condition.V_inf * np.arcsin(np.clip(direction[1], -1, 1))
    cross[:, 2] = condition.V_inf * (np.arctan2(direction[2], direction[0]) - slope)
    rotation = rotation_velocity(condition, origin + points @ axes.T, ref_point)
    if rotation is not None:
        cross[:, 1:] += rotation @ axes[:, 1:]
    sources = condition.V_inf * body.area_slope(x) * weight
    doublets = np.zeros_like(points)
    doublets[:, 1:] = cross[:, 1:] * (area[:, None] + added) * weight[:, None]
    return points, sources, doublets, weight[:, None] * np.column_stack((area, area[:, None] + added))


def _body_velocity(body, targets, condition, ref_point, ground):
    """Return the full exterior velocity perturbation [m/s] at targets [m].

    Reflect the field point and then its velocity (Katz and Plotkin,
    2001, section 6.8). This reflects each vector doublet and keeps
    each source sign. Project onto the transverse axes only at a tail.
    """
    origin, axes = body._frame()
    local = (targets - origin) @ axes
    points, sources, doublets, _ = _line_elements(body, condition, ref_point, targets=local)
    induced = line_velocity(local, points, sources, doublets) @ axes.T
    if ground is not None:
        mirror = (ground.reflect_points(targets) - origin) @ axes
        induced += ground.reflect_directions(line_velocity(mirror, points, sources, doublets) @ axes.T)
    return induced


@dataclass(frozen=True)
class _BodyModel:
    """Store the bodies and the exposed-tail calculation for one lattice."""

    bodies: tuple[SlenderBody, ...]
    tail: np.ndarray
    symmetric: bool
    warnings: tuple[str, ...]
    wash_note: str
    ground: GroundPlane | None = None

    def for_ground(self, ground: GroundPlane | None) -> _BodyModel:
        """Use the plane of one case. Keep the shared model unchanged."""
        return self if ground is self.ground else replace(self, ground=ground)

    def wash(self, points, strips, condition, ref_point):
        """Return the wash [m/s] at points [m] with their lattice strip indices."""
        mask = self.tail[strips]
        velocity = np.zeros_like(points)
        targets = points[mask]
        for body in self.bodies:
            velocity[mask] += _transverse_velocity(body, targets, condition, ref_point, self.ground)
        return velocity

    def add_loads(self, loads, condition, S_ref, b_ref, c_ref, ref_point):
        """Add the body loads about the same reference point [m].

        Use the Munk moment with Multhopp's elliptic-section weighting,
        without the wing-induced upwash and downwash on the body.
        Use the aircraft area [m^2], span and chord [m]. Keep the surface
        span efficiency because the body adds no induced drag.
        """
        bodies = [isolated_loads(body, condition, S_ref, b_ref, c_ref, ref_point) for body in self.bodies]
        if self.ground is not None:
            from ventorum.bodies.ground import image_loads

            for i, (body, free) in enumerate(zip(self.bodies, bodies)):
                force, moment = image_loads(body, condition, ref_point, self.ground)
                bodies[i] = _body_loads(free.force + force, free.moment + moment, condition, S_ref, b_ref, c_ref)
        loads.extras["body_loads"] = bodies
        totals = loads.totals
        for body in bodies:
            loads.extras["force_total_body"] += body.force
            loads.extras["moment_total_geometry_axes"] += body.moment
            totals.CL += body.CL
            totals.CY += body.CY
            totals.Cl += body.Cl
            totals.Cm += body.Cm
            totals.Cn += body.Cn


def bind_bodies(lattice: VortexLattice, aircraft: Aircraft) -> None:
    """Attach a private snapshot to the solver lattice. Keep the surface cache clean."""
    _check_type("bodies", aircraft.bodies, list)
    warnings = []
    span = aircraft._auto_reference_values()["b_ref"]
    for body in aircraft.bodies:
        validate_body(body)
        f = body.fineness()
        tau = np.max(body.width) / span
        if f < 4:
            warnings.append(f"[{body.name}] Body fineness {f:.3g} is below the checked slender-body range.")
        if tau > 0.30:
            warnings.append(f"[{body.name}] Body radius ratio tau = {tau:.3g} exceeds the carry-over check range.")

    # A tail is aft of the main wing. Keep all joined wing panels and
    # mirror copies in the same group, independent of names and list order.
    main = aircraft.main_surface_index()
    groups = lattice.strip_core_group
    wing = groups == groups[lattice.surfaces[main].strips.start]
    aft = aircraft.root_point("te")[0]
    tail = np.zeros(lattice.n_strips, dtype=bool)
    names = []
    for surface in lattice.surfaces:
        if wing[surface.strips.start] or np.min(surface.edge_le[:, 0]) <= aft:
            continue
        # A continuous tail already carries the lift across the body.
        if any(_crosses_body(surface, body) for body in aircraft.bodies):
            continue
        tail[surface.strips] = True
        names.append(surface.name)
    bodies = tuple(body.clone() for body in aircraft.bodies)
    symmetric = not tail.any() or all(b.position[1] == b.roll == b.yaw == 0 for b in bodies)
    note = "Body wash on " + (", ".join(names) or "no surfaces") + "."
    model = _BodyModel(bodies, tail, symmetric, tuple(warnings), note)
    # Give the body lattice its own shallow copy of the geometry cache.
    # The copy keeps the cache type, so the side-car attributes (for
    # example the wake rows of the trust check) stay available. It also
    # keeps the wake cores of an earlier surface solve, with or without
    # images. The cache of the surface lattice does not change.
    lattice.geom_cache = copy(lattice.geom_cache)
    lattice.geom_cache["body_model"] = model
