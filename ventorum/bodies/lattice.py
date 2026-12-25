"""Add slender-body loads and tail onset to a continuous lifting surface."""

from __future__ import annotations

from collections import OrderedDict
from copy import copy
from dataclasses import dataclass, replace

import numpy as np
from numpy.polynomial import Polynomial
from scipy.spatial import cKDTree

from ventorum.aero.system import GroundPlane, freestream_direction, lift_direction, rotation_velocity
from ventorum.bodies.aerodynamics import BodyLoads, _body_loads, _pitch_loads, isolated_loads, line_velocity
from ventorum.bodies.geometry import SlenderBody, _body_gap, validate_body
from ventorum.bodies.induced import (
    InducedRows,
    Junction,
    direct_rows,
    image_rows,
    outer_vortices,
    pitch_plane,
    surface_vortices,
)
from ventorum.core.datatypes import Aircraft, FlightCondition
from ventorum.core.errors import GroundStrikeError
from ventorum.core.trust import _body_field_notes
from ventorum.geometry.lattice import VortexLattice
from ventorum.utils.validation import _check_type

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(16)

#: Numbers [-] of body sets kept per lattice and of ground planes kept per set.
_KEPT_FIELDS, _KEPT_PLANES = 4, 32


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
    """Return local stations, weights [m] and centre slopes [-] for exterior targets [m]."""
    # Resolve the line kernel even on a long interval beside a small tail.
    # Bisect until the interval is shorter than the nearest target distance.
    tree = cKDTree(targets) if targets is not None else None
    edges = body.x
    if ground is not None:
        heights = ground.height(body.centers())
        if np.min(heights) <= 0:
            # No interval is shorter than a distance of zero or less: the bisection would not stop.
            raise GroundStrikeError(f"Body '{body.name}' touches or crosses the ground. "
                                    f"Minimum clearance {_body_gap(body, ground):g} m.")
        if body.separation_x is not None:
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


class _SurfaceField:
    """The bodies of an aircraft in the field of the vortices of one lattice.

    The coefficients depend only on the geometry and on the ground plane, so
    they are calculated once, at their first use (see
    :mod:`ventorum.bodies.induced`). ``crosses`` is True where a surface
    passes through a body, shape (n_bodies, n_surfaces).
    """

    def __init__(self, bodies: tuple[SlenderBody, ...], lattice: VortexLattice):
        self.bodies = bodies
        self.names = tuple(surface.name for surface in lattice.surfaces)
        self.arrays = self._arrays(lattice)
        self.crosses = np.array([[_crosses_body(surface, body) for surface in lattice.surfaces]
                                 for body in bodies]).reshape(len(bodies), len(lattice.surfaces))
        self.vortices = surface_vortices(lattice)
        self._outer = self._direct = None
        self._images: OrderedDict = OrderedDict()
        self._facts: dict[int, list[dict]] = {}

    @staticmethod
    def _arrays(lattice) -> tuple:
        return lattice.a, lattice.b, lattice.a_te, lattice.b_te, lattice.a_kink, lattice.b_kink

    def valid_for(self, lattice: VortexLattice) -> bool:
        """Return True if the lattice still has the points [m] of this field."""
        return all(old is new for old, new in zip(self.arrays, self._arrays(lattice), strict=True))

    @property
    def outer(self) -> tuple:
        """The vortices outside each body."""
        if self._outer is None:
            self._outer = tuple(outer_vortices(body, self.vortices, crosses)
                                for body, crosses in zip(self.bodies, self.crosses, strict=True))
        return self._outer

    def rows(self, ground: GroundPlane | None) -> tuple[InducedRows, ...]:
        """Return the coefficients of each body in free air or above a plane."""
        if self._direct is None:
            self._direct = tuple(direct_rows(outer) for outer in self.outer)
        if ground is None:
            return self._direct
        key = (ground.normal.tobytes(), float(ground.offset))
        rows = self._images.get(key)
        if rows is None:
            images = (image_rows(outer, ground) for outer in self.outer)
            rows = tuple(InducedRows(direct.force + image.force, direct.moment + image.moment)
                         for direct, image in zip(self._direct, images, strict=True))
            self._images[key] = rows
            while len(self._images) > _KEPT_PLANES:
                self._images.popitem(last=False)
        return rows

    def facts(self, main: int) -> list[dict]:
        """Return the geometry of each body for ``ventorum.core.trust._body_field_notes``.

        *main* is the index of the main wing. A fin in the plane of the body
        axis gives no load, so its junction is not a part of the facts.
        """
        if main in self._facts:
            return self._facts[main]
        group = self.vortices.group
        carries = np.array([outer.carries for outer in self.outer])
        shared = [np.count_nonzero(carries[:, group == g].any(axis=1)) > 1 for g in group]
        facts = []
        for body, outer, crosses in zip(self.bodies, self.outer, self.crosses, strict=True):
            junctions = []
            for k in np.flatnonzero(crosses & ~outer.central):
                sides = [Junction(*side) for side in outer.junction[k]]
                side = max(sides, key=lambda junction: junction.ratio)
                middle = side.station + 0.25 * side.chord
                junctions.append(dict(
                    surface=self.names[k], main=bool(outer.carries[k] and group[k] == group[main]),
                    upright=bool(outer.upright[k]), radius=side.ratio,
                    height=max(abs(junction.height) for junction in sides), chord=side.chord, aspect=side.aspect,
                    nose=middle - body.x[0], tail=body.x[-1] - middle,
                    ahead=(side.station - body.x[0]) / body.length, partial=bool(outer.partial[k])))
            facts.append(dict(
                fineness=body.fineness(), section=float(np.max(body.height) / np.max(body.width)),
                junctions=junctions, clears=bool(outer.clears.any()),
                shared=any(shared[k] for k in np.flatnonzero(outer.carries)),
                beside=bool(body.position[1] or body.roll or body.yaw), blunt_nose=bool(body.area(body.x[0]) > 0.0),
                open_end=body.separation_x is not None or bool(body.area(body.x[-1]) > 0.0)))
        self._facts[main] = facts
        return facts


def _surface_field(lattice: VortexLattice, bodies: tuple[SlenderBody, ...]) -> _SurfaceField:
    """Return the field of the lattice at the bodies from the geometry cache."""
    def key(body):
        centre = None if body.centerline_z is None else body.centerline_z.tobytes()
        return (body.profile, body.separation_x, body.roll, body.pitch, body.yaw, body.mirror_y, centre,
                *(value.tobytes() for value in (body.x, body.width, body.height, body.position)))

    fields = lattice.geom_cache.setdefault("body_fields", OrderedDict())
    name = tuple(key(body) for body in bodies)
    field = fields.get(name)
    if field is None or not field.valid_for(lattice):
        field = fields[name] = _SurfaceField(bodies, lattice)
        while len(fields) > _KEPT_FIELDS:
            fields.popitem(last=False)
    return field


@dataclass(frozen=True)
class _BodyModel:
    """Store the bodies and the exposed-tail calculation for one lattice."""

    bodies: tuple[SlenderBody, ...]
    tail: np.ndarray
    symmetric: bool
    warnings: tuple[str, ...]
    wash_note: str
    field: _SurfaceField
    main: int
    ground: GroundPlane | None = None

    def for_ground(self, ground: GroundPlane | None) -> _BodyModel:
        """Use the plane of one case. Keep the shared model unchanged."""
        return self if ground is self.ground else replace(self, ground=ground)

    def for_lattice(self, lattice: VortexLattice) -> _BodyModel:
        """Use the vortices of a lattice that was changed after the bodies were attached to it."""
        return self if self.field.valid_for(lattice) else replace(self, field=_SurfaceField(self.bodies, lattice))

    def field_notes(self, condition: FlightCondition, ground: GroundPlane | None) -> list[str]:
        """Return the trust notes on the load of the bodies in the field of the surfaces."""
        facts = [{**fact, "name": body.name, "clearance": None if ground is None else _body_gap(body, ground)}
                 for body, fact in zip(self.bodies, self.field.facts(self.main), strict=True)]
        lateral = bool(condition.beta or condition.p or condition.r)
        return _body_field_notes(facts, lateral=lateral)

    def wash(self, points, strips, condition, ref_point):
        """Return the wash [m/s] at points [m] with their lattice strip indices."""
        mask = self.tail[strips]
        velocity = np.zeros_like(points)
        targets = points[mask]
        for body in self.bodies:
            velocity[mask] += _transverse_velocity(body, targets, condition, ref_point, self.ground)
        return velocity

    def induced_loads(self, gamma, condition, S_ref, c_ref, ref_point) -> list[BodyLoads]:
        """Return the load of each body in the field of the surfaces.

        *gamma* is the circulation of each panel [m^2/s]. A wing that crosses
        the body gives a pitching moment only. A surface that clears the
        body, a fin beside its axis and a surface at an end of the body also
        give a force. The model has the vertical part only: the force is
        along the lift direction, and there is no side force, rolling moment
        or yawing moment.
        """
        direction = lift_direction(condition.alpha)
        momentum = condition.rho * condition.V_inf
        loads = []
        for body, rows in zip(self.bodies, self.field.rows(self.ground), strict=True):
            up, turn, arm = pitch_plane(body, ref_point)
            normal = momentum * float(rows.force @ gamma)
            moment = turn * (momentum * float(rows.moment @ gamma) + arm * normal)
            loads.append(_pitch_loads(normal * float(up @ direction), moment, condition, S_ref, c_ref))
        return loads

    def add_loads(self, loads, condition, S_ref, b_ref, c_ref, ref_point, gamma):
        """Add the body loads about the same reference point [m].

        Use the Munk moment with Multhopp's elliptic-section weighting, and
        add the load in the field of the surfaces with the circulation
        *gamma* [m^2/s] of the panels (:meth:`induced_loads`). Use the
        aircraft area [m^2], span and chord [m]. Keep the surface span
        efficiency because the body adds no induced drag.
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
        induced = self.induced_loads(gamma, condition, S_ref, c_ref, ref_point)
        loads.extras["body_induced_loads"] = induced
        for body in induced:
            loads.extras["moment_total_geometry_axes"][1] += body.moment[1]
            totals.Cm += body.Cm
            # Without a surface that gives a force, the lift and the force keep every bit.
            if body.CL != 0.0:
                loads.extras["force_total_body"] += body.force
                totals.CL += body.CL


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
    bodies = tuple(body.clone() for body in aircraft.bodies)
    field = _surface_field(lattice, bodies)
    main = aircraft.main_surface_index()
    groups = lattice.strip_core_group
    wing = groups == groups[lattice.surfaces[main].strips.start]
    aft = aircraft.root_point("te")[0]
    tail = np.zeros(lattice.n_strips, dtype=bool)
    names = []
    for surface, crosses in zip(lattice.surfaces, field.crosses.any(axis=0), strict=True):
        if wing[surface.strips.start] or np.min(surface.edge_le[:, 0]) <= aft:
            continue
        # A continuous tail already carries the lift across the body.
        if crosses:
            continue
        tail[surface.strips] = True
        names.append(surface.name)
    symmetric = not tail.any() or all(b.position[1] == b.roll == b.yaw == 0 for b in bodies)
    note = "Body wash on " + (", ".join(names) or "no surfaces") + "."
    model = _BodyModel(bodies, tail, symmetric, tuple(warnings), note, field, main)
    # Give the body lattice its own shallow copy of the geometry cache.
    # The copy keeps the cache type, so the side-car attributes (for
    # example the wake rows of the trust check) stay available. It also
    # keeps the wake cores of an earlier surface solve, with or without
    # images. The surface lattice does not get the body model. Its cache
    # keeps only the coefficients of the last body sets, which a surface
    # solve does not read.
    lattice.geom_cache = copy(lattice.geom_cache)
    lattice.geom_cache["body_model"] = model
