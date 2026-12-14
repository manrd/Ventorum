"""Add slender-body loads and tail onset to a continuous lifting surface."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from ventorum.aero.system import freestream_direction, rotation_velocity
from ventorum.bodies.aerodynamics import isolated_loads, line_velocity
from ventorum.bodies.geometry import SlenderBody, validate_body
from ventorum.core.datatypes import Aircraft, FlightCondition
from ventorum.geometry.lattice import VortexLattice
from ventorum.utils.validation import _check_type

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(16)


def _quadrature(body, targets, z):
    """Return local stations, weights [m] and centre slopes [-] for exterior targets [m]."""
    # Resolve the line kernel even on a long interval beside a small tail.
    # Bisect until the interval is shorter than the nearest target distance.
    tree = cKDTree(targets)
    edges = body.x
    while True:
        mid = (edges[1:] + edges[:-1]) / 2
        height = np.interp(mid, body.x, z)
        distance, _ = tree.query(np.column_stack((mid, np.zeros_like(mid), height)))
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
) -> np.ndarray:
    """Return the body sidewash and upwash [m/s] at tail points [m].

    Use the sources and doublets of J. Katz and A. Plotkin (2001).
    The dipole area of each elliptic section is its displaced area plus
    its transverse added mass divided by density (J. N. Newman, Marine
    Hydrodynamics, chapter 4). Use the local incidence [rad] of Munk's
    cross flow, including rotation about the moment reference point [m].
    The external field applies only to the exposed part of the tail.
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

    x, weight, slope = _quadrature(body, local[outside], centres)
    points = np.column_stack((x, np.zeros_like(x), np.interp(x, body.x, centres)))
    area = body.area(x)
    if body.profile == "spheroid":
        added = area[:, None]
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
    induced = line_velocity(local[outside], points, sources, doublets)
    velocity[outside, 1:] = induced @ axes[1:].T
    return velocity


@dataclass(frozen=True)
class _BodyModel:
    """Store the bodies and the exposed-tail calculation for one lattice."""

    bodies: tuple[SlenderBody, ...]
    tail: np.ndarray
    symmetric: bool
    warnings: tuple[str, ...]

    def wash(self, points, strips, condition, ref_point):
        """Return the wash [m/s] at points [m] with their lattice strip indices."""
        mask = self.tail[strips]
        velocity = np.zeros_like(points)
        targets = points[mask]
        for body in self.bodies:
            velocity[mask] += _transverse_velocity(body, targets, condition, ref_point)
        return velocity

    def add_loads(self, loads, condition, S_ref, b_ref, c_ref, ref_point):
        """Add the Munk and Multhopp loads about the same reference point [m].

        Use the aircraft area [m^2], span and chord [m]. The continuous
        wing carries the root lift. No body term enters the induced drag.
        """
        bodies = [isolated_loads(body, condition, S_ref, b_ref, c_ref, ref_point) for body in self.bodies]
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
        if totals.CDi > 1e-12:
            totals.e = totals.CL**2 / (np.pi * totals.AR * totals.CDi)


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
    for surface in lattice.surfaces:
        if not wing[surface.strips.start] and np.min(surface.edge_le[:, 0]) > aft:
            tail[surface.strips] = True
    bodies = tuple(body.clone() for body in aircraft.bodies)
    symmetric = not tail.any() or all(b.position[1] == b.roll == b.yaw == 0 for b in bodies)
    model = _BodyModel(bodies, tail, symmetric, tuple(warnings))
    lattice.geom_cache = {**lattice.geom_cache, "body_model": model}
