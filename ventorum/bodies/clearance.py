"""Include the full body skin in ground placement and bank limits."""

from __future__ import annotations

from dataclasses import fields

import numpy as np

from ventorum.aero.system import GroundPlane, ground_normal
from ventorum.bodies.geometry import _body_gap, _clearance_sections
from ventorum.geometry.lattice import VortexLattice


def _low_points(body, normal):
    """Return the lowest point [m] of each section along the unit normal."""
    centres, radii = _clearance_sections(body)
    _, axes = body._frame()
    projection = radii * (normal @ axes)
    extent = np.linalg.norm(projection, axis=1, keepdims=True)
    return centres - (radii * projection / np.where(extent > 0, extent, 1.)) @ axes.T


class _BodyProbe(VortexLattice):
    """Keep body points on a private copy of the surface clearance probe."""

    def all_points(self):
        """Include the body belly points [m] for callers that use the point cloud."""
        return np.vstack([super().all_points(), self.geom_cache["body_points"]])


def body_probe(lattice, bodies):
    """Add the level ground supports to a probe without changing the surface cache."""
    snapshot = tuple(body.clone() for body in bodies)
    points = np.vstack([_low_points(body, np.array([0., 0., 1.])) for body in snapshot])
    data = {field.name: getattr(lattice, field.name) for field in fields(VortexLattice)}
    data["geom_cache"] = {**lattice.geom_cache, "probe_bodies": snapshot, "body_points": points}
    return _BodyProbe(**data)


def probe_gap(probe, plane, gap):
    """Include the exact signed body clearance [m] for the given plane."""
    for body in probe.geom_cache.get("probe_bodies", ()):
        gap = min(gap, _body_gap(body, plane))
    return gap


def first_body_contact(bodies, h, alpha, beta, ref_point, limit):
    """Return the first bank contact [deg] in either direction up to limit [deg].

    Hold the pivot [m] at height h [m]. For fixed alpha and beta [rad],
    the plane normal is linear in the sine and cosine of bank. Equate
    the centre height to the support radius. Square and substitute the
    tangent of half the angle. This gives a quartic for each ellipse or
    spheroid. The first root from a clear attitude is on the lower skin.
    """
    up = ground_normal(alpha, beta)
    side = ground_normal(alpha, beta, np.pi / 2)
    plane = GroundPlane(up, ref_point @ up - h)
    for body in bodies:
        if _body_gap(body, plane) <= 0:
            return 0.
        centres, radii = _clearance_sections(body)
        _, axes = body._frame()
        for centre, radius in zip(centres, radii):
            arm = centre - ref_point
            a, b = arm @ up, arm @ side
            c, s = radius * (up @ axes), radius * (side @ axes)
            height = [h + a, 2*b, h - a]
            polynomial = np.convolve(height, height)
            for axis in np.stack((c, 2*s, -c), axis=1):
                polynomial -= np.convolve(axis, axis)
            # Use the unsquared height at a pointed tip. A repeated
            # root of the quartic can split into a complex pair.
            roots = np.polynomial.polynomial.polyroots(polynomial if radius.any() else height)
            for root in roots:
                angle = 2 * np.arctan(root.real)
                if not np.isreal(root):
                    # At tangency the root can also be double. Check
                    # the distance at its real part before accepting it.
                    cos, sin = np.cos(angle), np.sin(angle)
                    gap = h + a*cos + b*sin - np.linalg.norm(c*cos + s*sin)
                    if abs(gap) > 64 * np.finfo(float).eps * (abs(h) + np.linalg.norm(arm) + radius.max()):
                        continue
                limit = min(limit, float(np.degrees(abs(angle))))
    return limit
