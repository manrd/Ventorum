"""Define slender bodies with elliptic sections in geometry axes."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
from scipy.integrate import quad

from ventorum.aero.system import GroundPlane
from ventorum.core.datatypes import Aircraft, _reject_boolean_numbers
from ventorum.core.errors import GroundStrikeError, InputError, ValidityError
from ventorum.geometry.transform import rotation_matrix
from ventorum.solvers.factory import resolve_solver_type
from ventorum.utils.validation import (
    LENGTH_LIMIT_M,
    _check_angle,
    _check_array,
    _check_boolean,
    _check_length,
    _check_type,
)

#: Outward margin [-] of the coarse junction check, relative to the largest
#: body section dimension. The skin points of the coarse mesh lie on flat
#: facets inside the curved wing skin; this small margin catches a surface
#: that touches the body between the sample points.
_JUNCTION_SKIN_TOLERANCE = 1.0e-3


def _length_array(label: str, value) -> np.ndarray:
    """Convert real lengths [m] without accepting strings or discarding imaginary parts."""
    _reject_boolean_numbers(value, label)
    try:
        values = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise InputError(f"{label} must contain real lengths [m].") from exc
    if values.dtype.kind not in "iuf":
        raise InputError(f"{label} must contain real lengths [m].")
    return np.asarray(values, dtype=float)


@dataclass(slots=True)
class SlenderBody:
    """A body with elliptic sections normal to its local x axis.

    Parameters
    ----------
    x : array_like
        Increasing local axial stations [m], from nose to tail.
    width, height : array_like
        Full dimensions [m] along local y and z at each station.
    name : str
        Body label.
    centerline_z : array_like or None
        Vertical offsets of the section centres [m]. None means zero.
    position : array_like
        Location of the local origin in geometry axes [m].
    roll, pitch, yaw : float
        Attitude [rad] as in :func:`ventorum.geometry.transform.rotation_matrix`.
    mirror_y : bool
        Reflect the complete geometry in the plane y = 0.
    separation_x : float or None
        Last local station [m] for the load integral. None uses the tail.
        This value does not change the geometry or the drag inputs.
    profile : {"linear", "spheroid"}
        Join the dimensions by straight lines, or use an exact spheroid
        of revolution defined by its two tips and its middle section.
    """

    x: np.ndarray
    width: np.ndarray
    height: np.ndarray
    name: str = "Body"
    centerline_z: np.ndarray | None = None
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    mirror_y: bool = False
    separation_x: float | None = None
    profile: Literal["linear", "spheroid"] = "linear"

    def __setattr__(self, name: str, value) -> None:
        # Own the input arrays also when a caller replaces a station table.
        if name in ("x", "width", "height", "position") or (name == "centerline_z" and value is not None):
            value = _length_array(name, value).copy()
        object.__setattr__(self, name, value)

    def __post_init__(self) -> None:
        """Check the complete body after all arrays are available."""
        validate_body(self)

    def clone(self) -> SlenderBody:
        """Return an independent copy of the body."""
        return replace(self)

    def mirrored(self, name: str | None = None) -> SlenderBody:
        """Return an independent copy reflected across y = 0."""
        return replace(self, name=name if name is not None else f"{self.name} (mirror)", mirror_y=not self.mirror_y)

    @property
    def length(self) -> float:
        """Axial length [m]."""
        return float(self.x[-1] - self.x[0])

    def _frame(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the origin [m] and right-handed local axes as columns."""
        sign = -1 if self.mirror_y else 1
        return self.position * np.array([1, sign, 1]), rotation_matrix(sign * self.roll, self.pitch, sign * self.yaw)

    def centers(self) -> np.ndarray:
        """Return section centres [m] in geometry axes, shape (n, 3)."""
        origin, axes = self._frame()
        centers = origin + np.outer(self.x, axes[:, 0])
        if self.centerline_z is not None:
            centers += np.outer(self.centerline_z, axes[:, 2])
        return centers

    def _station(self, x) -> np.ndarray:
        """Check query stations [m] before interpolation."""
        x = _length_array("x", x)
        if not np.all((x >= self.x[0]) & (x <= self.x[-1])):
            raise InputError(f"[{self.name}] x [m] must be on the body.")
        return x

    def _spheroid_area(self, x):
        """Return the area [m^2] of the circular section at x [m]."""
        return np.pi * (self.width[1] / self.length)**2 * (x - self.x[0]) * (self.x[-1] - x)

    def area(self, x: float | np.ndarray) -> float | np.ndarray:
        """Return section area [m^2] at local x [m]."""
        x = self._station(x)
        if self.profile == "spheroid":
            return self._spheroid_area(x)
        return np.pi / 4 * np.interp(x, self.x, self.width) * np.interp(x, self.x, self.height)

    def area_slope(self, x: float | np.ndarray) -> float | np.ndarray:
        """Return dS/dx [m] at x [m]. Use the right slope except at the tail."""
        x = self._station(x)
        if self.profile == "spheroid":
            return np.pi * (self.width[1] / self.length)**2 * (self.x[0] + self.x[-1] - 2 * x)
        i = np.searchsorted(self.x[1:-1], x, side="right")
        dw = np.diff(self.width)[i]
        dh = np.diff(self.height)[i]
        return np.pi / 4 * (np.interp(x, self.x, self.width) * dh
                            + np.interp(x, self.x, self.height) * dw) / np.diff(self.x)[i]

    def volume(self) -> float:
        """Return the volume [m^3]. Each section area is quadratic in x [m]."""
        mid = (self.x[1:] + self.x[:-1]) / 2
        area = self.area(self.x)
        return float(np.diff(self.x) @ (area[:-1] + 4 * self.area(mid) + area[1:]) / 6)

    def base_area(self) -> float:
        """Return the geometric tail area [m^2] for the base drag input."""
        return float(self.area(self.x[-1]))

    def fineness(self) -> float:
        """Return length divided by the largest equal-area diameter [-]."""
        largest = np.max(self.width * self.height)
        # A wide, shallow ellipse can change to a narrow, tall one.
        # The maximum of width times height can be between stations.
        dw, dh = np.diff(self.width), np.diff(self.height)
        curved = dw * dh < 0
        if np.any(curved):
            w, h = self.width[:-1][curved], self.height[:-1][curved]
            dw, dh = dw[curved], dh[curved]
            t = np.clip(-(w * dh + h * dw) / (2 * dw * dh), 0, 1)
            largest = max(largest, np.max((w + t * dw) * (h + t * dh)))
        return float(self.length / np.sqrt(largest))

    def wetted_area(self) -> float:
        """Return the skin area [m^2], without end faces or junction cutouts."""
        if self.profile == "spheroid":
            radius = self.width[1] / 2
            e = np.sqrt(1 - self.fineness()**-2)
            ratio = np.arcsin(e) / e if e else 1.0
            return float(2 * np.pi * radius * (radius + self.length / 2 * ratio))
        z = self.centerline_z if self.centerline_z is not None else np.zeros_like(self.x)
        a, b = self.width / 2, self.height / 2
        return sum(_skin(dx, a[i], b[i], a[i + 1] - a[i], b[i + 1] - b[i], z[i + 1] - z[i])
                   for i, dx in enumerate(np.diff(self.x)))


def _skin(dx, a, b, da, db, dz) -> float:
    """Integrate the surface element [m^2] between two sections. Lengths are in m."""
    # y = A cos(theta), z = z_c + B sin(theta). The two sides are symmetric.
    def strip(theta):
        c, s = np.cos(theta), np.sin(theta)

        def element(t):
            width, height = a + t * da, b + t * db
            axial = da * height * c**2 + width * (db * s + dz) * s
            return np.sqrt(axial**2 + dx**2 * ((height * c)**2 + (width * s)**2))

        return quad(element, 0, 1, epsabs=0, epsrel=1e-13)[0]

    return 2 * quad(strip, -np.pi / 2, np.pi / 2, epsabs=0, epsrel=1e-13)[0]


def validate_body(body: SlenderBody) -> None:
    """Check a body at construction or after edits. Raise InputError on invalid input."""
    _check_type("body", body, SlenderBody)
    if not isinstance(body.name, str) or not body.name.strip():
        raise InputError("Body name must be a non-empty string.")

    def lengths(key, size):
        label = f"[{body.name}] {key} [m]"
        values = _check_array(label, getattr(body, key), (size,))
        if np.any(np.abs(values) > LENGTH_LIMIT_M):
            raise InputError(f"{label} exceeds the size limit of {LENGTH_LIMIT_M:g} m.")
        return values

    x = lengths("x", None)
    if len(x) < 2 or np.any(np.diff(x) <= 0):
        raise InputError(f"[{body.name}] x needs at least two strictly increasing stations [m].")
    _check_length("body length", x[-1] - x[0])
    width, height = lengths("width", len(x)), lengths("height", len(x))
    if np.any(width < 0) or np.any(height < 0) or not np.any(width * height > 0):
        raise InputError(f"[{body.name}] width and height [m] must be non-negative with a positive section area.")
    lengths("position", 3)
    z = lengths("centerline_z", len(x)) if body.centerline_z is not None else None
    for key in ("roll", "pitch", "yaw"):
        _check_angle(key, getattr(body, key))
    _check_boolean("mirror_y", body.mirror_y)
    if body.separation_x is not None:
        end = _check_length("separation_x", body.separation_x)
        if not x[0] < end <= x[-1]:
            raise InputError(f"[{body.name}] separation_x [m] must be after the nose and at or before the tail.")
    if body.profile == "spheroid":
        if (len(x) != 3 or not np.array_equal(width, height) or width[0] != 0 or width[-1] != 0
                or width[1] > x[-1] - x[0] or not np.isclose(x[1] - x[0], x[-1] - x[1], rtol=1e-12, atol=0)
                or (z is not None and np.any(z != z[0]))):
            raise InputError("A prolate spheroid needs two pointed tips, a circular middle section and a straight axis.")
    elif body.profile != "linear":
        raise InputError("Use 'linear' or 'spheroid' for the body profile.")


def _inside_body_points(body: SlenderBody, points: np.ndarray, tolerance: float = 0.0) -> np.ndarray:
    """Return a boolean mask of the points that lie inside or on the body.

    Parameters
    ----------
    body : SlenderBody
        Body definition [m].
    points : numpy.ndarray
        Point coordinates in geometry axes with shape (N, 3) in m.
    tolerance : float, optional
        Outward margin of the section ellipse [m]. A point in the margin
        counts as inside. Default zero.

    Returns
    -------
    numpy.ndarray
        True for each point inside the body or on its skin, shape (N,).
    """
    origin, axes = body._frame()
    local = (np.asarray(points, dtype=float) - origin) @ axes
    x, y, z = local[:, 0], local[:, 1], local[:, 2]
    x0, x1 = float(body.x[0]), float(body.x[-1])
    span = x1 - x0
    mask = (x >= x0) & (x <= x1)
    if body.profile == "spheroid":
        radius_mid = 0.5 * float(body.width[1])
        centre = 0.5 * (x0 + x1)
        half = 0.5 * span
        u = np.clip((x - centre) / half, -1.0, 1.0)
        a = radius_mid * np.sqrt(np.maximum(1.0 - u * u, 0.0))
        b = a.copy()
        zc = np.full_like(x, float(body.centerline_z[0]) if body.centerline_z is not None else 0.0)
    else:
        a = 0.5 * np.interp(x, body.x, body.width)
        b = 0.5 * np.interp(x, body.x, body.height)
        zc = (np.interp(x, body.x, body.centerline_z) if body.centerline_z is not None
              else np.zeros_like(x))
    valid = mask & (a > 0.0) & (b > 0.0)
    if tolerance > 0.0:
        a = a + float(tolerance)
        b = b + float(tolerance)
    inside = np.zeros(x.shape[0], dtype=bool)
    radial = (y[valid] / a[valid]) ** 2 + ((z[valid] - zc[valid]) / b[valid]) ** 2
    inside[valid] = radial <= 1.0 + 1.0e-7
    return inside


def _body_bounds(body: SlenderBody) -> tuple[np.ndarray, np.ndarray]:
    """Return a conservative axis-aligned bounding box [m] of a body.

    The box holds every point of the body surface in geometry axes. The
    stations bound the linear profile exactly; the spheroid middle section
    bounds the spheroid radius.

    Parameters
    ----------
    body : SlenderBody
        Body definition [m].

    Returns
    -------
    tuple of numpy.ndarray
        Lower and upper corner [m] with shape (3,).
    """
    origin, axes = body._frame()
    xs = np.asarray(body.x, dtype=float)
    centres = origin[None, :] + np.outer(xs, axes[:, 0])
    if body.centerline_z is not None:
        centres = centres + np.outer(np.asarray(body.centerline_z, dtype=float), axes[:, 2])
    if body.profile == "spheroid":
        x0, x1 = float(body.x[0]), float(body.x[-1])
        radius_mid = 0.5 * float(body.width[1])
        u = np.clip((xs - 0.5 * (x0 + x1)) / (0.5 * (x1 - x0)), -1.0, 1.0)
        a = radius_mid * np.sqrt(np.maximum(1.0 - u * u, 0.0))
        b = a
    else:
        a = 0.5 * np.interp(xs, body.x, body.width)
        b = 0.5 * np.interp(xs, body.x, body.height)
    lo = centres.min(axis=0)
    hi = centres.max(axis=0)
    for axis in range(3):
        g = np.zeros(3)
        g[axis] = 1.0
        support = np.hypot(a * (axes[:, 1] @ g), b * (axes[:, 2] @ g))
        radius = float(np.max(support)) if support.size else 0.0
        lo[axis] -= radius
        hi[axis] += radius
    return lo, hi


def _surface_bounds(surface) -> tuple[np.ndarray, np.ndarray] | None:
    """Return a conservative axis-aligned bounding box [m] of a lifting surface.

    None is returned when the surface has controls or node displacements;
    the caller then uses the coarse surface mesh of the junction check.

    Parameters
    ----------
    surface : LiftingSurface
        Surface definition [m].

    Returns
    -------
    tuple of numpy.ndarray or None
        Lower and upper corner [m] with shape (3,), or None.
    """
    if getattr(surface, "controls", None):
        return None
    displacements = getattr(surface, "node_displacements", None)
    if displacements is not None:
        return None
    from ventorum.airfoil import airfoil
    from ventorum.geometry.lattice import surface_edge_geometry

    secs = sorted(surface.sections, key=lambda s: float(s.y_frac))
    if len(secs) < 2:
        return None
    etas = {float(s.y_frac) for s in secs}
    etas.update(float(v) for v in np.linspace(0.0, 1.0, 17))
    eta = np.array(sorted(etas), dtype=float)
    geom = surface_edge_geometry(surface, eta)
    le, te, chord = geom["le"], geom["te"], geom["chord"]
    max_abs = 0.0
    max_extension = 0.0
    for sec in secs:
        shape_spec = getattr(sec, "shape", None)
        shape_obj = airfoil("0012") if shape_spec is None else airfoil(shape_spec)
        coords = np.asarray(shape_obj.coords, dtype=float)
        if coords.ndim != 2 or coords.shape[0] == 0:
            return None
        max_abs = max(max_abs, float(np.max(np.abs(coords[:, 1]))))
        max_extension = max(max_extension, float(max(0.0, -np.min(coords[:, 0]), np.max(coords[:, 0]) - 1.0)))
    expand = (max_abs + max_extension) * chord
    lo = np.minimum(le.min(axis=0), te.min(axis=0)) - expand.max()
    hi = np.maximum(le.max(axis=0), te.max(axis=0)) + expand.max()
    margin = 1.0e-9 * max(float(np.max(hi - lo)), 1.0)
    return lo - margin, hi + margin


def _bounds_disjoint(a_lo: np.ndarray, a_hi: np.ndarray, b_lo: np.ndarray, b_hi: np.ndarray) -> bool:
    """Return True when two closed axis-aligned boxes cannot touch."""
    return bool(np.any(a_hi < b_lo) or np.any(b_hi < a_lo))


def _surface_sample_points(surface) -> np.ndarray:
    """Return sample skin points [m] of a lifting surface for the junction test.

    The points are the nodes and the edge midpoints of the panels of a
    coarse closed mesh of the surface. They lie on the skin, not at panel
    centroids inside the thick section. The coarse mesh is used only to
    detect a surface that touches or enters a body: the mesh builder later
    checks the exact mesh contact gap.
    """
    from ventorum.airfoil import airfoil
    from ventorum.panel3d.mesh import mesh_lifting_surface

    coords = []
    for sec in surface.sections:
        shape_spec = getattr(sec, "shape", None)
        shape_obj = airfoil("0012") if shape_spec is None else airfoil(shape_spec)
        coords.append(shape_obj.coords)
    mesh = mesh_lifting_surface(surface, coords, n_chord=10, n_span=10, tip="flat", half=False)
    nodes = np.asarray(mesh.nodes, dtype=float)
    corners = nodes[np.asarray(mesh.panels, dtype=int)]
    mids = 0.5 * (corners + np.roll(corners, -1, axis=1))
    return np.vstack([nodes, mids.reshape(-1, 3)])


def _touching_pairs(aircraft: Aircraft) -> list[tuple[int, int]]:
    """Return the index pairs of the lifting surfaces and bodies that touch or intersect.

    The test uses skin points of a coarse mesh of the surface, with the
    outward margin ``_JUNCTION_SKIN_TOLERANCE`` of the body sections.

    Parameters
    ----------
    aircraft : Aircraft
        Geometry with lifting surfaces and bodies.

    Returns
    -------
    list of tuple of int
        (surface index, body index) of each touching pair, in the order of
        the surfaces, then of the bodies.
    """
    for body in aircraft.bodies:
        validate_body(body)
    pairs = []
    body_boxes = [_body_bounds(body) for body in aircraft.bodies]
    for i, surface in enumerate(aircraft.surfaces if aircraft.bodies else ()):
        surface_box = _surface_bounds(surface)
        points = None
        for j, (body, (body_lo, body_hi)) in enumerate(zip(aircraft.bodies, body_boxes)):
            if surface_box is not None and _bounds_disjoint(surface_box[0], surface_box[1], body_lo, body_hi):
                continue
            if points is None:
                points = _surface_sample_points(surface)
            section_size = max(float(np.max(body.width)), float(np.max(body.height)))
            skin_margin = _JUNCTION_SKIN_TOLERANCE * section_size
            if bool(np.any(_inside_body_points(body, points, tolerance=skin_margin))):
                pairs.append((i, j))
    return pairs


def check_body_support(aircraft: Aircraft, solver_type: str) -> tuple[int, int] | None:
    """Raise ValidityError for unsupported slender-body cases of a solver.

    The Fourier solver refuses every body. The 3D panel solver accepts a
    body alone, a body that is clear of every lifting surface, and one mid
    wing that crosses one body of revolution inside the envelope of
    :func:`ventorum.panel3d.junction.check_junction`. Each other lifting
    surface that touches or enters a body is refused with the names of the
    body and the surface.

    Parameters
    ----------
    aircraft : Aircraft
        Geometry with optional lifting surfaces and bodies.
    solver_type : str
        Solver name or alias (see :func:`ventorum.solvers.factory.resolve_solver_type`).

    Returns
    -------
    tuple of int or None
        Indices of the lifting surface and of the body that form a wing-body
        junction in a 3D panel solve, else None.

    Raises
    ------
    ValidityError
        For a body in a Fourier solve, or for a wing-body junction outside
        the envelope of the 3D panel solve. The message names the solver or
        both components, and gives the reasons.
    """
    if not aircraft.bodies:
        return None
    canonical = resolve_solver_type(solver_type)
    if canonical == "fourier":
        raise ValidityError(f"The {solver_type} solver does not support slender bodies.")
    if canonical != "panel3d":
        return None
    from ventorum.panel3d.junction import check_junction

    return check_junction(aircraft)


def _clearance_sections(body):
    """Return the centres and principal radii [m] that set the ground clearance."""
    if body.profile == "spheroid":
        return body.centers()[1:2], np.array([[body.length, body.width[1], body.height[1]]]) / 2
    # Between stations the centre height is linear and the support
    # radius is convex. The minimum clearance is at one of the ends.
    return body.centers(), np.column_stack((np.zeros_like(body.x), body.width, body.height)) / 2


def _body_gap(body, ground):
    """Return the signed distance [m] of the lowest skin point from the plane."""
    _, axes = body._frame()
    nx, ny, nz = ground.normal @ axes
    heights = ground.height(body.centers())
    if body.profile == "spheroid":
        extent = np.hypot(body.length * nx, body.width[1] * np.hypot(ny, nz)) / 2
        return float(heights[1] - extent)
    return float(np.min(heights - np.hypot(body.width * ny, body.height * nz) / 2))


def check_body_clearance(body: SlenderBody, ground: GroundPlane | None) -> float | None:
    """Return the minimum clearance [m]. Raise GroundStrikeError on contact."""
    if ground is None:
        return None
    validate_body(body)
    clearance = _body_gap(body, ground)
    if clearance <= 0:
        raise GroundStrikeError(f"Body '{body.name}' touches or crosses the ground. Minimum clearance {clearance:g} m.")
    return clearance
