"""Define slender bodies with elliptic sections in geometry axes."""

from __future__ import annotations

from collections import OrderedDict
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

#: Body frames of :meth:`SlenderBody._frame`, keyed by every input value.
_FRAME_CACHE: OrderedDict = OrderedDict()
#: Largest number of body frames in the cache.
_FRAME_CACHE_ENTRIES = 128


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
        # The body is mutable: key the cache on every value that changes
        # the frame, including the bytes of the position array, so an
        # in-place edit or a copy with other values cannot hit.
        key = (rotation_matrix, self.position.tobytes(), self.roll, self.pitch, self.yaw,
               self.mirror_y)
        entry = _FRAME_CACHE.get(key)
        if entry is not None:
            _FRAME_CACHE.move_to_end(key)
            return entry
        origin = self.position * np.array([1, sign, 1])
        axes = rotation_matrix(sign * self.roll, self.pitch, sign * self.yaw)
        origin.flags.writeable = False
        axes.flags.writeable = False
        _FRAME_CACHE[key] = (origin, axes)
        if len(_FRAME_CACHE) > _FRAME_CACHE_ENTRIES:
            _FRAME_CACHE.popitem(last=False)
        return origin, axes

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


def check_body_support(aircraft: Aircraft, solver_type: str) -> None:
    """Raise ValidityError for a body in a Fourier or 3D panel solve."""
    if aircraft.bodies and resolve_solver_type(solver_type) in ("fourier", "panel3d"):
        raise ValidityError(f"The {solver_type} solver does not support slender bodies.")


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
