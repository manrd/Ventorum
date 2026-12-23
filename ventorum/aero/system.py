# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""
Free stream, ground plane and source sets for the lattice solvers.

Everything is in body axes (x aft, y right, z up). The aircraft is not
rotated. Angle of attack and sideslip set the free-stream direction. In
ground effect, the ground plane is tilted in body axes so that it stays
parallel to the free stream (level flight over flat ground), and the bank
angle turns the plane about the free-stream direction.

Image method: a source horseshoe is mirrored in the ground plane and its
circulation changes sign, so the velocity normal to the ground is zero on the
plane.

References
----------
* J. Katz and A. Plotkin, "Low-Speed Aerodynamics", 2nd ed., Cambridge University
  Press, 2001: the image method for a wall (here the ground plane) and the
  free-stream boundary condition of the lattice.
* K. V. Rozhdestvensky, "Aerodynamics of a Lifting System in Extreme Ground
  Effect", Springer, 2000: lifting systems near the ground.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from ventorum.aero.vortex import HorseshoeSet, Targets
from ventorum.core.datatypes import FlightCondition
from ventorum.core.errors import GroundStrikeError
from ventorum.geometry.lattice import CROSS_SURFACE_CORE_FRACTION, VortexLattice
from ventorum.utils.vec import cross3
from ventorum.utils.validation import _check_angle, _check_array, _check_length, _finite_value


def freestream_direction(alpha: float, beta: float = 0.0) -> np.ndarray:
    """Return the unit free-stream direction in body axes.

    Parameters
    ----------
    alpha : float
        Angle of attack [rad].
    beta : float, optional
        Sideslip angle [rad]. The default is 0.

    Returns
    -------
    numpy.ndarray
        Unit vector, shape (3,).

    Notes
    -----
    Positive sideslip ``beta`` is wind from the right (nose left of the
    velocity vector), the same convention as AVL.
    """
    _check_angle("alpha", alpha)
    _check_angle("beta", beta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    cb, sb = np.cos(beta), np.sin(beta)
    return np.array([ca * cb, -sb, sa * cb])


def has_rates(condition: FlightCondition) -> bool:
    """Return True if one of the body rates ``p``, ``q``, ``r`` of *condition* is not zero."""
    return (getattr(condition, "p", 0.0) != 0.0 or getattr(condition, "q", 0.0) != 0.0
            or getattr(condition, "r", 0.0) != 0.0)


def rotation_vector(condition: FlightCondition) -> np.ndarray:
    """Return the angular velocity of the aircraft in geometry axes [rad/s].

    The body rates ``p``, ``q``, ``r`` of *condition* are given in the
    flight-dynamics body axes (x forward, y right, z down). The geometry axes
    are x aft, y right, z up, so the vector is ``(-p, q, -r)``.

    Parameters
    ----------
    condition : FlightCondition
        Flight condition with the body rates [rad/s].

    Returns
    -------
    numpy.ndarray
        Angular velocity [rad/s], shape (3,).
    """
    return np.array([-float(getattr(condition, "p", 0.0)), float(getattr(condition, "q", 0.0)),
                     -float(getattr(condition, "r", 0.0))])


def rotation_velocity(
    condition: FlightCondition,
    points: np.ndarray,
    center: np.ndarray | None = None,
) -> np.ndarray | None:
    """Return the onset velocity of the rotation at *points* [m/s], or None without rotation.

    Quasi-steady rotation: an aircraft that turns with the angular velocity
    ``Omega`` about the point *center* sees, at a point ``x`` fixed to it,
    the air velocity ``-Omega x (x - center)`` in addition to the free
    stream. The local onset velocity is ``V_inf d - Omega x (x - center)``.

    Parameters
    ----------
    condition : FlightCondition
        Flight condition with the body rates [rad/s].
    points : numpy.ndarray
        Points [m] in geometry axes, shape (m, 3).
    center : numpy.ndarray or None, optional
        Centre of the rotation [m], shape (3,): the moment reference point
        of the solve. None is the origin.

    Returns
    -------
    numpy.ndarray or None
        Velocity [m/s], shape (m, 3), or None if all rates are zero.

    Notes
    -----
    In ground effect the images of the vortices stay plain mirror images:
    in the earth frame the air and the ground are at rest, so the
    perturbation velocity must have no normal component on the ground.
    The rotation enters only the boundary condition on the real surfaces.
    """
    if not has_rates(condition):
        return None
    omega = rotation_vector(condition)
    rel = np.asarray(points, dtype=float)
    if center is not None:
        rel = rel - np.asarray(center, dtype=float)
    return -cross3(omega[None, :], rel)


def wake_direction(
    condition: FlightCondition,
    ground: GroundPlane | None = None,
    alignment: str = "freestream",
) -> np.ndarray:
    """Direction of the semi-infinite wake legs (from the trailing edge).

    * ``"freestream"`` (default): along the free stream. In ground effect this
      keeps the wake parallel to the ground, which the image method needs.
    * ``"body"``: along the body x-axis, as in AVL. The wake geometry and the
      system matrix then do not depend on alpha and beta, and the circulation
      is a linear function of the free-stream components (for example
      proportional to sin(alpha) for a flat wing). It is not allowed in
      ground effect.
    """
    if alignment == "body":
        if ground is not None:
            import warnings
            warnings.warn("wake_alignment='body' is not valid in ground effect; the free-stream "
                          "direction is used.", RuntimeWarning, stacklevel=3)
        else:
            return np.array([1.0, 0.0, 0.0])
    elif alignment != "freestream":
        raise ValueError(f"wake_alignment={alignment!r} must be 'freestream' or 'body'.")
    return freestream_direction(condition.alpha, condition.beta)


def lift_direction(alpha: float) -> np.ndarray:
    """Return the unit lift direction for the angle of attack *alpha* [rad].

    The direction is normal to the free stream and is in the body x-z plane.
    """
    _check_angle("alpha", alpha)
    return np.array([-np.sin(alpha), 0.0, np.cos(alpha)])


def side_direction(alpha: float, beta: float) -> np.ndarray:
    """Return the unit side-force direction (positive towards the right wing).

    *alpha* and *beta* are the angle of attack and the sideslip angle [rad].
    """
    return cross3(lift_direction(alpha), freestream_direction(alpha, beta))


def ground_normal(alpha: float, beta: float = 0.0, phi: float = 0.0) -> np.ndarray:
    """Return the unit normal of the ground in body axes.

    The normal points up, to the aircraft.

    Parameters
    ----------
    alpha : float
        Angle of attack [rad].
    beta : float
        Sideslip angle [rad].
    phi : float
        Bank angle [rad].

    The ground is parallel to the free stream. With ``phi = 0`` the wings are
    level: the normal is the lift direction ``(-sin(alpha), 0, cos(alpha))``,
    which is normal to the free stream for every sideslip and has no y
    component. The bank angle turns the ground about the free-stream
    direction (a wind-axis bank angle); positive ``phi`` puts the right wing
    nearer to the ground.
    """
    _check_angle("phi", phi)
    v = freestream_direction(alpha, beta)
    k0 = lift_direction(alpha)
    k = k0 * np.cos(phi) + cross3(v, k0) * np.sin(phi)
    return k / np.linalg.norm(k)


@dataclass(slots=True)
class GroundPlane:
    """Flat ground plane in body axes.

    The points x on the plane satisfy ``dot(x, normal) = offset``. A
    normal that is not a unit vector is scaled to unit length, and the
    offset [m] with it, so that the plane stays the same plane and
    :meth:`height` is a distance in m.
    """

    normal: np.ndarray
    offset: float

    def __post_init__(self) -> None:
        _check_array("normal [-]", self.normal, (3,))
        _finite_value("offset [m]", self.offset)
        n = np.asarray(self.normal, dtype=float).reshape(3)
        n_len = float(np.linalg.norm(n))
        if not np.isfinite(n_len) or n_len <= 0.0:
            raise ValueError(f"The ground normal must be a finite non-zero vector, got {self.normal}.")
        if abs(n_len - 1.0) > 1e-12:
            # A unit normal (to round-off) is kept as given, so its results do not change.
            n = n / n_len
            self.offset = float(self.offset) / n_len
        self.normal = n

    def height(self, pts: np.ndarray) -> np.ndarray:
        """Distance of points above the ground (negative below)."""
        return np.asarray(pts, dtype=float) @ self.normal - self.offset

    def reflect_points(self, pts: np.ndarray) -> np.ndarray:
        """Return the mirror images of the points *pts* [m] in the ground."""
        h = self.height(pts)
        return pts - 2.0 * h[..., None] * self.normal

    def reflect_directions(self, v: np.ndarray) -> np.ndarray:
        """Return the mirror images of the direction vectors *v* in the ground."""
        return v - 2.0 * (v @ self.normal)[..., None] * self.normal


def make_ground_plane(
    lattice: VortexLattice,
    h: float,
    alpha: float,
    beta: float = 0.0,
    phi: float = 0.0,
    ref_point: np.ndarray | None = None,
    height_ref: Literal["ref", "min"] = "ref",
) -> GroundPlane:
    """Place the ground plane for a given height convention.

    Parameters
    ----------
    h : float
        Height [m] (must be > 0).
    alpha : float
        Angle of attack [rad].
    beta : float
        Sideslip angle [rad].
    phi : float
        Bank angle [rad].
    ref_point : (3,) or None
        Reference point [m] for ``height_ref='ref'``. Default: the origin.
    height_ref : {'ref', 'min'}
        * ``'ref'``: height of *ref_point*.
        * ``'min'``: smallest height of any leading- or trailing-edge node.

        For a height at the root quarter chord or trailing edge, give
        ``ref_point=Aircraft.root_point('qc')`` (or ``'te'``) with
        ``height_ref='ref'``.
    """
    _check_length("h", h)
    if ref_point is not None:
        _check_array("ref_point [m]", ref_point, (3,))
    if h is None or h <= 0.0:
        raise ValueError(f"Ground height h={h} must be strictly positive.")
    k = ground_normal(alpha, beta, phi)
    if height_ref == "ref":
        p = np.zeros(3) if ref_point is None else np.asarray(ref_point, dtype=float)
        offset = float(p @ k - h)
    elif height_ref == "min":
        offset = float(np.min(lattice.all_points() @ k) - h)
    else:
        raise ValueError(f"Unknown height_ref={height_ref!r}; use 'ref' or 'min'.")
    return GroundPlane(normal=k, offset=offset)


def ground_plane_from_condition(
    lattice: VortexLattice,
    condition: FlightCondition,
    ref_point: np.ndarray | None = None,
) -> GroundPlane | None:
    """Ground plane of a :class:`FlightCondition`.

    ``condition.h`` is the height of the moment reference point *ref_point*
    (the origin of the geometry axes if None), the same convention as
    :func:`ventorum.ground_effect.analyze_ground_effect` with
    ``height_ref='ref'``.
    """
    if condition.h is None:
        return None
    return make_ground_plane(
        lattice, float(condition.h), condition.alpha, condition.beta,
        getattr(condition, "phi", 0.0), ref_point=ref_point, height_ref="ref",
    )


def is_symmetric_condition(condition: FlightCondition, ground: GroundPlane | None) -> bool:
    """Return True if the flow is symmetric about the body x-z plane.

    A roll rate or a yaw rate makes the flow asymmetric; a pitch rate does not.
    """
    if abs(condition.beta) > 1e-12:
        return False
    if getattr(condition, "p", 0.0) != 0.0 or getattr(condition, "r", 0.0) != 0.0:
        return False
    if ground is not None and abs(ground.normal[1]) > 1e-12:
        return False
    return True


@dataclass(slots=True)
class UnknownMap:
    """Which panels carry the unknowns, and how panels map to unknowns."""

    unknown_panels: np.ndarray   # panel index of each unknown
    panel_column: np.ndarray     # unknown index of each panel
    symmetric: bool

    @property
    def n(self) -> int:
        """Return the number of unknowns."""
        return int(self.unknown_panels.shape[0])


def make_unknown_map(lattice: VortexLattice, use_symmetry: bool) -> UnknownMap:
    """Map panels to unknowns, folding mirror panels when *use_symmetry*."""
    n = lattice.n_panels
    if use_symmetry and lattice.can_fold_symmetry():
        right = np.flatnonzero(lattice.strip_is_right[lattice.panel_strip])
        col = np.full(n, -1)
        col[right] = np.arange(right.size)
        left = np.flatnonzero(col < 0)
        col[left] = col[lattice.panel_mirror[left]]
        return UnknownMap(unknown_panels=right, panel_column=col, symmetric=True)
    return UnknownMap(unknown_panels=np.arange(n), panel_column=np.arange(n), symmetric=False)


def build_sources(
    lattice: VortexLattice,
    wake_dir: np.ndarray,
    umap: UnknownMap,
    ground: GroundPlane | None = None,
) -> HorseshoeSet:
    """All source horseshoes (real panels and ground images)."""
    n = lattice.n_panels
    d = np.tile(np.asarray(wake_dir, dtype=float), (n, 1))
    group = _core_group(lattice)[lattice.panel_strip]
    real = HorseshoeSet(
        a=lattice.a, b=lattice.b, a_te=lattice.a_te, b_te=lattice.b_te,
        wake_dir=d, rc=lattice.rc, sign=np.ones(n), column=umap.panel_column.copy(), group=group,
        a_kink=lattice.a_kink, b_kink=lattice.b_kink, leg_next=lattice.leg_next,
    )
    if ground is None:
        return real
    img = HorseshoeSet(
        a=ground.reflect_points(lattice.a),
        b=ground.reflect_points(lattice.b),
        a_te=ground.reflect_points(lattice.a_te),
        b_te=ground.reflect_points(lattice.b_te),
        wake_dir=ground.reflect_directions(d),
        rc=lattice.rc,
        sign=-np.ones(n),
        column=umap.panel_column.copy(),
        group=group,
        a_kink=None if lattice.a_kink is None else ground.reflect_points(lattice.a_kink),
        b_kink=None if lattice.b_kink is None else ground.reflect_points(lattice.b_kink),
        leg_next=lattice.leg_next,
    )
    return real.concatenate(img)


def _core_group(lattice: VortexLattice) -> np.ndarray:
    g = lattice.strip_core_group
    return lattice.strip_surface if g is None else g


def panel_targets(lattice: VortexLattice, panels: np.ndarray, *, section_rows: bool = True) -> Targets:
    """Return the target cores and optional VLM boundary terms for these panels.

    A lattice with fixed control points also gives the section slope rows of
    its boundary system (:mod:`ventorum.aero.section_slope`). Only the matrix
    assembly uses them, and they need a positive section lift slope. A
    caller that needs only the cores (a velocity at load points) sets
    *section_rows* to False.
    """
    strip = lattice.panel_strip[np.asarray(panels)]
    section = None
    if section_rows and lattice.fixed_control_points:
        from ventorum.aero.section_slope import steady_rows

        section = (steady_rows(lattice), panels)
    return Targets(group=_core_group(lattice)[strip],
                   rc=CROSS_SURFACE_CORE_FRACTION * lattice.width[strip], section=section)


def check_ground_clearance(lattice: VortexLattice, ground: GroundPlane | None) -> float | None:
    """Smallest height of any lattice node. Raises if the aircraft touches the ground."""
    if ground is None:
        return None
    h_min = float(np.min(ground.height(lattice.all_points())))
    # The chordwise legs of a cambered or flapped strip run through more
    # nodes (a_kink, b_kink) than the points of all_points(); a node below
    # the ground is also a strike. They are checked here only, so the
    # reported clearance and the ground placement do not change.
    h_check = h_min
    for nodes in (getattr(lattice, "a_kink", None), getattr(lattice, "b_kink", None)):
        if nodes is not None and np.size(nodes):
            h_check = min(h_check, float(np.min(ground.height(np.asarray(nodes).reshape(-1, 3)))))
    if h_check <= 0.0:
        raise GroundStrikeError(
            f"Geometry touches or crosses the ground plane (minimum clearance {h_check:.4g} m, a node of "
            "the lattice or of a chordwise vortex leg). No result is computed for a ground strike."
        )
    return h_min
