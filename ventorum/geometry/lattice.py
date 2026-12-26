# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""
Vortex-lattice geometry: from :class:`Aircraft` to horseshoe panels.

Geometry conventions
--------------------
* Axes: x aft (downstream), y to the right wing, z up.
* ``semi_span`` is the length of the surface measured in the y-z plane
  (along the dihedral line). With a dihedral angle G, a station at span
  fraction eta is at ``y = eta*b*cos(G)`` and ``z = eta*b*sin(G)``. So a
  surface with ``dihedral = 90 deg`` is a vertical fin of height ``b``.
* If the sections set ``z_le`` explicitly, ``semi_span`` is the projected
  span (y extent): ``y = eta*b`` and ``z`` comes from the sections. The
  input check requires ``z_le`` on every section of the surface and no
  dihedral angle in that case (give one of the two, not both).
* The leading-edge sweep is measured in the plane of the surface:
  ``x_le = eta*b*tan(sweep_le)`` unless a section sets ``x_le``.
* Twist plus surface incidence rotates each section about its quarter-chord
  point (nose up is positive). The quarter-chord line does not move.

Lattice
-------
Each surface is cut into spanwise strips. Each strip has ``n_chord``
chordwise panels. Each panel carries one bent horseshoe (see
:mod:`ventorum.aero.vortex`): the bound vortex is on the 1/4-chord line of
the panel, the legs run along the strip edges to the trailing edge, and then
into the wake.

Two collocation rules are available:

* ``"vlm"``: the control point is at ``1/4 + CLAF/2`` of the panel length,
  with ``CLAF = a0 / (2 pi)``. For a flat plate (``CLAF = 1``) this is the
  classical 3/4-chord point. The shift gives the section lift slope
  ``a0`` for one flat panel in two-dimensional flow. With more panels
  the shift can change the camber load and the aerodynamic centre.
  With ``fixed_control_points``, a multi-row lattice uses three quarters
  on every panel and applies the slope in the boundary equation.
* ``"llt"``: one panel per strip and the control point on the bound vortex
  (Phillips & Snyder 2000).

In the spanwise direction the control point is at the mid parameter of the
spacing function (the "theta" midpoint for cosine spacing), not at the mean
of the strip edges. See :mod:`ventorum.geometry.discretization`.

Known section mean lines carry the vortex lattice and its local normals.
At a sharply tapered rounded tip or a joint with different mean lines
the lattice can reduce the height towards the chord plane
with the mean-line slopes (W. H. Mason, Applied Computational
Aerodynamics, 1998, sections 6.7 and 6.8).
Sections without a shape keep the zero-lift line: the boundary-condition
normal is the geometric normal turned nose-up by ``-alpha_L0``.

Sources: J. Katz and A. Plotkin, Low-Speed Aerodynamics, 2nd ed., 2001
(camber-surface lattice and lumped vortices); C. Coulliette and A. Plotkin,
The Aeronautical Journal 100, 1996 (real camber line in ground effect);
S. E. Widnall and T. M. Barrows, J. Fluid Mech. 41, 1970 (limits of the
mean-plane boundary condition near the ground).
"""

from __future__ import annotations

import bisect
import itertools
import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from ventorum.core.datatypes import (
    Aircraft,
    AirfoilType,
    ControlSurface,
    LiftingSurface,
    LinearAirfoil,
    SolverSettings,
    TabulatedAirfoil,
    WingSection,
    _is_mirror_pair,
)
from ventorum.core.errors import InputError, ValidityError
from ventorum.geometry.chord_joints import (
    CHORD_FADE,
    common_part,
    find_uneven_edges,
    follow_outer_strips,
    place_free_nodes,
    strip_chord_ends,
    turned_joints,
    wake_runs,
)
from ventorum.geometry.controls import (
    ControlJoinField,
    JoinEnd,
    deflected_airfoil,
    flap_effectiveness,  # noqa: F401 (re-exported for lattice_cache builder helpers)
    flap_moment_derivative,  # noqa: F401 (re-exported for lattice_cache builder helpers)
    validate_controls,
)
from ventorum.geometry.discretization import (
    _arc_angles,
    _arc_name,
    _end_strip_angle,
    _end_strip_fraction,
    compute_surface_n_panels,
    get_spacing,
)
from ventorum.geometry.joint_lines import close_edges, pair_distance
from ventorum.utils.vec import cross3

#: Limits of the control-point factor CLAF = a0 / (2 pi) of the vortex lattice
#: [-]. They keep the control point away from the bound vortex (lower limit)
#: and within about one panel length (upper limit). They are a code setting
#: with no published source; a warning tells the user when they act.
CLAF_MIN = 0.2
CLAF_MAX = 2.0

# Core radius of a horseshoe as a fraction of the smaller panel dimension
# (strip width or chordwise panel length). The nearest control point is half
# a panel dimension away, so the velocity there changes by about 4e-4 of its
# value. The core caps the velocity when a point of one surface comes close
# to a vortex of another surface. (A core that scales with the strip width
# only is too large for short chordwise panels on wide strips: it weakens
# the self-influence and over-predicts lift.) At a joint of two surfaces the
# strip width is the width of the narrowest strip there (see ``_core_widths``).
CORE_RADIUS_FRACTION = 0.01
# Core added when a vortex of one surface acts on a point of another surface
# (a fraction of the target strip width). A wing trailing vortex that passes
# through a tail then gives a result that does not depend on where it falls
# between two tail control points. Surfaces that share an edge (two halves of
# a V-tail, a split wing, a wing and its winglet) are one vortex sheet: the
# added core does not apply between them (see ``core_groups``).
CROSS_SURFACE_CORE_FRACTION = 0.5  # owner decision of 2026-10-03, from the core-size study with a wing and a tail

#: Length factor K of the blend of the camber-offset direction at a fold
#: [-]. At a fold of the reference surface (the root of a symmetric surface
#: with dihedral, a change of dihedral between sections, or the angle
#: between two joined surfaces) the mean-line offset turns from the bisector
#: of the two sides to the normal of each side over the span length
#: ``L = K * theta_h * max|c z|`` [m], with ``theta_h`` the half fold angle
#: [rad] and ``max|c z|`` the largest mean-line height [m] at the fold. With
#: the smoothstep blend the offset direction turns at most at the rate
#: ``1.5 theta_h / L`` [rad/m], so a strip keeps at least ``1 - 1.5 / K``
#: of its width at every chord station, for every mesh. K = 3 keeps half of
#: it. The factor is a code setting with no published source.
CAMBER_FOLD_BLEND_FACTOR = 3.0
#: Smallest length [-] of the mean unit vector of the branch directions at a
#: joint of three or more branches. Below it the branches have no clear mean
#: direction (for example three branches 120 deg apart), and the unwrap keeps
#: the first branch as its reference (with a mesh note). It is a code setting
#: with no published source, well above the round-off of the sum.
JOINT_MEAN_RESULTANT_FLOOR = 1.e-9
#: Smallest fold angle [rad] of the geometry definition that gets a blend.
CAMBER_FOLD_TOL_RAD = 1e-8


# ═══════════════════════════════════════════════════════════════════════════════
# Section geometry along one surface
# ═══════════════════════════════════════════════════════════════════════════════

def _sorted_sections(surf: LiftingSurface) -> list[WingSection]:
    return sorted(surf.sections, key=lambda s: s.y_frac)


def _rotate(v: np.ndarray, axis: np.ndarray, angle: np.ndarray | float) -> np.ndarray:
    """Rodrigues rotation of vectors *v* (n, 3) about unit *axis* (n, 3)."""
    angle = np.broadcast_to(np.asarray(angle, dtype=float), (v.shape[0],))
    c = np.cos(angle)[:, None]
    s = np.sin(angle)[:, None]
    k_dot_v = np.sum(axis * v, axis=1)[:, None]
    return v * c + cross3(axis, v) * s + axis * k_dot_v * (1.0 - c)


def _rotate_flap_points(points: np.ndarray, hinge: np.ndarray, axis: np.ndarray, delta: float) -> np.ndarray:
    """Rotate flap points [m] about the unit hinge axis by *delta* [rad].

    Use the rigid camber-surface rotation of Katz and Plotkin (2001).
    The caller selects points strictly aft of the effective hinge.

    Parameters
    ----------
    points : numpy.ndarray
        Points in body axes [m], shape (n, 3).
    hinge : numpy.ndarray
        Point on the hinge axis [m], shape (3,).
    axis : numpy.ndarray
        Unit hinge direction [-], shape (3,).
    delta : float
        Signed deflection [rad].

    Returns
    -------
    numpy.ndarray
        Rotated points in body axes [m], shape (n, 3).
    """
    return hinge + _rotate(points - hinge, axis[None, :], delta)


def surface_reference_line(surf: LiftingSurface, eta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Leading-edge line of the flat (untwisted) right half, without the position offset.

    Returns
    -------
    x_le, y, z : arrays with the shape of *eta*.
    """
    secs = _sorted_sections(surf)
    fr = np.array([s.y_frac for s in secs])
    b = surf.semi_span
    eta = np.asarray(eta, dtype=float)

    if any(s.x_le is not None for s in secs):
        xv = np.array([s.x_le if s.x_le is not None else s.y_frac * b * np.tan(surf.sweep_le) for s in secs])
        x_le = np.interp(eta, fr, xv)
    else:
        x_le = eta * b * np.tan(surf.sweep_le)

    if any(s.z_le is not None for s in secs):
        # Projected-span convention: semi_span is the y extent.
        zv = np.array([s.z_le if s.z_le is not None else s.y_frac * b * np.tan(surf.dihedral) for s in secs])
        y = eta * b
        z = np.interp(eta, fr, zv)
    else:
        # True-length convention: semi_span is measured along the dihedral line.
        y = eta * b * np.cos(surf.dihedral)
        z = eta * b * np.sin(surf.dihedral)
    return x_le, y, z


#: Tolerance of the root position on the plane y = 0 [-], as a fraction
#: of the semi-span. It is a code setting with no published source.
ROOT_PLANE_RTOL = 1e-9


def _root_on_plane(surf: LiftingSurface, paired: bool = False) -> bool:
    """Return True if the root twist axis of *surf* blends from the y axis.

    A symmetric surface always uses the rule. A surface that is not
    symmetric uses it only if it is one copy of a mirror pair (*paired*)
    with its root on y = 0 m. A surface with ``cos(dihedral) <= 0`` does
    not use the blend (see :func:`surface_edge_geometry`).
    """
    if np.cos(surf.dihedral) <= 1e-12:
        return False
    if surf.is_symmetric:
        return True
    return paired and abs(float(surf.position[1])) <= ROOT_PLANE_RTOL * float(surf.semi_span)


def root_axis_pairs(aircraft: Any) -> list[bool]:
    """Return, per surface of *aircraft*, True for a copy of a mirror pair.

    See :meth:`LiftingSurface.mirrored`. Pass each value to
    :func:`surface_edge_geometry` as *paired*.
    """
    surfaces = list(aircraft.surfaces)
    return [any(j != i and _is_mirror_pair(s, t) for j, t in enumerate(surfaces))
            for i, s in enumerate(surfaces)]


def _span_distance(eta, fr, semi_span, z_sections, xp):
    """Return the length [m] of the reference line from the root to *eta*.

    The length is in the y-z plane. Give *z_sections* [m] for the
    projected-span convention, or None for the true-length convention.
    Use numpy or torch for *xp*.
    """
    if z_sections is None:
        return eta * semi_span
    seg = xp.sqrt((semi_span * (fr[1:] - fr[:-1])) ** 2 + (z_sections[1:] - z_sections[:-1]) ** 2)
    if xp is np:
        return np.interp(eta, fr, np.concatenate(([0.0], np.cumsum(seg))))
    from ventorum.sensitivity.planform import _interp_torch

    return _interp_torch(eta, fr, xp.cat((xp.zeros_like(seg[:1]), xp.cumsum(seg, 0))))


def _root_twist_axis(axis, distance, root_chord, root_twist, root_dihedral, xp):
    """Turn the twist axis smoothly from the y axis to the local span direction.

    Use the distance *distance* [m] along the reference line from the
    root, the root chord [m] and the total root twist and dihedral
    [rad]. The longest arm is 3/4 chord. The cubic has maximum slope
    1.5. Use twice the limiting length so the turn alone consumes at
    most half of the strip width along the span. This is the same
    margin as for the camber offset. Use numpy or torch for *xp*.
    """
    length = 3.0 * 0.75 * root_chord * abs(xp.sin(root_twist) * root_dihedral)
    distance = abs(distance)
    # With no turn, only the root uses the y axis. Keep the original
    # direction outside the blend, also when the blend has zero length.
    t = xp.minimum(distance, length) / xp.where(length > 0.0, length, xp.ones_like(length))
    angle = (t * t * (3.0 - 2.0 * t)) * xp.arctan2(axis[:, 2], axis[:, 1])
    turned = xp.stack((axis[:, 0], xp.cos(angle), xp.sin(angle)), -1)
    return xp.where((distance <= length)[:, None], turned, axis)


def surface_edge_geometry(surf: LiftingSurface, eta: np.ndarray, paired: bool = False) -> dict[str, np.ndarray]:
    """Leading edge, trailing edge and properties at span fractions *eta* (right half).

    The position offset of the surface is applied. Twist and incidence rotate
    each section about its quarter-chord point. On a symmetric surface
    and on a copy of a mirror pair with its root on y = 0 m (*paired*,
    see :func:`root_axis_pairs`), blend the twist axis with
    :func:`_root_twist_axis`. If ``cos(dihedral) <= 0``, a symmetric
    surface turns only its root section about the y axis.
    """
    secs = _sorted_sections(surf)
    fr = np.array([s.y_frac for s in secs])
    eta = np.asarray(eta, dtype=float)
    chord = np.interp(eta, fr, np.array([s.chord for s in secs]))
    twist = np.interp(eta, fr, np.array([s.twist for s in secs])) + surf.incidence

    x_le, y, z = surface_reference_line(surf, eta)

    # Local spanwise axis in the y-z plane (root to tip), used for the twist rotation.
    if len(eta) >= 2:
        dy = np.gradient(y, eta)
        dz = np.gradient(z, eta)
    else:
        _, y1, z1 = surface_reference_line(surf, np.array([0.0, 1.0]))
        dy = np.full_like(eta, y1[1] - y1[0])
        dz = np.full_like(eta, z1[1] - z1[0])
    span_axis = np.column_stack([np.zeros_like(eta), dy, dz])
    span_axis /= np.maximum(np.linalg.norm(span_axis, axis=1, keepdims=True), 1e-300)
    if _root_on_plane(surf, paired):
        root_dihedral = surf.dihedral
        z_sections = None
        if secs[0].z_le is not None:
            z_sections = np.array([sec.z_le for sec in secs], dtype=float)
            root_dihedral = np.arctan2(z_sections[1] - z_sections[0], surf.semi_span * (fr[1] - fr[0]))
        distance = _span_distance(eta, fr, surf.semi_span, z_sections, np)
        span_axis = _root_twist_axis(span_axis, distance, secs[0].chord, secs[0].twist + surf.incidence,
                                     root_dihedral, np)
    elif surf.is_symmetric:
        # The root section is shared by both halves: twist it about the y axis.
        span_axis[eta <= 1e-12] = np.array([0.0, 1.0, 0.0])

    x_hat = np.tile(np.array([1.0, 0.0, 0.0]), (len(eta), 1))
    chord_dir = _rotate(x_hat, span_axis, twist)

    offset = np.asarray(surf.position, dtype=float)
    le_flat = np.column_stack([x_le, y, z]) + offset
    qc = le_flat + 0.25 * chord[:, None] * x_hat
    le = qc - 0.25 * chord[:, None] * chord_dir
    te = qc + 0.75 * chord[:, None] * chord_dir
    return {"le": le, "te": te, "qc": qc, "chord": chord, "twist": twist, "chord_dir": chord_dir}


def _check_root_fold(surf: LiftingSurface, sections: list[WingSection], paired: bool) -> None:
    """Check the separation of the two sides of a turned VLM root.

    At distance s [m] from the apex, the distance to the opposite
    half is s sin(2 |dihedral|) [m] for an acute opening. Compare
    this distance with the half-width margin of the root blend.
    """
    root = sections[0]
    if not _root_on_plane(surf, paired) or root.twist + surf.incidence == 0.0:
        return
    angle = abs(surf.dihedral)
    if root.z_le is not None:
        other = sections[1]
        angle = np.arctan2(abs(other.z_le - root.z_le), surf.semi_span * (other.y_frac - root.y_frac))
    if angle > np.pi / 4 and np.sin(2 * angle) < 0.5:
        raise ValidityError(
            f"[{surf.name}] VLM root with {np.degrees(angle):g} deg dihedral and nonzero total "
            "root incidence. The two sides are too close for reliable mesh convergence. "
            "Reduce the root dihedral or set root twist plus incidence to zero."
        )


def _check_strip_orientation(surf: LiftingSurface, eta: np.ndarray, le: np.ndarray, te: np.ndarray) -> None:
    """Check the two span vectors [m] of each defining-half strip after displacement.

    Project the leading-edge and trailing-edge span vectors on the
    in-plane span direction of the reference line at stations *eta* [-].
    """
    # Compare span vectors in the y-z plane, as for strip widths. At an
    # elliptic tip the two x increments can be large and opposite.
    a, b = np.diff(le[:, 1:], axis=0), np.diff(te[:, 1:], axis=0)
    # The in-plane span direction of each strip. On a steep surface a
    # twist moves the edges along y, but not along this direction.
    _, y, z = surface_reference_line(surf, eta)
    span = np.column_stack((np.diff(y), np.diff(z)))
    bad = ((a * span).sum(axis=1) <= 0) | ((b * span).sum(axis=1) <= 0) | ((a * b).sum(axis=1) <= 0)
    if np.any(bad):
        k = int(np.flatnonzero(bad)[0])
        raise ValueError(
            f"[{surf.name}] Inverted strip {k}: the leading and trailing edges must have positive "
            "projected span and point in the same spanwise direction. Check the twist, dihedral "
            "and node displacements."
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Section aerodynamic properties along the span
# ═══════════════════════════════════════════════════════════════════════════════

def _linear_table(linear: LinearAirfoil, table: TabulatedAirfoil) -> TabulatedAirfoil:
    """Sample the linear section on the angles [rad] of the adjacent polar."""
    alpha = table.tables()[0]
    # The linear law gives both lifts so the blend can keep the circulation curve.
    cl = linear.Cl(alpha)
    return TabulatedAirfoil(name=linear.name, alpha=alpha, Cl_data=cl, Cl_circulation_data=cl,
                            Cd_data=linear.Cd(alpha), Cm_data=linear.Cm(alpha))


class _AirfoilBlender:
    """Interpolate section airfoils along the span (with a cache)."""

    def __init__(self, sections: list[WingSection]):
        self.secs = sections
        first_af = sections[0].airfoil if sections else None
        if sections and all(s.airfoil is first_af for s in sections):
            self._single_airfoil = first_af
        else:
            self._single_airfoil = None
        self.fr = [float(s.y_frac) for s in sections]
        self._cache: dict[tuple[int, int, float], AirfoilType] = {}
        self._pairs: dict[int, tuple[TabulatedAirfoil, TabulatedAirfoil]] = {}

    def at(self, eta: float) -> AirfoilType:
        if self._single_airfoil is not None:
            return self._single_airfoil
        fr = self.fr
        if eta <= fr[0]:
            return self.secs[0].airfoil
        if eta >= fr[-1]:
            return self.secs[-1].airfoil
        j = bisect.bisect_right(fr, eta) - 1
        j = min(max(j, 0), len(fr) - 2)
        af1, af2 = self.secs[j].airfoil, self.secs[j + 1].airfoil
        span = fr[j + 1] - fr[j]
        w = 0.0 if span <= 0 else float((eta - fr[j]) / span)
        if af1 is af2 or w <= 1e-12:
            return af1
        if w >= 1.0 - 1e-12:
            return af2
        if isinstance(af1, LinearAirfoil) and isinstance(af2, LinearAirfoil):
            return LinearAirfoil(
                name=f"{af1.name}|{af2.name}",
                a0=(1 - w) * af1.a0 + w * af2.a0,
                alpha_L0=(1 - w) * af1.alpha_L0 + w * af2.alpha_L0,
                Cd0=(1 - w) * af1.Cd0 + w * af2.Cd0,
                Cm0=(1 - w) * af1.Cm0 + w * af2.Cm0,
            )
        if j not in self._pairs:
            if isinstance(af1, LinearAirfoil):
                af1 = _linear_table(af1, af2)
            elif isinstance(af2, LinearAirfoil):
                af2 = _linear_table(af2, af1)
            self._pairs[j] = af1, af2
        af1, af2 = self._pairs[j]
        key = (id(af1), id(af2), round(w, 6))
        if key not in self._cache:
            from ventorum.aero.polars import blend_tabulated
            self._cache[key] = blend_tabulated(af1, af2, w)
        return self._cache[key]


def airfoil_linear_properties(af: AirfoilType) -> tuple[float, float, float, float]:
    """Return ``(a0, alpha_L0, Cd0, Cm0)`` of an airfoil (linear fit for tabulated polars)."""
    if isinstance(af, LinearAirfoil):
        return float(af.a0), float(af.alpha_L0), float(af.Cd0), float(af.Cm0)
    a0 = float(af.a0)
    aL0 = float(af.alpha_L0)
    alpha, _, cd, cm = af.tables()  # sorted: np.interp needs ascending angles
    cd0 = float(np.interp(aL0, alpha, cd))
    cm0 = float(np.interp(aL0, alpha, cm)) if cm is not None else 0.0
    return a0, aL0, cd0, cm0


def section_cl(af: AirfoilType, alpha: np.ndarray) -> np.ndarray:
    """Return the section lift coefficient at *alpha* [rad] as an array."""
    return np.asarray(af.Cl(alpha), dtype=float)


def section_cd(af: AirfoilType, alpha: np.ndarray) -> np.ndarray:
    """Return the section drag coefficient at *alpha* [rad] as an array."""
    return np.asarray(af.Cd(alpha), dtype=float)


def section_cm(af: AirfoilType, alpha: np.ndarray) -> np.ndarray:
    """Return the section pitching-moment coefficient at *alpha* [rad] as an array.

    A tabulated airfoil without Cm data gives zero.
    """
    if isinstance(af, TabulatedAirfoil) and af.Cm_data is None:
        return np.zeros_like(np.asarray(alpha, dtype=float))
    return np.asarray(af.Cm(alpha), dtype=float)


def section_cl_slope(af: AirfoilType, alpha: np.ndarray) -> np.ndarray:
    """dCl/dalpha of the section at *alpha* [1/rad]."""
    if isinstance(af, LinearAirfoil):
        return np.full_like(np.asarray(alpha, dtype=float), af.a0)
    return np.asarray(af.Cl_slope(np.asarray(alpha, dtype=float)), dtype=float)


# ═══════════════════════════════════════════════════════════════════════════════
# Lattice container
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class SurfaceSlice:
    """Where one surface sits inside the aircraft lattice."""

    name: str
    index: int
    is_symmetric: bool
    strips: slice
    edge_le: np.ndarray      # (n_edges, 3) leading-edge nodes, left to right
    edge_te: np.ndarray      # (n_edges, 3) trailing-edge nodes
    edge_chord: np.ndarray   # (n_edges,)
    edge_twist: np.ndarray   # (n_edges,)
    # Unit spanwise direction of each strip from the geometry definition (the
    # untwisted reference line, without node displacements), projected on the
    # plane normal to the untwisted chord: (n_strips, 3). The leg-force rule
    # takes the kinks of the surface from it (ventorum.aero.loads.leg_force_rules).
    strip_span_def: np.ndarray | None = None
    # True for each edge that is joined to an edge of another surface: (n_edges,).
    edge_joined: np.ndarray | None = None
    # Chord-line leading-edge nodes before camber offset [m]: (n_edges, 3).
    edge_le_chord: np.ndarray | None = None
    # Chord-line trailing-edge nodes before camber offset [m]: (n_edges, 3).
    edge_te_chord: np.ndarray | None = None
    # Chord-line nodes of the definition [m]: (n_edges, 3). None when no joint moved a node of this surface to the common
    # line of its edges (see _close_joints).
    edge_le_given: np.ndarray | None = None
    edge_te_given: np.ndarray | None = None


def _wake_nodes(right: np.ndarray, left: np.ndarray, group: np.ndarray, surface: np.ndarray,
                width: np.ndarray) -> np.ndarray:
    """Index physical wake nodes in right-end then left-end order.

    Match trailing-edge positions [m] before projection. Use the relative
    position tolerance of the panel Trefftz operator (ventorum.panel3d.post)
    on one surface. At a join, the two grids can move independently.
    Keep the connection while each end lies inside the other's core.
    Use the physical strip widths [m] for this test.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    # Import here because the panel operator imports the lattice core fraction.
    from ventorum.panel3d.post import TREFFTZ_NODE_TOLERANCE

    ends = np.vstack((right, left))
    groups = np.tile(group, 2)
    tol = TREFFTZ_NODE_TOLERANCE * np.max(np.ptp(ends, axis=0))
    joined = np.unique(surface).size > np.unique(group).size
    radius = max(tol, CORE_RADIUS_FRACTION * np.max(width)) if joined else tol
    i, j = cKDTree(ends).query_pairs(radius, output_type="ndarray").T
    same = groups[i] == groups[j]
    if joined:
        surfaces = np.tile(surface, 2)
        core = CORE_RADIUS_FRACTION * np.tile(width, 2)
        limit = np.where(surfaces[i] == surfaces[j], tol, np.minimum(core[i], core[j]))
        same &= np.linalg.norm(ends[i] - ends[j], axis=1) <= limit
    graph = coo_matrix((np.ones(np.count_nonzero(same)), (i[same], j[same])), shape=(len(ends), len(ends)))
    return connected_components(graph, directed=False)[1]


class _GeomCache(dict):
    """Plain geometry cache dict that also supports private side-car attributes."""


@dataclass
class VortexLattice:
    """Panels and strips of an aircraft, in body axes.

    All lengths are in metres and all angles in radians.

    Attributes
    ----------
    a_te, b_te : numpy.ndarray
        Points where the wake legs leave the left and the right edge of the
        strip of each panel [m], shape (n_panels, 3). This is the trailing
        edge of the strip (``te_left``, ``te_right``) plus ``wake_run``.
    wake_run : numpy.ndarray or None
        Part of the wake legs along a joint line, from the trailing edge [m],
        shape (n_strips, 2, 3): left edge, then right edge. At a joint of
        different chords the wake leg of a shorter edge runs along the chord
        line up to the last trailing edge of the joint
        (:mod:`ventorum.geometry.chord_joints`). None without such an edge.
    cp_frac : numpy.ndarray
        Span fraction of the force points and of the evaluation points in the
        wake plane from the left edge of each strip [-], shape (n_strips,).
        The control points have the same fraction, unless ``flow_frac`` gives
        another one.
    flow_frac : numpy.ndarray or None
        Span fraction of the control points [-], shape (n_strips,), when it
        differs from ``cp_frac`` on some strips: next to a joint of three or
        more chord grids
        (:func:`ventorum.geometry.chord_joints.follow_outer_strips`).
    a_kink, b_kink : numpy.ndarray or None
        First nodes of the chordwise legs after the bound points [m], shape
        (n_panels, 3), or None when no leg has a node. Without a chain
        (``leg_next`` False) the left leg of a panel runs ``a_te -> a_kink
        -> a`` and the right leg ``b -> b_kink -> b_te``. A leg that starts
        at or ahead of its flap hinge has a node at that hinge. The two
        hinges can have different chord fractions on a transition strip.
        A straight leg uses its trailing edge as the node. At a joint of
        different chords the legs ahead of all other surfaces have a node on
        their straight line
        (:func:`ventorum.geometry.chord_joints.free_leg_rows`). On a strip
        with geometric camber the nodes are on the mean surface (see
        ``leg_next``).
    leg_next : numpy.ndarray or None
        Node chains of the chordwise legs, shape (n_panels,) bool, or None.
        On a strip with geometric camber the legs follow the mean surface:
        the legs of a panel run from its bound points through the bound
        points of the panels aft of it on the same strip edge (the nodes of
        the edge) to the trailing edge. ``leg_next`` is True on each panel
        of such a strip except the last; its legs end at the bound points of
        the next panel and continue on its legs (see
        :class:`ventorum.aero.vortex.HorseshoeSet`). ``a_kink`` is then the
        mean-surface node between the two bound points, or the hinge point
        of a chordwise flap where the hinge lies between the two bound
        points. On the last panel of such a strip ``a_kink`` is the
        mean-surface node between its bound point and the trailing edge
        (or the hinge point there). At an edge between a strip with a moved
        hinge node and a strip without one, the nodes of both strips are
        one common node set: the bound point of the other strip, or the end
        of the segment (a straight leg); see ``_common_leg_node_set``.
        Strips without a mean line keep their legs.
    chord : numpy.ndarray
        Strip chord [m].
    control_edge_step : numpy.ndarray or None
        Steps of the spanwise circulation near a side edge of a control,
        shape (n_strips,) bool, or None when the lattice has no control
        edge. Entry ``s`` is True when the step from strip ``s`` to strip
        ``s + 1`` of the same surface has both strips within two strips of
        a control edge (see :func:`control_edge_steps`). The saw-tooth rule
        of the trust score does not count these steps.
    twist : numpy.ndarray
        Strip twist, with the incidence of the surface [rad].
        Keeps the undeformed (jig) twist; the deformed shape is in the nodes.
    width : numpy.ndarray
        Strip width [m].
    area : numpy.ndarray
        Strip area [m^2].
    strip_joint : numpy.ndarray or None
        Joint of two or more surfaces at the left and the right edge of each
        strip, shape (n_strips, 2) int. The edges with the same non-negative
        number are at one joint. The value is -1 at all other edges. The
        strips at a joint have one vortex core (:attr:`core_width`), and
        their legs there act on each other as one vortex
        (:mod:`ventorum.aero.joint_legs`). None finds the joints of
        *surfaces*.

    Panels are ordered strip by strip; inside a strip from leading edge to
    trailing edge. Strips are ordered surface by surface; on a symmetric
    surface from the left tip to the right tip.
    """

    collocation: str
    n_chord: int
    # --- panels -----------------------------------------------------------
    a: np.ndarray
    b: np.ndarray
    a_te: np.ndarray
    b_te: np.ndarray
    cp: np.ndarray
    normal_bc: np.ndarray
    panel_strip: np.ndarray
    panel_mirror: np.ndarray
    panel_length: np.ndarray
    # --- strips -----------------------------------------------------------
    strip_surface: np.ndarray
    le_left: np.ndarray
    le_right: np.ndarray
    te_left: np.ndarray
    te_right: np.ndarray
    qc_mid: np.ndarray
    dl: np.ndarray
    chord: np.ndarray
    twist: np.ndarray
    width: np.ndarray
    area: np.ndarray
    chord_dir: np.ndarray
    normal: np.ndarray
    normal_bc_strip: np.ndarray
    a0: np.ndarray
    alpha_L0: np.ndarray
    Cd0: np.ndarray
    Cm0: np.ndarray
    airfoils: list[AirfoilType]
    strip_mirror: np.ndarray
    strip_is_right: np.ndarray
    eta: np.ndarray
    cp_frac: np.ndarray
    surfaces: list[SurfaceSlice] = field(default_factory=list)
    # Core group of each strip: surfaces that share an edge have the same group.
    strip_core_group: np.ndarray | None = None
    # Warnings about surface edges that are near each other (see ``near_miss_warnings``).
    join_warnings: list[str] = field(default_factory=list)
    # Cache of the parts of the vortex system that do not change with the
    # angle of attack (see ventorum.aero.vortex). None means no cache. A
    # sweep sets it to a dict; the solvers use it only out of ground effect.
    kernel_cache: dict | None = field(default=None, repr=False, compare=False)
    # Results that depend only on the lattice (airfoil groups, symmetry
    # geometry, Trefftz strip data). Shared by the shallow copies that the
    # lattice cache hands out, so they are computed once per geometry.
    geom_cache: dict = field(default_factory=_GeomCache, repr=False, compare=False)
    control_info: list[dict] = field(default_factory=list)
    # Warnings about the mesh, the mean line and the section polar.
    # The cache issues them again when it returns a cached lattice. The
    # solvers give them to the trust score as notes.
    mesh_warnings: list[str] = field(default_factory=list)
    geometric_camber: np.ndarray | None = None
    # Hinge nodes of the chordwise legs (see ``a_kink`` in the class notes).
    # None when no leg has a hinge node.
    a_kink: np.ndarray | None = None
    b_kink: np.ndarray | None = None
    # Node chains of the legs on strips with geometric camber (see
    # ``leg_next`` in the class notes). None when no strip has one.
    leg_next: np.ndarray | None = None
    # Boundary-condition normals before the turn of the chordwise flaps.
    # None when no chordwise control turns a panel.
    normal_bc_clean: np.ndarray | None = None
    camber_fallback: bool = False
    has_camber_offset: bool = False
    camber_frames: list[dict] | None = None
    # Steps of the spanwise circulation at the side edges of the controls
    # (see ``control_edge_step`` in the class notes). None when the lattice
    # has no control edge.
    control_edge_step: np.ndarray | None = None
    # Apply the section lift slope in the system matrix on a fixed mesh.
    fixed_control_points: bool = False
    # Joint at each strip edge (see ``strip_joint`` in the class notes).
    strip_joint: np.ndarray | None = None
    # Span fractions of moved control points (see ``flow_frac`` in the class notes).
    flow_frac: np.ndarray | None = None
    # Wake legs along the joint lines (see ``wake_run`` in the class notes).
    wake_run: np.ndarray | None = None

    def __post_init__(self) -> None:
        """Keep Trefftz, joint and device data local and restore joined legs after rigid motion.

        ``dataclasses.replace`` can pass the old cache with new trailing
        edges. Each device lattice holds both the geometry and its wake.
        Only shallow copies from the lattice cache can share these data.
        """
        from ventorum.gpu.memory import GPU_KEYS

        local = ("trefftz_core_data", "joint_legs", *GPU_KEYS)
        self.geom_cache = _GeomCache({
            key: value for key, value in self.geom_cache.items()
            if not (isinstance(key, tuple) and key and key[0] in local)
        })
        # A rigid copy has the join flags and a new geometry cache.
        # New builds and the temporary segment lattices start empty.
        if self.collocation == "vlm" and self.geom_cache and any(
                isinstance(sf, SurfaceSlice) and sf.edge_joined is not None
                and (sf.edge_joined[0] or sf.edge_joined[-1]) for sf in self.surfaces):
            _restore_joint_legs(self)
        if self.strip_joint is None:
            self.strip_joint = _find_strip_joints(self.surfaces, self.width.shape[0])

    @property
    def n_panels(self) -> int:
        """Return the number of panels."""
        return int(self.a.shape[0])

    @property
    def n_strips(self) -> int:
        """Return the number of spanwise strips."""
        return int(self.chord.shape[0])

    @property
    def core_width(self) -> np.ndarray:
        """Strip width that sets the vortex core of each strip [m]: at a joint, the width of the narrowest strip."""
        if self.strip_joint is None:
            # A lattice stored by a version without this array.
            self.strip_joint = _find_strip_joints(self.surfaces, self.width.shape[0])
        return _core_widths(self.width, self.strip_joint)

    @property
    def rc(self) -> np.ndarray:
        """Core radius of every panel horseshoe [m]."""
        return CORE_RADIUS_FRACTION * np.minimum(self.core_width[self.panel_strip], self.panel_length)

    @property
    def control_frac(self) -> np.ndarray:
        """Span fraction of the control points from the left edge of each strip [-], shape (n_strips,)."""
        return self.cp_frac if self.flow_frac is None else self.flow_frac

    @property
    def wake_left(self) -> np.ndarray:
        """Points where the wake legs leave the left edge of each strip [m], shape (n_strips, 3) (see ``a_te``)."""
        return self.te_left if self.wake_run is None else self.te_left + self.wake_run[:, 0]

    @property
    def wake_right(self) -> np.ndarray:
        """Points where the wake legs leave the right edge of each strip [m], shape (n_strips, 3) (see ``b_te``)."""
        return self.te_right if self.wake_run is None else self.te_right + self.wake_run[:, 1]

    @property
    def force_points(self) -> np.ndarray:
        """Points on every bound vortex where the induced velocity is taken, at the span fraction ``cp_frac`` [m]."""
        f = self.cp_frac[self.panel_strip][:, None]
        return self.a + f * (self.b - self.a)

    @property
    def has_tabulated(self) -> bool:
        """Return True if one or more airfoils are tabulated."""
        return any(isinstance(af, TabulatedAirfoil) for af in self.airfoils)

    def all_points(self) -> np.ndarray:
        """Return edge nodes and non-flat mean-surface points for clearance checks [m]."""
        deflected = any(
            info["mode"] == "chordwise" and info["deflection_rad"] != 0.0 for info in self.control_info
        )
        pts = [s.edge_le for s in self.surfaces]
        if deflected:
            pts.extend([self.te_left, self.te_right])
            pts.extend(p[None, :] for pair in self.geom_cache.get("flap_hinges", {}).values() for p in pair)
        else:
            pts.extend(s.edge_te for s in self.surfaces)
        if self.has_camber_offset or deflected:
            pts.extend([self.a, self.b, self.cp, self.a_te, self.b_te])
        for frame in self.camber_frames or ():
            if "profile_points" in frame:
                # The frame follows rigid motion. Keep the clearance of
                # the physical mean line when induction uses its projection.
                xi, height = frame["profile_points"]
                vec = frame["te"] - frame["le"]
                points = (frame["le"][:, None] + xi[None, :, None] * vec[:, None]
                          + height[..., None] * frame["normal"][:, None])
                pts.append(points.reshape(-1, 3))
        return np.vstack(pts)

    def can_fold_symmetry(self) -> bool:
        """Return True if every panel has a mirror panel (all surfaces symmetric)."""
        return bool(np.all(self.panel_mirror >= 0))


# Join rule for surfaces that share an edge (see ``core_groups``).
# The tolerance is just below the smaller local strip width, with limits that are
# fractions of the shorter edge segment. A cross-surface core between two
# surfaces with a gap of a fraction g of the strip width lowers the lift of
# a split wing by about 6.5 %, 2.7 % and 0.6 % at g = 0.1, 0.4 and 1 (40
# strips; see the "Split surfaces" case of the verification report). A
# tolerance of 0.25 strip width, as first planned, is too small. The upper
# limit stops a coarse mesh from joining two real surfaces (a biplane).
# Leave a tenth of a vortex core between the limit and the next strip.
# This excludes a leg one width away even after coordinate subtraction.
JOIN_TOL_STRIP_FRACTION = 1.0 - 0.1 * CORE_RADIUS_FRACTION
JOIN_TOL_CHORD_FRACTION = 1e-6      # lower limit of the tolerance, as a fraction of the chord
JOIN_TOL_CHORD_MAX_FRACTION = 0.1   # upper limit of the tolerance, as a fraction of the chord
JOIN_MIN_OVERLAP = 0.5              # least overlap, as a fraction of the shorter edge segment
# Edges with different chords join over their common part (see chord_joints).
JOIN_MIN_COMMON = 0.02              # least common part, as a fraction of the shorter edge segment
JOIN_MIN_ANGLE_DEG = 15.0           # least angle between the strips of the two surfaces at such an edge
# Largest distance of such an edge from a strip edge inside the other surface along its span, over the smaller strip
# width. The edge then lies between the strip edges, near the control points. In 90 random joints without a strip
# edge at the line, a join over a larger distance gave worse loads than the cross-surface core.
JOIN_TOL_INSIDE_FRACTION = 0.1
# A joint closes the gap of its edges (see _close_joints). A gap above this fraction of the shortest chord there gives a note.
CLOSED_GAP_NOTE_FRACTION = 0.005
NEAR_MISS_MAX_ANGLE_DEG = 10.0      # edges closer to parallel than this can be a near miss
NEAR_MISS_MAX_GAP_CHORDS = 2.0      # largest gap that is a near miss, in local chords

#: Largest ratio of the strip widths of two surfaces at their common edge [-]
#: without a mesh warning. The strips there have one vortex core (see
#: :func:`_core_widths`), but the step of the width makes the error of the
#: lattice first order in the strip width. Most of this error is there at a
#: ratio of 4, and it hardly grows with a larger ratio. This is a Ventorum
#: mesh setting with no published source. M. Drela and H. Youngren (AVL User
#: Primer) recommend smooth changes of the strip width.
JOINT_WIDTH_RATIO_MAX = 4.0

#: Largest relative difference of the strip widths at a joint for equal strips
#: [-]. Equal strips keep the core of their own width. With this difference
#: the rest of the two legs at the joint (see :func:`_core_widths`) is at most
#: about 0.02 (rc / d)^2 of the circulation at the distance d [m] from the
#: legs, with rc [m] the core radius. The forces of the legs on each other do
#: not depend on their cores (:mod:`ventorum.aero.joint_legs`). The limit is
#: larger than the steps of finite differences, so the loads stay smooth when
#: a small motion of the mesh makes equal strips unequal. It is a code
#: setting with no published source.
JOINT_WIDTH_RTOL = 0.01


def _edge_strip_widths(surf: SurfaceSlice) -> np.ndarray:
    """Return the width of the narrowest strip at each edge of *surf* [m].

    The width of a strip is the distance between the quarter-chord points of
    its two edges.
    """
    qc = surf.edge_le + 0.25 * (surf.edge_te - surf.edge_le)
    seg = np.linalg.norm(np.diff(qc, axis=0), axis=1)
    out = np.empty(qc.shape[0])
    out[0], out[-1] = seg[0], seg[-1]
    if seg.size > 1:
        out[1:-1] = np.minimum(seg[:-1], seg[1:])
    return out


def _perpendicular_distance(p: np.ndarray, origin: np.ndarray, unit: np.ndarray) -> np.ndarray:
    """Distance of the points *p* (n, 3) from the line through *origin* with direction *unit* [m]."""
    d = p - origin
    return np.linalg.norm(d - np.outer(d @ unit, unit), axis=1)


def _interior_edge(surf: SurfaceSlice, k: int) -> bool:
    """Return True when edge *k* of *surf* is an interior strip edge.

    The two end edges are not interior. The root edge of a symmetric surface
    (its plane of symmetry) is not interior either: it is at the same place
    for every mesh.
    """
    n = int(np.asarray(surf.edge_le).shape[0])
    if k == 0 or k == n - 1:
        return False
    return not (getattr(surf, "is_symmetric", False) and n % 2 == 1 and k == n // 2)


def _relate_surfaces(si: SurfaceSlice, sj: SurfaceSlice) -> tuple[bool, tuple[float, float] | None, dict]:
    """Compare the edges of two surfaces.

    Return ``(joined, near_miss, info)``. ``joined`` is True when an edge
    segment (the line from the leading-edge node to the trailing-edge node
    of one section) of *si* lies on an edge segment of *sj* within the
    tolerance. The tolerance is ``JOIN_TOL_STRIP_FRACTION`` times the smaller
    local strip width, kept between ``JOIN_TOL_CHORD_FRACTION`` times the
    longer segment and ``JOIN_TOL_CHORD_MAX_FRACTION`` times the shorter
    segment. There are two cases:

    * The chordwise grids of the two edges match: the leading-edge and
      trailing-edge nodes of one edge are, along the edge line, within the
      tolerance of the end nodes of the other edge (in the same or the
      opposite order).
    * The chords are different. The two edges then have the same direction
      and a common part of at least ``JOIN_MIN_COMMON`` of the shorter
      segment, and the tolerance applies to the common part. The two
      surfaces must leave the edges in different directions
      (:func:`_leave_apart`), and an edge inside a surface must be at the line
      of the other edge (:func:`_at_strip_edge`). An
      edge pair next to a pair with matching grids does not count.

    ``near_miss`` is None, or ``(gap, local_chord)`` [m] of the
    closest pair of edges that are nearly parallel and overlap, but are not
    within the tolerance. ``info`` has these keys: ``"grid_mismatch"`` is True
    when two surfaces are not joined although two edges with different chords
    lie on each other: over at least ``JOIN_MIN_OVERLAP`` of the shorter one,
    or with surfaces that leave them in different directions; ``"distance"`` is
    the smallest distance of such edges [m]; ``"interior"`` lists
    ``"i"`` and/or ``"j"`` when the surfaces are joined only through an
    interior strip edge of *si* or *sj* (no pair of boundary edges is
    joined; see :func:`_interior_edge`); ``"edges"`` lists the joined pairs
    ``(edge of si, edge of sj)``, and ``"partial"`` those with different chords.
    """
    info: dict = {"grid_mismatch": False, "distance": np.inf, "interior": [], "edges": [], "partial": []}
    si, sj = _given_edges(si), _given_edges(sj)
    wi, wj = _edge_strip_widths(si), _edge_strip_widths(sj)
    a0_all, b0_all = np.asarray(si.edge_le, dtype=float), np.asarray(sj.edge_le, dtype=float)
    va, vb = np.asarray(si.edge_te, dtype=float) - a0_all, np.asarray(sj.edge_te, dtype=float) - b0_all
    la_all, lb_all = np.linalg.norm(va, axis=1), np.linalg.norm(vb, axis=1)
    ia, ib = np.flatnonzero(la_all >= 1e-12), np.flatnonzero(lb_all >= 1e-12)
    if ia.size == 0 or ib.size == 0:
        return False, None, info
    b0, lb, wjb = b0_all[ib], lb_all[ib], wj[ib]
    b1 = b0 + vb[ib]
    ub = vb[ib] / lb[:, None]

    def _perp(p: np.ndarray, origin: np.ndarray, unit: np.ndarray) -> np.ndarray:
        # Distance of the points p (..., 3) from the lines through origin with direction unit [m].
        d = p - origin
        return np.linalg.norm(d - np.sum(d * unit, axis=-1)[..., None] * unit, axis=-1)

    # All pairs of edges at once, in blocks of rows of si to bound the memory.
    # The pairs are visited in the same order as a double loop (row-major), so
    # the first closest near miss is the same.
    best: tuple[float, float] | None = None
    joined = False
    partial: list[tuple[int, int, float]] = []
    distance = np.inf
    rows = max(1, 2_000_000 // max(ib.size, 1))
    for s0 in range(0, ia.size, rows):
        sel = ia[s0:s0 + rows]
        a0 = a0_all[sel][:, None, :]
        la = la_all[sel][:, None]
        ua = va[sel][:, None, :] / la[..., None]
        a1 = a0 + va[sel][:, None, :]
        d_b0, d_b1 = _perp(b0[None], a0, ua), _perp(b1[None], a0, ua)
        d_a0, d_a1 = _perp(a0, b0[None], ub[None]), _perp(a1, b0[None], ub[None])
        gap = np.maximum(np.maximum(d_b0, d_b1), np.maximum(d_a0, d_a1))
        t0 = np.sum((b0[None] - a0) * ua, axis=-1)
        t1 = np.sum((b1[None] - a0) * ua, axis=-1)
        t_lo, t_hi = np.minimum(t0, t1), np.maximum(t0, t1)
        lmin, lmax = np.minimum(la, lb[None]), np.maximum(la, lb[None])
        overlap = np.maximum(0.0, np.minimum(la, t_hi) - np.maximum(0.0, t_lo)) / lmin
        valid = overlap >= JOIN_MIN_OVERLAP
        tol = np.clip(
            JOIN_TOL_STRIP_FRACTION * np.minimum(wi[sel][:, None], wjb[None]),
            JOIN_TOL_CHORD_FRACTION * lmax, JOIN_TOL_CHORD_MAX_FRACTION * lmin,
        )
        close = valid & (gap <= tol)
        grid = ((np.abs(t0) <= tol) & (np.abs(t1 - la) <= tol)) | ((np.abs(t1) <= tol) & (np.abs(t0 - la) <= tol))
        pairs = close & grid
        if np.any(pairs):
            joined = True
            info["edges"] += [(int(sel[r]), int(ib[c])) for r, c in zip(*np.nonzero(pairs))]
        # Each end of the common part is an end of one of the two edges, so its distance from the other line is known.
        common = np.maximum(np.where(t0 >= 0.0, d_b0, d_a0), np.where(t1 <= la, d_b1, d_a1))
        other = (t1 > t0) & (overlap >= JOIN_MIN_COMMON) & (common <= tol) & ~pairs
        partial += [(int(sel[r]), int(ib[c]), float(common[r, c])) for r, c in zip(*np.nonzero(other))]
        distance = min(distance, float(np.min(np.where(other, common, gap), where=close & ~grid, initial=np.inf)))
        if joined:
            continue
        cosang = np.minimum(1.0, np.abs(np.sum(ua * ub[None], axis=-1)))
        near = valid & ~close & (np.degrees(np.arccos(cosang)) < NEAR_MISS_MAX_ANGLE_DEG) & (
            gap <= NEAR_MISS_MAX_GAP_CHORDS * lmin)
        if np.any(near):
            k = int(np.argmin(np.where(near, gap, np.inf)))
            g, c = float(gap.flat[k]), float(lmin.flat[k])
            if best is None or g < best[0]:
                best = (g, c)
    matched = np.array(info["edges"], dtype=int).reshape(-1, 2)
    for e, f, apart in partial:
        if np.any(np.all(np.abs(matched - (e, f)) <= 1, axis=1)) or not _leave_apart(si, e, sj, f):
            continue
        if _at_strip_edge(si, e, sj, f, min(wi[e], wj[f])):
            info["partial"].append((e, f))
        else:
            distance = min(distance, apart)
    info["edges"] += info["partial"]
    if info["edges"]:
        # The join tolerance can also accept the interior edge next to a
        # joined boundary edge; only a join with no boundary pair is reported.
        inside = [(_interior_edge(si, e), _interior_edge(sj, f)) for e, f in info["edges"]]
        if all(e or f for e, f in inside):
            info["interior"] = [name for k, name in enumerate("ij") if any(pair[k] for pair in inside)]
        return True, None, info
    info["grid_mismatch"], info["distance"] = bool(np.isfinite(distance)), distance
    return False, best, info


def _strip_steps(surface: SurfaceSlice, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the unit vector of the chord line of edge *k* and those from it into the strips next to it, at right angles [-]."""
    le, line = surface.edge_le, surface.edge_te[k] - surface.edge_le[k]
    qc = le + 0.25 * (surface.edge_te - le)
    unit = line / np.linalg.norm(line)
    steps = np.array([qc[j] - qc[k] for j in (k - 1, k + 1) if 0 <= j < len(qc)])
    steps -= np.outer(steps @ unit, unit)
    return unit, steps / np.maximum(np.linalg.norm(steps, axis=1, keepdims=True), 1e-300)


def _leave_apart(si: SurfaceSlice, e: int, sj: SurfaceSlice, f: int) -> bool:
    """Return True when the strips of two surfaces leave the near edges *e* of *si* and *f* of *sj* in different directions.

    The least angle is ``JOIN_MIN_ANGLE_DEG``. A slotted flap close to a wing
    has many edges near those of the wing, but the two surfaces lie side by
    side.
    """
    return bool(np.max(_strip_steps(si, e)[1] @ _strip_steps(sj, f)[1].T) < np.cos(np.radians(JOIN_MIN_ANGLE_DEG)))


def _at_strip_edge(si: SurfaceSlice, e: int, sj: SurfaceSlice, f: int, width: float) -> bool:
    """Return True when edge *e* of *si* and edge *f* of *sj* are at one place along the span of both surfaces.

    This is for edges with different chords inside a surface, with a strip on
    both sides. The distance of the two lines over their common part, along
    the span of this surface, is not more than ``JOIN_TOL_INSIDE_FRACTION`` of
    the strip *width* [m]. A distance normal to the surface, for example from
    the incidence of a tailplane on a fin, has the tolerance of equal chords.
    """
    (u, first), (v, second) = _strip_steps(si, e), _strip_steps(sj, f)
    o, p = si.edge_le[e], sj.edge_le[f]
    length = float(np.linalg.norm(si.edge_te[e] - o))
    # The ends of the common part on the first line, and their distances from the second line [m].
    stations = sorted(float((q - o) @ u) for q in (p, sj.edge_te[f]))
    ends = o + np.outer([max(0.0, stations[0]), min(length, stations[1])], u)
    apart = ends - p - np.outer((ends - p) @ v, v)
    limit = max(JOIN_TOL_INSIDE_FRACTION * width, JOIN_TOL_CHORD_FRACTION * length)
    return all(len(steps) < 2 or float(np.max(np.abs(apart @ steps.T))) <= limit for steps in (first, second))


def check_overlaps(lattice: VortexLattice) -> None:
    """Refuse a lattice where two surfaces overlap.

    Two control points of different surfaces closer than a limit mean that
    the surfaces overlap (they share more than an edge). The limit is the
    smaller of two values: 1.0e-3 times the smaller local chord of the two
    strips (``OVERLAP_FRACTION``), and 0.25 times the smaller local strip
    width of the two strips (``OVERLAP_WIDTH_FRACTION``). The strips of one
    surface never count as an overlap with each other.

    Two surfaces that only share an edge still pass. Each control point is
    at the spanwise middle of its strip, so two control points across a
    shared edge are at least half of the smaller strip width apart. The
    width limit keeps this true on fine meshes that cluster strips at the
    shared edge (cosine spacing at a root or at a winglet join), where the
    strips are narrower than the chord limit. Two surfaces that lie on each
    other have control points at the same place and are refused.

    Parameters
    ----------
    lattice : VortexLattice
        Built lattice; control points ``cp`` are in body axes [m],
        ``chord`` holds the strip chords [m] and ``width`` the strip
        widths [m].

    Raises
    ------
    ValueError
        If two control points of different surfaces overlap, naming both
        surfaces.
    """
    if len(lattice.surfaces) < 2:
        return  # the strips of one surface never count as an overlap with each other
    from scipy.spatial import cKDTree

    OVERLAP_FRACTION = 1.0e-3
    OVERLAP_WIDTH_FRACTION = 0.25
    cp = np.asarray(lattice.cp, dtype=float)
    if cp.shape[0] < 2:
        return
    panels = np.asarray(lattice.panel_strip, dtype=int)
    panel_surface = np.asarray(lattice.strip_surface, dtype=int)[panels]
    panel_chord = np.asarray(lattice.chord, dtype=float)[panels]
    panel_width = np.abs(np.asarray(lattice.width, dtype=float))[panels]
    keep = np.flatnonzero(np.all(np.isfinite(cp), axis=1))
    if keep.size < 2:
        return
    pts = cp[keep]
    surf_of = panel_surface[keep]
    chord = panel_chord[keep]
    width = panel_width[keep]
    r_max = OVERLAP_FRACTION * float(np.max(chord))
    if not np.isfinite(r_max) or r_max <= 0.0:
        return
    tree = cKDTree(pts)
    for i, j in sorted(tree.query_pairs(r_max)):
        if surf_of[i] == surf_of[j]:
            continue
        dist = float(np.linalg.norm(pts[i] - pts[j]))
        limit = min(OVERLAP_FRACTION * min(float(chord[i]), float(chord[j])),
                    OVERLAP_WIDTH_FRACTION * min(float(width[i]), float(width[j])))
        if dist < limit:
            name_i = lattice.surfaces[int(surf_of[i])].name
            name_j = lattice.surfaces[int(surf_of[j])].name
            raise ValueError(
                f"Surfaces '{name_i}' and '{name_j}' overlap: control points "
                f"{int(keep[i])} and {int(keep[j])} are {dist:.3g} m apart "
                f"(closer than {limit:.3g} m: the smaller of 1.0e-3 times the smaller "
                "local chord and 0.25 times the smaller local strip width). "
                "Two surfaces at the same place are not valid: move them apart "
                "or join them into one surface."
            )


def core_groups(surfaces: list[SurfaceSlice]) -> np.ndarray:
    """Return the core group of each surface.

    Two surfaces are in the same group if they share an edge: an edge segment
    of one (the line from the leading-edge node to the trailing-edge node of
    one section, after mirroring) lies on an edge segment of the other within
    a tolerance. The chords of the two edges can be different (see
    :func:`_relate_surfaces`). The
    tolerance is just below the smaller local strip width, with limits.
    The groups are the connected sets of this relation.
    """
    n = len(surfaces)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if _relate_surfaces(surfaces[i], surfaces[j])[0]:
                parent[find(j)] = find(i)
    return np.array([find(i) for i in range(n)], dtype=int)


def mark_joined_edges(surfaces: list[SurfaceSlice]) -> None:
    """Set ``edge_joined`` of each surface: True for the edges joined to an edge of another surface.

    The join rule is the one of :func:`core_groups` (see :func:`_relate_surfaces`).
    """
    _mark_joins(surfaces)


def _mark_joins(surfaces: list[SurfaceSlice], *, mark: bool = True) -> tuple[list, dict, list]:
    """Return joined end pairs, edge-to-surface partners and all joined pairs. Keep flags on a rigid copy."""
    ends = []
    pairs = []
    partners: dict[tuple[int, int], set[int]] = {}
    if mark:
        for sf in surfaces:
            sf.edge_joined = np.zeros(np.asarray(sf.edge_le).shape[0], dtype=bool)
    for i in range(len(surfaces)):
        for j in range(i + 1, len(surfaces)):
            joined, _, info = _relate_surfaces(surfaces[i], surfaces[j])
            if joined:
                for ei, ej in info["edges"]:
                    if mark:
                        surfaces[i].edge_joined[ei] = True
                        surfaces[j].edge_joined[ej] = True
                    partners.setdefault((i, ei), set()).add(j)
                    partners.setdefault((j, ej), set()).add(i)
                    pairs.append(((i, ei), (j, ej)))
                    if ei in (0, len(surfaces[i].edge_le) - 1) and ej in (0, len(surfaces[j].edge_le) - 1):
                        ends.append(((i, ei), (j, ej)))
    return ends, partners, pairs


def _find_strip_joints(surfaces: list, n_strips: int) -> np.ndarray:
    """Return the joint number at each strip edge of the *surfaces* of a lattice (see ``VortexLattice.strip_joint``)."""
    if len(surfaces) < 2 or not all(isinstance(sf, SurfaceSlice) for sf in surfaces):
        return np.full((n_strips, 2), -1, dtype=np.int64)
    return _strip_joints(surfaces, _mark_joins(surfaces, mark=False)[2], n_strips)


def _strip_joints(surfaces: list[SurfaceSlice], pairs: list, n_strips: int) -> np.ndarray:
    """Return the joint number at each strip edge, -1 without a joint (see ``VortexLattice.strip_joint``).

    *pairs* are the joined edges of :func:`_mark_joins`. The join tolerance
    is about one strip width. So it can also accept the strip edges next to
    the joint, on a swept surface and on surfaces with a small angle between
    them. Only the pairs of :func:`_closest_pairs` count. An
    interior edge has a strip on both sides.
    """
    joint = np.full((n_strips, 2), -1, dtype=np.int64)
    for number, _ in _closest_pairs(surfaces, pairs):
        # The edge is on the right of the strip before it and on the left of the strip after it.
        at = tuple(np.transpose([
            (surfaces[i].strips.start + e - side, side) for i, e in pairs[number] for side in (0, 1)
            if 0 <= e - side < surfaces[i].strips.stop - surfaces[i].strips.start]))
        joint[np.isin(joint, joint[at][joint[at] >= 0])] = number
        joint[at] = number
    return joint


def _closest_pairs(surfaces: list[SurfaceSlice], pairs: list) -> list[tuple[int, tuple]]:
    """Return the number and the gap of each pair that is closer than the pairs of the next edges of the same two surfaces.

    Of pairs with one gap the first one counts. The gap has three numbers over
    the chord: the distance of the pair from its common line
    (:func:`ventorum.geometry.joint_lines.pair_distance`), the largest distance
    of the lines over the common part, and the largest distance of the end
    points. The first one counts at a fold. A wing tip that goes a little past
    the root of a winglet belongs to this root, where the two planes meet. An
    edge of the winglet farther out can be nearer to the tip.
    """
    surfaces = [_given_edges(sf) for sf in surfaces]
    le_all, te_all = [np.asarray(sf.edge_le) for sf in surfaces], [np.asarray(sf.edge_te) for sf in surfaces]
    gaps = []
    for a, b in pairs:
        (le, te), (le_b, te_b) = ((surfaces[i].edge_le[e], surfaces[i].edge_te[e]) for i, e in (a, b))
        # The leading-edge node of one edge can lie at the trailing edge of the other.
        gap = min(max(np.linalg.norm(le - p), np.linalg.norm(te - q)) for p, q in ((le_b, te_b), (te_b, le_b)))
        if (te - le) @ (te_b - le_b) > 0.0:
            # The lines of two edges with different chords.
            gap = (common_part(le, te, le_b, te_b)[1], gap)
        else:
            gap = (gap, gap)
        gaps.append(tuple(round(float(g / np.linalg.norm(te - le)), 9) for g in (pair_distance(le_all, te_all, [a, b]), *gap)))
    closest = []
    for number, (a, b) in enumerate(pairs):
        near = [k for k, (p, q) in enumerate(pairs) if p[0] == a[0] and q[0] == b[0]
                and abs(p[1] - a[1]) <= 1 and abs(q[1] - b[1]) <= 1]
        if min(near, key=gaps.__getitem__) == number:
            closest.append((number, gaps[number]))
    return closest


def joint_lines(surfaces: list[SurfaceSlice]) -> list[list[tuple[int, int]]]:
    """Return the edges (surface, edge) that belong on one line, for each joint (:mod:`ventorum.geometry.joint_lines`).

    A line has at most one edge of each surface. The closest pairs come first.
    A tailplane can meet a fin close to the end of this fin, where a second
    fin starts. The two fins then have a line of their own. Two edges whose
    strips are side by side, such as the tips of a biplane with a small gap,
    have no common line (:func:`_leave_apart`). They stay in one core group.
    """
    if len(surfaces) < 2 or not all(isinstance(sf, SurfaceSlice) for sf in surfaces):
        return []
    given = [_given_edges(sf) for sf in surfaces]
    pairs = [pair for pair in _mark_joins(surfaces, mark=False)[2]
             if _leave_apart(given[pair[0][0]], pair[0][1], given[pair[1][0]], pair[1][1])]
    lines: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for number, _ in sorted(_closest_pairs(surfaces, pairs), key=lambda item: item[1]):
        one, two = (lines.get(edge, [edge]) for edge in pairs[number])
        if one is two or {s for s, _ in one} & {s for s, _ in two}:
            continue
        line = sorted(one + two)
        lines.update((edge, line) for edge in line)
    return [line for edge, line in sorted(lines.items()) if edge == line[0]]


def _given_edges(surface: SurfaceSlice) -> SurfaceSlice:
    """Return *surface* with the edge nodes of the definition, without the moves of :func:`_close_joints`.

    The join rule compares these nodes. So it finds the same joints before and
    after the edges are on one line.
    """
    if surface.edge_le_given is None:
        return surface
    return replace(surface, edge_le=surface.edge_le_given, edge_te=surface.edge_te_given)


def _close_joints(surfaces: list[SurfaceSlice], strips: dict) -> str | None:
    """Put the edges of the surfaces at each joint on one line (:mod:`ventorum.geometry.joint_lines`).

    The nodes of the definition stay in ``edge_le_given`` and
    ``edge_te_given``. Edges on one line keep their nodes, bit for bit.

    Parameters
    ----------
    surfaces : list of SurfaceSlice
        The surfaces. The function changes their edge nodes and chords.
    strips : dict
        Edge nodes of the strips ``le_l``, ``le_r``, ``te_l``, ``te_r`` [m] and
        their ``chord`` [m], to change in place.

    Returns
    -------
    str or None
        The note on the largest gap that this step closed, above
        ``CLOSED_GAP_NOTE_FRACTION`` of the chord.
    """
    joints = joint_lines(surfaces)
    if not joints:
        return None
    given = [sf.edge_le for sf in surfaces], [sf.edge_te for sf in surfaces]
    le, te, moved = close_edges(np, *given, joints)
    gaps = []
    for members in moved:
        lengths = [float(np.linalg.norm(given[1][s][e] - given[0][s][e])) for s, e in members]
        gap = max(float(common_part(given[0][s][e], given[1][s][e], given[0][r][f], given[1][r][f])[1])
                  for (s, e), (r, f) in itertools.combinations(members, 2) if s != r)
        gaps.append((gap / min(lengths), gap, sorted({surfaces[s].name for s, _ in members})))
    for s in sorted({s for members in moved for s, _ in members}):
        sf = surfaces[s]
        sf.edge_le_given, sf.edge_te_given = given[0][s], given[1][s]
        sf.edge_le, sf.edge_te, sf.edge_chord = le[s], te[s], np.array(sf.edge_chord)
        sf.edge_le_chord, sf.edge_te_chord = le[s].copy(), te[s].copy()
        changed = np.any((sf.edge_le != sf.edge_le_given) | (sf.edge_te != sf.edge_te_given), axis=1)
        sf.edge_chord[changed] = np.linalg.norm(sf.edge_te - sf.edge_le, axis=1)[changed]
        k = np.flatnonzero(changed[:-1] | changed[1:])
        at = sf.strips.start + k
        strips["le_l"][at], strips["le_r"][at] = sf.edge_le[k], sf.edge_le[k + 1]
        strips["te_l"][at], strips["te_r"][at] = sf.edge_te[k], sf.edge_te[k + 1]
        strips["chord"][at] = 0.5 * (sf.edge_chord[k] + sf.edge_chord[k + 1])
    large = [gap for gap in gaps if gap[0] > CLOSED_GAP_NOTE_FRACTION]
    if not large:
        return None
    # Mirrored joints have the same gap to round-off: take the last one, on the right half.
    ratio, gap, names = max(reversed(large), key=lambda item: round(item[0], 6))
    more = "" if len(large) == 1 else f" {len(large)} joints have a gap like this."
    return (
        f"The edges of surfaces {', '.join(repr(name) for name in names)} are up to {1e3 * gap:.1f} mm apart at their "
        f"joint ({100.0 * ratio:.1f} % of the chord). The lattice closes this gap: it trims or extends each surface in its own "
        f"plane, so that the edges are on one line.{more}"
    )


def _moved_points_note(surfaces: list[SurfaceSlice], moved: np.ndarray) -> str:
    """Return the note on the control points that move away from a joint of three or more chord grids.

    *moved* is True for each strip with this rule
    (:func:`ventorum.geometry.chord_joints.follow_outer_strips`), shape (n_strips,).
    """
    joints = [members for members in joint_lines(surfaces)
              if any(moved[surfaces[s].strips][max(e - 1, 0):e + 1].any() for s, e in members)]
    names = sorted({surfaces[s].name for s, _ in joints[-1]}) if joints else []
    where = f"the joint of surfaces {', '.join(repr(name) for name in names)}" if names else "a joint"
    more = "" if len(joints) < 2 else f" {len(joints)} joints have this rule."
    return (
        f"Three or more different chords meet at {where}. The strips there are narrower than a quarter of a chordwise "
        f"panel, so the control points of {int(moved.sum())} strips move away from the joint. The loads are less accurate "
        f"than at a joint of two chords.{more}"
    )


def _joint_strips(width: np.ndarray, joint: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the strips at a joint, the group and the least width of each one [m] and a flag of the narrowest strips.

    *joint* is the ``strip_joint`` array of a lattice. The strips of one
    joint are one group. A strip has one core, so a strip between two joints
    connects their groups. The narrowest strips of a group have its least
    width to :data:`JOINT_WIDTH_RTOL`.
    """
    strips = np.flatnonzero(joint.max(axis=1) >= 0)
    ends = joint[strips]
    group = np.where(ends < 0, ends.max(axis=1)[:, None], ends)
    # A number of a group is its smallest joint number: pass it on through the strips with two joints.
    label = np.arange(int(joint.max(initial=-1)) + 1)
    while True:
        new = label.copy()
        np.minimum.at(new, group.ravel(), np.repeat(label[group].min(axis=1), 2))
        if np.array_equal(new, label):
            break
        label = new
    group = label[group[:, 0]]
    least = np.full(label.size, np.inf)
    np.minimum.at(least, group, width[strips])
    least = least[group]
    return strips, group, least, width[strips] <= least * (1.0 + JOINT_WIDTH_RTOL)


def _core_widths(width: np.ndarray, joint: np.ndarray) -> np.ndarray:
    """Return the strip width that sets the vortex core of each strip [m].

    The trailing vorticity is the spanwise change of the circulation
    (J. Katz and A. Plotkin, Low-Speed Aerodynamics, 2nd ed., 2001, chapter
    12). At a joint the circulation continues on the next surface, so the
    trailing legs of the strips there must cancel except for this change. The
    code sums the leg of each strip with the full circulation of the strip.
    Two legs with different cores leave a rest that is proportional to the
    full circulation. So all strips at a joint (*joint*, see
    :func:`_strip_joints`) have the core of the narrowest strip. This is a
    Ventorum rule. The narrowest strips keep their own width (see
    :data:`JOINT_WIDTH_RTOL`).
    """
    if joint.max(initial=-1) < 0:
        return width
    strips, _, least, narrow = _joint_strips(width, joint)
    if narrow.all():
        return width
    out = width.copy()
    out[strips[~narrow]] = least[~narrow]
    return out


def _joint_width_note(surfaces: list[SurfaceSlice], width: np.ndarray, pairs: list) -> str | None:
    """Return the mesh warning of the joint with the largest step of the strip width [m], or None.

    *pairs* are the joined edges of :func:`_mark_joins`. An interior edge
    has two strips: use the narrower one. The limit of the ratio [-] is
    :data:`JOINT_WIDTH_RATIO_MAX`.
    """
    worst, ends = JOINT_WIDTH_RATIO_MAX, None
    for pair in pairs:
        found = []
        for i, e in pair:
            sl = surfaces[i].strips
            found.append((float(np.min(width[sl][max(e - 1, 0):e + 1])), surfaces[i].name))
        found.sort()
        if found[1][0] > worst * found[0][0]:
            worst, ends = found[1][0] / found[0][0], found
    if ends is None:
        return None
    (w0, narrow), (w1, wide) = ends
    return (
        f"Strip widths at a joint: at the common edge of surfaces '{narrow}' and '{wide}' the strips are "
        f"{w0:.3g} m and {w1:.3g} m wide, a factor of {worst:.3g} (limit {JOINT_WIDTH_RATIO_MAX:g}). The step "
        "of the width makes the error of the loads first order in the strip width, so more panels are "
        "necessary for the same accuracy. The side force, the roll and the yaw have larger errors than the "
        "lift and the drag. Set spacing and n_panels of these surfaces so that the strips at the joint have "
        "about the same width."
    )


def _interior_leg_weight(ops, le, te, edge, end, widths=None):
    """Return the tangential force fraction [-] next to a joined end.

    For the segment loads of Katz and Plotkin (2001), release a spurious
    kink on a straight interior edge over the last tenth of the tolerance.
    Use the distance between chord endpoints [m] before camber or flap
    motion. Keep the original strip widths [m] under a rigid rotation.
    This cubic is a Ventorum approximation.
    """
    s, i = edge
    r, j = end

    def width(si, a, b):
        if widths is not None:
            return widths[si][min(a, b)]
        dl = le[si][b] - le[si][a]
        dt = te[si][b] - te[si][a]
        return ops.norm(ops.yz(0.75 * dl + 0.25 * dt))

    narrow = ops.minimum(width(s, i - 1, i), width(s, i, i + 1))
    narrow = ops.minimum(narrow, width(r, j, j - 1 if j else 1))
    chord = ops.minimum(ops.norm(te[s][i] - le[s][i]), ops.norm(te[r][j] - le[r][j]))
    tol = ops.minimum(JOIN_TOL_STRIP_FRACTION * narrow, JOIN_TOL_CHORD_MAX_FRACTION * chord)
    tol = ops.maximum(tol, JOIN_TOL_CHORD_FRACTION * chord)
    gap = ops.maximum(ops.norm(le[s][i] - le[r][j]), ops.norm(te[s][i] - te[r][j]))
    t = ops.clip((gap / tol - 0.9) / 0.1, 0., 1.)
    return t * t * (3. - 2. * t)


def _blend_joint_legs(lattice: VortexLattice, ends: list, partners: dict | None = None) -> None:
    """Restore the interior rule smoothly when a tip passes a joined root."""
    from ventorum.aero.loads import LEG_KINK, LEG_KINK_ROUNDOFF_RAD, LEG_SHARED

    _, scale, kind = lattice.geom_cache["leg_force_rules"]
    surfaces = lattice.surfaces
    le = [sf.edge_le if sf.edge_le_chord is None else sf.edge_le_chord for sf in surfaces]
    te = [sf.edge_te if sf.edge_te_chord is None else sf.edge_te_chord for sf in surfaces]
    widths = [lattice.width[sf.strips] for sf in surfaces]
    adjacent = {}
    for pair in ends:
        for (s, e), other in (pair, pair[::-1]):
            sd = surfaces[s].strip_span_def
            i = e - 1 if e else 1
            if sd is not None and len(sd) > 1 and np.linalg.norm(sd[i] - sd[i - 1]) <= LEG_KINK_ROUNDOFF_RAD:
                adjacent.setdefault((s, i), []).append(other)
    blends = []
    for (s, i), others in adjacent.items():
        if partners and any(r not in {o[0] for o in others} for r in partners.get((s, i), ())):
            continue
        # The connected ends select the whole edge. A match of individual
        # cambered segments can switch inside the chord transition.
        p = (surfaces[s].strips.start + i) * lattice.n_chord + np.arange(lattice.n_chord)
        rows = np.r_[p, lattice.n_panels + p - lattice.n_chord]
        if lattice.a_kink is not None:
            rows = np.r_[rows, rows + 2 * lattice.n_panels]
        weight = min(_interior_leg_weight(_NumpyOps, le, te, (s, i), other, widths) for other in others)
        kind[rows] = LEG_SHARED if weight == 1. else LEG_KINK
        if 0. < weight < 1.:
            blends.append(((s, i), others, rows))
        scale[rows] = weight
    if blends:
        lattice.geom_cache["leg_blends"] = blends
    else:
        lattice.geom_cache.pop("leg_blends", None)


def _strip_frame(chord_dir: np.ndarray, dl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return span and normal unit vectors from chord directions and quarter-chord segments [m]."""
    span = dl / np.maximum(np.linalg.norm(dl, axis=1, keepdims=True), 1e-300)
    normal = cross3(chord_dir, span)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-300)
    return span, normal


def _restore_joint_legs(lattice: VortexLattice) -> None:
    """Rebuild joined leg rules on a rigid copy with the original strip widths [m]."""
    from ventorum.aero.loads import leg_force_rules

    ends, partners, _ = _mark_joins(lattice.surfaces, mark=False)
    if not ends:
        return
    if "leg_force_rules" not in lattice.geom_cache:
        # The transform already turns the rules of a flap. Otherwise use
        # the swept normal from before the planar section correction.
        _, normal = _strip_frame(lattice.chord_dir, lattice.dl)
        mesh = replace(lattice, normal=normal, geom_cache={}, join_warnings=[])
        lattice.geom_cache["leg_force_rules"] = leg_force_rules(mesh)
    _blend_joint_legs(lattice, ends, partners)


def near_miss_warnings(surfaces: list[SurfaceSlice]) -> list[str]:
    """Return the warnings about the edges of surfaces that are near each other.

    * Near miss: two edges are nearly parallel (angle below
      ``NEAR_MISS_MAX_ANGLE_DEG``), overlap, and are further apart than the
      join tolerance but not more than ``NEAR_MISS_MAX_GAP_CHORDS`` local
      chords.
    * Two edges with different chords are within the join tolerance, but the
      surfaces are not joined: the junction is not at a strip edge, or the
      surfaces lie side by side.
    * Interior edge: a joined edge is an interior strip edge of the other
      surface (for example a tail tip on the side of a fin). The join then
      depends on the mesh.

    Surfaces that are in one group through a third surface give no near-miss
    or grid warning.
    """
    groups = core_groups(surfaces)
    out = []
    for i in range(len(surfaces)):
        for j in range(i + 1, len(surfaces)):
            joined, near, info = _relate_surfaces(surfaces[i], surfaces[j])
            names = {"i": surfaces[i].name, "j": surfaces[j].name}
            if joined:
                for side in info["interior"]:
                    other = names["j" if side == "i" else "i"]
                    out.append(
                        f"An edge of surface '{other}' meets an interior strip edge of surface '{names[side]}'. "
                        "The surfaces are joined there, but the join depends on the mesh. Split "
                        f"'{names[side]}' there into two surfaces. A section of '{names[side]}' there moves a "
                        "strip edge to the junction only where the planform has a kink or the airfoil changes."
                    )
                continue
            if groups[i] == groups[j]:
                continue
            if info["grid_mismatch"]:
                out.append(
                    f"Surfaces '{surfaces[i].name}' and '{surfaces[j].name}' have edges with different chords "
                    f"{1e3 * info['distance']:.1f} mm apart. They are not joined: the cross-surface core acts between them. "
                    "The junction is not at a strip edge, or the two surfaces lie side by side. If the surfaces meet "
                    "there, split the surface that goes on past the junction into two surfaces that end there. A section "
                    "there gives a strip edge only where the planform has a kink or the airfoil changes."
                )
            elif near is not None:
                out.append(
                    f"Surfaces '{surfaces[i].name}' and '{surfaces[j].name}' have edges {1e3 * near[0]:.1f} mm "
                    "apart that are nearly parallel. They are not joined: the cross-surface core acts "
                    "between them. If they are one surface, make the edges match."
                )
    return out


def resolve_spacing(spacing: str | None, surf: LiftingSurface, collocation: str) -> str:
    """Spacing rule for a surface without other surfaces. ``"auto"`` depends on the method.

    :func:`_aircraft_spacings` changes the automatic spacing where the ends
    of surfaces meet.

    Lifting line: always tip clustering (``"half-cosine"``, which is cosine
    spacing over the whole span). Clustering at the root makes the lifting
    line worse wherever the quarter-chord line has a kink (sweep, or the
    forward sweep of a tapered wing with a straight leading edge).
    Vortex lattice: :func:`determine_optimal_spacing`.
    """
    s = (spacing or "auto").lower().replace("_", "-")
    if s != "auto":
        return s
    if collocation == "llt":
        return "half-cosine"
    from ventorum.geometry.discretization import determine_optimal_spacing
    return determine_optimal_spacing(surf)


def _section_breaks(surf: LiftingSurface) -> list[float]:
    """Span fractions of interior sections where the planform has a kink or the airfoil changes."""
    secs = _sorted_sections(surf)
    # A cranked wing has a few breaks; many sections describe a smooth curve
    # (for example an elliptic or circular planform), which needs no snapping.
    if len(secs) < 3 or len(secs) > 6:
        return []
    fr = np.array([s.y_frac for s in secs])
    out = []
    for k in range(1, len(secs) - 1):
        lo, mid, hi = secs[k - 1], secs[k], secs[k + 1]
        if not (mid.airfoil is lo.airfoil and mid.airfoil is hi.airfoil) and (
                repr(mid.airfoil) != repr(lo.airfoil) or repr(mid.airfoil) != repr(hi.airfoil)):
            out.append(float(fr[k]))
            continue
        d0, d1 = fr[k] - fr[k - 1], fr[k + 1] - fr[k]
        for attr in ("chord", "twist", "x_le", "z_le"):
            v = [getattr(lo, attr), getattr(mid, attr), getattr(hi, attr)]
            if any(x is None for x in v):
                continue
            s0, s1 = (v[1] - v[0]) / d0, (v[2] - v[1]) / d1
            if abs(s1 - s0) > 1e-9 * max(1.0, abs(s0), abs(s1)):
                out.append(float(fr[k]))
                break
    return out


def _smooth_stations(edges: Any, fixed: np.ndarray, spacing: str, xp: Any = np, arc: tuple | None = None) -> tuple:
    """Fit fixed span fractions [-] with a cubic in the spacing parameter.

    Use a Hermite cubic with harmonic mean slopes at interior knots.
    This is a Ventorum spacing rule. M. R. Mendenhall and S. B. Spangler
    (NASA CR-3004) align lattice columns at flap edges. M. Drela and
    H. Youngren (AVL User Primer) recommend smooth changes of strip width.
    The planform adjoint uses the same map with torch tensors. It gives
    the two angles *arc* [rad] of the spacing of a joined surface as tensors.
    """
    # Invert the spacing only at interior knots. The inverse can have
    # an infinite derivative at a fixed root or tip.
    e = edges[fixed[1:-1]]
    if spacing in ("half-cosine", "tip", "tip-clustered"):
        t, length, restore = xp.arcsin(e), np.pi / 2, xp.sin
    elif spacing in ("cosine", "full-cosine", "both"):
        t, length = xp.arccos(1 - 2 * e), np.pi

        def restore(x):
            return (1 - xp.cos(x)) / 2
    elif spacing in ("root-cosine", "root", "root-clustered"):
        t, length = xp.arccos(1 - e), np.pi / 2

        def restore(x):
            return 1 - xp.cos(x)
    elif spacing in ("power", "stretched"):
        t, length = 1 - (1 - e) ** (1 / 1.4), 1.0

        def restore(x):
            return 1 - (1 - x) ** 1.4
    elif arc is not None or _arc_angles(spacing) is not None:
        # Two angles [rad] of the cosine map, as numbers or as torch tensors.
        start, end = _arc_angles(spacing) if arc is None else arc
        if xp is not np and arc is None:
            start, end = edges.new_tensor(start), edges.new_tensor(end)
        low, scale = xp.sin(start), xp.sin(end) - xp.sin(start)
        t, length = xp.arcsin(low + scale * e) - start, end - start

        def restore(x):
            return (xp.sin(start + x) - low) / scale
    else:
        t, length = e, 1.0

        def restore(x):
            return x

    t = xp.concatenate((edges[:1], t, length * edges[-1:]))
    x = np.arange(2 * fixed[-1] + 1) * 0.5
    j = np.searchsorted(fixed[1:-1], x)
    steps = np.diff(fixed)
    u = (x - fixed[j]) / steps[j]
    if xp is not np:
        steps, u = edges.new_tensor(steps), edges.new_tensor(u)
    secant = (t[1:] - t[:-1]) / steps
    a, b = secant[:-1], secant[1:]
    slope = xp.concatenate((secant[:1], 2 * a * b / (a + b), secant[-1:]))
    grid = t[j] + (t[j + 1] - t[j]) * (3 - 2 * u) * u**2
    grid = grid + steps[j] * u * (1 - u) * ((1 - u) * slope[j] - u * slope[j + 1])
    eta = restore(grid)
    eta[2 * fixed] = edges[fixed]
    return eta[::2], eta[1::2]


def _surface_eta(surf: LiftingSurface, n_panels: int, spacing: str, *,
                 smooth: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Panel edges and control-point span fractions (mid parameter) of one half.

    A section where the planform has a kink or the airfoil changes is put on
    a strip edge (the nearest edge moves to it), so no strip averages across
    the break. This is done only for surfaces with at most 4 interior
    sections and when the breaks are at most a third of the panel count; a
    smooth planform given by many sections keeps the plain spacing.

    Control surface span limits (not 0 and not 1) are snapped after the
    section breaks, with the same nearest-edge and quarter-width rules,
    independently of the section-count rule.
    Only chordwise lattice controls use the smooth station shift, and only
    on a surface with a control limit that is not at the root or the tip.
    """
    edges, mids, _, _ = _station_trace(surf, n_panels, spacing, smooth)
    return edges, mids


def _station_trace(surf: LiftingSurface, n_panels: int, spacing: str, smooth: bool) -> tuple:
    """Return stations [-], section snaps and cubic knots for the planform adjoint."""
    edges, mids = get_spacing(spacing, n_panels, surf=surf)
    edges = np.asarray(edges, dtype=float).copy()
    mids = np.asarray(mids, dtype=float).copy()
    edges[0], edges[-1] = 0.0, 1.0
    breaks = _section_breaks(surf)
    moved: set[int] = set()
    snaps = {}
    shifted = False
    if breaks and len(breaks) <= max(1, (len(edges) - 1) // 3):
        for eb in breaks:
            cand = [i for i in range(1, len(edges) - 1) if i not in moved]
            if not cand:
                break
            i = min(cand, key=lambda j: abs(edges[j] - eb))
            if abs(edges[i] - eb) < 1e-12:
                moved.add(i)
                snaps[i] = (eb, False)
                continue
            # Keep both neighbouring strips at least a quarter of their old width.
            w_left, w_right = edges[i] - edges[i - 1], edges[i + 1] - edges[i]
            if eb - edges[i - 1] < 0.25 * w_left or edges[i + 1] - eb < 0.25 * w_right:
                continue
            edges[i] = eb
            snaps[i] = (eb, True)
            shifted = True
            mids[i - 1] = 0.5 * (edges[i - 1] + edges[i])
            mids[i] = 0.5 * (edges[i] + edges[i + 1])
            moved.add(i)

    controls = getattr(surf, "controls", [])
    # Interior control limits [-]: a limit at the root or the tip has no
    # side join, so it needs no smooth station shift.
    ctrl_limits: list[float] = []
    if controls:
        for c in controls:
            for lim in (c.eta_start, c.eta_end):
                if 1e-12 < lim < 1.0 - 1e-12:
                    ctrl_limits.append(float(lim))
        for clim in ctrl_limits:
            dist = np.abs(edges - clim)
            min_dist_idx = int(np.argmin(dist))
            if dist[min_dist_idx] < 1e-12:
                if 1 <= min_dist_idx < len(edges) - 1:
                    moved.add(min_dist_idx)
                continue
            cand = [i for i in range(1, len(edges) - 1) if i not in moved]
            if not cand:
                continue
            i = min(cand, key=lambda j: abs(edges[j] - clim))
            w_left, w_right = edges[i] - edges[i - 1], edges[i + 1] - edges[i]
            if clim - edges[i - 1] < 0.25 * w_left or edges[i + 1] - clim < 0.25 * w_right:
                continue
            edges[i] = clim
            shifted = True
            mids[i - 1] = 0.5 * (edges[i - 1] + edges[i])
            mids[i] = 0.5 * (edges[i] + edges[i + 1])
            moved.add(i)

    fixed = None
    if smooth and ctrl_limits and moved:
        fixed = np.array([0, *sorted(moved), n_panels])
        if shifted:
            edges, mids = _smooth_stations(edges, fixed, spacing)
            if not np.all((edges[:-1] < mids) & (mids < edges[1:])):
                raise InputError(f"[{surf.name}] The smooth control stations collapse a strip.")
    return edges, mids, snaps, fixed


def _surface_count(surf: LiftingSurface, settings: SolverSettings, ref_semi: float) -> int:
    """Return the strip count of one side, with reference semi-span *ref_semi* [m]."""
    if surf.n_panels is not None:
        return int(surf.n_panels)
    if getattr(settings, "proportional_panels", False):
        return compute_surface_n_panels(
            surf, base_n_panels=settings.n_panels, reference_semi_span=ref_semi,
            min_panels=getattr(settings, "min_panels", 8),
        )
    return int(settings.n_panels)


@dataclass
class _JointSpacing:
    """Spacing of the surfaces of an aircraft with the ends that meet (see :func:`_aircraft_spacings`).

    An end is a pair of the surface index and 0 for the root or 1 for the tip.
    """

    names: list[str]                                        # spacing name of each surface
    counts: list[int]                                       # strips of the defining half of each surface
    groups: list[list[tuple[int, int]]] = field(default_factory=list)    # ends that meet, per joint
    angles: list[list[float] | None] = field(default_factory=list)       # clustering angles at the root and the tip [rad]
    rates: dict = field(default_factory=dict)               # span length per unit span fraction at each end [m]
    fixed: dict = field(default_factory=dict)               # end strip fraction of a surface with an explicit spacing [-]


#: Clustering angles [rad] at the root and at the tip of the automatic spacings.
_CLUSTER_ANGLES = {"half-cosine": (0.0, 0.5 * np.pi), "cosine": (0.5 * np.pi, 0.5 * np.pi)}


def _joined_ends(surfaces: Sequence[LiftingSurface], paired: Sequence[bool]) -> list[tuple]:
    """Return the pairs of surface ends that can form a joint.

    Compare the leading-edge and trailing-edge points [m] of the root and
    tip sections of all surfaces, in both orders, and the lines of sections
    with different chords over their common part. The limit is the largest
    join tolerance, ``JOIN_TOL_CHORD_MAX_FRACTION`` times the shorter
    chord. The tip of a symmetric surface counts only when both halves
    meet another surface, because the two halves have the same strips.
    """
    mirror = np.array([1.0, -1.0, 1.0])
    points, owner = [], []
    for i, (surf, pair) in enumerate(zip(surfaces, paired)):
        geo = surface_edge_geometry(surf, np.array([sec.y_frac for sec in _sorted_sections(surf)]), pair)
        for end, k in enumerate((0, -1)):
            edge = np.array([geo["le"][k], geo["te"][k]])
            images = [edge * mirror if surf.mirror_y else edge]
            if surf.is_symmetric and end == 1:
                images.append(edge * mirror)
            points.extend(images)
            owner.extend([(i, end)] * len(images))
    p = np.array(points, dtype=float)
    chord = np.linalg.norm(p[:, 1] - p[:, 0], axis=1)
    gap = np.minimum(*(np.max(np.linalg.norm(p[:, None] - q[None], axis=-1), axis=-1) for q in (p, p[:, ::-1])))
    part, line_gap = common_part(p[:, None, 0], p[:, None, 1], p[None, :, 0], p[None, :, 1])
    gap = np.where(np.minimum(part, part.T) >= JOIN_MIN_COMMON, np.minimum(gap, np.maximum(line_gap, line_gap.T)), gap)
    index = np.array([i for i, _ in owner])
    meets = ((gap <= JOIN_TOL_CHORD_MAX_FRACTION * np.minimum(chord[:, None], chord))
             & (index[:, None] != index) & (np.minimum(chord[:, None], chord) > 1e-12))
    # Remove an end when one of its images has no partner. This can take the
    # partner of another end away, so repeat.
    while True:
        free = {end for end, row in zip(owner, meets) if not row.any()}
        drop = np.array([end in free for end in owner])
        if not np.any(meets[drop]):
            break
        meets[drop] = False
        meets[:, drop] = False
    return sorted({(owner[a], owner[b]) for a, b in zip(*np.nonzero(np.triu(meets)))})


def _length_rate(surf: LiftingSurface, end: int) -> float:
    """Return the length in the y-z plane per unit span fraction next to the root (0) or the tip (1) [m]."""
    secs = _sorted_sections(surf)
    a, b = (secs[0], secs[1]) if end == 0 else (secs[-2], secs[-1])
    _, y, z = surface_reference_line(surf, np.array([a.y_frac, b.y_frac]))
    return float(np.hypot(y[1] - y[0], z[1] - z[0]) / (b.y_frac - a.y_frac))


def _ends_join(surfaces: Sequence[LiftingSurface], paired: Sequence[bool], pair: tuple, step: dict) -> bool:
    """Apply the join rule of the lattice to two ends with strips of the span fractions *step* [-]."""
    slices = []
    for i, end in pair:
        surf = surfaces[i]
        eta = np.array([0.0, step[i, end]]) if end == 0 else np.array([1.0 - step[i, end], 1.0])
        geo = surface_edge_geometry(surf, eta, paired[i])
        side = np.array([1.0, -1.0 if surf.mirror_y else 1.0, 1.0])
        slices.append(SurfaceSlice(surf.name, i, False, slice(0, 1), geo["le"] * side, geo["te"] * side,
                                   geo["chord"], geo["twist"]))
    a, b = slices
    ends = (pair[0][1], pair[1][1])
    # A symmetric tip meets the other edge on the right or on the left side.
    mirrored = replace(a, edge_le=a.edge_le * [1.0, -1.0, 1.0], edge_te=a.edge_te * [1.0, -1.0, 1.0])
    return any(ends in _relate_surfaces(s, b)[2]["edges"] for s in (a, mirrored))


def _match_strips(state: _JointSpacing) -> None:
    """Set the clustering angles [rad] so that the strips at each joint have one width [m].

    At a joint an end needs no narrow strips. The target is the smallest
    width of the ends without clustering. An end with wider strips gets the
    angle that gives the target width. When a surface has a joint at both
    ends the two angles depend on each other, so repeat.
    """
    for i, end in state.rates:
        if state.angles[i] is not None:
            state.angles[i][end] = 0.0
    for _ in range(50):
        change = 0.0
        for group in state.groups:
            widths = [rate * (state.fixed[i, end] if state.angles[i] is None
                              else _end_strip_fraction(state.counts[i], 0.0, state.angles[i][1 - end]))
                      for (i, end), rate in ((key, state.rates[key]) for key in group)]
            for i, end in group:
                if state.angles[i] is None:
                    continue
                angle = _end_strip_angle(state.counts[i], min(widths) / state.rates[i, end], state.angles[i][1 - end])
                change = max(change, abs(angle - state.angles[i][end]))
                state.angles[i][end] = angle
        if change < 1e-12:
            break


def _aircraft_spacings(aircraft: Aircraft, settings: SolverSettings, collocation: str) -> _JointSpacing:
    """Return the spacing of each surface, with strips of one width where the ends of surfaces meet.

    The automatic spacing makes narrow strips at each tip. Where another
    surface starts at that tip there is no free edge: the narrow strips are
    not necessary, and next to the wide strips of the other surface they give
    wrong loads (:data:`JOINT_WIDTH_RATIO_MAX`). So a surface with the
    automatic spacing gets no narrow strips at such an end, and the ends at
    one joint get the same strip width (:func:`_match_strips`). M. Drela and
    H. Youngren (AVL User Primer) recommend a smooth change of the strip
    width. A surface with an explicit spacing keeps it, and the automatic
    surfaces take its width when it is the narrower one.

    The rule applies when the ends also join on the resulting mesh
    (:func:`_relate_surfaces`). All other surfaces keep the spacing of
    :func:`resolve_spacing`.
    """
    surfaces = aircraft.surfaces
    asked = [s.spacing if s.spacing is not None else settings.spacing for s in surfaces]
    names = [resolve_spacing(name, s, collocation) for name, s in zip(asked, surfaces)]
    auto = [(name or "auto").lower().replace("_", "-") == "auto" for name in asked]
    ref_semi = max((s.semi_span for s in surfaces), default=1.0)
    counts = [_surface_count(s, settings, ref_semi) for s in surfaces]
    plain = _JointSpacing(names, counts)
    if len(surfaces) < 2 or not any(auto):
        return plain
    paired = root_axis_pairs(aircraft)
    pairs = _joined_ends(surfaces, paired)
    while pairs:
        groups: list[set] = []
        for pair in pairs:
            hit = [g for g in groups if g & set(pair)]
            groups = [g for g in groups if g not in hit] + [set(pair).union(*hit)]
        state = _JointSpacing(list(names), counts, [sorted(g) for g in groups],
                              [list(_CLUSTER_ANGLES[name]) if a else None for name, a in zip(names, auto)],
                              {end: _length_rate(surfaces[end[0]], end[1]) for g in groups for end in g})
        for i, end in state.rates:
            if not auto[i]:
                edges, _ = get_spacing(names[i], counts[i])
                state.fixed[i, end] = float(edges[1] - edges[0] if end == 0 else edges[-1] - edges[-2])
        _match_strips(state)
        step = {(i, end): state.fixed[i, end] if state.angles[i] is None
                else _end_strip_fraction(counts[i], state.angles[i][end], state.angles[i][1 - end])
                for i, end in state.rates}
        kept = [pair for pair in pairs if _ends_join(surfaces, paired, pair, step)]
        if len(kept) == len(pairs):
            for i, angles in enumerate(state.angles):
                if angles is not None and tuple(angles) != _CLUSTER_ANGLES[names[i]]:
                    state.names[i] = _arc_name(-angles[0], angles[1])
            return state
        pairs = kept
    return plain


def _check_lattice_size(aircraft: Aircraft, settings: SolverSettings, n_chord: int) -> None:
    """Check the smallest effective work space before the mesh allocates any arrays.

    The count is the smallest that the geometry allows: the panels are folded
    by the symmetry plane when every surface is symmetric, and the smallest
    per-solver work space is used (see
    :func:`ventorum.utils.validation._check_dense_matrix_size`). So a
    symmetric case does not get a warning before its real work space passes
    the limit (owner rule: no false memory warning).
    """
    from ventorum.utils.validation import _check_dense_matrix_size

    ref_semi = max(s.semi_span for s in aircraft.surfaces)
    strips = sum((2 if s.is_symmetric else 1) * _surface_count(s, settings, ref_semi)
                 for s in aircraft.surfaces)
    _check_dense_matrix_size(strips * int(n_chord),
                             fold=all(s.is_symmetric for s in aircraft.surfaces))


def _surface_mesh_eta(
    surf: LiftingSurface,
    settings: SolverSettings,
    collocation: str,
    ref_semi: float,
    *,
    n_chord: int | None = None,
    spacing: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Spanwise strip edges and control-point stations of the defining half of a surface.

    This function applies the panel-count rule (the surface ``n_panels``, the
    settings ``n_panels`` or the proportional panel count) and the spacing
    rule of the solver. :func:`build_lattice` and
    :func:`ventorum.geometry.deformation.undeformed_nodes` both use it, so
    they always give the same stations.

    Parameters
    ----------
    surf : LiftingSurface
        The surface.
    settings : SolverSettings
        Spanwise panel count and spacing.
    collocation : {"vlm", "llt"}
        Control-point rule. The ``"auto"`` spacing depends on it.
    ref_semi : float
        Reference semi-span for proportional panel counts [m]: the largest
        semi-span of the aircraft surfaces.
    n_chord : int or None
        Actual chordwise count. Use the solver settings for a node query.
    spacing : str or None
        Spacing name of the surface in its aircraft (:func:`_aircraft_spacings`).
        None gives the spacing of the surface without other surfaces.

    Returns
    -------
    tuple of numpy.ndarray
        The edge stations ``eta_e`` (n_edges,) and the control-point
        stations ``eta_mid`` (n_edges - 1,), as fractions of the semi-span.
    """
    n_sp = _surface_count(surf, settings, ref_semi)
    if spacing is None:
        spacing = resolve_spacing(surf.spacing if surf.spacing is not None else settings.spacing, surf, collocation)
    if n_chord is None:
        n_chord = settings.n_chord
    return _surface_eta(surf, n_sp, spacing, smooth=collocation == "vlm" and n_chord != 1)


#: Hinge fractions [-] closer than this are one hinge on a shared strip.
_SAME_HINGE_TOL = 1e-9

#: Smallest distance between two hinge stations on one chord grid, as a
#: fraction of the base panel length at the stations [-]. A strip that
#: needs closer rows is refused. This is a code setting with no published
#: source.
HINGE_MIN_SPACING_FRACTION = 0.25

#: Smallest fitted panel length, as a fraction of its base length [-],
#: without a mesh warning. This is a code setting with no published source.
FITTED_PANEL_MIN_FRACTION = 0.25

#: Largest length ratio of one panel row on two adjacent strips [-] without
#: a mesh warning. This is a code setting with no published source.
FITTED_SPAN_RATIO_MAX = 4.0

#: Largest fitted panel length, as a fraction of the longest base panel
#: [-], without a warning in ground effect. The ground clearance rule sets
#: the chordwise count from the base grid. This is a code setting with no
#: published source.
FITTED_GROUND_PANEL_MAX = 1.25

#: Tolerance [-] in span fraction of the control strip selection of
#: :func:`_collapsed_control_gap_notes`.
_CONTROL_GAP_TOL = 1e-9

#: Largest surface panel count [-] that the control-gap advice searches.
_CONTROL_GAP_MAX_PANELS = 1024


def _collapsed_control_gap_notes(
    surf: LiftingSurface,
    eta_e: np.ndarray,
    eta_mid: np.ndarray,
    spacing: str,
    smooth: bool = False,
) -> list[str]:
    """Report separate control edges that share one mesh edge.

    Span fractions ``eta_e`` and ``eta_mid`` are dimensionless. The gap in
    metres uses the surface semi-span. The recommendation is a surface
    panel count, so it also applies to proportional aircraft meshes.
    """
    controls = sorted(surf.controls, key=lambda control: control.eta_start)
    notes: list[str] = []

    def strips(control: ControlSurface, mids: np.ndarray) -> np.ndarray:
        return np.flatnonzero((mids >= control.eta_start - _CONTROL_GAP_TOL) & (mids <= control.eta_end + _CONTROL_GAP_TOL))

    for index, inner in enumerate(controls):
        for outer in controls[index + 1:]:
            lo, hi = float(inner.eta_end), float(outer.eta_start)
            # The strip selection below accepts 1e-9 on each side, so a
            # smaller gap is a touching pair (no strip edge can fall in it).
            if hi - lo <= 2.0 * _CONTROL_GAP_TOL:
                continue
            inner_strips, outer_strips = strips(inner, eta_mid), strips(outer, eta_mid)
            if not inner_strips.size or not outer_strips.size:
                continue  # The existing empty-control check reports this case.
            if inner_strips[-1] + 1 != outer_strips[0]:
                continue
            found = None
            shown = "auto" if _arc_angles(spacing) else spacing
            for count in range(len(eta_mid) + 1, _CONTROL_GAP_MAX_PANELS + 1):
                edges, mids = _surface_eta(surf, count, spacing, smooth=smooth)
                inner_new, outer_new = strips(inner, mids), strips(outer, mids)
                if (inner_new.size and outer_new.size and inner_new[-1] + 1 < outer_new[0]
                        and np.any((edges > lo) & (edges < hi))):
                    found = count
                    break
            advice = (
                f"Set this surface's n_panels = {found} ({shown} spacing) to keep a strip edge "
                "between the controls and resolve the gap."
                if found is not None else
                f"No n_panels up to {_CONTROL_GAP_MAX_PANELS} ({shown} spacing) resolves the gap: "
                "make the controls touch, or make the gap wider."
            )
            notes.append(
                f"[{surf.name}] control gap between {inner.name!r} and {outer.name!r} "
                f"(eta gap = {hi - lo:.6g}, span gap = {(hi - lo) * surf.semi_span:.6g} m) "
                f"closes on the mesh: both edges snap to eta = {eta_e[outer_strips[0]]:.6g}. "
                + advice
            )
    return notes


#: Strips on each side of a control edge whose steps the saw-tooth rule of the
#: trust score does not count [-] (see :func:`control_edge_steps`).
CONTROL_EDGE_STRIPS = 2


def _control_signature(c: ControlSurface | None, side: float) -> tuple[str, float, float] | None:
    """Return the name, the hinge fraction [-] and the signed deflection [rad] of the control of one strip.

    Parameters
    ----------
    c : ControlSurface or None
        The control of the strip.
    side : float
        +1 on a strip of the defining (right) half, -1 on a mirrored strip
        (the left half of a symmetric surface or a ``mirror_y`` surface).
        On a mirrored strip an antisymmetric control has the opposite
        deflection.

    Returns
    -------
    tuple or None
        ``(name, hinge_x_c, deflection)``, also for a zero deflection, or
        None when the strip has no control.
    """
    if c is None:
        return None
    delta = float(c.deflection)
    if side < 0.0 and not c.symmetric:
        delta = -delta
    # 0.0 and -0.0 compare equal, so a zero deflection is the same on both halves.
    return str(c.name), float(c.hinge_x_c), delta


def control_edge_steps(signatures: Sequence[tuple[str, float, float] | None], surface_strips: Sequence[slice],
                       met: Sequence[tuple[int, int, int, int]] = ()) -> np.ndarray | None:
    """Return the steps of the spanwise circulation near the side edges of the controls.

    A control edge is a strip edge inside one surface where the two strips
    have different control signatures: a control starts or ends there, or
    two controls with different names, hinges or deflections meet, also at
    a zero deflection (also at the root of a symmetric surface with a
    deflected antisymmetric control). A control at zero deflection still
    changes the lattice at its span edges (the hinge nodes and the legs of
    the control strips). A jump of the deflection gives a jump of the
    spanwise slope of the load with a logarithmic shape. When the mesh
    resolves the edge, these features can give up to three consecutive
    sign changes of the strip-to-strip step. The saw-tooth rule of the
    trust score therefore does not count these steps.

    Parameters
    ----------
    signatures : sequence of tuple or None
        For each strip of the lattice, the name, the hinge fraction [-] and
        the signed deflection [rad] of its control, or None for no control.
    surface_strips : sequence of slice
        The strips of each surface.
    met : sequence of tuple
        ``(strip, side, other strip, other side)`` of the end edges of two
        surfaces that meet, side 0 left and 1 right. The join of a control
        continues across such an edge, so it can be a control edge too.

    Returns
    -------
    numpy.ndarray or None
        Shape (n_strips,) bool. Entry ``s`` is True when the step from
        strip ``s`` to strip ``s + 1`` of the same surface has both strips
        within :data:`CONTROL_EDGE_STRIPS` strips of a control edge. None
        when there is no control edge.
    """
    n_near = CONTROL_EDGE_STRIPS
    n = len(signatures)
    near = np.zeros(n, dtype=bool)
    found = False
    for sl in surface_strips:
        for e in range(sl.start + 1, sl.stop):
            if signatures[e - 1] != signatures[e]:
                found = True
                near[max(sl.start, e - n_near):min(sl.stop, e + n_near)] = True
    for s, side, q, _ in met:
        if signatures[s] != signatures[q]:
            found = True
            sl = next(sl for sl in surface_strips if sl.start <= s < sl.stop)
            first, last = (s - n_near + 1, s + 1) if side else (s, s + n_near)
            near[max(sl.start, first):min(sl.stop, last)] = True
    if not found:
        return None
    step = np.zeros(n, dtype=bool)
    for sl in surface_strips:
        if sl.stop - sl.start >= 2:
            step[sl.start:sl.stop - 1] = near[sl.start:sl.stop - 1] & near[sl.start + 1:sl.stop]
    return step


def _chordwise_fractions(n_chord: int, chord_spacing: str) -> np.ndarray:
    if chord_spacing in ("cosine", "full-cosine"):
        return 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_chord + 1)))
    return np.linspace(0.0, 1.0, n_chord + 1)


def _distinct_hinges(hinges: Sequence[float]) -> list[float]:
    """Return sorted hinge fractions [-]. Treat round-off as one station."""
    stations = []
    for h in sorted(hinges):
        if not stations or h - stations[-1] > _SAME_HINGE_TOL:
            stations.append(h)
    return stations


def _fit_hinges(
    xi: np.ndarray, hinges: Sequence[float], chord_spacing: str, *, clean_edge: bool = False,
) -> np.ndarray:
    """Map the base grid [-] between successive fixed chord fractions [-].

    Assign the closest matches first. Reserve one panel for each
    interval still to fit. Linear scaling keeps all panel length ratios
    within an interval, including the cosine end clustering.
    """
    n = len(xi) - 1
    if clean_edge and len(hinges) == 1:
        # Retain the other rows where the flap meets an unfitted strip.
        # This changes only two bound points on their common leg chain.
        grid = xi.copy()
        grid[1 + np.argmin(abs(xi[1:-1] - hinges[0]))] = hinges[0]
        return grid
    target = np.array([0.0, *hinges, 1.0])
    indices = [0] * len(target)
    indices[-1] = n
    fixed = [0, len(target) - 1]
    for j in sorted(range(1, len(target) - 1), key=lambda k: np.min(abs(xi[1:-1] - target[k]))):
        slot = bisect.bisect_left(fixed, j)
        left, right = fixed[slot - 1], fixed[slot]
        first = indices[left] + (j - left)
        stop = indices[right] - (right - j) + 1
        indices[j] = first + int(np.argmin(abs(xi[first:stop] - target[j])))
        if (len(hinges) == 1 and chord_spacing in ("cosine", "full-cosine")
                and xi[indices[j]] - target[j] > _SAME_HINGE_TOL and indices[j] > first):
            # Keep the panel that straddles the hinge on the flap.
            # The cosine grid has its widest panels near mid-chord.
            indices[j] -= 1
        fixed.insert(slot, j)
    anchors = xi[indices]
    if np.array_equal(anchors, target):
        return xi
    # If only the last bits differ, keep the other nodes bit for bit.
    grid = xi.copy() if np.max(abs(anchors - target)) <= _SAME_HINGE_TOL else np.interp(xi, anchors, target)
    grid[indices] = target
    return grid


def _blend_last_row(
    grids: list[np.ndarray], start: int, required: list[list[float]], eta: np.ndarray, xi: np.ndarray,
) -> None:
    """Restore the trailing panel length away from a one-panel flap.

    Its length sets the ring closure offset. Keep the common grid on
    both sides of the seal. On the other strips, return the last free
    row to the base grid with zero end slopes in the span direction.
    """
    grid = grids[start]
    if xi[-2] - grid[-3] <= _SAME_HINGE_TOL or grid[-2] == xi[-2]:
        return
    free = [max(row) < grid[-2] - _SAME_HINGE_TOL for row in required]
    bounds = np.flatnonzero(np.diff(np.r_[False, free, False]))
    for i, j in bounds.reshape(-1, 2):
        centres = 0.5 * (eta[i:j] + eta[i + 1:j + 1])
        distance = centres - centres[0] if i > 0 else centres[-1] - centres
        if i > 0 and j < len(free):
            distance = np.minimum(distance, centres[-1] - centres)
        span = np.max(distance)
        if span <= 0.0:
            continue
        t = distance / span
        for k, weight in enumerate(t**2 * (3.0 - 2.0 * t), start + i):
            row = grid.copy()
            row[-2] = grid[-2] + weight * (xi[-2] - grid[-2])
            grids[k] = row


def _base_panel(xi: np.ndarray, x: float) -> float:
    """Return the length [-] of the base panel that contains the chord fraction *x* [-]."""
    k = int(np.clip(np.searchsorted(xi, x, side="right") - 1, 0, len(xi) - 2))
    return float(xi[k + 1] - xi[k])


def _close_stations(xi: np.ndarray, a: float, b: float) -> bool:
    """Return True when two chord fractions [-] are too close for two rows."""
    return abs(b - a) < HINGE_MIN_SPACING_FRACTION * _base_panel(xi, min(a, b))


def _hinge_requirements(
    controls: Sequence[ControlSurface],
    lines: list[_MeanLine | None],
    sections: list[WingSection],
    node_eta: np.ndarray,
    flap_hinges: list[float | None],
) -> list[list[float]]:
    """Return the hinge fractions [-] that each strip must have as a row."""
    lo = np.minimum(abs(node_eta[:-1]), abs(node_eta[1:]))
    hi = np.maximum(abs(node_eta[:-1]), abs(node_eta[1:]))
    required = [[] if h is None else [h] for h in flap_hinges]
    for c in controls:
        # A control can cover only part of a strip at a section break.
        overlap = np.minimum(hi, c.eta_end) - np.maximum(lo, c.eta_start)
        for k in np.flatnonzero(overlap > 1e-12):
            required[k].append(float(c.hinge_x_c))
    for j, line in enumerate(lines):
        if line is None or line.hinge_x_c is None:
            continue
        a = sections[max(j - 1, 0)].y_frac
        b = sections[min(j + 1, len(lines) - 1)].y_frac
        for k in np.flatnonzero((hi > a) & (lo < b)):
            required[k].append(line.hinge_x_c)
    return required


def _hinge_groups(xi: np.ndarray, required: list[list[float]], clean: bool) -> list[tuple[int, int, bool, bool]]:
    """Return the connected sets of strips with hinges.

    Each item is ``(start, end, common, clean_edge)``. A set uses one
    common grid only when it does not meet a strip with another grid, or
    when it has one hinge. Otherwise each strip fits its own hinges, so
    that its legs can share nodes with the legs of its neighbours.
    """
    n = len(xi) - 1
    count = len(required)
    active = np.array([bool(row) for row in required])
    out = []
    for start, end in np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2):
        hinges = _distinct_hinges([h for row in required[start:end] for h in row])
        clean_edge = clean or start > 0 or end < count
        common = len(hinges) < n and not (clean_edge and len(hinges) > 1)
        if common and _close_pair(xi, hinges) is not None:
            # Two strips of the set need rows that are too close. Fit each
            # strip on its own. A strip that needs both rows is refused.
            common = False
        out.append((int(start), int(end), common, clean_edge))
    return out


#: Largest chordwise count [-] that the advice for two close hinges searches.
_CLOSE_HINGE_MAX_CHORD = 10000


def _close_pair(xi: np.ndarray, stations: Sequence[float]) -> tuple[float, float] | None:
    """Return the first two hinge stations [-] that are too close for two rows, or None."""
    s = _distinct_hinges(stations)
    for a, b in zip(s[:-1], s[1:]):
        if _close_stations(xi, a, b):
            return a, b
    return None


def _resolving_count(stations: Sequence[float], n_chord: int, chord_spacing: str) -> int | None:
    """Return the smallest chordwise count above *n_chord* that gives each station its own row."""
    s = _distinct_hinges(stations)
    for m in range(n_chord + 1, _CLOSE_HINGE_MAX_CHORD + 1):
        if len(s) < m and _close_pair(_chordwise_fractions(m, chord_spacing), s) is None:
            return m
    return None


def _far_seals(xi: np.ndarray, seals: Sequence[float], hinges: Sequence[float]) -> list[float]:
    """Return the seal hinge fractions [-] that are not too close to a hinge row."""
    return [e for e in seals if not any(_close_stations(xi, e, h) for h in hinges)]


def _grid_notes(name: str, xi: np.ndarray, grids: list[np.ndarray]) -> list[str]:
    """Return mesh warnings for short fitted panels and spanwise length jumps."""
    if len(xi) < 3 or not grids:
        return []
    d = np.diff(np.asarray(grids), axis=1)
    notes = []
    shortest = float(np.min(d / np.diff(xi)))
    if shortest < FITTED_PANEL_MIN_FRACTION:
        notes.append(f"[{name}] A fitted chord panel has {shortest:.3g} times its base length "
                     f"(n_chord = {len(xi) - 1}). A hinge is near a base panel edge, the leading edge "
                     "or the trailing edge. Check the result with another n_chord.")
    if len(d) > 1:
        ratio = float(np.max(np.maximum(d[1:] / d[:-1], d[:-1] / d[1:])))
        if ratio > FITTED_SPAN_RATIO_MAX:
            notes.append(f"[{name}] One chord panel row changes its length by a factor of {ratio:.3g} "
                         f"between adjacent strips (n_chord = {len(xi) - 1}). Check the result with "
                         "another n_chord.")
    return notes


def _hinge_grids(
    xi: np.ndarray,
    surf: LiftingSurface,
    controls: Sequence[ControlSurface],
    lines: list[_MeanLine | None],
    node_eta: np.ndarray,
    flap_hinges: list[float | None],
    edge_hinge: np.ndarray,
    mesh_warnings: list[str],
    chord_spacing: str,
    joined_end: bool = False,
) -> list[np.ndarray]:
    """Fit the chord grids of the strips of one surface.

    Keep a common grid through each connected set of flap strips that
    does not meet a strip with another grid. The section interpolation
    at fixed x/c blends two mean lines. Keep the stored hinge of each
    contributing line, also at zero deflection. Where a set meets a clean
    strip or the end of a joined surface, move one node per hinge, so that
    the legs of both strips can share nodes.

    *edge_hinge* holds the hinge fraction [-] at the two edges of each
    strip without the rules of a joint (see
    :meth:`~ventorum.geometry.controls.ControlJoinField.seal_ends`). A row
    for the hinge of another surface would go through the whole connected
    control. It moves the rows at the other end of the control, and the legs
    there do not coincide with those of the strip next to the control.
    """
    n = len(xi) - 1
    count = len(flap_hinges)
    grids = [xi] * count
    shaped = any(line is not None and line.hinge_x_c is not None for line in lines)
    if n < 2 or (not shaped and all(h is None for h in flap_hinges)):
        return grids

    # The joins can cover all the clean strips on a coarse span mesh.
    # Use the same local fit when span refinement exposes those strips.
    part_span = not shaped and sum(c.eta_end - c.eta_start for c in controls) < 1.0 - 1e-12
    lo = np.minimum(abs(node_eta[:-1]), abs(node_eta[1:]))
    hi = np.maximum(abs(node_eta[:-1]), abs(node_eta[1:]))
    required = _hinge_requirements(controls, lines, _sorted_sections(surf), node_eta, flap_hinges)
    for start, end, common, clean_edge in _hinge_groups(xi, required, part_span or joined_end):
        hinges = _distinct_hinges([h for row in required[start:end] for h in row])
        edges = edge_hinge[start:end]
        if common:
            # Preserve an aligned grid. The seal still turns each edge about
            # its own fixed hinge. On a new grid include the seal stations.
            aligned = all(np.min(abs(xi - h)) <= _SAME_HINGE_TOL for h in hinges)
            with_seal = _distinct_hinges([*hinges, *_far_seals(xi, edges[np.isfinite(edges)], hinges)])
            fit_seal = not aligned and len(hinges) < len(with_seal) < n
            if fit_seal:
                hinges = with_seal
            elif not aligned and len(with_seal) >= n:
                msg = (f"[{surf.name}] The common chord grid cannot fit the transition hinge. "
                       f"The seal keeps its edge rotation. Use n_chord = {len(with_seal) + 1} or more.")
                mesh_warnings.append(msg)
                warnings.warn(msg, RuntimeWarning, stacklevel=3)
            grid = _fit_hinges(xi, hinges, chord_spacing, clean_edge=clean_edge)
            grids[start:end] = [grid] * (end - start)
            if fit_seal and grid[-2] == hinges[-1]:
                _blend_last_row(grids, start, required[start:end], node_eta[start:end + 1], xi)
            continue

        # A coarse grid can fit the local hinges even when it cannot
        # carry all the stations of the connected set through every strip.
        for k in range(start, end):
            local = _distinct_hinges(required[k])
            if len(local) >= n:
                names = ", ".join(repr(c.name) for c in controls
                                  if c.eta_end > lo[k] and c.eta_start < hi[k])
                count_ = _resolving_count(local, n, chord_spacing)
                raise InputError(
                    f"[{surf.name}] Strip {k} with n_chord = {n} needs {len(local)} interior "
                    f"hinge nodes for {names or 'the section shapes'}. Use n_chord = {count_ or len(local) + 1} "
                    "or more to give each hinge its own node.")
            pair = _close_pair(xi, local)
            if pair is not None:
                labels = []
                for h in pair:
                    names = [repr(c.name) for c in controls
                             if float(c.hinge_x_c) == h and c.eta_end > lo[k] and c.eta_start < hi[k]]
                    labels.append(f"x/c = {h:.6g} ({', '.join(names) or 'the section hinge'})")
                count_ = _resolving_count(local, n, chord_spacing)
                advice = (f"Use n_chord = {count_} or more ({chord_spacing} spacing) to give each hinge its own row, "
                          "or move the hinges apart." if count_ is not None else
                          f"No n_chord up to {_CLOSE_HINGE_MAX_CHORD} ({chord_spacing} spacing) gives each hinge "
                          "its own row: give both the same hinge, or move the hinges apart.")
                raise InputError(
                    f"[{surf.name}] Strip {k} needs hinge rows at {labels[0]} and {labels[1]}. They are "
                    f"closer than {HINGE_MIN_SPACING_FRACTION:g} times the local chord panel with n_chord = {n}. "
                    + advice)
            if clean_edge and len(local) == 1:
                # Move one node, so that the legs of the neighbours share nodes.
                grids[k] = _fit_hinges(xi, local, chord_spacing, clean_edge=True)
                continue
            seals = _far_seals(xi, edge_hinge[k, np.isfinite(edge_hinge[k])], local)
            both = _distinct_hinges([*local, *seals])
            if len(both) < n:
                local = both
            elif len(both) > len(local):
                msg = (f"[{surf.name}] Strip {k} cannot fit the transition hinge on the chord grid. "
                       f"The seal keeps its edge rotation. Use n_chord = {len(both) + 1} or more.")
                mesh_warnings.append(msg)
                warnings.warn(msg, RuntimeWarning, stacklevel=3)
            grids[k] = _fit_hinges(xi, local, chord_spacing)
    for msg in _grid_notes(surf.name, xi, grids):
        mesh_warnings.append(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=3)
    return grids


def fitted_panel_growth(lattice: VortexLattice, chord_spacing: str) -> float:
    """Return the longest fitted chord panel over the longest base panel [-].

    Parameters
    ----------
    lattice : VortexLattice
        A lattice from :func:`build_lattice`.
    chord_spacing : str
        Chordwise spacing of the base grid.

    Returns
    -------
    float
        1 for a lattice without fitted rows.
    """
    cache = lattice.geom_cache
    xi = (cache.get("flap_field") or {}).get("strip_xi", cache.get("strip_xi"))
    if xi is None or lattice.n_chord < 2:
        return 1.0
    base = _chordwise_fractions(int(lattice.n_chord), chord_spacing)
    return float(np.max(np.diff(xi, axis=1)) / np.max(np.diff(base)))


def _joined_surface_ends(surfaces: Sequence[LiftingSurface]) -> list[bool]:
    """Return True for each surface that has a joint with another surface.

    A joint is an end section of one surface on a section of the other.
    Compare the leading-edge and trailing-edge points [m] within 1 % of
    the end chord. Both surfaces get True. The hinge fit treats their
    flap sets as sets that meet a strip with another grid.
    """
    stations = []
    for surf in surfaces:
        fr = np.array([sec.y_frac for sec in _sorted_sections(surf)])
        geo = surface_edge_geometry(surf, fr)
        le, te = np.asarray(geo["le"], dtype=float), np.asarray(geo["te"], dtype=float)
        mirror = np.array([1.0, -1.0, 1.0])
        if surf.is_symmetric:
            pts = [(le, te), (le * mirror, te * mirror)]
            ends = [(le[-1], te[-1]), (le[-1] * mirror, te[-1] * mirror)]
        elif getattr(surf, "mirror_y", False):
            pts = [(le * mirror, te * mirror)]
            ends = [(le[0] * mirror, te[0] * mirror), (le[-1] * mirror, te[-1] * mirror)]
        else:
            pts = [(le, te)]
            ends = [(le[0], te[0]), (le[-1], te[-1])]
        stations.append((pts, ends))
    out = [False] * len(surfaces)
    for i, (_, ends) in enumerate(stations):
        for a, b in ends:
            tol = 0.01 * float(np.linalg.norm(b - a))
            for j, (pts, _) in enumerate(stations):
                if j == i:
                    continue
                for le, te in pts:
                    same = (np.linalg.norm(le - a, axis=1) <= tol) & (np.linalg.norm(te - b, axis=1) <= tol)
                    swap = (np.linalg.norm(le - b, axis=1) <= tol) & (np.linalg.norm(te - a, axis=1) <= tol)
                    if np.any(same | swap):
                        # The other surface can meet this end at an inner section.
                        out[i] = out[j] = True
    return out


#: Tolerance [-] of two chord fractions of leg nodes at one strip edge that
#: are the same node.
_COMMON_NODE_TOL = 1e-12


def _common_edge_plan(xb_own: np.ndarray, xb_other: np.ndarray) -> list[tuple[str, int]] | None:
    """Return the leg node of each panel on one side of an edge with a common node set.

    The two strips at a strip edge must have legs that coincide there. When
    their chordwise nodes differ (a hinge that moves a node on one side),
    their bound points on the edge are at different chord fractions. The
    legs of both strips then use one common node set: the union of the
    bound points of the two strips on the edge, on the mean surface. The
    leg of a panel runs from its bound point to the next bound point of its
    strip (on the last panel, to the trailing edge), with one node between
    them (see :func:`_leg_nodes`). That node is the bound point of the other
    strip between the two, if there is one. Where the two strips have the
    same two bound points, it is their common mean-surface node. Otherwise
    no node of the union is between them, and the leg is straight there.

    Parameters
    ----------
    xb_own : numpy.ndarray
        Chord fractions [-] of the bound points of the strip on this side,
        shape (n_chord,), in increasing order.
    xb_other : numpy.ndarray
        Chord fractions [-] of the bound points of the strip on the other
        side of the edge, shape (n_chord,), in increasing order.

    Returns
    -------
    list of tuple or None
        For each panel of this side: ``("mid", -1)`` to keep the
        mean-surface node, ``("other", j)`` for the bound point of panel
        ``j`` of the other strip, or ``("end", -1)`` for a straight leg (the
        node is the end of the segment: the next bound point, or the
        trailing edge on the last panel). None when the leg of a panel has
        two or more bound points of the other strip between its ends: one
        node per segment cannot hold the common node set.
    """
    tol = _COMMON_NODE_TOL
    n = xb_own.shape[0]
    plan: list[tuple[str, int]] = []
    for k in range(n):
        lo = float(xb_own[k])
        hi = float(xb_own[k + 1]) if k + 1 < n else 1.0
        inside = np.flatnonzero((xb_other > lo + tol) & (xb_other < hi - tol))
        if inside.size > 1:
            return None
        if inside.size == 1:
            plan.append(("other", int(inside[0])))
            continue
        same_lo = np.flatnonzero(np.abs(xb_other - lo) <= tol)
        if same_lo.size == 1:
            j = int(same_lo[0])
            last = k + 1 == n and j + 1 == n
            if last or (k + 1 < n and j + 1 < n and abs(float(xb_other[j + 1]) - hi) <= tol):
                plan.append(("mid", -1))
                continue
        plan.append(("end", -1))
    return plan


def _section_shape(spec: Any):
    """Read a section shape in chord units and report input errors consistently."""
    from ventorum.airfoil import airfoil

    try:
        if isinstance(spec, Path) or (isinstance(spec, str) and Path(spec).suffix):
            from ventorum.geometry.lattice_cache import _file_shape

            return _file_shape(Path(spec).resolve())
        return airfoil(spec)
    except (TypeError, ValueError, OSError) as exc:
        raise InputError(f"Invalid section shape: {exc}") from exc


def _validated_shape(spec: Any):
    """Check the outline before the mean line uses the two surfaces."""
    shape = _section_shape(spec)
    try:
        shape.validate()
    except ValueError as exc:
        raise InputError(f"Invalid section shape: {exc}") from exc
    # A single surface can form a simple polygon when closed. It still
    # lacks one side of the leading edge in the original point list.
    if shape.leading_edge_index in (0, shape.n_points - 1):
        raise InputError("A section shape needs an interior leading edge and both surfaces in Selig order.")
    return shape


#: Minimum separation of mean-line stations [reference chord units].
_MEAN_LINE_TOL = 1e-6


def _flap_station(upper: np.ndarray, lower: np.ndarray, z_ref: float | None) -> float | None:
    """Locate the fixed hinge station [chord units] of a deflected outline.

    The plain flap (Glauert, 1927) leaves a concave corner on the
    compressed side. The cut can put this corner ahead of the hinge.
    The stretched side keeps the fixed hinge station at the start of
    the filler arc. The drop from the clean trailing-edge height
    `z_ref` [chord units] identifies the compressed side. See
    `ventorum.airfoil.flap`.
    """
    from ventorum.airfoil.flap import _turn_after_removal

    x_te, z_te = 0.5 * (upper[-1] + lower[-1])
    drop = (0.0 if z_ref is None else z_ref) - z_te
    if abs(drop) <= _MEAN_LINE_TOL:
        return None
    fixed, cut = (upper, lower) if drop > 0.0 else (lower, upper)
    dx, dz = np.diff(cut, axis=0).T
    turn = -np.sign(drop) * np.diff(np.unwrap(np.arctan2(dz, dx)))
    if not turn.size or np.max(turn) <= CAMBER_FOLD_TOL_RAD:
        return None
    i = 1 + int(np.argmax(turn))
    # Without a reference, a flap must bend more than the inclination
    # of the whole chord. A small turn in the clean camber can remain
    # where the curvature changes.
    if z_ref is None and turn[i - 1] <= np.arctan2(abs(drop), x_te):
        return None
    # At an isolated corner, omitting the point reduces the local turn.
    # On a smooth arc the longer segment increases it. A fine grid can
    # spread the corner over two nodes.
    if _turn_after_removal(cut, i) >= turn[i - 1] and not _two_node_corner(cut, turn, i):
        return None
    corner = cut[i, 0]
    x = fixed[1:-1, 0]
    inside = (x > 0.0) & (x < min(upper[-1, 0], lower[-1, 0]))
    candidates = x[inside & (x >= corner - _MEAN_LINE_TOL)]
    return float(candidates[0]) if candidates.size else None


#: Chord-line inclination [rad] above which a section without a reference
#: geometry counts as deflected for the missing-hinge warning. Clean NACA
#: sections reach about 0.5 deg.
_UNREFERENCED_DROP_RAD = np.radians(1.0)

#: Largest distance [chord units] from a stored hinge station to the hinge
#: node of the stretched side. The node is the exact hinge point; the
#: stored station is its projection on the chord line.
_STORED_HINGE_SNAP = 5e-4


def _stored_flap_station(upper: np.ndarray, lower: np.ndarray, z_ref: float | None, station: float) -> float:
    """Return the hinge node station [chord units] next to a stored hinge station.

    The stretched side (the side of the filler arc) keeps a node at the
    hinge point (see `ventorum.airfoil.flap`). Use the station of that
    node when it is near the stored station. Else use the stored station.
    """
    z_te = 0.5 * (upper[-1, 1] + lower[-1, 1])
    fixed = upper if (0.0 if z_ref is None else z_ref) - z_te > 0.0 else lower
    x = fixed[1:-1, 0]
    if x.size:
        k = int(np.argmin(np.abs(x - station)))
        if abs(x[k] - station) <= _STORED_HINGE_SNAP:
            return float(x[k])
    return float(station)


#: Largest ratio [-] of the turn after the removal of two nodes to the sum
#: of their turns at a corner spread over these nodes. A smooth arc of
#: constant curvature and equal panels gives 1.
_TWO_NODE_CORNER_RATIO = 0.95


def _two_node_corner(cut: np.ndarray, turn: np.ndarray, i: int) -> bool:
    """Return True if node i and one neighbour form one corner of the outline.

    The turns [rad] of both nodes must be positive. Omit both nodes. At a
    corner the turn at the remaining neighbours is clearly less than the
    sum of the two turns. On a smooth arc it is about equal to the sum.
    """
    from ventorum.airfoil.flap import _turn

    last = cut.shape[0] - 1
    for a in (i - 1, i):
        if a < 2 or a + 3 > last or min(turn[a - 1], turn[a]) <= 0.0:
            continue
        after = max(abs(_turn(cut[a - 2], cut[a - 1], cut[a + 2])),
                    abs(_turn(cut[a - 1], cut[a + 2], cut[a + 3])))
        if after < _TWO_NODE_CORNER_RATIO * (turn[a - 1] + turn[a]):
            return True
    return False


def _surface_stations(x: np.ndarray, end: float, hinge: float | None) -> np.ndarray:
    """Return the outline stations [chord units] for the mean-line grid."""
    if not 0.0 < end < 1.0:
        return x
    # Without a known hinge keep all samples before the short end.
    start = hinge if hinge is not None else x[np.searchsorted(x, end) - 1]
    station = x.copy()
    aft = x > start
    station[aft] = start + (x[aft] - start) * ((end - start) / (1.0 - start))
    station[-1] = end
    return station


class _MeanLine:
    """Smooth section mean line in reference chord units.

    Katz and Plotkin (2001) place the lumped vortices on this line.
    Keep the section angle, including the flap angle about the clean
    chord (Glauert, 1927). Use one cubic spline for heights and slopes.
    """

    def __init__(self, spec: Any):
        from scipy.interpolate import CubicSpline, make_interp_spline

        shape = _validated_shape(spec).to_unit_chord()
        self.hinge_x_c = shape.reference.hinge_x_c if shape.reference is not None else None
        upper, lower = shape._split_surfaces()
        xu, xl = upper[:, 0], lower[:, 0]

        # Keep a common input grid. Otherwise sample each side at the same
        # cosine fractions. The union can give a pair of close nose knots.
        tol = _MEAN_LINE_TOL
        common = xu.shape == xl.shape and np.all(np.abs(xu - xl) <= tol)
        x = np.sort(0.5 * (xu + xl)) if common else _chordwise_fractions(shape.n_points // 2, "cosine")
        hinge = None
        #: True if the trailing edge drops but no flap hinge is known.
        self.hinge_missing = False
        end = min(xu[-1], xl[-1])
        if 0.0 < end < 1.0:
            ref = shape.reference
            z_ref = ref.trailing_edge[1] if ref is not None else None
            # A stored hinge (AirfoilShape.with_flap) comes before the corner search.
            stored = ref.hinge_station() if ref is not None else None
            if stored is not None:
                hinge = _stored_flap_station(upper, lower, z_ref, stored)
            else:
                hinge = _flap_station(upper, lower, z_ref)
            if hinge is None and ref is None and max(xu[-1], xl[-1]) < 1.0:
                # A tilted section without a flap keeps its projected
                # chord map from the leading edge.
                hinge = 0.0
            x_te, z_te = 0.5 * (upper[-1] + lower[-1])
            # With a reference the drop is a flap deflection. Without one a
            # clean cambered section can have a trailing-edge height of
            # about 0.5 deg from its farthest-point leading edge.
            drop = abs((0.0 if z_ref is None else z_ref) - z_te)
            limit = tol if ref is not None else x_te * np.tan(_UNREFERENCED_DROP_RAD)
            self.hinge_missing = hinge is None and drop > limit
            if common and x[-1] < 1.0:
                # The last input station becomes the last panel edge.
                if hinge is not None:
                    aft = x > hinge
                    x[aft] = hinge + (x[aft] - hinge) * ((1.0 - hinge) / (x[-1] - hinge))
                x[-1] = 1.0
        x = x[(x > tol) & (x < 1.0 - tol)]
        self.x = np.r_[0.0, x[np.diff(x, prepend=0.0) > tol], 1.0]

        zu = shape._surface_y(upper, _surface_stations(self.x, xu[-1], hinge))
        zl = shape._surface_y(lower, _surface_stations(self.x, xl[-1], hinge))
        self.z = 0.5 * (zu + zl)
        self.slope = np.diff(self.z) / np.diff(self.x)  # Secants for section diagnostics.
        if common or self.x.size < 5:
            self._spline = CubicSpline(self.x, self.z)
        else:
            # Give the first interval its own cubic. Apply the usual
            # not-a-knot condition one station later so the steep nose
            # secant cannot change the slope on the rest of the chord.
            knots = np.r_[np.zeros(4), self.x[1], self.x[3:-2], np.ones(4)]
            self._spline = make_interp_spline(self.x, self.z, t=knots)

    def at(self, xi: np.ndarray, *, derivative: bool = False) -> np.ndarray:
        """Return height [chord units] or slope [-] at chord fractions *xi*."""
        if derivative:
            return np.where((xi < 0.0) | (xi > 1.0), 0.0, self._spline(xi, 1))
        return self._spline(np.clip(xi, 0.0, 1.0))

    def alpha_l0(self) -> float:
        """Return the thin-airfoil zero-lift angle [rad].

        Integrate the slope on each spline interval by Gauss-Legendre
        quadrature with x = (1 - cos(theta))/2 (Katz and Plotkin, 2001,
        thin-airfoil Fourier coefficients).
        """
        theta = np.arccos(1.0 - 2.0 * self.x)
        half = 0.5 * np.diff(theta)[:, None]
        nodes, weights = _MEAN_LINE_QUADRATURE
        twice_x = 1.0 - np.cos(theta[:-1, None] + half * (1.0 + nodes))
        return float(np.sum(half * weights * twice_x * self._spline(0.5 * twice_x, 1)) / np.pi)


_MEAN_LINE_QUADRATURE = np.polynomial.legendre.leggauss(16)


class _ChordPlaneLine:
    """Blend towards the chord plane and keep the physical slope (W. H. Mason, 1998)."""

    def __init__(self, profile: _MeanLine, factor: float):
        self.profile = profile
        self.factor = factor
        self.x, self.z = profile.x, profile.z

    def at(self, xi: np.ndarray, *, derivative: bool = False) -> np.ndarray:
        """Return height [chord units] or boundary slope [-]."""
        if derivative:
            return self.profile.at(xi, derivative=True)
        return self.factor * self.profile.at(xi)

    def _spline(self, xi: np.ndarray, order: int) -> np.ndarray:
        """Give the adjoint the change of height or slope per chord fraction [-]."""
        # A moving point follows the reduced height. Its boundary slope
        # still changes with the physical profile curvature (order 2).
        if order == 1:
            return self.factor * self.profile._spline(xi, 1)
        return self.profile._spline(xi, order)


def _tip_camber_factors(
    surf: LiftingSurface, secs: list[WingSection], lines: list[_MeanLine],
) -> np.ndarray | None:
    """Return the fraction of camber height to keep at each input section.

    W. H. Mason (Applied Computational Aerodynamics, 1998, sections
    6.7 and 6.8) gives chord-plane tangency and cautions against narrow
    intervals on swept edges. The blend is a Ventorum approximation.
    Use the input sections so that refinement cannot change the blend.
    """
    if len(secs) < 3:
        return None
    x, y, z = surface_reference_line(surf, np.array([s.y_frac for s in secs]))
    width = np.hypot(np.diff(y), np.diff(z))
    chord = np.array([s.chord for s in secs])
    te = x + chord
    # Use the part of the taper where both edges turn inwards. Subtract
    # the mean inward sweep so a straight edge contributes nothing.
    rearward = np.diff(x) - max(0., (x[-1] - x[0]) / width.sum()) * width
    forward = -np.diff(te) + min(0., (te[-1] - te[0]) / width.sum()) * width
    taper = 2.0 * np.minimum(rearward, forward)
    height = np.array([np.max(np.abs(line.z)) for line in lines])
    ratio = taper * np.maximum(height[:-1], height[1:]) / width
    if np.max(ratio) <= 0.25:
        return None

    def blend(t):
        u = np.clip(t, 0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)

    # A long leg retains 16/17 of its normal influence at a quarter
    # width and half at one width. Blend between those limits.
    distance = np.r_[np.cumsum(width[::-1])[::-1], 0.0]
    h = np.max(chord * height)
    length = CAMBER_FOLD_BLEND_FACTOR * h
    local = blend((distance - h) / length)
    severity = np.max(ratio * (1.0 - local[1:]))
    if severity <= 0.25:
        return None
    loss = 1.0 - 1.0 / (1.0 + severity**2)
    strength = blend((loss - 1.0 / 17.0) / (0.5 - 1.0 / 17.0))
    # A section basis extends to the previous station. Keep the physical
    # profile there if a wide inboard interval ends at the tip cap.
    local[0] = 1.0
    local[1:-1] = np.maximum(local[1:-1], blend((width[:-1] - h) / length))
    return 1.0 - strength * (1.0 - local)


def _mean_line_at(
    sections: list[WingSection], lines: list[_MeanLine | _ChordPlaneLine | None], eta: np.ndarray, xi: np.ndarray,
    *, derivative: bool = False,
) -> np.ndarray:
    """Interpolate mean-line heights [chord units] or slopes [-] at fixed *xi*."""
    eta, xi = np.broadcast_arrays(eta, xi)
    fr = np.array([s.y_frac for s in sections])
    values = np.array([np.zeros_like(xi) if line is None else line.at(xi, derivative=derivative) for line in lines])
    j = np.clip(np.searchsorted(fr, eta, side="right") - 1, 0, len(fr) - 2)
    w = np.clip((eta - fr[j]) / (fr[j + 1] - fr[j]), 0.0, 1.0)
    lo = np.take_along_axis(values, j[None], axis=0)[0]
    hi = np.take_along_axis(values, (j + 1)[None], axis=0)[0]
    return (1.0 - w) * lo + w * hi


def _edge_height(frame: dict, edge: int | slice, xi: np.ndarray) -> np.ndarray:
    """Return lattice heights [m] at chord fractions *xi* on one or more edges."""
    eta = np.abs(frame["eta"][edge])
    chord = frame.get("offset_chord", frame["chord"])[edge]
    if xi.ndim == 2:
        eta, chord = eta[:, None], chord[:, None]
    height = chord * _mean_line_at(frame["sections"], frame["lines"], eta, xi)
    for line, weight, _ in frame.get("targets", ()):
        scale = frame["chord"][edge] * weight[edge]
        height += (scale[:, None] if xi.ndim == 2 else scale) * line.at(xi)
    return height


def _camber_edge_offset(frames: list[dict], surface: int, edge: int, xi: np.ndarray) -> np.ndarray:
    """Return a section mean-line offset [m] in the displaced edge frame."""
    f = frames[surface]
    return _edge_height(f, edge, np.asarray(xi))[..., None] * f["normal"][edge]


def _joined_camber_offset(frames: list[dict], surface: int, edge: int, xi: np.ndarray) -> np.ndarray:
    """Share the common profile at a joint and keep the local height change [m]."""
    members = frames[surface]["offset_group"].get(edge, [(surface, edge)])
    return np.mean([_camber_edge_offset(frames, s, e, xi) for s, e in members], axis=0)


class _NumpyOps:
    """Array operations of :func:`camber_span_field` for numpy arrays."""

    @staticmethod
    def cross(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return cross3(u, v)

    @staticmethod
    def norm(v: np.ndarray) -> np.ndarray:
        return np.linalg.norm(v, axis=-1)

    @staticmethod
    def yz(v: np.ndarray) -> np.ndarray:
        out = np.array(v, dtype=float)
        out[..., 0] = 0.0
        return out

    @staticmethod
    def central(q: np.ndarray) -> np.ndarray:
        if q.shape[0] < 2:
            return np.zeros_like(q)
        return np.gradient(q, axis=0)

    @staticmethod
    def cumsum0(w: np.ndarray) -> np.ndarray:
        return np.concatenate([[0.0], np.cumsum(w)])

    @staticmethod
    def detach(x: Any) -> np.ndarray:
        return np.asarray(x, dtype=float)

    atan2 = staticmethod(np.arctan2)
    sin = staticmethod(np.sin)
    cos = staticmethod(np.cos)
    stack = staticmethod(np.stack)
    where = staticmethod(np.where)
    clip = staticmethod(np.clip)
    abs = staticmethod(np.abs)
    minimum = staticmethod(np.minimum)
    maximum = staticmethod(np.maximum)


def _blend_span(ops: Any, s_half: Any, d: Any, lo: Any, hi: Any, bis: Any, theta: Any, flat: bool) -> Any:
    """Turn span directions toward the bisector of a fold (see :func:`camber_span_field`).

    *s_half* are the span directions of the side (any length), *d* the
    signed span distance [m] from the fold, *lo* and *hi* the blend lengths
    [m] on the two sides, *bis* the unit bisector and *theta* the half fold
    angle [rad]. A fold without a mean-line height (*flat*) changes only the
    fold node itself.
    """
    ad = ops.abs(d)
    if flat:
        inside = ops.detach(ad) == 0.0
        b = 0.0 * ad
    else:
        length = ops.where(d < 0.0, lo + 0.0 * d, hi + 0.0 * d)
        inside = ops.detach(ad) < ops.detach(length)
        length = ops.where(inside, length, 1.0 + 0.0 * d)
        t = ops.clip(ad / length, 0.0, 1.0)
        b = t * t * (3.0 - 2.0 * t)
    half = s_half / ops.norm(s_half)[..., None]
    if theta is None:
        # A through surface can have a different turn on each side.
        theta = ops.atan2(ops.norm(ops.cross(half, bis)), (half * bis).sum(-1))
    # A branch can point along the mean of three directions. Use the
    # limiting weights there so that its angle can still change.
    zero = ops.detach(theta) == 0.
    a0 = ops.where(zero, 1. - b, ops.sin((1.0 - b) * theta))
    a1 = ops.where(zero, b, ops.sin(b * theta))
    turned = a0[..., None] * bis + a1[..., None] * half
    turned = turned / ops.norm(turned)[..., None]
    return ops.where(inside[..., None], turned, s_half)


def _branch_turns(lifted: list[float]) -> tuple[tuple[int, ...], bool]:
    """Return the whole turns that put the branch angles around their circular mean.

    *lifted* holds the branch angles [rad] relative to the first branch,
    each in [-pi, pi]. The reference is the circular mean of these angles,
    the direction of the resultant of the unit vectors (K. V. Mardia and
    P. E. Jupp, Directional Statistics, 2000, chapter 2). The whole turns
    ``k_i`` put each angle ``lifted_i + 2 pi k_i`` in [reference - pi,
    reference + pi].

    Returns
    -------
    turns : tuple of int
        Whole turns [-] of each branch.
    no_mean : bool
        True when the resultant length is not more than
        ``JOINT_MEAN_RESULTANT_FLOOR`` times the number of branches. The
        branches then have no mean direction, the reference stays at the
        first branch and all turns are zero.
    """
    c_sum = sum(math.cos(d) for d in lifted)
    s_sum = sum(math.sin(d) for d in lifted)
    if math.hypot(c_sum, s_sum) <= JOINT_MEAN_RESULTANT_FLOOR * len(lifted):
        return (0,) * len(lifted), True
    reference = math.atan2(s_sum, c_sum)
    return tuple(int(round((reference - d) / (2. * math.pi))) for d in lifted), False


def camber_span_field(
    ops: Any, le: list, te: list, frac: list, folds: list[dict],
    factor: float | None = None,
) -> tuple[list, list, list[tuple]]:
    """Return the span directions of the mean-line offset at the edge nodes and the control points.

    The mean surface is the chord surface plus ``c z(xi) n``, with ``n``
    the unit vector normal to the local chord and to the span direction
    ``s`` in the y-z plane. Away from a fold, ``s`` is the direction of the
    quarter-chord line: the central difference of the nodes at an edge
    node, the strip direction at a control point. At a fold (see
    ``CAMBER_FOLD_BLEND_FACTOR``) ``s`` is the bisector of the two sides.
    At a joint of three or more branches ``s`` points along the mean of
    the branch angles, unwrapped around their circular mean (K. V. Mardia
    and P. E. Jupp, Directional Statistics, 2000, chapter 2), so it
    does not depend on the order of the surfaces (see
    ``JOINT_MEAN_RESULTANT_FLOOR`` for branches without a mean direction).
    Over the blend length ``L`` it turns to the direction of each side
    with the smoothstep ``b = 3 t^2 - 2 t^3``, ``t = d / L``, where ``d``
    is the span distance [m] from the fold in the y-z plane (a spherical
    interpolation: the angle from the bisector is ``b theta_h``). Every
    point (edge node, bound point, leg node, control point) thus uses one
    continuous field, so the mean surface is the same surface at every
    mesh. Where the next fold is nearer than ``2 L``, the length on that
    side is half the distance between the folds.

    The function works on numpy arrays (production lattice) and on torch
    tensors (gradient reference) through *ops*.

    Parameters
    ----------
    ops : object
        Array operations (``_NumpyOps`` or the torch equivalent).
    le, te : list
        Per surface, the chord-line leading and trailing edge nodes [m],
        shape (n_edges, 3), before the mean-line offset.
    frac : list
        Per surface, the span fraction of the control point in each strip
        [-], shape (n_edges - 1,).
    folds : list of dict
        Fold descriptions from :func:`_camber_folds`. At a joint of three
        or more branches the function stores the whole turns of the
        branches (``"branch_turns"``) and the flag ``"branch_no_mean"``
        (see :func:`_branch_turns`) in the fold when they are not there.
        A later call with the same folds uses the stored values.
    factor : float or None
        Blend length factor K [-]; None for ``CAMBER_FOLD_BLEND_FACTOR``.

    Returns
    -------
    s_node : list
        Per surface, span directions at the edge nodes, shape (n_edges, 3).
        Blended entries are unit vectors; the others are the central
        differences of the quarter-chord nodes [m] (not unit).
    s_cp : list
        Per surface, unit span directions at the control points, shape
        (n_edges - 1, 3).
    lengths : list of tuple
        Per fold, ``(L, lo, hi)``: the blend length [m] and the lengths [m]
        on the two sides after the limit by the next fold.
    """
    factor = CAMBER_FOLD_BLEND_FACTOR if factor is None else factor
    q = [lv + 0.25 * (tv - lv) for lv, tv in zip(le, te)]
    dq = [ops.yz(x[1:] - x[:-1]) for x in q]
    w = [ops.norm(x) for x in dq]
    u = [x / ops.where(wi > 0.0, wi, 1.0 + 0.0 * wi)[:, None] for x, wi in zip(dq, w)]
    pos = [ops.cumsum0(wi) for wi in w]
    s_node = [ops.yz(ops.central(x)) for x in q]
    s_cp = list(u)
    lengths = []
    for f in folds:
        if f.get("coplanar"):
            # The height still changes. There is no turn to interpolate.
            lengths.append((0., 0., 0.))
            continue
        si, e = f["surface"], f["node"]
        if "branches" in f:
            # The unit span directions follow the order of the edges
            # (left to right). Unwrap each angle into the interval
            # [reference - pi, reference + pi] around the circular mean
            # of the branch angles, so that the result does not depend on
            # the order of the surfaces. First unwrap around the first
            # branch, then shift each angle by a whole turn. The shifts
            # are constants, so the adjoint is the same. The production
            # build (float64) decides the shifts once and stores them in
            # the fold; a later copy (the gradient reference, which can be
            # float32) uses the same shifts.
            angles = [ops.atan2(u[s][j, 2], u[s][j, 1]) for s, j in f["branches"]]
            first = angles[0]
            lifted = [ops.atan2(ops.sin(a - first), ops.cos(a - first)) for a in angles]
            if "branch_turns" not in f:
                f["branch_turns"], f["branch_no_mean"] = _branch_turns(
                    [float(ops.detach(d)) for d in lifted])
            angles = [first + d + 2. * math.pi * k if k else first + d
                      for d, k in zip(lifted, f["branch_turns"])]
            mean = sum(angles) / len(angles)
            bis = ops.stack((0. * mean, ops.cos(mean), ops.sin(mean)))
            turns = [ops.abs(a - mean) for a, (s, j) in zip(angles, f["branches"])
                     if s == si and j in (e - 1, e)]
            theta = turns[0] if len(turns) == 1 else ops.maximum(*turns)
        else:
            (sl, jl, gl), (sr, jr, gr) = f["left"], f["right"]
            ul = gl * u[sl][jl]
            ur = gr * u[sr][jr]
            bis = ul + ur
            bis = bis / ops.norm(bis)
            theta = 0.5 * ops.atan2(ops.norm(ops.cross(ul, ur)), (ul * ur).sum())
        flat = all(z == 0.0 for _, _, z in f["members"])
        if flat or ops.detach(theta) == 0.:
            length = lo = hi = 0.0
            flat = True
        else:
            cz = None
            for sm, em, zm in f["members"]:
                c_z = ops.norm(te[sm][em] - le[sm][em]) * zm
                cz = c_z if cz is None else ops.maximum(cz, c_z)
            length = factor * theta * cz
            lo = length if f["prev"] is None else ops.minimum(length, 0.5 * (pos[si][e] - pos[si][f["prev"]]))
            hi = length if f["next"] is None else ops.minimum(length, 0.5 * (pos[si][f["next"]] - pos[si][e]))
        lengths.append((length, lo, hi))
        if "branches" in f and 0 < e < len(u[si]):
            theta = None
        d_node = pos[si] - pos[si][e]
        s_node[si] = _blend_span(ops, s_node[si], d_node, lo, hi, bis, theta, flat)
        d_cp = pos[si][:-1] + frac[si] * w[si] - pos[si][e]
        s_cp[si] = _blend_span(ops, s_cp[si], d_cp, lo, hi, bis, theta, flat)
    return s_node, s_cp, lengths


def _joint_camber_factors(
    ops: Any, le: Any, te: Any, frac: Any, folds: list[dict], targets: list | None = None,
) -> tuple | None:
    """Return local profile weights [-] at edges and control points near a joint.

    Keep the section slope as in the chord-plane approximation (W. H.
    Mason, Applied Computational Aerodynamics, 1998, section 6.7). The
    Ventorum transition spans K times the largest height difference [m].
    Collect the complementary weights of nonzero profiles in *targets*.
    Use the same field in numpy and torch.
    """
    joints = [f for f in folds if "joint_height" in f]
    if not joints:
        return None
    q = le + 0.25 * (te - le)
    width = ops.norm(ops.yz(q[1:] - q[:-1]))
    edge = ops.cumsum0(width)
    cp = edge[:-1] + frac * width

    def blend(distance, length):
        t = ops.clip(ops.abs(distance) / length, 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    node_factor = cp_factor = 1.0
    for joint in joints:
        e = joint["node"]
        length = CAMBER_FOLD_BLEND_FACTOR * ops.norm(te[e] - le[e]) * joint["joint_height"]
        be = blend(edge - edge[e], length)
        bc = blend(cp - edge[e], length)
        if targets is not None and "target" in joint:
            keep = joint.get("keep", 1.0)
            targets.append((joint["target"], keep * node_factor * (1. - be), keep * cp_factor * (1. - bc)))
        node_factor = node_factor * be
        cp_factor = cp_factor * bc
    return node_factor, cp_factor


def _mean_line_height_max(frame: dict, edge: int) -> float:
    """Return the largest mean-line height [chord units] of a surface edge (0 without a mean line)."""
    lines = frame["lines"]
    if any(line is None for line in lines):
        return 0.0
    xi = np.unique(np.concatenate([np.array([0.0, 1.0])] + [line.x for line in lines]))
    z = _mean_line_at(frame["sections"], lines, np.abs(frame["eta"][edge]), xi)
    return float(np.max(np.abs(z)))


class _InteriorProfile:
    """Interpolate the mean line where other surfaces meet a through surface."""

    def __init__(self, sections, lines, eta):
        self.sections, self.lines, self.eta = sections, lines, eta
        self.x = np.unique(np.concatenate([line.x for line in lines]))
        self.z = self.at(self.x)

    def at(self, xi: np.ndarray) -> np.ndarray:
        """Return the height in chord units at chord fractions *xi*."""
        return _mean_line_at(self.sections, self.lines, self.eta, xi)


def _joint_profile(frame: dict, edge: int, *, physical: bool):
    """Get the profile at a junction before or after the tip correction."""
    lines = frame["lines"]
    if physical:
        lines = [getattr(line, "profile", line) for line in lines]
    eta = abs(frame["eta"][edge])
    if eta == 0. or eta == 1.:
        return lines[0 if eta == 0. else -1]
    if any(line is None for line in lines):
        return None
    return _InteriorProfile(frame["sections"], lines, eta)


def _camber_folds(surfaces: list[SurfaceSlice], frames: list[dict], groups: list[list[tuple]],
                  joints: list[list[tuple]] = ()) -> list[dict]:
    """Return the folds of the reference surfaces for the mean-line offset.

    A fold is an edge node where the span directions of the geometry
    definition (``SurfaceSlice.strip_span_def``) of the two sides differ by
    more than ``CAMBER_FOLD_TOL_RAD``: an interior node of a surface (the
    root of a symmetric surface, a change of dihedral between sections) or
    the common end node of joined surfaces. For three or more ends use
    the mean span angle and the smallest end profile. A pair of ends
    names its strips as
    ``(surface, strip, sign)``, with the sign that makes their directions
    follow the span direction of the surface of the fold, the members
    ``(surface, edge, max |z|)`` of the edge, and the nodes of the folds
    before and after it on its surface (``"prev"``, ``"next"``, or None).
    Include coplanar end joints with different mean lines in the height
    blend only. Store the maximum difference in chord units on the side
    with the larger camber for :func:`_joint_camber_factors`. At a joint of
    different chords every branch gets a height blend, also a surface that
    passes through the joint (:func:`_uneven_camber_fold`). *joints* holds the
    edges (surface, edge) of these joints.
    """
    def fold_angle(d0: np.ndarray, d1: np.ndarray) -> float:
        return float(np.arctan2(np.linalg.norm(cross3(d0, d1)), float(np.dot(d0, d1))))

    out: list[list[dict]] = [[] for _ in surfaces]
    for si, sf in enumerate(surfaces):
        sd = sf.strip_span_def
        if sd is None:
            continue
        for e in range(1, sd.shape[0]):
            if fold_angle(sd[e - 1], sd[e]) > CAMBER_FOLD_TOL_RAD:
                out[si].append({"surface": si, "node": e, "left": (si, e - 1, 1.0), "right": (si, e, 1.0),
                                "members": [(si, e, _mean_line_height_max(frames[si], e))]})
    for members in groups:
        if any(surfaces[s].strip_span_def is None for s, _ in members):
            continue
        ends = [(s, e) for s, e in members if e in (0, surfaces[s].strip_span_def.shape[0])]
        if len({s for s, _ in members}) > 2:
            # A third surface can pass through the joint. Include its
            # interpolated section. The joint replaces any local fold.
            ends = members
            for s, e in ends:
                out[s] = [f for f in out[s] if f["node"] != e]
        if len(ends) < 2 or (len(ends) == 2 and ends[0][0] == ends[1][0]):
            continue
        # Use the physical end profiles. A tapered tip can already have
        # a reduced height on the lattice.
        profiles = {(s, e): _joint_profile(frames[s], e, physical=True) for s, e in ends}
        heights = {key: 0.0 if p is None else float(np.max(np.abs(p.z))) for key, p in profiles.items()}
        small, end = min(reversed(ends), key=heights.get)
        target = profiles[small, end]
        differences = {}
        for key, line in profiles.items():
            if heights[small, end] == 0.0:
                differences[key] = heights[key]
            else:
                xi = np.union1d(line.x, target.x)
                differences[key] = float(np.max(np.abs(line.at(xi) - target.at(xi))))
        if any(differences.values()):
            common = [(small, end, _mean_line_height_max(frames[small], end))]
        else:
            common = [(s, e, _mean_line_height_max(frames[s], e)) for s, e in ends]
        if len(ends) > 2:
            branches = list(dict.fromkeys((s, j) for s, e in ends for j in (e - 1, e)
                                          if 0 <= j < len(surfaces[s].strip_span_def)))
            spans = [surfaces[s].strip_span_def[j] for s, j in branches]
            angle = max(fold_angle(a, b) for a in spans for b in spans)
        for k, (s, e) in enumerate(ends):
            delta = differences[s, e]
            fold = {"surface": s, "node": e, "members": common}
            if len(ends) > 2:
                fold["branches"] = branches
            else:
                s2, e2 = ends[1 - k]
                last, last2 = surfaces[s].strip_span_def.shape[0], surfaces[s2].strip_span_def.shape[0]
                if e == last:
                    left, right = (s, last - 1, 1.0), ((s2, last2 - 1, -1.0) if e2 == last2 else (s2, 0, 1.0))
                else:
                    left, right = ((s2, last2 - 1, 1.0) if e2 == last2 else (s2, 0, -1.0)), (s, 0, 1.0)
                d0 = left[2] * surfaces[left[0]].strip_span_def[left[1]]
                d1 = right[2] * surfaces[right[0]].strip_span_def[right[1]]
                angle = fold_angle(d0, d1)
                fold.update(left=left, right=right)
            if delta:
                fold.update(joint_height=delta, angle=angle, coplanar=angle <= CAMBER_FOLD_TOL_RAD)
                if heights[small, end]:
                    fold["target"] = (small, end)
            if angle > CAMBER_FOLD_TOL_RAD or delta:
                out[s].append(fold)
    for members in joints:
        fade = _chord_fade(_NumpyOps, [f["le"] for f in frames], [f["te"] for f in frames], members)
        away = [(s, side * surfaces[s].strip_span_def[j]) for s, e in members for j, side in ((e - 1, -1.0), (e, 1.0))
                if 0 <= j < len(surfaces[s].strip_span_def)]
        angle = max(float(np.pi - fold_angle(u, v)) for (i, u), (j, v) in itertools.combinations(away, 2) if i != j)
        for s, e in members:
            profile = _joint_profile(frames[s], e, physical=True)
            height = 0.0 if profile is None else float(np.max(np.abs(profile.z)))
            if height == 0.0:
                continue
            # The fold of this joint. An inner node can also have a fold of its own surface.
            inner = 0 < e < len(surfaces[s].strip_span_def)
            fold = next((f for f in out[s] if f["node"] == e and (not inner or "branches" in f)), None)
            if fold is None:
                fold = {"surface": s, "node": e, "members": [(s, e, 0.0)], "coplanar": True}
                out[s].append(fold)
            # Without its own rule the joint keeps the profile of the branch.
            target = fold.get("target") if "joint_height" in fold else (s, e)
            fold["uneven"] = {"edges": members, "height": height, "difference": fold.get("joint_height", 0.0),
                              "members": fold["members"], "target": target}
            fold["angle"] = angle
            fold.update(_uneven_camber_fold(_NumpyOps, fade, fold["uneven"]))
            if fold["target"] is None:
                del fold["target"]
    folds = []
    for entries in out:
        entries.sort(key=lambda f: f["node"])
        turns = [f for f in entries if not f.get("coplanar")]
        for k, f in enumerate(turns):
            f["prev"] = turns[k - 1]["node"] if k > 0 else None
            f["next"] = turns[k + 1]["node"] if k + 1 < len(turns) else None
        folds.extend(entries)
    return folds


def _chord_fade(ops: Any, le: list, te: list, edges: list[tuple]) -> Any:
    """Return the smooth step of the difference of the chord lines at a joint [-]: 0 for equal chords, 1 from ``CHORD_FADE``.

    *le* and *te* are the chord-line nodes of each surface [m], *edges* the
    pairs (surface, edge) at the joint. *ops* selects numpy or torch.
    """
    s0, e0 = edges[0]
    line = te[s0][e0] - le[s0][e0]
    shortest = length = ops.norm(line)
    apart = 0.0 * length
    for s, e in edges[1:]:
        shortest = ops.minimum(shortest, ops.norm(te[s][e] - le[s][e]))
    ends = [((points[s][e] - le[s0][e0]) * line).sum() / length for points in (le, te) for s, e in edges]
    for group in (ends[:len(edges)], ends[len(edges):]):
        for a, b in itertools.combinations(group, 2):
            apart = ops.maximum(apart, ops.abs(a - b))
    if float(ops.detach(apart)) <= 1e-9 * float(ops.detach(length)):
        return 0.0
    t = ops.clip(apart / (CHORD_FADE * shortest), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _uneven_joint_edges(surfaces: list[SurfaceSlice], frames: list[dict], joint: np.ndarray | None) -> list[list[tuple]]:
    """Return the edges (surface, edge) of each joint of different chords.

    The join tolerance can also accept the next strip edges, which do not
    belong to the joint. *joint* is the result of :func:`_strip_joints`, or
    None to find it.
    """
    if any(sf.strip_span_def is None for sf in surfaces):
        return []
    if joint is None:
        joint = _find_strip_joints(surfaces, surfaces[-1].strips.stop)
    out = []
    for number in np.unique(joint[joint >= 0]):
        edges = sorted({(si, int(s) - sf.strips.start + int(k)) for s, k in np.argwhere(joint == number)
                        for si, sf in enumerate(surfaces) if sf.strips.start <= s < sf.strips.stop})
        if len(edges) > 1 and _chord_fade(_NumpyOps, [f["le"] for f in frames], [f["te"] for f in frames], edges) != 0.0:
            out.append(edges)
    return out


def _uneven_camber_fold(ops: Any, fade: Any, rule: dict) -> dict:
    """Return the entries of a camber fold at a joint of different chords.

    The mean lines of two sections with different chords are different
    curves, but the edges must be on one line. So the height of each mean
    line goes to zero at the joint, and the section slopes stay in the flow
    condition: the chord-plane approximation (W. H. Mason, Applied
    Computational Aerodynamics, 1998, section 6.7). For small differences of
    the chords the rule of equal chords fades out with *fade* [-]
    (:func:`_chord_fade`). *rule* holds the values of that rule.
    """
    keep = 1.0 - fade
    return {
        "joint_height": keep * rule["difference"] + fade * rule["height"],
        "members": [(s, e, keep * z) for s, e, z in rule["members"]],
        "target": rule["target"] if float(ops.detach(keep)) > 0.0 else None,
        "keep": keep,
    }


def _store_profile_points(frame: dict) -> None:
    """Keep the physical mean-line offsets [m] for clearance after projection."""
    lines = frame["lines"]
    xi = np.unique(np.concatenate([line.x for line in lines]))
    fr = [s.y_frac for s in frame["sections"]]
    heights = np.array([line.at(xi) for line in lines])
    z = np.column_stack([np.interp(abs(frame["eta"]), fr, v) for v in heights.T])
    frame["profile_points"] = (xi, frame["chord"][:, None] * z)


def _camber_edge_frames(
    surfaces: list[SurfaceSlice], mean_surfaces: list[tuple], aircraft: Aircraft, strip_frac: np.ndarray,
    strip_joint: np.ndarray | None = None,
) -> tuple[list[dict] | None, list[str], list[str]]:
    """Build chord frames and shared-edge groups for mean-line offsets [m].

    The surface join rule defines the geometric groups. Each incident
    chord contributes once to the shared offset. A nearby interior
    sample of an end branch keeps its own offset. The
    offset normals of the edge nodes (``"normal"``) and of the control
    points of the strips (``"cp_normal"``) come from one span field with a
    blend at the folds (:func:`camber_span_field`); ``"folds"`` holds the
    folds of the surface, for the gradient reference. The function also
    returns the join notes and the mesh notes (a joint without a mean
    direction, see :func:`_branch_turns`).
    """
    if not any(all(line is not None for line in lines) for _, lines, _ in mean_surfaces):
        return None, [], []
    frames = []
    warnings_out = []
    parent = {}
    for si, (sf, (secs, lines, eta_e)) in enumerate(zip(surfaces, mean_surfaces)):
        edge_c = np.linalg.norm(sf.edge_te - sf.edge_le, axis=1)
        if sf.is_symmetric:
            eta = np.concatenate([-eta_e[::-1], eta_e[1:]])
        elif getattr(aircraft.surfaces[sf.index], "mirror_y", False):
            eta = -eta_e[::-1]
        else:
            eta = eta_e
        frames.append({"sections": secs, "lines": lines, "eta": eta, "chord": edge_c,
                       "le": sf.edge_le.copy(), "te": sf.edge_te.copy(), "joined": {}, "offset_group": {}})
        factors = None
        if all(line is not None for line in lines):
            factors = _tip_camber_factors(aircraft.surfaces[sf.index], secs, lines)
        if factors is not None:
            # Keep the section profiles for clearance checks. Store the
            # offsets [m] in the local frame so they follow rigid motion.
            _store_profile_points(frames[-1])
            # Interpolate one height field at the edges and control points.
            # Both legs at a shared edge then use exactly the same profile.
            lines[:] = [_ChordPlaneLine(line, f) if f < 1. else line for line, f in zip(lines, factors)]
            warnings_out.append(
                f"[{sf.name}] The VLM reduces camber height towards the chord plane near the "
                "tapered tip. It keeps the section slopes. Check mesh convergence near the ground."
            )
        for e in range(len(eta)):
            parent[si, e] = (si, e)

    def find(edge):
        while parent[edge] != edge:
            parent[edge] = parent[parent[edge]]
            edge = parent[edge]
        return edge

    for i, si in enumerate(surfaces):
        for j in range(i + 1, len(surfaces)):
            joined, _, info = _relate_surfaces(si, surfaces[j])
            if joined:
                for ei, ej in info["edges"]:
                    parent[find((j, ej))] = find((i, ei))
    groups = {}
    for edge in parent:
        groups.setdefault(find(edge), []).append(edge)
    shared = [members for members in groups.values() if len(members) > 1]
    offset_groups = []
    for members in shared:
        for s, e in members:
            frames[s]["joined"][e] = members
        # The geometric tolerance can also include the next interior
        # station. Keep its own profile and direction. Its membership
        # must not move the offset of the common end chord.
        ends = [(s, e) for s, e in members if e in (0, len(frames[s]["eta"]) - 1)]
        end_surfaces = {s for s, _ in ends}
        group = members
        if len(ends) >= 2 or len({s for s, _ in members}) > 2:
            group = ends + [(s, e) for s, e in members if s not in end_surfaces]
        offset_groups.append(group)
        for s, e in group:
            frames[s]["offset_group"][e] = group
    uneven = _uneven_joint_edges(surfaces, frames, strip_joint)
    for members in uneven:
        # Only the edges of the joint itself are on its line. The next stations keep their own offset.
        for s, e in frames[members[0][0]]["offset_group"].get(members[0][1], ()):
            frames[s]["offset_group"].pop(e, None)
        for s, e in members:
            frames[s]["offset_group"][e] = members
    folds = _camber_folds(surfaces, frames, offset_groups, uneven)
    offset_groups = [group for group in offset_groups if not any(set(group) & set(members) for members in uneven)]

    frac = [np.asarray(strip_frac[sf.strips], dtype=float) for sf in surfaces]
    s_node, s_cp, lengths = camber_span_field(
        _NumpyOps, [f["le"] for f in frames], [f["te"] for f in frames], frac, folds)
    mesh_notes = []
    for fold in folds:
        # Only a nonzero common height turns with the common direction.
        if not fold.get("branch_no_mean") or all(z == 0.0 for _, _, z in fold["members"]):
            continue
        names = ", ".join(repr(surfaces[s].name) for s in dict.fromkeys(s for s, _ in fold["branches"]))
        note = (f"The branches of the joint of surfaces {names} have no mean direction (their unit "
                "vectors add to almost zero). The common direction of the mean-line offset uses the "
                "first branch in the order of the surfaces. The loads depend on this order.")
        if note not in mesh_notes:
            mesh_notes.append(note)
    for si, frame in enumerate(frames):
        edge_vec = frame["te"] - frame["le"]
        edge_dir = edge_vec / np.maximum(frame["chord"][:, None], 1e-300)
        normal = cross3(edge_dir, s_node[si])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-300)
        f_cp = frac[si][:, None]
        cp_vec = (1.0 - f_cp) * edge_vec[:-1] + f_cp * edge_vec[1:]
        cp_dir = cp_vec / np.maximum(np.linalg.norm(cp_vec, axis=1, keepdims=True), 1e-300)
        cp_normal = cross3(cp_dir, s_cp[si])
        cp_normal /= np.maximum(np.linalg.norm(cp_normal, axis=1, keepdims=True), 1e-300)
        frame["normal"] = normal
        frame["cp_normal"] = cp_normal
        frame["folds"] = [f for f in folds if f["surface"] == si]
        targets = []
        factors = _joint_camber_factors(_NumpyOps, frame["le"], frame["te"], frac[si], frame["folds"], targets)
        if factors is not None:
            frame["offset_chord"] = frame["chord"] * factors[0]
            frame["cp_factor"] = factors[1]
            for (s, e), edge_weight, cp_weight in targets:
                line = _joint_profile(frames[s], e, physical=False)
                frame.setdefault("targets", []).append((line, edge_weight, cp_weight))
            if "profile_points" not in frame:
                _store_profile_points(frame)
    for fold in folds:
        if "joint_height" not in fold:
            continue
        from ventorum.core.trust import _CAMBER_JOINT_NOTE, _CAMBER_MISMATCH_NOTE, WINGLET_KINK_NOTE_DEG

        different = "uneven" in fold
        if fold["angle"] > np.radians(WINGLET_KINK_NOTE_DEG) and not (different and fold["keep"] > 0.5):
            note = _CAMBER_MISMATCH_NOTE if "target" in fold and not different else _CAMBER_JOINT_NOTE
            if note not in warnings_out:
                warnings_out.append(note)
        if "target" in fold and not different:
            s, e = fold["surface"], fold["node"]
            other, _ = fold["target"]
            gap = fold["joint_height"] * frames[s]["chord"][e]
            if fold["joint_height"] > JOIN_TOL_CHORD_FRACTION:
                warnings_out.append(
                    f"Section camber offsets of surfaces {surfaces[s].name!r} and {surfaces[other].name!r} "
                    f"differ by up to {gap:.6g} m. The VLM blends the larger profile into the smaller one."
                )
    for f, (length, lo, hi) in zip(folds, lengths):
        # The limit by a near fold can make the blend shorter than the
        # length that keeps every strip from turning over (1.5 L / K).
        need = 1.5 * float(length) / CAMBER_FOLD_BLEND_FACTOR
        short = min(float(lo), float(hi))
        if short < need:
            warnings_out.append(
                f"Camber fold of surface {surfaces[f['surface']].name!r} at edge {f['node']}: the next fold is "
                f"near, so the blend of the mean-line offset is {short:.4g} m, shorter than {need:.4g} m. "
                "Narrow strips there can turn over."
            )
    for members in offset_groups:
        knots = [np.array([0.0, 1.0])]
        for s, _e in members:
            knots.extend(line.x for line in frames[s]["lines"] if line is not None)
        xi = np.unique(np.concatenate(knots))
        offsets = [_camber_edge_offset(frames, s, e, xi) for s, e in members]
        gap = max(float(np.max(np.linalg.norm(a - b, axis=-1))) for a in offsets for b in offsets)
        chord = min(frames[s]["chord"][e] for s, e in members)
        # Report a difference above the lower geometric join tolerance.
        if gap > JOIN_TOL_CHORD_FRACTION * chord:
            names = ", ".join(repr(surfaces[s].name) for s in sorted({s for s, _ in members}))
            warnings_out.append(
                f"Shared-edge camber offsets of surfaces {names} differ by {gap:.6g} m. "
                "The joined edge uses their mean offset."
            )
    return frames, warnings_out, mesh_notes


def build_lattice(
    aircraft: Aircraft,
    settings: SolverSettings | None = None,
    *,
    collocation: str = "vlm",
    n_chord: int = 1,
    chord_spacing: str = "uniform",
) -> VortexLattice:
    """Build the vortex lattice of an aircraft.

    Parameters
    ----------
    aircraft : Aircraft
    settings : SolverSettings
        Spanwise panel count and spacing. A surface's own ``n_panels`` and
        ``spacing`` take precedence.
    collocation : {"vlm", "llt"}
        Control-point rule (see the module docstring).
    n_chord : int
        Chordwise panels per strip (``"llt"`` always uses 1).
    chord_spacing : {"uniform", "cosine"}
        Chordwise panel distribution.
    """
    from ventorum.geometry.discretization import _check_count
    from ventorum.utils.validation import _check_type, _validate_mesh_surface

    settings = settings or SolverSettings()
    _check_type("geometry (Aircraft)", aircraft, Aircraft)
    if not aircraft.surfaces:
        raise ValueError("Aircraft must have at least one surface for a mesh.")
    for surf in aircraft.surfaces:
        _validate_mesh_surface(surf)
        # A mean line checks its own shape. Check the other supplied
        # shapes here, including sections on a partially shaped surface.
        if collocation != "vlm" or n_chord == 1 or any(sec.shape is None for sec in surf.sections):
            for sec in surf.sections:
                if sec.shape is not None:
                    _validated_shape(sec.shape)
    _check_count("n_panels", settings.n_panels)
    _check_count("n_chord", n_chord)
    _check_lattice_size(aircraft, settings, 1 if collocation == "llt" else n_chord)
    lattice = _build_lattice(aircraft, settings, collocation=collocation,
                             n_chord=n_chord, chord_spacing=chord_spacing)
    # Check the built lattice before a solver assembles its dense matrix.
    # The count is the smallest work space of the lattice (the symmetry fold
    # when every panel has a mirror panel, smallest solver), so this check
    # never warns before the real solve work space passes the limit.
    from ventorum.utils.validation import _check_dense_matrix_size

    _check_dense_matrix_size(lattice.n_panels, fold=lattice.can_fold_symmetry())
    return lattice


def _surface_kind(surf: LiftingSurface) -> str:
    """Return the kind of a surface for :class:`~ventorum.geometry.controls.ControlJoinField`."""
    if surf.is_symmetric:
        return "symmetric"
    return "mirror" if getattr(surf, "mirror_y", False) else "plain"


def _join_field(surf: LiftingSurface, ends: tuple = (None, None), held: Sequence[float] = ()) -> ControlJoinField:
    """Return the deflection field of the controls of a surface (see ControlJoinField for *ends* and *held*)."""
    def chord_of(e: float) -> float:
        return float(surface_edge_geometry(surf, np.array([e]))["chord"][0])

    def rate_of(e: float) -> float:
        # Length of the reference line per unit span parameter [m].
        h_ = 1e-6
        lo_, hi_ = max(0.0, e - h_), min(1.0, e + h_)
        _, y_r, z_r = surface_reference_line(surf, np.array([lo_, hi_]))
        return float(np.hypot(y_r[1] - y_r[0], z_r[1] - z_r[0])) / max(hi_ - lo_, 1e-300)

    return ControlJoinField(list(getattr(surf, "controls", [])), _surface_kind(surf), chord_of, rate_of, ends=ends, held=held)


def _joins_across_joints(surfaces: Sequence[LiftingSurface], paired: Sequence[bool],
                         stations: Sequence[np.ndarray]) -> tuple[list[tuple], dict, list[list[float]]]:
    """Find the ends of the surfaces where the join of a control continues on another surface, and the held edges.

    Two ends meet when the lattice joins their edges (:func:`_relate_surfaces`),
    with the node displacements of the surfaces, and no third edge with them.
    The join then continues as inside one surface, unless no surface has a
    control there or one control goes on across the joint: the same name,
    hinge fraction and deflection.

    At all other joints the edges stay in their place, and a control holds its
    edge (see :class:`~ventorum.geometry.controls.ControlJoinField`): at an
    inner edge of a surface, for example a rudder below a tail, at a joint
    of three or more surfaces, and at a joint of different chords, where the
    hinge lines of the two surfaces do not meet.

    Parameters
    ----------
    surfaces : sequence of LiftingSurface
        All the surfaces of the aircraft.
    paired : sequence of bool
        The root rule of each surface (:func:`root_axis_pairs`).
    stations : sequence of numpy.ndarray
        Strip edges of the defining half of each surface [-].

    Returns
    -------
    ends : list of tuple
        For each surface the :class:`~ventorum.geometry.controls.JoinEnd` past
        its left and its right end in the order of the strips, or None.
    met : dict
        ``(surface, side)`` of each end that meets one other end, side 0 left
        and 1 right, with ``(other surface, other side)``.
    held : list of list of float
        For each surface the signed span parameters [-] of its edges at all
        other joints.
    """
    mirror = np.array([1.0, -1.0, 1.0])
    # Leading-edge and trailing-edge points of all strip edges [m], shape (2, n_edges, 3), and their signed span parameters [-].
    edges: list[np.ndarray] = []
    spans: list[np.ndarray] = []
    for i, (surf, eta) in enumerate(zip(surfaces, stations)):
        geo = surface_edge_geometry(surf, eta, paired[i])
        points = np.stack([geo["le"], geo["te"]])
        moved = surf.node_displacements
        # The lattice joins the moved edges. _check_displacement_grid refuses a wrong shape later.
        if moved is not None and moved.le.shape == moved.te.shape == points.shape[1:]:
            points = points + np.stack([moved.le, moved.te])
        if surf.is_symmetric:
            points, eta = np.concatenate([(points * mirror)[:, ::-1], points[:, 1:]], axis=1), np.concatenate([-eta[::-1], eta[1:]])
        elif getattr(surf, "mirror_y", False):
            points, eta = (points * mirror)[:, ::-1], -eta[::-1]
        edges.append(points)
        spans.append(eta)

    def relation(i: int, e: int, j: int, f: int) -> str | None:
        # The join rule of the lattice for edge e of surface i and edge f of surface j, with the strips next to them:
        # "equal" or "different" chords, or None when it does not join them.
        parts = []
        for k, edge in ((i, e), (j, f)):
            le, te = edges[k][:, max(edge - 1, 0):edge + 2]
            parts.append(SurfaceSlice(surfaces[k].name, k, False, slice(0, len(le) - 1), le, te, np.linalg.norm(te - le, axis=1), np.zeros(len(le))))
        pair, info = (min(e, 1), min(f, 1)), _relate_surfaces(*parts)[2]
        return None if pair not in info["edges"] else "different" if pair in info["partial"] else "equal"

    # The edges (surface, edge) that the lattice joins: for two surfaces the closest ones, with and without a control.
    joined: dict[tuple[int, int], set[tuple[int, int]]] = {}
    different: set[tuple[int, int]] = set()
    for i, j in itertools.combinations(range(len(surfaces)), 2):
        # The largest distance of the leading-edge and of the trailing-edge points of two edges [m].
        apart = np.linalg.norm(edges[i][:, :, None] - edges[j][:, None], axis=-1).max(axis=0)
        length = np.minimum.outer(*(np.linalg.norm(edges[k][1] - edges[k][0], axis=-1) for k in (i, j)))
        # The distance of the lines of two edges with different chords [m].
        part, lines = common_part(edges[i][0][:, None], edges[i][1][:, None], edges[j][0][None], edges[j][1][None])
        lines[part < JOIN_MIN_COMMON] = np.inf
        for e, f in np.argwhere(np.minimum(apart, lines) <= JOIN_TOL_CHORD_MAX_FRACTION * length).tolist():
            near = slice(max(e - 1, 0), e + 2), slice(max(f - 1, 0), f + 2)
            kind = relation(i, e, j, f)
            distance = lines if kind == "different" else apart
            if kind is not None and distance[e, f] <= distance[near].min():
                joined.setdefault((i, e), set()).add((j, f))
                joined.setdefault((j, f), set()).add((i, e))
                if kind == "different":
                    different |= {(i, e), (j, f)}

    def three_surfaces(one: tuple[int, int], two: tuple[int, int]) -> bool:
        # A third edge belongs to the joint of two ends, unless it is closest to another strip edge of one of the two surfaces.
        return any({edge for edge in joined[third] if edge[0] in (one[0], two[0])} <= {one, two}
                   for third in (joined[one] | joined[two]) - {one, two})

    tips = {(i, e): (i, side) for i, eta in enumerate(spans) for side, e in enumerate((0, len(eta) - 1))}
    pairs = {one: two for one, others in joined.items() for two in others if one in tips and two in tips and not three_surfaces(one, two)
             and one not in different and two not in different}
    met = {tips[one]: tips[two] for one, two in pairs.items()}
    held = [[float(spans[i][e]) for k, e in sorted(joined) if k == i and (k, e) not in pairs] for i in range(len(surfaces))]
    if not met and not any(held):
        return [(None, None)] * len(surfaces), met, held

    fields = [_join_field(surf, held=edges_held) for surf, edges_held in zip(surfaces, held)]

    def beyond(end: tuple[int, int]) -> tuple[ControlSurface | None, float]:
        # The control past an end, with its factor in the axes of the surface of this end.
        other, side = met[end]
        piece = fields[other].end_piece(side)
        return (None, 1.0) if piece is None else (piece[2], piece[3] * (1.0 if side != end[1] else -1.0))

    def continues(end: tuple[int, int]) -> bool:
        own, (control, sign) = fields[end[0]].end_piece(end[1]), beyond(end)
        if own is None or control is None:
            return own is not None or control is not None
        return not (own[2].name == control.name and own[2].hinge_x_c == control.hinge_x_c
                    and own[3] == sign and own[2].deflection == control.deflection)

    joins = {end: continues(end) for end in met}
    ends = []
    for i in range(len(surfaces)):
        both: list[JoinEnd | None] = [None, None]
        for side in (0, 1):
            if joins.get((i, side), False):
                other, far = met[i, side]
                both[side] = JoinEnd(*beyond((i, side)), fields[other].end_room(far, joins.get((other, 1 - far), False)))
        ends.append(tuple(both))
    return ends, met, held


def _strip_join_terms(field: ControlJoinField, eta: np.ndarray, sections: list[WingSection], flow: bool = True) -> list:
    """Integrate the signed join coefficients [-] over the reference planform.

    *flow* selects the angle of the flow condition or the angle of the nodes
    (see :meth:`~ventorum.geometry.controls.ControlJoinField.at`).

    A. V. Gomez (NASA CR-128588, section 2.7) describes a smooth transition
    at a control edge. Ventorum uses the area mean of its linear join.
    Split the integral at each change of slope of the chord [m] or angle
    [rad]. A linear angle has its exact area mean at the area centroid.
    Each part also has a constant length of the reference line per unit
    span parameter [m]. Multiply the area of each part by this length, so
    a strip across a section with a dihedral or span change uses the
    physical area. The length cancels on a strip with one part.
    """
    fr = np.array([sec.y_frac for sec in sections])
    cuts = [x for b, half, _, _ in field.joins + ([] if flow else field.holds) for x in (b - half, b, b + half)]
    cuts = np.r_[fr, -fr, cuts]
    nodes = np.unique(np.r_[eta, cuts[(eta[0] < cuts) & (cuts < eta[-1])]])
    chord = np.interp(np.abs(nodes), fr, [sec.chord for sec in sections])
    total = chord[:-1] + chord[1:]
    area = np.diff(nodes) * total * 0.5
    centre = nodes[:-1] + np.diff(nodes) * (chord[:-1] + 2 * chord[1:]) / (3 * total)
    bounds = np.searchsorted(nodes, eta)
    terms = []
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        if hi == lo + 1:
            terms.append(field.at(centre[lo], flow=flow)[0])
            continue
        # Length of the reference line per unit span parameter [m] of each part.
        rate = np.array([field._rate_of(abs(0.5 * (nodes[i] + nodes[i + 1]))) for i in range(lo, hi)])
        part = area[lo:hi] * rate
        strip_area = float(np.sum(part))
        terms.append([(c, f * part[i - lo] / strip_area) for i in range(lo, hi)
                      for c, f in field.at(centre[i], flow=flow)[0]])
    return terms


def _has_node_motion(surf: LiftingSurface) -> bool:
    """Return True if any displacement component [m] is non-zero."""
    d = surf.node_displacements
    return d is not None and bool(np.any(d.le) or np.any(d.te))


def _check_displacement_grid(surf: LiftingSurface, eta_e: np.ndarray) -> None:
    """Check both edge arrays [m] and the optional span stations [-]."""
    d = surf.node_displacements
    if d.eta is not None and (
        d.eta.shape != eta_e.shape or float(np.max(np.abs(d.eta - eta_e))) > 1e-12
    ):
        raise ValueError(
            f"[{surf.name}] node_displacements.eta does not match the spanwise stations of the "
            f"mesh ({eta_e.size} edges). The displacements were made for another mesh or "
            "solver. Use the same settings and solver for "
            "ventorum.geometry.undeformed_nodes and for the analysis."
        )
    expected_shape = (len(eta_e), 3)
    if d.le.shape != expected_shape:
        raise ValueError(
            f"[{surf.name}] node_displacements.le has shape {d.le.shape}, expected {expected_shape}. "
            "Use ventorum.geometry.undeformed_nodes to get the node positions of the mesh."
        )
    if d.te.shape != expected_shape:
        raise ValueError(
            f"[{surf.name}] node_displacements.te has shape {d.te.shape}, expected {expected_shape}. "
            "Use ventorum.geometry.undeformed_nodes to get the node positions of the mesh."
        )


def _clear_zero_displacements(aircraft: Aircraft, settings: SolverSettings) -> None:
    """Check the original grid before a private copy changes mesh levels.

    A zero vector field stays zero on every grid. Its arrays belong to the
    original stations, so do not pass them to the next mesh.
    """
    from ventorum.solvers.factory import resolve_solver_type

    for i, surf in enumerate(aircraft.surfaces):
        if surf.node_displacements is None or _has_node_motion(surf):
            continue
        solver = resolve_solver_type(settings.solver_type)
        if solver in ("vlm", "linear", "nonlinear"):
            collocation = "vlm" if solver == "vlm" else "llt"
            ref_semi = max(s.semi_span for s in aircraft.surfaces)
            eta_e, _ = _surface_mesh_eta(surf, settings, collocation, ref_semi,
                                         spacing=_aircraft_spacings(aircraft, settings, collocation).names[i])
            _check_displacement_grid(surf, eta_e)
        surf.node_displacements = None


def _build_lattice(
    aircraft: Aircraft,
    settings: SolverSettings,
    *,
    collocation: str = "vlm",
    n_chord: int = 1,
    chord_spacing: str = "uniform",
    match_joints: bool = True,
) -> VortexLattice:
    """Build from checked geometry and mesh settings.

    The panel solver also uses this path for section metadata after its
    own mesh checks. Its spanwise count can be below the lattice solver
    minimum. No lattice aerodynamic solve uses that metadata mesh. Its
    surfaces are closed bodies that do not join, so *match_joints* is then
    False and each surface keeps its own spacing.
    """
    if collocation not in ("vlm", "llt"):
        raise ValueError(f"Unknown collocation rule {collocation!r}; use 'vlm' or 'llt'.")
    if collocation == "llt":
        n_chord = 1
    n_chord = max(1, int(n_chord))
    xi = _chordwise_fractions(n_chord, chord_spacing)

    for surf in aircraft.surfaces:
        validate_controls(surf)

    is_chordwise = (collocation == "vlm" and n_chord >= 2)
    mode_str = "chordwise" if is_chordwise else "section"

    ref_semi = max((s.semi_span for s in aircraft.surfaces), default=1.0)

    strip_parts: dict[str, list[Any]] = {k: [] for k in (
        "surface", "le_l", "le_r", "te_l", "te_r", "chord", "twist", "a0", "aL0", "cd0", "cm0",
        "mirror", "is_right", "eta", "frac",
    )}
    strip_xi_all: list[np.ndarray] = []
    strip_ctrl_all: list[ControlSurface | None] = []
    # Name, hinge fraction [-] and deflection [rad] of the control of each
    # strip, with the sign of its side (None: no control).
    strip_ctrl_sig_all: list[tuple[str, float, float] | None] = []
    # Chordwise mode: the effective hinge fraction of every strip with a
    # deflected geometry (control strips and join strips), and the
    # deflection terms of its two edge nodes (see ControlJoinField).
    strip_flap_hinge_all: list[float | None] = []
    strip_flap_nominal_all: list[float] = []
    strip_side_terms_all: list[tuple[list, list]] = []
    strip_mean_terms_all: list[list] = []
    # The same for the control point: next to a held edge it stays in the middle of its strip.
    strip_point_terms_all: list[list] = []
    hinge_coverage: dict[int, dict[int, float]] = {}
    strip_edge_hinge_all: list[np.ndarray] = []
    has_transition_seal = False
    control_info: list[dict[str, Any]] = []
    # Warnings of the mesh construction (VortexLattice.mesh_warnings).
    mesh_warnings: list[str] = []
    # Chordwise mode: the name of the control whose hinge each strip with a
    # deflected geometry takes (see strip_flap_hinge_all).
    strip_flap_name_all: list[str | None] = []
    # True for the strips in a join that continues across a joint of two surfaces.
    strip_crossing_all: list[bool] = []
    mean_surfaces: list[tuple[list[WingSection], list[_MeanLine | None], np.ndarray]] = []
    camber_warnings: list[str] = []
    camber_fallback = False

    airfoils: list[AirfoilType] = []
    surfaces: list[SurfaceSlice] = []
    displaced: set[int] = set()
    strip_offset = 0
    root_pairs = root_axis_pairs(aircraft)

    # One deflected airfoil for each (base airfoil, deflection, hinge). The
    # loads group the tabulated strips by airfoil object, so a new object for
    # each strip makes the nonlinear solve much slower. Each memo value also
    # holds the base airfoil, so its id stays unique while the memo lives.
    deflected_memo: dict[tuple[int, float, float], tuple[AirfoilType, AirfoilType]] = {}

    def _deflected(base: AirfoilType, delta: float, hinge_x_c: float) -> AirfoilType:
        key = (id(base), float(delta), float(hinge_x_c))
        hit = deflected_memo.get(key)
        if hit is None:
            hit = (base, deflected_airfoil(base, delta, hinge_x_c))
            deflected_memo[key] = hit
        return hit[1]

    # Flap sets at a surface joint keep the grid of the joined surface.
    joined_ends = _joined_surface_ends(aircraft.surfaces) if is_chordwise else [False] * len(aircraft.surfaces)
    if match_joints:
        spacings = _aircraft_spacings(aircraft, settings, collocation).names
    else:
        spacings = [resolve_spacing(s.spacing if s.spacing is not None else settings.spacing, s, collocation)
                    for s in aircraft.surfaces]
    # The join of a control that ends at a joint continues on the other surface.
    join_ends: list[tuple] = [(None, None)] * len(aircraft.surfaces)
    met_ends: dict[tuple[int, int], tuple[int, int]] = {}
    # At any other joint the control holds its edge.
    held_edges: list[list[float]] = [[] for _ in aircraft.surfaces]
    held_ends: set[tuple[int, int]] = set()
    holds = False
    if is_chordwise and len(aircraft.surfaces) > 1 and any(surf.controls for surf in aircraft.surfaces):
        join_ends, met_ends, held_edges = _joins_across_joints(aircraft.surfaces, root_pairs, [
            _surface_mesh_eta(surf, settings, collocation, ref_semi, n_chord=n_chord, spacing=spacing)[0]
            for surf, spacing in zip(aircraft.surfaces, spacings)])
    for s_idx, surf in enumerate(aircraft.surfaces):
        eta_e, eta_mid = _surface_mesh_eta(surf, settings, collocation, ref_semi, n_chord=n_chord,
                                           spacing=spacings[s_idx])
        if len(surf.controls) > 1:
            for note in _collapsed_control_gap_notes(surf, eta_e, eta_mid, spacings[s_idx], is_chordwise):
                mesh_warnings.append(note)
                warnings.warn(note, RuntimeWarning, stacklevel=2)
        secs = _sorted_sections(surf)
        if collocation == "vlm":
            _check_root_fold(surf, secs, root_pairs[s_idx])
        supplied = [sec.shape is not None for sec in secs]
        # The ground-effect note concerns cambered sections that keep the
        # turned normal: a section without a mean line and with a nonzero
        # polar alpha_L0 or Cm0 (an uncambered section has no camber error).
        camber_fallback |= not all(supplied) and any(
            any(v != 0.0 for v in airfoil_linear_properties(sec.airfoil)[1::2]) for sec in secs
        )
        if any(supplied) and not all(supplied):
            camber_warnings.append(
                f"camber of surface {surf.name} modelled by a turned normal: not every section gives a mean line"
            )
        if collocation == "llt" and any(supplied):
            # The lifting line has no chordwise mesh: it takes alpha_L0, the
            # lift slope, Cd0 and Cm0 from the section polar, never from the
            # shape. The note goes to the trust warnings (no penalty).
            mesh_warnings.append(
                f"[{surf.name}] the sections give an airfoil shape, but the lifting line does not use it: "
                "the lifting line uses the section polar only (WingSection.airfoil: alpha_L0, lift slope, "
                "Cd0, Cm0). Give each section a polar that matches its shape, or use the VLM."
            )
            warnings.warn(mesh_warnings[-1], RuntimeWarning, stacklevel=2)
        if collocation == "vlm" and n_chord == 1 and any(supplied):
            # The mean line needs two or more chordwise panels. With one panel
            # the strip keeps the zero-lift line of its section polar: the
            # normal turned by the polar alpha_L0 and the polar Cm0 as the
            # section moment. The note goes to the trust warnings (no
            # penalty) and each solve issues it. It is not a mesh warning:
            # many callers build a one-panel lattice only to read the strips
            # or the ground clearance, and they use the shape elsewhere.
            camber_warnings.append(
                f"[{surf.name}] the sections give an airfoil shape, but the vortex lattice with n_chord = 1 "
                "does not use it: the mean line needs two or more chordwise panels. The lattice uses the "
                "section polar (WingSection.airfoil): the normal is turned by the polar alpha_L0, and the "
                "polar Cm0 gives the section moment. Use n_chord = 2 or more to use the shape."
            )
        use_mean_line = collocation == "vlm" and n_chord > 1 and all(supplied)
        lines = [_MeanLine(sec.shape) if use_mean_line else None for sec in secs]
        for sec, line in zip(secs, lines):
            if line is not None and line.hinge_missing:
                # The warning is also a note of the trust score (no penalty).
                mesh_warnings.append(
                    f"[{surf.name}] section at eta={sec.y_frac:g}: the trailing edge is deflected, but the "
                    "flap hinge was not found. The mean line maps only the last chord interval to the "
                    "shorter chord, so the flap camber can be wrong. Make the flap with "
                    "AirfoilShape.with_flap, which stores the hinge, or use a ControlSurface."
                )
                warnings.warn(mesh_warnings[-1], RuntimeWarning, stacklevel=2)
            if line is not None and abs(line.alpha_l0() - sec.airfoil.alpha_L0) > np.radians(0.5):
                # The warning is also a note of the trust score (no penalty).
                mesh_warnings.append(
                    f"[{surf.name}] section at eta={sec.y_frac:g}: mean line and polar alpha_L0 "
                    "differ by more than 0.5 deg. The mean line sets the VLM boundary condition."
                )
                warnings.warn(mesh_warnings[-1], RuntimeWarning, stacklevel=2)
        mean_surfaces.append((secs, lines, eta_e))
        geo = surface_edge_geometry(surf, eta_e, root_pairs[s_idx])
        d = getattr(surf, "node_displacements", None)
        if d is not None:
            _check_displacement_grid(surf, eta_e)
        if _has_node_motion(surf):
            displaced.add(s_idx)
            if not np.all(np.isfinite(d.le)):
                raise ValueError(f"[{surf.name}] node_displacements.le contains non-finite values.")
            if not np.all(np.isfinite(d.te)):
                raise ValueError(f"[{surf.name}] node_displacements.te contains non-finite values.")
            max_le = float(np.max(np.linalg.norm(d.le, axis=1))) if d.le.size else 0.0
            max_te = float(np.max(np.linalg.norm(d.te, axis=1))) if d.te.size else 0.0
            if max_le > surf.semi_span * (1.0 + 1e-9):
                raise ValueError(
                    f"[{surf.name}] node_displacements.le has displacement {max_le:.4g} m larger than semi-span {surf.semi_span:.4g} m."
                )
            if max_te > surf.semi_span * (1.0 + 1e-9):
                raise ValueError(
                    f"[{surf.name}] node_displacements.te has displacement {max_te:.4g} m larger than semi-span {surf.semi_span:.4g} m."
                )
            le_e = geo["le"] + d.le
            te_e = geo["te"] + d.te
            chord_undef = geo["chord"]
            chord_def = np.linalg.norm(te_e - le_e, axis=1)
            if np.any(chord_def <= 1e-6 * chord_undef):
                k = int(np.flatnonzero(chord_def <= 1e-6 * chord_undef)[0])
                raise ValueError(
                    f"[{surf.name}] node_displacements: deformed chord at edge {k} ({chord_def[k]:.4g} m) "
                    f"is not larger than 1e-6 times undeformed chord ({chord_undef[k]:.4g} m)."
                )
            qc_undef = geo["le"] + 0.25 * (geo["te"] - geo["le"])
            dl_undef = qc_undef[1:] - qc_undef[:-1]
            width_undef = np.sqrt(dl_undef[:, 1] ** 2 + dl_undef[:, 2] ** 2)
            qc_def = le_e + 0.25 * (te_e - le_e)
            dl_def = qc_def[1:] - qc_def[:-1]
            width_def = np.sqrt(dl_def[:, 1] ** 2 + dl_def[:, 2] ** 2)
            if np.any(width_def <= 1e-6 * width_undef):
                k = int(np.flatnonzero(width_def <= 1e-6 * width_undef)[0])
                raise ValueError(
                    f"[{surf.name}] node_displacements: deformed strip width of strip {k} ({width_def[k]:.4g} m) "
                    f"is not larger than 1e-6 times undeformed width ({width_undef[k]:.4g} m)."
                )
            edge_chord_half = chord_def
        else:
            le_e, te_e = geo["le"], geo["te"]
            edge_chord_half = geo["chord"]
        _check_strip_orientation(surf, eta_e, le_e, te_e)
        # Fraction of the strip width (root edge to tip edge) where the control point is.
        frac_r = (eta_mid - eta_e[:-1]) / np.maximum(eta_e[1:] - eta_e[:-1], 1e-300)
        n_r = len(eta_mid)

        blender = _AirfoilBlender(_sorted_sections(surf))
        base_right_af = [blender.at(float(e)) for e in eta_mid]

        controls = list(getattr(surf, "controls", []))
        ctrl_for_k: list[ControlSurface | None] = [None] * n_r
        spans_of: dict[int, tuple[float, float]] = {}

        # Chordwise mode: the deflected geometry of the controls and of
        # their joins (sealed side edges, see ControlJoinField). A strip in
        # a join outside its control takes the hinge and the chordwise nodes
        # of that control.
        kind = _surface_kind(surf)
        # Sign of the span parameter and strip of the defining half, in the
        # strip order of the surface: left strips run from tip to root.
        order = [(1.0, k) for k in range(n_r)] if kind != "mirror" else []
        if kind != "plain":
            order = [(-1.0, k) for k in range(n_r - 1, -1, -1)] + order

        join_field = None
        flap_hinge_surf: list[float | None] = [None] * len(order)
        flap_nominal_surf: list[float] = [np.nan] * len(order)
        flap_name_surf: list[str | None] = [None] * len(order)
        if is_chordwise and (controls or any(join_ends[s_idx])):
            join_field = _join_field(surf, join_ends[s_idx], held_edges[s_idx])
            for j, (sign, k) in enumerate(order):
                owners = (join_field.at(sign * float(e))[1] for e in (eta_mid[k], eta_e[k], eta_e[k + 1]))
                owner = next((control for control in owners if control is not None), None)
                if owner is not None:
                    flap_hinge_surf[j] = flap_nominal_surf[j] = float(owner.hinge_x_c)
                    flap_name_surf[j] = str(owner.name)
        for c in controls:
            k_ctrl = np.flatnonzero((eta_mid >= c.eta_start - 1e-9) & (eta_mid <= c.eta_end + 1e-9))
            if len(k_ctrl) == 0:
                raise ValueError(
                    f"Control {c.name!r} on surface {surf.name!r} has no strip; "
                    "use more panels or a wider span."
                )
            eta_start_eff = float(eta_e[k_ctrl[0]])
            eta_end_eff = float(eta_e[k_ctrl[-1] + 1])
            spans_of[id(c)] = (eta_start_eff, eta_end_eff)
            hinge_x_c_eff = float(c.hinge_x_c) if is_chordwise else None
            control_info.append({
                "surface": surf.name,
                "surface_index": s_idx,
                "name": c.name,
                "mode": mode_str,
                "eta_start_eff": eta_start_eff,
                "eta_end_eff": eta_end_eff,
                "hinge_x_c": float(c.hinge_x_c),
                "hinge_x_c_eff": hinge_x_c_eff,
                "n_strips": len(k_ctrl),
                "deflection_rad": float(c.deflection),
                "symmetric": bool(c.symmetric),
            })

            for k in k_ctrl:
                ctrl_for_k[k] = c

        props_of: dict[int, tuple[float, float, float, float]] = {}
        if not is_chordwise and controls:
            right_af = []
            for k in range(n_r):
                c = ctrl_for_k[k]
                if c is not None:
                    right_af.append(_deflected(base_right_af[k], c.deflection, c.hinge_x_c))
                else:
                    right_af.append(base_right_af[k])
        else:
            right_af = list(base_right_af)

        for af in right_af:
            if id(af) not in props_of:
                props_of[id(af)] = airfoil_linear_properties(af)
        right_props = np.array([props_of[id(af)] for af in right_af]).reshape(-1, 4)

        has_asymmetric_deflection = any(
            not c.symmetric and c.deflection != 0.0 for c in controls
        )
        if kind == "symmetric" and any(join_ends[s_idx]):
            # The other surfaces at the two tips can have other controls or deflections.
            turn = [sum(f * c.deflection for c, f in join_field.at(sign * float(eta_e[k + 1]))[0]) for sign, k in order]
            has_asymmetric_deflection |= (flap_hinge_surf != flap_hinge_surf[::-1]
                                          or bool(np.max(np.abs(np.subtract(turn, turn[::-1]))) > 1e-12))

        mirror = np.array([1.0, -1.0, 1.0])
        if surf.is_symmetric and getattr(surf, "mirror_y", False):
            raise ValueError(f"[{surf.name}] mirror_y=True needs is_symmetric=False.")
        if surf.is_symmetric:
            tol = 1e-9 * max(1.0, surf.semi_span)
            if abs(le_e[0, 1]) > tol or abs(te_e[0, 1]) > tol:
                raise ValueError(
                    f"[{surf.name}] is symmetric, but its root is at y = {le_e[0, 1]:.4g} m, not on the plane "
                    "y = 0. A symmetric surface is mirrored about y = 0 and must start there. For a surface "
                    "off the plane (for example twin fins), set is_symmetric=False and add surf.mirrored() "
                    "to the aircraft as the left copy."
                )
            mirror = np.array([1.0, -1.0, 1.0])
            le_left_e = (le_e * mirror)[::-1]
            te_left_e = (te_e * mirror)[::-1]
            edge_ref = np.vstack([(geo["qc"] * mirror)[::-1], geo["qc"][1:]])
            edge_le = np.vstack([le_left_e, le_e[1:]])
            edge_te = np.vstack([te_left_e, te_e[1:]])
            edge_chord = np.concatenate([edge_chord_half[::-1], edge_chord_half[1:]])
            edge_twist = np.concatenate([geo["twist"][::-1], geo["twist"][1:]])

            if not is_chordwise and controls:
                left_af = []
                for j in range(n_r):
                    k = n_r - 1 - j
                    c = ctrl_for_k[k]
                    if c is not None:
                        delta = c.deflection if c.symmetric else -c.deflection
                        left_af.append(_deflected(base_right_af[k], delta, c.hinge_x_c))
                    else:
                        left_af.append(base_right_af[k])
                for af in left_af:
                    if id(af) not in props_of:
                        props_of[id(af)] = airfoil_linear_properties(af)
                left_props = np.array([props_of[id(af)] for af in left_af]).reshape(-1, 4)
                afs = left_af + right_af
                props = np.vstack([left_props, right_props])
            else:
                afs = right_af[::-1] + right_af
                props = np.vstack([right_props[::-1], right_props])

            eta_s = np.concatenate([-eta_mid[::-1], eta_mid])
            if has_asymmetric_deflection:
                local_mirror = np.full(2 * n_r, -1)
            else:
                # Left strip k (k = 0 at the left tip) mirrors right strip n_r - 1 - k.
                local_mirror = np.concatenate([n_r + np.arange(n_r)[::-1], np.arange(n_r)[::-1]])
            is_right = np.concatenate([np.zeros(n_r, bool), np.ones(n_r, bool)])
            # Left strips run from the tip edge to the root edge.
            frac = np.concatenate([(1.0 - frac_r)[::-1], frac_r])

            ctrl_surf = [ctrl_for_k[n_r - 1 - j] for j in range(n_r)] + ctrl_for_k
            node_eta = np.concatenate([-eta_e[::-1], eta_e[1:]])
        elif getattr(surf, "mirror_y", False):
            # Mirror image (y -> -y) of the surface; strips run left to right
            # (tip to root), as on the left half of a symmetric surface.
            edge_le = (le_e * mirror)[::-1]
            edge_te = (te_e * mirror)[::-1]
            edge_ref = (geo["qc"] * mirror)[::-1]
            edge_chord, edge_twist = edge_chord_half[::-1], geo["twist"][::-1]
            if not is_chordwise and controls:
                afs = []
                for j in range(n_r):
                    k = n_r - 1 - j
                    c = ctrl_for_k[k]
                    if c is not None:
                        delta = c.deflection if c.symmetric else -c.deflection
                        afs.append(_deflected(base_right_af[k], delta, c.hinge_x_c))
                    else:
                        afs.append(base_right_af[k])
                for af in afs:
                    if id(af) not in props_of:
                        props_of[id(af)] = airfoil_linear_properties(af)
                props = np.array([props_of[id(af)] for af in afs]).reshape(-1, 4)
            else:
                afs = right_af[::-1]
                props = right_props[::-1]
            eta_s = -eta_mid[::-1]
            local_mirror = np.full(n_r, -1)
            is_right = np.zeros(n_r, bool)
            frac = (1.0 - frac_r)[::-1]

            ctrl_surf = [ctrl_for_k[n_r - 1 - j] for j in range(n_r)]
            node_eta = -eta_e[::-1]
        else:
            edge_le, edge_te = le_e, te_e
            edge_ref = geo["qc"]
            edge_chord, edge_twist = edge_chord_half, geo["twist"]
            afs = right_af
            props = right_props
            eta_s = eta_mid
            local_mirror = np.full(n_r, -1)
            is_right = np.ones(n_r, bool)
            frac = frac_r

            ctrl_surf = list(ctrl_for_k)
            node_eta = np.asarray(eta_e, dtype=float)

        n_s = edge_le.shape[0] - 1
        strip_parts["surface"].append(np.full(n_s, s_idx))
        strip_parts["le_l"].append(edge_le[:-1])
        strip_parts["le_r"].append(edge_le[1:])
        strip_parts["te_l"].append(edge_te[:-1])
        strip_parts["te_r"].append(edge_te[1:])
        strip_parts["chord"].append(0.5 * (edge_chord[:-1] + edge_chord[1:]))
        strip_parts["twist"].append(0.5 * (edge_twist[:-1] + edge_twist[1:]))
        strip_parts["a0"].append(props[:, 0])
        strip_parts["aL0"].append(props[:, 1])
        strip_parts["cd0"].append(props[:, 2])
        strip_parts["cm0"].append(props[:, 3])
        strip_parts["mirror"].append(np.where(local_mirror >= 0, local_mirror + strip_offset, -1))
        strip_parts["is_right"].append(is_right)
        strip_parts["eta"].append(eta_s)
        strip_parts["frac"].append(frac)
        strip_ctrl_all.extend(ctrl_surf)
        side_of_strip = [1.0 if r else -1.0 for r in is_right]
        strip_ctrl_sig_all.extend(_control_signature(c, side) for c, side in zip(ctrl_surf, side_of_strip))
        strip_flap_hinge_all.extend(flap_hinge_surf)
        strip_flap_nominal_all.extend(flap_nominal_surf)
        strip_flap_name_all.extend(flap_name_surf)
        if join_field is not None:
            node_field = [join_field.at(float(e)) for e in node_eta]
            node_terms = [terms for terms, _ in node_field]
            mean_terms = _strip_join_terms(join_field, node_eta, secs)
            strip_mean_terms_all.extend(mean_terms)
            strip_point_terms_all.extend(_strip_join_terms(join_field, node_eta, secs, flow=False) if join_field.holds else mean_terms)
            holds |= bool(join_field.holds)
            edge_hinge, sealed = join_field._seal_deflected_edges(
                np.asarray(node_eta), ctrl_surf, flap_hinge_surf, node_terms, spans_of)
            # Two gap strips can take different hinges. If the cubic puts
            # their shared node inside one join, both sides must turn that
            # node about the hinge of that join, also at zero command. A gap
            # strip next to a joint can have the hinge of a control of the
            # other surface, and its neighbour can be a control strip.
            for j in range(1, n_s):
                owner = node_field[j][1]
                gaps = (ctrl_surf[j - 1] is None) + (ctrl_surf[j] is None)
                if (owner is not None and gaps > (0 if any(join_ends[s_idx]) else 1)
                        and edge_hinge[j - 1, 1] != edge_hinge[j, 0]):
                    edge_hinge[j - 1, 1] = edge_hinge[j, 0] = float(owner.hinge_x_c)
            # The chord rows follow these hinges. The rule at a joint turns edge
            # nodes only (see ControlJoinField.seal_ends).
            row_hinge = edge_hinge.copy()
            sealed += join_field.seal_ends(np.asarray(node_eta), ctrl_surf, edge_hinge)
            # The lattice keeps the edge hinges when an edge does not turn about the hinge of its strip.
            strip_hinge = np.array([np.nan if h is None else h for h in flap_hinge_surf])[:, None]
            has_transition_seal |= bool(sealed) or bool(np.any(np.isfinite(strip_hinge) & (edge_hinge != strip_hinge)))
            for first, second in sorted({tuple(sorted(pair)) for pair in sealed}):
                mesh_warnings.append(
                    f"[{surf.name}] the edge between controls {first!r} and {second!r} "
                    "is sealed by a transition strip. This approximation does not model slot flow.")
            strip_side_terms_all.extend((node_terms[j], node_terms[j + 1]) for j in range(len(node_eta) - 1))
            crossing = [join_field.crosses(float(e)) for e in node_eta]
            strip_crossing_all.extend(first or last for first, last in zip(crossing, crossing[1:]))
            held_ends.update((s_idx, side) for side, e in enumerate((node_eta[0], node_eta[-1])) if float(e) in held_edges[s_idx])
        else:
            strip_crossing_all.extend([False] * n_s)
            strip_mean_terms_all.extend([] for _ in range(n_s))
            strip_point_terms_all.extend([] for _ in range(n_s))
            edge_hinge = row_hinge = np.full((n_s, 2), np.nan)
            strip_side_terms_all.extend(([], []) for _ in range(len(node_eta) - 1))
        strip_edge_hinge_all.extend(edge_hinge)
        xi_surf = _hinge_grids(xi, surf, controls, lines, node_eta, flap_hinge_surf, row_hinge, mesh_warnings,
                               chord_spacing, joined_end=joined_ends[s_idx] or any(join_ends[s_idx]))
        strip_xi_all.extend(xi_surf)
        if join_field is not None:
            # A rejected snap can leave a physical control limit inside a
            # strip. Use its covered fraction only if the panel grid has
            # the correct hinge on every strip of the physical control.
            for index, c in enumerate(controls, start=len(control_info) - len(controls)):
                start, end = spans_of[id(c)]
                if abs(c.eta_start - start) < 1e-12 and abs(c.eta_end - end) < 1e-12:
                    continue
                h_eff = float(c.hinge_x_c)
                lo = np.minimum(abs(node_eta[:-1]), abs(node_eta[1:]))
                hi = np.maximum(abs(node_eta[:-1]), abs(node_eta[1:]))
                overlap = np.minimum(hi, c.eta_end) - np.maximum(lo, c.eta_start)
                covered = np.flatnonzero(overlap > 1e-12)
                if all(np.any(abs(xi_surf[k] - h_eff) <= _SAME_HINGE_TOL) for k in covered):
                    hinge_coverage[index] = {
                        strip_offset + int(k): float(overlap[k] / (hi[k] - lo[k])) for k in covered
                    }
                else:
                    mesh_warnings.append(
                        f"[{surf.name}] Control {c.name!r} spans eta {c.eta_start:g} to {c.eta_end:g}. "
                        f"A cut strip has no node at its hinge. H and Ch use the effective span "
                        f"{start:g} to {end:g}. Increase n_panels to resolve the control.")
        airfoils.extend(afs)
        # The untwisted reference line has the chord along x: its spanwise
        # direction in the y-z plane is the dihedral direction of the strip.
        span_def = np.diff(np.asarray(edge_ref, dtype=float), axis=0)
        span_def[:, 0] = 0.0
        span_def /= np.maximum(np.linalg.norm(span_def, axis=1, keepdims=True), 1e-300)
        surfaces.append(SurfaceSlice(
            name=surf.name, index=s_idx, is_symmetric=surf.is_symmetric,
            strips=slice(strip_offset, strip_offset + n_s),
            edge_le=edge_le, edge_te=edge_te, edge_chord=edge_chord, edge_twist=edge_twist,
            strip_span_def=span_def,
            edge_le_chord=edge_le.copy(),
            edge_te_chord=edge_te.copy(),
        ))
        strip_offset += n_s

    cat = {k: np.concatenate(v) if k not in ("le_l", "le_r", "te_l", "te_r") else np.vstack(v)
           for k, v in strip_parts.items()}
    # The edges of the surfaces at a joint go to one line before all other steps. A control turns its edges later.
    closed_note = _close_joints(surfaces, cat) if match_joints and len(surfaces) > 1 else None
    le_l, le_r, te_l, te_r = cat["le_l"], cat["le_r"], cat["te_l"], cat["te_r"]
    chord = cat["chord"]

    qc_l = le_l + 0.25 * (te_l - le_l)
    qc_r = le_r + 0.25 * (te_r - le_r)
    dl = qc_r - qc_l
    qc_mid = 0.5 * (qc_l + qc_r)
    width = np.sqrt(dl[:, 1] ** 2 + dl[:, 2] ** 2)
    width = np.maximum(width, 1e-12)
    area = chord * width

    cdir = (te_l - le_l) / np.maximum(np.linalg.norm(te_l - le_l, axis=1, keepdims=True), 1e-300)
    cdir += (te_r - le_r) / np.maximum(np.linalg.norm(te_r - le_r, axis=1, keepdims=True), 1e-300)
    cdir /= np.maximum(np.linalg.norm(cdir, axis=1, keepdims=True), 1e-300)
    s_hat, normal = _strip_frame(cdir, dl)
    # Zero-lift line: turn the normal nose-up by -alpha_L0 about the span axis in
    # the y-z plane, the same axis as the twist. The section data are defined in
    # streamwise sections, so camber then acts like the same incidence also on
    # a swept surface (a turn about the swept strip axis would give
    # alpha_L0 * cos(sweep)).
    span_yz = dl.copy()
    span_yz[:, 0] = 0.0
    span_yz /= np.maximum(np.linalg.norm(span_yz, axis=1, keepdims=True), 1e-300)
    normal_bc_strip = _rotate(normal, span_yz, -cat["aL0"])

    # --- panels ---------------------------------------------------------------
    n_strips = chord.shape[0]
    claf_raw = cat["a0"] / (2.0 * np.pi)
    fixed = collocation == "vlm" and n_chord > 1 and getattr(settings, "fixed_control_points", False)
    claf = np.ones_like(claf_raw) if fixed else np.clip(claf_raw, CLAF_MIN, CLAF_MAX)
    if not fixed and collocation != "llt" and np.any(claf != claf_raw):
        mesh_warnings.append(
            f"Section lift slope a0 outside {CLAF_MIN:g} to {CLAF_MAX:g} times 2 pi on some strips "
            f"(a0/(2 pi) from {float(np.min(claf_raw)):.3g} to {float(np.max(claf_raw)):.3g}): the vortex-lattice "
            "control point is limited to that range, so the 2D lift slope of the lattice is not a0 on those "
            "strips and the lattice and the lifting line do not agree there."
        )
        warnings.warn(mesh_warnings[-1], RuntimeWarning, stacklevel=2)
    pa, pb, pcp, pstrip = [], [], [], []
    flow_frac, first_joint = cat["frac"], None
    if collocation == "vlm" and len(surfaces) > 2:
        first_joint = _find_strip_joints(surfaces, n_strips)
        flow_frac = follow_outer_strips(flow_frac, first_joint, cat["surface"].astype(int),
                                        np.stack([le_l, le_r], axis=1), np.stack([te_l, te_r], axis=1), width, n_chord)
    follow_note = _moved_points_note(surfaces, flow_frac != cat["frac"]) if flow_frac is not cat["frac"] else None
    frac = flow_frac[:, None]
    strip_xi_arr = np.array(strip_xi_all)  # shape (n_strips, n_chord + 1)
    for k in range(n_chord):
        x0 = strip_xi_arr[:, k, None]
        x1 = strip_xi_arr[:, k + 1, None]
        dx = x1 - x0
        f_bound = x0 + 0.25 * dx
        pa.append(le_l + f_bound * (te_l - le_l))
        pb.append(le_r + f_bound * (te_r - le_r))
        if collocation == "llt":
            pcp.append(pa[-1] + frac * (pb[-1] - pa[-1]))
        else:
            f_cp = x0 + 0.25 * dx + 0.5 * dx * claf[:, None]
            p_l = le_l + f_cp * (te_l - le_l)
            p_r = le_r + f_cp * (te_r - le_r)
            pcp.append(p_l + frac * (p_r - p_l))
        pstrip.append(np.arange(n_strips))
    # Order panels strip by strip, chordwise inside a strip.
    a = np.stack(pa, axis=1).reshape(-1, 3)
    b = np.stack(pb, axis=1).reshape(-1, 3)
    cp = np.stack(pcp, axis=1).reshape(-1, 3)
    panel_strip = np.repeat(np.arange(n_strips), n_chord)
    panel_k = np.tile(np.arange(n_chord), n_strips)
    d_xi = np.diff(strip_xi_arr, axis=1)  # shape (n_strips, n_chord)
    panel_length = (d_xi * chord[:, None]).reshape(-1)
    strip_mirror = cat["mirror"].astype(int)
    panel_mirror = np.where(
        strip_mirror[panel_strip] >= 0,
        strip_mirror[panel_strip] * n_chord + panel_k,
        -1,
    )

    def end_strip(surface: int, side: int) -> int:
        strips = surfaces[surface].strips
        return strips.stop - 1 if side else strips.start

    normal_bc = normal_bc_strip[panel_strip].copy()
    geometric_camber = np.zeros(n_strips, dtype=bool)
    # Retain the leg nodes of a cambered strip also on the chord plane.
    # Short segments limit float32 cancellation in stretched coordinates.
    # A symmetric section keeps its straight legs, bit for bit. The one
    # exception is a strip in a join across a joint (see below the loop).
    curved = np.zeros(n_strips, dtype=bool)
    # Mean-surface node of the leg of each panel between its bound point and
    # the bound point of the next panel of its strip [m] (see _leg_nodes),
    # and the strips that have these nodes.
    mid_a = mid_b = None
    has_mid = np.zeros(n_strips, dtype=bool)
    camber_frames, offset_warnings, offset_notes = _camber_edge_frames(
        surfaces, mean_surfaces, aircraft, flow_frac, first_joint)
    for msg in offset_notes:
        mesh_warnings.append(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
    # Keep the old arithmetic for sections without a mean line and for
    # symmetric mean lines. This preserves the uncambered results in bits.
    for si, (sf, (secs, lines, _eta_e)) in enumerate(zip(surfaces, mean_surfaces)):
        active = all(line is not None for line in lines)
        if camber_frames is None or (not active and not camber_frames[si]["joined"]):
            continue
        idx = np.arange(sf.strips.start, sf.strips.stop)
        known = np.full(len(idx), active)
        geometric_camber[idx] = known
        # The strip chord remains the reference geometry. Its normals and
        # chord lengths carry the mean-line offset after node displacements.
        frame = camber_frames[si]
        edge_n, eta_full = frame["normal"], frame["eta"]
        p_idx = (idx[:, None] * n_chord + np.arange(n_chord)).ravel()
        x0, dx = strip_xi_arr[idx, :-1], np.diff(strip_xi_arr[idx], axis=1)
        xb = x0 + 0.25 * dx
        xc = xb + 0.5 * dx * claf[idx, None]
        z_c = _mean_line_at(secs, lines, np.abs(cat["eta"][idx, None]), xc)
        slope = _mean_line_at(secs, lines, np.abs(cat["eta"][idx, None]), xc, derivative=True)
        off_l = _edge_height(frame, slice(None, -1), xb)[..., None] * edge_n[:-1, None, :]
        off_r = _edge_height(frame, slice(1, None), xb)[..., None] * edge_n[1:, None, :]
        for e in frame["joined"]:
            if e < len(idx):
                off_l[e] = _joined_camber_offset(camber_frames, si, e, xb[e])
            if e > 0:
                off_r[e - 1] = _joined_camber_offset(camber_frames, si, e, xb[e - 1])
        curved[idx] = known & (("profile_points" in frame) | np.any(off_l != 0.0, axis=(1, 2))
                               | np.any(off_r != 0.0, axis=(1, 2)))
        if n_chord > 1:
            # The node at the middle chord fraction between two bound points,
            # on the mean line of the strip edge. On the last panel the node
            # is at the middle chord fraction between its bound point and the
            # bound point that a next panel of the same length would have
            # (1/4 of its length aft of the trailing edge): the bound point
            # plus half the panel length. With CLAF = 1 that is the chord
            # fraction of the control point, as on the panels with uniform
            # chordwise spacing.
            xm = 0.5 * (xb + np.concatenate([xb[:, 1:], xb[:, -1:] + dx[:, -1:]], axis=1))
            off_ml = _edge_height(frame, slice(None, -1), xm)[..., None] * edge_n[:-1, None, :]
            off_mr = _edge_height(frame, slice(1, None), xm)[..., None] * edge_n[1:, None, :]
            for e in frame["joined"]:
                if e < len(idx):
                    off_ml[e] = _joined_camber_offset(camber_frames, si, e, xm[e])
                if e > 0:
                    off_mr[e - 1] = _joined_camber_offset(camber_frames, si, e, xm[e - 1])
            if mid_a is None:
                mid_a = np.zeros_like(a)
                mid_b = np.zeros_like(b)
            m_idx = p_idx
            has_mid[idx] = True
            mid_a[m_idx] = (le_l[idx, None] + xm[..., None] * (te_l[idx] - le_l[idx])[:, None] + off_ml).reshape(-1, 3)
            mid_b[m_idx] = (le_r[idx, None] + xm[..., None] * (te_r[idx] - le_r[idx])[:, None] + off_mr).reshape(-1, 3)
        a[p_idx] += off_l.reshape(-1, 3)
        b[p_idx] += off_r.reshape(-1, 3)
        f_mid = flow_frac[idx, None]
        edge_vec = frame["te"] - frame["le"]
        cp_chord = np.linalg.norm((1.0 - f_mid) * edge_vec[:-1] + f_mid * edge_vec[1:], axis=1)
        if "targets" in frame:
            z_c *= frame["cp_factor"][:, None]
            for line, _, weight in frame["targets"]:
                z_c += weight[:, None] * line.at(xc)
        elif "cp_factor" in frame:
            cp_chord *= frame["cp_factor"]
        # The control points and their normals use the offset direction of
        # the same span field as the edge nodes (camber_span_field).
        cp_n = frame["cp_normal"]
        cp[p_idx] += (cp_chord[:, None, None] * z_c[..., None] * cp_n[:, None, :]).reshape(-1, 3)
        tangent = cdir[idx, None, :] + slope[..., None] * cp_n[:, None, :]
        nb = cross3(tangent.reshape(-1, 3), np.repeat(s_hat[idx], n_chord, axis=0))
        nb /= np.maximum(np.linalg.norm(nb, axis=1, keepdims=True), 1e-300)
        use = np.repeat(known, n_chord)
        normal_bc[p_idx[use]] = nb[use]
        normal_bc_strip[idx[known]] = normal[idx[known]]
        off_le = _edge_height(frame, slice(None), np.zeros_like(eta_full))[:, None] * edge_n
        off_te = _edge_height(frame, slice(None), np.ones_like(eta_full))[:, None] * edge_n
        for e in frame["joined"]:
            off_le[e] = _joined_camber_offset(camber_frames, si, e, np.array(0.0))
            off_te[e] = _joined_camber_offset(camber_frames, si, e, np.array(1.0))
        sf.edge_le = sf.edge_le + off_le
        sf.edge_te = sf.edge_te + off_te
        le_l[idx], le_r[idx] = sf.edge_le[:-1], sf.edge_le[1:]
        te_l[idx], te_r[idx] = sf.edge_te[:-1], sf.edge_te[1:]
    # The strips of surfaces that share edges divide their legs in one way:
    # with one cambered strip among them, every strip with mean-surface nodes
    # takes the leg chain. At an edge between a chain and straight legs the
    # legs are on one line, but they divide it in two ways, so their forces
    # there do not cancel. The middle of a straight leg can also be close to
    # the end of an inclined bound vortex of the cambered strip.
    if mid_a is not None and np.any(curved):
        root_of = list(range(len(surfaces)))

        def find_root(i: int) -> int:
            while root_of[i] != i:
                root_of[i] = root_of[root_of[i]]
                i = root_of[i]
            return i

        links = [(si, sq) for si, frame in enumerate(camber_frames) for members in frame["joined"].values()
                 for sq, _ in members]
        links += [(end[0], other[0]) for end, other in met_ends.items()]
        for i, j in links:
            root_of[find_root(i)] = find_root(j)
        planform = np.array([find_root(si) for si in range(len(surfaces))])[cat["surface"].astype(int)]
        curved |= has_mid & np.isin(planform, planform[curved])
    # Common node set of the legs at the strip edges where the chordwise
    # nodes of the two strips differ (a hinge that moves a node of a
    # cambered strip, see _common_edge_plan). ``mid_frac`` holds the chord
    # fraction [-] of each changed mean-surface node (NaN: not changed),
    # left and right edge, shape (n_panels, 2); ``common_off`` the changed
    # strip edges, shape (n_strips, 2). ``common_failed`` holds the strips
    # of the edges where one node per segment cannot hold the common set.
    mid_frac = None
    common_off = None
    mid_end = None
    # Strip edges (strip, side, other strip, other side) where the legs cannot
    # coincide: the loads use the rule of the joint legs there.
    leg_split: list[tuple[int, int, int, int]] = []
    common_built = bool(is_chordwise and mid_a is not None and np.any(curved))
    if common_built:
        mid_frac, common_off, mid_end = _common_leg_node_set(
            a, b, mid_a, mid_b, te_l, te_r, le_l, le_r, strip_xi_arr, curved,
            cat["surface"].astype(int), surfaces, chord, leg_split)
    for si in sorted({int(cat["surface"][s]) for s, _, _, _ in leg_split}):
        msg = (f"[{surfaces[si].name}] The chord grids need more than one intermediate node "
               "on a common leg segment. The legs do not coincide there. The loads use the rule of "
               "the legs at a joint for these legs.")
        mesh_warnings.append(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
    joined_ends, join_partners, joined_pairs = _mark_joins(surfaces)
    strip_joint = _strip_joints(surfaces, joined_pairs, n_strips)
    normal_bc_clean = None
    flap_hinges = {}
    leg_kinks = {}
    flap_field = None
    # Strip edges (n_strips, 2) of the flap strips whose hinge point is not a
    # leg node (see _leg_nodes); None without chordwise flaps.
    hinge_off = None
    # Lattice before the flap turn: the leg-force rules come from it.
    undeflected = None
    if is_chordwise:
        normal_bc_clean = normal_bc.copy()
        undeflected = (a.copy(), b.copy(), te_l.copy(), te_r.copy(), cp.copy())
        mid_undeflected = None if mid_a is None else (mid_a.copy(), mid_b.copy())
        strip_surf = cat["surface"].astype(int)
        hinge_points: dict[tuple[int, float], np.ndarray] = {}

        def hinge_point(s: int, side: int, h: float) -> np.ndarray:
            # Hinge point [m] at fraction h of the left (0) or right (1) edge
            # of strip s, on the mean line when the surface has one.
            # The trailing edges before the turn (the loop turns te_l, te_r).
            le, te = (le_l, undeflected[2]) if side == 0 else (le_r, undeflected[3])
            if camber_frames is None:
                return le[s] + h * (te[s] - le[s])
            si = int(strip_surf[s])
            frame = camber_frames[si]
            e = s - surfaces[si].strips.start + side
            key = (si, h)
            if key not in hinge_points:
                # Evaluate the former per-edge mean-line calls together.
                # Keep the one-member mean and the joined-edge mean order.
                offsets = _edge_height(frame, slice(None), np.asarray(h))[:, None] * frame["normal"]
                offsets = np.mean(offsets[None, ...], axis=0)
                for edge in frame["joined"]:
                    offsets[edge] = _joined_camber_offset(camber_frames, si, edge, np.array(h))
                hinge_points[key] = frame["le"] + h * (frame["te"] - frame["le"]) + offsets
            return hinge_points[key][e]

        def unit(v: np.ndarray) -> np.ndarray:
            n = float(np.linalg.norm(v))
            # Two hinge points at the same place only on a degenerate strip
            # (zero width: the solvers refuse it, build_lattice accepts it).
            return v / n if n > 1e-300 else np.array([0.0, 1.0, 0.0])

        angle = np.zeros((n_strips, 2))
        hinge_of = np.full(n_strips, np.nan)
        for s in range(n_strips):
            if strip_flap_hinge_all[s] is not None:
                hinge_of[s] = strip_flap_hinge_all[s]
        # Neighbours of each edge node of the flap strips: ``partner`` is
        # the (strip, side) of the other strip at the same node, ``far`` the
        # (strip, side) of the next node beyond it (for the hinge axis); -1
        # where there is none. Inside a surface they are the neighbour
        # strip. An end node of a surface takes them from a coincident end
        # node of another surface with a flap strip of the same hinge (a
        # surface joined to its mirror copy at the root): the two surfaces
        # then turn the node about the same line, as one symmetric surface.
        partner = np.full((n_strips, 2, 2), -1, dtype=np.int64)
        far = np.full((n_strips, 2, 2), -1, dtype=np.int64)
        ends = []
        for si, sl in enumerate(surfaces):
            if sl.strips.stop > sl.strips.start:
                ends += [(sl.strips.start, 0, si), (sl.strips.stop - 1, 1, si)]
        for s in range(n_strips):
            if np.isnan(hinge_of[s]):
                continue
            if s > 0 and strip_surf[s - 1] == strip_surf[s] and np.isfinite(hinge_of[s - 1]):
                partner[s, 0] = (s - 1, 1)
                far[s, 0] = (s - 1, 0)
            if s + 1 < n_strips and strip_surf[s + 1] == strip_surf[s] and np.isfinite(hinge_of[s + 1]):
                partner[s, 1] = (s + 1, 0)
                far[s, 1] = (s + 1, 1)
        def coincident(s: int, side: int, q: int, jq: int) -> bool:
            # True when edge jq of strip q is at the place of edge side of
            # strip s (leading and trailing edge before the flap turn).
            tol = 1e-9 * max(1.0, float(chord[s]))
            return bool(np.max(np.abs((le_l, le_r)[jq][q] - (le_l, le_r)[side][s])) <= tol
                        and np.max(np.abs(undeflected[2 + jq][q] - undeflected[2 + side][s])) <= tol)

        # Two ends at a joint of a flap turn about one line, also when the joint is slightly off. A held end has its
        # own axis, for example that of a rudder below an elevator with the same hinge fraction. Only the mirror copy of
        # a surface continues it there.
        for s, side, si in ends:
            if np.isnan(hinge_of[s]) or partner[s, side, 0] >= 0:
                continue
            for q, jq, sq in ends:
                if sq == si or np.isnan(hinge_of[q]):
                    continue
                own_axis = (si, side) in held_ends and not _is_mirror_pair(aircraft.surfaces[si], aircraft.surfaces[sq])
                if met_ends.get((si, side)) == (sq, jq) or (
                        hinge_of[q] == hinge_of[s] and not own_axis and coincident(s, side, q, jq)):
                    partner[s, side] = (q, jq)
                    far[s, side] = (q, 1 - jq)
                    break
        coef: dict[str, np.ndarray] = {}
        # Built angle of each control name at each strip edge [rad]: the sum
        # of f times the deflection of each physical control of that name.
        # Two controls can share a name with different built deflections.
        built: dict[str, np.ndarray] = {}
        # Only mixed commands need a separate mean baseline [rad]. For
        # the other names it is the strip coefficient times one deflection.
        deflections: dict[str, set[float]] = {}
        for info in control_info:
            deflections.setdefault(info["name"], set()).add(info["deflection_rad"])

        def strip_turns(terms: list) -> tuple[np.ndarray, dict, dict]:
            # Angle [rad] of each strip, its coefficient per control name and the built angles of the mixed commands.
            turn, factors = np.zeros(n_strips), {}
            base = {name: np.zeros(n_strips) for name, values in deflections.items() if len(values) > 1}
            for s in np.flatnonzero(np.isfinite(hinge_of)):
                for c, weight in terms[s]:
                    turn[s] += weight * c.deflection
                    factors.setdefault(c.name, np.zeros(n_strips))[s] += weight
                    if c.name in base:
                        base[c.name][s] += weight * c.deflection
            return turn, factors, base

        strip_angle, strip_coef, strip_built = strip_turns(strip_mean_terms_all)
        point_angle, point_coef, point_built = strip_turns(strip_point_terms_all) if holds else (strip_angle, strip_coef, strip_built)
        edge_hinge = np.asarray(strip_edge_hinge_all, dtype=float)
        far_hinge = np.repeat(hinge_of[:, None], 2, axis=1)
        for s in range(n_strips):
            for side in (0, 1):
                q, jq = partner[s, side]
                f, jf = far[s, side]
                if q >= 0 and edge_hinge[s, side] == edge_hinge[q, jq]:
                    far_hinge[s, side] = edge_hinge[f, jf]
                elif f < 0:
                    far_hinge[s, side] = edge_hinge[s, side]
        # Store the axis, angle [rad] and hinge fraction of each edge.
        edge_turn: dict[int, tuple] = {}
        for s in range(n_strips):
            h = strip_flap_hinge_all[s]
            if h is None:
                continue
            h_l, h_r = edge_hinge[s]
            H_l = hinge_point(s, 0, h_l)
            H_r = hinge_point(s, 1, h_r)
            flap_hinges[s] = (H_l.copy(), H_r.copy())
            # The hinge axis of an edge node is the central difference of
            # the hinge points of its neighbour nodes, so the two strips at
            # a node turn it about the same line: the deflected surface has
            # no gap between strips (also at the root of a surface with
            # dihedral).
            fl, fr = far[s, 0], far[s, 1]
            ax_l = unit(H_r - (hinge_point(int(fl[0]), int(fl[1]), far_hinge[s, 0]) if fl[0] >= 0 else H_l))
            ax_r = unit((hinge_point(int(fr[0]), int(fr[1]), far_hinge[s, 1]) if fr[0] >= 0 else H_r) - H_l)
            for side, terms in enumerate(strip_side_terms_all[s]):
                for c, f in terms:
                    angle[s, side] += f * c.deflection
                    coef.setdefault(c.name, np.zeros((n_strips, 2)))[s, side] += f
                    built.setdefault(c.name, np.zeros((n_strips, 2)))[s, side] += f * c.deflection
            d_l, d_r = angle[s]
            edge_turn[s] = ((ax_l, d_l, h_l), (ax_r, d_r, h_r))
            f_cp = float(flow_frac[s])
            h_f = h_l + f_cp * (h_r - h_l)
            H_f = H_l + f_cp * (H_r - H_l)
            ax_f = unit(ax_l + f_cp * (ax_r - ax_l))
            d_f = strip_angle[s]
            # Turn all chordwise points of this strip together. The former
            # panel loop used these same fractions and arithmetic order.
            x0_s = strip_xi_arr[s, :-1]
            dx_s = strip_xi_arr[s, 1:] - x0_s
            xb_s = x0_s + 0.25 * dx_s
            xc_s = xb_s + 0.5 * dx_s * claf[s]
            panels = s * n_chord + np.arange(n_chord)
            for points, fractions, H, ax, dd, hh in (
                    (a, xb_s, H_l, ax_l, d_l, h_l), (b, xb_s, H_r, ax_r, d_r, h_r),
                    (cp, xc_s, H_f, ax_f, point_angle[s], h_f)):
                selected = panels[fractions > hh]
                if selected.size and dd != 0.0:
                    points[selected] = _rotate_flap_points(points[selected], H, ax, dd)
            if mid_a is not None:
                # Turn the mean-surface nodes aft of the hinge, including
                # the separate fractions of nodes in a common node set.
                xm_s = np.empty(n_chord)
                x1_s = strip_xi_arr[s, 1:-1]
                xm_s[:-1] = 0.5 * (xb_s[:-1] + x1_s + 0.25 * (strip_xi_arr[s, 2:] - x1_s))
                xm_s[-1] = xb_s[-1] + 0.5 * dx_s[-1]
                for side, points, H, ax, dd in ((0, mid_a, H_l, ax_l, d_l), (1, mid_b, H_r, ax_r, d_r)):
                    xm_side = xm_s
                    if mid_frac is not None:
                        common = mid_frac[panels, side]
                        xm_side = np.where(np.isfinite(common), common, xm_s)
                    selected = panels[xm_side > edge_hinge[s, side]]
                    if selected.size and dd != 0.0:
                        points[selected] = _rotate_flap_points(points[selected], H, ax, dd)
            # A transition hinge can cross a panel. Turn the normal at
            # the same chord fraction as the control point.
            selected = panels[xc_s > h_f]
            if selected.size and d_f != 0.0:
                normal_bc[selected] = _rotate(normal_bc[selected], ax_f[None, :], d_f)
            # One leg can start ahead of its hinge and the other aft of
            # its hinge. Keep this topology also at zero deflection.
            for side, (hh, point) in enumerate(((h_l, H_l), (h_r, H_r))):
                for p_idx in panels[xb_s <= hh]:
                    leg_kinks[p_idx, side] = point
            # The surface edge arrays keep the reference geometry used by
            # the core-group rule.
            if d_l != 0.0:
                te_l[s:s + 1] = _rotate_flap_points(te_l[s:s + 1], H_l, ax_l, d_l)
            if d_r != 0.0:
                te_r[s:s + 1] = _rotate_flap_points(te_r[s:s + 1], H_r, ax_r, d_r)
        if flap_hinges:
            # An edge that a flap strip shares with a strip of a different
            # hinge has a different hinge point on the legs of the other
            # strip: a strip without a hinge (the outer edge of the join at
            # a side edge of a control) or a strip of a control with another
            # hinge fraction. The other strip can be the neighbour strip of
            # the same surface or the end strip of another surface whose end
            # edge is at the same place (a joined surface). On a leg chain
            # the legs of the two strips must pass through the same nodes,
            # so the hinge point is not a node of either strip at that edge:
            # the legs of both use the mean-surface node. On a symmetric
            # section the hinge point and the mean-surface node are on one
            # straight line and the legs coincide also with the hinge node.
            hinge_off = np.zeros((n_strips, 2), dtype=bool)
            for s in np.flatnonzero(np.isfinite(hinge_of)):
                for side, q in ((0, s - 1), (1, s + 1)):
                    if 0 <= q < n_strips and strip_surf[q] == strip_surf[s] and hinge_of[q] != hinge_of[s]:
                        hinge_off[s, side] = True
            for s, side, si in ends:
                if np.isnan(hinge_of[s]):
                    continue
                for q, jq, sq in ends:
                    if sq != si and hinge_of[q] != hinge_of[s] and (
                            met_ends.get((si, side)) == (sq, jq) or coincident(s, side, q, jq)):
                        hinge_off[s, side] = True
            # The edges with a common node set use the mean-surface nodes
            # of _common_leg_node_set, also at the hinge.
            if common_off is not None:
                hinge_off |= common_off
            rest = np.stack(undeflected[2:4], axis=1)
            slits = _open_slits(edge_hinge, angle, strip_surf, strip_joint, rest, np.stack([te_l, te_r], axis=1) - rest, width)
            _slit_notes(slits, strip_surf, le_l, le_r, surfaces, strip_flap_name_all, strip_flap_nominal_all,
                        mesh_warnings)
            flap_field = {"hinge": hinge_of, "angle": angle, "coef": coef, "built": built, "slits": slits,
                          "partner": partner, "far": far,
                          "strip_angle": strip_angle, "strip_coef": strip_coef,
                          "hinge_coverage": hinge_coverage,
                          "hinge_x_c": np.asarray(strip_flap_nominal_all, dtype=float),
                          "hinge_off": hinge_off}
            if strip_built:
                flap_field["strip_built"] = strip_built
            if holds:
                flap_field["point"] = {"angle": point_angle, "coef": point_coef, "built": point_built}
            if has_transition_seal:
                flap_field.update(edge_hinge=edge_hinge, far_hinge=far_hinge)
            if any(strip_crossing_all):
                flap_field["crossing"] = np.array(strip_crossing_all)

    if hinge_off is None and common_off is not None:
        hinge_off = common_off

    a_kink = b_kink = None
    leg_next = None
    chain_strips = np.flatnonzero(curved) if n_chord > 1 else np.zeros(0, dtype=np.int64)
    # Joints of different chords: the start of the wake legs and the leg nodes ahead of the common part. A control
    # that goes on across a joint of almost equal chords turns the edges there, and keeps the rules of equal chords.
    chord_ends = uneven = wake_run = None
    strip_core_group = core_groups(surfaces)[cat["surface"].astype(int)]
    if strip_joint.max(initial=-1) >= 0:
        chord_ends = strip_chord_ends(surfaces, n_strips)
        uneven = find_uneven_edges(turned_joints(strip_joint, flap_field), cat["surface"].astype(int), *chord_ends, strip_core_group)
    if uneven is not None and np.any(uneven.aft > 0.0):
        wake_run = wake_runs(np, uneven.joints(), *chord_ends)

    def leg_nodes(bound_l, bound_r, trailing_l, trailing_r, mid_l, mid_r) -> tuple:
        # The start of the wake legs, the first leg nodes and the chain flags of the panels.
        starts = np.stack([trailing_l, trailing_r], axis=1)
        if wake_run is not None:
            starts = starts + wake_run
        ends = starts[panel_strip, 0], starts[panel_strip, 1]
        nodes = None, None, None
        if leg_kinks or chain_strips.size:
            nodes = _leg_nodes(bound_l, bound_r, *ends, leg_kinks, chain_strips, n_chord, mid_l, mid_r, hinge_off)
        if uneven is not None:
            nodes = (*place_free_nodes(uneven, nodes[:2], (bound_l, bound_r), starts, chord_ends[0], curved, n_chord), nodes[2])
        return (*ends, *nodes)

    a_te, b_te, a_kink, b_kink, leg_next = leg_nodes(a, b, te_l, te_r, mid_a, mid_b)
    lattice = VortexLattice(
        collocation=collocation,
        n_chord=n_chord,
        a=a,
        b=b,
        a_te=a_te,
        b_te=b_te,
        cp=cp,
        normal_bc=normal_bc,
        panel_strip=panel_strip,
        panel_mirror=panel_mirror,
        panel_length=panel_length,
        strip_surface=cat["surface"].astype(int),
        le_left=le_l,
        le_right=le_r,
        te_left=te_l,
        te_right=te_r,
        qc_mid=qc_mid,
        dl=dl,
        chord=chord,
        twist=cat["twist"],
        width=width,
        area=area,
        chord_dir=cdir,
        normal=normal,
        normal_bc_strip=normal_bc_strip,
        a0=cat["a0"],
        alpha_L0=cat["aL0"],
        Cd0=cat["cd0"],
        Cm0=cat["cm0"],
        airfoils=airfoils,
        strip_mirror=strip_mirror,
        strip_is_right=cat["is_right"].astype(bool),
        eta=cat["eta"],
        cp_frac=cat["frac"],
        fixed_control_points=fixed,
        surfaces=surfaces,
        strip_core_group=strip_core_group,
        join_warnings=(near_miss_warnings(surfaces) + [note for note in (closed_note, follow_note) if note is not None]
                       + camber_warnings + offset_warnings),
        mesh_warnings=mesh_warnings,
        control_info=control_info,
        geometric_camber=geometric_camber,
        a_kink=a_kink,
        b_kink=b_kink,
        leg_next=leg_next,
        normal_bc_clean=(
            normal_bc_clean if normal_bc_clean is not None and np.any(normal_bc_clean != normal_bc) else None
        ),
        camber_fallback=camber_fallback,
        has_camber_offset=any(line is not None and np.any(line.z != 0.0)
                              for _, lines, _ in mean_surfaces for line in lines),
        camber_frames=camber_frames,
        control_edge_step=control_edge_steps(strip_ctrl_sig_all, [sf.strips for sf in surfaces], [
            (end_strip(*end), end[1], end_strip(*other), other[1]) for end, other in met_ends.items()]),
        strip_joint=strip_joint,
        flow_frac=None if flow_frac is cat["frac"] else flow_frac,
        wake_run=wake_run,
    )
    if uneven is not None:
        lattice.geom_cache["uneven_edges"] = uneven
    if camber_frames is not None:
        lattice.geom_cache["camber_frames"] = camber_frames
        lattice.geom_cache["mean_surfaces"] = mean_surfaces
    lattice.geom_cache["flap_hinges"] = flap_hinges
    # Keep the exact fractions for the adjoint and the ring control rig.
    # A sum of panel lengths can move a point across a hinge by round-off.
    if np.any(strip_xi_arr != xi):
        cache = flap_field if flap_field is not None else lattice.geom_cache
        cache["strip_xi"] = strip_xi_arr
    elif flap_field is not None:
        # An aligned grid needs only its spacing in a stored history.
        flap_field["chord_spacing"] = chord_spacing
    if mid_frac is not None:
        # Chord fractions [-] of the leg nodes of the common node sets
        # (_common_leg_node_set); the gradients rebuild the nodes from them.
        lattice.geom_cache["leg_mid_frac"] = mid_frac
        lattice.geom_cache["leg_mid_end"] = mid_end
    if leg_split:
        lattice.geom_cache["leg_split"] = np.array(leg_split, dtype=np.int64)
    if flap_field is not None:
        lattice.geom_cache["flap_field"] = flap_field
        # Bound points and control points before the flap turn (the linear
        # 2D section model of the viscous coupling uses them).
        lattice.geom_cache["flap_points_clean"] = (undeflected[0], undeflected[1], undeflected[4])
    check_overlaps(lattice)
    note = _joint_width_note(surfaces, width, joined_pairs)
    if note is not None:
        mesh_warnings.append(note)
        warnings.warn(note, RuntimeWarning, stacklevel=2)
    if collocation == "vlm":
        # The leg-force rules depend only on the mesh; their warnings join the
        # notes of every result of this lattice.
        from ventorum.aero.loads import leg_force_rules

        if flap_field is not None:
            # The rules of a lattice with chordwise controls come from the
            # lattice before the flap turn (the same topology). The legs of
            # two strips that turn about different lines separate a little
            # with the deflection; a rule from the deflected points would
            # change when the gap passes the join tolerance, and the loads
            # would jump.
            a0, b0, te_l0, te_r0, _ = undeflected
            mid0 = (None, None) if mid_undeflected is None else mid_undeflected
            a_te0, b_te0, a_k0, b_k0, next0 = leg_nodes(a0, b0, te_l0, te_r0, *mid0)
            flat = replace(lattice, a=a0, b=b0, a_te=a_te0, b_te=b_te0,
                           a_kink=a_k0, b_kink=b_k0, leg_next=next0, te_left=te_l0, te_right=te_r0,
                           geom_cache={})
            if uneven is not None:
                flat.geom_cache["uneven_edges"] = uneven
            normal, scale, kind = leg_force_rules(flat)
            # The rule normal of a leg on the flap (aft of the hinge) turns
            # with its edge node: only the velocity tangent to the deflected
            # surface acts there. The two strips at a node use the same turn.
            normal = normal.copy()
            n_p = panel_strip.size
            for s, turns in edge_turn.items():
                # Batch the former per-panel normal turns by segment row.
                # Rows 0, 1 run from the bound point to the first node.
                # Rows 2, 3 run from that node to the end of the leg.
                xb_s = strip_xi_arr[s, :-1] + 0.25 * np.diff(strip_xi_arr[s])
                for side, (ax, dd, hh) in enumerate(turns):
                    if dd == 0.0:
                        continue
                    forward = xb_s > hh
                    # On a chain the aft segment ends at the next bound
                    # point, or at the trailing edge on the last panel.
                    aft = np.append(forward[1:], True) if curved[s] else ~forward
                    for r, mask in ((side, forward), (side + 2, aft)):
                        indices = r * n_p + s * n_chord + np.flatnonzero(mask)
                        if indices.size:
                            normal[indices] = _rotate(normal[indices], ax[None, :], dd)
            lattice.geom_cache["leg_force_rules"] = (normal, scale, kind)
        else:
            leg_force_rules(lattice)
        if joined_ends:
            _blend_joint_legs(lattice, joined_ends, join_partners)
    if collocation == "vlm" and not lattice.fixed_control_points:
        # Flow tangency, the leg forces above and the fixed-point slope
        # correction use the swept normal. For the standard VLM the
        # remaining uses are section quantities. On a planar wing the
        # section span axis stays along y. Use the original quarter
        # chords to avoid round-off in their heights.
        for surface in surfaces:
            sl = surface.strips
            if surface.index not in displaced and np.all(surface.strip_span_def[:, 2] == 0.0):
                lattice.normal[sl] = cross3(cdir[sl], surface.strip_span_def)
    # The viscous panel method also builds its strip metadata here.
    # Trust uses the projected wing before deformation or control motion.
    refs = aircraft._auto_reference_values()
    lattice.geom_cache["main_aspect_ratio"] = refs["b_ref"] ** 2 / refs["S_ref"]
    if collocation == "vlm":
        from ventorum.core import _thick_wing

        lattice.geom_cache["thick_main_wing"] = _thick_wing.main_wing(aircraft, refs=refs)
    return lattice


#: Edge deflections [rad] below this value are round-off of the join
#: field (for example opposite deflections that cancel at an edge), not
#: an open slit.
_SLIT_ROUNDOFF_RAD = 1e-9

#: Smallest gap over the strip width [-] at a joint of two surfaces with equal
#: hinges and deflections that is an open slit. The edges of a joint that is
#: slightly off turn about two lines, and their gap is far below this value.
#: The error of the loads with this gap is below 0.1 %
#: (:func:`ventorum.core.trust._joint_slit_error`).
_SLIT_MIN_GAP = 0.01


class _OpenSlit(NamedTuple):
    """Two strip edges at one place whose trailing edges a deflection moves apart.

    Attributes
    ----------
    strip, side : int
        The first strip and its edge, 0 left and 1 right.
    other, other_side : int
        The second strip and its edge. At a joint it is on another surface.
    gap : float
        Gap of the trailing edges that the deflection opens, over the
        smaller strip width [-], or over the width of *other* at an inner
        edge.
    over : bool
        True when one of the two edges moves along the span of the other
        strip. Its trailing vortex then lies on the other surface. At an
        inner edge this is the edge of *strip*.
    inner : bool
        True at a joint with an inner edge of a surface, for example a fin
        below a tail.
    """

    strip: int
    side: int
    other: int
    other_side: int
    gap: float
    over: bool = False
    inner: bool = False


#: Smallest cosine [-] of the angle between the motion of a trailing edge and
#: the span direction of another surface at the joint for a trailing vortex
#: that lies on this surface (:attr:`_OpenSlit.over`). It is a code setting.
_SLIT_OVER_COSINE = 0.9


def _joint_gaps(strip_surface: np.ndarray, strip_joint: np.ndarray, rest: np.ndarray, turned: np.ndarray,
                width: np.ndarray) -> list[_OpenSlit]:
    """Return the gaps that a deflection opens at the joints of two surfaces.

    The parameters are those of :func:`_open_slits`. The result has all pairs
    of edges at a joint, also without a gap. At an inner edge of a surface,
    for example a fin below a tail, it has each pair in both directions. A
    joint can reach over a narrow strip, so an edge counts only with the
    nearest edges of the other surfaces.
    """
    edges = np.argwhere(strip_joint >= 0)
    number = strip_joint[edges[:, 0], edges[:, 1]]
    surface = strip_surface[edges[:, 0]]
    at_one_joint = number[:, None] == number
    inner = np.isin(number, number[np.any(np.triu(at_one_joint & (surface[:, None] == surface), 1), axis=1)])
    met = at_one_joint & (surface[:, None] != surface)
    place = rest[edges[:, 0], edges[:, 1]]
    apart = np.where(met, np.linalg.norm(place[:, None] - place, axis=-1), np.inf)
    nearest = apart.min(axis=1, initial=np.inf) + 1e-6
    met &= (apart <= nearest) | (apart <= nearest[:, None])
    met = np.where(inner[:, None], met, np.triu(met))

    def along(motion: np.ndarray, strip: int, side: int) -> bool:
        # The wake goes downstream, so compare the directions in the y-z plane.
        span = (rest[strip, 1 - side] - rest[strip, side])[1:]
        return bool(motion[1:] @ span > _SLIT_OVER_COSINE * np.linalg.norm(motion[1:]) * np.linalg.norm(span))

    out = []
    for i, k in zip(*np.nonzero(met)):
        (s, side), (q, jq) = edges[i].tolist(), edges[k].tolist()
        motion = turned[s, side] - turned[q, jq]
        gap = float(np.linalg.norm(motion))
        if inner[i]:
            out.append(_OpenSlit(s, side, q, jq, gap / float(width[q]), along(motion, q, jq), True))
        else:
            out.append(_OpenSlit(s, side, q, jq, gap / float(min(width[s], width[q])), along(motion, q, jq) or along(-motion, s, side)))
    return out


def _joint_slits(lattice: VortexLattice, te_left: np.ndarray, te_right: np.ndarray) -> list[_OpenSlit]:
    """Return the slits at the joints of two surfaces for moved trailing edges.

    Parameters
    ----------
    lattice : VortexLattice
        The lattice.
    te_left, te_right : numpy.ndarray
        Trailing-edge points of the strips in the axes of the lattice after a
        motion of the controls [m], shape (n_strips, 3).

    Returns
    -------
    list of _OpenSlit
        All pairs of edges at the joints, also without a gap.
    """
    if lattice.strip_joint.max(initial=-1) < 0:
        return []
    # The surface edges keep the geometry before the flap turn.
    rest = np.stack([np.concatenate([surface.edge_te[part] for surface in lattice.surfaces])
                     for part in (slice(None, -1), slice(1, None))], axis=1)
    return _joint_gaps(np.asarray(lattice.strip_surface), lattice.strip_joint, rest,
                       np.stack([te_left, te_right], axis=1) - rest, lattice.width)


def _open_slits(edge_hinge: np.ndarray, angle: np.ndarray, strip_surface: np.ndarray, strip_joint: np.ndarray,
                rest: np.ndarray, turned: np.ndarray, width: np.ndarray) -> list[_OpenSlit]:
    """Return the deflected strip edges that are an open slit.

    At an edge between two strips with different hinges (a control and a
    strip without a hinge, or two controls with different hinge fractions),
    or at a surface joint, the two strips turn their edge nodes about
    different hinge lines or by different angles. When a side of such an
    edge has a deflection, the deflected surfaces do not meet there. Two
    surfaces at an angle can also turn by one angle about different lines.

    Parameters
    ----------
    edge_hinge : numpy.ndarray
        Effective hinge fraction [-] at the left and the right edge of each
        strip, NaN for no hinge, shape (n_strips, 2).
    angle : numpy.ndarray
        Deflection [rad] of the left and right edge node of each strip,
        shape (n_strips, 2).
    strip_surface : numpy.ndarray
        Surface index of each strip, shape (n_strips,).
    strip_joint : numpy.ndarray
        Joint number of each strip edge (``VortexLattice.strip_joint``).
    rest : numpy.ndarray
        Trailing-edge points at the two edges of each strip before the
        deflection [m], shape (n_strips, 2, 3).
    turned : numpy.ndarray
        Displacement [m] of these points by the deflection.
    width : numpy.ndarray
        Strip widths [m], shape (n_strips,).

    Returns
    -------
    list of _OpenSlit
        The pairs of edges.
    """
    same = np.flatnonzero(strip_surface[:-1] == strip_surface[1:])
    gaps = np.linalg.norm(turned[same, 1] - turned[same + 1, 0], axis=1) / np.minimum(width[same], width[same + 1])
    pairs = [_OpenSlit(int(s), 1, int(s) + 1, 0, float(gap)) for s, gap in zip(same, gaps)]
    found = []
    for slit in pairs + _joint_gaps(strip_surface, strip_joint, rest, turned, width):
        s, side, q, jq, gap = slit[:5]
        h_s, h_q = edge_hinge[s, side], edge_hinge[q, jq]
        if np.isnan(h_s) and np.isnan(h_q):
            continue
        d_s, d_q = float(angle[s, side]), float(angle[q, jq])
        # NaN compares unequal: a strip without a hinge differs from a control.
        opened = not (h_s == h_q) and max(abs(d_s), abs(d_q)) > _SLIT_ROUNDOFF_RAD
        if strip_surface[s] != strip_surface[q]:
            # The strips of the two surfaces can run in opposite directions. Then the
            # edges meet with opposite angles.
            opened = (opened or abs(d_s - d_q) > _SLIT_ROUNDOFF_RAD) and gap > _SLIT_ROUNDOFF_RAD
            opened = opened or gap > _SLIT_MIN_GAP
        if opened:
            found.append(slit)
    return found


def _slit_notes(
    slits: list[_OpenSlit],
    strip_surf: np.ndarray,
    le_l: np.ndarray,
    le_r: np.ndarray,
    surfaces: list[SurfaceSlice],
    names: list[str | None],
    hinges: list[float],
    notes: list[str],
) -> None:
    """Add a note for each deflected strip edge that is an open slit.

    The edge is an open slit of about 2e-2 to 4e-2 chord. The flap increment
    does not converge with the spanwise mesh at that edge, unless narrower
    strips give a gap between two controls a strip of its own. The note names
    the edge. The trust score of a result has the penalty ``joint_slit`` for
    the slits at the joints of two surfaces
    (:func:`ventorum.core.trust._joint_slit_error`). The side edges of a control
    inside one surface are sealed by the joins (see
    :class:`ventorum.geometry.controls.ControlJoinField`) and get no note.

    Parameters
    ----------
    slits : list of _OpenSlit
        The edges of :func:`_open_slits`.
    strip_surf : numpy.ndarray
        Surface index of each strip, shape (n_strips,).
    le_l, le_r : numpy.ndarray
        Leading-edge points of the strip edges [m], shape (n_strips, 3).
    surfaces : list of SurfaceSlice
        The surfaces of the lattice.
    names : list of str or None
        Name of the control whose hinge each strip takes, or None.
    hinges : list of float
        Hinge fraction [-] of that control as defined (NaN for none).
    notes : list of str
        The function appends the notes here and issues each as a
        RuntimeWarning.
    """
    def label(s: int) -> str:
        if names[s] is None:
            return "a strip without a control"
        return f"control {names[s]!r} (hinge x/c = {float(hinges[s]):.4g})"

    found: dict[tuple[str, str, str, bool], list[float]] = {}
    for s, side, q, *_ in slits:
        joint = bool(strip_surf[s] != strip_surf[q])
        where = " and ".join(dict.fromkeys(surfaces[int(strip_surf[x])].name for x in (s, q)))
        first, second = sorted((label(s), label(q)))
        y = float((le_l, le_r)[side][s][1])
        found.setdefault((where, first, second, joint), []).append(y)
    for (where, first, second, joint), ys in found.items():
        place = "surface joint" if joint else "strip edge"
        at = ", ".join(dict.fromkeys(f"{y:.4g}" for y in sorted(ys)))
        msg = (f"[{where}] the deflected {place} between {first} and {second} at y = {at} m is an open "
               "slit: the two sides turn about different hinge lines or by different angles, so the "
               "deflected surfaces do not meet there. The flap increment does not converge with the "
               "spanwise mesh at that edge, unless narrower strips give a gap between two controls a "
               "strip of its own.")
        notes.append(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=3)


def _common_leg_node_set(
    a: np.ndarray,
    b: np.ndarray,
    mid_a: np.ndarray,
    mid_b: np.ndarray,
    te_l: np.ndarray,
    te_r: np.ndarray,
    le_l: np.ndarray,
    le_r: np.ndarray,
    strip_xi: np.ndarray,
    curved: np.ndarray,
    strip_surf: np.ndarray,
    surfaces: list[SurfaceSlice],
    chord: np.ndarray,
    split: list[tuple[int, int, int, int]],
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Put a common node set on the legs at the strip edges where the chordwise nodes of the two strips differ.

    A fitted hinge grid (see :func:`_fit_hinges`) can give the
    control strips (and the strips of the joins at their side edges) other
    chordwise nodes than their neighbours. On a cambered strip the legs
    follow the mean surface through the bound points of the strip (see
    :func:`_leg_nodes`), so at an edge between a strip with a moved node and
    a strip without one the two legs do not coincide. The velocity of one
    leg at the other then grows as the spanwise mesh gets finer, and the
    leg forces do not converge. At such an edge (two strips of one surface,
    or the coincident end edges of two joined surfaces) the legs of both
    strips use one common node set (see :func:`_common_edge_plan`): this
    function sets the mean-surface nodes ``mid_a``, ``mid_b`` of the panels
    on that edge. The bound points do not move, and the other edges do not
    change. All points are before the flap turn.

    Parameters
    ----------
    a, b : numpy.ndarray
        Bound points of the panels [m], shape (n_panels, 3).
    mid_a, mid_b : numpy.ndarray
        Mean-surface leg nodes of the panels [m], shape (n_panels, 3). The
        function changes them in place.
    te_l, te_r : numpy.ndarray
        Trailing-edge points of the strip edges [m], shape (n_strips, 3).
    le_l, le_r : numpy.ndarray
        Leading-edge points of the strip edges [m], shape (n_strips, 3).
    strip_xi : numpy.ndarray
        Chordwise nodes of each strip [-], shape (n_strips, n_chord + 1).
    curved : numpy.ndarray
        Strips whose legs follow the mean surface (leg chains), shape
        (n_strips,) bool.
    strip_surf : numpy.ndarray
        Surface index of each strip, shape (n_strips,).
    surfaces : list of SurfaceSlice
        The surfaces of the lattice.
    chord : numpy.ndarray
        Strip chords [m], shape (n_strips,).
    split : list of tuple
        The function adds the edges ``(strip, side, other strip, other
        side)``, in both directions, where one node per leg segment cannot
        hold the common node set and the legs are off the chord line. These
        edges keep their nodes. Legs on the chord line coincide as lines.

    Returns
    -------
    mid_frac : numpy.ndarray or None
        Chord fraction [-] of each changed node, left and right edge of
        each panel, shape (n_panels, 2); NaN where the node did not change.
        None when no node changed.
    common_off : numpy.ndarray or None
        The changed strip edges (left, right), shape (n_strips, 2) bool;
        None when no node changed.
    mid_end : numpy.ndarray or None
        The changed nodes that are the end of their segment (a straight
        leg), shape (n_panels, 2) bool; None when no node changed.
    """
    n_s, n_chord = strip_xi.shape[0], strip_xi.shape[1] - 1
    xb = strip_xi[:, :-1] + 0.25 * np.diff(strip_xi, axis=1)
    pairs: list[tuple[int, int, int, int]] = []
    for s in range(n_s - 1):
        if strip_surf[s] == strip_surf[s + 1]:
            pairs.append((s, 1, s + 1, 0))
    ends = []
    for si, sl in enumerate(surfaces):
        if sl.strips.stop > sl.strips.start:
            ends += [(sl.strips.start, 0, si), (sl.strips.stop - 1, 1, si)]
    for i, (s, side, si) in enumerate(ends):
        for q, jq, sq in ends[i + 1:]:
            if sq == si:
                continue
            tol = 1e-9 * max(1.0, float(chord[s]))
            if (np.max(np.abs((le_l, le_r)[jq][q] - (le_l, le_r)[side][s])) <= tol
                    and np.max(np.abs((te_l, te_r)[jq][q] - (te_l, te_r)[side][s])) <= tol):
                pairs.append((s, side, q, jq))
    mid_frac = np.full((a.shape[0], 2), np.nan)
    mid_end = np.zeros((a.shape[0], 2), dtype=bool)
    common_off = np.zeros((n_s, 2), dtype=bool)
    # Plan every edge first: the plans read the nodes before any change.
    plans = []
    for s, side, q, jq in pairs:
        if not (curved[s] and curved[q]):
            continue
        if float(np.max(np.abs(xb[s] - xb[q]))) <= _COMMON_NODE_TOL:
            continue
        plan_s = _common_edge_plan(xb[s], xb[q])
        plan_q = _common_edge_plan(xb[q], xb[s])
        if plan_s is None or plan_q is None:
            p, le, te = s * n_chord + np.arange(n_chord), (le_l, le_r)[side][s], (te_l, te_r)[side][s]
            points = np.vstack(((a, b)[side][p], (mid_a, mid_b)[side][p])) - le
            off = np.linalg.norm(np.cross(points, te - le), axis=1) / np.linalg.norm(te - le)
            if np.max(off) > 1e-9 * float(chord[s]):
                split += [(s, side, q, jq), (q, jq, s, side)]
            continue
        plans.append((s, side, q, jq, plan_s))
        plans.append((q, jq, s, side, plan_q))
    if not plans:
        return None, None, None
    new_nodes = []
    for s, side, q, jq, plan in plans:
        own, other = (a, b)[side], (a, b)[jq]
        te = (te_l, te_r)[side]
        for k, (kind, j) in enumerate(plan):
            p = s * n_chord + k
            if kind == "other":
                new_nodes.append((p, side, other[q * n_chord + j].copy(), float(xb[q, j])))
            elif kind == "end":
                if k + 1 < n_chord:
                    new_nodes.append((p, side, own[p + 1].copy(), float(xb[s, k + 1])))
                else:
                    new_nodes.append((p, side, te[s].copy(), 1.0))
                mid_end[p, side] = True
        common_off[s, side] = True
    for p, side, node, f in new_nodes:
        (mid_a, mid_b)[side][p] = node
        mid_frac[p, side] = f
    return mid_frac, common_off, mid_end


def _leg_nodes(
    a: np.ndarray,
    b: np.ndarray,
    a_te: np.ndarray,
    b_te: np.ndarray,
    hinge_nodes: dict,
    chain_strips: np.ndarray,
    n_chord: int,
    mid_a: np.ndarray | None = None,
    mid_b: np.ndarray | None = None,
    hinge_off: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Return the first leg nodes and the chain flags of the panels (see ``VortexLattice.leg_next``).

    One mechanism gives the hinge nodes of the chordwise flaps and the nodes
    of the mean surface: the legs of a panel pass through the nodes of its
    strip edge, in chordwise order, to the trailing edge. On a strip with
    geometric camber the nodes are the bound points of the panels aft of it,
    one mean-surface node between each two bound points (at the middle chord
    fraction), one mean-surface node between the last bound point and the
    trailing edge (half a panel length aft of the bound point, the middle
    chord fraction to the bound point that a next panel of the same length
    would have; the legs of the last panel then pass at the chord fraction
    of its control point when CLAF = 1) and the
    hinge point of a flap; on a strip without a mean line only the hinge
    point. Where the hinge point lies between two bound points (or between
    the last bound point and the trailing edge), it is the node between
    them (one node per segment pair). The
    two strips at an edge must have the same nodes there, so that their
    legs coincide. Thus on a leg chain the hinge point is not a node at an
    edge that the flap strip shares with a strip of a different hinge (no
    hinge or another hinge fraction, on the same surface or on a joined
    surface; *hinge_off*); the mean-surface node is the node there, as on
    the other strip. At an edge where the chordwise nodes of the two strips
    differ (a hinge that moves a node), the mean-surface nodes of both
    strips are the nodes of one common node set (see
    :func:`_common_leg_node_set`), and *hinge_off* is True there too.

    Parameters
    ----------
    a, b : numpy.ndarray
        Bound points of the panels [m], shape (n_panels, 3), after the flap
        turn.
    a_te, b_te : numpy.ndarray
        Trailing-edge points of the panels [m], shape (n_panels, 3).
    hinge_nodes : dict
        Map from (panel index, side) to the hinge point [m] for each leg
        whose bound point is at or ahead of the hinge on that edge.
    chain_strips : numpy.ndarray
        Strips with geometric camber.
    n_chord : int
        Chordwise panels per strip.
    mid_a, mid_b : numpy.ndarray or None
        Mean-surface nodes [m], shape (n_panels, 3), between the bound points
        of each panel and of the next panel of its strip (on the last panel
        of a strip: between its bound point and the trailing edge), after
        the flap turn; None to use the bound point of the next panel as the
        node and no node on the last panel.
    hinge_off : numpy.ndarray or None
        Strip edges whose hinge point is not a node of a leg chain (also the
        edges with a common node set), shape (n_strips, 2) bool (left and
        right edge); None for none.

    Returns
    -------
    a_kink, b_kink : numpy.ndarray
        First node of each leg after the bound point [m], shape (n_panels, 3).
    leg_next : numpy.ndarray or None
        Chain flags, shape (n_panels,), or None without chains.
    """
    a_kink = a_te.copy()
    b_kink = b_te.copy()
    for (p_idx, side), point in hinge_nodes.items():
        (a_kink, b_kink)[side][p_idx] = point
    if chain_strips.size == 0:
        return a_kink, b_kink, None
    leg_next = np.zeros(a.shape[0], dtype=bool)
    for s in chain_strips:
        for k in range(n_chord):
            p = int(s) * n_chord + k
            last = k == n_chord - 1
            if last and mid_a is None:
                break
            leg_next[p] = not last
            # The hinge point is a node of this leg only if it lies between
            # the bound points of this panel and of the next one (on the
            # last panel: between its bound point and the trailing edge).
            for side, (nodes, bound, mid) in enumerate(((a_kink, a, mid_a), (b_kink, b, mid_b))):
                hinge = (p, side) in hinge_nodes and (last or (p + 1, side) not in hinge_nodes)
                if not hinge or (hinge_off is not None and hinge_off[s, side]):
                    nodes[p] = bound[p + 1] if mid is None else mid[p]
    return a_kink, b_kink, leg_next


# ═══════════════════════════════════════════════════════════════════════════════
# Strip-level view (for plots and the older DiscretizedSurface API)
# ═══════════════════════════════════════════════════════════════════════════════

def lattice_to_discretized(
    lattice: VortexLattice,
    point_map: Any = None,
    vector_map: Any = None,
    half_mesh: bool = False,
) -> list:
    """One :class:`DiscretizedSurface` per surface, at strip level.

    Parameters
    ----------
    point_map, vector_map : callables or None
        Optional maps applied to points ``(n, 3) -> (n, 3)`` and to direction
        vectors (for example a change of frame for plots).
    half_mesh : bool
        Keep only the right half of symmetric surfaces.
    """
    from ventorum.core.datatypes import DiscretizedSurface

    pm = point_map or (lambda p: p)
    vm = vector_map or (lambda v: v)
    out = []
    for surf in lattice.surfaces:
        sl = surf.strips
        idx = np.arange(sl.start, sl.stop)
        edge_le, edge_te = surf.edge_le, surf.edge_te
        if half_mesh and surf.is_symmetric:
            keep = lattice.strip_is_right[idx]
            first = int(np.argmax(keep))
            idx = idx[keep]
            edge_le = edge_le[first:]
            edge_te = edge_te[first:]
        nodes_qc = edge_le + 0.25 * (edge_te - edge_le)
        frac = lattice.control_frac[idx][:, None]
        cp_l = lattice.le_left[idx] + 0.75 * (lattice.te_left[idx] - lattice.le_left[idx])
        cp_r = lattice.le_right[idx] + 0.75 * (lattice.te_right[idx] - lattice.le_right[idx])
        qc_l = lattice.le_left[idx] + 0.25 * (lattice.te_left[idx] - lattice.le_left[idx])
        qc_r = lattice.le_right[idx] + 0.25 * (lattice.te_right[idx] - lattice.le_right[idx])
        afs = [lattice.airfoils[i] for i in idx]
        groups: dict[int, tuple[Any, list[int]]] = {}
        for k, af in enumerate(afs):
            groups.setdefault(id(af), (af, []))[1].append(k)
        airfoil_groups = [(af, np.asarray(ks, dtype=int)) for af, ks in groups.values()]
        has_profile = any(
            (not isinstance(af, LinearAirfoil)) or af.Cd0 > 0.0 for af in afs
        )
        out.append(DiscretizedSurface(
            nodes_qc=pm(nodes_qc),
            control_points=pm(cp_l + frac * (cp_r - cp_l)),
            normals=vm(lattice.normal[idx]),
            y_panels=lattice.cp[idx * lattice.n_chord][:, 1] if not point_map else pm(qc_l + frac * (qc_r - qc_l))[:, 1],
            dy_panels=lattice.width[idx].copy(),
            chords=lattice.chord[idx].copy(),
            twists=lattice.twist[idx].copy(),
            airfoils=afs,
            surface_name=surf.name,
            surface_index=surf.index,
            panel_centers_qc=pm(qc_l + frac * (qc_r - qc_l)),
            has_profile_drag=bool(has_profile),
            airfoil_groups=airfoil_groups,
            is_half_mesh=bool(half_mesh and surf.is_symmetric),
            nodes_le=pm(edge_le),
            nodes_te=pm(edge_te),
        ))
    return out
