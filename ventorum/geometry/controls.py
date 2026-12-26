# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Hinged control surfaces: thin-airfoil theory and input validation.

This module provides the aerodynamic effectiveness factor and pitching-moment
derivative of a hinged flap from thin-airfoil theory, constructs deflected
airfoil models for lifting-line solvers, and validates control surface inputs.

References
----------
H. Glauert, The Elements of Aerofoil and Airscrew Theory, Cambridge
University Press, 1926, chapter VII.
H. Glauert, "Theoretical relationships for an aerofoil with hinged flap",
Aeronautical Research Committee, R&M 1095, 1927.
J. Katz and A. Plotkin, Low-Speed Aerodynamics, 2nd ed., Cambridge
University Press, 2001.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import math

import numpy as np

from ventorum.core.datatypes import (
    AirfoilType,
    ControlSurface,
    LiftingSurface,
    LinearAirfoil,
    TabulatedAirfoil,
)

__all__ = [
    "flap_effectiveness",
    "flap_moment_derivative",
    "hinge_moment_derivatives",
    "deflected_airfoil",
    "validate_controls",
    "CONTROL_JOIN",
    "MAX_CONTROL_DEFLECTION_DEG",
    "ControlJoinField",
    "JoinEnd",
]

#: Spanwise width of the join of a chordwise control at its side edge, as a
#: fraction of the local chord [-]. The value is the default transition of
#: the 3D panel method (``ventorum.panel3d.mesh.CONTROL_TRANSITION``), so
#: both models seal the side edge with the same geometry.
CONTROL_JOIN = 0.2

#: Largest magnitude of a control deflection [deg]: of a built deflection
#: (:func:`validate_controls`) and of a commanded deflection of the time
#: marches.
MAX_CONTROL_DEFLECTION_DEG = 30.0


def flap_effectiveness(hinge_x_c: float) -> float:
    """Compute the flap effectiveness factor tau from thin-airfoil theory.

    The factor gives the change in zero-lift angle of attack per unit flap
    deflection: tau = -d(alpha_L0) / d(delta) = (dCl/ddelta) / (dCl/dalpha).

    Parameters
    ----------
    hinge_x_c : float
        Hinge chordwise position as a fraction of local chord from the
        leading edge [-], in [0, 1].

    Returns
    -------
    float
        Flap effectiveness factor tau [-].

    References
    ----------
    H. Glauert, The Elements of Aerofoil and Airscrew Theory, Cambridge
    University Press, 1926.
    J. Katz and A. Plotkin, Low-Speed Aerodynamics, 2nd ed., Cambridge
    University Press, 2001.
    """
    h = float(hinge_x_c)
    if h <= 0.0:
        return 1.0
    if h >= 1.0:
        return 0.0
    theta_h = float(np.arccos(np.clip(1.0 - 2.0 * h, -1.0, 1.0)))
    return float(1.0 - (theta_h - np.sin(theta_h)) / np.pi)


def flap_moment_derivative(hinge_x_c: float) -> float:
    """Compute the section pitching-moment derivative dCm_c/4 / d(delta).

    The derivative gives the rate of change of section pitching moment about
    the quarter chord with flap deflection from thin-airfoil theory [1/rad].

    Parameters
    ----------
    hinge_x_c : float
        Hinge chordwise position as a fraction of local chord from the
        leading edge [-], in [0, 1].

    Returns
    -------
    float
        Pitching-moment derivative dCm/ddelta about the quarter chord [1/rad]
        (negative).

    References
    ----------
    H. Glauert, The Elements of Aerofoil and Airscrew Theory, Cambridge
    University Press, 1926.
    J. Katz and A. Plotkin, Low-Speed Aerodynamics, 2nd ed., Cambridge
    University Press, 2001.
    """
    h = float(hinge_x_c)
    if h <= 0.0 or h >= 1.0:
        return 0.0
    theta_h = float(np.arccos(np.clip(1.0 - 2.0 * h, -1.0, 1.0)))
    return float(-0.5 * np.sin(theta_h) * (1.0 - np.cos(theta_h)))


def hinge_moment_derivatives(hinge_x_c: float) -> tuple[float, float]:
    """Compute the section hinge-moment derivatives of a plain flap from thin-airfoil theory.

    The section hinge moment of a flap aft of ``x/c = hinge_x_c`` is
    ``Ch = Ch_alpha * alpha + Ch_delta * delta``, with ``alpha`` the angle of
    attack of the flat plate ahead of the hinge and ``delta`` the flap
    deflection. The hinge moment is about the hinge line, positive when it
    tends to increase the deflection (trailing edge down). The coefficient is
    ``Ch = H' / (q c_f^2)``, with ``H'`` the hinge moment per unit span
    [N m/m], ``q`` the dynamic pressure [Pa] and ``c_f = (1 - hinge_x_c) c``
    the flap chord [m].

    With ``x/c = (1 - cos(theta)) / 2``, ``theta_h = arccos(1 - 2 hinge_x_c)``
    and ``E = 1 - hinge_x_c``, the integral of the thin-airfoil load
    (Glauert's series) times the arm aft of the hinge gives::

        Ch_alpha = -((pi - theta_h) (cos(theta_h) - 1/2)
                     + sin(theta_h) (1 - cos(theta_h) / 2)) / E^2
        Ch_delta = (1 - theta_h / pi) Ch_alpha
                   - sin(theta_h) ((pi - theta_h) cos(theta_h) + sin(theta_h)) / (2 pi E^2)

    The first term of ``Ch_delta`` is the load of the flat plate at the
    angle ``(1 - theta_h / pi) delta``; the second is the load of the
    flap series terms (a logarithmic load at the hinge). At ``hinge_x_c -> 0``
    both derivatives go to ``-pi/2`` (moment of a flat plate about its
    leading edge). At ``hinge_x_c -> 1``, ``Ch_alpha -> 0`` and
    ``Ch_delta -> -8 / (3 pi)``.

    Parameters
    ----------
    hinge_x_c : float
        Hinge chordwise position as a fraction of local chord from the
        leading edge [-], in (0, 1).

    Returns
    -------
    tuple of float
        ``(Ch_alpha, Ch_delta)`` [1/rad], both negative.

    Raises
    ------
    ValueError
        If *hinge_x_c* is not in the open interval (0, 1).

    References
    ----------
    H. Glauert, The Elements of Aerofoil and Airscrew Theory, Cambridge
    University Press, 1926, chapter VII: thin-airfoil theory and the Fourier
    series of the load of a cambered (flapped) section.
    H. Glauert, "Theoretical relationships for an aerofoil with hinged
    flap", Aeronautical Research Committee, R&M 1095, 1927: the hinge
    moment of a hinged flap (``Ch_alpha`` is twice his ``b_1``, equation
    14, because his coefficients use ``rho V^2``).
    """
    h = float(hinge_x_c)
    if not (0.0 < h < 1.0):
        raise ValueError(f"hinge_x_c must satisfy 0 < hinge_x_c < 1, got {hinge_x_c}.")
    theta_h = float(np.arccos(1.0 - 2.0 * h))
    c, s = float(np.cos(theta_h)), float(np.sin(theta_h))
    e2 = (1.0 - h) ** 2
    ch_alpha = -((np.pi - theta_h) * (c - 0.5) + s * (1.0 - 0.5 * c)) / e2
    ch_delta = (1.0 - theta_h / np.pi) * ch_alpha - s * ((np.pi - theta_h) * c + s) / (2.0 * np.pi * e2)
    return float(ch_alpha), float(ch_delta)


def deflected_airfoil(airfoil: AirfoilType, delta: float, hinge_x_c: float) -> AirfoilType:
    """Construct an airfoil model for a strip with a deflected flap.

    The thin-airfoil theory of a hinged flap gives the lift change as a
    shift of the angle of attack by ``tau * delta`` and a pitching-moment
    change ``dCm_ddelta * delta`` about the quarter chord. The deflected
    airfoil is

    - ``Cl_new(alpha) = Cl(alpha + tau * delta)``,
    - ``Cd_new(alpha) = Cd(alpha + tau * delta)``,
    - ``Cm_new(alpha) = Cm(alpha + tau * delta) + dCm_ddelta * delta``,

    with ``tau = flap_effectiveness(hinge_x_c)`` and
    ``dCm_ddelta = flap_moment_derivative(hinge_x_c)``.

    For a ``TabulatedAirfoil`` the new table has the angles
    ``alpha - tau * delta``, the same Cl and Cd rows, and the Cm rows plus
    ``dCm_ddelta * delta``. Thus the Cm of the section follows the shifted
    lift curve, also in stall: at a given angle of the base table, the
    deflected section has the same Cl and its Cm changes by
    ``dCm_ddelta * delta`` only. The angle range of the table also moves by
    ``-tau * delta``. A table without Cm data gets
    ``Cm_new = dCm_ddelta * delta`` at every angle. The shift keeps the
    order of the angles, so the new table keeps the gap mask
    (:attr:`ventorum.core.datatypes.TabulatedAirfoil.gap_mask`) and the
    two-solution rating
    (:attr:`ventorum.core.datatypes.TabulatedAirfoil.two_solution_rating`)
    of the base table, on the same rows.

    For a ``LinearAirfoil``, Cm and Cd do not change with the angle, so the
    same rule gives ``alpha_L0_new = alpha_L0 - tau * delta`` and
    ``Cm0_new = Cm0 + dCm_ddelta * delta``. The lift slope ``a0`` and
    ``Cd0`` do not change.

    A tabulated polar keeps its fitted ``a0`` [1/rad], even when its
    angle range has no zero-lift crossing. Its fitted ``alpha_L0`` [rad]
    shifts by the same angle as the curve. Circulation lift, when present,
    shifts with pressure lift and is copied into the new polar. A
    ``CompletedPolar`` (post-stall completion) stays a ``CompletedPolar``
    with the same point labels and source text at the shifted angles.

    Parameters
    ----------
    airfoil : AirfoilType
        Base airfoil model (LinearAirfoil or TabulatedAirfoil).
    delta : float
        Flap deflection angle [rad], positive trailing edge down.
    hinge_x_c : float
        Hinge chordwise position as a fraction of local chord [-].

    Returns
    -------
    AirfoilType
        Deflected airfoil model, a new object. The function returns the
        same object if ``delta == 0.0``. It does not change *airfoil*.

    References
    ----------
    H. Glauert, The Elements of Aerofoil and Airscrew Theory, Cambridge
    University Press, 1926.
    J. Katz and A. Plotkin, Low-Speed Aerodynamics, 2nd ed., Cambridge
    University Press, 2001.
    """
    if delta == 0.0:
        return airfoil

    tau = flap_effectiveness(hinge_x_c)
    dCm_ddelta = flap_moment_derivative(hinge_x_c)

    if isinstance(airfoil, LinearAirfoil):
        return LinearAirfoil(
            name=f"{airfoil.name} (deflected)",
            a0=airfoil.a0,
            alpha_L0=float(airfoil.alpha_L0 - tau * delta),
            Cd0=airfoil.Cd0,
            Cm0=float(airfoil.Cm0 + dCm_ddelta * delta),
        )
    if isinstance(airfoil, TabulatedAirfoil):
        alpha = np.asarray(airfoil.alpha, dtype=float)
        cl = np.asarray(airfoil.Cl_data, dtype=float).copy()
        cd = np.asarray(airfoil.Cd_data, dtype=float).copy()
        alpha_new = alpha - tau * delta
        if airfoil.Cm_data is not None:
            cm_new = np.asarray(airfoil.Cm_data, dtype=float) + dCm_ddelta * delta
        else:
            cm_new = np.full_like(alpha, dCm_ddelta * delta)
        fields = dict(
            name=f"{airfoil.name} (deflected)",
            alpha=alpha_new,
            Cl_data=cl,
            Cd_data=cd,
            Cm_data=cm_new,
            Re=airfoil.Re,
            Cl_circulation_data=(None if airfoil.Cl_circulation_data is None else
                                 np.array(airfoil.Cl_circulation_data, dtype=float)),
            gap_mask=None if airfoil.gap_mask is None else np.array(airfoil.gap_mask, dtype=bool),
            # The shift keeps the row order: the two-solution rating stays on its row.
            two_solution_rating=(None if airfoil.two_solution_rating is None
                                 else np.array(airfoil.two_solution_rating, dtype=object)),
            h_over_c=airfoil.h_over_c,
        )
        # A local import: the polar module is not needed for other tables.
        from ventorum.aero.polars import CompletedPolar

        if isinstance(airfoil, CompletedPolar):
            # Keep the point labels and the source of a post-stall
            # completion. The shift keeps the order of the angles, so the
            # labels stay on the same points and the trust score finds them.
            shifted = dataclasses.replace(airfoil, completion_model=np.copy(airfoil.completion_model), **fields)
        else:
            shifted = TabulatedAirfoil(**fields)
        # The same curve uses the same fitted points, also without a zero crossing.
        shifted._cached_a0 = airfoil.a0
        shifted._cached_alpha_L0 = airfoil.alpha_L0 - tau * delta
        points = airfoil._linear_points()
        shifted._cached_points = points[0] - tau * delta, *points[1:]
        return shifted
    raise TypeError(f"Unsupported airfoil type: {type(airfoil)}")


def validate_controls(surface: LiftingSurface) -> None:
    """Refuse invalid controls on a lifting surface.

    Parameters
    ----------
    surface : LiftingSurface
        Surface whose controls are validated.

    Raises
    ------
    ValueError
        If any control on *surface* violates the physical or numerical limits,
        naming the surface, the control, and the offending field.
    """
    controls = getattr(surface, "controls", [])
    if not controls:
        return

    for c in controls:
        # 1. Names not empty
        if not isinstance(c.name, str) or not c.name.strip():
            raise ValueError(
                f"Surface {surface.name!r}, control {c.name!r}: field 'name' must not be empty."
            )

        # 2. Every value finite
        for field_name in ("eta_start", "eta_end", "hinge_x_c", "deflection"):
            val = getattr(c, field_name)
            if not np.isfinite(val):
                raise ValueError(
                    f"Surface {surface.name!r}, control {c.name!r}: field '{field_name}' must be finite, got {val}."
                )

        # 3. 0 <= eta_start < eta_end <= 1
        if c.eta_start < 0.0 or c.eta_start >= c.eta_end:
            raise ValueError(
                f"Surface {surface.name!r}, control {c.name!r}: field 'eta_start' must satisfy 0 <= eta_start < eta_end, got {c.eta_start}."
            )
        if c.eta_end > 1.0 or c.eta_end <= c.eta_start:
            raise ValueError(
                f"Surface {surface.name!r}, control {c.name!r}: field 'eta_end' must satisfy eta_start < eta_end <= 1, got {c.eta_end}."
            )

        # 4. 0 < hinge_x_c < 1
        if c.hinge_x_c <= 0.0 or c.hinge_x_c >= 1.0:
            raise ValueError(
                f"Surface {surface.name!r}, control {c.name!r}: field 'hinge_x_c' must satisfy 0 < hinge_x_c < 1, got {c.hinge_x_c}."
            )

        # 5. abs(deflection) <= radians(MAX_CONTROL_DEFLECTION_DEG)
        if abs(c.deflection) > np.radians(MAX_CONTROL_DEFLECTION_DEG) + 1e-12:
            raise ValueError(
                f"Surface {surface.name!r}, control {c.name!r}: field 'deflection' magnitude must be "
                f"<= {MAX_CONTROL_DEFLECTION_DEG:g} deg, got {np.degrees(c.deflection):.2f} deg."
            )

    # 6. Two controls of one surface must not overlap in span (they may touch)
    if len(controls) > 1:
        sorted_ctrls = sorted(controls, key=lambda ctrl: ctrl.eta_start)
        for i in range(len(sorted_ctrls) - 1):
            c1, c2 = sorted_ctrls[i], sorted_ctrls[i + 1]
            if c1.eta_end > c2.eta_start + 1e-9:
                raise ValueError(
                    f"Surface {surface.name!r}: controls {c1.name!r} and {c2.name!r} overlap in span "
                    f"({c1.eta_start}..{c1.eta_end} and {c2.eta_start}..{c2.eta_end}); "
                    f"field 'eta_end' of {c1.name!r} exceeds field 'eta_start' of {c2.name!r}."
                )


@dataclasses.dataclass(frozen=True)
class JoinEnd:
    """What a join meets past one end of a surface, at a joint with another surface.

    Attributes
    ----------
    control : ControlSurface or None
        The control that the other surface has at the joint, or None.
    sign : float
        Factor of its deflection in the axes of this surface [-]: the side
        sign, times -1 when the span directions of the two surfaces are
        opposite.
    room : float
        Length that a join can take on the other surface [m].
    """

    control: ControlSurface | None
    sign: float
    room: float


class ControlJoinField:
    """Spanwise deflection field of the chordwise controls of one surface.

    The vortex lattice deflects a chordwise control as geometry: the mean
    surface aft of the hinge turns about the hinge line. At a side edge of a
    control the deflection changes linearly over a join of spanwise length
    ``CONTROL_JOIN`` times the local chord, centred on the edge, so the
    deflected surface stays continuous (a sealed edge, as the transition of
    the 3D panel method). The join is a property of the geometry, not of
    the mesh: a node at span parameter ``eta`` gets the same deflection on
    every mesh.

    The rules of the join follow the 3D panel method
    (:func:`ventorum.panel3d.mesh._transition_edge_lists`): the join is not
    longer than the control; it does not reach past the root or the tip;
    and it shares the room to the next control edge with the join of that
    edge. A join also lies between two controls with different deflections
    (linear from one to the other), and at the root of a symmetric surface
    under an antisymmetric control (from -delta on the left to +delta on the
    right). The deflection is linear in the control deflections, so its
    derivative is a fixed coefficient per control.

    A join continues across a joint of two surfaces (*ends*). Each surface
    has its half of the join, so the two edges at the joint have one
    deflection, the mean of the two sides. A wing in two parts then has the
    deflected surface of the same wing as one surface.

    An edge on an inner edge of another surface is *held* there, for example
    the top edge of the rudder of a T-tail. The other surface cannot follow
    the deflection. So the nodes of the control go back to the undeflected
    edge over half of a join length, and the surfaces stay closed. The flow
    condition of the strips keeps the full deflection up to the edge: the
    rudder of a T-tail slides along the lower side of the tailplane, and it
    has its full angle there. This moves the vortices of the control by a
    small distance off its surface, as in the theory of small disturbances,
    where the flow condition of a surface holds on a plane near it (Katz and
    Plotkin 2001, chapter 4). A held edge without a control next to it only
    ends the joins beside it, so that they do not move it.

    At a shared mesh edge between two controls, the lattice uses the
    mean of their effective hinge fractions. A single gap strip uses
    the hinge of each neighbour at its corresponding endpoint. These
    hinges and their rotation axes do not depend on the deflections,
    also when one or both controls are neutral. The same rules hold across
    a joint of two surfaces (:meth:`seal_ends`). The lattice keeps each
    control's chordwise nodes and blends the angle across the join. This
    sealed-gap approximation is a Ventorum modelling choice, not a
    published method. It does not model the flow through a physical slot.
    The underlying vortex lattice follows Katz and Plotkin (2001).

    Parameters
    ----------
    controls : list of ControlSurface
        Controls of the surface (they do not overlap in span).
    kind : str
        ``"plain"`` (span parameter 0 to 1), ``"symmetric"`` (-1 to 1, the
        left half negative) or ``"mirror"`` (a left copy, -1 to 0).
    chord_of : callable
        Local chord [m] at a span parameter of the right half.
    rate_of : callable
        Length of the reference line [m] per unit span parameter.
    width : float
        Join length over the local chord [-].
    ends : tuple
        The :class:`JoinEnd` past the left and past the right end of the
        surface, or None where no join continues.
    held : sequence of float
        Signed span parameters [-] of the edges that the lattice joins with
        an edge of another surface, without the ends in *ends*.
    """

    _TOL = 1e-9

    def __init__(self, controls: list, kind: str, chord_of, rate_of, width: float = CONTROL_JOIN,
                 ends: tuple = (None, None), held: Sequence[float] = ()) -> None:
        self._chord_of = chord_of
        self._rate_of = rate_of
        self._width = width
        self.pieces = []
        for c in controls:
            e0, e1 = float(c.eta_start), float(c.eta_end)
            sgn_left = 1.0 if c.symmetric else -1.0
            if kind in ("plain", "symmetric"):
                self.pieces.append((e0, e1, c, 1.0))
            if kind in ("symmetric", "mirror"):
                self.pieces.append((-e1, -e0, c, sgn_left))
        self.lo = 0.0 if kind == "plain" else -1.0
        self.hi = 0.0 if kind == "mirror" else 1.0
        tol = self._TOL
        held = [float(b) for b in held]
        cuts = sorted({b for b in [*held, *(b for p in self.pieces for b in p[:2])] if self.lo + tol < b < self.hi - tol})
        merged: list[float] = []
        for b in cuts:
            if not merged or b - merged[-1] > tol:
                merged.append(b)
        self._cuts = list(merged)
        # Held edges without a control next to them: a join beside such an edge can take the whole room up to it.
        self._free = {b for b in [self.lo, *merged, self.hi] if any(abs(b - at) <= tol for at in held)
                      and self.piece(b - 10.0 * tol) is None and self.piece(b + 10.0 * tol) is None}
        # An end where a join continues on another surface is an edge as the others.
        beyond = [None if end is None or end.control is None else (0.0, math.inf, end.control, end.sign) for end in ends]
        open_ends = [end is not None or any(abs(b - at) <= tol for b in held) for end, at in zip(ends, (self.lo, self.hi))]
        if open_ends[0]:
            merged.insert(0, self.lo)
        if open_ends[1]:
            merged.append(self.hi)
        joins, self.holds = [], []
        for i, b in enumerate(merged):
            at_lo, at_hi = open_ends[0] and i == 0, open_ends[1] and i == len(merged) - 1
            left = beyond[0] if at_lo else self.piece(b - 10.0 * tol)
            right = beyond[1] if at_hi else self.piece(b + 10.0 * tol)
            hold = any(abs(b - at) <= tol for at in held)
            if (left is None and right is None) or (not hold and (
                    left is not None and right is not None and left[2] is right[2] and left[3] == right[3])):
                continue
            w = float(width) * float(chord_of(abs(b))) / max(float(rate_of(abs(b))), 1e-300)
            half = 0.5 * w
            # Not longer than each control next to the edge.
            for side in (left, right):
                if side is not None:
                    half = min(half, 0.5 * (side[1] - side[0]))
            # Up to the root or the tip the whole room is free, as up to a held
            # edge without a control; the room to another edge is shared with
            # the join of that edge.
            prev = merged[i - 1] if i > 0 else None
            nxt = merged[i + 1] if i + 1 < len(merged) else None
            if (at_lo or at_hi) and not hold:
                half = min(half, ends[1 if at_hi else 0].room / max(float(rate_of(abs(b))), 1e-300))
            if not at_lo:
                half = min(half, (b - self.lo) if prev is None else self._share(prev) * (b - prev))
            if not at_hi:
                half = min(half, (self.hi - b) if nxt is None else self._share(nxt) * (nxt - b))
            if half > tol:
                (self.holds if hold else joins).append((b, half, left, right))
        self.joins = joins

    def _share(self, edge: float) -> float:
        """Return the share [-] of the room up to *edge* that a join can take."""
        return 1.0 if edge in self._free else 0.5

    def end_piece(self, side: int):
        """Return the piece of :meth:`piece` at the left (0) or the right (1) end of the surface, or None."""
        return self.piece(self.hi if side else self.lo)

    def end_room(self, side: int, other_end: bool) -> float:
        """Return the length [m] that a join at the left (0) or the right (1) end can take on this surface.

        The limits are those of the joins inside a surface. *other_end* is
        True when a join also continues across the other end.
        """
        end, far = (self.hi, self.lo) if side else (self.lo, self.hi)
        if self._cuts:
            near = self._cuts[-1] if side else self._cuts[0]
            room = self._share(near) * abs(end - near)
        else:
            room = abs(end - far) * (0.5 if other_end else 1.0)
        piece = self.end_piece(side)
        if piece is not None:
            room = min(room, 0.5 * (piece[1] - piece[0]))
        return room * float(self._rate_of(abs(end)))

    def crosses(self, eta: float) -> bool:
        """Return True when the signed span parameter *eta* is in a join that continues across a joint."""
        return any(b - half < eta < b + half for b, half, _, _ in self.joins if b in (self.lo, self.hi))

    def seal_ends(self, eta: np.ndarray, controls: list, edge_hinge: np.ndarray) -> list[tuple[str, str]]:
        """Give the nodes of each join across a joint one hinge fraction [-].

        As at an edge between two controls inside a surface, the nodes of the
        join take the mean of the two fractions. With a control on one side
        only, the strips without a control take its fraction, also when
        they have the hinge of another control. So a clean strip between the
        joint and an own control turns its edge at the joint about the hinge
        of the other surface, as a gap strip inside a surface does. A strip
        with a control keeps its hinge: a gap that is too narrow for its own
        strip stays an open slit, which the trust score rates.

        These fractions turn the edge nodes only. Do not fit the chord grids
        to them. A row at a fraction from a joint goes through all strips of
        the connected control. It moves the rows at the other end of the
        control, where the control meets a strip with other rows. The legs
        there then do not coincide, and the loads need the rule of the legs at
        a joint there (:mod:`ventorum.aero.joint_legs`).

        Parameters
        ----------
        eta : numpy.ndarray
            Signed span nodes [-] in strip order, shape (n_strips + 1,).
        controls : list of ControlSurface or None
            The control of each strip, or None for a strip without one.
        edge_hinge : numpy.ndarray
            Hinge fraction [-] at the left and the right edge of each strip,
            NaN for no hinge, shape (n_strips, 2). The method changes it in
            place.

        Returns
        -------
        list of tuple
            The names of the two controls at each end where their hinge
            fractions differ. A single clean strip between the joint and an
            own control counts, as inside a surface.
        """
        pairs = []
        for b, half, left, right in self.joins:
            if b not in (self.lo, self.hi):
                continue
            sides = [side for side in (left, right) if side is not None]
            h = 0.5 * (float(sides[0][2].hinge_x_c) + float(sides[-1][2].hinge_x_c))
            for j in np.flatnonzero((eta > b - half) & (eta < b + half)):
                if j > 0 and (len(sides) == 2 or controls[j - 1] is None):
                    edge_hinge[j - 1, 1] = h
                if j < len(controls) and (len(sides) == 2 or controls[j] is None):
                    edge_hinge[j, 0] = h
            # For the note: the own control behind a single clean strip at this end.
            at_lo = b == self.lo
            step = 10.0 * self._TOL if at_lo else -10.0 * self._TOL
            node = float(eta[1 if at_lo else -2])
            near = self.piece(node + step)
            if self.piece(b + step) is None and near is not None and abs(near[0 if at_lo else 1] - node) <= self._TOL:
                sides.append(near)
            if float(sides[0][2].hinge_x_c) != float(sides[-1][2].hinge_x_c):
                pairs.append((sides[0][2].name, sides[-1][2].name))
        return pairs

    def _seal_deflected_edges(self, eta, controls, hinges, terms, spans):
        """Blend hinge fractions [-] and angle terms at shared mesh edges.

        ``eta`` contains signed span nodes [-]. ``controls`` and ``hinges``
        describe the strips. ``spans`` contains their effective control
        limits [-]. Update the node angle ``terms`` in place.
        Return the two hinge fractions per strip and the sealed pairs.
        A shared node uses the mean of the two effective hinges.
        One gap strip keeps the hinge of its neighbour at each endpoint.
        Both rules use fixed geometry, including at zero deflection.
        Two or more gap strips keep their separate side joins.
        """
        edge_hinge = np.repeat(np.asarray(hinges, dtype=float)[:, None], 2, axis=1)
        pairs = []

        for k in range(1, len(controls) - 1):
            left, right = controls[k - 1], controls[k + 1]
            if controls[k] is not None or left is None or right is None or left is right:
                continue
            end_left = spans[id(left)][1] if eta[k] >= 0.0 else -spans[id(left)][0]
            start_right = spans[id(right)][0] if eta[k + 1] >= 0.0 else -spans[id(right)][1]
            if abs(end_left - eta[k]) > self._TOL or abs(start_right - eta[k + 1]) > self._TOL:
                continue
            # Keep the side-join angle coefficients at both gap nodes.
            # A full-angle replacement would jump when a neighbour leaves
            # zero deflection. Only the common hinge needs adjustment.
            for j, h in ((k, hinges[k - 1]), (k + 1, hinges[k + 1])):
                edge_hinge[j - 1, 1] = h
                edge_hinge[j, 0] = h
            if hinges[k - 1] != hinges[k + 1] or (left.deflection != 0.0 and right.deflection != 0.0):
                pairs.append((left.name, right.name))
        for k in range(1, len(eta) - 1):
            left, right = controls[k - 1], controls[k]
            b = float(eta[k])
            if left is None or right is None or left is right or any(abs(b - at) <= self._TOL for at, *_ in self.holds):
                continue
            end_left = spans[id(left)][1] if b >= 0.0 else -spans[id(left)][0]
            start_right = spans[id(right)][0] if b >= 0.0 else -spans[id(right)][1]
            # Controls that overlap one mesh strip do not share a mesh
            # edge. Keep that strip's existing multiple-hinge treatment.
            if abs(end_left - b) > self._TOL or abs(start_right - b) > self._TOL:
                continue
            half = 0.5 * self._width * self._chord_of(abs(b)) / max(self._rate_of(abs(b)), 1e-300)
            for c in (left, right):
                half = min(half, 0.5 * (c.eta_end - c.eta_start))
            half = min(half, b - self.lo, self.hi - b)
            if half <= self._TOL:
                continue
            hl, hr = float(hinges[k - 1]), float(hinges[k])
            for j in np.flatnonzero((eta > b - half) & (eta < b + half)):
                t = (float(eta[j]) - (b - half)) / (2.0 * half)
                h = 0.5 * (hl + hr)
                terms[j] = [
                    (c, f * (-1.0 if eta[j] < 0.0 and not c.symmetric else 1.0))
                    for c, f in ((left, 1.0 - t), (right, t))
                ]
                if j > 0:
                    edge_hinge[j - 1, 1] = h
                if j < len(controls):
                    edge_hinge[j, 0] = h
            if hl != hr or (left.deflection != 0.0 and right.deflection != 0.0):
                pairs.append((left.name, right.name))
        return edge_hinge, pairs

    def piece(self, eta: float):
        """Return ``(start, end, control, side sign)`` of the control at signed span parameter *eta*, or None."""
        for p in self.pieces:
            if p[0] - self._TOL <= eta <= p[1] + self._TOL:
                return p
        return None

    def at(self, eta: float, *, flow: bool = False) -> tuple[list, object]:
        """Return the deflection terms and the hinge control at signed span parameter *eta*.

        Parameters
        ----------
        eta : float
            Signed span parameter [-] (negative on the left half).
        flow : bool
            True for the angle of the flow condition, which has its full
            value up to a held edge. False for the angle of the nodes.

        Returns
        -------
        terms : list of (ControlSurface, float)
            The deflection at *eta* is ``sum(coef * control.deflection)``
            [rad]; the coefficient holds the side sign and the join factor.
        hinge : ControlSurface or None
            The control whose hinge line the point uses (None: no deflected
            geometry at *eta*).
        """
        eta = float(eta)
        for b, half, left, right in () if flow else self.holds:
            if abs(eta - b) < half:
                side = left if eta < b else right
                # The held node itself belongs to no control.
                if side is None or abs(eta - b) <= self._TOL:
                    return [], None
                return [(side[2], side[3] * abs(eta - b) / half)], side[2]
        for b, half, left, right in self.joins:
            if b - half < eta < b + half:
                t = (eta - (b - half)) / (2.0 * half)
                terms: list = []
                for side, f in ((left, 1.0 - t), (right, t)):
                    if side is None:
                        continue
                    for k, (c, coef) in enumerate(terms):
                        if c is side[2]:
                            terms[k] = (c, coef + side[3] * f)
                            break
                    else:
                        terms.append((side[2], side[3] * f))
                own = left if (eta < b and left is not None) or right is None else right
                return terms, own[2]
        p = self.piece(eta)
        if p is None:
            return [], None
        return [(p[2], p[3])], p[2]
