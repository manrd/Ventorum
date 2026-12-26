# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Pure couple of a strip from its section polar: one definition for all the paths that add it.

A strip without a mean-line mesh takes the pitching moment of its section polar as a pure couple. These are the
strips of the lifting lines, of a vortex lattice with one chordwise panel and of a lattice surface without a mean
line, and the couples that the viscous couplings and the unsteady solvers add. The couple of a strip is::

    M = 1/2 rho |U_s|^2 c^2 w Cm_eff [(U . a) e - (U . e) a] / (U_s . a)
    Cm_eff = Cm(alpha_s) - (1 - cos L) Cm(alpha_L0) + (cos L_h - cos L) Cm_flap

``U`` [m/s] is the onset of the strip (free stream, body rates and body wash), ``U_s`` the onset in its section
plane (:func:`ventorum.aero.section_speed.section_onset`), ``c`` [m] its chord and ``w`` [m] its width. ``a`` is the
unit chord direction and ``e`` the unit span axis of the strip: the direction in the strip plane that is normal to
the chord. ``L`` is the sweep of the mid-chord line and ``L_h`` the sweep of the hinge line. ``alpha_L0`` is the
zero-lift angle of the polar of the strip, and ``Cm_flap`` is the thin-airfoil flap moment inside ``Cm(alpha_L0)``
of a section-mode control. Without flow along the span (``U . e = 0``), ``U_s = U`` and the couple is about ``e``.

The direction of the couple. A pure couple is a load without net force: its vortices are closed loops. The
Kutta-Joukowski forces of a uniform stream on a closed loop with the normal ``n`` have a torque along
``n x U = (U . a) e - (U . e) a``. It is normal to the stream. The flow along the span acts on the side legs of the
loops, for example at the side edges of a wing in sideslip, and turns the couple with the stream.

Infinite swept wing. Only the flow normal to the span axis of the wing makes pressure (the independence principle,
R. T. Jones 1947). The section normal to that axis has the chord ``c cos L``, camber slopes ``1 / cos L`` times
those of the streamwise section, and the speed of the normal flow. Thin-airfoil theory on this section gives the
couple of a streamwise strip per unit span, about ``e``::

    q_s c^2 cos L Cm(alpha_L0),    q_s = 1/2 rho |U_s|^2

The part of Cm that follows the lift is a shift of the load point on the chord. The lift of the streamwise strip
has its cosine already: the section angle of a lifting line is ``alpha_L0 + cos L (alpha - alpha_L0)``. So this part
gets no second cosine. The two parts together give the form above. ``|U_s|`` holds the flow normal to the span of
the wing, so the form also holds in sideslip.

On a tapered wing, the camber couple follows the sweep of the mid-chord line and the flap couple the sweep of the
hinge line. The theory manual gives the comparisons with the vortex lattice and the 3D panel method.

A lifting surface adds effects that this couple does not have: the shift of the load point of the finite wing at
the root, at the tips and in sideslip, and the basic load of a swept cambered wing. See the theory manual.

*xp* is numpy or torch.

References
----------
R. T. Jones, "Wing plan forms for high-speed flight", NACA Report 863, 1947: the independence principle of the
flow along the span axis of a yawed wing.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ventorum.aero.section_speed import section_speed_ratio
from ventorum.core.datatypes import LinearAirfoil
from ventorum.geometry.lattice import VortexLattice, section_cm

__all__ = [
    "CoupleGeometry",
    "chord_line_segments",
    "couple_axis_change",
    "couple_axis_parts",
    "couple_coefficient",
    "couple_geometry",
    "section_plane_couple",
    "span_axis",
    "sweep_cosine",
    "zero_lift_couple",
]


class CoupleGeometry(NamedTuple):
    """Lattice data of the strip couples (see the module text).

    Attributes
    ----------
    axis : numpy.ndarray
        Unit span axis ``e`` of each strip [-], shape (n_strips, 3).
    cos_mid : numpy.ndarray
        Cosine of the sweep of the mid-chord line of each strip [-].
    cos_hinge : numpy.ndarray
        Cosine of the sweep of the hinge line of each strip with a section-mode control [-]; ``cos_mid`` on the
        other strips.
    flap_cm : numpy.ndarray
        Flap moment ``dCm/ddelta delta`` inside ``Cm(alpha_L0)`` of each strip of a section-mode control [-],
        without the compressibility factor; 0 on the other strips.
    hinge : numpy.ndarray
        Hinge position of the section-mode control of each strip [-, chord fraction]; 0 on the other strips.
    """

    axis: np.ndarray
    cos_mid: np.ndarray
    cos_hinge: np.ndarray
    flap_cm: np.ndarray
    hinge: np.ndarray


def _across(chord_dir, segment):
    """Return the part of *segment* normal to the unit chord direction, shape (..., n, 3)."""
    return segment - (segment * chord_dir).sum(-1)[..., None] * chord_dir


def span_axis(chord_dir, dl, xp=np):
    """Return the unit span axis of each strip [-], shape (..., n, 3).

    It is the direction in the strip plane that is normal to the chord and points along the bound vortex *dl* [m].
    """
    across = _across(chord_dir, dl)
    return across / xp.sqrt(xp.clip((across * across).sum(-1), 1e-300, None))[..., None]


def sweep_cosine(chord_dir, segment, xp=np):
    """Return the cosine of the sweep of one line of each strip [-], shape (..., n).

    *segment* [m] is the part of the line on the strip, from the first to the second edge. The sweep is the angle
    between this segment and the span axis, so the cosine is the length of its part normal to the chord over its
    length.
    """
    across = _across(chord_dir, segment)
    length2 = xp.clip((segment * segment).sum(-1), 1e-300, None)
    return xp.sqrt((across * across).sum(-1) / length2)


def chord_line_segments(le_left, le_right, dl, fraction):
    """Return the segment of each strip on the line at the chord fraction *fraction* [m], shape (n, 3).

    The line at the fraction ``f`` of the chord is ``LE + f c a``, and the bound vortex *dl* [m] is that at
    ``f = 1/4``. Thus the segment is ``(1 - 4 f) dLE + 4 f dl``, with ``dLE`` the leading-edge segment. It reads no
    trailing edge, so a deflected flap does not change it.
    """
    return (1.0 - 4.0 * fraction) * (le_right - le_left) + 4.0 * fraction * dl


def _axis_terms(chord_dir, dl, onset, xp, span=None):
    """Return ``(flow, U_s . a, dl . a, |across|)`` of each strip for :func:`couple_axis_parts`.

    *flow* is the flow along the bound vortex in lengths of *dl*, so ``U . e = flow |across|`` with ``across`` the
    part of *dl* normal to the chord. ``U_s . a`` is kept away from zero.
    """
    across, square = (_across(chord_dir, dl), None) if span is None else span
    if square is None:
        square = (across * across).sum(-1)
    flow = (onset * across).sum(-1) / square
    along_chord = (dl * chord_dir).sum(-1)
    section = (onset * chord_dir).sum(-1) - flow * along_chord
    floor = 1e-9 * xp.sqrt((onset * onset).sum(-1))
    section = xp.where(xp.abs(section) > floor, section, xp.where(section < 0, -floor, floor))
    return flow, section, along_chord, xp.sqrt(square)


def couple_axis_parts(chord_dir, dl, onset, xp=np, span=None, axis=None):
    """Return the direction of the couple of each strip for an onset: ``(along, chordwise)``, shape (..., n).

    The couple of a strip with the coefficient ``Cm_eff`` is ``q_s c^2 w Cm_eff (along e + chordwise a)``, with
    ``along = (U . a) / (U_s . a)`` and ``chordwise = -(U . e) / (U_s . a)`` (see the module text). *along* is the
    part about the span axis. Without flow along the span, *along* is 1 and *chordwise* is 0, to the last bit.

    Parameters
    ----------
    chord_dir, dl : (n, 3) arrays
        Unit chord direction [-] and bound vortex [m] of each strip.
    onset : array
        Onset velocity or direction [m/s or -] of each strip; broadcasts to (..., n, 3). Its size does not matter.
    xp : module
        numpy or torch.
    span : tuple or None
        :func:`ventorum.aero.section_speed.span_part` of the lattice, when the caller has it (numpy).
    axis : (n, 3) array or None
        Span axis ``e`` [-] of the couple when it is not :func:`span_axis` of *chord_dir* and *dl* (the strip
        axis of the 3D panel coupling). None takes :func:`span_axis`.
    """
    flow, section, along_chord, length = _axis_terms(chord_dir, dl, onset, xp, span)
    stream = flow * length if axis is None else (onset * axis).sum(-1)
    return 1.0 + flow * along_chord / section, -stream / section


def couple_axis_change(chord_dir, dl, onset, change):
    """Return the changes of ``(along, chordwise)`` of :func:`couple_axis_parts` for an onset change (numpy).

    *change* is in the units of *onset*; the result is linear in it.
    """
    flow, section, along_chord, length = _axis_terms(chord_dir, dl, onset, np)
    across = _across(chord_dir, dl)
    d_flow = (change * across).sum(-1) / (across * across).sum(-1)
    d_stream = d_flow * (onset * chord_dir).sum(-1) - flow * (change * chord_dir).sum(-1)
    factor = d_stream / section**2
    return along_chord * factor, -length * factor


def couple_coefficient(cm, cm0, cos_mid, flap_cm, cos_hinge):
    """Return the couple coefficient ``Cm_eff`` of the strips [-] (see the module text).

    Parameters
    ----------
    cm, cm0 : array
        Section moment of the polar at the section angle and at its zero-lift angle [-].
    cos_mid, cos_hinge : array
        Cosines of the sweep of the mid-chord line and of the hinge line [-].
    flap_cm : array
        Flap moment inside *cm0* [-].

    Returns
    -------
    array
        ``cm - (1 - cos_mid) cm0 + (cos_hinge - cos_mid) flap_cm``. On a strip without sweep it is *cm*, with the
        same bits.
    """
    return cm - (1.0 - cos_mid) * cm0 + (cos_hinge - cos_mid) * flap_cm


def zero_lift_couple(airfoils, angles=None) -> np.ndarray:
    """Return the section moment of each strip airfoil at its zero-lift angle [-], shape (n_strips,).

    For a linear airfoil it is ``Cm0``. For a tabulated airfoil it is the table at the fitted zero-lift angle
    (zero without Cm data). A deflected section-mode airfoil holds its flap moment. A custom section law of a
    viscous coupling without a zero-lift angle (``alpha_L0``) is read at *angles* [rad], the zero-lift angle
    of each strip.
    """
    out = np.empty(len(airfoils))
    values: dict[int, float] = {}
    for i, airfoil in enumerate(airfoils):
        value = values.get(id(airfoil))
        if value is None:
            if isinstance(airfoil, LinearAirfoil):
                value = float(airfoil.Cm0)
            else:
                zero = getattr(airfoil, "alpha_L0", None)
                value = float(section_cm(airfoil, angles[i] if zero is None else zero))
            if isinstance(airfoil, LinearAirfoil) or zero is not None:
                values[id(airfoil)] = value
        out[i] = value
    return out


def couple_geometry(lattice: VortexLattice) -> CoupleGeometry:
    """Return the lattice data of the strip couples, kept on the lattice object.

    The flap data are those of the section-mode controls (lifting lines and one chordwise panel): there the
    airfoil of the strip holds the flap. With chordwise controls the panel forces hold the flap moment.
    """
    # A private attribute, not geom_cache: it follows the arrays of this object, also after a
    # copy that shares the cache with new points.
    data = getattr(lattice, "_couple_geometry", None)
    if data is not None:
        return data
    axis = span_axis(lattice.chord_dir, lattice.dl)
    mid = chord_line_segments(lattice.le_left, lattice.le_right, lattice.dl, 0.5)
    cos_mid = sweep_cosine(lattice.chord_dir, mid)
    cos_hinge, flap_cm, hinge_x_c = cos_mid.copy(), np.zeros(lattice.n_strips), np.zeros(lattice.n_strips)
    infos = [info for info in getattr(lattice, "control_info", None) or [] if info.get("mode") == "section"]
    if infos:
        from ventorum.aero.hinge import _copies, _local_deflection
        from ventorum.geometry.controls import flap_moment_derivative

        for info in infos:
            h = float(info["hinge_x_c"])
            derivative = flap_moment_derivative(h)
            for _, strips in _copies(lattice, info):
                if not strips.size:
                    continue
                hinge = chord_line_segments(lattice.le_left[strips], lattice.le_right[strips], lattice.dl[strips], h)
                cos_hinge[strips] = sweep_cosine(lattice.chord_dir[strips], hinge)
                hinge_x_c[strips] = h
                for s in strips:
                    flap_cm[s] = derivative * _local_deflection(lattice, info, int(s))
    data = CoupleGeometry(axis, cos_mid, cos_hinge, flap_cm, hinge_x_c)
    for array in data:
        array.setflags(write=False)
    lattice._couple_geometry = data
    return data


def section_plane_couple(lattice: VortexLattice, onset, cm, cm0, flap_cm=0.0, span=None):
    """Return the couple coefficient of each strip on the dynamic pressure of its ``Cl`` [-].

    It is ``Cm_eff`` (:func:`couple_coefficient`) times ``|U_s|^2 / |U|^2``: the couple uses the onset speed in the
    section plane, and ``Cl`` the speed of the whole onset *U*. On a strip without flow along its span it keeps the
    bits of ``Cm_eff``.

    Parameters
    ----------
    lattice : VortexLattice
        Lattice of the strips.
    onset : numpy.ndarray
        Onset velocity or direction of each strip [m/s or -], in the frame of the lattice; broadcasts to
        (..., n_strips, 3).
    cm, cm0 : array
        Section moment (or moment increment) of each strip at its angle and at its zero lift [-], broadcasts to
        (..., n_strips).
    flap_cm : array or float
        Flap moment inside *cm0* [-] (see :func:`couple_coefficient`). It is not used on a strip with a mean-line
        mesh (``lattice.geometric_camber``), where the panel forces give the moment.
    span : tuple or None
        :func:`ventorum.aero.section_speed.span_part` of the lattice, when the caller has it.
    """
    geometry = couple_geometry(lattice)
    if lattice.geometric_camber is not None:
        flap_cm = np.where(lattice.geometric_camber, 0.0, flap_cm)
    ratio = section_speed_ratio(onset, lattice.chord_dir, lattice.dl, np, span)
    return couple_coefficient(cm, cm0, geometry.cos_mid, flap_cm, geometry.cos_hinge) * (ratio * ratio)
