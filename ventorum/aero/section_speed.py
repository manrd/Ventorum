# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Section relation of the numerical lifting lines: one definition for all their paths.

A strip of the lifting line is a two-dimensional airfoil in the flow of its
section plane. The Kutta-Joukowski law gives the lift per unit span as
``rho |W_s| G``, and the section polar gives it as
``1/2 rho |W_s|^2 c Cl``. Both sides use the same local speed::

    G = 1/2 c |W_s| Cl(alpha_s)
    alpha_s = atan2(W . n, W . a_s),    |W_s|^2 = (W . n)^2 + (W . a_s)^2
    a_s = a - e (dl . a) / (dl . e),    e = n x a

``W`` [m/s] is the local velocity (onset plus induced velocity), ``n`` and
``a`` are the unit normal and the unit chord direction of the strip, ``dl``
[m] is its bound vortex and ``c`` [m] its chord.

``W . a_s`` is the speed normal to the bound vortex in the plane of the
strip, divided by the cosine of the sweep. On an infinite swept wing the
flow along the bound vortex makes no lift (independence principle), and a
polar of a streamwise section belongs to the flow without sideslip. The
polar therefore needs this chordwise speed in every flow. Without sweep,
``a_s`` is the chord direction. The bound vortex and its sweep are those of
the strip, so the relation holds for each strip also with sideslip,
dihedral, twist, body rates and ground images.

A strip at a round wing tip is short, and its bound vortex has a large
sweep. A trailing leg can pass over its section point at a small distance.
The sweep turns the spanwise velocity of this leg into a chordwise speed
``W . a_s`` that is near zero or negative. The relation then has no solution.
The nonlinear lifting line therefore gives these strips the chordwise speed of
their onset ``U`` from the first solve on (:func:`_onset_speed_relation`)::

    W . a_s  ->  U . a

The linear lifting line uses the relation for a linear section and small
angles, which is linear in the circulation
(:func:`zero_lift_direction`)::

    2 G / (a0 c) = W . (n - alpha_L0 a_s)

The same relation gives the section angle that belongs to a circulation of
the linear line::

    alpha_s = alpha_L0 + 2 G / (a0 c |U_s|)

``U_s`` is the onset (free stream, body rates and body wash) in the section
plane (:func:`section_onset`). The relation has the local speed ``|W_s|`` in
its place. The angle above ``alpha_L0`` is of first order in the circulation,
so the linear line takes the speed without circulation. On a flat wing in
free air, the two speeds differ only by a product of two small angles. Near
the ground, the images lower the local speed by about ``G / (4 pi h)`` at the
height ``h``, and the linear line does not have this part. A section polar of
a ground height has its coefficients on the onset speed.

A section polar of a ground height holds the 2D ground effect of its section,
and the ground images of a wing hold it too. The nonlinear lifting line removes
the image of such a polar (:func:`image_velocity`) from ``W``. The linear
lifting line takes the image out of the polar before it fits the line
(:func:`line_without_image`). In both, the image is at the height of the polar.
The images of the wing then give the 2D ground effect at the height of each
strip. With the section point at the quarter chord, the image of the bound vortex
gives only a loss of speed, so the upwash stays that of the height of the polar.

The solvers on the CPU, the low-memory solver, the loads, the viscous coupling
and the gradients call these functions. *xp* is numpy or torch. The GPU kernels
(:mod:`ventorum.gpu.kernels` and :mod:`ventorum.gpu.kernels_torch`) have the
same equations, and the tests compare them with this module.

References
----------
M. Drela, "QPROP Formulation", MIT Aeronautics and Astronautics, 2006,
eq. 16: ``G = 1/2 W c cl`` with the local speed W in the plane of a blade
section.
A. van Garrel, "Development of a Wind Turbine Aerodynamics Simulation
Module", ECN-C--03-079, 2003, section 2.1.5, eqs. 16 and 17: the lift of a
strip from the local speed and angle in its section plane.
T. A. Toll and M. J. Queijo, "Approximate relations and charts for
low-speed stability derivatives of swept wings", NACA TN 1581, 1948, page
12: the lift of a swept panel in sideslip from the velocity normal to its
quarter-chord line.
"""

from __future__ import annotations

import math

import numpy as np

#: Largest angle [deg] between the span axis of a strip and the ground plane
#: for which the strip is a section above a parallel ground. A steeper strip (a
#: fin, a strongly bent wing tip) is not, so a 2D ground polar does not describe
#: it: the viscous coupling reads free-air section data there, without ground
#: images in the section relation, and :func:`image_velocity` is zero. This
#: limit is a code setting, not a value from a source.
STEEP_STRIP_LIMIT_DEG = 60.0

#: Largest part of the chordwise onset speed of a strip that the induced
#: velocity can take. Above this part, the chordwise speed of the section
#: relation has no meaning on the strip (:func:`_onset_speed_strips`). At one
#: half, the section angle is about two times that of the onset speed. This
#: limit is a code setting, not a value from a source.
_CHORD_SPEED_LOSS_LIMIT = 0.5


def section_axis(chord_dir, dl):
    """Return the chord axis ``a_s`` of the section relation of each strip [-].

    ``a_s = a - e (dl . a) / (dl . e)`` is the vector in the plane of the
    strip that is normal to the bound vortex and has the component 1 along
    the chord direction. The strip normal is normal to ``a`` and to ``dl``,
    so ``e (dl . e)`` is the part of ``dl`` normal to ``a``.

    Parameters
    ----------
    chord_dir : (n, 3) array
        Unit chord direction ``a`` of each strip [-].
    dl : (n, 3) array
        Bound vortex of each strip [m].

    Returns
    -------
    (n, 3) array
        The axis [-]. Its length is 1 over the cosine of the sweep.
    """
    along = (dl * chord_dir).sum(-1)[:, None]
    across = dl - along * chord_dir
    return chord_dir - across * (along / (across * across).sum(-1)[:, None])


def zero_lift_direction(normal, axis, alpha_L0):
    """Return ``n - alpha_L0 a_s`` of each strip [-], shape (n, 3).

    For small angles the relation of a linear section is
    ``2 G / (a0 c) = W . (n - alpha_L0 a_s)``. The linear solver solves this
    linear system, and the nonlinear solver starts from its solution. A lower
    speed along the chord lowers the lift of the camber too.
    """
    return normal - alpha_L0[:, None] * axis


def _dot(a, b):
    """Return the dot product over the last axis, with the values of ``(a * b).sum(-1)``.

    numpy adds three values in this order. The short form makes no array of
    the products, which is large for a batch. Only the sign of a zero can
    differ: numpy gives +0.0 for three products -0.0. The callers square the
    result or a term that holds it, so this does not change their values.
    """
    if isinstance(a, np.ndarray):
        return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]
    return (a * b).sum(-1)


def span_part(chord_dir, dl):
    """Return the part of ``dl`` normal to the chord direction [m], shape (n, 3), and its square [m^2], shape (n,).

    They depend only on the lattice, so a caller with many onsets can keep
    them for :func:`section_speed_ratio`.
    """
    across = dl - (dl * chord_dir).sum(-1)[:, None] * chord_dir
    return across, _dot(across, across)


def _span_flow(U, span):
    """Return ``(U . e) / (dl . e)`` of each strip, shape (..., n): the flow along its bound vortex in lengths of ``dl``."""
    across, square = span
    return _dot(U, across) / square


def section_onset(U, chord_dir, dl):
    """Return the onset in the section plane of each strip, shape (..., n, 3), in the unit of *U*.

    An onset is a flow in the plane of the chord and the normal of the strip
    plus a flow along its bound vortex. The flow along the vortex makes no
    lift, so the onset of the section is ``U_s = U - dl (U . e) / (dl . e)``.
    Thus ``U_s . n = U . n`` and ``U_s . a = U . a_s``, and the length of
    ``U_s`` is the speed of the section relation without induced velocity.
    A strip without flow along its span axis ``e`` gets the bits of *U*.

    The backward pass of PyTorch adds the gradients in the order of the
    operations. Another order of these operations changes the last bits of
    the gradients.

    Parameters
    ----------
    U : (3,), (n, 3), (K, 1, 3) or (K, n, 3) array
        The onset [m/s], or its unit direction [-].
    chord_dir, dl : (n, 3) arrays
        Unit chord direction [-] and bound vortex [m] of each strip.
    """
    along = (dl * chord_dir).sum(-1)[:, None]
    across = dl - along * chord_dir
    return U - dl * ((U * across).sum(-1) / (across * across).sum(-1))[..., None]


def section_speed_ratio(U, chord_dir, dl, xp, span=None):
    """Return ``|U_s| / |U|`` of each strip [-], shape (..., n): see :func:`section_onset`.

    It is 1 to the last bit on a strip without flow along its span axis. A
    strip with its onset along the bound vortex has no flow in its section
    plane. The lower limit 1e-9 keeps a quotient with this ratio finite.
    *span* is the result of :func:`span_part`, when the caller has it. Only a
    numpy onset uses it.
    """
    if isinstance(U, np.ndarray):
        flow = _span_flow(U, span_part(chord_dir, dl) if span is None else span)
        # The components of U and of section_onset(U), one by one: no array of the size (K, n, 3).
        squares = [v[0] * v[0] + v[1] * v[1] + v[2] * v[2]
                   for v in ([U[..., c] - dl[:, c] * flow for c in range(3)], [U[..., c] for c in range(3)])]
    else:
        # A tensor: the gradients keep their bits only with the operations of section_onset, in its order.
        squares = [v[..., 0] * v[..., 0] + v[..., 1] * v[..., 1] + v[..., 2] * v[..., 2]
                   for v in (section_onset(U, chord_dir, dl), U)]
    return xp.sqrt(xp.clip(squares[0] / squares[1], 1e-18, None))


def section_flow(W, normal, axis, xp, chord_onset=None):
    """Return the speed and the angle of the flow in the section plane of each strip.

    *W* [m/s] is the local velocity, *normal* and *axis* are ``n`` and
    ``a_s`` (:func:`section_axis`), all of the shape (n, 3). The result is
    ``(W . n, W . a_s, |W_s|, alpha_s)`` [m/s, m/s, m/s, rad], each of the
    shape (n,). *chord_onset* [m/s], shape (n,), is a fixed part of the
    chordwise speed, or None (:func:`_onset_speed_relation`).
    """
    normal_speed = (W * normal).sum(-1)
    chord_speed = (W * axis).sum(-1)
    if chord_onset is not None:
        chord_speed = chord_speed + chord_onset
    speed = xp.sqrt(normal_speed * normal_speed + chord_speed * chord_speed)
    return normal_speed, chord_speed, speed, xp.arctan2(normal_speed, chord_speed)


def _onset_speed_strips(W, U, axis):
    """Return the strips whose chordwise speed has no meaning in the section relation, bool, shape (n,).

    On such a strip the induced velocity takes more than
    ``_CHORD_SPEED_LOSS_LIMIT`` of the chordwise onset speed ``U . a_s``, or
    the onset crosses the bound vortex from behind (``U . a_s <= 0``: sideslip
    on a strip with a large sweep). *W* [m/s] is the local velocity, *U* [m/s]
    the onset and *axis* is ``a_s`` [-], shapes (n, 3).
    """
    onset = (U * axis).sum(-1)
    return ((W * axis).sum(-1) < (1.0 - _CHORD_SPEED_LOSS_LIMIT) * onset) | (onset <= 0.0)


def _onset_speed_relation(strips, U, chord_dir, axis, xp):
    """Return the two terms of the chordwise speed when *strips* take the speed of their onset.

    The chordwise speed of the relation is ``W . axis' + s'``. The strips of
    the mask *strips* have ``axis' = 0`` and ``s' = U . a``, the speed of
    their onset *U* [m/s] along the chord direction ``a``. This speed is
    positive and does not change with the circulation. The section angle thus
    stays between -90 and 90 deg and has no jump. When the vortices of a strip
    give a downwash at the strip itself, its equation then has a solution.
    This speed is the leading term of the chordwise speed: the linear lifting
    line also takes the speed without circulation (see the module text). The
    other strips have ``axis' = a_s`` and ``s' = 0``.

    Returns
    -------
    axis : (n, 3) array
        ``axis'`` [-], for :func:`section_flow` and :func:`residual_direction`.
    chord_onset : (n,) array
        ``s'`` [m/s], for :func:`section_flow`.
    """
    speed = (U * chord_dir).sum(-1)
    return (xp.where(strips[:, None], xp.zeros_like(axis), axis),
            xp.where(strips, speed, xp.zeros_like(speed)))


def section_residual(g, chord, speed, cl):
    """Return the residual ``2 G - c |W_s| Cl`` of each strip [m^2/s].

    *g* [m^2/s] is the circulation, *chord* [m] the chord, *speed* [m/s] the
    speed ``|W_s|`` and *cl* [-] the section lift coefficient at ``alpha_s``.
    The residual over ``V c`` is the error of the lift coefficient of the
    strip on the onset speed ``V``.
    """
    return 2.0 * g - chord * speed * cl


def residual_direction(chord, flow, cl, slope, normal, axis, xp):
    """Return the derivative vector ``t`` [m] of the residual of each strip.

    A change of the circulation and of the local velocity changes the
    residual by ``dR = 2 dG - t . dW``. The Jacobian of the residual is thus
    ``dR_i/dG_j = 2 delta_ij - v_ij . t_i``,
    with ``v_ij`` [1/m] the velocity at strip i per unit circulation of strip
    j. The derivatives of ``|W_s|`` and ``alpha_s`` give::

        t = c / |W_s| [(Cl W.n + Cl' W.a_s) n + (Cl W.a_s - Cl' W.n) a_s]

    *flow* is the result of :func:`section_flow`, *cl* [-] the section lift
    coefficient and *slope* [1/rad] its derivative with ``alpha_s``.
    """
    normal_speed, chord_speed, speed = flow[:3]
    # A strip without flow in its section plane has no direction: t = 0.
    factor = chord / xp.where(speed > 0.0, speed, xp.ones_like(speed))
    return ((factor * (cl * normal_speed + slope * chord_speed))[:, None] * normal
            + (factor * (cl * chord_speed - slope * normal_speed))[:, None] * axis)


def polar_ground_heights(airfoils):
    """Return the ground height of the section polar of each strip [chord], or None without such a polar.

    *airfoils* are the airfoils of the strips. A strip with another airfoil
    has NaN. See :attr:`ventorum.core.datatypes.TabulatedAirfoil.h_over_c`.
    """
    heights = [getattr(airfoil, "h_over_c", None) for airfoil in airfoils]
    if all(height is None for height in heights):
        return None
    return np.array([np.nan if height is None else float(height) for height in heights])


#: Smallest lift slope [1/rad] of the line of a ground polar without its image, in the linear lifting line. A
#: circulation lift that does not rise with the angle of attack gives no positive slope. Its strips then carry no lift,
#: and the solver gives a note.
_GROUND_LINE_SLOPE_FLOOR = 1.0e-6


def ground_polar_points(airfoil):
    """Return the points of the linear fit of a ground polar, or None.

    Returns
    -------
    tuple of numpy.ndarray or None
        The angles of attack [rad] and the circulation lift coefficients
        ``2 G / (V c)`` [-], shape (m,). None for an airfoil that is not a
        polar of a ground height, and for a polar without circulation lift:
        its velocity of the image is not known. A polar whose lift does not
        change has no line to correct.
    """
    if getattr(airfoil, "h_over_c", None) is None or not airfoil.has_circulation_lift:
        return None
    alpha, _, lift = airfoil._linear_points()
    return None if alpha.size < 2 or np.ptp(lift) == 0.0 else (alpha, lift)


def line_without_image(alpha, lift, height, offset, xp):
    """Return the slope [1/rad] and the zero-lift angle [rad] of a ground polar without its image.

    The section of the polar turns about its bound vortex at a constant
    height, and the onset ``V`` is parallel to the ground. The circulation of
    the section is ``V c Cl / 2``. Its image (:func:`image_velocity`) adds a
    velocity to the onset at the section point. This gives the local speed
    ``|W|`` and the local angle of each point of the polar, and ``2 G = c |W|
    Cl`` gives the lift coefficient on the local speed. The result is the
    least-squares line through these local points.

    For a thin section, the local points lie on the line of free air at each
    height of the polar. The polar itself is not a line: its image lowers the
    speed in proportion to the lift. A line through the polar thus holds the
    image of a mean angle, and not that of the strip.

    This extends the rule of O. Cayon, M. Gaunaa and R. Schmehl (Energies 16,
    3061, 2023, eq. 3) for free air: the two-dimensional velocity that the
    section data hold must act once. The calculation at each point of the
    polar is our own.

    Parameters
    ----------
    alpha, lift : (..., m) arrays
        Angles of attack [rad] and circulation lift coefficients [-] of the
        points (:func:`ground_polar_points`).
    height : float
        Height of the bound vortex above the ground, ``h_over_c`` of the
        polar [chord].
    offset : float or (..., 1) array
        Distance of the section point from the bound vortex [chord]: 0.5 for
        the three-quarter chord, 0 for the quarter chord.
    xp : module
        numpy or torch.
    """
    one, zero = xp.ones_like(alpha), xp.zeros_like(alpha)
    cos, sin = xp.cos(alpha), xp.sin(alpha)
    chord_dir, normal = xp.stack((cos, zero, -sin), -1), xp.stack((sin, zero, cos), -1)
    image = image_velocity(chord_dir, normal, xp.stack((zero, zero, one), -1), offset * one, height * one, xp)
    # The onset speed and the chord are 1, so the circulation is half the lift coefficient.
    _, _, speed, angle = section_flow(xp.stack((one, zero, zero), -1) + (0.5 * lift)[..., None] * image,
                                      normal, chord_dir, xp)
    lift = lift / speed
    mean_angle, mean_lift = angle.mean(-1), lift.mean(-1)
    x, y = angle - mean_angle[..., None], lift - mean_lift[..., None]
    slope = (x * y).sum(-1) / (x * x).sum(-1)
    return slope, mean_angle - mean_lift / slope


def image_velocity(chord_dir, normal, ground_normal, offset, distance, xp):
    """Return the velocity of the 2D image of the bound vortex of a section [1/m], shape (..., 3).

    The bound vortex has unit circulation. Its image lies on the other side
    of the ground line of the section plane, with the opposite circulation
    (method of images; J. Katz and A. Plotkin, "Low-Speed Aerodynamics", 2nd
    ed., Cambridge University Press, 2001). The velocity is that at the
    section point, *offset* [m] aft of the vortex on the chord line.

    A section polar of a ground height holds this velocity. The ground images
    of a wing hold it too. The nonlinear lifting line removes it from the
    velocity of a strip with such a polar. The linear lifting line takes it out
    of the polar (:func:`line_without_image`), and its viscous coupling removes
    it in the slope of the section.

    A strip whose span axis is steeper than :data:`STEEP_STRIP_LIMIT_DEG` to
    the ground plane is not a section above a parallel ground. Its result is
    zero.

    Parameters
    ----------
    chord_dir, normal : (..., n, 3) arrays
        Unit chord direction and unit normal of the strips [-].
    ground_normal : (3,), (K, 1, 3) or (..., n, 3) array
        Unit normal of the ground [-].
    offset : (..., n) array
        Distance of the section point from the bound vortex [m].
    distance : (..., n) array
        Distance of the bound vortex from the ground line in the section
        plane [m]. The height of a section polar is this distance.
    xp : module
        numpy or torch.
    """
    along = (chord_dir * ground_normal).sum(-1)
    across = (normal * ground_normal).sum(-1)
    # Length of the ground normal in the section plane: the cosine of the
    # angle between the span axis of the strip and the ground plane.
    length = xp.sqrt(along * along + across * across)
    flat = length >= math.cos(math.radians(STEEP_STRIP_LIMIT_DEG))
    twice = 2.0 * distance / xp.where(flat, length, xp.ones_like(length))
    x, z = offset + twice * along, twice * across
    square = xp.where(flat, x * x + z * z, xp.ones_like(length))
    strength = flat / (2.0 * math.pi * square)
    return (strength * x)[..., None] * normal - (strength * z)[..., None] * chord_dir
