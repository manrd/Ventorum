# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Section relation of the nonlinear lifting line: one definition for all its paths.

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

The solver on the CPU, the low-memory solver and the gradients call these
functions. *xp* is numpy or torch. The GPU kernels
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
    ``2 G / (a0 c) = W . (n - alpha_L0 a_s)``. The nonlinear solver starts
    from the solution of this linear system.
    """
    return normal - alpha_L0[:, None] * axis


def section_flow(W, normal, axis, xp):
    """Return the speed and the angle of the flow in the section plane of each strip.

    *W* [m/s] is the local velocity, *normal* and *axis* are ``n`` and
    ``a_s`` (:func:`section_axis`), all of the shape (n, 3). The result is
    ``(W . n, W . a_s, |W_s|, alpha_s)`` [m/s, m/s, m/s, rad], each of the
    shape (n,).
    """
    normal_speed = (W * normal).sum(-1)
    chord_speed = (W * axis).sum(-1)
    speed = xp.sqrt(normal_speed * normal_speed + chord_speed * chord_speed)
    return normal_speed, chord_speed, speed, xp.arctan2(normal_speed, chord_speed)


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
