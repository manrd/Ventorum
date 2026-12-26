"""Read the steady V1 strip polars during a lattice time march.

Resolve Reynolds number, height and flap angle with the steady coupling.
Pack the existing PCHIP coefficients for the strip Newton iterations on
the CPU or GPU. The section and flap references follow Katz and Plotkin
(2001) and Glauert (1927), as in :mod:`ventorum.viscous.alpha_correction`.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ventorum.aero.system import GroundPlane, freestream_direction
from ventorum.core.datatypes import FlightCondition, LinearAirfoil
from ventorum.geometry.controls import flap_moment_derivative
from ventorum.geometry.lattice import VortexLattice
from ventorum.viscous.alpha_correction import (
    _polar_ground_lines,
    _polar_lift_table,
    _stall_points,
    _strip_control,
    _StripPolars,
    _thin_airfoil_zero_lift,
    _uses_circulation_lift,
    _vlm_section_lines,
)


def _pack(polars, components):
    """Pack the section cubics and the limits of each polar [rad]."""
    n = len(polars)
    use_circ = _uses_circulation_lift(polars)
    width = max(1 if isinstance(p, LinearAirfoil) else len(p.tables()[0]) - 1 for p in polars)
    starts = np.full((n, width), np.inf)
    coeff = np.zeros((n, width, 4, 3))
    lo, hi = np.full(n, -np.inf), np.full(n, np.inf)
    has_min, has_max = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    has_cm = np.ones(n, dtype=bool)
    slope, zero = np.empty(n), np.empty(n)
    # Moment at the zero-lift angle of each polar [-] (ventorum.aero.section_couple).
    cm_zero = np.zeros(n)
    for i, p in enumerate(polars):
        line = replace(p, Cl_data=p.Cl_circulation_data) if use_circ[i] else p
        slope[i], zero[i] = line.a0, line.alpha_L0
        if isinstance(p, LinearAirfoil):
            starts[i, 0] = p.alpha_L0
            coeff[i, 0, 2, 0] = p.a0
            coeff[i, 0, 3] = (0.0, p.Cd0, p.Cm0)
            cm_zero[i] = p.Cm0
            continue
        knots, cl = _polar_lift_table(p, use_circ[i])
        m = len(knots) - 1
        lo[i], hi[i] = knots[0], knots[-1]
        top, low = _stall_points(cl)
        has_min[i], has_max[i] = low is not None, top is not None
        starts[i, :m] = knots[:-1]
        curves = p._pchip()
        coeff[i, :m, :, 0] = curves["Clc" if use_circ[i] else "Cl"].c.T
        coeff[i, :m, :, 1] = curves["Cd"].c.T
        has_cm[i] = "Cm" in curves
        if has_cm[i]:
            coeff[i, :m, :, 2] = curves["Cm"].c.T
            cm_zero[i] = float(p.Cm(p.alpha_L0))

    # A knot of a blend can be inside a gap of one source polar.
    # Keep the open intervals of each source, as in _StripPolars.gap_flags.
    gaps = [[] for _ in polars]
    for i, parts in enumerate(components):
        for p in parts:
            if getattr(p, "has_gaps", False):
                knots = p.tables()[0]
                mask = p.in_gap(0.5 * (knots[1:] + knots[:-1]))
                gaps[i].extend(zip(knots[:-1][mask], knots[1:][mask]))
    intervals = np.zeros((n, max(map(len, gaps)), 2))
    for i, pairs in enumerate(gaps):
        if pairs:
            intervals[i, :len(pairs)] = pairs
    return dict(
        starts=starts, coeff=coeff, rows=np.arange(n, dtype=np.int64), lo=lo, hi=hi,
        has_min=has_min, has_max=has_max, has_cm=has_cm, use_circ=use_circ,
        gaps=intervals, has_gaps=np.array([bool(g) for g in gaps]),
        polar_slope=slope, polar_zero=zero, cm_zero=cm_zero,
    )


def resolve_strips(
    resolver: _StripPolars,
    lattice: VortexLattice,
    condition: FlightCondition,
    ground: GroundPlane | None,
    speed: np.ndarray | None = None,
    *,
    direction: np.ndarray | None = None,
    references: list | None = None,
) -> dict[str, np.ndarray]:
    """Resolve the V1 data for all strips at the current pose.

    Parameters
    ----------
    resolver : _StripPolars
        Steady polar resolver with the current controls.
    lattice : VortexLattice
        Current lattice in body axes.
    condition : FlightCondition
        Reference flow with density [kg/m^3] and speed [m/s].
    ground : GroundPlane or None
        Ground in lattice axes, or None for free air.
    speed : numpy.ndarray or None
        Local onset speeds [m/s]. None selects the reference speed.
    direction : numpy.ndarray or None
        Unit onset of each strip in lattice axes [-], shape (n_strips, 3).
        It sets the ground line of a polar of one ground height. None selects
        the direction of the reference flow.
    references : list or None
        If supplied, store the resolved airfoils for the history trust check.

    Returns
    -------
    dict of numpy.ndarray
        Section slopes [1/rad], zero-lift angles [rad], lift and moment
        corrections [-], and packed interpolation data.
    """
    n = lattice.n_strips
    strips = np.arange(n)
    polars, uses_height, _ = resolver.resolve(
        lattice, strips, condition, ground, speed=speed, preserve_missing_cm=True,
    )
    data = _pack(polars, resolver.last_components)
    if references is not None:
        references[:] = polars
    if direction is None:
        direction = freestream_direction(condition.alpha, condition.beta)
    lines = _polar_ground_lines(lattice, "vlm", direction, strips, resolver.last_polar_height)
    flap_cm, shift, moment = np.empty(n), np.empty(n), np.empty((n, 3))
    slope, zero, clean = _vlm_section_lines(lattice, strips, ground, uses_height, flap_cm, shift, moment, lines)
    thin, offset = zero.copy(), np.zeros(n)
    if lattice.n_chord > 1:
        thin, turn = _thin_airfoil_zero_lift(lattice, resolver.aircraft, strips, slope, zero, clean, ground, uses_height,
                                             lines, resolver.last_flap_factor)
        for i in strips:
            _, hinge = _strip_control(lattice, resolver.aircraft, i)
            if hinge is not None:
                offset[i] = flap_cm[i] - flap_moment_derivative(hinge) * turn[i]
    data.update(
        a_sec=slope, alpha0=zero, alpha0_ta=thin, cl_offset=slope * (zero - thin),
        cm_offset=offset, mode2_shift=shift, section_moment=moment, uses_height=uses_height,
    )
    return data


def read_strips(data, alpha, xp=np):
    """Read the packed polars at section angles [rad] with NumPy or PyTorch.

    Return Cl [-], lift slope [1/rad], Cd [-], Cm [-], moment slope
    [1/rad], the post-stall mask and the mask of angles outside the table.
    """
    lo, hi, starts, rows = data["lo"], data["hi"], data["starts"], data["rows"]
    a = xp.minimum(xp.maximum(alpha, lo), hi)
    if xp is np:
        col = np.count_nonzero(starts[:, 1:] <= a[:, None], axis=1)
    else:
        col = xp.searchsorted(starts, a[:, None].contiguous(), right=True).squeeze(1) - 1
        col = col.clamp_min(0)
    x = (a - starts[rows, col])[:, None]
    cubic = data["coeff"][rows, col]
    b3, b2, b1, b0 = (cubic[:, i] for i in range(4))
    values = ((b3 * x + b2) * x + b1) * x + b0
    outside = (alpha < lo) | (alpha > hi)
    slopes = ((3.0 * b3 * x + 2.0 * b2) * x + b1) * (~outside)[:, None]
    # A table that stops before the lift peak gives a zero slope outside
    # its range. The steady coupling excludes these strips from stall.
    passed = ((alpha < lo) & data["has_min"]) | ((alpha > hi) & data["has_max"])
    stalled = (slopes[:, 0] <= 0.0) & (~outside | passed)
    return values[:, 0], slopes[:, 0], values[:, 1], values[:, 2], slopes[:, 2], stalled, outside


def gap_flags(data, alpha, xp=np):
    """Flag section angles [rad] strictly inside a gap of a source polar."""
    gaps = data["gaps"]
    return xp.any((alpha[:, None] > gaps[:, :, 0]) & (alpha[:, None] < gaps[:, :, 1]), 1)
