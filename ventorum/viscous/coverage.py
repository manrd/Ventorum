"""Extend live section polars and measure coverage at the final strip angles."""

from __future__ import annotations

import numpy as np

from ventorum.aero.polar_source_v2d import gap_mask
from ventorum.aero.polar_table import PolarTable, _source_failed_as_gap
from ventorum.core.datatypes import TabulatedAirfoil
from ventorum.utils import parallel


def _request_angles(polar, angles, grid, circulation):
    """Return the missing part of the source grid [deg] for the strip reads [rad]."""
    a = polar.tables()[0]
    low, high = np.degrees(a[[0, -1]])
    below = min(angles) < a[0]
    above = max(angles) > a[-1]
    gap = polar.in_gap(np.asarray(angles))
    cl = polar.Cl_circulation_data if circulation and polar.has_circulation_lift else polar.Cl_data

    # A hold can give a very large correction at a free tip. First
    # recover the low-lift branch on the normal source grid. Keep a
    # finer input mesh next to each end when the caller supplied one.
    requested = polar.requested_deg
    step = grid[1] - grid[0]
    if below and min(cl) < 0 and np.degrees(min(angles)) < grid[0]:
        grid = np.r_[step * np.floor(np.degrees(min(angles)) / step), grid]
    if above and max(cl) > 0 and np.degrees(max(angles)) > grid[-1]:
        grid = np.r_[grid, step * np.ceil(np.degrees(max(angles)) / step)]
    if np.median(np.diff(requested)) < step:
        grid = np.union1d(grid, np.r_[low - (requested - requested[0]),
                                    high + (requested[-1] - requested)])
    # Conversion to rad and back can put the same knot on both grids.
    # Keep the input knots, even when two input angles are very close.
    grid = grid[np.r_[True, np.diff(grid) > 1e-6]]
    indices = np.searchsorted(requested, grid)
    distance = np.minimum(abs(grid - requested[np.maximum(indices - 1, 0)]),
                          abs(grid - requested[np.minimum(indices, len(requested) - 1)]))
    grid = np.union1d(grid[distance > 1e-6], requested)
    need = np.zeros(grid.shape, dtype=bool)
    if below or min(cl) >= 0:
        need |= grid < low - 1e-6
    if above or max(cl) <= 0:
        need |= grid > high + 1e-6
    for angle in np.asarray(angles)[gap]:
        j = np.searchsorted(a, angle)
        need |= (grid > np.degrees(a[j - 1]) + 1e-6) & (grid < np.degrees(a[j]) - 1e-6)
    # Include solved angles between zero and the missing points for
    # continuation. Their original coefficients take precedence.
    extra = grid[need]
    if extra.size:
        path = requested[(requested >= min(0., extra[0])) & (requested <= max(0., extra[-1]))]
        extra = np.union1d(extra, path)
    return extra


def _extend_one(job):
    """Merge new source rows with the original knots. Angles are in deg."""
    polar, extra = job
    try:
        more = polar.provider.polar(alphas_deg=extra, **polar.inputs)
    except RuntimeError as exc:
        if _source_failed_as_gap(exc):
            return polar, len(polar.requested_deg) - len(polar.alpha)
        raise
    old = polar.tables()
    new = more.tables()
    if polar.has_circulation_lift:
        old = (*old, polar._prepared_circulation)
        new = (*new, more._prepared_circulation)
    keep = np.ones(len(new[0]), dtype=bool)
    for before, after in zip(old, new):
        if before is not None:
            keep &= False if after is None else np.isfinite(after)
    # A continuation can return a knot already present in the table.
    # Match it with the same absolute tolerance as the table builder.
    for angle in old[0]:
        keep &= np.abs(new[0] - angle) > np.radians(1e-6)
    if not keep.any():
        return polar, len(polar.requested_deg) - len(polar.alpha)
    arrays = [None if x is None else np.concatenate((x, y[keep])) for x, y in zip(old, new)]
    requested = np.union1d(polar.requested_deg, extra)
    gaps = gap_mask(requested, np.degrees(arrays[0]))
    dropped = len(requested) - len(arrays[0])
    return TabulatedAirfoil(
        name=polar.name, alpha=arrays[0], Cl_data=arrays[1], Cd_data=arrays[2],
        Cm_data=arrays[3], Re=polar.Re,
        Cl_circulation_data=arrays[4] if polar.has_circulation_lift else None,
        gap_mask=gaps if gaps.any() else None,
    ), dropped


def extend_sources(reads, grid, cache, circulation):
    """Request each missing branch once per provider and angle grid [deg].

    Each entry of *reads* holds a source polar and its strip angles
    [rad]. A table runs its own batch plan for the grid nodes. All
    slices of that table share the extended grid.
    """
    # Do not change an end slope when all final reads are interior.
    if all(min(angles) >= min(p.alpha) and max(angles) <= max(p.alpha)
           and not p.in_gap(np.asarray(angles)).any() for p, angles in reads.values()):
        return {}
    jobs = {}
    tables = {}
    for key, (polar, angles) in reads.items():
        extra = _request_angles(polar, angles, grid, circulation)
        if not extra.size or not polar.can_extend():
            continue
        if isinstance(polar.provider, PolarTable):
            key = id(polar.provider)
            table, previous = tables.get(key, (polar.provider, []))
            tables[key] = table, np.union1d(previous, extra)
        else:
            jobs[key] = polar, extra
    results = {}
    pending = {}
    for key, job in jobs.items():
        token = (key, job[1].tobytes())
        if token not in cache:
            pending[token] = job
    if pending:
        plan = parallel._panel2d_plan(len(pending))
        cache.update(zip(pending, parallel._run_panel2d_cases(_extend_one, list(pending.values()), plan)))
    for key, (_, extra) in jobs.items():
        results[key] = cache[key, extra.tobytes()]
    for key, (table, extra) in tables.items():
        token = (key, extra.tobytes())
        if token not in cache:
            cache[token] = table._extend(extra)
        for ident, (polar, _) in reads.items():
            if polar.provider is table:
                results[ident] = cache[token]._at_with_dropped(**polar.inputs)
    return results


def strip_coverage(width, spanwise, held, gap):
    """Return fractions of span and absolute lift at held and failed reads.

    The strip widths [m] and the local lift [N/m] use the full strip
    order. Opposite loads cannot cancel in the lift fractions.
    """
    lift = width * np.abs(np.concatenate([sw.local_lift for sw in spanwise]))
    total_span = width.sum()
    total_lift = lift.sum()
    coverage = {}
    for label, flags in (("held", held), ("gap", gap)):
        coverage[label + "_span"] = float(width[flags].sum() / total_span)
        coverage[label + "_lift"] = float(lift[flags].sum() / total_lift) if total_lift else 0.0
    return coverage
