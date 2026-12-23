"""Extend live section polars and measure coverage at the final strip angles."""

from __future__ import annotations

import concurrent.futures
import os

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
    # Past the end of the source grid, continue at the grid step up to
    # the read. A single far knot would leave a long interval without a
    # solution that the gap mask does not mark.
    requested = polar.requested_deg
    step = grid[1] - grid[0]
    if below and min(cl) < 0 and np.degrees(min(angles)) < grid[0]:
        n = int(np.ceil((grid[0] - np.degrees(min(angles))) / step - 1e-9))
        grid = np.r_[grid[0] - step * np.arange(n, 0, -1), grid]
    if above and max(cl) > 0 and np.degrees(max(angles)) > grid[-1]:
        n = int(np.ceil((np.degrees(max(angles)) - grid[-1]) / step - 1e-9))
        grid = np.r_[grid, grid[-1] + step * np.arange(1, n + 1)]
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
    # Keep the two-solution rating of the old angles and of the new ones.
    old_rating = polar._prepared_two_solution
    new_rating = getattr(more, "_prepared_two_solution", None)
    rating = None
    if old_rating is not None or new_rating is not None:
        old_values = ([None] * old[0].size if old_rating is None else list(old_rating))
        new_values = ([None] * new[0].size if new_rating is None else list(new_rating))
        rating = np.array(old_values + [v for v, k in zip(new_values, keep) if k], dtype=object)
        if all(v is None for v in rating):
            rating = None
    return TabulatedAirfoil(
        name=polar.name, alpha=arrays[0], Cl_data=arrays[1], Cd_data=arrays[2],
        Cm_data=arrays[3], Re=polar.Re,
        Cl_circulation_data=arrays[4] if polar.has_circulation_lift else None,
        gap_mask=gaps if gaps.any() else None,
        two_solution_rating=rating,
        h_over_c=polar.h_over_c,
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
        from ventorum.aero.polar_source_v2d import Ventorum2DPolarSource

        shapes = all(isinstance(job[0].provider, Ventorum2DPolarSource) for job in pending.values())
        cache.update(zip(pending, run_source_jobs(_extend_one, list(pending.values()), shapes)))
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


def run_source_jobs(func, items, shapes):
    """Run independent section polar jobs. Keep the input order.

    With Ventorum-2D sources only (*shapes* True) and a measured
    ``panel2d_batch`` plan in the machine profile, use that plan.
    Otherwise use a thread pool with one worker less than the CPU count.
    The worker split does not change a result.
    """
    if shapes:
        plan = parallel._panel2d_plan(len(items))
        if plan.source == "profile":
            return parallel._run_panel2d_cases(func, items, plan)
    workers = max(1, min(len(items), (os.cpu_count() or 2) - 1))
    if workers == 1:
        return [func(item) for item in items]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(func, items))


def new_knots(before, after):
    """Return the angles [deg] of *after* that *before* does not have."""
    old = np.degrees(before.tables()[0])
    new = np.degrees(after.tables()[0])
    return [round(float(a), 9) for a in new if not np.any(np.abs(old - a) <= 1e-6)]


def extension_note(extended):
    """Return the result note of the extended live section polars."""
    knots = sum(len(e["new_alpha_deg"]) for e in extended)
    return (f"Section polars extended from their live source: {knots} new angles on {len(extended)} "
            "polars. See details['polar_extended'].")


def strip_coverage(width, spanwise, held, gap, extra=None):
    """Return fractions of span and absolute lift at held and failed reads.

    The strip widths [m] and the local lift [N/m] use the full strip
    order. Opposite loads cannot cancel in the lift fractions.

    Parameters
    ----------
    width : np.ndarray
        Strip widths [m], full strip order.
    spanwise : sequence
        Spanwise results with ``local_lift`` [N/m] of each surface.
    held, gap : np.ndarray
        Bool masks of the strips that read a held table end, or an
        interval that bridges a dropped angle.
    extra : dict or None, optional
        More labelled bool masks (for example the two-solution flags). Each
        one adds ``<label>_span`` and ``<label>_lift`` to the result.

    Returns
    -------
    dict
        The keys ``held_span``, ``held_lift``, ``gap_span`` and
        ``gap_lift`` [-], and the same keys for each entry of *extra*.
    """
    lift = width * np.abs(np.concatenate([sw.local_lift for sw in spanwise]))
    total_span = width.sum()
    total_lift = lift.sum()
    coverage = {}
    for label, flags in (("held", held), ("gap", gap), *((extra or {}).items())):
        coverage[label + "_span"] = float(width[flags].sum() / total_span)
        coverage[label + "_lift"] = float(lift[flags].sum() / total_lift) if total_lift else 0.0
    return coverage
