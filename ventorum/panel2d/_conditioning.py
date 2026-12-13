"""Local polynomial smoothing of irregular coordinates for the viscous solver.

R. L. Campbell (NASA TP-3260, 1992) uses local polynomial fits to smooth
airfoil surfaces and the nose mean line. A. Heletkanycz, J. Coder and
C. Thurman (2025, eq. 10) use a square root coordinate near the nose.
The point selection and limits below are Ventorum screening criteria.
"""

from __future__ import annotations

import warnings

import numpy as np

from ventorum.airfoil.geometry import leading_edge_index, polygon_self_intersection

# Limits of a local coordinate correction [chord units].
_MIN_SHIFT = 1.e-4
_MAX_SHIFT = 0.0025


def _fit(t, values, query):
    """Fit a quartic to eight neighbours and return the prediction and largest error [chord units]."""
    scale = np.ptp(t)
    u = (t - t.mean()) / scale
    coeff, _, rank, _ = np.linalg.lstsq(np.vander(u, 5), values, rcond=None)
    error = np.max(np.abs(np.polyval(coeff, u) - values)) if rank == 5 else np.inf
    return np.polyval(coeff, (query - t.mean()) / scale), error


def _surface_shifts(x, y):
    """Estimate local coordinate corrections [chord units] on one surface from nose to tail."""
    shift = np.zeros((len(y), 2))
    if np.any(np.diff(x) <= 0.):
        return shift
    t = np.sqrt(x)
    # A displaced point gives opposite interpolation errors at adjacent
    # stations. A smooth turn alone does not identify an outlier.
    w = np.diff(t)[:-1] / (t[2:] - t[:-2])
    error = y[1:-1] - (y[:-2] + w * (y[2:] - y[:-2]))
    change = error[1:] * error[:-1] < 0.
    peak = (np.abs(error) > _MIN_SHIFT) & (np.r_[change, False] | np.r_[False, change])
    # A point inserted on a straight panel can make a very short
    # interval on a curved nose. Retain the point and centre it on
    # the fitted surface. Leave straight runs alone.
    dx, dy = np.diff(x), np.diff(y)
    length = np.hypot(dx, dy)
    cross = dx[:-1] * dy[1:] - dy[:-1] * dx[1:]
    straight = abs(cross) <= 64. * np.finfo(float).eps * length[:-1] * length[1:]
    uneven = np.minimum(length[:-1], length[1:]) <= (0.25 + 1.e-14) * (length[:-1] + length[1:])
    split = straight & uneven & (x[1:-1] <= 0.05)
    for i in np.flatnonzero((peak & (x[1:-1] <= 0.5)) | split) + 1:
        # Leave the suspect point out of the fit. Keep the nose as an
        # anchor for a window that starts there.
        start = min(max(i - 4, 0), len(t) - 9)
        window = np.arange(start, start + 9)
        others = window[window != i]
        if split[i - 1]:
            mid = 0.5 * (t[i - 1] + t[i + 1])
            value, scatter = _fit(t[others], y[others], mid)
            if scatter < _MIN_SHIFT and abs(mid**2 - x[i]) > _MIN_SHIFT:
                shift[i] = mid**2 - x[i], value - y[i]
        else:
            value, scatter = _fit(t[others], y[others], t[i])
            delta = value - y[i]
            if max(_MIN_SHIFT, 10. * scatter) < abs(delta) <= _MAX_SHIFT:
                shift[i, 1] = delta
    return shift


def _nose_shifts(x, y, *, isolated):
    """Fit x as a function of y across a damaged nose [chord units]."""
    # The nose must be a single graph over y. Do not bridge a wide gap.
    if np.any(np.diff(y) >= 0.) or max(x[0], x[-1]) > 0.05:
        return None
    centre = len(x) // 2
    upper, lower = x[centre::-1], x[centre:]
    # An interpolating spline can spread one bad ordinate over several
    # nodes. Require a sharp turn and a curvature or spacing defect.
    dx, dy = np.diff(x), np.diff(y)
    turn = np.degrees(np.diff(np.arctan2(dy, dx)))
    folded = any(side[2] < side[1] or side[1] < 0.05 * side[3] for side in (upper, lower))
    if turn.max() <= 25. or (not folded and turn.min() >= -2.):
        return None
    # For one reversed station, keep its ordinate and the other
    # stations. The inverse fit is single-valued in this window.
    if isolated and (upper[2] < upper[1]) != (lower[2] < lower[1]):
        step = -1 if upper[2] < upper[1] else 1
        i = centre + 2 * step
        support = centre + step * np.array([0, 1, 3, 4, 5, 6, 7, 8])
        if np.all(np.diff(x[support]) > 0.):
            t, scatter = _fit(y[support], np.sqrt(x[support]), y[i])
            if x[i - step] < t * t < x[i + step] and abs(t * t - x[i]) > max(_MIN_SHIFT, 10. * scatter):
                shift = np.zeros((len(x), 2))
                shift[i, 0] = t * t - x[i]
                return shift
    width = 2 if folded else 4
    distance = np.abs(np.arange(len(x)) - centre)
    anchor = (distance > width) & (distance <= width + 4)
    value, scatter = _fit(y[anchor], x[anchor], y)
    delta = np.where(distance <= width, value - x, 0.)
    if max(_MIN_SHIFT, 10. * scatter) < np.max(np.abs(delta)) <= _MAX_SHIFT:
        shift = np.column_stack((delta, np.zeros_like(y)))
        if not folded:
            # Restore the panel spacing as well as the curvature. Use
            # equal intervals of arc length between the fixed endpoints.
            left, right = centre - width - 1, centre + width + 1
            grid = np.linspace(y[left], y[right], 101)
            curve, _ = _fit(y[anchor], x[anchor], grid)
            arc = np.r_[0., np.cumsum(np.hypot(np.diff(curve), np.diff(grid)))]
            positions = np.linspace(0., arc[-1], right - left + 1)[1:-1]
            new_y = np.interp(positions, arc, grid)
            new_x, _ = _fit(y[anchor], x[anchor], new_y)
            inside = slice(left + 1, right)
            shift[inside, 0] = new_x - x[inside]
            shift[inside, 1] = new_y - y[inside]
        return shift
    return None


def _curvature_variation(points):
    """Return second differences of signed three-point curvature [1/chord]."""
    panels = np.diff(points, axis=0)
    unit = panels / np.linalg.norm(panels, axis=1)[:, None]
    dx, dy = unit.T
    sine = dx[:-1] * dy[1:] - dy[:-1] * dx[1:]
    span = np.linalg.norm(points[2:] - points[:-2], axis=1)
    return np.diff(2. * sine / span, n=2)


def _viscous_input(body, reference):
    """Return the section for a viscous sweep and a note about any change.

    Parameters
    ----------
    body : ndarray
        Validated section points in Selig order [m].
    reference : SectionReference or None
        Stored reference geometry [m]. Keep a flap and its corners intact.

    Returns
    -------
    ndarray
        Points used for the inviscid and boundary-layer equations [m].
    str or None
        Description of the correction, or None for the original section.
    """
    k = leading_edge_index(body)
    if reference is not None or min(k, len(body) - 1 - k) < 8:
        return body, None
    axis = 0.5 * (body[0] + body[-1]) - body[k]
    normal = np.array([-axis[1], axis[0]])
    frame = np.array([axis, normal])
    xy = (body - body[k]) @ frame.T / (axis @ axis)
    x, y = xy.T
    shift = np.zeros_like(xy)
    for side in (slice(k, None, -1), slice(k, None)):
        shift[side] = _surface_shifts(x[side], y[side])
    nose = slice(k - 8, k + 9)
    adjustment = _nose_shifts(*(xy[nose] + shift[nose]).T, isolated=not shift[nose].any())
    if adjustment is not None:
        shift[nose] += adjustment
    changed = np.flatnonzero(shift.any(axis=1))
    if not len(changed):
        return body, None
    distance = np.linalg.norm(shift[changed], axis=1).max()
    if distance > _MAX_SHIFT:
        return body, None
    if polygon_self_intersection(xy) is not None or polygon_self_intersection(xy + shift) is not None:
        return body, None
    # A cambered nose can have an offset tangent. A large prediction
    # error there need not imply a change of curvature. Compare only
    # the five-point stencils that contain a moved point.
    affected = np.convolve(shift.any(axis=1), np.ones(5), mode="valid") > 0
    before = _curvature_variation(xy)[affected]
    after = _curvature_variation(xy + shift)[affected]
    if np.linalg.norm(after) >= 0.5 * np.linalg.norm(before):
        return body, None
    points = ", ".join(str(i) for i in changed)
    region = "leading-edge" if np.any(x[changed] <= 0.05) else "surface"
    note = (f"Irregular {region} curvature. The viscous solver smoothed points {points} "
            f"with a maximum shift of {distance:.4g} chord units. Check the input and the solution coordinates.")
    warnings.warn(note, UserWarning, stacklevel=3)
    return body + shift @ frame, note
