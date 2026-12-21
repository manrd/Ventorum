"""Station elimination for the simultaneous boundary-layer Newton step.

M. Drela, "XFOIL: An analysis and design system for low Reynolds number
airfoils", 1989, section 3.3. Eliminate theta and the third variable on
each side, then in the wake. Keep the mixed second variable of vii at
all stations. Use Gaussian elimination with partial pivoting (G. H. Golub
and C. F. Van Loan, Matrix Computations, 4th ed., algorithm 3.4.1).
"""

import numpy as np

from ventorum.panel2d import kernels_tenuon as _ktn
from ventorum.panel2d.viscous_numba import HAVE_NUMBA, njit

if HAVE_NUMBA:
    from numba import prange
else:  # pragma: no cover - Numba is a dependency
    prange = range


def reduce_stations(jac, rhs, split, wall):
    """Return the reduced system and the equations that recover the two local steps.

    Parameters
    ----------
    jac, rhs : np.ndarray
        Full Newton matrices and negative residuals, shapes (B, 3 n, 3 n)
        and (B, 3 n). Keep both for the damping step.
    split : np.ndarray
        Last upper node in storage order for each case.
    wall : int
        Number of surface nodes.

    Returns
    -------
    tuple
        Coefficients and right sides for theta, the third variable and
        the reduced system. The last array marks unusable local pivots.
    """
    a, b, bad, _pivots, _scale = reduce_stations_steps(jac, rhs, split, wall)
    return a, b, bad


@njit(cache=True, inline="always")
def _neighbours(g, split, wall):
    """Return the upstream stations p and q (or -1) whose two local steps enter the equations of station g."""
    # The post-transition interval uses a second upstream station.
    # The first wake station uses both trailing edges.
    if g == wall:
        return 0, wall - 1
    if g > wall:
        return g - 1, -1
    if g <= split:
        return (g + 1 if g < split else -1), (g + 2 if g + 2 <= split else -1)
    return (g - 1 if g - 1 > split else -1), (g - 2 if g - 2 > split else -1)


def reduce_stations_steps(jac, rhs, split, wall):
    """Return the results of :func:`reduce_stations` and its row operations.

    The row operations depend on the Newton matrix only: the two pivot
    rows of each station and the factors of the elimination. With them,
    :func:`reduce_right_side` applies the same operations to a new right
    side (the same floats as a new reduction).

    Returns
    -------
    tuple
        a, b and bad of :func:`reduce_stations`, the pivot rows (B, n, 2)
        and the factors (B, n, 2, 3): the pivot at [.., v, v] and the
        elimination factor of row r at [.., v, r].
    """
    if _ktn.is_enabled():
        return _ktn.reduce_stations_steps(jac, rhs, split, wall)
    return _reduce_stations_steps_numba(jac, rhs, split, wall)


@njit(cache=True, nogil=True)
def _reduce_stations_steps_numba(jac, rhs, split, wall):
    """Return the results of :func:`reduce_stations` and its row operations.

    The row operations depend on the Newton matrix only: the two pivot
    rows of each station and the factors of the elimination. With them,
    :func:`reduce_right_side` applies the same operations to a new right
    side (the same floats as a new reduction).

    Returns
    -------
    tuple
        a, b and bad of :func:`reduce_stations`, the pivot rows (B, n, 2)
        and the factors (B, n, 2, 3): the pivot at [.., v, v] and the
        elimination factor of row r at [.., v, r].
    """
    nb, n3 = rhs.shape
    n = n3 // 3
    a = np.empty((3, nb, n, n))
    b = np.empty((3, nb, n))
    bad = np.zeros(nb, dtype=np.bool_)
    pivots = np.zeros((nb, n, 2), dtype=np.int64)
    scale = np.zeros((nb, n, 2, 3))
    # Each row holds the local pair, the right side and all mass columns.
    w = np.empty((3, n + 3))
    for k in range(nb):
        for i in range(n):
            g = split[k] - i if i <= split[k] else i
            p, q = _neighbours(g, split[k], wall)
            for r in range(3):
                row = 3 * g + r
                w[r, 0] = jac[k, row, 3 * g]
                w[r, 1] = jac[k, row, 3 * g + 2]
                w[r, 2] = rhs[k, row]
                for j in range(n):
                    w[r, j + 3] = jac[k, row, 3 * j + 1]
                for u in (p, q):
                    if u < 0:
                        continue
                    for v in range(2):
                        f = jac[k, row, 3 * u + 2 * v]
                        if f != 0.0:
                            w[r, 2] -= f * b[v, k, u]
                            for j in range(n):
                                w[r, j + 3] -= f * a[v, k, u, j]
            for v in range(2):
                pivot = v
                for r in range(v + 1, 3):
                    if abs(w[r, v]) > abs(w[pivot, v]):
                        pivot = r
                d = w[pivot, v]
                if d == 0.0 or not np.isfinite(d):
                    bad[k] = True
                    break
                pivots[k, g, v] = pivot
                scale[k, g, v, v] = d
                # Prior pivot columns need no further updates.
                w[pivot, v] = w[v, v]
                for j in range(v + 1, n + 3):
                    x = w[pivot, j]
                    w[pivot, j] = w[v, j]
                    w[v, j] = x / d
                for r in range(3):
                    if r != v:
                        f = w[r, v]
                        scale[k, g, v, r] = f
                        for j in range(v + 1, n + 3):
                            w[r, j] -= f * w[v, j]
            if bad[k]:
                # Use a harmless system in this batch slot. Solve the
                # original full system separately to decide singularity.
                a[2, k].fill(0.0)
                b[2, k].fill(0.0)
                for j in range(n):
                    a[2, k, j, j] = 1.0
                break
            for r in range(3):
                b[r, k, g] = w[r, 2]
                for j in range(n):
                    a[r, k, g, j] = w[r, j + 3]
    return a, b, bad, pivots, scale


def reduce_right_side(jac, rhs, split, wall, b0, bad, pivots, scale):
    """Return the right sides b of :func:`reduce_stations` for a new right side of the same matrices.

    The operations on the right-side column are those of
    :func:`reduce_stations_steps`, in the same order, with its pivot rows
    and factors; the result is the same as a new reduction. The
    coefficients a do not change. Cases marked in ``bad`` keep the right
    sides ``b0`` of their harmless system.

    Parameters
    ----------
    jac, rhs : np.ndarray
        Newton matrices and the new right sides [-], shapes (B, 3 n, 3 n)
        and (B, 3 n).
    split : np.ndarray
        Last upper node in storage order for each case.
    wall : int
        Number of surface nodes.
    b0 : np.ndarray
        Right sides of the first reduction, shape (3, B, n).
    bad, pivots, scale : np.ndarray
        The marks, pivot rows and factors of :func:`reduce_stations_steps`.

    Returns
    -------
    np.ndarray
        Right sides for theta, the third variable and the reduced system,
        shape (3, B, n).
    """
    if _ktn.is_enabled():
        return _ktn.reduce_right_side(jac, rhs, split, wall, b0, bad, pivots, scale)
    return _reduce_right_side_numba(jac, rhs, split, wall, b0, bad, pivots, scale)


@njit(cache=True, nogil=True)
def _reduce_right_side_numba(jac, rhs, split, wall, b0, bad, pivots, scale):
    """Return the right sides b of :func:`reduce_stations` for a new right side of the same matrices.

    The operations on the right-side column are those of
    :func:`reduce_stations_steps`, in the same order, with its pivot rows
    and factors; the result is the same as a new reduction. The
    coefficients a do not change. Cases marked in ``bad`` keep the right
    sides ``b0`` of their harmless system.

    Parameters
    ----------
    jac, rhs : np.ndarray
        Newton matrices and the new right sides [-], shapes (B, 3 n, 3 n)
        and (B, 3 n).
    split : np.ndarray
        Last upper node in storage order for each case.
    wall : int
        Number of surface nodes.
    b0 : np.ndarray
        Right sides of the first reduction, shape (3, B, n).
    bad, pivots, scale : np.ndarray
        The marks, pivot rows and factors of :func:`reduce_stations_steps`.

    Returns
    -------
    np.ndarray
        Right sides for theta, the third variable and the reduced system,
        shape (3, B, n).
    """
    nb, n3 = rhs.shape
    n = n3 // 3
    b = b0.copy()
    w = np.empty(3)
    for k in range(nb):
        if bad[k]:
            continue
        for i in range(n):
            g = split[k] - i if i <= split[k] else i
            p, q = _neighbours(g, split[k], wall)
            for r in range(3):
                row = 3 * g + r
                w[r] = rhs[k, row]
                for u in (p, q):
                    if u < 0:
                        continue
                    for v in range(2):
                        f = jac[k, row, 3 * u + 2 * v]
                        if f != 0.0:
                            w[r] -= f * b[v, k, u]
            for v in range(2):
                pivot = pivots[k, g, v]
                x = w[pivot]
                w[pivot] = w[v]
                w[v] = x / scale[k, g, v, v]
                for r in range(3):
                    if r != v:
                        w[r] -= scale[k, g, v, r] * w[v]
            for r in range(3):
                b[r, k, g] = w[r]
    return b


def recover(rhs, a, b, mass, bad):
    """Recover the other two increments from the mixed mass step.

    Parameters
    ----------
    rhs : np.ndarray
        Negative residuals [-], shape (B, 3 n).
    a, b : np.ndarray
        Coefficients and right sides from ``reduce_stations``, shapes
        (3, B, n, n) and (3, B, n).
    mass : np.ndarray
        Mass defect or displacement thickness increments [m], shape (B, n).
    bad : np.ndarray
        Mask of cases with a failed elimination or solve, shape (B,).

    Returns
    -------
    np.ndarray
        Steps in station order (theta [m], mixed variable [m], N or
        square root of the shear coefficient [-]), shape (B, 3 n).
        Failed cases have zero steps.
    """
    if _ktn.is_enabled():
        return _ktn.recover(rhs, a, b, mass, bad)
    return _recover_numba(rhs, a, b, mass, bad)


@njit(cache=True, nogil=True)
def _recover_numba(rhs, a, b, mass, bad):
    """Recover the other two increments from the mixed mass step.

    Parameters
    ----------
    rhs : np.ndarray
        Negative residuals [-], shape (B, 3 n).
    a, b : np.ndarray
        Coefficients and right sides from ``reduce_stations``, shapes
        (3, B, n, n) and (3, B, n).
    mass : np.ndarray
        Mass defect or displacement thickness increments [m], shape (B, n).
    bad : np.ndarray
        Mask of cases with a failed elimination or solve, shape (B,).

    Returns
    -------
    np.ndarray
        Steps in station order (theta [m], mixed variable [m], N or
        square root of the shear coefficient [-]), shape (B, 3 n).
        Failed cases have zero steps.
    """
    nb, n = mass.shape
    out = np.zeros_like(rhs)
    for k in range(nb):
        if bad[k]:
            continue
        for g in range(n):
            out[k, 3 * g + 1] = mass[k, g]
            for v in range(2):
                x = b[v, k, g]
                for j in range(n):
                    x -= a[v, k, g, j] * mass[k, j]
                out[k, 3 * g + 2 * v] = x
    return out


@njit(cache=True, inline="always")
def _row_ok(jac, rhs, step, k, r):
    """Check the backward error against the absolute terms in this equation.

    Parameters
    ----------
    jac, rhs : np.ndarray
        Full Newton matrices and negative residuals [-], shapes
        (B, 3 n, 3 n) and (B, 3 n).
    step : np.ndarray
        Station increments ([m], [m], [-]), shape (B, 3 n).
    k, r : int
        Case index and row index.

    Returns
    -------
    bool
        True if the error and scale are finite and the row meets the bound.
    """
    error = -rhs[k, r]
    scale = abs(error)
    for j in range(rhs.shape[1]):
        term = jac[k, r, j] * step[k, j]
        error += term
        scale += abs(term)
    bound = 8 * (rhs.shape[1] + 1) * np.finfo(np.float64).eps
    return np.isfinite(error) and np.isfinite(scale) and abs(error) <= bound * scale


def check_serial(jac, rhs, step):
    """Check each case in order until a row fails or all rows pass.

    Parameters
    ----------
    jac, rhs : np.ndarray
        Full Newton matrices and negative residuals [-], shapes
        (B, 3 n, 3 n) and (B, 3 n).
    step : np.ndarray
        Station increments ([m], [m], [-]), shape (B, 3 n).

    Returns
    -------
    np.ndarray
        Boolean mask of cases that meet the bound in every row, shape (B,).
    """
    if _ktn.is_enabled():
        return _ktn.check_residual(jac, rhs, step)
    return _check_serial_numba(jac, rhs, step)


@njit(cache=True, nogil=True)
def _check_serial_numba(jac, rhs, step):
    """Check each case in order until a row fails or all rows pass.

    Parameters
    ----------
    jac, rhs : np.ndarray
        Full Newton matrices and negative residuals [-], shapes
        (B, 3 n, 3 n) and (B, 3 n).
    step : np.ndarray
        Station increments ([m], [m], [-]), shape (B, 3 n).

    Returns
    -------
    np.ndarray
        Boolean mask of cases that meet the bound in every row, shape (B,).
    """
    nb, n3 = rhs.shape
    ok = np.ones(nb, dtype=np.bool_)
    for k in range(nb):
        for r in range(n3):
            if not _row_ok(jac, rhs, step, k, r):
                ok[k] = False
                break
    return ok


def check_parallel(jac, rhs, step):
    """Run independent row checks in parallel with the same summation order.

    Parameters
    ----------
    jac, rhs : np.ndarray
        Full Newton matrices and negative residuals [-], shapes (B, 3 n, 3 n)
        and (B, 3 n).
    step : np.ndarray
        Station increments ([m], [m], [-]), shape (B, 3 n).

    Returns
    -------
    np.ndarray
        Boolean mask of cases that meet the bound in every row, shape (B,).
    """
    if _ktn.is_enabled():
        return _ktn.check_residual(jac, rhs, step)
    return _check_parallel_numba(jac, rhs, step)


@njit(cache=True, nogil=True, parallel=True)
def _check_parallel_numba(jac, rhs, step):
    """Run independent row checks in parallel with the same summation order.

    Parameters
    ----------
    jac, rhs : np.ndarray
        Full Newton matrices and negative residuals [-], shapes
        (B, 3 n, 3 n) and (B, 3 n).
    step : np.ndarray
        Station increments ([m], [m], [-]), shape (B, 3 n).

    Returns
    -------
    np.ndarray
        Boolean mask of cases that meet the bound in every row, shape (B,).
    """
    nb, n3 = rhs.shape
    rows = np.empty((nb, n3), dtype=np.bool_)
    for i in prange(nb * n3):
        k, r = i // n3, i % n3
        rows[k, r] = _row_ok(jac, rhs, step, k, r)
    ok = np.empty(nb, dtype=np.bool_)
    for k in range(nb):
        ok[k] = rows[k].all()
    return ok
