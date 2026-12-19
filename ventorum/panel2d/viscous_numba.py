# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Compiled (Numba) kernels of the Ventorum-2D viscous solver.

The functions here compute the same quantities as the numpy reference
code on the host (numpy float64):

* :func:`evaluate` gives the residuals and the exact Jacobians of all
  station equations of a batch (the work of
  :func:`ventorum.panel2d.vii._evaluate` with the numpy backend);
* :func:`march_side` and :func:`march_wake` give the direct and the
  quasi-simultaneous marches of the first estimate (the work of
  :func:`ventorum.panel2d.vii._march_side_reference` and of the wake loop
  of :func:`ventorum.panel2d.vii.initial_state`), with the station Newton
  iteration of :func:`ventorum.ibl2d.march.station_newton`;
* :func:`newton_matrix` gives the Newton matrix in the station variables
  from the Jacobians of :func:`evaluate` (the chain rule of
  :func:`ventorum.panel2d.vii._residual_m`);
* :func:`shape_and_edge` and :func:`limit_step` give the step control of
  the Newton and Levenberg-Marquardt steps (the work of
  :func:`ventorum.panel2d.vii._shape_and_edge` and
  :func:`ventorum.panel2d.vii._limit_step`, with the rank-2 edge solve of
  :func:`ventorum.panel2d.vii._rank2_solver`);
* :func:`sheet_velocity` gives the velocity of the vortex sheet of the
  airfoil at one point (the wake trace of
  :func:`ventorum.panel2d.coupling.build_coupling_system`; linear-vortex
  and constant-source panels, J. Katz and A. Plotkin, "Low-Speed
  Aerodynamics", 2nd ed., Cambridge University Press, 2001, chapter 11).

The equations, the closures and the station Newton iteration are those of
:mod:`ventorum.ibl2d.equations`, :mod:`ventorum.ibl2d.closure`,
:mod:`ventorum.ibl2d.transition` and :mod:`ventorum.ibl2d.march`, in the
same order of operations. The numpy code stays the reference: the tests
(``tests/test_panel2d_viscous_speed.py``) require both paths to agree to
round-off. The sources of the equations (Drela and Giles 1987; Drela 1986;
Veldman 2009 for the interaction law) are given in those modules.

Forward-mode derivatives: a dual number is a tuple ``(value, d)`` where
``d`` holds the derivatives with respect to at most 12 independent
variables (the 12 variables of the interval after the transition
interval; unused entries stay zero). The arithmetic applies the same
chain rule as :class:`ventorum.ibl2d.dual.Dual`. The tuples stay in
registers, so an equation costs no memory allocation.

The 3 x 3 linear systems of the station Newton iteration are solved by
Gaussian elimination with partial pivoting (G. H. Golub and C. F. Van Loan,
"Matrix Computations", 4th ed., Johns Hopkins University Press, 2013,
algorithm 3.4.1), not by LAPACK; the results agree to round-off.
"""

from __future__ import annotations

import math

import numpy as np

try:
    from numba import njit

    HAVE_NUMBA = True
except ImportError:  # pragma: no cover - numba is a dependency
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        """Return the function unchanged (no Numba: plain Python, slow)."""
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

__all__ = ["HAVE_NUMBA", "evaluate", "evaluate_residuals", "evaluate_coo", "coo_indices", "newton_matrix", "march_side",
           "march_wake", "flat_lists", "sheet_velocity", "shape_and_edge",
           "limit_step", "transition_rates"]

#: Interval kind codes, the same as in :mod:`ventorum.ibl2d.equations`.
LAMINAR, TURBULENT, WAKE, TRANSITION, POST = 0, 1, 2, 3, 4
#: Constants of :mod:`ventorum.ibl2d.closure` and :mod:`ventorum.ibl2d.equations`.
LAG_CONSTANT = 5.6
EQUILIBRIUM_A = 6.7
TRANSITION_CTAU_FACTOR = 0.7
_LN10 = math.log(10.0)
#: Number of derivative entries of a dual number.
NDER = 12
_Z = (0.0,) * NDER


def _unit(k):
    return tuple(1.0 if i == k else 0.0 for i in range(NDER))


#: Unit seeds of the independent variables.
_E = tuple(_unit(k) for k in range(NDER))


def flat_lists(lists):
    """Return the equation lists of a batch as flat arrays for :func:`evaluate`.

    Parameters
    ----------
    lists : ventorum.panel2d.vii._Lists
        Equation index lists of a batch.

    Returns
    -------
    tuple
        Interval arrays (kind, b, g0, g1, g2, dxi, dxi0, wf, nc, onset), similarity
        arrays (b, g, gu, gl, cu, cl, ds) and trailing-edge arrays (b, gu,
        gl, gw, gap, tu, tl).
    """
    kinds, cols = [], {k: [] for k in ("b", "g0", "g1", "g2", "dxi", "dxi0", "wf", "nc", "onset")}
    for kind, lst in lists.kinds.items():
        if lst["b"].size == 0:
            continue
        kinds.append(np.full(lst["b"].size, kind, dtype=np.int64))
        for k in cols:
            cols[k].append(lst[k])

    def cat(parts, dtype):
        return np.ascontiguousarray(np.concatenate(parts) if parts else np.zeros(0), dtype=dtype)

    ints = ("b", "g0", "g1", "g2")
    interval = (cat(kinds, np.int64),) + tuple(
        cat(cols[k], np.int64 if k in ints else np.bool_ if k == "onset" else np.float64) for k in cols)
    sm = lists.sim
    sim = tuple(np.ascontiguousarray(sm[k], dtype=np.int64 if k in ("b", "g", "gu", "gl") else np.float64)
                for k in ("b", "g", "gu", "gl", "cu", "cl", "ds"))
    te = lists.te
    tes = tuple(np.ascontiguousarray(te[k], dtype=np.int64 if k in ("b", "gu", "gl", "gw") else
                                     (np.bool_ if k in ("tu", "tl") else np.float64))
                for k in ("b", "gu", "gl", "gw", "gap", "tu", "tl"))
    return interval, sim, tes


@njit(cache=True, inline="always")
def _interval_kind(j, t):
    """Return the equation kind at interval j for transition at t."""
    if j < t:
        return LAMINAR
    if j == t:
        return TRANSITION
    return POST if j == t + 1 else TURBULENT


@njit(cache=True, nogil=True)
def _case_intervals(sides, s, wake_len, itr, forced, weights, onset, ncrit):
    """Group the intervals of one case in the order of :func:`flat_lists`.

    The surface coordinate s and the wake panel lengths are in m. The
    two sides run from stagnation to the trailing edge. Keep this order
    within each group, also for the interval after a forced transition.
    """
    counts = np.zeros(5, dtype=np.int64)
    for side in range(2):
        for j in range(len(sides[side]) - 1):
            counts[_interval_kind(j, itr[side])] += 1
    counts[WAKE] = len(wake_len)
    ends = np.cumsum(counts)
    pos = ends - counts
    size = ends[-1]
    kind = np.empty(size, dtype=np.int64)
    g0 = np.empty_like(kind)
    g1 = np.empty_like(kind)
    g2 = np.empty_like(kind)
    dx = np.empty(size)
    dx0 = np.empty(size)
    wf = np.full(size, 2.0)
    predict = np.zeros(size, dtype=np.bool_)
    for side in range(2):
        nodes = sides[side]
        t = itr[side]
        for j in range(len(nodes) - 1):
            k = _interval_kind(j, t)
            p = pos[k]
            pos[k] += 1
            kind[p] = k
            g0[p], g1[p], g2[p] = nodes[max(j - 1, 0)], nodes[j], nodes[j + 1]
            dx[p] = abs(s[g2[p]] - s[g1[p]])
            dx0[p] = abs(s[g1[p]] - s[g0[p]]) if j else dx[p]
            if forced[side] == (t if k == POST else j):
                wf[p] = weights[side]
            predict[p] = onset[side]
    for j in range(len(wake_len)):
        p = pos[WAKE] + j
        kind[p] = WAKE
        g0[p] = g1[p] = len(s) + j
        g2[p] = len(s) + j + 1
        dx[p] = dx0[p] = wake_len[j]
    return ends, (kind, np.zeros_like(kind), g0, g1, g2, dx, dx0, wf, np.full(size, ncrit), predict)


@njit(cache=True, nogil=True)
def _first_transition(x, dx, rate, possible, itr, ncrit, eps, trip, check):
    """Find the first interval that needs a transition check on one side.

    Use the numpy growth rates [1/m] and lengths [m] from the structure
    update. Keep the tie band at the current interval. A possible onset
    still needs the local laminar prediction of Drela and Giles (1987).
    """
    for j in range(len(rate)):
        band = (-eps if j == itr else eps) * dx[j] * rate[j]
        if check and possible[j] and x[j, 2] < ncrit:
            return j
        if x[j, 2] + dx[j] * rate[j] >= ncrit + band or j == trip:
            return j
    return len(rate)


# ---------------------------------------------------------------------------
# Dual-number arithmetic (the chain rule of ventorum.ibl2d.dual.Dual)
# ---------------------------------------------------------------------------


@njit(cache=True, inline="always")
def _add(a, b):
    """Return a + b."""
    ad = a[1]
    bd = b[1]
    return (a[0] + b[0], (ad[0] + bd[0], ad[1] + bd[1], ad[2] + bd[2], ad[3] + bd[3], ad[4] + bd[4], ad[5] + bd[5], ad[6] + bd[6], ad[7] + bd[7], ad[8] + bd[8], ad[9] + bd[9], ad[10] + bd[10], ad[11] + bd[11]))


@njit(cache=True, inline="always")
def _sub(a, b):
    """Return a - b."""
    ad = a[1]
    bd = b[1]
    return (a[0] - b[0], (ad[0] - bd[0], ad[1] - bd[1], ad[2] - bd[2], ad[3] - bd[3], ad[4] - bd[4], ad[5] - bd[5], ad[6] - bd[6], ad[7] - bd[7], ad[8] - bd[8], ad[9] - bd[9], ad[10] - bd[10], ad[11] - bd[11]))


@njit(cache=True, inline="always")
def _rsubs(s, a):
    """Return s - a for a scalar s."""
    ad = a[1]
    return (s - a[0], (-ad[0], -ad[1], -ad[2], -ad[3], -ad[4], -ad[5], -ad[6], -ad[7], -ad[8], -ad[9], -ad[10], -ad[11]))


@njit(cache=True, inline="always")
def _neg(a):
    """Return -a."""
    ad = a[1]
    return (-a[0], (-ad[0], -ad[1], -ad[2], -ad[3], -ad[4], -ad[5], -ad[6], -ad[7], -ad[8], -ad[9], -ad[10], -ad[11]))


@njit(cache=True, inline="always")
def _mul(a, b):
    """Return a * b."""
    av, ad = a
    bv, bd = b
    return (av * bv, (ad[0] * bv + bd[0] * av, ad[1] * bv + bd[1] * av, ad[2] * bv + bd[2] * av, ad[3] * bv + bd[3] * av, ad[4] * bv + bd[4] * av, ad[5] * bv + bd[5] * av, ad[6] * bv + bd[6] * av, ad[7] * bv + bd[7] * av, ad[8] * bv + bd[8] * av, ad[9] * bv + bd[9] * av, ad[10] * bv + bd[10] * av, ad[11] * bv + bd[11] * av))


@njit(cache=True, inline="always")
def _muls(a, s):
    """Return a * s for a scalar s."""
    ad = a[1]
    return (a[0] * s, (ad[0] * s, ad[1] * s, ad[2] * s, ad[3] * s, ad[4] * s, ad[5] * s, ad[6] * s, ad[7] * s, ad[8] * s, ad[9] * s, ad[10] * s, ad[11] * s))


@njit(cache=True, inline="always")
def _divs(a, s):
    """Return a / s for a scalar s."""
    ad = a[1]
    return (a[0] / s, (ad[0] / s, ad[1] / s, ad[2] / s, ad[3] / s, ad[4] / s, ad[5] / s, ad[6] / s, ad[7] / s, ad[8] / s, ad[9] / s, ad[10] / s, ad[11] / s))


@njit(cache=True, inline="always")
def _div(a, b):
    """Return a / b (the value is a * (1 / b), as in the reference)."""
    ad = a[1]
    bd = b[1]
    inv = 1.0 / b[0]
    v = a[0] * inv
    return (v, ((ad[0] - bd[0] * v) * inv, (ad[1] - bd[1] * v) * inv, (ad[2] - bd[2] * v) * inv, (ad[3] - bd[3] * v) * inv, (ad[4] - bd[4] * v) * inv, (ad[5] - bd[5] * v) * inv, (ad[6] - bd[6] * v) * inv, (ad[7] - bd[7] * v) * inv, (ad[8] - bd[8] * v) * inv, (ad[9] - bd[9] * v) * inv, (ad[10] - bd[10] * v) * inv, (ad[11] - bd[11] * v) * inv))


@njit(cache=True, inline="always")
def _rdivs(s, a):
    """Return s / a for a scalar s."""
    ad = a[1]
    inv = 1.0 / a[0]
    v = s * inv
    f = v * inv
    return (v, (-ad[0] * f, -ad[1] * f, -ad[2] * f, -ad[3] * f, -ad[4] * f, -ad[5] * f, -ad[6] * f, -ad[7] * f, -ad[8] * f, -ad[9] * f, -ad[10] * f, -ad[11] * f))


@njit(cache=True, inline="always")
def _log(a):
    """Return log(a)."""
    av, ad = a
    return (math.log(av), (ad[0] / av, ad[1] / av, ad[2] / av, ad[3] / av, ad[4] / av, ad[5] / av, ad[6] / av, ad[7] / av, ad[8] / av, ad[9] / av, ad[10] / av, ad[11] / av))


@njit(cache=True, inline="always")
def _sqrt(a):
    """Return sqrt(a)."""
    ad = a[1]
    v = math.sqrt(a[0])
    f = 0.5 / v
    return (v, (ad[0] * f, ad[1] * f, ad[2] * f, ad[3] * f, ad[4] * f, ad[5] * f, ad[6] * f, ad[7] * f, ad[8] * f, ad[9] * f, ad[10] * f, ad[11] * f))


@njit(cache=True, inline="always")
def _lift1(v, p0, x0):
    """Return a closure value with the derivatives of one input (x0: dual)."""
    d0 = x0[1]
    return (v, (d0[0] * p0, d0[1] * p0, d0[2] * p0, d0[3] * p0, d0[4] * p0, d0[5] * p0, d0[6] * p0, d0[7] * p0, d0[8] * p0, d0[9] * p0, d0[10] * p0, d0[11] * p0))


@njit(cache=True, inline="always")
def _lift2(v, p0, x0, p1, x1):
    """Return a closure value with the derivatives of two inputs."""
    d0 = x0[1]
    d1 = x1[1]
    return (v, (d0[0] * p0 + d1[0] * p1, d0[1] * p0 + d1[1] * p1, d0[2] * p0 + d1[2] * p1, d0[3] * p0 + d1[3] * p1, d0[4] * p0 + d1[4] * p1, d0[5] * p0 + d1[5] * p1, d0[6] * p0 + d1[6] * p1, d0[7] * p0 + d1[7] * p1, d0[8] * p0 + d1[8] * p1, d0[9] * p0 + d1[9] * p1, d0[10] * p0 + d1[10] * p1, d0[11] * p0 + d1[11] * p1))


@njit(cache=True, inline="always")
def _lift3(v, p0, x0, p1, x1, p2, x2):
    """Return a closure value with the derivatives of three inputs."""
    d0 = x0[1]
    d1 = x1[1]
    d2 = x2[1]
    return (v, (d0[0] * p0 + d1[0] * p1 + d2[0] * p2, d0[1] * p0 + d1[1] * p1 + d2[1] * p2, d0[2] * p0 + d1[2] * p1 + d2[2] * p2, d0[3] * p0 + d1[3] * p1 + d2[3] * p2, d0[4] * p0 + d1[4] * p1 + d2[4] * p2, d0[5] * p0 + d1[5] * p1 + d2[5] * p2, d0[6] * p0 + d1[6] * p1 + d2[6] * p2, d0[7] * p0 + d1[7] * p1 + d2[7] * p2, d0[8] * p0 + d1[8] * p1 + d2[8] * p2, d0[9] * p0 + d1[9] * p1 + d2[9] * p2, d0[10] * p0 + d1[10] * p1 + d2[10] * p2, d0[11] * p0 + d1[11] * p1 + d2[11] * p2))


@njit(cache=True, inline="always")
def _const(value, like):
    """Return a constant with the shape of a dual (like * 0 + value, as in the reference)."""
    ld = like[1]
    return (like[0] * 0.0 + value, (ld[0] * 0.0, ld[1] * 0.0, ld[2] * 0.0, ld[3] * 0.0, ld[4] * 0.0, ld[5] * 0.0, ld[6] * 0.0, ld[7] * 0.0, ld[8] * 0.0, ld[9] * 0.0, ld[10] * 0.0, ld[11] * 0.0))


@njit(cache=True, inline="always")
def _adds(a, s):
    """Return a + s for a scalar s."""
    return (a[0] + s, a[1])


@njit(cache=True, inline="always")
def _subs(a, s):
    """Return a - s for a scalar s."""
    return (a[0] - s, a[1])


@njit(cache=True, inline="always")
def _nanmax(a, b):
    """Return max(a, b) with the NaN rule of numpy.maximum."""
    if a != a:
        return a
    if b != b:
        return b
    return a if a >= b else b


@njit(cache=True, inline="always")
def _pymin(a, b):
    """Return min(a, b) with the rule of the Python built-in (first argument on a tie or NaN)."""
    return b if b < a else a


@njit(cache=True, inline="always")
def _pymax(a, b):
    """Return max(a, b) with the rule of the Python built-in (first argument on a tie or NaN)."""
    return b if b > a else a


# ---------------------------------------------------------------------------
# Closures (scalar copies of ventorum.ibl2d.closure and ventorum.ibl2d.transition)
# ---------------------------------------------------------------------------


@njit(cache=True, inline="always")
def _pos(x):
    """Return max(x, 0) as the reference (0 * x below zero)."""
    return x if x > 0.0 else 0.0 * x


@njit(cache=True)
def laminar_h_star(H):
    """Return the laminar energy shape factor (C1) and dH*/dH; see :func:`ventorum.ibl2d.closure.laminar_h_star`."""
    a = _pos(4.0 - H)
    b = _pos(H - 4.0)
    if H < 4.0:
        return 1.515 + 0.076 * a * a / H, -0.076 * a * (H + 4.0) / (H * H)
    return 1.515 + 0.040 * b * b / H, 0.040 * b * (H + 4.0) / (H * H)


@njit(cache=True)
def laminar_cf_factor(H):
    """Return Re_theta Cf / 2 (C2) and its derivative; see :func:`ventorum.ibl2d.closure.laminar_cf_factor`."""
    if H < 7.4:
        a = _pos(7.4 - H)
        hm1 = H - 1.0
        return -0.067 + 0.01977 * a * a / hm1, -0.01977 * a * (H + 5.4) / (hm1 * hm1)
    hm6 = H - 6.0
    q = 1.0 - 1.4 / hm6
    return -0.067 + 0.022 * q * q, 0.044 * q * 1.4 / (hm6 * hm6)


@njit(cache=True)
def laminar_dissipation_factor(H):
    """Return Re_theta 2 CD / H* (C3) and its derivative; see the reference closure."""
    if H < 4.0:
        a = _pos(4.0 - H)
        return 0.207 + 0.00205 * a**5.5, -0.00205 * 5.5 * a**4.5
    b = _pos(H - 4.0)
    den = 1.0 + 0.02 * b * b
    return 0.207 - 0.003 * b * b / den, -0.006 * b / (den * den)


@njit(cache=True, inline="always")
def _h0(Rt):
    """Return H0 of the turbulent H* relation and dH0/dRt (C4)."""
    if Rt > 400.0:
        return 3.0 + 400.0 / Rt, -400.0 / (Rt * Rt)
    return 4.0 + 0.0 * Rt, 0.0 * Rt


@njit(cache=True)
def separation_shape_factor(Rt):
    """Return the turbulent branch point H0 of H* (C4).

    H0 is a strict minimum only for Rt > (1.6 / 0.165)**2.
    See :func:`ventorum.ibl2d.closure.separation_shape_factor`.
    """
    return _h0(Rt)[0]


@njit(cache=True)
def turbulent_h_star(H, Rt):
    """Return the turbulent energy shape factor (C4) and its derivatives; see the reference closure."""
    h0, dh0 = _h0(Rt)
    base = 1.505 + 4.0 / Rt
    dbase = -4.0 / (Rt * Rt)
    if H < h0:
        sq = math.sqrt(Rt)
        k = 0.165 - 1.6 / sq
        dk = 0.8 / (Rt * sq)
        a = _pos(h0 - H)
        a06 = a**0.6
        a16 = a06 * a
        hs = base + k * a16 / H
        dh = -k * a06 * (0.6 * H + h0) / (H * H)
        dr = dbase + dk * a16 / H + k * 1.6 * a06 / H * dh0
        return hs, dh, dr
    d = _pos(H - h0)
    lr = math.log(Rt)
    q = d + 4.0 / lr
    br = 0.04 / H + 0.007 * lr / (q * q)
    hs = base + d * d * br
    dbr_dh = -0.04 / (H * H) - 0.014 * lr / (q * q * q)
    dh = 2.0 * d * br + d * d * dbr_dh
    dd_dr = -dh0
    dq_dr = -dh0 - 4.0 / (lr * lr * Rt)
    dbr_dr = 0.007 / (Rt * q * q) - 0.014 * lr / (q * q * q) * dq_dr
    dr = dbase + 2.0 * d * dd_dr * br + d * d * dbr_dr
    return hs, dh, dr


@njit(cache=True)
def turbulent_cf(H, Rt):
    """Return the turbulent skin-friction coefficient (C5) and its derivatives; see the reference closure."""
    l10 = math.log(Rt) / _LN10
    p = -1.74 - 0.31 * H
    a = 0.3 * math.exp(-1.33 * H) * math.exp(p * math.log(l10))
    da_dh = a * (-1.33 - 0.31 * math.log(l10))
    da_dr = a * p / (l10 * Rt * _LN10)
    t = math.tanh(4.0 - H / 0.875)
    b = 0.00011 * (t - 1.0)
    db_dh = -0.00011 * (1.0 - t * t) / 0.875
    return a + b, da_dh + db_dh, da_dr


@njit(cache=True, inline="always")
def slip_velocity(H, hs):
    """Return the normalized slip velocity Us (C6) and its derivatives."""
    fac = 1.0 - (4.0 / 3.0) * (H - 1.0) / H
    return 0.5 * hs * fac, -2.0 * hs / (3.0 * H * H), 0.5 * fac


@njit(cache=True, inline="always")
def equilibrium_shear_coefficient(H, hs, us):
    """Return the equilibrium shear-stress coefficient (C7) and its derivatives."""
    hm1 = H - 1.0
    c = hs * 0.015 / (1.0 - us) * hm1**3.0 / H**3.0
    return c, c * 3.0 / (H * hm1), c / hs, c / (1.0 - us)


@njit(cache=True, inline="always")
def turbulent_dissipation(cf, us, ct):
    """Return the turbulent dissipation coefficient (C8) and its derivatives."""
    return 0.5 * cf * us + ct * (1.0 - us), 0.5 * us, 0.5 * cf - ct, 1.0 - us


@njit(cache=True, inline="always")
def layer_thickness(th, H):
    """Return the boundary-layer thickness delta (C10) and its derivatives."""
    hm1 = H - 1.0
    fac = 3.15 + 1.72 / hm1 + H
    return th * fac, fac, th * (1.0 - 1.72 / (hm1 * hm1))


@njit(cache=True)
def critical_re_theta(H):
    """Return Re_theta0 (E1) and its derivative; see :func:`ventorum.ibl2d.transition.critical_re_theta`."""
    u = 1.0 / (H - 1.0)
    du = -u * u
    a = 1.415 * u - 0.489
    t = math.tanh(20.0 * u - 12.9)
    lg = a * t + 3.295 * u + 0.44
    dlg = (1.415 * t + a * (1.0 - t * t) * 20.0 + 3.295) * du
    r0 = math.exp(_LN10 * lg)
    return r0, r0 * _LN10 * dlg


@njit(cache=True)
def amplification_rate(H):
    """Return dN/dRe_theta (E2) and its derivative; see :func:`ventorum.ibl2d.transition.amplification_rate`."""
    t = math.tanh(1.5 * H - 4.65)
    b = 2.4 * H - 3.7 + 2.5 * t
    db = 2.4 + 3.75 * (1.0 - t * t)
    s = math.sqrt(b * b + 0.25)
    return 0.01 * s, 0.01 * b * db / s


@njit(cache=True)
def growth_factor(H):
    """Return theta dRe_theta/dxi (E3) and its derivative; see :func:`ventorum.ibl2d.transition.growth_factor`."""
    hm1 = H - 1.0
    h4 = H - 4.0
    p = 0.058 * h4 * h4 / hm1 - 0.068
    dp = 0.058 * (2.0 * h4 * hm1 - h4 * h4) / (hm1 * hm1)
    ell = (6.54 * H - 14.07) / (H * H)
    dell = (6.54 * H - 2.0 * (6.54 * H - 14.07)) / (H * H * H)
    return 0.5 * (p + ell), 0.5 * (dp + dell)


@njit(cache=True)
def transition_growth_rate(H, th, rt):
    """Return dN/dxi (E4) and its derivatives; see :func:`ventorum.ibl2d.transition.transition_growth_rate`."""
    a, da = amplification_rate(H)
    rho, drho = growth_factor(H)
    r0 = critical_re_theta(H)[0]
    rate = a * rho / th
    zero = 0.0 * rate
    if rt > r0:
        return rate, (da * rho + a * drho) / th, -rate / th, zero
    return zero, zero, zero, zero


@njit(cache=True)
def ctau_start(th, ds, ue, re):
    """Return sqrt(TRANSITION_CTAU_FACTOR Ctau_eq) of a state (values only)."""
    h = ds / th
    rt = ue * th * re
    hs = turbulent_h_star(h, rt)[0]
    us = slip_velocity(h, hs)[0]
    ceq = equilibrium_shear_coefficient(h, hs, us)[0]
    return math.sqrt(TRANSITION_CTAU_FACTOR * ceq)


# The three envelope closures again, inlined with the numpy error model: a zero divisor gives inf or
# NaN as in numpy (the closures above raise ZeroDivisionError, as Python).
_amplification_rate_ieee = njit(inline="always", error_model="numpy")(amplification_rate.py_func)
_growth_factor_ieee = njit(inline="always", error_model="numpy")(growth_factor.py_func)
_critical_re_theta_ieee = njit(inline="always", error_model="numpy")(critical_re_theta.py_func)


@njit(cache=True, nogil=True, error_model="numpy")
def transition_rates(x, ds, ue, stop, re, ncrit, dx):
    """Return the laminar growth rates and the possible-onset marks of the first stations of a side.

    The values of the structure update of :func:`ventorum.panel2d.vii._update_structure`:
    with H = delta_star / theta, the growth is (dN/dRe_theta) rho / theta
    (E2, E3 of :mod:`ventorum.ibl2d.transition`; Drela and Giles 1987).
    The rate is the growth where Re_theta > Re_theta0 (E1), else 0. A
    station is a possible onset where Re_theta <= Re_theta0, the growth is
    positive and N + dx growth reaches ncrit. NaN values give no rate and
    no onset, as the numpy code.

    Parameters
    ----------
    x : np.ndarray
        Station variables of the side (theta [m], second variable, N [-]), shape (m, 3).
    ds : np.ndarray
        Displacement thicknesses of the side [m], shape (m,).
    ue : np.ndarray
        Edge velocities of the side [-], shape (m,).
    stop : int
        Number of stations to evaluate.
    re : float
        Reynolds number per unit length [1/m].
    ncrit : float
        Critical amplification exponent [-].
    dx : np.ndarray
        Interval lengths of the side [m], shape (m - 1,).

    Returns
    -------
    tuple of np.ndarray
        Rates [1/m] and possible-onset marks, shape (stop,).
    """
    rate = np.empty(stop)
    possible = np.empty(stop, dtype=np.bool_)
    for j in range(stop):
        th = x[j, 0]
        h = ds[j] / th
        growth = _amplification_rate_ieee(h)[0] * _growth_factor_ieee(h)[0] / th
        active = ue[j] * th * re > _critical_re_theta_ieee(h)[0]
        rate[j] = growth if active else 0.0
        possible[j] = (not active) and growth > 0.0 and x[j, 2] + dx[j] * growth >= ncrit
    return rate, possible


# ---------------------------------------------------------------------------
# Equations (copies of ventorum.ibl2d.equations on dual numbers)
# ---------------------------------------------------------------------------


@njit(cache=True)
def _inv_log_mean(u1, u2):
    """Return ln(u2/u1) / (u2 - u1) with its derivatives (series for small steps)."""
    a = u1[0]
    x = u2[0] / a - 1.0
    small = abs(x) < 1e-3
    if small:
        phi = 1.0 - x / 2.0 + x * x / 3.0 - x**3.0 / 4.0 + x**4.0 / 5.0
        dphi = -0.5 + 2.0 * x / 3.0 - 0.75 * x * x + 0.8 * x**3.0
    else:
        xs = x
        lg = math.log(1.0 + xs)
        phi = lg / xs
        dphi = (xs / (1.0 + xs) - lg) / (xs * xs)
    q = phi / a
    dq_du1 = -(phi + dphi * (1.0 + x)) / (a * a)
    dq_du2 = dphi / (a * a)
    return _lift2(q, dq_du1, u1, dq_du2, u2)


@njit(cache=True)
def laminar_terms(th, ds, nn, ue, re):
    """Return the laminar station terms (H, H*, amom, ake, src3, rtil, exc) as dual numbers."""
    h = _div(ds, th)
    rt = _muls(_mul(ue, th), re)
    v, p = laminar_h_star(h[0])
    hs = _lift1(v, p, h)
    v, p = laminar_cf_factor(h[0])
    f = _lift1(v, p, h)
    v, p = laminar_dissipation_factor(h[0])
    g = _lift1(v, p, h)
    den = _muls(_mul(th, th), re)
    v, p0, p1, p2 = transition_growth_rate(h[0], th[0], rt[0])
    rate = _lift3(v, p0, h, p1, th, p2, rt)
    v, p = amplification_rate(h[0])
    dndr = _lift1(v, p, h)
    v, p = growth_factor(h[0])
    rho = _lift1(v, p, h)
    v, p = critical_re_theta(h[0])
    r0 = _lift1(v, p, h)
    amom = _div(f, den)
    ake = _div(_sub(g, f), den)
    rtil = _div(_mul(dndr, rho), th)
    exc = _sub(rt, r0)
    return h, hs, amom, ake, rate, rtil, exc


@njit(cache=True)
def turbulent_terms(th, ds, c, ue, re, wake):
    """Return the turbulent or wake station terms (H, H*, amom, ake, src3) as dual numbers."""
    h = _div(ds, th)
    rt = _muls(_mul(ue, th), re)
    v, p0, p1 = turbulent_h_star(h[0], rt[0])
    hs = _lift2(v, p0, h, p1, rt)
    v, p0, p1 = slip_velocity(h[0], hs[0])
    us = _lift2(v, p0, h, p1, hs)
    ct = _mul(c, c)
    if wake:
        cf = _const(0.0, th)
        cd = _muls(_mul(ct, _rsubs(1.0, us)), 2.0)
    else:
        v, p0, p1 = turbulent_cf(h[0], rt[0])
        cf = _lift2(v, p0, h, p1, rt)
        v, p0, p1, p2 = turbulent_dissipation(cf[0], us[0], ct[0])
        cd = _lift3(v, p0, cf, p1, us, p2, ct)
    v, p0, p1, p2 = equilibrium_shear_coefficient(h[0], hs[0], us[0])
    ceq = _sqrt(_lift3(v, p0, h, p1, hs, p2, us))
    v, p0, p1 = layer_thickness(th[0], h[0])
    delta = _lift2(v, p0, th, p1, h)
    g = _div(_subs(h, 1.0), _muls(h, EQUILIBRIUM_A))
    lag = _add(_div(_muls(_sub(ceq, c), LAG_CONSTANT), _muls(delta, 2.0)),
               _div(_muls(_sub(_muls(cf, 0.5), _mul(g, g)), 4.0 / 3.0), ds))
    amom = _div(_mul(ue, cf), _muls(th, 2.0))
    ake = _div(_mul(ue, _sub(_div(_muls(cd, 2.0), hs), _muls(cf, 0.5))), th)
    return h, hs, amom, ake, lag


@njit(cache=True, inline="always")
def _wmul(w, x, w_dual):
    """Return w * x: a dual weight (w_dual) or the scalar w[0] (then x * w, as the reference)."""
    if w_dual:
        return _mul(w, x)
    return _muls(x, w[0])


@njit(cache=True)
def _amplification_increase(ta, tb, dxi, dxi_dual):
    """Return the increase of N over a laminar interval (see the reference equations)."""
    e1 = ta[6]
    e2 = tb[6]
    p1 = e1[0] > 0.0
    p2 = e2[0] > 0.0
    den = _sub(e2, e1)
    if not abs(den[0]) > 1e-300:
        den = _const(1.0, den)
    if p1 and p2:
        phi = _const(1.0, e1)
    elif p2:
        phi = _div(e2, den)
    elif p1:
        phi = _neg(_div(e1, den))
    else:
        phi = _const(0.0, e1)
    return _wmul(dxi, _mul(phi, ta[5]), dxi_dual)


@njit(cache=True)
def _pair_common(ta, tb, sa, sb, dxi, dxi_dual, wa, wb, w_dual):
    """Return r1, r2 and the logarithmic edge-velocity difference of an interval."""
    tha = sa[0]
    ua = sa[3]
    thb = sb[0]
    ub = sb[3]
    lu = _log(_div(ub, ua))
    q = _inv_log_mean(ua, ub)
    hbar = _add(_wmul(wa, ta[0], w_dual), _wmul(wb, tb[0], w_dual))
    dq = _wmul(dxi, q, dxi_dual)
    r1 = _sub(_add(_log(_div(thb, tha)), _mul(_adds(hbar, 2.0), lu)),
              _mul(dq, _add(_wmul(wa, ta[2], w_dual), _wmul(wb, tb[2], w_dual))))
    r2 = _sub(_add(_log(_div(tb[1], ta[1])), _mul(_rsubs(1.0, hbar), lu)),
              _mul(dq, _add(_wmul(wa, ta[3], w_dual), _wmul(wb, tb[3], w_dual))))
    return r1, r2, lu


@njit(cache=True)
def _pair_laminar(ta, tb, sa, sb, dxi, dxi_dual):
    """Return the three residuals of a laminar interval (trapezoidal weights)."""
    half = (0.5, _Z)
    r1, r2, _ = _pair_common(ta, tb, sa, sb, dxi, dxi_dual, half, half, False)
    r3 = _sub(_sub(sb[2], sa[2]), _amplification_increase(ta, tb, dxi, dxi_dual))
    return r1, r2, r3


@njit(cache=True)
def _pair_turbulent(ta, tb, sa, sb, dxi, dxi_dual, wa, wb, w_dual):
    """Return the three residuals of a turbulent or wake interval."""
    r1, r2, lu = _pair_common(ta, tb, sa, sb, dxi, dxi_dual, wa, wb, w_dual)
    src = _add(_wmul(wa, ta[4], w_dual), _wmul(wb, tb[4], w_dual))
    r3 = _sub(_add(_log(_div(sb[2], sa[2])), lu), _wmul(dxi, src, dxi_dual))
    return r1, r2, r3


@njit(cache=True)
def interval_residuals(kind, s1, s2, dxi, re):
    """Return the residuals of a laminar, turbulent or wake interval (dxi a scalar)."""
    d = (dxi, _Z)
    if kind == LAMINAR:
        t1 = laminar_terms(s1[0], s1[1], s1[2], s1[3], re)
        t2 = laminar_terms(s2[0], s2[1], s2[2], s2[3], re)
        return _pair_laminar(t1, t2, s1, s2, d, False)
    wake = kind == WAKE
    t1 = turbulent_terms(s1[0], s1[1], s1[2], s1[3], re, wake)
    t2 = turbulent_terms(s2[0], s2[1], s2[2], s2[3], re, wake)
    half = (0.5, _Z)
    return _pair_turbulent(t1, t2, s1, s2, d, False, half, half, False)


@njit(cache=True)
def _clip01(w):
    """Return w clipped to [0, 1]."""
    if w[0] < 0.0:
        return _const(0.0, w)
    if w[0] > 1.0:
        return _const(1.0, w)
    return w


@njit(cache=True)
def transition_fraction(s1, dxi, re, ncrit, w_forced):
    """Return the upstream estimate for the initial march."""
    ta = laminar_terms(s1[0], s1[1], s1[2], s1[3], re)
    return _upstream_fraction(s1, ta, dxi, ncrit, w_forced)


@njit(cache=True)
def _upstream_fraction(s1, ta, dxi, ncrit, w_forced):
    """Return the fraction w [-] when onset is upstream or growth cannot reach ncrit."""
    th1 = s1[0]
    n1 = s1[2]
    if ta[6][0] > 0.0:
        inc = _muls(ta[5], dxi)
    else:
        inc = _const(0.0, th1)
    if inc[0] > 0.0:
        w_free = _div(_rsubs(ncrit, n1), inc)
    else:
        w_free = _const(2.0, inc)
    wf = _const(w_forced, w_free)
    if wf[0] < w_free[0]:
        return wf
    return w_free


@njit(cache=True)
def _coupled_fraction(s1, u2, dxi, re, ncrit, w_forced, predict=True):
    """Include onset and its derivatives as in ibl2d.equations._coupled_fraction."""
    ta = laminar_terms(s1[0], s1[1], s1[2], s1[3], re)
    full = _muls(ta[5], dxi)
    if predict and ta[6][0] <= 0.0 and full[0] > 0.0 and s1[2][0] + full[0] >= ncrit:
        start = (s1[0][0], s1[1][0], s1[2][0], s1[3][0])
        th, ds, nn, ok, _ = station_newton(LAMINAR, start, u2[0], dxi, re, start[:3], ncrit, 2.0,
                                            False, 0.0, 0.0, np.nan)
        if ok and nn > start[2]:
            # Solve F_y.T p = -e3 for the three local variables y [m, m, -].
            a = (_seed(start[0], 0), _seed(start[1], 1), _seed(start[2], 2), _seed(start[3], 3))
            b = (_seed(th, 4), _seed(ds, 5), _seed(nn, 6), _seed(u2[0], 7))
            f, g, h = interval_residuals(LAMINAR, a, b, dxi, re)
            jt = ((f[1][4], g[1][4], h[1][4]), (f[1][5], g[1][5], h[1][5]), (f[1][6], g[1][6], h[1][6]))
            p, regular = _solve3(jt, (0.0, 0.0, 1.0))
            if regular:
                d = _lift3(nn, p[0], f, p[1], g, p[2], h)[1]
                pred = _add(_lift3(nn, d[0], s1[0], d[1], s1[1], d[2], s1[2]), _lift2(0.0, d[3], s1[3], d[7], u2))
                w = _rsubs(1.0, _div(_subs(pred, ncrit), full))
                if w[0] <= w_forced:
                    return w
    return _upstream_fraction(s1, ta, dxi, ncrit, w_forced)


@njit(cache=True)
def _ceq_state(th, ds, ue, re):
    """Return Ctau_eq of a state as a dual number (turbulent closure)."""
    h = _div(ds, th)
    rt = _muls(_mul(ue, th), re)
    v, p0, p1 = turbulent_h_star(h[0], rt[0])
    hs = _lift2(v, p0, h, p1, rt)
    v, p0, p1 = slip_velocity(h[0], hs[0])
    us = _lift2(v, p0, h, p1, hs)
    v, p0, p1, p2 = equilibrium_shear_coefficient(h[0], hs[0], us[0])
    return _lift3(v, p0, h, p1, hs, p2, us)


@njit(cache=True)
def transition_residuals(s1, s2, dxi, re, ncrit, w_forced, predict=True):
    """Return the residuals of the transition interval and the fraction w; see the reference equations."""
    w = _coupled_fraction(s1, s2[3], dxi, re, ncrit, w_forced, predict)
    return _transition_parts(s1, s2, dxi, re, ncrit, w)


@njit(cache=True)
def _transition_parts(s1, s2, dxi, re, ncrit, w):
    """Add the laminar and turbulent residuals at fraction w [-]."""
    th1, ds1, n1, u1 = s1
    th2, ds2, c2, u2 = s2
    wc = _clip01(w)
    tht = _add(th1, _mul(wc, _sub(th2, th1)))
    dst = _add(ds1, _mul(wc, _sub(ds2, ds1)))
    ut = _add(u1, _mul(wc, _sub(u2, u1)))
    nt = _adds(_const(0.0, n1), ncrit)
    sb = (tht, dst, nt, ut)
    ta = laminar_terms(th1, ds1, n1, u1, re)
    tb = laminar_terms(tht, dst, nt, ut, re)
    half = (0.5, _Z)
    ra1, ra2, _ = _pair_common(ta, tb, s1, sb, _muls(wc, dxi), True, half, half, False)
    ct = _sqrt(_muls(_ceq_state(tht, dst, ut, re), TRANSITION_CTAU_FACTOR))
    sc = (tht, dst, ct, ut)
    tc = turbulent_terms(tht, dst, ct, ut, re, False)
    td = turbulent_terms(th2, ds2, c2, u2, re, False)
    rb1, rb2, rb3 = _pair_turbulent(tc, td, sc, s2, _muls(_rsubs(1.0, wc), dxi), True, (0.0, _Z), (1.0, _Z),
                                    False)
    return _add(ra1, rb1), _add(ra2, rb2), rb3, w


@njit(cache=True)
def post_transition_residuals(s0, s1, s2, dxi0, dxi, re, ncrit, w_forced0, predict=True):
    """Return the residuals of the interval after the transition interval; see the reference equations."""
    wc = _clip01(_coupled_fraction(s0, s1[3], dxi0, re, ncrit, w_forced0, predict))
    t1 = turbulent_terms(s1[0], s1[1], s1[2], s1[3], re, False)
    t2 = turbulent_terms(s2[0], s2[1], s2[2], s2[3], re, False)
    wb = _adds(_muls(wc, 0.5), 0.5)
    wa = _rsubs(1.0, wb)
    return _pair_turbulent(t1, t2, s1, s2, (dxi, _Z), False, wa, wb, True)


@njit(cache=True)
def similarity_residuals(th, ds, nn, a, re):
    """Return the residuals of the stagnation-point similarity station."""
    h = _div(ds, th)
    v, p = laminar_cf_factor(h[0])
    f = _lift1(v, p, h)
    v, p = laminar_dissipation_factor(h[0])
    g = _lift1(v, p, h)
    r1 = _rsubs(1.0, _div(f, _mul(_mul(_mul(_muls(_adds(h, 2.0), re), a), th), th)))
    r2 = _subs(_div(_muls(f, 3.0), _mul(_adds(h, 2.0), g)), 1.0)
    return r1, r2, nn


@njit(cache=True)
def _side_ctau(st, turb, re):
    """Return Ctau of a trailing-edge station (c^2 when turbulent, else the start value)."""
    if turb:
        return _mul(st[2], st[2])
    return _muls(_ceq_state(st[0], st[1], st[3], re), TRANSITION_CTAU_FACTOR)


@njit(cache=True)
def trailing_edge_residuals(up, lo, wk, gap, re, up_turb, lo_turb):
    """Return the residuals that start the wake at the trailing edge."""
    cu = _side_ctau(up, up_turb, re)
    cl_ = _side_ctau(lo, lo_turb, re)
    thw, dsw, cw = wk
    th_sum = _add(up[0], lo[0])
    cmix = _sqrt(_div(_add(_mul(up[0], cu), _mul(lo[0], cl_)), th_sum))
    r1 = _rsubs(1.0, _div(th_sum, thw))
    r2 = _rsubs(1.0, _div(_adds(_add(up[1], lo[1]), gap), dsw))
    r3 = _rsubs(1.0, _div(cmix, cw))
    return r1, r2, r3


# ---------------------------------------------------------------------------
# Residuals and Jacobians of a batch (the numpy reference: vii._evaluate)
# ---------------------------------------------------------------------------


@njit(cache=True, inline="always")
def _seed(value, k):
    """Return an independent variable with the unit derivative k."""
    return (value, _E[k])


@njit(cache=True, inline="always")
def _station(Xd, UE, b, g, k0):
    """Return (theta, delta_star, c, ue) of a station as independent variables k0 to k0 + 3."""
    return (_seed(Xd[b, g, 0], k0), _seed(Xd[b, g, 1], k0 + 1), _seed(Xd[b, g, 2], k0 + 2),
            _seed(UE[b, g], k0 + 3))


@njit(cache=True, nogil=True)
def evaluate(interval, sim, te, Xd, UE, re_b, R, J, Ju, need_jac):
    """Fill the residuals and (when asked) the Jacobians of all equations of a batch.

    The arrays R (B, 3 n), J (B, 3 n, 3 n) and Ju (B, 3 n, n) must hold zeros.
    J holds the derivatives with respect to the station values (theta,
    delta_star, c) at fixed ue, and Ju the derivatives with respect to the
    station edge velocities, as in :func:`ventorum.panel2d.vii._evaluate`.

    Parameters
    ----------
    interval, sim, te : tuple of array
        Flat equation lists from :func:`flat_lists`.
    Xd : np.ndarray
        Station values (theta [m], delta_star [m], c [-]), shape (B, n, 3).
    UE : np.ndarray
        Station edge velocities [-], shape (B, n).
    re_b : np.ndarray
        Reynolds number of each case per unit length [1/m], shape (B,).
    R, J, Ju : np.ndarray
        Outputs (zeros on input).
    need_jac : bool
        Fill J and Ju.
    """
    _interval_rows(interval, Xd, UE, re_b, R, J, Ju, need_jac, False)
    evaluate_tail(sim, te, Xd, UE, re_b, R, J, Ju, need_jac)


@njit(cache=True, inline="always")
def _upstream(term):
    """Exchange the two four-variable seeds of a shared station."""
    value, d = term
    return value, (d[4], d[5], d[6], d[7], d[0], d[1], d[2], d[3], d[8], d[9], d[10], d[11])


@njit(cache=True)
def _interval_rows(interval, Xd, UE, re_b, R, J, Ju, need_jac, coo):
    """Evaluate adjacent intervals with one closure per shared station.

    The terms of Drela and Giles (1987) depend on the local station only.
    Its four independent variables move from the downstream seed to the
    upstream seed of the next interval. Exchange their derivative slots
    without arithmetic. Never reuse terms across cases or flow regimes.
    The dense and coordinate formats use the same residuals and seeds.
    """
    kind, ib, ig0, ig1, ig2, idxi, idxi0, iwf, inc, onset = interval
    zero = (0.0, _Z)
    lam = (zero, zero, zero, zero, zero, zero, zero)
    turb = (zero, zero, zero, zero, zero)
    half = (0.5, _Z)
    # Each interval writes its own rows (those of its downstream station).
    for e in range(kind.shape[0]):
        b = ib[e]
        g0 = ig0[e]
        g1 = ig1[e]
        g2 = ig2[e]
        re = re_b[b]
        k = kind[e]
        s1 = _station(Xd, UE, b, g1, 0)
        s2 = _station(Xd, UE, b, g2, 4)
        shared = e > 0 and k == kind[e - 1] and b == ib[e - 1] and g1 == ig2[e - 1]
        if k == POST:
            s0 = _station(Xd, UE, b, g0, 8)
            r1, r2, r3 = post_transition_residuals(s0, s1, s2, idxi0[e], idxi[e], re, inc[e], iwf[e], onset[e])
        elif k == TRANSITION:
            r1, r2, r3, _w = transition_residuals(s1, s2, idxi[e], re, inc[e], iwf[e], onset[e])
        elif k == LAMINAR:
            if shared:
                left = (_upstream(lam[0]), _upstream(lam[1]), _upstream(lam[2]), _upstream(lam[3]),
                        _upstream(lam[4]), _upstream(lam[5]), _upstream(lam[6]))
            else:
                left = laminar_terms(s1[0], s1[1], s1[2], s1[3], re)
            lam = laminar_terms(s2[0], s2[1], s2[2], s2[3], re)
            r1, r2, r3 = _pair_laminar(left, lam, s1, s2, (idxi[e], _Z), False)
        else:
            wake = k == WAKE
            if shared:
                up = (_upstream(turb[0]), _upstream(turb[1]), _upstream(turb[2]), _upstream(turb[3]),
                      _upstream(turb[4]))
            else:
                up = turbulent_terms(s1[0], s1[1], s1[2], s1[3], re, wake)
            turb = turbulent_terms(s2[0], s2[1], s2[2], s2[3], re, wake)
            r1, r2, r3 = _pair_turbulent(up, turb, s1, s2, (idxi[e], _Z), False, half, half, False)
        for q in range(3):
            r = r1 if q == 0 else (r2 if q == 1 else r3)
            row = 3 * g2 + q
            R[b, row] = r[0]
            if need_jac:
                d = r[1]
                if coo:
                    slot = 3 * e + q
                    for j in range(3):
                        J[0, slot, j] = d[j]
                        J[0, slot, 3 + j] = d[4 + j]
                        J[0, slot, 6 + j] = d[8 + j] if k == POST else 0.0
                    Ju[0, slot, 0] = d[3]
                    Ju[0, slot, 1] = d[7]
                    Ju[0, slot, 2] = d[11] if k == POST else 0.0
                    continue
                for j in range(3):
                    J[b, row, 3 * g1 + j] += d[j]
                    J[b, row, 3 * g2 + j] += d[4 + j]
                Ju[b, row, g1] += d[3]
                Ju[b, row, g2] += d[7]
                if k == POST:
                    for j in range(3):
                        J[b, row, 3 * g0 + j] += d[8 + j]
                    Ju[b, row, g0] += d[11]


@njit(cache=True)
def evaluate_tail(sim, te, Xd, UE, re_b, R, J, Ju, need_jac):
    """Fill the rows of the similarity stations and of the trailing edges (see :func:`evaluate`)."""
    sb, sg, sgu, sgl, scu, scl, sds = sim
    for e in range(sb.shape[0]):
        b = sb[e]
        g = sg[e]
        gu = sgu[e]
        gl = sgl[e]
        th = _seed(Xd[b, g, 0], 0)
        ds = _seed(Xd[b, g, 1], 1)
        nn = _seed(Xd[b, g, 2], 2)
        uu = _seed(UE[b, gu], 3)
        ul = _seed(UE[b, gl], 4)
        a = _divs(_add(_muls(uu, scu[e]), _muls(ul, scl[e])), sds[e])
        r1, r2, r3 = similarity_residuals(th, ds, nn, a, re_b[b])
        for q in range(3):
            r = r1 if q == 0 else (r2 if q == 1 else r3)
            row = 3 * g + q
            R[b, row] = r[0]
            if need_jac:
                d = r[1]
                for j in range(3):
                    J[b, row, 3 * g + j] += d[j]
                Ju[b, row, gu] += d[3]
                Ju[b, row, gl] += d[4]
    tb, tgu, tgl, tgw, tgap, ttu, ttl = te
    for e in range(tb.shape[0]):
        b = tb[e]
        gu = tgu[e]
        gl = tgl[e]
        gw = tgw[e]
        up = _station(Xd, UE, b, gu, 0)
        lo = _station(Xd, UE, b, gl, 4)
        wk = (_seed(Xd[b, gw, 0], 8), _seed(Xd[b, gw, 1], 9), _seed(Xd[b, gw, 2], 10))
        r1, r2, r3 = trailing_edge_residuals(up, lo, wk, tgap[e], re_b[b], ttu[e], ttl[e])
        for q in range(3):
            r = r1 if q == 0 else (r2 if q == 1 else r3)
            row = 3 * gw + q
            R[b, row] = r[0]
            if need_jac:
                d = r[1]
                for j in range(3):
                    J[b, row, 3 * gu + j] += d[j]
                    J[b, row, 3 * gl + j] += d[4 + j]
                    J[b, row, 3 * gw + j] += d[8 + j]
                Ju[b, row, gu] += d[3]
                Ju[b, row, gl] += d[7]




# ---------------------------------------------------------------------------
# Residual values only (the value parts of the dual-number equations above)
# ---------------------------------------------------------------------------
# The line search and the Levenberg-Marquardt trials need the residuals
# only. These functions compute the value component of each dual operation
# of the laminar, turbulent and wake intervals in the same order: a / b is
# a * (1 / b) as in _div, a constant is like * 0 + value as in _const. A
# dual operation that divides by a value in its derivative part (log and
# sqrt) raises the same ZeroDivisionError here. The transition and the
# post-transition intervals, the similarity stations and the trailing edge
# use the dual functions (a few rows per case).


@njit(cache=True, inline="always")
def _vdiv(a, b):
    """Return the value of _div(a, b): a * (1 / b)."""
    return a * (1.0 / b)


@njit(cache=True, inline="always")
def _vlog(a):
    """Return the value of _log(a); a zero argument raises ZeroDivisionError as the derivative of _log."""
    if a == 0.0:
        raise ZeroDivisionError("float division by zero")
    return math.log(a)


@njit(cache=True, inline="always")
def _vsqrt(a):
    """Return the value of _sqrt(a); a zero result raises ZeroDivisionError as the derivative of _sqrt."""
    v = math.sqrt(a)
    if v == 0.0:
        raise ZeroDivisionError("float division by zero")
    return v


@njit(cache=True)
def _inv_log_mean_value(u1, u2):
    """Return the value of :func:`_inv_log_mean`.

    The derivatives of :func:`_inv_log_mean` divide by 1 + x, x^2 and
    u1^2. A zero divisor raises the same ZeroDivisionError here.
    """
    a = u1
    x = u2 / a - 1.0
    if abs(x) < 1e-3:
        phi = 1.0 - x / 2.0 + x * x / 3.0 - x**3.0 / 4.0 + x**4.0 / 5.0
    else:
        xs = x
        lg = math.log(1.0 + xs)
        phi = lg / xs
        if 1.0 + xs == 0.0 or xs * xs == 0.0:
            raise ZeroDivisionError("float division by zero")
    if a * a == 0.0:
        raise ZeroDivisionError("float division by zero")
    return phi / a


@njit(cache=True)
def laminar_values(th, ds, ue, re):
    """Return the values of :func:`laminar_terms` (H, H*, amom, ake, rate, rtil, exc)."""
    h = _vdiv(ds, th)
    rt = (ue * th) * re
    hs = laminar_h_star(h)[0]
    f = laminar_cf_factor(h)[0]
    g = laminar_dissipation_factor(h)[0]
    den = (th * th) * re
    rate = transition_growth_rate(h, th, rt)[0]
    dndr = amplification_rate(h)[0]
    rho = growth_factor(h)[0]
    r0 = critical_re_theta(h)[0]
    amom = _vdiv(f, den)
    ake = _vdiv(g - f, den)
    rtil = _vdiv(dndr * rho, th)
    exc = rt - r0
    return h, hs, amom, ake, rate, rtil, exc


@njit(cache=True)
def turbulent_values(th, ds, c, ue, re, wake):
    """Return the values of :func:`turbulent_terms` (H, H*, amom, ake, src3)."""
    h = _vdiv(ds, th)
    rt = (ue * th) * re
    hs = turbulent_h_star(h, rt)[0]
    us = slip_velocity(h, hs)[0]
    ct = c * c
    if wake:
        cf = th * 0.0 + 0.0
        cd = (ct * (1.0 - us)) * 2.0
    else:
        cf = turbulent_cf(h, rt)[0]
        cd = turbulent_dissipation(cf, us, ct)[0]
    ceq = _vsqrt(equilibrium_shear_coefficient(h, hs, us)[0])
    delta = layer_thickness(th, h)[0]
    g = _vdiv(h - 1.0, h * EQUILIBRIUM_A)
    lag = _vdiv((ceq - c) * LAG_CONSTANT, delta * 2.0) + _vdiv(((cf * 0.5) - g * g) * (4.0 / 3.0), ds)
    amom = _vdiv(ue * cf, th * 2.0)
    ake = _vdiv(ue * (_vdiv(cd * 2.0, hs) - cf * 0.5), th)
    return h, hs, amom, ake, lag


@njit(cache=True)
def _pair_common_value(ta, tb, tha, ua, thb, ub, dxi):
    """Return the values of r1, r2 and lu of :func:`_pair_common` with the trapezoidal weights."""
    lu = _vlog(_vdiv(ub, ua))
    q = _inv_log_mean_value(ua, ub)
    hbar = ta[0] * 0.5 + tb[0] * 0.5
    dq = q * dxi
    r1 = (_vlog(_vdiv(thb, tha)) + (hbar + 2.0) * lu) - dq * (ta[2] * 0.5 + tb[2] * 0.5)
    r2 = (_vlog(_vdiv(tb[1], ta[1])) + (1.0 - hbar) * lu) - dq * (ta[3] * 0.5 + tb[3] * 0.5)
    return r1, r2, lu


@njit(cache=True)
def _amplification_increase_value(ta, tb, dxi):
    """Return the value of :func:`_amplification_increase` (dxi a scalar)."""
    e1 = ta[6]
    e2 = tb[6]
    p1 = e1 > 0.0
    p2 = e2 > 0.0
    den = e2 - e1
    if not abs(den) > 1e-300:
        den = den * 0.0 + 1.0
    if p1 and p2:
        phi = e1 * 0.0 + 1.0
    elif p2:
        phi = _vdiv(e2, den)
    elif p1:
        phi = -_vdiv(e1, den)
    else:
        phi = e1 * 0.0 + 0.0
    return (phi * ta[5]) * dxi


@njit(cache=True)
def _interval_values(interval, Xd, UE, re_b, R):
    """Fill the residuals of all intervals of a batch (the values of :func:`_interval_rows`)."""
    kind, ib, ig0, ig1, ig2, idxi, idxi0, iwf, inc, onset = interval
    lam = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    turb = (0.0, 0.0, 0.0, 0.0, 0.0)
    for e in range(kind.shape[0]):
        b = ib[e]
        g1 = ig1[e]
        g2 = ig2[e]
        re = re_b[b]
        k = kind[e]
        shared = e > 0 and k == kind[e - 1] and b == ib[e - 1] and g1 == ig2[e - 1]
        if k == POST or k == TRANSITION:
            s1 = _station(Xd, UE, b, g1, 0)
            s2 = _station(Xd, UE, b, g2, 4)
            if k == POST:
                s0 = _station(Xd, UE, b, ig0[e], 8)
                d1, d2, d3 = post_transition_residuals(s0, s1, s2, idxi0[e], idxi[e], re, inc[e], iwf[e], onset[e])
            else:
                d1, d2, d3, _w = transition_residuals(s1, s2, idxi[e], re, inc[e], iwf[e], onset[e])
            r1 = d1[0]
            r2 = d2[0]
            r3 = d3[0]
        else:
            tha = Xd[b, g1, 0]
            dsa = Xd[b, g1, 1]
            ca = Xd[b, g1, 2]
            ua = UE[b, g1]
            thb = Xd[b, g2, 0]
            dsb = Xd[b, g2, 1]
            cb = Xd[b, g2, 2]
            ub = UE[b, g2]
            dxi = idxi[e]
            if k == LAMINAR:
                left = lam if shared else laminar_values(tha, dsa, ua, re)
                lam = laminar_values(thb, dsb, ub, re)
                r1, r2, _lu = _pair_common_value(left, lam, tha, ua, thb, ub, dxi)
                r3 = (cb - ca) - _amplification_increase_value(left, lam, dxi)
            else:
                wake = k == WAKE
                up = turb if shared else turbulent_values(tha, dsa, ca, ua, re, wake)
                turb = turbulent_values(thb, dsb, cb, ub, re, wake)
                r1, r2, lu = _pair_common_value(up, turb, tha, ua, thb, ub, dxi)
                src = up[4] * 0.5 + turb[4] * 0.5
                r3 = (_vlog(_vdiv(cb, ca)) + lu) - src * dxi
        R[b, 3 * g2] = r1
        R[b, 3 * g2 + 1] = r2
        R[b, 3 * g2 + 2] = r3


@njit(cache=True, nogil=True)
def evaluate_residuals(interval, sim, te, Xd, UE, re_b, R):
    """Fill the residuals of all equations of a batch (no Jacobian).

    The same equations and the same values as :func:`evaluate`, without
    the Jacobian (the line search and the Levenberg-Marquardt trials need
    the residuals only). The laminar, turbulent and wake intervals use the
    value functions (:func:`_interval_values`): the same floats as the
    value parts of the dual numbers, with no derivative work.
    """
    dummy = np.zeros((1, 1, 1))
    _interval_values(interval, Xd, UE, re_b, R)
    evaluate_tail(sim, te, Xd, UE, re_b, R, dummy, dummy, False)


@njit(cache=True, nogil=True)
def evaluate_coo(interval, sim, te, Xd, UE, re_b, R, Jv, Juv):
    """Fill the residuals and the Jacobian entries of all equations of a batch in coordinate form.

    The same equations as :func:`evaluate`. Equation row k (3 rows per
    interval, then per similarity station, then per trailing edge, in the
    order of the flat lists) writes 9 entries of J to Jv[k] and 3 entries of
    Ju to Juv[k]; :func:`coo_indices` gives their (case, row, column)
    indices. Unused slots hold zeros (their index repeats a used entry of
    the row, so a scatter with accumulation adds zero there).

    Parameters
    ----------
    interval, sim, te : tuple of array
        Flat equation lists from :func:`flat_lists`.
    Xd, UE, re_b : np.ndarray
        Station values, edge velocities and Reynolds numbers, as in :func:`evaluate`.
    R : np.ndarray
        Residuals, shape (B, 3 n) (zeros on input).
    Jv, Juv : np.ndarray
        Jacobian entries, shape (K, 9) and (K, 3), K = 3 (number of equations).
    """
    n_int = interval[0].size
    _interval_rows(interval, Xd, UE, re_b, R, Jv[None], Juv[None], True, True)
    sb, sg, sgu, sgl, scu, scl, sds = sim
    n_sim = sb.shape[0]
    for e in range(n_sim):
        b = sb[e]
        g = sg[e]
        th = _seed(Xd[b, g, 0], 0)
        ds = _seed(Xd[b, g, 1], 1)
        nn = _seed(Xd[b, g, 2], 2)
        uu = _seed(UE[b, sgu[e]], 3)
        ul = _seed(UE[b, sgl[e]], 4)
        a = _divs(_add(_muls(uu, scu[e]), _muls(ul, scl[e])), sds[e])
        r1, r2, r3 = similarity_residuals(th, ds, nn, a, re_b[b])
        for q in range(3):
            r = r1 if q == 0 else (r2 if q == 1 else r3)
            R[b, 3 * g + q] = r[0]
            d = r[1]
            row = 3 * (n_int + e) + q
            for j in range(9):
                Jv[row, j] = d[j] if j < 3 else 0.0
            Juv[row, 0] = d[3]
            Juv[row, 1] = d[4]
            Juv[row, 2] = 0.0
    tb, tgu, tgl, tgw, tgap, ttu, ttl = te
    for e in range(tb.shape[0]):
        b = tb[e]
        gw = tgw[e]
        up = _station(Xd, UE, b, tgu[e], 0)
        lo = _station(Xd, UE, b, tgl[e], 4)
        wk = (_seed(Xd[b, gw, 0], 8), _seed(Xd[b, gw, 1], 9), _seed(Xd[b, gw, 2], 10))
        r1, r2, r3 = trailing_edge_residuals(up, lo, wk, tgap[e], re_b[b], ttu[e], ttl[e])
        for q in range(3):
            r = r1 if q == 0 else (r2 if q == 1 else r3)
            R[b, 3 * gw + q] = r[0]
            d = r[1]
            row = 3 * (n_int + n_sim + e) + q
            for j in range(3):
                Jv[row, j] = d[j]
                Jv[row, 3 + j] = d[4 + j]
                Jv[row, 6 + j] = d[8 + j]
            Juv[row, 0] = d[3]
            Juv[row, 1] = d[7]
            Juv[row, 2] = 0.0


def coo_indices(flat):
    """Return the (case, row, column) indices of the entries of :func:`evaluate_coo`.

    Parameters
    ----------
    flat : tuple
        Flat equation lists from :func:`flat_lists`.

    Returns
    -------
    tuple of np.ndarray
        For J: case, row and column indices of shape (K, 9); for Ju: case,
        row and column indices of shape (K, 3).
    """
    (kind, ib, ig0, ig1, ig2, *_), (sb, sg, sgu, sgl, *_), (tb, tgu, tgl, tgw, *_) = flat
    q = np.arange(3)
    j3 = np.arange(3)

    def rows(b, g):
        return np.repeat(b, 3), (3 * g[:, None] + q[None, :]).ravel()

    post = kind == POST
    jc_int = np.concatenate([3 * ig1[:, None] + j3, 3 * ig2[:, None] + j3,
                             np.where(post[:, None], 3 * ig0[:, None] + j3, 3 * ig1[:, None])], 1)
    ju_int = np.stack([ig1, ig2, np.where(post, ig0, ig1)], 1)
    jc_sim = np.concatenate([3 * sg[:, None] + j3, np.repeat(3 * sg[:, None], 6, 1)], 1)
    ju_sim = np.stack([sgu, sgl, sgu], 1)
    jc_te = np.concatenate([3 * tgu[:, None] + j3, 3 * tgl[:, None] + j3, 3 * tgw[:, None] + j3], 1)
    ju_te = np.stack([tgu, tgl, tgu], 1)
    b_all, r_all = zip(*(rows(b, g) for b, g in ((ib, ig2), (sb, sg), (tb, tgw))))
    bb = np.concatenate(b_all).astype(np.int64)
    rr = np.concatenate(r_all).astype(np.int64)
    jc = np.repeat(np.concatenate([jc_int, jc_sim, jc_te]).astype(np.int64), 3, 0)
    ju = np.repeat(np.concatenate([ju_int, ju_sim, ju_te]).astype(np.int64), 3, 0)
    b9 = np.repeat(bb[:, None], 9, 1)
    r9 = np.repeat(rr[:, None], 9, 1)
    return b9, r9, jc, b9[:, :3], r9[:, :3], ju


@njit(cache=True, nogil=True)
def _coo_offsets(flat, n):
    """Pack the two scatter maps of :func:`coo_indices` for n stations per case.

    Write the nine station columns per row first, then the three velocity
    columns. Keep the repeated indices of zero entries for accumulation.
    """
    interval, sim, te = flat
    ni, ns, nt = len(interval[0]), len(sim[0]), len(te[0])
    rows = 3 * (ni + ns + nt)
    offsets = np.empty(12 * rows, dtype=np.int64)
    for e in range(ni + ns + nt):
        if e < ni:
            b, g = interval[1][e], interval[4][e]
            a = interval[3][e]
            post = interval[0][e] == POST
            c = interval[2][e] if post else a
            stations = (a, g, c)
            velocities = stations
            used = 3 if post else 2
        elif e < ni + ns:
            i = e - ni
            b, g = sim[0][i], sim[1][i]
            stations = (g, g, g)
            velocities = (sim[2][i], sim[3][i], sim[2][i])
            used = 1
        else:
            i = e - ni - ns
            b, g = te[0][i], te[3][i]
            stations = (te[1][i], te[2][i], g)
            velocities = (te[1][i], te[2][i], te[1][i])
            used = 3
        for q in range(3):
            r = 3 * e + q
            base = (3 * (b * n + g) + q) * n
            for k in range(3):
                offsets[9 * rows + 3 * r + k] = base + velocities[k]
                for j in range(3):
                    offsets[9 * r + 3 * k + j] = 3 * (base + stations[k]) + (j if k < used else 0)
    return offsets


@njit(cache=True, nogil=True)
def newton_matrix(J, Ju, dd_dx, dd_du, M):
    """Replace the delta_star columns of J by the columns of the station variables (in place).

    For each case b and row r, the columns 3 j + 1 become
    Jd[r, j] dd_dx[j] + sum_k G[r, k] M[k, j] with Jd = J[:, :, 1::3] and
    G = Ju + Jd dd_du (the chain rule through ue and delta_star of
    :func:`ventorum.panel2d.vii._residual_m`). A row of G has a few nonzero
    entries only (the stations of its equation), so the sum runs over them;
    the dense product gives the same value up to the order of the sums.

    Parameters
    ----------
    J : np.ndarray
        Jacobian in (theta, delta_star, c) at fixed ue, shape (B, 3 n, 3 n); changed in place.
    Ju : np.ndarray
        Jacobian with respect to ue, shape (B, 3 n, n).
    dd_dx, dd_du : np.ndarray
        Derivatives of delta_star with respect to the second variable and to ue, shape (B, n).
    M : np.ndarray
        Edge-velocity sensitivity to the second variables, shape (B, n, n).
    """
    nb, n3, _ = J.shape
    n = n3 // 3
    g = np.empty(n)
    p = np.empty(n)
    nz = np.empty(n, dtype=np.int64)
    for b in range(nb):
        for r in range(n3):
            cnt = 0
            for k in range(n):
                v = Ju[b, r, k] + J[b, r, 3 * k + 1] * dd_du[b, k]
                if v != 0.0:
                    g[cnt] = v
                    nz[cnt] = k
                    cnt += 1
            for j in range(n):
                p[j] = 0.0
            for q in range(cnt):
                gk = g[q]
                k = nz[q]
                for j in range(n):
                    p[j] += gk * M[b, k, j]
            for j in range(n):
                J[b, r, 3 * j + 1] = J[b, r, 3 * j + 1] * dd_dx[b, j] + p[j]



# ---------------------------------------------------------------------------
# Newton step limit (the numpy reference: vii._shape_and_edge and vii._limit_step)
# ---------------------------------------------------------------------------


@njit(cache=True, inline="always", error_model="numpy")
def _rank2_stations(S):
    """Return the first and the last position of the largest value of S (as numpy.argmax)."""
    n = S.shape[0]
    k0 = 0
    for i in range(1, n):
        if S[i] > S[k0]:
            k0 = i
    k1 = n - 1
    for i in range(n - 2, -1, -1):
        if S[i] > S[k1]:
            k1 = i
    return k0, k1


@njit(cache=True, inline="always", error_model="numpy")
def _solve2(c00, c01, c10, c11, b0, b1):
    """Solve a 2 x 2 system by Gaussian elimination with partial pivoting; return (z0, z1, singular).

    G. H. Golub and C. F. Van Loan, "Matrix Computations", 4th ed., 2013,
    algorithm 3.4.1. A zero pivot is a singular matrix, as in LAPACK.
    """
    if abs(c10) > abs(c00):
        c00, c01, c10, c11 = c10, c11, c00, c01
        b0, b1 = b1, b0
    if c00 == 0.0:
        return 0.0, 0.0, True
    f = c10 / c00
    u11 = c11 - f * c01
    if u11 == 0.0:
        return 0.0, 0.0, True
    z1 = (b1 - f * b0) / u11
    z0 = (b0 - c01 * z1) / c00
    return z0, z1, False


@njit(cache=True, inline="always", error_model="numpy")
def _shape_edge(x, ui, D, S, mask, k0, k1, v, u, h):
    """Fill the edge velocities u [-] and the shape factors h [-] of station values x; return a singular flag.

    The same formulas as :func:`ventorum.panel2d.vii._shape_and_edge`: ue
    solves (I - D diag(S x2)) ue = ui + D ((1 - S) x2) by the rank-2 form
    (Sherman-Morrison-Woodbury formula; W. W. Hager, SIAM Review 31(2),
    1989, pp. 221-239; see :func:`ventorum.panel2d.vii._rank2_solver`), and
    H = delta_star / theta with delta_star = m / ue at the mass-defect
    stations (1 instead of ue where mask is False). The sums run in another
    order than the BLAS product of numpy (round-off only).
    """
    n = x.shape[0]
    for j in range(n):
        v[j] = (1.0 - S[j]) * x[j, 1]
    a0 = x[k0, 1]
    a1 = x[k1, 1]
    for i in range(n):
        s = 0.0
        for j in range(n):
            s += D[i, j] * v[j]
        u[i] = ui[i] + s
    c00 = 1.0 - D[k0, k0] * a0
    c01 = 0.0 - D[k0, k1] * a1
    c10 = 0.0 - D[k1, k0] * a0
    c11 = 1.0 - D[k1, k1] * a1
    z0, z1, bad = _solve2(c00, c01, c10, c11, u[k0], u[k1])
    if bad:
        return True
    for i in range(n):
        u[i] = u[i] + (D[i, k0] * a0 * z0 + D[i, k1] * a1 * z1)
        us = u[i] if mask[i] else 1.0
        h[i] = (S[i] * x[i, 1] + (1.0 - S[i]) * x[i, 1] / us) / x[i, 0]
    return False


@njit(cache=True, nogil=True, error_model="numpy")
def shape_and_edge(x, ui, D, S, mask):
    """Return the edge velocities [-], the shape factors [-] and a singular flag of station values (one case).

    See :func:`ventorum.panel2d.vii._shape_and_edge`.
    """
    n = x.shape[0]
    k0, k1 = _rank2_stations(S)
    v = np.empty(n)
    u = np.empty(n)
    h = np.empty(n)
    bad = _shape_edge(x, ui, D, S, mask, k0, k1, v, u, h)
    return u, h, bad


@njit(cache=True, nogil=True, error_model="numpy")
def limit_step(x0, d, ui, D, S, mask, third):
    """Return the step factor of a Newton or Levenberg-Marquardt step and a singular flag (one case).

    The rule of :func:`ventorum.panel2d.vii._limit_step`: theta and the
    second variable at the stations of ``mask`` and the third variable at
    the stations ``third`` fall by at most 50 % and rise by at most 200 %;
    then the factor is halved (at most 60 times) until theta and the second
    variable stay positive, ue stays positive and H - 1 falls by at most
    50 %. A step that is not finite gives 0.
    """
    n = x0.shape[0]
    for i in range(n):
        for j in range(3):
            if not math.isfinite(d[i, j]):
                return 0.0, False
    dec = 0.0
    inc = 0.0
    nan = False
    for col in range(2):
        for i in range(n):
            if mask[i]:
                r = d[i, col] / x0[i, col]
                if r != r:
                    nan = True
                else:
                    if -r > dec:
                        dec = -r
                    if r > inc:
                        inc = r
    for t in range(third.shape[0]):
        i = third[t]
        r = d[i, 2] / x0[i, 2]
        if r != r:
            nan = True
        else:
            if -r > dec:
                dec = -r
            if r > inc:
                inc = r
    lam = 1.0
    if not nan:
        if dec > 0.0 and 0.5 / dec < lam:
            lam = 0.5 / dec
        if inc > 0.0 and 2.0 / inc < lam:
            lam = 2.0 / inc
    k0, k1 = _rank2_stations(S)
    v = np.empty(n)
    u = np.empty(n)
    h0 = np.empty(n)
    h = np.empty(n)
    xt = np.empty((n, 3))
    if _shape_edge(x0, ui, D, S, mask, k0, k1, v, u, h0):
        return 0.0, True
    for _ in range(60):
        for i in range(n):
            for j in range(3):
                xt[i, j] = x0[i, j] + lam * d[i, j]
        ok = True
        for i in range(n):
            if mask[i] and not (xt[i, 0] > 0.0 and xt[i, 1] > 0.0):
                ok = False
                break
        if ok:
            if _shape_edge(xt, ui, D, S, mask, k0, k1, v, u, h):
                return 0.0, True
            for i in range(n):
                if mask[i] and not (u[i] > 0.0 and h[i] > 1.0 + 0.5 * (h0[i] - 1.0)):
                    ok = False
                    break
            if ok:
                return lam, False
        lam *= 0.5
    return 0.0, False


# ---------------------------------------------------------------------------
# Station Newton iteration and marches (the numpy reference: ibl2d.march.station_newton,
# vii._march_side_reference and the wake loop of vii.initial_state)
# ---------------------------------------------------------------------------


@njit(cache=True)
def _solve3(J, R):
    """Return the solution d of J d = -R (3 x 3, partial pivoting) and a validity flag.

    The flag is False (and d zero) when the determinant is not finite or
    its size is at most 1e-300, or when R is not finite, as in the
    reference.
    """
    A = np.empty((3, 3))
    for i in range(3):
        for j in range(3):
            A[i, j] = J[i][j]
    b = np.empty(3)
    for i in range(3):
        b[i] = -R[i]
    det = 1.0
    for k in range(3):
        p = k
        big = abs(A[k, k])
        for i in range(k + 1, 3):
            if abs(A[i, k]) > big:
                big = abs(A[i, k])
                p = i
        if p != k:
            det = -det
            for j in range(3):
                t = A[k, j]
                A[k, j] = A[p, j]
                A[p, j] = t
            t = b[k]
            b[k] = b[p]
            b[p] = t
        det *= A[k, k]
        if A[k, k] != 0.0:
            for i in range(k + 1, 3):
                f = A[i, k] / A[k, k]
                for j in range(k + 1, 3):
                    A[i, j] -= f * A[k, j]
                b[i] -= f * b[k]
    ok = math.isfinite(det) and abs(det) > 1e-300
    for i in range(3):
        ok = ok and math.isfinite(R[i])
    d = np.zeros(3)
    if not ok:
        return d, False
    for i in range(2, -1, -1):
        s = b[i]
        for j in range(i + 1, 3):
            s -= A[i, j] * d[j]
        d[i] = s / A[i, i]
    return d, True


@njit(cache=True)
def _station_residuals(kind, st1, th, ds, c, ue2, dxi, re, ncrit, w_forced, has_hfix, h_fix, law_a, law_d):
    """Return the residuals of one interval for the downstream state (th, ds, c) and the fraction w.

    With ``has_hfix`` the kinetic-energy equation is replaced by H = h_fix;
    ``law_d`` is NaN in direct mode (edge velocity ``ue2``), else the
    downstream edge velocity follows ue2 = law_a / (1 - law_d delta_star2).
    """
    v_th = _seed(th, 0)
    v_ds = _seed(ds, 1)
    v_c = _seed(c, 2)
    s1 = (_const(st1[0], v_th), _const(st1[1], v_th), _const(st1[2], v_th), _const(st1[3], v_th))
    if law_d != law_d:
        u2 = _const(ue2, v_th)
    else:
        u2 = _div(_const(law_a, v_th), _rsubs(1.0, _mul(_const(law_d, v_th), v_ds)))
    s2 = (v_th, v_ds, v_c, u2)
    w = 0.0
    if kind == TRANSITION:
        # This march only supplies a first estimate. It has no coupled
        # endpoint yet. Keep it independent of the local laminar solve.
        wd = transition_fraction(s1, dxi, re, ncrit, w_forced)
        r1, r2, r3, wd = _transition_parts(s1, s2, dxi, re, ncrit, wd)
        w = wd[0]
    else:
        r1, r2, r3 = interval_residuals(kind, s1, s2, dxi, re)
    if has_hfix:
        r2 = _subs(_divs(_div(v_ds, v_th), h_fix), 1.0)
    return r1, r2, r3, w


@njit(cache=True, inline="always")
def _rowmax3(a, b, c):
    """Return the largest absolute value of three values (NaN when one is NaN, as numpy.max)."""
    return _nanmax(_nanmax(abs(a), abs(b)), abs(c))


@njit(cache=True)
def station_newton(kind, st1, ue2, dxi, re, guess, ncrit, w_forced, has_hfix, h_fix, law_a, law_d):
    """Solve the equations of one interval for the downstream station (one case).

    The copy of :func:`ventorum.ibl2d.march.station_newton` for one case in
    float64 (40 iterations, tolerance 1e-10). ``has_hfix`` selects the fixed
    shape factor ``h_fix``; ``law_d`` NaN means direct mode. Returns (theta,
    delta_star, c, ok, w).
    """
    tol = 1e-10
    th = guess[0] * 1.0
    ds = guess[1] * 1.0
    c = guess[2] * 1.0
    ok = False
    for _ in range(40):
        r1, r2, r3, _w = _station_residuals(kind, st1, th, ds, c, ue2, dxi, re, ncrit, w_forced, has_hfix, h_fix,
                                             law_a, law_d)
        R = (r1[0], r2[0], r3[0])
        Jm = ((r1[1][0], r1[1][1], r1[1][2]), (r2[1][0], r2[1][1], r2[1][2]), (r3[1][0], r3[1][1], r3[1][2]))
        d, ok = _solve3(Jm, R)
        res = _rowmax3(R[0], R[1], R[2])
        lam = 1.0 + 0.0 * th
        rel = _nanmax(abs(d[0]) / th, abs(d[1]) / ds)
        if kind != LAMINAR:
            rel = _nanmax(rel, abs(d[2]) / c)
        if rel > 0.5:
            lam = 0.5 / rel
        h_old = ds / th
        for _k in range(30):
            h_new = (ds + lam * d[1]) / (th + lam * d[0])
            bad = h_new < 1.0 + 0.5 * (h_old - 1.0)
            if law_d == law_d:
                bad = bad or (law_d * (ds + lam * d[1]) > 0.9)
            if not bad:
                break
            lam = 0.5 * lam
        th = th + lam * d[0]
        ds = ds + lam * d[1]
        c = c + lam * d[2]
        if res < tol or not ok:
            break
    r1, r2, r3, w = _station_residuals(kind, st1, th, ds, c, ue2, dxi, re, ncrit, w_forced, has_hfix, h_fix, law_a,
                                       law_d)
    res = _rowmax3(r1[0], r2[0], r3[0])
    ok = ok and (res < 1e3 * tol) and math.isfinite(res)
    return th, ds, c, ok, w


@njit(cache=True, inline="always")
def _law(coupled, ui, D, mm, g):
    """Return the local interaction law (a, d) of station g; d is NaN in direct mode."""
    if not coupled:
        return 0.0, np.nan
    a = ui[g] + np.dot(D[g], mm) - D[g, g] * mm[g]
    return a, D[g, g]


@njit(cache=True, inline="always")
def _march_edge(coupled, law_a, law_d, ue, k, mm, g, ds):
    """Set the edge velocity and the mass defect of a marched station (interaction law only)."""
    if not coupled:
        return
    den = 1.0 - law_d * ds
    if law_a > 0.0 and den > 0.1:
        ue[k] = law_a / den
    mm[g] = ue[k] * ds


@njit(cache=True, nogil=True)
def march_side(nodes, ue, a, re, hs, f0, dxi, ncrit, jf, wfv, coupled, ui, D, mm):
    """March one side for the first estimate (copy of :func:`ventorum.panel2d.vii._march_side_reference`).

    Parameters
    ----------
    nodes : np.ndarray
        Station node indices of the side (int64).
    ue : np.ndarray
        Edge velocities of the side [-] (changed in place with the interaction law).
    a : float
        Velocity gradient at the stagnation point [1/m].
    re : float
        Reynolds number per unit length [1/m].
    hs, f0 : float
        Stagnation shape factor [-] and its laminar skin-friction factor [-].
    dxi : np.ndarray
        Interval lengths of the side [m].
    ncrit : float
        Critical amplification exponent [-].
    jf, wfv : int, float
        Forced transition interval (-1: none) and its fraction [-].
    coupled : bool
        Quasi-simultaneous march (interaction law) instead of the direct march.
    ui, D, mm : np.ndarray
        Inviscid station velocities [-], mass-defect influence matrix and
        station mass defects [m] (``mm`` changed in place).

    Returns
    -------
    tuple
        Station values (theta, delta_star, c), shape (m, 3), and the
        position of the last laminar station.
    """
    m = nodes.shape[0]
    out = np.zeros((m, 3))
    th0 = math.sqrt(f0 / ((2.0 + hs) * re * a))
    out[0, 0] = th0
    out[0, 1] = hs * th0
    out[0, 2] = 0.0
    if coupled:
        g0 = nodes[0]
        la, ld = _law(coupled, ui, D, mm, g0)
        _march_edge(coupled, la, ld, ue, 0, mm, g0, hs * th0)
    turb = False
    itr = m - 1
    frozen = False
    h_frozen = 0.0
    for j in range(m - 1):
        g = nodes[j + 1]
        la, ld = _law(coupled, ui, D, mm, g)
        st1 = (out[j, 0], out[j, 1], out[j, 2], ue[j])
        u2 = ue[j + 1]
        dx = dxi[j]
        if not turb:
            h1 = out[j, 1] / out[j, 0]
            r1 = transition_growth_rate(h1, out[j, 0], ue[j] * out[j, 0] * re)[0]
            forced = jf >= 0 and jf == j
            if out[j, 2] + dxi[j] * r1 >= ncrit or forced:
                g_c = ctau_start(out[j, 0], out[j, 1], ue[j], re)
                t, d, c, ok, _w = station_newton(TRANSITION, st1, u2, dx, re, (st1[0], st1[1], g_c), ncrit,
                                                 wfv if forced else 2.0, False, 0.0, la, ld)
                turb = True
                itr = j
                frozen = False
                if not (ok and d / t < 4.0):
                    frozen = True
                    h_frozen = _pymin(out[j, 1] / out[j, 0], 2.5)
                    st1t = (st1[0], st1[1], g_c, st1[3])
                    t, d, c, ok, _w = station_newton(TURBULENT, st1t, u2, dx, re, (st1[0], st1[1], g_c), ncrit,
                                                     2.0, True, h_frozen, la, ld)
                if ok:
                    out[j + 1, 0] = t
                    out[j + 1, 1] = d
                    out[j + 1, 2] = c
                else:
                    out[j + 1, 0] = out[j, 0]
                    out[j + 1, 1] = out[j, 1]
                    out[j + 1, 2] = g_c
                _march_edge(coupled, la, ld, ue, j + 1, mm, g, out[j + 1, 1])
                continue
            kind = LAMINAR
        else:
            kind = TURBULENT
        hf = frozen
        t, d, c, ok, _w = station_newton(kind, st1, u2, dx, re, (st1[0], st1[1], st1[2]), ncrit, 2.0, frozen,
                                         h_frozen, la, ld)
        u_new = ue[j + 1] if not coupled else la / _pymax(1.0 - ld * d, 0.1)
        hsep = 4.0 if kind == LAMINAR else separation_shape_factor(u_new * t * re)
        if not hf and not (ok and d / t < hsep):
            frozen = True
            h_frozen = _pymin(out[j, 1] / out[j, 0], hsep - 0.2)
            t, d, c, ok, _w = station_newton(kind, st1, u2, dx, re, (st1[0], st1[1], st1[2]), ncrit, 2.0,
                                             True, h_frozen, la, ld)
        if ok:
            out[j + 1, 0] = t
            out[j + 1, 1] = d
            out[j + 1, 2] = c
        else:
            out[j + 1, 0] = out[j, 0] * 1.01
            out[j + 1, 1] = out[j, 1] * 1.01
            out[j + 1, 2] = out[j, 2]
        _march_edge(coupled, la, ld, ue, j + 1, mm, g, out[j + 1, 1])
    return out, itr


@njit(cache=True, nogil=True)
def march_wake(xd, ue_all, n, wake_len, re, coupled, ui, D, mm):
    """March the wake stations n + 1 to n + nw - 1 (copy of the wake loop of :func:`ventorum.panel2d.vii.initial_state`).

    ``xd`` (station values) and ``ue_all`` (station edge velocities) are
    changed in place; station n must hold the trailing-edge start values.
    """
    nw = wake_len.shape[0] + 1
    for j in range(nw - 1):
        g1 = n + j
        g2 = n + j + 1
        la, ld = _law(coupled, ui, D, mm, g2)
        st1 = (xd[g1, 0], xd[g1, 1], xd[g1, 2], ue_all[g1])
        t, d, c, ok, _w = station_newton(WAKE, st1, ue_all[g2], wake_len[j], re, (st1[0], st1[1], st1[2]), 9.0,
                                         2.0, False, 0.0, la, ld)
        if ok:
            xd[g2, 0] = t
            xd[g2, 1] = d
            xd[g2, 2] = c
        else:
            xd[g2, 0] = xd[g1, 0]
            xd[g2, 1] = xd[g1, 1]
            xd[g2, 2] = xd[g1, 2]
        _march_edge(coupled, la, ld, ue_all, g2, mm, g2, xd[g2, 1])


# ---------------------------------------------------------------------------
# Velocity of the vortex sheet at one point (the numpy reference:
# coupling._velocity_matrices and coupling._vortex_velocity)
# ---------------------------------------------------------------------------

_TWO_PI = 2.0 * math.pi


@njit(cache=True, inline="always")
def _local(px, py, sx, sy, ex, ey):
    """Return xi, eta, the length and the unit tangent of a panel for a field point."""
    dx = ex - sx
    dy = ey - sy
    length = math.hypot(dx, dy)
    tx = dx / length
    ty = dy / length
    rx = px - sx
    ry = py - sy
    return rx * tx + ry * ty, -rx * ty + ry * tx, length, tx, ty


@njit(cache=True, inline="always")
def _vortex_global(px, py, sx, sy, ex, ey):
    """Return the global velocity per unit start and end strength of a linear vortex panel."""
    x, e, L, tx, ty = _local(px, py, sx, sy, ex, ey)
    t2 = x - L
    r1 = x * x + e * e
    r2 = t2 * t2 + e * e
    i0 = math.atan2(e, t2) - math.atan2(e, x)
    j0 = 0.5 * math.log(r1 / r2)
    i1 = x * i0 - e * j0
    j1 = x * j0 - L + e * i0
    k = 1.0 / _TWO_PI
    u1 = k * (i0 - i1 / L)
    u2 = k * (i1 / L)
    v1 = -k * (j0 - j1 / L)
    v2 = -k * (j1 / L)
    return u1 * tx - v1 * ty, u1 * ty + v1 * tx, u2 * tx - v2 * ty, u2 * ty + v2 * tx


@njit(cache=True, inline="always")
def _source_global(px, py, sx, sy, ex, ey):
    """Return the global velocity per unit strength of a constant source panel."""
    x, e, L, tx, ty = _local(px, py, sx, sy, ex, ey)
    if abs(e) < 1e-12 * L:
        e = 0.0 * e + 0.0
    t2 = x - L
    r1 = x * x + e * e
    r2 = t2 * t2 + e * e
    u = math.log(r1 / r2) / (4.0 * math.pi)
    v = (math.atan2(e, t2) - math.atan2(e, x)) / _TWO_PI
    return u * tx - v * ty, u * ty + v * tx


@njit(cache=True, nogil=True)
def sheet_velocity(px, py, nodes, gamma, te_kv, te_ks, blunt, ground, vx, vy):
    """Return the velocity at one point: the free stream plus the vortex sheet of one airfoil.

    The nodes of the airfoil are 0 to N - 1 with the panels (j, j + 1) and,
    for a blunt trailing edge, the gap panel (N - 1, 0) with the constant
    vortex and source strengths te_kv (gamma_0 - gamma_last) and te_ks
    (gamma_0 - gamma_last) (see :class:`ventorum.panel2d.solver.PanelLayout`).
    In ground effect the mirror images about y = 0 are added. The same
    terms as :func:`ventorum.panel2d.coupling._vortex_velocity`; the sum
    over the nodes runs in node order.

    Parameters
    ----------
    px, py : float
        Field point [m].
    nodes : np.ndarray
        Node coordinates, shape (N, 2) [m].
    gamma : np.ndarray
        Nodal vortex strengths [-], shape (N,).
    te_kv, te_ks : float
        Gap-panel coefficients [-].
    blunt : bool
        True when the trailing edge has a gap panel.
    ground : bool
        True in ground effect.
    vx, vy : float
        Free-stream velocity [-].

    Returns
    -------
    tuple of float
        Velocity (u, v) [-].
    """
    n = nodes.shape[0]
    a1x = np.empty(n)
    a1y = np.empty(n)
    a2x = np.empty(n)
    a2y = np.empty(n)
    npn = n if blunt else n - 1
    for p in range(npn):
        i = p
        j = p + 1 if p < n - 1 else 0
        sx, sy, ex, ey = nodes[i, 0], nodes[i, 1], nodes[j, 0], nodes[j, 1]
        g1x, g1y, g2x, g2y = _vortex_global(px, py, sx, sy, ex, ey)
        if ground:
            h1x, h1y, h2x, h2y = _vortex_global(px, py, sx, -sy, ex, -ey)
            g1x = g1x - h1x
            g1y = g1y - h1y
            g2x = g2x - h2x
            g2y = g2y - h2y
        a1x[p] = g1x
        a1y[p] = g1y
        a2x[p] = g2x
        a2y[p] = g2y
    ux = 0.0
    uy = 0.0
    colx = 0.0
    coly = 0.0
    if blunt:
        p = n - 1
        sx, sy, ex, ey = nodes[p, 0], nodes[p, 1], nodes[0, 0], nodes[0, 1]
        wx, wy = _source_global(px, py, sx, sy, ex, ey)
        if ground:
            mx, my = _source_global(px, py, sx, -sy, ex, -ey)
            wx = wx + mx
            wy = wy + my
        colx = te_kv * (a1x[p] + a2x[p]) + te_ks * wx
        coly = te_kv * (a1y[p] + a2y[p]) + te_ks * wy
    for k in range(n):
        bx = (a1x[k] if k < n - 1 else 0.0) + (a2x[k - 1] if k >= 1 else 0.0)
        by = (a1y[k] if k < n - 1 else 0.0) + (a2y[k - 1] if k >= 1 else 0.0)
        if blunt and k == 0:
            bx += colx
            by += coly
        if blunt and k == n - 1:
            bx -= colx
            by -= coly
        ux += bx * gamma[k]
        uy += by * gamma[k]
    return ux + vx, uy + vy
