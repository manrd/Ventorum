# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Direct march of the integral boundary layer for a given edge velocity.

The march solves the discrete equations of :mod:`ventorum.ibl2d.equations`
station by station along one surface for a given edge velocity ue(s)
(direct mode). It uses the same equations and closures as the coupled
viscous-inviscid solver of :mod:`ventorum.panel2d.vii`; the coupled solver
uses it for its first estimate.

* Start: the stagnation-point (Hiemenz) similarity solution when ue(s[0])
  is zero (ue proportional to s near s[0]), else the flat-plate (Blasius)
  similarity solution, or a given momentum thickness theta0 with the
  Blasius shape factor of the closure.
* Each station: Newton iteration on (theta, delta_star, c) with the exact
  Jacobian of the discrete equations.
* Transition: envelope e^N (free, critical exponent ncrit) or forced at a
  given position, at the interpolated point inside the interval.
* Separation: in direct mode the kinetic-energy equation is singular where
  dH*/dH = 0 (Goldstein singularity; Drela and Giles 1987): H = 4 for the
  laminar closure and H = H0(Re_theta) for the turbulent closure. When a
  station reaches this shape factor, or the station Newton has no
  solution, the march stops, marks the station as separated and returns
  the partial result. There is no inverse mode here; the coupled solver
  handles separated flow.
* The station solve (:func:`station_newton`) also accepts a local
  interaction law instead of a given edge velocity (quasi-simultaneous
  coupling); the coupled solver uses it for one of its first estimates.

Sources: M. Drela and M. B. Giles, AIAA Journal 25(10), 1987, pp.
1347-1355; M. Drela, MIT GTL Report 187, 1986; K. Hiemenz (1911) and
H. Blasius (1908) for the similarity solutions (as given in H. Schlichting,
Boundary-Layer Theory); A. E. P. Veldman, Computers and Fluids 38(3), 2009,
pp. 496-508 (quasi-simultaneous interaction law). No program source code
was read or used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ventorum.core.errors import InputError
from ventorum.ibl2d import closure as cl
from ventorum.ibl2d import equations as eq
from ventorum.ibl2d import transition as tr
from ventorum.ibl2d.dual import constant, variables

__all__ = [
    "BoundaryLayerResult",
    "march_direct",
    "march_direct_batch",
    "stagnation_shape_factor",
    "blasius_shape_factor",
    "station_newton",
]


@dataclass
class BoundaryLayerResult:
    """Result of a direct boundary-layer march.

    For :func:`march_direct` the arrays have shape (n,); for
    :func:`march_direct_batch` they have shape (B, n) and the scalars have
    shape (B,). Values after a separation point are NaN.

    Attributes
    ----------
    s : array
        Surface coordinate of the stations [m].
    ue : array
        Edge velocity over the reference speed [-].
    theta : array
        Momentum thickness [m].
    delta_star : array
        Displacement thickness [m].
    H : array
        Shape factor [-].
    Cf : array
        Skin-friction coefficient based on ue [-] (NaN at a stagnation
        point, where ue = 0).
    C_tau : array
        Shear-stress coefficient [-] (NaN at laminar stations).
    N : array
        Amplification exponent [-] (NaN at turbulent stations).
    turbulent : array of bool
        True at turbulent stations.
    transition_s : float or array
        Transition position [m], NaN when the layer stays laminar.
    separation_s : float or array
        Position of the station where the march stopped by separation [m],
        NaN when the layer stays attached.
    separated : bool or array
        True when the march stopped by separation.
    transpiration : array
        Wall transpiration velocity d(ue delta_star)/ds [-] (over the
        reference speed), the source strength for the coupling.
    """

    s: np.ndarray
    ue: np.ndarray
    theta: np.ndarray
    delta_star: np.ndarray
    H: np.ndarray
    Cf: np.ndarray
    C_tau: np.ndarray
    N: np.ndarray
    turbulent: np.ndarray
    transition_s: float | np.ndarray
    separation_s: float | np.ndarray
    separated: bool | np.ndarray
    transpiration: np.ndarray


def _scalar_root(fun, x0: float) -> float:
    """Return a root of a scalar function by the secant method."""
    x1 = x0 + 1e-3
    f0, f1 = fun(x0), fun(x1)
    for _ in range(100):
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        x0, f0, x1, f1 = x1, f1, x2, fun(x2)
        if abs(x1 - x0) < 1e-15:
            break
    return float(x1)


#: Shape factors of the similarity flows, per flow and per set of closure and root functions (see
#: :func:`_similarity_root`).
_ROOTS: dict = {}
#: Largest number of entries of ``_ROOTS`` (a new set of functions, for example in a test, adds one).
_ROOTS_MAX = 8


def _similarity_root(name, fun, x0):
    """Return the root of a similarity shape-factor equation, computed once.

    The root depends only on the laminar closure functions, so it is a
    constant. The key holds the closure functions and the root function:
    a replaced function gives a new root. The stored value is the same
    float as a new computation.
    """
    key = (name, cl.laminar_cf_factor, cl.laminar_dissipation_factor, _scalar_root)
    value = _ROOTS.get(key)
    if value is None:
        value = _scalar_root(fun, x0)
        if len(_ROOTS) >= _ROOTS_MAX:
            _ROOTS.clear()
        _ROOTS[key] = value
    return value


def stagnation_shape_factor() -> float:
    """Return the closure shape factor of the stagnation-point flow.

    Root of 3 f(H) = (2 + H) g(H) with the laminar closure (Hiemenz
    similarity; see :func:`ventorum.ibl2d.equations.similarity_residuals`).
    The root is computed once for each set of closure functions.

    Returns
    -------
    float
        Shape factor [-] (about 2.24; the exact Hiemenz value is 2.216).
    """

    def fun(h):
        f = float(cl.laminar_cf_factor(h)[0])
        g = float(cl.laminar_dissipation_factor(h)[0])
        return 3.0 * f - (2.0 + h) * g

    return _similarity_root("stagnation", fun, 2.2)


def blasius_shape_factor() -> float:
    """Return the closure shape factor of the flat-plate flow.

    Root of g(H) = f(H) with the laminar closure (Blasius similarity).
    The root is computed once for each set of closure functions.

    Returns
    -------
    float
        Shape factor [-] (about 2.59).
    """

    def fun(h):
        return float(cl.laminar_dissipation_factor(h)[0]) - float(cl.laminar_cf_factor(h)[0])

    return _similarity_root("blasius", fun, 2.59)


def _xp_of(a):
    """Return the array module of ``a``."""
    if isinstance(a, np.ndarray):
        return np
    import torch

    return torch


def _rowmax(xp, R):
    """Return the largest absolute value of each row of R."""
    if xp is np:
        return np.max(np.abs(R), axis=-1)
    return R.abs().max(-1).values


def _solve3(xp, J, R):
    """Solve the batched 3x3 systems J d = -R; return d and a validity mask."""
    if xp is np:
        det = np.linalg.det(J)
        ok = np.isfinite(det) & (np.abs(det) > 1e-300) & np.all(np.isfinite(R), axis=-1)
        Js = np.where(ok[:, None, None], J, np.eye(3)[None])
        Rs = np.where(ok[:, None], R, 0.0)
        d = np.linalg.solve(Js, -Rs[..., None])[..., 0]
        return d, ok
    from ventorum.gpu import linalg

    det = linalg.det(J)
    ok = xp.isfinite(det) & (det.abs() > 1e-300) & xp.all(xp.isfinite(R), dim=-1)
    eye = xp.eye(3, dtype=J.dtype, device=J.device).expand_as(J)
    Js = xp.where(ok[:, None, None], J, eye)
    Rs = xp.where(ok[:, None], R, xp.zeros_like(R))
    d = linalg.solve(Js, -Rs[..., None])[..., 0]
    return d, ok


def station_newton(kind, st1, ue2, dxi, re, guess, *, ncrit=None, w_forced=None, h_fix=None,
                   max_iter=40, tol=None, st0=None, dxi0=None, law=None):
    """Solve the equations of one interval for the downstream station.

    Parameters
    ----------
    kind : int
        Interval kind of :mod:`ventorum.ibl2d.equations` (LAMINAR,
        TURBULENT, WAKE or TRANSITION).
    st1 : tuple of array
        ``(theta, delta_star, c, ue)`` of the upstream station, shape (B,).
    ue2 : array
        Edge velocity of the downstream station [-], shape (B,).
    dxi : array
        Interval length [m], shape (B,).
    re : float or array
        Reynolds number [-].
    guess : tuple of array
        First estimate of ``(theta, delta_star, c)`` downstream.
    ncrit, w_forced : array, optional
        Transition data for the TRANSITION kind. When ncrit is None,
        w_forced holds the fraction from the laminar prediction.
    h_fix : array, optional
        When given, the kinetic-energy equation is replaced by H = h_fix
        (used only to build a first estimate past a separation point).
    st0, dxi0 : optional
        For the POST kind: ``(theta, delta_star, N, ue)`` of the last laminar
        station and the length of the transition interval; ``w_forced`` is
        then the forced fraction of the transition interval.
    max_iter : int
        Largest number of Newton iterations.
    tol : float or None
        Convergence limit of the largest absolute residual [-]. None selects
        1e-10 in float64 and 1e-5 (about 100 times the unit round-off) in
        float32. Newton stops at this target. A final finite residual below
        1e3 times this target is accepted, also at the iteration limit.
    law : tuple of array, optional
        ``(a, d)``: when given, the downstream edge velocity is not fixed but
        follows the local interaction law ue2 = a + d ue2 delta_star2, that
        is ue2 = a / (1 - d delta_star2) [-] (quasi-simultaneous coupling,
        Veldman 2009); ``ue2`` is then ignored. ``a`` [-] holds the inviscid
        velocity and the influence of the other stations, ``d`` [1/m] the
        influence of the mass defect of the station on its own edge
        velocity.

    Returns
    -------
    tuple
        ``(theta, delta_star, c, ok, w)``: the downstream state, a mask of
        the converged stations and, for the TRANSITION kind, the fraction w
        of the transition point (else None).
    """
    if law is not None:
        ue2 = law[0]
    xp = _xp_of(ue2)
    if kind == eq.TRANSITION and ncrit is not None:
        # The initial march supplies only the upstream state and a trip.
        # Keep its estimate fixed during this local solve. The global
        # Newton system supplies the downstream speed for onset.
        upstream = tuple(variables(st1, xp=xp, derivatives=False))
        w_forced = eq.transition_fraction(upstream, dxi, re, ncrit, w_forced).val
        ncrit = None
    if tol is None:
        tol = 1e-10 if (xp is np or ue2.dtype == xp.float64) else 1e-5
    th, ds, c = (g * 1.0 for g in guess)
    ok = None
    w_out = None

    def edge(v_ds, like):
        if law is None:
            return constant(ue2, like)
        return constant(law[0], like) / (1.0 - constant(law[1], like) * v_ds)

    for _ in range(max_iter):
        v_th, v_ds, v_c = variables([th, ds, c], xp=xp)
        like = v_th
        s1 = tuple(constant(a, like) for a in st1)
        u2 = edge(v_ds, like)
        s2 = (v_th, v_ds, v_c, u2)
        if kind == eq.TRANSITION:
            r1, r2, r3, w = eq.transition_residuals(s1, s2, dxi, re, ncrit, w_forced)
            w_out = w.val
        elif kind == eq.POST:
            s0 = tuple(constant(a, like) for a in st0)
            r1, r2, r3 = eq.post_transition_residuals(s0, s1, s2, dxi0, dxi, re, ncrit, w_forced)
        else:
            r1, r2, r3 = eq.interval_residuals(kind, s1, s2, dxi, re)
        if h_fix is not None:
            r2 = v_ds / v_th / h_fix - 1.0
        R = xp.stack([r1.val, r2.val, r3.val], -1)
        J = xp.stack([r1.der, r2.der, r3.der], -2)
        d, ok = _solve3(xp, J, R)
        res = _rowmax(xp, R)
        # Step limit: relative changes at most 0.5, H stays above 1.
        lam = 1.0 + 0.0 * th
        rel = xp.maximum(abs(d[:, 0]) / th, abs(d[:, 1]) / ds)
        if kind != eq.LAMINAR:
            rel = xp.maximum(rel, abs(d[:, 2]) / c)
        # Divide only where the limit acts: rel can be exactly 0 (a zero step),
        # and 0.5 / 0 raises under np.errstate(divide="raise").
        big = rel > 0.5
        lam = xp.where(big, 0.5 / xp.where(big, rel, 1.0), lam)
        h_old = ds / th
        for _k in range(30):
            h_new = (ds + lam * d[:, 1]) / (th + lam * d[:, 0])
            bad = h_new < 1.0 + 0.5 * (h_old - 1.0)
            if law is not None:
                # The interaction law must keep a positive edge velocity.
                bad = bad | (law[1] * (ds + lam * d[:, 1]) > 0.9)
            if not bool(xp.any(bad)):
                break
            lam = xp.where(bad, 0.5 * lam, lam)
        th = th + lam * d[:, 0]
        ds = ds + lam * d[:, 1]
        c = c + lam * d[:, 2]
        if bool(xp.all((res < tol) | ~ok)):
            break
    # Final residual check.
    v_th, v_ds, v_c = variables([th, ds, c], xp=xp)
    s1 = tuple(constant(a, v_th) for a in st1)
    s2 = (v_th, v_ds, v_c, edge(v_ds, v_th))
    if kind == eq.TRANSITION:
        r1, r2, r3, w = eq.transition_residuals(s1, s2, dxi, re, ncrit, w_forced)
        w_out = w.val
    elif kind == eq.POST:
        s0 = tuple(constant(a, v_th) for a in st0)
        r1, r2, r3 = eq.post_transition_residuals(s0, s1, s2, dxi0, dxi, re, ncrit, w_forced)
    else:
        r1, r2, r3 = eq.interval_residuals(kind, s1, s2, dxi, re)
    if h_fix is not None:
        r2 = v_ds / v_th / h_fix - 1.0
    R = xp.stack([r1.val, r2.val, r3.val], -1)
    res = _rowmax(xp, R)
    ok = ok & (res < 1e3 * tol) & xp.isfinite(res)
    return th, ds, c, ok, w_out


def _turbulent_ceq_sqrt(xp, th, ds, ue, re):
    """Return sqrt(TRANSITION_CTAU_FACTOR * Ctau_eq) of a state."""
    h = ds / th
    rt = ue * th * re
    hs = cl.turbulent_h_star(h, rt, xp=xp)[0]
    us = cl.slip_velocity(h, hs, xp=xp)[0]
    ceq = cl.equilibrium_shear_coefficient(h, hs, us, xp=xp)[0]
    return xp.sqrt(eq.TRANSITION_CTAU_FACTOR * ceq)


def _march_fraction(xp, st1, n2, dx, re, ncrit, forced):
    """Invert the laminar amplification increase before a turbulent step.

    The rate is constant on the active part of the interval. If growth
    starts inside it, count back from N2. Otherwise count from N1. When
    the laminar prediction does not reach ncrit, only the trip applies.
    """
    th, ds, n1, ue = st1
    h = ds / th
    active = ue * th * re > tr.critical_re_theta(h, xp=xp)[0]
    rate = tr.amplification_rate(h, xp=xp)[0] * tr.growth_factor(h, xp=xp)[0] / th
    reaches = (n2 >= ncrit) & (rate > 0.0)
    inc = xp.where(reaches, dx * rate, 1.0)
    w = xp.where(active, (ncrit - n1) / inc, 1.0 - (n2 - ncrit) / inc)
    return xp.where(reaches & (w < forced), w, forced)


def march_direct_batch(s, ue_batch, Re_ref_batch, xp=None, *, ncrit=9.0, forced_transition_s=None,
                       theta0=None, device=None, dtype=None):
    """March many independent surfaces at once in direct mode.

    The station loop is sequential; the work at each station is vectorized
    over the batch. With ``xp=torch`` the arrays are torch tensors on the
    given device (CPU or CUDA).

    Parameters
    ----------
    s : array_like
        Surface coordinate [m], shape (n,), increasing.
    ue_batch : array_like
        Edge velocity over the reference speed [-], shape (B, n).
    Re_ref_batch : array_like
        Reynolds number V_ref L / nu [-] per surface, shape (B,) (L is the
        unit of s).
    xp : module, optional
        numpy (default) or torch.
    ncrit : float or array_like
        Critical amplification exponent [-]. Default 9.
    forced_transition_s : float, array_like or None
        Forced transition position [m] per surface, or None (free only).
    theta0 : float, array_like or None
        Momentum thickness at s[0] [m] for the Blasius start; None for the
        similarity start.
    device, dtype : optional
        Torch device and dtype (only with ``xp=torch``).

    Returns
    -------
    BoundaryLayerResult
        Arrays of shape (B, n).

    Raises
    ------
    InputError
        Each surface needs at least two stations with finite, increasing
        arc lengths [m] and finite edge velocities [-]. The Reynolds
        number [-] and any given initial thickness [m] must be finite
        and positive.
    """
    xp = np if xp is None else xp
    if xp is np:
        def arr(a):
            return np.asarray(a, dtype=np.float64)
    else:
        dt = xp.float64 if dtype is None else dtype

        def arr(a):
            return xp.as_tensor(np.asarray(a, dtype=np.float64) if not isinstance(a, xp.Tensor) else a,
                                dtype=dt, device=device)
    sv = arr(s)
    ue = arr(ue_batch)
    if ue.ndim == 1:
        ue = ue[None, :]
    if sv.ndim != 1 or sv.shape[0] < 2 or ue.ndim != 2 or ue.shape[1] != sv.shape[0]:
        raise InputError("Give at least two stations with one edge velocity ue per arc length s.")
    if not bool(xp.all(xp.isfinite(sv))) or not bool(xp.all(sv[1:] > sv[:-1])):
        raise InputError("Arc lengths s [m] must be finite and strictly increasing.")
    if not bool(xp.all(xp.isfinite(ue))):
        raise InputError("Edge velocities ue must be finite.")
    nb, n = ue.shape
    re = arr(Re_ref_batch)
    if not bool(xp.all(xp.isfinite(re) & (re > 0))):
        raise InputError("The Reynolds number Re_ref must be finite and positive.")
    if theta0 is not None:
        theta0 = arr(theta0)
        if not bool(xp.all(xp.isfinite(theta0) & (theta0 > 0))):
            raise InputError("The initial momentum thickness theta0 [m] must be finite and positive.")
    re = re * (1.0 + 0.0 * ue[:, 0])
    nc = arr(ncrit) * (1.0 + 0.0 * ue[:, 0])
    big = 1e300
    sf = arr(big if forced_transition_s is None else forced_transition_s) * (1.0 + 0.0 * ue[:, 0])
    nan = float("nan")

    def full(v):
        return v + 0.0 * ue

    TH = full(nan)
    DS = full(nan)
    C = full(nan)
    TURB = (0.0 * ue) > 1.0
    xtr = 0.0 * re + nan
    xsep = 0.0 * re + nan
    stop = (0.0 * re) > 1.0

    # Each row selects its own first station. The stagnation start fixes
    # stations 0 and 1; a flat-plate start at positive s fixes only station 0.
    stag_start = (ue[:, 0] <= 0.0) & (theta0 is None)
    hb = blasius_shape_factor()
    fb = float(cl.laminar_cf_factor(hb)[0])
    if theta0 is not None:
        TH[:, 0] = theta0 * (1.0 + 0.0 * re)
        DS[:, 0] = hb * TH[:, 0]
        C[:, 0] = 0.0
        start = 1
    elif float(sv[0]) > 0.0:
        safe_u0 = xp.where(stag_start, 1.0 + 0.0 * re, ue[:, 0])
        TH[:, 0] = xp.sqrt(2.0 * fb * sv[0] / (re * safe_u0))
        DS[:, 0] = hb * TH[:, 0]
        C[:, 0] = 0.0
        start = 1
    else:
        th1 = xp.sqrt(2.0 * fb * (sv[1] - sv[0]) / (re * ue[:, 1]))
        TH[:, 0] = 0.0
        DS[:, 0] = 0.0
        C[:, 0] = 0.0
        TH[:, 1] = th1
        DS[:, 1] = hb * th1
        C[:, 1] = 0.0
        start = 2
    if bool(xp.any(stag_start)):
        hs0 = stagnation_shape_factor()
        f0 = float(cl.laminar_cf_factor(hs0)[0])
        a = ue[stag_start, 1] / (sv[1] - sv[0])
        th1 = xp.sqrt(f0 / ((2.0 + hs0) * re[stag_start] * a))
        for j in (0, 1):
            TH[stag_start, j] = th1
            DS[stag_start, j] = hs0 * th1
            C[stag_start, j] = 0.0
    post = (0.0 * re) > 1.0
    p_th, p_ds, p_n, p_u, p_dx, p_wf = (0.0 * re for _ in range(6))
    for i in range(start, n):
        post_prev = post | False
        post = (0.0 * re) > 1.0
        th1, ds1, c1, u1 = TH[:, i - 1], DS[:, i - 1], C[:, i - 1], ue[:, i - 1]
        u2 = ue[:, i]
        dx = (sv[i] - sv[i - 1]) * (1.0 + 0.0 * re)
        act = ~stop & (~stag_start if i == 1 else True)
        lam = act & ~TURB[:, i - 1]
        trb = act & TURB[:, i - 1]
        new_th = TH[:, i] * 1.0
        new_ds = DS[:, i] * 1.0
        new_c = C[:, i] * 1.0
        new_turb = TURB[:, i - 1] | False
        failed = (0.0 * re) > 1.0
        sub_s = (th1, ds1, c1, u1)
        if bool(xp.any(lam)):
            idx = xp.nonzero(lam)[0] if xp is np else xp.nonzero(lam)[:, 0]
            st = tuple(a[idx] for a in sub_s)
            s1v = sv[i - 1]
            wf = (sf[idx] - s1v) / (sv[i] - s1v)
            wf = xp.where(wf < 0.0, 0.0 * wf, wf)
            wf = xp.where(sf[idx] < sv[i], wf, 2.0 + 0.0 * wf)
            # Laminar step first; the transition interval is the one where the
            # laminar N reaches ncrit (or that holds the forced point).
            t2, d2, n2, ok, _ = station_newton(eq.LAMINAR, st, u2[idx], dx[idx], re[idx], (st[0], st[1], st[2]))
            new_th[idx] = t2
            new_ds[idx] = d2
            new_c[idx] = n2
            failed[idx] = ~ok
            go = ok & ((n2 >= nc[idx]) | (wf <= 1.0))
            if bool(xp.any(go)):
                jdx = idx[go]
                stj = tuple(a[jdx] for a in sub_s)
                w = _march_fraction(xp, stj, n2[go], dx[jdx], re[jdx], nc[jdx], wf[go])
                g_c = _turbulent_ceq_sqrt(xp, t2[go], d2[go], u2[jdx], re[jdx])
                t3, d3, c3, ok3, w3 = station_newton(eq.TRANSITION, stj, u2[jdx], dx[jdx], re[jdx],
                                                     (t2[go], d2[go], g_c), w_forced=w)
                new_th[jdx] = t3
                new_ds[jdx] = d3
                new_c[jdx] = c3
                new_turb[jdx] = True
                failed[jdx] = ~ok3
                post[jdx] = True
                p_th[jdx], p_ds[jdx], p_n[jdx], p_u[jdx] = stj[0], stj[1], stj[2], stj[3]
                p_dx[jdx] = dx[jdx]
                p_wf[jdx] = w
                wcl = xp.where(w3 < 0.0, 0.0 * w3, xp.where(w3 > 1.0, 1.0 + 0.0 * w3, w3))
                xtr[jdx] = s1v + wcl * (sv[i] - s1v)
        for kind, sel in ((eq.POST, trb & post_prev), (eq.TURBULENT, trb & ~post_prev)):
            if not bool(xp.any(sel)):
                continue
            idx = xp.nonzero(sel)[0] if xp is np else xp.nonzero(sel)[:, 0]
            st = tuple(a[idx] for a in sub_s)
            extra = {}
            if kind == eq.POST:
                extra = dict(st0=(p_th[idx], p_ds[idx], p_n[idx], p_u[idx]), dxi0=p_dx[idx], w_forced=p_wf[idx])
            t2, d2, c2, ok, _ = station_newton(kind, st, u2[idx], dx[idx], re[idx], (st[0], st[1], st[2]),
                                               **extra)
            new_th[idx] = t2
            new_ds[idx] = d2
            new_c[idx] = c2
            failed[idx] = ~ok
        h2 = new_ds / new_th
        hsep_t = cl.separation_shape_factor(u2 * new_th * re, xp=xp)[0]
        hsep = xp.where(new_turb, hsep_t, 4.0 + 0.0 * h2)
        sep = act & (failed | ~(h2 < hsep))
        TH[:, i] = xp.where(sep, nan + 0.0 * h2, new_th)
        DS[:, i] = xp.where(sep, nan + 0.0 * h2, new_ds)
        C[:, i] = xp.where(sep, nan + 0.0 * h2, new_c)
        TURB[:, i] = new_turb & act
        xsep = xp.where(sep, sv[i] + 0.0 * re, xsep)
        stop = stop | sep
    lead = TH == 0.0
    H = xp.where(lead, blasius_shape_factor() + 0.0 * DS, DS / xp.where(lead, 1.0 + 0.0 * TH, TH))
    rt = re[:, None] * ue * TH
    rt = xp.where(lead, 1.0 + 0.0 * rt, rt)
    stag = rt <= 0.0
    rt = xp.where(stag, 1.0 + 0.0 * rt, rt)
    cf_l = 2.0 * cl.laminar_cf_factor(xp.where(TURB, 2.6 + 0.0 * H, H), xp=xp)[0] / rt
    cf_t = cl.turbulent_cf(xp.where(TURB, H, 1.4 + 0.0 * H), xp.where(TURB, rt, 1e4 + 0.0 * rt), xp=xp)[0]
    Cf = xp.where(TURB, cf_t, cf_l)
    Cf = xp.where(stag | lead, nan + 0.0 * Cf, Cf)
    ctau = xp.where(TURB, C * C, nan + 0.0 * C)
    nn = xp.where(TURB, nan + 0.0 * C, C)
    m = ue * DS
    if xp is np:
        trans = np.gradient(m, sv, axis=1)
    else:
        trans = xp.gradient(m, spacing=(sv,), dim=1)[0]
    return BoundaryLayerResult(
        s=sv,
        ue=ue,
        theta=TH,
        delta_star=DS,
        H=H,
        Cf=Cf,
        C_tau=ctau,
        N=nn,
        turbulent=TURB,
        transition_s=xtr,
        separation_s=xsep,
        separated=stop,
        transpiration=trans,
    )


def march_direct(s, ue, Re_ref, *, ncrit=9.0, forced_transition_s=None, theta0=None):
    """March one surface in direct mode (edge velocity given).

    Parameters
    ----------
    s : array_like
        Surface coordinate [m] (or chord units), shape (n,), increasing.
    ue : array_like
        Edge velocity over the reference speed [-], shape (n,). A zero at
        s[0] selects the stagnation-point start (ue proportional to s).
    Re_ref : float
        Reynolds number V_ref L / nu [-] with L the unit of s.
    ncrit : float
        Critical amplification exponent [-]. Default 9.
    forced_transition_s : float or None
        Forced transition position [m], or None for free transition only.
    theta0 : float or None
        Momentum thickness at s[0] [m] for the Blasius start, or None.

    Returns
    -------
    BoundaryLayerResult
        Arrays of shape (n,).

    Raises
    ------
    InputError
        The stations, edge velocities, Reynolds number or initial
        thickness fail the checks of :func:`march_direct_batch`.
    """
    r = march_direct_batch(
        s,
        np.asarray(ue, dtype=np.float64)[None, :],
        np.array([float(Re_ref)]),
        ncrit=ncrit,
        forced_transition_s=None if forced_transition_s is None else [float(forced_transition_s)],
        theta0=None if theta0 is None else [float(theta0)],
    )
    return BoundaryLayerResult(
        s=r.s,
        ue=r.ue[0],
        theta=r.theta[0],
        delta_star=r.delta_star[0],
        H=r.H[0],
        Cf=r.Cf[0],
        C_tau=r.C_tau[0],
        N=r.N[0],
        turbulent=r.turbulent[0],
        transition_s=float(r.transition_s[0]),
        separation_s=float(r.separation_s[0]),
        separated=bool(r.separated[0]),
        transpiration=r.transpiration[0],
    )
