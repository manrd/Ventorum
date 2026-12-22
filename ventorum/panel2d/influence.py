# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Closed-form influences of two-dimensional panels.

Stream-function and velocity influences of linear-strength vortex panels
and constant-strength source panels, in the local frame of a panel: xi
along the panel from its start point, eta along the left normal (for a body
in Selig order, which is counterclockwise, the left normal points into the
body). The derivations are in ``docs/theory/panel2d.md``.

Conventions: a vortex sheet of strength gamma has the stream function
psi = (1/(4 pi)) int gamma(t) ln(r^2) dt (positive gamma turns clockwise);
a source sheet of strength sigma has psi = (1/(2 pi)) int sigma phi(t) dt,
with phi(t) the polar angle of the field point seen from the source point.
The source stream function is multivalued; each function below states the
branch cut that it uses.

References
----------
J. Katz and A. Plotkin, Low-Speed Aerodynamics, 2nd ed., Cambridge
University Press, 2001, chapters 10 and 11 (panel singularity elements).
M. Drela, XFOIL: An analysis and design system for low Reynolds number
airfoils, Lecture Notes in Engineering 54, Springer, 1989, pp. 1-12
(stream-function formulation with vortex and source panels).
"""

from __future__ import annotations

import math
import sys

import numpy as np

__all__ = [
    "linear_vortex_stream_influence",
    "linear_vortex_stream_matrix",
    "source_panel_stream_influence",
    "wake_source_stream_influence",
    "image_source_stream_influence",
    "linear_vortex_velocity_influence",
    "linear_vortex_velocity_matrix",
    "source_panel_velocity_influence",
    "compute_panel_local_coordinates_numpy",
    "compute_panel_local_coordinates_torch",
]

_TWO_PI = 2.0 * math.pi


def _is_tensor(x) -> bool:
    """Return True when ``x`` is a torch tensor.

    No tensor can exist before torch is imported, so the check does not
    import torch. The numpy paths work without torch installed.
    """
    torch = sys.modules.get("torch")
    return torch is not None and isinstance(x, torch.Tensor)


def _xp_of(*args):
    """Return torch when any argument is a tensor, else numpy."""
    for a in args:
        if _is_tensor(a):
            return sys.modules["torch"]
    return np


def _as(xp, x, like=None):
    """Return ``x`` as a floating-point array of the ``xp`` module."""
    if xp is np:
        return np.asarray(x, dtype=np.float64)
    if _is_tensor(x):
        return x
    if like is not None:
        return xp.as_tensor(x, dtype=like.dtype, device=like.device)
    return xp.as_tensor(x, dtype=xp.float64)


def _scalar_out(out, *inputs):
    """Return floats when every input is a scalar."""
    if all(np.ndim(a) == 0 and not _is_tensor(a) for a in inputs):
        if isinstance(out, tuple):
            return tuple(float(o) for o in out)
        return float(out)
    return out


def _tiny(xp, a):
    """Return a tiny positive number of the precision of ``a``."""
    if xp is np:
        return 1e-300
    return xp.finfo(a.dtype).tiny


def _clean_eta(xp, eta, length):
    """Return eta with round-off values set to +0 (the inner side of a body panel)."""
    return xp.where(abs(eta) < 1e-12 * length, 0.0 * eta + 0.0, eta)


def _tenuon_2d_ready(field, p_start, p_end) -> bool:
    """Return True when the CUDA Tenuon 2D segment kernels serve these tensors.

    The path needs three CUDA torch tensors of one dtype (float32 or float64)
    and a manual Tenuon selection of the GPU kernel backend (see
    :func:`ventorum.gpu.tenuon_support.tenuon_manual_selected`). A tuned
    Tenuon choice does not switch this family. Without Tenuon, or without a
    manual selection, the check returns False and Tenuon is not imported.
    """
    torch = sys.modules.get("torch")
    if torch is None:
        return False
    dtype = None
    for tensor in (field, p_start, p_end):
        if not _is_tensor(tensor) or tensor.device.type != "cuda":
            return False
        if tensor.dtype not in (torch.float32, torch.float64):
            return False
        if dtype is None:
            dtype = tensor.dtype
        elif tensor.dtype != dtype:
            return False
    from ventorum.gpu import tenuon_support

    return tenuon_support.tenuon_manual_selected()


def _tenuon_segment_call(kind: str, field, p_start, p_end, mirror_y_sign: float):
    """Call a Tenuon 2D segment operator on batched CUDA tensors (one call per leading case).

    Parameters
    ----------
    kind : str
        ``"stream"`` or ``"velocity"``.
    field : torch.Tensor
        Field points, shape (..., Nc, 2) [m].
    p_start, p_end : torch.Tensor
        Panel end points, shape (..., Np, 2) [m].
    mirror_y_sign : float
        Multiplier of the reflected image segment about y = 0 [-]; 0 disables it.

    Returns
    -------
    tuple of torch.Tensor
        ``(psi_1, psi_2)`` of shape (..., Nc, Np) [m] for ``"stream"``, or
        ``(g_1, g_2)`` of shape (..., Nc, 2, Np) [-] for ``"velocity"``.
    """
    from tenuon import ops

    torch = sys.modules["torch"]
    lead = torch.broadcast_shapes(field.shape[:-2], p_start.shape[:-2], p_end.shape[:-2])
    n_c, n_p = int(field.shape[-2]), int(p_start.shape[-2])
    targets = field.expand(*lead, n_c, 2).reshape(-1, n_c, 2)
    starts = p_start.expand(*lead, n_p, 2).reshape(-1, n_p, 2)
    ends = p_end.expand(*lead, n_p, 2).reshape(-1, n_p, 2)
    stream = torch.cuda.current_stream(field.device)
    mirror = float(mirror_y_sign)
    first, second = [], []
    for k in range(int(targets.shape[0])):
        tg = targets[k].contiguous()
        a = starts[k].contiguous()
        b = ends[k].contiguous()
        if kind == "stream":
            o1, o2 = ops.laplace_2d_segment_stream_linear(
                tg, a, b, mirror_y_sign=mirror, clean_eta_tol=1e-12, stream=stream)
        else:
            o1, o2 = ops.laplace_2d_segment_velocity_linear(
                tg, a, b, mirror_y_sign=mirror, stream=stream)
        first.append(o1)
        second.append(o2)
    if first:
        from ventorum.panel2d import kernels_tenuon as _ktn

        _ktn._note_tenuon_run()
    out1 = torch.stack(first, 0).reshape(*lead, *first[0].shape)
    out2 = torch.stack(second, 0).reshape(*lead, *second[0].shape)
    return out1, out2


def _mirror_y(points):
    """Return a copy of the 2D points [m] reflected about y = 0."""
    out = points * 1.0
    out[..., 1] = -out[..., 1]
    return out


def _global_velocity_matrix(xp, xi, eta, length, p_start, p_end):
    """Return the global velocity tensors ``(g_1, g_2)`` from the local influences."""
    u1, v1, u2, v2 = linear_vortex_velocity_influence(xi, eta, length)
    d = p_end - p_start
    ln = xp.hypot(d[..., 0], d[..., 1])
    tx = (d[..., 0] / ln)[..., None, :]
    ty = (d[..., 1] / ln)[..., None, :]
    if xp is np:
        g1 = np.stack([u1 * tx - v1 * ty, u1 * ty + v1 * tx], axis=-2)
        g2 = np.stack([u2 * tx - v2 * ty, u2 * ty + v2 * tx], axis=-2)
    else:
        g1 = xp.stack([u1 * tx - v1 * ty, u1 * ty + v1 * tx], dim=-2)
        g2 = xp.stack([u2 * tx - v2 * ty, u2 * ty + v2 * tx], dim=-2)
    return g1, g2


def _f0(xp, t, eta):
    """Return the antiderivative of ln(t^2 + eta^2) with respect to t."""
    tiny = _tiny(xp, t)
    d2 = t * t + eta * eta
    safe = xp.where(d2 > tiny, d2, tiny + 0.0 * d2)
    small = abs(eta) < tiny
    seta = xp.where(small, 1.0 + 0.0 * eta, eta)
    return t * xp.log(safe) - 2.0 * t + xp.where(small, 0.0 * eta, 2.0 * eta * xp.arctan(t / seta))


def _f1(xp, t, eta):
    """Return the antiderivative of t ln(t^2 + eta^2) with respect to t."""
    tiny = _tiny(xp, t)
    d2 = t * t + eta * eta
    safe = xp.where(d2 > tiny, d2, tiny + 0.0 * d2)
    return 0.5 * d2 * (xp.log(safe) - 1.0)


def _far_terms(xp, x, e, L):
    """Return (P0, P1, I0, Lam) of a panel in the form that is stable far from it.

    With xc = xi - L/2 (field point relative to the panel middle),
    a = xi, b = xi - L, ra^2 = a^2 + eta^2, rb^2 = b^2 + eta^2::

        Lam = ln(ra^2 / rb^2) = log1p(2 xc L / rb^2)
        I0  = int_0^L eta / r^2 dt = atan2(eta L, eta^2 + a b)
        P0  = int_0^L ln r^2 dt = L ln(ra rb) + xc Lam - 2 L + 2 eta I0
        P1  = int_0^L (t - L/2) ln r^2 dt = (Lam/2) (xc^2 - L^2/4 - eta^2) - xc L + 2 xc eta I0

    The terms of P0 do not cancel for distant points, so the form keeps the
    relative precision of float32 arithmetic.
    """
    tiny = _tiny(xp, x)
    xc, rb2, i0, lam = _far_angle_terms(xp, x, e, L)
    ra2 = x * x + e * e
    ra2 = xp.where(ra2 > tiny, ra2, tiny + 0.0 * ra2)
    p0 = 0.5 * L * (xp.log(ra2) + xp.log(rb2)) + xc * lam - 2.0 * L + 2.0 * e * i0
    p1 = 0.5 * lam * (xc * xc - 0.25 * L * L - e * e) - xc * L + 2.0 * xc * e * i0
    return p0, p1, i0, lam


def _far_angle_terms(xp, x, e, L):
    """Return (xc, rb^2, I0, Lam) of :func:`_far_terms` without P0 and P1.

    The source integral needs only I0 and Lam, so it does not compute the
    two logarithms of P0. The expressions are those of
    :func:`_far_terms`; rb^2 is limited below by the tiny number.
    """
    tiny = _tiny(xp, x)
    xc = x - 0.5 * L
    b = x - L
    rb2 = b * b + e * e
    rb2 = xp.where(rb2 > tiny, rb2, tiny + 0.0 * rb2)
    arg = 2.0 * xc * L / rb2
    lam = xp.log1p(xp.where(arg > -1.0, arg, 0.0 * arg))
    i0 = xp.arctan2(e * L, e * e + x * b)
    return xc, rb2, i0, lam


def _far(x, e, L):
    """Return a mask of field points farther than two panel lengths from the panel middle."""
    xc = x - 0.5 * L
    return xc * xc + e * e > 4.0 * L * L


def _masked_form(xp, *args) -> bool:
    """Return True when the numpy path that evaluates each form only on its points applies.

    The masked path is for numpy arrays. Scalars and torch tensors keep
    the evaluation of both forms on all points.
    """
    return xp is np and any(np.ndim(a) > 0 for a in args)


def _split_far(x, e, L):
    """Return x, eta and L broadcast to one shape [m], and the mask of the far points (numpy)."""
    shape = np.broadcast_shapes(np.shape(x), np.shape(e), np.shape(L))
    x, e, L = (np.broadcast_to(a, shape) for a in (x, e, L))
    return x, e, L, _far(x, e, L)


def _linear_vortex_stream_masked(x, e, L):
    """Return (psi_1, psi_2) of :func:`linear_vortex_stream_influence` for numpy arrays [m].

    Each point gets only the form that applies to it: the far form of
    :func:`_far_terms` farther than two panel lengths from the panel
    middle, else the antiderivatives at the panel ends. The expressions
    are those of the evaluation of both forms on all points, so the
    values are the same bit for bit; only the unused form is not computed.
    """
    k = 1.0 / (4.0 * math.pi)
    x, e, L, far = _split_far(x, e, L)
    dtype = np.result_type(x, e, L)
    psi1 = np.empty(far.shape, dtype=dtype)
    psi2 = np.empty(far.shape, dtype=dtype)
    xf, ef, Lf = x[far], e[far], L[far]
    p0, p1, _, _ = _far_terms(np, xf, ef, Lf)
    psi1[far] = k * (0.5 * p0 - p1 / Lf)
    psi2[far] = k * (0.5 * p0 + p1 / Lf)
    near = ~far
    xn, en, Ln = x[near], e[near], L[near]
    i0 = _f0(np, xn, en) - _f0(np, xn - Ln, en)
    df1 = _f1(np, xn, en) - _f1(np, xn - Ln, en)
    psi1[near] = k * ((1.0 - xn / Ln) * i0 + df1 / Ln)
    psi2[near] = k * ((xn / Ln) * i0 - df1 / Ln)
    return psi1, psi2


def linear_vortex_stream_influence(xi, eta, length):
    """Return the stream-function influence of a linear-strength vortex panel.

    The vortex strength varies linearly from gamma_1 at xi = 0 to gamma_2 at
    xi = length: gamma(t) = gamma_1 (1 - t/L) + gamma_2 t/L. Near the panel
    the antiderivatives at the panel ends are used; farther than two panel
    lengths from the panel middle the equivalent form of :func:`_far_terms`
    is used, which avoids the cancellation of the end terms (both forms are
    exact).

    Parameters
    ----------
    xi, eta : float or array
        Local coordinates of the field point [m].
    length : float or array
        Panel length [m].

    Returns
    -------
    tuple
        ``(psi_1, psi_2)``: stream function [m] per unit gamma_1 and
        gamma_2 (gamma over the reference speed).
    """
    xp = _xp_of(xi, eta, length)
    x = _as(xp, xi)
    e = _as(xp, eta, x if xp is not np else None)
    L = _as(xp, length, x if xp is not np else None)
    if _masked_form(xp, x, e, L):
        return _linear_vortex_stream_masked(x, e, L)
    k = 1.0 / (4.0 * math.pi)
    i0 = _f0(xp, x, e) - _f0(xp, x - L, e)
    df1 = _f1(xp, x, e) - _f1(xp, x - L, e)
    near1 = k * ((1.0 - x / L) * i0 + df1 / L)
    near2 = k * ((x / L) * i0 - df1 / L)
    p0, p1, _, _ = _far_terms(xp, x, e, L)
    far1 = k * (0.5 * p0 - p1 / L)
    far2 = k * (0.5 * p0 + p1 / L)
    far = _far(x, e, L)
    psi1 = xp.where(far, far1, near1)
    psi2 = xp.where(far, far2, near2)
    return _scalar_out((psi1, psi2), xi, eta, length)


def linear_vortex_stream_matrix(field, p_start, p_end, mirror_y_sign: float = 0.0):
    """Return the stream-function influence matrix of linear-strength vortex panels.

    Same results as :func:`linear_vortex_stream_influence` on the panel-local
    coordinates of the field points, with the round-off normal distance
    snapped to +0 as in the inviscid stream matrix. With CUDA torch tensors
    and the GPU kernel backend Tenuon, one Tenuon call per case runs the
    2D segment operator; otherwise the closed-form influences run.

    Parameters
    ----------
    field : array
        Field points, shape (..., Nc, 2) [m].
    p_start, p_end : array
        Panel start and end points, shape (..., Np, 2) [m].
    mirror_y_sign : float, optional
        Multiplier of the reflected image segments about y = 0 [-]. The
        inviscid ground-effect matrix uses -1; 0 (default) disables images.

    Returns
    -------
    tuple
        ``(psi_1, psi_2)``: stream-function influences [m] of shape
        (..., Nc, Np) per unit strength at the panel start and end nodes.
    """
    xp = _xp_of(field, p_start, p_end)
    if _tenuon_2d_ready(field, p_start, p_end):
        return _tenuon_segment_call("stream", field, p_start, p_end, mirror_y_sign)
    if xp is np:
        xi, eta, length, _ = compute_panel_local_coordinates_numpy(field, p_start, p_end)
    else:
        xi, eta, length, _ = compute_panel_local_coordinates_torch(field, p_start, p_end)
    eta = _clean_eta(xp, eta, length)
    psi1, psi2 = linear_vortex_stream_influence(xi, eta, length)
    if mirror_y_sign != 0.0:
        m_start, m_end = _mirror_y(p_start), _mirror_y(p_end)
        if xp is np:
            mxi, meta, mlen, _ = compute_panel_local_coordinates_numpy(field, m_start, m_end)
        else:
            mxi, meta, mlen, _ = compute_panel_local_coordinates_torch(field, m_start, m_end)
        b1, b2 = linear_vortex_stream_influence(mxi, meta, mlen)
        psi1 = psi1 + mirror_y_sign * b1
        psi2 = psi2 + mirror_y_sign * b2
    return psi1, psi2


def _source_standard(xp, x, e, L):
    """Return int_0^L atan2(eta, xi - t) dt on the branch (-pi, pi].

    Near the panel the antiderivative u atan2(eta, u) + (eta/2) ln(u^2 +
    eta^2) at the two ends is used; far from it the equivalent form
    L (phi_a + phi_b)/2 - xc I0 + eta Lam / 2 (see :func:`_far_terms`).
    For numpy arrays each point gets only the form that applies to it
    (:func:`_source_standard_masked`); the values are the same.
    """
    if _masked_form(xp, x, e, L):
        return _source_standard_masked(x, e, L)
    t1 = x
    t2 = x - L
    r1 = t1 * t1 + e * e
    r2 = t2 * t2 + e * e
    tiny = _tiny(xp, x)
    r1 = xp.where(r1 > tiny, r1, tiny + 0.0 * r1)
    r2 = xp.where(r2 > tiny, r2, tiny + 0.0 * r2)
    pa = xp.arctan2(e, t1)
    pb = xp.arctan2(e, t2)
    near = t1 * pa + 0.5 * e * xp.log(r1) - (t2 * pb + 0.5 * e * xp.log(r2))
    _, _, i0, lam = _far_terms(xp, x, e, L)
    far = 0.5 * L * (pa + pb) - (x - 0.5 * L) * i0 + 0.5 * e * lam
    return xp.where(_far(x, e, L), far, near)


def _source_standard_masked(x, e, L):
    """Return :func:`_source_standard` for numpy arrays [m].

    The far points use only I0 and Lam (:func:`_far_angle_terms`), the
    near points only the antiderivative at the panel ends. The expressions
    are those of :func:`_source_standard`, so the values are the same bit
    for bit.
    """
    x, e, L, far = _split_far(x, e, L)
    t2 = x - L
    pa = np.arctan2(e, x)
    pb = np.arctan2(e, t2)
    out = np.empty(far.shape, dtype=np.result_type(x, e, L))
    xf, ef, Lf = x[far], e[far], L[far]
    xc, _, i0, lam = _far_angle_terms(np, xf, ef, Lf)
    out[far] = 0.5 * Lf * (pa[far] + pb[far]) - xc * i0 + 0.5 * ef * lam
    near = ~far
    t1n, t2n, en = x[near], t2[near], e[near]
    r1 = t1n * t1n + en * en
    r2 = t2n * t2n + en * en
    tiny = _tiny(np, x)
    r1 = np.where(r1 > tiny, r1, tiny + 0.0 * r1)
    r2 = np.where(r2 > tiny, r2, tiny + 0.0 * r2)
    out[near] = t1n * pa[near] + 0.5 * en * np.log(r1) - (t2n * pb[near] + 0.5 * en * np.log(r2))
    return out


def source_panel_stream_influence(xi, eta, length, theta_panel=0.0):
    """Return the stream-function influence of a constant-strength body source panel.

    The polar angle phi of the field point seen from a source point has its
    branch cut along the local -eta direction (for a body panel in Selig
    order this is the outward normal), so phi lies in (-pi/2, 3pi/2]. A
    field point with eta = 0 (or a round-off value) is taken on the +eta
    side, which is the inner side of a body panel. With this branch the
    stream function is continuous over the body interior and over the whole
    plane except the strip {eta < 0, 0 < xi < L} on the outer side of the
    panel; a field point must not lie in that strip (this holds for the
    nodes of a single airfoil).

    Parameters
    ----------
    xi, eta : float or array
        Local coordinates of the field point [m].
    length : float or array
        Panel length [m].
    theta_panel : float or array, optional
        Panel angle to the global x axis [rad]. It adds the constant
        theta_panel L / (2 pi), which converts the local angle to the
        global angle. Default 0.

    Returns
    -------
    float or array
        Stream function [m] per unit source strength (over the reference
        speed).
    """
    xp = _xp_of(xi, eta, length, theta_panel)
    x = _as(xp, xi)
    L = _as(xp, length, x if xp is not np else None)
    e = _clean_eta(xp, _as(xp, eta, x if xp is not np else None), L)
    th = _as(xp, theta_panel, x if xp is not np else None)
    val = _source_standard(xp, x, e, L)
    xc = xp.where(x < 0.0, 0.0 * x, xp.where(x > L, L + 0.0 * x, x))
    corr = xp.where(e < 0.0, L - xc, 0.0 * x)
    out = val / _TWO_PI + corr + th * L / _TWO_PI
    return _scalar_out(out, xi, eta, length)


def wake_source_stream_influence(xi, eta, length):
    """Return the stream-function influence of a constant-strength wake source panel.

    The polar angle has its branch cut along the local +xi direction
    (downstream along a wake panel), so phi lies in [0, 2 pi). The stream
    function is then continuous everywhere upstream of the wake, also over
    the airfoil.

    Parameters
    ----------
    xi, eta : float or array
        Local coordinates of the field point [m].
    length : float or array
        Panel length [m].

    Returns
    -------
    float or array
        Stream function [m] per unit source strength.
    """
    xp = _xp_of(xi, eta, length)
    x = _as(xp, xi)
    L = _as(xp, length, x if xp is not np else None)
    e = _clean_eta(xp, _as(xp, eta, x if xp is not np else None), L)
    val = _source_standard(xp, x, e, L)
    out = val / _TWO_PI + xp.where(e < 0.0, L + 0.0 * x, 0.0 * x)
    return _scalar_out(out, xi, eta, length)


def image_source_stream_influence(field, p_start, p_end):
    """Return the stream-function influence of source panels below the ground.

    For a field point above the ground (y > 0) and a source panel below it
    (y < 0), the global polar angle lies in (0, pi) for every source point;
    this branch (cut along -y) is used. Images of ground-effect bodies and
    wakes are such panels.

    Parameters
    ----------
    field : array
        Field points, shape (..., Nc, 2) [m].
    p_start, p_end : array
        Panel end points, shape (..., Np, 2) [m].

    Returns
    -------
    array
        Stream function [m] per unit source strength, shape (..., Nc, Np).
    """
    xp = _xp_of(field, p_start, p_end)
    if xp is np:
        xi, eta, L, th = compute_panel_local_coordinates_numpy(field, p_start, p_end)
    else:
        xi, eta, L, th = compute_panel_local_coordinates_torch(field, p_start, p_end)
    val = _source_standard(xp, xi, eta, L)
    dx = field[..., :, None, 0] - p_start[..., None, :, 0]
    dy = field[..., :, None, 1] - p_start[..., None, :, 1]
    phi_g = xp.arctan2(dy, dx)
    phi_l = xp.arctan2(eta, xi)
    k = xp.round((phi_g - phi_l - th) / _TWO_PI)
    return (val + (th + _TWO_PI * k) * L) / _TWO_PI


def linear_vortex_velocity_influence(xi, eta, length):
    """Return the velocity influence of a linear-strength vortex panel.

    Components in the local frame (along xi and eta) per unit nodal
    strength gamma_1 (at xi = 0) and gamma_2 (at xi = L)::

        u = (1/(2 pi)) int gamma(t) eta / r^2 dt
        v = -(1/(2 pi)) int gamma(t) (xi - t) / r^2 dt

    Parameters
    ----------
    xi, eta : float or array
        Local coordinates of the field point [m] (off the panel).
    length : float or array
        Panel length [m].

    Returns
    -------
    tuple
        ``(u1, v1, u2, v2)`` [-] per unit gamma_1 and gamma_2.
    """
    xp = _xp_of(xi, eta, length)
    x = _as(xp, xi)
    e = _as(xp, eta, x if xp is not np else None)
    L = _as(xp, length, x if xp is not np else None)
    t2 = x - L
    r1 = x * x + e * e
    r2 = t2 * t2 + e * e
    i0 = xp.arctan2(e, t2) - xp.arctan2(e, x)
    j0 = 0.5 * xp.log(r1 / r2)
    i1 = x * i0 - e * j0
    j1 = x * j0 - L + e * i0
    k = 1.0 / _TWO_PI
    u1 = k * (i0 - i1 / L)
    u2 = k * (i1 / L)
    v1 = -k * (j0 - j1 / L)
    v2 = -k * (j1 / L)
    return _scalar_out((u1, v1, u2, v2), xi, eta, length)


def linear_vortex_velocity_matrix(field, p_start, p_end, mirror_y_sign: float = 0.0):
    """Return the global velocity influence tensors of linear-strength vortex panels.

    Same results as :func:`linear_vortex_velocity_influence` on the
    panel-local coordinates of the field points, with the local components
    turned into the global axes. With CUDA torch tensors and the GPU kernel
    backend Tenuon, one Tenuon call per case runs the 2D segment operator;
    otherwise the closed-form influences run. The Tenuon velocity operator
    has no round-off normal-distance snap: a field point on a panel line with
    a round-off normal distance can take either side of the velocity jump.
    Off the panels the two paths agree to round-off.

    Parameters
    ----------
    field : array
        Field points, shape (..., Nc, 2) [m].
    p_start, p_end : array
        Panel start and end points, shape (..., Np, 2) [m].
    mirror_y_sign : float, optional
        Multiplier of the reflected image segments about y = 0 [-]; 0
        (default) disables images.

    Returns
    -------
    tuple
        ``(g_1, g_2)``: velocity influences per unit strength at the panel
        start and end nodes [-] of shape (..., Nc, 2, Np) in global axes.
    """
    xp = _xp_of(field, p_start, p_end)
    if _tenuon_2d_ready(field, p_start, p_end):
        return _tenuon_segment_call("velocity", field, p_start, p_end, mirror_y_sign)
    if xp is np:
        xi, eta, length, _ = compute_panel_local_coordinates_numpy(field, p_start, p_end)
    else:
        xi, eta, length, _ = compute_panel_local_coordinates_torch(field, p_start, p_end)
    g1, g2 = _global_velocity_matrix(xp, xi, eta, length, p_start, p_end)
    if mirror_y_sign != 0.0:
        m_start, m_end = _mirror_y(p_start), _mirror_y(p_end)
        if xp is np:
            mxi, meta, mlen, _ = compute_panel_local_coordinates_numpy(field, m_start, m_end)
        else:
            mxi, meta, mlen, _ = compute_panel_local_coordinates_torch(field, m_start, m_end)
        h1, h2 = _global_velocity_matrix(xp, mxi, meta, mlen, m_start, m_end)
        g1 = g1 + mirror_y_sign * h1
        g2 = g2 + mirror_y_sign * h2
    return g1, g2


def source_panel_velocity_influence(xi, eta, length):
    """Return the velocity influence of a constant-strength source panel.

    Components in the local frame per unit source strength::

        u = (1/(4 pi)) ln(r1^2 / r2^2),   v = (1/(2 pi)) (atan2(eta, xi - L) - atan2(eta, xi))

    with r1 and r2 the distances to the panel ends. On the panel itself
    (eta = 0, 0 < xi < L) the normal component is the value on the +eta
    side.

    Parameters
    ----------
    xi, eta : float or array
        Local coordinates of the field point [m] (not at a panel end).
    length : float or array
        Panel length [m].

    Returns
    -------
    tuple
        ``(u, v)`` [-] per unit source strength.
    """
    xp = _xp_of(xi, eta, length)
    x = _as(xp, xi)
    L = _as(xp, length, x if xp is not np else None)
    e = _clean_eta(xp, _as(xp, eta, x if xp is not np else None), L)
    t2 = x - L
    r1 = x * x + e * e
    r2 = t2 * t2 + e * e
    u = xp.log(r1 / r2) / (4.0 * math.pi)
    v = (xp.arctan2(e, t2) - xp.arctan2(e, x)) / _TWO_PI
    return _scalar_out((u, v), xi, eta, length)


def compute_panel_local_coordinates_numpy(colloc, p_start, p_end):
    """Transform field points into the local frames of panels (numpy).

    Parameters
    ----------
    colloc : np.ndarray
        Field points, shape (Nc, 2) or (..., Nc, 2) [m].
    p_start, p_end : np.ndarray
        Panel start and end points, shape (Np, 2) or (..., Np, 2) [m].

    Returns
    -------
    tuple
        ``(xi, eta, length, theta_panel)``: xi and eta of shape (..., Nc,
        Np) [m], length and theta_panel of shape (..., 1, Np) [m], [rad].
    """
    dx = p_end[..., :, 0] - p_start[..., :, 0]
    dy = p_end[..., :, 1] - p_start[..., :, 1]
    length = np.hypot(dx, dy)
    tx = dx / length
    ty = dy / length
    theta_panel = np.arctan2(dy, dx)
    rx = colloc[..., :, None, 0] - p_start[..., None, :, 0]
    ry = colloc[..., :, None, 1] - p_start[..., None, :, 1]
    xi = rx * tx[..., None, :] + ry * ty[..., None, :]
    eta = -rx * ty[..., None, :] + ry * tx[..., None, :]
    return xi, eta, length[..., None, :], theta_panel[..., None, :]


def compute_panel_local_coordinates_torch(colloc, p_start, p_end):
    """Transform field points into the local frames of panels (torch).

    Parameters
    ----------
    colloc : torch.Tensor
        Field points, shape (..., Nc, 2) [m].
    p_start, p_end : torch.Tensor
        Panel start and end points, shape (..., Np, 2) [m].

    Returns
    -------
    tuple
        ``(xi, eta, length, theta_panel)``: xi and eta of shape (..., Nc,
        Np) [m], length and theta_panel of shape (..., 1, Np) [m], [rad].
    """
    import torch

    dx = p_end[..., :, 0] - p_start[..., :, 0]
    dy = p_end[..., :, 1] - p_start[..., :, 1]
    length = torch.hypot(dx, dy)
    tx = dx / length
    ty = dy / length
    theta_panel = torch.atan2(dy, dx)
    rx = colloc[..., :, None, 0] - p_start[..., None, :, 0]
    ry = colloc[..., :, None, 1] - p_start[..., None, :, 1]
    xi = rx * tx[..., None, :] + ry * ty[..., None, :]
    eta = -rx * ty[..., None, :] + ry * tx[..., None, :]
    return xi, eta, length[..., None, :], theta_panel[..., None, :]
