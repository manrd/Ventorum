# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tenuon CUDA versions of the lattice VJP kernels (adjoint gradients).

The functions have the interface of :mod:`ventorum.gpu.vjp_kernels` and call
the public Tenuon operators ``biot_savart_open_polyline_masked_forward``,
``biot_savart_open_polyline_vjp``, ``biot_savart_2d_proj`` and
``biot_savart_2d_proj_vjp``. Tenuon runs float64 only here (the float32
lattice kernels of Tenuon round the coordinates to float32). Lattices with
leg nodes or leg chains use the fallback kernels (Warp if it can run, else
PyTorch), because Tenuon folds the gradient of a straight leg node into the
path end and its plain operators have no per-segment core of a chain.
"""

from __future__ import annotations

import torch

_F64 = torch.float64


def _fallback():
    """Return the fallback VJP kernel module: Warp if it can run, else the PyTorch kernels."""
    from ventorum import gpu

    if gpu.warp_available():
        from ventorum.gpu import vjp_kernels as mod

        return mod
    from ventorum.gpu import vjp_kernels_torch as mod

    return mod


def _stream(device):
    return torch.cuda.current_stream(device)


def _i32(x):
    """Return a contiguous int32 tensor of *x* on its device (or None)."""
    if x is None:
        return None
    if not isinstance(x, torch.Tensor):
        x = torch.as_tensor(x)
    if x.dtype != torch.int32:
        x = x.to(torch.int32)
    return x.contiguous()


def _f64(x):
    """Return a contiguous float64 tensor of *x* on its device (or None)."""
    if x is None:
        return None
    return x.to(_F64).contiguous()


def _plain_or_fallback(tensors, topo) -> bool:
    """Return True when the fallback module must run the call."""
    if getattr(topo, "kink", None) is not None or getattr(topo, "leg_next", None) is not None:
        return True
    for t in tensors:
        if t is not None and isinstance(t, torch.Tensor) and t.dtype != _F64:
            return True
    return False


def _topo_kwargs(topo, n_cols=None):
    return {
        "target_rc2": None,
        "src_group": _i32(topo.src_group),
        "target_group": _i32(topo.tg_group),
        "target_id": _i32(topo.own),
        "src_id": _i32(topo.src_panel),
        "target_edge": _i32(topo.edge),
        "edge_a": _i32(topo.src_edge_a),
        "edge_b": _i32(topo.src_edge_b),
        "weight": None,
        "col_index": _i32(topo.col),
    }


def horseshoe_forward(mode, P, X, a, b, a_te, b_te, d, rc2_src, tg_rc2, s, topo,
                      a_k=None, b_k=None, a_e=None, b_e=None):
    """Return the system rows (mode 0, ``(m, n_u)``) or the induced velocity (mode 1, ``(m, 3)``)."""
    if _plain_or_fallback((P, X, a, b, a_te, b_te, d, rc2_src, s), topo):
        return _fallback().horseshoe_forward(mode, P, X, a, b, a_te, b_te, d, rc2_src, tg_rc2, s, topo,
                                             a_k, b_k, a_e, b_e)
    from tenuon import ops

    dev = P.device
    kwargs = _topo_kwargs(topo)
    kwargs["weight"] = _f64(s)
    kwargs["target_rc2"] = _f64(tg_rc2) if (topo.use_tg and tg_rc2 is not None) else None
    kwargs["use_cross_group"] = bool(topo.use_tg and tg_rc2 is not None)
    if mode == 0:
        out = ops.biot_savart_open_polyline_masked_forward(
            P.contiguous(), a.contiguous(), b.contiguous(), a_te.contiguous(), b_te.contiguous(),
            d.contiguous(), _f64(rc2_src), target_vec=X.contiguous(), n_cols=int(topo.n_u),
            matrix_mode=True, stream=_stream(dev), **kwargs)
        return out.to(P.dtype)
    out = ops.biot_savart_open_polyline_masked_forward(
        P.contiguous(), a.contiguous(), b.contiguous(), a_te.contiguous(), b_te.contiguous(),
        d.contiguous(), _f64(rc2_src), target_vec=None, matrix_mode=False, stream=_stream(dev), **kwargs)
    return out.to(P.dtype)


def horseshoe_vjp(P, X, a, b, a_te, b_te, d, rc2_src, tg_rc2, s, W, topo,
                  a_k=None, b_k=None, a_e=None, b_e=None):
    """Return the VJP ``(gP, gX, g_tg_rc2, ga, gb, ga_te, gb_te, gd, g_rc2_src, gs)``."""
    tensors = [P, X, a, b, a_te, b_te, d, rc2_src, tg_rc2, s, W]
    if _plain_or_fallback(tensors, topo):
        return _fallback().horseshoe_vjp(P, X, a, b, a_te, b_te, d, rc2_src, tg_rc2, s, W, topo,
                                         a_k, b_k, a_e, b_e)
    from tenuon import ops

    dev = P.device
    use_tg = bool(topo.use_tg and tg_rc2 is not None)
    kwargs = _topo_kwargs(topo)
    kwargs["weight"] = _f64(s)
    kwargs["target_rc2"] = _f64(tg_rc2) if use_tg else None
    kwargs["use_cross_group"] = use_tg
    if W is not None:
        kwargs["adj_matrix"] = _f64(W)
    else:
        kwargs["adj_matrix"] = None
    out = ops.biot_savart_open_polyline_vjp(
        P.contiguous(), None if X is None else X.contiguous(), a.contiguous(), b.contiguous(),
        a_te.contiguous(), b_te.contiguous(), d.contiguous(), _f64(rc2_src), stream=_stream(dev),
        **kwargs)
    res = tuple(t.to(P.dtype) if t is not None else None for t in out[:10])
    if use_tg and res[2] is None:
        res = res[:2] + (torch.zeros_like(tg_rc2),) + res[3:]
    return res


def _axis(d) -> tuple[float, float, float]:
    """Return *d* (a 3-vector tensor or sequence) as a tuple of three floats."""
    if isinstance(d, torch.Tensor):
        vals = d.detach().reshape(-1).to("cpu").tolist()
    else:
        vals = [float(x) for x in d.reshape(-1)]
    return float(vals[0]), float(vals[1]), float(vals[2])


def trefftz_forward(q, qn, p, gamma, d, rc2, tg_rc2, groups):
    """Return the Trefftz normal wash ``(m,)``."""
    if any(t is not None and isinstance(t, torch.Tensor) and t.dtype != _F64 for t in (q, qn, p, gamma, d)):
        return _fallback().trefftz_forward(q, qn, p, gamma, d, rc2, tg_rc2, groups)
    from tenuon import ops

    sg, tg, use_tg = groups
    dev = q.device
    out = ops.biot_savart_2d_proj(
        q.contiguous(), qn.contiguous(), p.contiguous(), _f64(gamma), _axis(d), rc2=_f64(rc2),
        src_group=_i32(sg), target_group=_i32(tg), target_rc2=_f64(tg_rc2), use_cross_group=bool(use_tg),
        stream=_stream(dev))
    return out.to(q.dtype)


def trefftz_vjp(q, qn, p, gamma, d, rc2, tg_rc2, groups, gw):
    """Return the VJP ``(gq, gqn, g_tg_rc2, gp, ggamma, g_rc2, gd)``."""
    if any(t is not None and isinstance(t, torch.Tensor) and t.dtype != _F64 for t in (q, qn, p, gamma, d)):
        return _fallback().trefftz_vjp(q, qn, p, gamma, d, rc2, tg_rc2, groups, gw)
    from tenuon import ops

    sg, tg, use_tg = groups
    dev = q.device
    out = ops.biot_savart_2d_proj_vjp(
        q.contiguous(), qn.contiguous(), p.contiguous(), _f64(gamma), _axis(d), _f64(gw),
        rc2=_f64(rc2), src_group=_i32(sg), target_group=_i32(tg), target_rc2=_f64(tg_rc2),
        use_cross_group=bool(use_tg), stream=_stream(dev))
    res = [t.to(q.dtype) for t in out]
    gd = res[6]
    if gd.shape != d.shape:
        res[6] = gd.reshape(d.shape)
    return tuple(res)
