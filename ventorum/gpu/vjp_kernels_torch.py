# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Vector-Jacobian products of the bent-horseshoe kernel on any PyTorch GPU (CUDA or ROCm).

This module is the PyTorch counterpart of :mod:`ventorum.gpu.vjp_kernels`
(NVIDIA Warp). It has the same four host functions, with the same
arguments and the same outputs: :func:`horseshoe_forward`,
:func:`horseshoe_vjp`, :func:`trefftz_forward` and :func:`trefftz_vjp`.
The quantities are those of the numpy reference
:mod:`ventorum.aero.vortex_vjp` (same kernel, same stable forms, same
topology masks).

Method
------
The functions evaluate the kernel for blocks of targets, all sources at a
time, with vectorised tensor operations. For a VJP, the product of the
adjoint and the outputs of a block is a scalar ``L``; the reverse mode of
PyTorch (autograd) gives the derivatives of ``L`` with respect to all
inputs, and the block derivatives are added. Each block is computed again
for its derivatives (no graph of all pairs is kept), so the memory is that
of one block (Griewank, A. and Walther, A., "Evaluating Derivatives", 2nd
ed., SIAM, 2008, chapter 12, checkpointing).

Precision
---------
Each pair is computed in the type of the inputs (float32 or float64), as
in the Warp kernels. The sums over the targets (the source derivatives)
and over the sources (the target derivatives, the outputs) are made in
float64: the inputs enter a block as float64 tensors that are broadcast
over the pairs and then rounded to the type, so the reverse mode adds the
pair derivatives in float64.

Leg chains (``leg_next``): a source adds the own leg segments of the
sources after it on its chain (a suffix sum over the sources of the
chain). The adjoint weight of the own legs then follows from the reverse
mode.
"""

from __future__ import annotations

import math

import torch

from ventorum.aero.vortex_vjp import FLOORS

_INV_4PI = 1.0 / (4.0 * math.pi)
_INV_2PI = 1.0 / (2.0 * math.pi)
_F64 = torch.float64

# Bytes of one target-source pair of a block (an upper estimate of the
# forward values that the reverse mode keeps, about 50 values per segment
# and up to seven segments).
PAIR_BYTES = 4096
MIN_PAIRS = 1 << 12
MAX_PAIRS = 1 << 21
MEMORY_FRACTION = 0.25


def pair_budget(device: torch.device) -> int:
    """Return the largest number of target-source pairs of one block (from the free device memory)."""
    try:
        free, _ = torch.cuda.mem_get_info(device)
    except (RuntimeError, AssertionError, ValueError):  # no device information (a CPU tensor)
        return MIN_PAIRS * 16
    return int(min(MAX_PAIRS, max(MIN_PAIRS, MEMORY_FRACTION * free / PAIR_BYTES)))


def _blocks(m: int, n: int, device: torch.device):
    """Yield (i0, i1): the target blocks of a launch over m targets and n sources."""
    step = max(1, min(m, pair_budget(device) // max(1, n)))
    for i0 in range(0, m, step):
        yield i0, min(m, i0 + step)


def _dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * b).sum(-1)


def _cross(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    return torch.stack((a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0), dim=-1)


def _safe(ok: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Return x where ok, else 1 (a denominator without a zero, and without a derivative where not ok)."""
    return torch.where(ok, x, torch.ones_like(x))


def _seg(p, A, B, rc2, floor):
    # Velocity of a unit finite segment A -> B at p: the formula of seg_v of
    # ventorum.gpu.vjp_kernels (same branches, same stable forms).
    r1 = p - A
    r2 = p - B
    r0 = B - A
    c = _cross(r1, r2)
    cr2 = _dot(c, c)
    d1 = _dot(r1, r1) + floor
    d2 = _dot(r2, r2) + floor
    n1 = torch.sqrt(d1)
    n2 = torch.sqrt(d2)
    dot12 = _dot(r1, r2)
    n12 = n1 * n2
    e = n12 + dot12
    before = _dot(r0, r1) < 0.0
    outside = before | (_dot(r0, r2) > 0.0)
    D2 = torch.where(before, d1, d2)
    ok_o = outside & (e > floor)
    k_o = _INV_4PI * (n1 + n2) / _safe(ok_o, n12 * e) * (D2 / (D2 + rc2))
    pos = dot12 > 0.0
    ok_s = (~outside) & pos & (e > 0.0)
    proj = torch.where(pos, cr2 * (n1 + n2) / _safe(ok_s, n12 * e), _dot(r0, r1 / n1[..., None] - r2 / n2[..., None]))
    den = cr2 + rc2 * _dot(r0, r0)
    ok_i = (~outside) & (den > floor)
    k_i = _INV_4PI * proj / _safe(ok_i, den)
    zero = torch.zeros_like(k_o)
    k = torch.where(outside, torch.where(ok_o, k_o, zero), torch.where(ok_i, k_i, zero))
    return c * k[..., None]


def _ray(p, A, d, rc2, floor):
    # Velocity of a unit semi-infinite line from A along d at p (ray_v of ventorum.gpu.vjp_kernels).
    r = p - A
    c = _cross(d, r)
    D2 = _dot(r, r) + floor
    rn = torch.sqrt(D2)
    dr = _dot(d, r)
    behind = dr < 0.0
    e = rn * (rn - dr)
    ok_b = behind & (e > floor)
    k_b = _INV_4PI / _safe(ok_b, e) * (D2 / (D2 + rc2))
    den = _dot(c, c) + rc2
    ok_f = (~behind) & (den > floor)
    k_f = _INV_4PI * (1.0 + dr / rn) / _safe(ok_f, den)
    zero = torch.zeros_like(k_b)
    k = torch.where(behind, torch.where(ok_b, k_b, zero), torch.where(ok_f, k_f, zero))
    return c * k[..., None]


class _Topo:
    """The topology tensors of a call on the device (int64), read once from *topo*."""

    def __init__(self, topo, dev, a_te, a_k, a_e):
        n = int(a_te.shape[0])

        def t(x):
            return x.to(device=dev, dtype=torch.int64)

        self.sgrp, self.tgrp = t(topo.src_group), t(topo.tg_group)
        self.own, self.spanel, self.edge = t(topo.own), t(topo.src_panel), t(topo.edge)
        self.sea, self.seb, self.col = t(topo.src_edge_a), t(topo.src_edge_b), t(topo.col)
        self.kink = getattr(topo, "kink", None) is not None and a_k is not None
        if self.kink:
            self.kfl = t(topo.kink) != 0
            self.seka, self.sekb = t(topo.src_edge_ka), t(topo.src_edge_kb)
        else:
            self.kfl = torch.zeros(n, dtype=torch.bool, device=dev)
            self.seka, self.sekb = self.sea, self.seb
        self.chain = getattr(topo, "leg_next", None) is not None and a_e is not None
        if self.chain:
            nxt = t(topo.leg_next) != 0
            # Chain index of each source and the end of its chain.
            start = torch.ones(n, dtype=torch.bool, device=dev)
            start[1:] = ~nxt[:-1]
            self.nxt = nxt
            self.chain_id = torch.cumsum(start.to(torch.int64), 0) - 1
        self.n_u = int(topo.n_u)


def _segment_suffix(O: torch.Tensor, tp: _Topo) -> torch.Tensor:
    """Return tail[:, j] = sum of O[:, t] over the sources t after j on the chain of j (O: (mc, n, 3))."""
    # R[:, t] = sum_{u >= t} O[:, u] (float64); the sum over one chain is R[:, j + 1] - R[:, end + 1].
    R = torch.flip(torch.cumsum(torch.flip(O.to(_F64), dims=[1]), dim=1), dims=[1])
    R = torch.cat([R, torch.zeros_like(R[:, :1])], dim=1)
    n = O.shape[1]
    ids = tp.chain_id
    last = torch.zeros(int(ids.max().item()) + 1, dtype=torch.int64, device=O.device)
    last.scatter_reduce_(0, ids, torch.arange(n, device=O.device), reduce="amax")
    end = last[ids]
    j1 = torch.arange(n, device=O.device) + 1
    tail = R[:, j1] - R[:, end + 1]
    return torch.where(tp.nxt[None, :, None], tail, torch.zeros_like(tail)).to(O.dtype)


def _pair_velocity(Pb, a, b, ate, bte, d, rc2s, tgrc2, use_tg, ak, bk, ae, be, tp: _Topo, i0, i1, T, floor):
    """Return v (mc, n, 3) in T: the horseshoe velocity of each pair of the targets i0..i1 (with the chain tails).

    *Pb* (mc, 3) are the points of the targets i0..i1; *tgrc2* (m,) is of all targets.
    """
    mc = i1 - i0
    n = a.shape[0]

    def src(x):
        # Source tensor (n, 3) float64 -> (mc, n, 3) in T (the reverse mode adds over the targets in float64).
        return x[None].expand(mc, n, 3).to(T)

    p = Pb[:, None, :].expand(mc, n, 3).to(T)
    other = (tp.tgrp[i0:i1, None] != tp.sgrp[None, :]) if use_tg else None
    rc2 = rc2s[None, :].expand(mc, n)
    if use_tg:
        rc2 = rc2 + torch.where(other, tgrc2[i0:i1, None].expand(mc, n), torch.zeros_like(rc2))
    rc2 = rc2.to(T)
    A, B, AT, BT, D = src(a), src(b), src(ate), src(bte), src(d)
    AK, BK, AE, BE = src(ak), src(bk), src(ae), src(be)
    own_i = tp.own[i0:i1, None]
    edge_i = tp.edge[i0:i1, None]

    def masked(mask, v):
        return torch.where(mask[..., None], v, torch.zeros_like(v))

    bound = masked(own_i != tp.spanel[None, :], _seg(p, A, B, rc2, floor))
    vown = masked(edge_i != tp.sea[None, :], _seg(p, AK, A, rc2, floor))
    vown = vown + masked(edge_i != tp.seb[None, :], _seg(p, B, BK, rc2, floor))
    if tp.kink:
        kf = tp.kfl[None, :]
        vown = vown + masked(kf & (edge_i != tp.seka[None, :]), _seg(p, AE, AK, rc2, floor))
        vown = vown + masked(kf & (edge_i != tp.sekb[None, :]), _seg(p, BK, BE, rc2, floor))
    v = bound + vown + _ray(p, BT, D, rc2, floor) - _ray(p, AT, D, rc2, floor)
    if tp.chain:
        v = v + _segment_suffix(vown, tp)
    return v


def _prepare(P, a, b, a_te, b_te, d, rc2_src, tg_rc2, topo, a_k, b_k, a_e, b_e):
    """Return the float64 inputs, the topology and the leg-node and chain-end tensors."""
    dev = P.device
    tp = _Topo(topo, dev, a_te, a_k, a_e)
    ak = a_k if tp.kink else a_te
    bk = b_k if tp.kink else b_te
    ae = a_e if tp.chain else a_te
    be = b_e if tp.chain else b_te
    m = int(P.shape[0])
    use_tg = bool(topo.use_tg and tg_rc2 is not None)
    tg2 = tg_rc2 if tg_rc2 is not None else torch.zeros(m, dtype=P.dtype, device=dev)
    return tp, ak, bk, ae, be, use_tg, tg2


def _add_by_col(rows: torch.Tensor, col: torch.Tensor, n_u: int) -> torch.Tensor:
    """Return out (mc, n_u): out[:, u] = sum of rows[:, j] over the sources j of unknown u, in source order."""
    out = torch.zeros((rows.shape[0], n_u), dtype=rows.dtype, device=rows.device)
    n = col.shape[0]
    order = torch.argsort(col, stable=True)
    cs = col[order]
    first = torch.ones(n, dtype=torch.bool, device=col.device)
    first[1:] = cs[1:] != cs[:-1]
    start = torch.cummax(torch.where(first, torch.arange(n, device=col.device), torch.zeros_like(cs)), 0).values
    rank = torch.empty_like(cs)
    rank[order] = torch.arange(n, device=col.device) - start
    for r in range(int(rank.max().item()) + 1 if n else 0):
        js = torch.nonzero(rank == r).flatten()
        out[:, col[js]] += rows[:, js]
    return out


def horseshoe_forward(mode, P, X, a, b, a_te, b_te, d, rc2_src, tg_rc2, s, topo,
                      a_k=None, b_k=None, a_e=None, b_e=None):  # type: ignore[no-untyped-def]
    """Return the system rows (mode 0, (m, n_u)) or the induced velocity (mode 1, (m, 3)) on the GPU.

    The arguments are those of :func:`ventorum.gpu.vjp_kernels.horseshoe_forward`.
    """
    T = P.dtype
    floor = FLOORS["float64" if T == _F64 else "float32"]
    m = int(P.shape[0])
    tp, ak, bk, ae, be, use_tg, tg2 = _prepare(P, a, b, a_te, b_te, d, rc2_src, tg_rc2, topo, a_k, b_k, a_e, b_e)
    f = [x.detach().to(_F64) for x in (P, a, b, a_te, b_te, d, rc2_src, tg2, ak, bk, ae, be)]
    P64, a64, b64, ate64, bte64, d64, rc64, tg64, ak64, bk64, ae64, be64 = f
    s64 = s.detach().to(_F64)
    out = torch.zeros((m, tp.n_u) if mode == 0 else (m, 3), dtype=_F64, device=P.device)
    with torch.no_grad():
        for i0, i1 in _blocks(m, int(a.shape[0]), P.device):
            v = _pair_velocity(P64[i0:i1], a64, b64, ate64, bte64, d64, rc64, tg64, use_tg, ak64, bk64, ae64, be64, tp,
                               i0, i1, T, floor)
            if mode == 0:
                rows = _dot(v, X[i0:i1, None, :].to(T)).to(_F64) * s64[None, :]
                out[i0:i1] = _add_by_col(rows, tp.col, tp.n_u)
            else:
                out[i0:i1] = (v.to(_F64) * s64[None, :, None]).sum(dim=1)
    return out.to(T)


def horseshoe_vjp(P, X, a, b, a_te, b_te, d, rc2_src, tg_rc2, s, W, topo,
                  a_k=None, b_k=None, a_e=None, b_e=None):  # type: ignore[no-untyped-def]
    """Return the VJP (gP, gX, g_tg_rc2, ga, gb, ga_te, gb_te, gd, g_rc2_src, gs) on the GPU.

    With leg nodes (*a_k*, *b_k*) the tuple has two more items, ``ga_k`` and
    ``gb_k``; with leg chains (*a_e*, *b_e*) two more, ``ga_e`` and ``gb_e``.
    The arguments and outputs are those of
    :func:`ventorum.gpu.vjp_kernels.horseshoe_vjp`: the derivatives of
    ``L = sum_i sum_j w_ij s_j X_i . v_ij`` with ``w_ij = W[i, col[j]]``
    (1 when *W* is None).
    """
    T = P.dtype
    floor = FLOORS["float64" if T == _F64 else "float32"]
    m, n = int(P.shape[0]), int(a.shape[0])
    dev = P.device
    tp, ak, bk, ae, be, use_tg, tg2 = _prepare(P, a, b, a_te, b_te, d, rc2_src, tg_rc2, topo, a_k, b_k, a_e, b_e)
    # Source inputs in float64 with derivatives (the leg nodes and chain ends are separate leaves only when
    # they are separate inputs; else their derivatives go to the trailing-edge points, as in the Warp kernels).
    src = {"a": a, "b": b, "ate": a_te, "bte": b_te, "d": d, "rc2": rc2_src, "s": s}
    if tp.kink:
        src.update(ak=a_k, bk=b_k)
    if tp.chain:
        src.update(ae=a_e, be=b_e)
    leaves = {k: v.detach().to(_F64).requires_grad_(True) for k, v in src.items()}
    acc = {k: torch.zeros_like(v) for k, v in leaves.items()}
    gP = torch.zeros((m, 3), dtype=_F64, device=dev)
    gX = torch.zeros((m, 3), dtype=_F64, device=dev)
    gtg = torch.zeros(m, dtype=_F64, device=dev)
    P64, X64, tg64 = P.detach().to(_F64), X.detach().to(_F64), tg2.detach().to(_F64)
    Wf = W.detach().to(_F64) if W is not None else None
    for i0, i1 in _blocks(m, n, dev):
        Pi = P64[i0:i1].clone().requires_grad_(True)
        Xi = X64[i0:i1].clone().requires_grad_(True)
        ti = tg64.clone().requires_grad_(True) if use_tg else tg64
        L_ = leaves
        with torch.enable_grad():
            v = _pair_velocity(Pi, L_["a"], L_["b"], L_["ate"], L_["bte"], L_["d"], L_["rc2"], ti, use_tg,
                               L_.get("ak", L_["ate"]), L_.get("bk", L_["bte"]), L_.get("ae", L_["ate"]),
                               L_.get("be", L_["bte"]), tp, i0, i1, T, floor)
            # L of the block: the pair products in T, the sums in float64.
            pair = _dot(v, Xi[:, None, :].expand(i1 - i0, n, 3).to(T)).to(_F64) * L_["s"][None, :]
            if Wf is not None:
                pair = pair * Wf[i0:i1][:, tp.col]
            L = pair.sum()
            wrt = [Pi, Xi] + ([ti] if use_tg else []) + list(L_.values())
            grads = torch.autograd.grad(L, wrt, allow_unused=True)
        gP[i0:i1] = grads[0] if grads[0] is not None else 0.0
        gX[i0:i1] = grads[1] if grads[1] is not None else 0.0
        k0 = 2
        if use_tg:
            if grads[2] is not None:
                gtg += grads[2]
            k0 = 3
        for name, g in zip(L_.keys(), grads[k0:]):
            if g is not None:
                acc[name] += g
    zeros3 = torch.zeros((n, 3), dtype=T, device=dev)
    out = (gP.to(T), gX.to(T), gtg.to(T), acc["a"].to(T), acc["b"].to(T), acc["ate"].to(T), acc["bte"].to(T),
           acc["d"].to(T), acc["rc2"].to(T), acc["s"].to(T))
    if not tp.kink:
        return out
    out = out + (acc["ak"].to(T), acc["bk"].to(T))
    if not tp.chain:
        return out
    return out + (acc.get("ae", zeros3).to(T), acc.get("be", zeros3).to(T))


def _tz_wash(q, qn, p, gamma, d, rc2, tg_rc2, groups, i0, i1, T):
    """Return the Trefftz normal wash of the targets i0..i1 (a float64 sum of the pair terms in T)."""
    sg, tg, use_tg = groups
    mc, n = i1 - i0, p.shape[0]
    c2 = rc2[None, :].expand(mc, n)
    if use_tg:
        other = tg.to(q.device)[i0:i1, None] != sg.to(q.device)[None, :]
        c2 = c2 + torch.where(other, tg_rc2[i0:i1, None].expand(mc, n), torch.zeros_like(c2))
    c2 = c2.to(T)
    r = (q[i0:i1, None, :].expand(mc, n, 3).to(T) - p[None].expand(mc, n, 3).to(T))
    dd = d.reshape(1, 1, 3).expand(mc, n, 3).to(T)
    v = _cross(dd, r)
    Dn = _dot(r, r) + c2
    k = _INV_2PI * gamma[None, :].expand(mc, n).to(T) / Dn
    e = _dot(v, qn[i0:i1, None, :].expand(mc, n, 3).to(T))
    return e * k


def trefftz_forward(q, qn, p, gamma, d, rc2, tg_rc2, groups):  # type: ignore[no-untyped-def]
    """Return the Trefftz normal wash (m,) on the GPU (the arguments of :func:`ventorum.gpu.vjp_kernels.trefftz_forward`)."""
    T = q.dtype
    m, n = int(q.shape[0]), int(p.shape[0])
    f = [x.detach().to(_F64) for x in (q, qn, p, gamma, d, rc2, tg_rc2)]
    out = torch.zeros(m, dtype=_F64, device=q.device)
    with torch.no_grad():
        for i0, i1 in _blocks(m, n, q.device):
            out[i0:i1] = _tz_wash(*f, groups, i0, i1, T).to(_F64).sum(dim=1)
    return out.to(T)


def trefftz_vjp(q, qn, p, gamma, d, rc2, tg_rc2, groups, gw):  # type: ignore[no-untyped-def]
    """Return the VJP (gq, gqn, g_tg_rc2, gp, ggamma, g_rc2, gd) of the Trefftz normal wash on the GPU."""
    T = q.dtype
    m, n = int(q.shape[0]), int(p.shape[0])
    dev = q.device
    q64, qn64, tg64, gw64 = (x.detach().to(_F64) for x in (q, qn, tg_rc2, gw))
    leaves = [x.detach().to(_F64).requires_grad_(True) for x in (p, gamma, rc2, d)]
    acc = [torch.zeros_like(x) for x in leaves]
    gq = torch.zeros((m, 3), dtype=_F64, device=dev)
    gqn = torch.zeros((m, 3), dtype=_F64, device=dev)
    gtg = torch.zeros(m, dtype=_F64, device=dev)
    for i0, i1 in _blocks(m, n, dev):
        qi = q64.clone().requires_grad_(True)
        qni = qn64.clone().requires_grad_(True)
        ti = tg64.clone().requires_grad_(True)
        with torch.enable_grad():
            w = _tz_wash(qi, qni, leaves[0], leaves[1], leaves[3], leaves[2], ti, groups, i0, i1, T).to(_F64)
            L = (w * gw64[i0:i1, None]).sum()
            grads = torch.autograd.grad(L, [qi, qni, ti] + leaves, allow_unused=True)
        if grads[0] is not None:
            gq += grads[0]
        if grads[1] is not None:
            gqn += grads[1]
        if grads[2] is not None:
            gtg += grads[2]
        for k, g in enumerate(grads[3:]):
            if g is not None:
                acc[k] += g
    gp, ggamma, grc2, gd = acc
    return (gq.to(T), gqn.to(T), gtg.to(T), gp.to(T), ggamma.to(T), grc2.to(T), gd.reshape(d.shape).to(T))
