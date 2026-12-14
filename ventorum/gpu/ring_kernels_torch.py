# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""PyTorch kernels of the vortex rings and of the steady wake (any PyTorch GPU: CUDA or ROCm).

This module is the PyTorch backend of the Warp kernels of
:mod:`ventorum.gpu.ring_kernels`. It has the same kernels, with the same
names, the same arguments and the same outputs (``ring_vel_quad``,
``ring_normal_quad``, ``ring_vel_poly``, ``ring_normal_poly``, the fused
strength-weighted sums ``ring_vel_sum_quad`` and ``ring_vel_sum_poly``,
``steady_wake_vel``, ``steady_wake_normal`` and ``segment_vel``). A kernel
here is a Python function ``kernel(dim, *inputs)``: *dim* is the launch
shape ``(n, m)`` of the Warp kernel (n sources, m points) and *inputs* are
its inputs, with PyTorch tensors in place of the Warp arrays.

The filament functions are those of :mod:`ventorum.gpu.kernels_torch`
(the Biot-Savart law of finite segments and semi-infinite lines with the
core of :mod:`ventorum.aero.vortex`). A ring is a closed chain of
segments: the four sides of a four-corner ring, or the leading side, the
right side polyline, the trailing side and the left side polyline of a
ring with bent sides. The chains of all rings have the same number of
segments: the unused nodes of a shorter polyline repeat its end node, and
a segment of zero length gives exactly zero, as in the Warp kernels. The
ground images use the reflection identity of :mod:`ventorum.gpu.ring_kernels`.

Precision
---------
As in :mod:`ventorum.gpu.kernels_torch`: in float32 the vectors from the
nodes to the points and the segment cross products are made in float64
and then rounded; the rest is float32. The float32 pair arrays of the Warp
kernels (``Ph``, ``Ch``, ``SNh`` and the other ``*h``/``*l`` arrays) are
not used.

References
----------
* J. Katz and A. Plotkin, "Low-Speed Aerodynamics", 2nd ed., Cambridge
  University Press, 2001, chapters 10 and 12.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import torch

from ventorum.gpu import kernels_torch as KT

_lock = threading.Lock()
_built: dict[str, SimpleNamespace] = {}


def kernels(precision: str) -> SimpleNamespace:
    """Return the PyTorch ring kernels of *precision* (``"float32"`` or ``"float64"``).

    Parameters
    ----------
    precision : str
        Arithmetic precision, ``"float64"`` or ``"float32"``.

    Returns
    -------
    types.SimpleNamespace
        The kernels and the type tokens (``T``, ``vec``), with
        ``backend == "torch"``.
    """
    with _lock:
        ns = _built.get(precision)
        if ns is None:
            if precision not in ("float32", "float64"):
                raise ValueError(f"Unknown precision {precision!r}; use 'float32' or 'float64'.")
            ns = _built[precision] = _build(precision)
        return ns


def _chunks(n: int, m: int, per_pair: int, device: torch.device):
    """Yield (j0, j1, i0, i1) blocks of the (n, m) launch with at most pair_budget() pair-segments each."""
    budget = max(1, KT.pair_budget(device) // max(1, per_pair))
    mc = max(1, min(m, budget))
    nc = max(1, min(n, budget // mc))
    for j0 in range(0, n, nc):
        for i0 in range(0, m, mc):
            yield j0, min(n, j0 + nc), i0, min(m, i0 + mc)


def _vec64(x, device: torch.device) -> torch.Tensor:
    """Return the 3-vector *x* (a Warp vec3d, a tuple or a tensor) as a float64 tensor on *device*."""
    return torch.tensor([float(x[0]), float(x[1]), float(x[2])], dtype=torch.float64, device=device)


def _build(precision: str) -> SimpleNamespace:  # noqa: C901 - one closure per precision
    base = KT.kernels(precision)
    T = base.torch_dtype
    seg, ray = base.seg, base.ray

    def rc_block(rc2, rc_is_2d, j0, j1, i0, i1):
        # Squared core (nc, mc or 1) in T.
        return rc2[j0:j1, i0:i1] if rc_is_2d else rc2[j0:j1, 0:1]

    def chain_velocity(P, X0, X1, rc2, rc_is_2d, j0, j1, i0, i1):
        # Velocity (nc, mc, 3) in T of the segment chains X0 -> X1 ((n, S, 3), float64) at P (m, 3).
        rc = rc_block(rc2, rc_is_2d, j0, j1, i0, i1)[..., None]                 # (nc, mc|1, 1)
        v = seg(P[None, i0:i1, None, :], X0[j0:j1, None], X1[j0:j1, None], rc)  # (nc, mc, S, 3)
        return v.sum(dim=2)

    def wake_velocity(P, tl, tr, wd, rc2, rc_is_2d, j0, j1, i0, i1):
        # Velocity (nc, mc, 3) in T of the closing segment tl -> tr and the two wake rays along wd.
        rc = rc_block(rc2, rc_is_2d, j0, j1, i0, i1)
        Pc = P[None, i0:i1, :]
        a, b, d = tl[j0:j1, None], tr[j0:j1, None], wd[j0:j1, None]
        return seg(Pc, a, b, rc) + (ray(Pc, b, d, rc) - ray(Pc, a, d, rc))

    def image_points(P, img_mode, gk, go):
        # (Pi, gT): the points mirrored in the ground plane and its normal in T (None, None without images).
        if img_mode == 0:
            return None, None
        g = _vec64(gk, P.device)
        return P - (2.0 * ((P * g).sum(-1) - float(go)))[:, None] * g, g.to(T)

    def block_velocity(fn, P, Pi, gT, img_mode, j0, j1, i0, i1):
        # Velocity (nc, mc, 3) in T of fn with the ground images of img_mode.
        v = None
        if img_mode != 2:
            v = fn(P, j0, j1, i0, i1)
        if img_mode != 0:
            vi = fn(Pi, j0, j1, i0, i1)
            vi = vi - (2.0 * (vi * gT).sum(-1))[..., None] * gT
            v = vi if v is None else v + vi
        return v

    def with_images(fn, P, img_mode, gk, go, n, m, per_pair, out, N=None):
        # Write into out the velocity (n, m, 3) in T of fn(P, j0, j1, i0, i1) with the ground
        # images of img_mode, or its component along the normals N (m, 3) when N is given
        # (out (n, m)). Each block is reduced before the next one: no (n, m, 3) temporary.
        Pi, gT = image_points(P, img_mode, gk, go)
        for j0, j1, i0, i1 in _chunks(n, m, per_pair, P.device):
            v = block_velocity(fn, P, Pi, gT, img_mode, j0, j1, i0, i1)
            out[j0:j1, i0:i1] = v if N is None else (v * N[None, i0:i1]).sum(-1)

    def sum_images(fn, P, img_mode, gk, go, n, m, per_pair, gamma, per_block, outS):
        # Write into outS (n_blocks, m, 3) float64 the sums over the rings of each block of
        # gamma_j times the velocity of ring j (with images), added in float64.
        Pi, gT = image_points(P, img_mode, gk, go)
        outS.zero_()
        for b in range(outS.shape[0]):
            b0, b1 = b * per_block, min(n, (b + 1) * per_block)
            for j0, j1, i0, i1 in _chunks(b1 - b0, m, per_pair, P.device):
                v = block_velocity(fn, P, Pi, gT, img_mode, b0 + j0, b0 + j1, i0, i1)
                outS[b, i0:i1] += (gamma[b0 + j0:b0 + j1, None, None] * v.to(torch.float64)).sum(dim=0)

    def quad_chain(corners):
        X = corners[:, (0, 1, 2, 3, 0)]
        return X[:, :-1].contiguous(), X[:, 1:].contiguous()

    def poly_chain(corners, sn, sc):
        # Nodes c0, c1, right polyline (padded with c2), c2, c3, left polyline (padded with c0), c0.
        k = sn.shape[2]
        idx = torch.arange(k, device=corners.device)[None, :, None]
        c0, c1, c2, c3 = (corners[:, q:q + 1] for q in range(4))
        right = torch.where(idx < sc[:, 0:1, None].long(), sn[:, 0], c2)
        left = torch.where(idx < sc[:, 1:2, None].long(), sn[:, 1], c0)
        X = torch.cat((c0, c1, right, c2, c3, left, c0), dim=1)
        return X[:, :-1].contiguous(), X[:, 1:].contiguous()

    def ring_eval(P, X0, X1, rc2, rc_is_2d, img_mode, gk, go, n, m, out, N=None):
        # Square and cast one strip row before expansion for vectorised blocks.
        if rc2.shape[0] != n:
            rc2 = rc2.repeat(n // rc2.shape[0], 1)

        def fn(Q, j0, j1, i0, i1):
            return chain_velocity(Q, X0, X1, rc2, rc_is_2d, j0, j1, i0, i1)

        with_images(fn, P, img_mode, gk, go, n, m, X0.shape[1], out, N)

    @KT._torch_kernel
    def ring_vel_quad(dim, P, Ph, Pl, corners, Ch, Cl, rc2, rc_is_2d, img_mode, gk, go, outT):
        with torch.no_grad():
            X0, X1 = quad_chain(corners)
            ring_eval(P, X0, X1, rc2, rc_is_2d, img_mode, gk, go, int(dim[0]), int(dim[1]), outT)

    @KT._torch_kernel
    def ring_normal_quad(dim, P, Ph, Pl, N, corners, Ch, Cl, rc2, rc_is_2d, img_mode, gk, go, outT):
        with torch.no_grad():
            X0, X1 = quad_chain(corners)
            ring_eval(P, X0, X1, rc2, rc_is_2d, img_mode, gk, go, int(dim[0]), int(dim[1]), outT, N)

    @KT._torch_kernel
    def ring_vel_poly(dim, P, Ph, Pl, corners, Ch, Cl, sn, SNh, SNl, sc, rc2, rc_is_2d, img_mode, gk, go, outT):
        with torch.no_grad():
            X0, X1 = poly_chain(corners, sn, sc)
            ring_eval(P, X0, X1, rc2, rc_is_2d, img_mode, gk, go, int(dim[0]), int(dim[1]), outT)

    @KT._torch_kernel
    def ring_normal_poly(dim, P, Ph, Pl, N, corners, Ch, Cl, sn, SNh, SNl, sc, rc2, rc_is_2d, img_mode, gk, go,
                         outT):
        with torch.no_grad():
            X0, X1 = poly_chain(corners, sn, sc)
            ring_eval(P, X0, X1, rc2, rc_is_2d, img_mode, gk, go, int(dim[0]), int(dim[1]), outT, N)

    def ring_sum(P, X0, X1, gamma, rc2, rc_is_2d, img_mode, gk, go, per_block, n, m, outS):
        if rc2.shape[0] != n:
            rc2 = rc2.repeat(n // rc2.shape[0], 1)

        def fn(Q, j0, j1, i0, i1):
            return chain_velocity(Q, X0, X1, rc2, rc_is_2d, j0, j1, i0, i1)

        sum_images(fn, P, img_mode, gk, go, n, m, X0.shape[1], gamma, int(per_block), outS)

    @KT._torch_kernel
    def ring_vel_sum_quad(dim, P, Ph, Pl, corners, Ch, Cl, gamma, rc2, rc_is_2d, img_mode, gk, go, per_block,
                          outS):
        # dim = (ring blocks, points); outS (blocks, m, 3) float64.
        with torch.no_grad():
            X0, X1 = quad_chain(corners)
            ring_sum(P, X0, X1, gamma, rc2, rc_is_2d, img_mode, gk, go, per_block, corners.shape[0],
                     int(dim[1]), outS)

    @KT._torch_kernel
    def ring_vel_sum_poly(dim, P, Ph, Pl, corners, Ch, Cl, sn, SNh, SNl, sc, gamma, rc2, rc_is_2d, img_mode, gk,
                          go, per_block, outS):
        with torch.no_grad():
            X0, X1 = poly_chain(corners, sn, sc)
            ring_sum(P, X0, X1, gamma, rc2, rc_is_2d, img_mode, gk, go, per_block, corners.shape[0],
                     int(dim[1]), outS)

    def steady_eval(P, tl, tr, wd, rc2, rc_is_2d, img_mode, gk, go, n, m, out, N=None):
        def fn(Q, j0, j1, i0, i1):
            return wake_velocity(Q, tl, tr, wd, rc2, rc_is_2d, j0, j1, i0, i1)

        with_images(fn, P, img_mode, gk, go, n, m, 3, out, N)

    @KT._torch_kernel
    def steady_wake_vel(dim, P, Ph, Pl, tl, tlh, tll, tr, trh, trl, wd, wdh, wdl, rc2, rc_is_2d, img_mode, gk, go, outT):
        with torch.no_grad():
            steady_eval(P, tl, tr, wd, rc2, rc_is_2d, img_mode, gk, go, int(dim[0]), int(dim[1]), outT)

    @KT._torch_kernel
    def steady_wake_normal(dim, P, Ph, Pl, N, tl, tlh, tll, tr, trh, trl, wd, wdh, wdl, rc2, rc_is_2d, img_mode, gk, go,
                           outT):
        with torch.no_grad():
            steady_eval(P, tl, tr, wd, rc2, rc_is_2d, img_mode, gk, go, int(dim[0]), int(dim[1]), outT, N)

    @KT._torch_kernel
    def segment_vel(dim, P, A, B, rc2, rc_is_2d, outT):
        # One finite segment A[j] -> B[j] at P[i] (the first part of the harmonic tail); no images.
        with torch.no_grad():
            X0, X1 = A[:, None, :], B[:, None, :]

            def fn(Q, j0, j1, i0, i1):
                return chain_velocity(Q, X0, X1, rc2, rc_is_2d, j0, j1, i0, i1)

            with_images(fn, P, 0, None, 0.0, int(dim[0]), int(dim[1]), 1, outT)

    return SimpleNamespace(
        T=base.T,
        vec=base.vec,
        precision=precision,
        backend="torch",
        torch_dtype=T,
        ring_vel_quad=ring_vel_quad,
        ring_normal_quad=ring_normal_quad,
        ring_vel_poly=ring_vel_poly,
        ring_normal_poly=ring_normal_poly,
        ring_vel_sum_quad=ring_vel_sum_quad,
        ring_vel_sum_poly=ring_vel_sum_poly,
        steady_wake_vel=steady_wake_vel,
        steady_wake_normal=steady_wake_normal,
        segment_vel=segment_vel,
    )
