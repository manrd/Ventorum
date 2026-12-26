# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""PyTorch kernels of the batched lattice pipelines (any PyTorch GPU: CUDA or ROCm).

This module is the PyTorch backend of :mod:`ventorum.gpu.kernels`. It has
the same kernels, with the same names, the same arguments and the same
outputs, so :mod:`ventorum.gpu.engine` runs the same pipeline code with
either backend. A kernel here is a Python function ``kernel(dim, *inputs)``:
*dim* is the launch shape of the Warp kernel and *inputs* are its inputs,
with PyTorch tensors in place of the Warp arrays (see :func:`ventorum.gpu.engine.view`).
The functions compute all entries of the launch shape with vectorised
tensor operations, in chunks that keep the temporaries inside a byte
budget (see :func:`pair_budget`).

The physics, the regularisation and the floors are those of the Warp
kernels and of the reference kernels of :mod:`ventorum.aero.vortex`: the
Biot-Savart law of the bent horseshoe (finite segments and semi-infinite
wake legs), the core radius that acts on the distance to the finite
filament, the cross-surface core of :class:`ventorum.aero.vortex.Targets`,
and the ground images of each case (method of images). Method: Katz, J.
and Plotkin, A., "Low-Speed Aerodynamics", 2nd ed., Cambridge University
Press, 2001, section 2.11; Anderson, J. D., "Fundamentals of Aerodynamics",
5th ed., McGraw-Hill, 2011.

The one-row pitch damping uses the Prandtl-Glauert pressure factor
(H. Glauert, 1928), as in :func:`ventorum.aero.loads.compute_loads_batch`.

Precision
---------
* float64: all arithmetic in float64.
* float32: the vectors from the source points to the evaluation point, the
  cross products of the finite segments, and the cross and dot products of
  the wake legs with the wake direction are made in float64 and then
  rounded to float32. The rest of the arithmetic (norms, the Biot-Savart
  factors, the sums over the sources of one unknown) is float32. A
  difference of two close float64 coordinates therefore keeps its digits,
  as the float32 pair arithmetic of the Warp kernels does (Dekker, T. J.,
  "A floating-point technique for extending the available precision",
  Numerische Mathematik 18, 1971, pp. 224-242). The products with the
  circulation and the sums over panels use float64 accumulators, as in the
  Warp kernels.

The float32 pair arrays of the Warp kernels (``Ah``, ``Al``, ``dxPh`` and
the other ``*h``/``*l`` arrays) are not used here. The kernels ``case_te``
and ``case_points``, which fill them, do nothing in this backend.
"""

from __future__ import annotations

import math
import threading
from types import SimpleNamespace

import numpy as np
import torch

from ventorum.aero.section_couple import couple_axis_parts
from ventorum.aero.section_speed import section_axis

_INV_4PI = 1.0 / (4.0 * math.pi)
_INV_2PI = 1.0 / (2.0 * math.pi)
_F64 = torch.float64

# Floors of the denominators and of the squared norms, per type (the values
# of the Warp kernels).
_FLOORS = {"float64": 1e-300, "float32": 1e-30}

# Bytes of the temporaries per point-source pair of one horseshoe
# evaluation (an upper estimate: about 40 live float64 values per pair).
PAIR_BYTES = 320
# Bounds of the pairs of one chunk.
MIN_PAIRS = 1 << 14
MAX_PAIRS = 1 << 23
# Fraction of the free device memory that the temporaries of one chunk can use.
MEMORY_FRACTION = 0.25
# Largest float64 copy of a matrix block in the residual and contraction
# kernels [bytes]. A block gets smaller when it does not fit (_in_blocks).
BLOCK_BYTES = 256 * 1024 ** 2

_lock = threading.Lock()
_built: dict[tuple[str, bool], SimpleNamespace] = {}

# Type tokens of the views (the engine passes them to its view function;
# this backend uses the tensors as they are).
FLOAT64 = "float64"
FLOAT32 = "float32"
INT32 = "int32"
INT64 = "int64"
VEC3D = "vec3d"
VEC3F = "vec3f"
# The tokens under the names of the Warp types (the engine uses this namespace when Warp is not installed).
TYPES = SimpleNamespace(float64=FLOAT64, float32=FLOAT32, int32=INT32, int64=INT64, vec3d=VEC3D, vec3f=VEC3F)


def pair_budget(device: torch.device | None = None) -> int:
    """Return the largest number of point-source pairs of one chunk.

    The budget is :data:`MEMORY_FRACTION` of the free memory of the device
    divided by :data:`PAIR_BYTES`, inside the bounds :data:`MIN_PAIRS` and
    :data:`MAX_PAIRS`. The results do not depend on the chunk size.

    Parameters
    ----------
    device : torch.device or None
        The device of the kernels. None uses the current CUDA device.

    Returns
    -------
    int
        Number of pairs (dimensionless count).
    """
    try:
        free, _ = torch.cuda.mem_get_info(device)
    except (RuntimeError, AssertionError):  # no device information
        return MIN_PAIRS * 16
    return int(min(MAX_PAIRS, max(MIN_PAIRS, MEMORY_FRACTION * free / PAIR_BYTES)))


#: Out-of-memory error of the PyTorch GPU allocator (an older PyTorch has it in ``torch.cuda`` only).
_OUT_OF_MEMORY = getattr(torch, "OutOfMemoryError", None) or torch.cuda.OutOfMemoryError


def _in_blocks(cases: int, block: int, work) -> None:
    """Call ``work(k0, k1)`` for blocks of at most *block* consecutive cases that cover ``0 .. cases``.

    A kernel that copies matrices makes one large allocation per block. When
    the free memory has no part of this size, PyTorch raises its
    out-of-memory error (after it gave the unused memory of its pool back).
    The same cases then run again in blocks of half the size, down to one
    case. With enough memory the blocks do not change.
    """
    k0 = 0
    while k0 < cases:
        k1 = min(cases, k0 + block)
        try:
            work(k0, k1)
        except _OUT_OF_MEMORY:
            if k1 - k0 == 1:
                raise
            block = (k1 - k0) // 2
            continue   # The next try is after the except block, so the tensors of this one are free.
        k0 = k1


def _torch_kernel(fn):
    """Mark *fn* as a kernel of this backend (the engine calls it directly)."""
    fn.ventorum_torch_kernel = True
    return fn


class _Struct:
    """Container of the arrays and flags of one kernel argument (the Warp struct of the other backend)."""

    _fields: tuple[str, ...] = ()

    def __init__(self) -> None:
        for name in self._fields:
            setattr(self, name, None)


class Sources(_Struct):
    """The panels as sources: the fields of the Warp struct ``Sources`` (see :mod:`ventorum.gpu.kernels`).

    The float32 pairs ``Bh`` to ``BEl`` are inputs of the compensated cross
    products of the Warp float32 kernels. These kernels do not read them:
    they compute the collinearity-sensitive cross product in float64.
    """

    _fields = ("A", "B", "ATE", "BTE", "Ah", "Al", "r0b", "r0a", "r0t", "rc2", "group", "n_kink", "kink", "AK",
               "BK", "r0ka", "r0kb", "r0ta", "r0tb", "n_chain", "nxt", "AE", "BE",
               "Bh", "Bl", "AKh", "AKl", "BKh", "BKl", "AEh", "AEl", "BEh", "BEl")


class Points(_Struct):
    """Evaluation points: the fields of the Warp struct ``Points``."""

    _fields = ("P", "Ph", "Pl", "N", "group", "rc2", "use_tg")


class Cases(_Struct):
    """Per-case data: the fields of the Warp struct ``Cases``, and ``D64`` (float64 wake directions)."""

    _fields = ("D", "D64", "GK", "GO", "n_img", "dxPh", "dxPl", "dPh", "dPl", "dxTh", "dxTl", "dTh", "dTl",
               "dxPh_i", "dxPl_i", "dPh_i", "dPl_i", "dxTh_i", "dxTl_i", "dTh_i", "dTl_i", "Aih", "Ail")


class Polars(_Struct):
    """Section polars of the strips: the fields of the Warp struct ``Polars``."""

    _fields = ("kind", "tab", "a0", "aL0", "cd0", "cm0", "x", "npts", "has_cm", "ccl", "cdcl", "ccd", "ccm")


def kernels(precision: str, kinks: bool = True) -> SimpleNamespace:
    """Return the kernels and structs for *precision* (``"float32"`` or ``"float64"``).

    Parameters
    ----------
    precision : str
        ``"float32"`` or ``"float64"``.
    kinks : bool
        The Warp backend has a smaller kernel set for a lattice without leg
        nodes. Here both values give the same functions; the value is kept
        in the namespace.

    Returns
    -------
    types.SimpleNamespace
        The kernels with the names of :func:`ventorum.gpu.kernels.kernels`.
    """
    key = (precision, bool(kinks))
    with _lock:
        ns = _built.get(key)
        if ns is None:
            if precision not in _FLOORS:
                raise ValueError(f"Unknown precision {precision!r}; use 'float32' or 'float64'.")
            ns = _build(precision, bool(kinks))
            _built[key] = ns
        return ns


# --------------------------------------------------------------------------- vector helpers
def _dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * b).sum(-1)


def _cross(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Return the cross product of the last axes of *a* and *b* (with broadcasting)."""
    a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    return torch.stack((a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0), dim=-1)


def _mirror_points(X: torch.Tensor, gk: torch.Tensor, go: torch.Tensor) -> torch.Tensor:
    """Return the points X mirrored in the planes (gk, go); X (..., 3), gk (..., 3), go (...)."""
    return X - (2.0 * (_dot(X, gk) - go))[..., None] * gk


def _mirror_dirs(v: torch.Tensor, gk: torch.Tensor) -> torch.Tensor:
    """Return the directions v mirrored in the planes with the normals gk."""
    return v - (2.0 * _dot(v, gk))[..., None] * gk


def _as_vec(x, device) -> torch.Tensor:
    """Return a 3-vector argument (a tensor, a Warp vector or a sequence) as a float64 tensor."""
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=_F64)
    return torch.as_tensor(np.asarray([float(x[0]), float(x[1]), float(x[2])]), dtype=_F64, device=device)


def _build(precision: str, kinks: bool) -> SimpleNamespace:  # noqa: C901 - one closure per kernel type
    T = torch.float64 if precision == "float64" else torch.float32
    floor = _FLOORS[precision]

    def rnorm(r: torch.Tensor) -> torch.Tensor:
        """1 / sqrt(|r|^2 + floor) in the type T.

        In float64 the square root and the division are separate operations
        (each one correctly rounded): the reciprocal square root of some
        GPUs is not correctly rounded in float64.
        """
        if T == _F64:
            return 1.0 / torch.sqrt(_dot(r, r) + floor)
        return torch.rsqrt(_dot(r, r) + floor)

    # ----------------------------------------------------------------------- filaments
    def seg_c(c, r1, r2, r0, i1, i2, rc2):
        # Finite segment with the cross product c = r1 x r2, the vectors to
        # its end points r1, r2, its direction r0 and the inverse norms i1,
        # i2 (all in T). The core acts on the distance to the finite
        # segment: over it the denominator is |c|^2 + rc2 |r0|^2; outside it
        # the exact law times D2 / (D2 + rc2), D2 the squared distance to the
        # nearest end point (see ventorum.aero.vortex).
        a1 = _dot(r0, r1)
        a2 = _dot(r0, r2)
        before = a1 < 0.0
        outside = before | (a2 > 0.0)
        D2 = torch.where(before, _dot(r1, r1), _dot(r2, r2)) + floor
        e = 1.0 / (i1 * i2) + _dot(r1, r2)
        ok_o = outside & (e > floor)
        k_o = _INV_4PI * (i1 + i2) / torch.where(ok_o, e, 1.0) * D2 / (D2 + rc2)
        proj = _dot(r0, r1 * i1[..., None] - r2 * i2[..., None])
        den = _dot(c, c) + rc2 * _dot(r0, r0)
        ok_i = (~outside) & (den > floor)
        k_i = _INV_4PI * proj / torch.where(ok_i, den, 1.0)
        k = torch.where(outside, torch.where(ok_o, k_o, 0.0), torch.where(ok_i, k_i, 0.0))
        return c * k[..., None]

    def seg(P, X0, X1, rc2):
        # Unit finite segment X0 -> X1 at the points P (float64 coordinates,
        # broadcast against each other); the result in T.
        r1 = P - X0
        r2 = P - X1
        c = _cross(r1, r2).to(T)
        r0 = (X1 - X0).to(T)
        r1 = r1.to(T)
        r2 = r2.to(T)
        return seg_c(c, r1, r2, r0, rnorm(r1), rnorm(r2), rc2)

    def ray(P, X, d, rc2):
        # Unit semi-infinite line from X along the unit vector d (float64),
        # at the points P. In front of the start point the denominator is
        # |d x r|^2 + rc2; behind it the exact law times D2 / (D2 + rc2),
        # D2 = |r|^2 (see ventorum.aero.vortex).
        r = P - X
        c = _cross(d, r).to(T)
        dr = _dot(d, r).to(T)
        r = r.to(T)
        D2 = _dot(r, r) + floor
        rn = torch.sqrt(D2)
        behind = dr < 0.0
        e = rn * (rn - dr)
        ok_b = behind & (e > floor)
        k_b = _INV_4PI / torch.where(ok_b, e, 1.0) * D2 / (D2 + rc2)
        den = _dot(c, c) + rc2
        ok_f = (~behind) & (den > floor)
        k_f = _INV_4PI * (1.0 + dr / rn) / torch.where(ok_f, den, 1.0)
        k = torch.where(behind, torch.where(ok_b, k_b, 0.0), torch.where(ok_f, k_f, 0.0))
        return c * k[..., None]

    # ----------------------------------------------------------------------- horseshoes
    def core2(src, pts, i0, i1, S):
        # Squared core (mc, ns) in T: the source core, plus the target core
        # between a point and a source of different core groups.
        c = src.rc2[S][None, :]
        if pts.use_tg:
            other = pts.group[i0:i1, None] != src.group[S][None, :]
            c = c + torch.where(other, pts.rc2[i0:i1, None], torch.zeros((), dtype=T, device=c.device))
        else:
            c = c.expand(i1 - i0, -1)
        return c

    def chain_steps(src):
        # Indices of the sources per chain step from the chain end (cached
        # on the struct): tail[s] = own[s + 1] + tail[s + 1] where nxt[s].
        steps = getattr(src, "_ventorum_chain_steps", None)
        if steps is None:
            from ventorum.aero.vortex import chain_depth

            depth = chain_depth(src.nxt.cpu().numpy() != 0)
            steps = [torch.as_tensor(np.flatnonzero(depth == t), device=src.nxt.device)
                     for t in range(1, int(depth.max(initial=0)) + 1)]
            src._ventorum_chain_steps = steps
        return steps

    def points_of(X, img, gk, go):
        # Source points X (ns, 3) as (1, 1, ns, 3), or their images in the
        # planes of the cases (Kc, 1, ns, 3).
        if not img:
            return X[None, None]
        return _mirror_points(X[None, None], gk, go)

    def hs(src, pts, cs, k0, k1, i0, i1, S, parts: int, img: bool, rc2=None):
        """Velocity (Kc, mc, ns, 3) in T of the unit horseshoes S at the points i0..i1 (cases k0..k1).

        parts 0: all legs, 1: bound vortex and chordwise legs, 2: wake legs;
        img: the ground image (without the sign change). Kc is 1 when the
        result does not depend on the case (parts 1 without images).
        """
        P = pts.P[i0:i1][None, :, None, :]
        if rc2 is None:
            rc2 = core2(src, pts, i0, i1, S)
        rc2 = rc2[None]
        gk = go = None
        if img:
            gk = cs.GK[k0:k1][:, None, None, :]
            go = cs.GO[k0:k1][:, None, None]
        A = points_of(src.A[S], img, gk, go)
        B = points_of(src.B[S], img, gk, go)
        ATE = points_of(src.ATE[S], img, gk, go)
        BTE = points_of(src.BTE[S], img, gk, go)
        v = None
        if parts != 2:
            v = seg(P, A, B, rc2)
            if kinks and src.n_kink:
                kink = (src.kink[S] != 0)[None, None, :, None]
                chained = None
                if src.n_chain:
                    chained = kink & (src.nxt[S] != 0)[None, None, :, None]
                AK = points_of(src.AK[S], img, gk, go)
                BK = points_of(src.BK[S], img, gk, go)
                LA = torch.where(kink, AK, ATE)
                LB = torch.where(kink, BK, BTE)
                if chained is not None:
                    AEp = torch.where(chained, points_of(src.AE[S], img, gk, go), ATE)
                    BEp = torch.where(chained, points_of(src.BE[S], img, gk, go), BTE)
                else:
                    AEp, BEp = ATE, BTE
                # On a straight leg the aft segments have zero length (zero velocity).
                v = v + seg(P, LA, A, rc2) + seg(P, AEp, LA, rc2)
                v = v + seg(P, B, LB, rc2) + seg(P, LB, BEp, rc2)
                if chained is not None and bool(chained.any()):
                    v = v + chain_tail(src, pts, cs, k0, k1, i0, i1, S, img)
            else:
                v = v + seg(P, ATE, A, rc2) + seg(P, B, BTE, rc2)
        if parts != 1:
            d = cs.D64[k0:k1][:, None, None, :]
            if img:
                d = _mirror_dirs(d, cs.GK[k0:k1][:, None, None, :])
            w = ray(P, BTE, d, rc2) - ray(P, ATE, d, rc2)
            v = w if v is None else v + w
        return v

    def own_legs(src, pts, cs, k0, k1, i0, i1, S, img: bool):
        # Own leg segments AE -> AK -> A and B -> BK -> BE of the sources S
        # with their own cores (one chain step).
        P = pts.P[i0:i1][None, :, None, :]
        rc2 = core2(src, pts, i0, i1, S)[None]
        gk = go = None
        if img:
            gk = cs.GK[k0:k1][:, None, None, :]
            go = cs.GO[k0:k1][:, None, None]
        A = points_of(src.A[S], img, gk, go)
        B = points_of(src.B[S], img, gk, go)
        AK = points_of(src.AK[S], img, gk, go)
        BK = points_of(src.BK[S], img, gk, go)
        AE = points_of(src.AE[S], img, gk, go)
        BE = points_of(src.BE[S], img, gk, go)
        v = seg(P, AK, A, rc2) + seg(P, AE, AK, rc2)
        return v + seg(P, B, BK, rc2) + seg(P, BK, BE, rc2)

    def chain_tail(src, pts, cs, k0, k1, i0, i1, S, img: bool):
        # Legs that the sources S take from the sources after them on their
        # chains: the own legs of all sources, summed from the chain ends.
        n = src.A.shape[0]
        allS = torch.arange(n, device=src.A.device)
        own = own_legs(src, pts, cs, k0, k1, i0, i1, allS, img)
        tail = torch.zeros_like(own)
        for j in chain_steps(src):
            tail[:, :, j] = own[:, :, j + 1] + tail[:, :, j + 1]
        return tail[:, :, S]

    # ----------------------------------------------------------------------- chunking
    def chunks(K, m, ns):
        # (k0, k1, i0, i1) chunks with at most pair_budget() pairs each.
        budget = pair_budget(src_device[0])
        per_case = max(1, m * ns)
        if per_case <= budget:
            kc = max(1, min(K, budget // per_case))
            for k0 in range(0, K, kc):
                yield k0, min(K, k0 + kc), 0, m
            return
        mc = max(1, budget // max(1, ns))
        for k0 in range(K):
            for i0 in range(0, m, mc):
                yield k0, k0 + 1, i0, min(m, i0 + mc)

    src_device = [None]

    def _cols(src_of, j0, j1):
        S = src_of[j0:j1].reshape(-1).long()
        return S, (j1 - j0), int(src_of.shape[1])

    def entries(src, pts, cs, src_of, k0, k1, i0, i1, j0, j1, MODE, normal):
        # Sum over the sources of the unknowns j0..j1 at the points i0..i1:
        # (Kc, mc, nj, 3) vectors, or (Kc, mc, nj) normal components summed
        # source by source (normal True).
        S, nj, Q = _cols(src_of, j0, j1)
        parts = {0: 0, 1: 1, 2: 2}[MODE]
        rc2 = core2(src, pts, i0, i1, S)
        v = hs(src, pts, cs, k0, k1, i0, i1, S, parts, False, rc2)
        if MODE != 1 and cs.n_img:
            v = v - hs(src, pts, cs, k0, k1, i0, i1, S, 0, True, rc2)
        Kc, mc = v.shape[0], v.shape[1]
        v = v.reshape(Kc, mc, nj, Q, 3)
        if normal:
            N = pts.N[i0:i1][None, :, None, None, :]
            return _dot(v, N).sum(-1)
        return v.sum(3)

    def _tensor_like(MODE, normal):
        def run(dim, *inputs):
            if normal:
                src, pts, cs, src_of, fixed_nT, out_nT = inputs
                store_v, out_vT, fixed_vT = 0, None, None
            else:
                src, pts, cs, src_of, fixed_vT, store_v, out_vT, out_nT = inputs
            K, n, m = int(dim[0]), int(dim[1]), int(dim[2])
            if K == 0 or n == 0 or m == 0:
                return
            if out_nT.dim() == 2:
                # The folded case axis: (K n, n), row k n + j (see the Warp make_tensor).
                out_nT = out_nT.reshape(K, n, m)
                if store_v:
                    out_vT = out_vT.reshape(K, n, m, 3)
            src_device[0] = src.A.device
            Q = int(src_of.shape[1])
            budget = pair_budget(src.A.device)
            jc = max(1, min(n, budget // max(1, Q)))
            with torch.no_grad():
                for j0 in range(0, n, jc):
                    j1 = min(n, j0 + jc)
                    for k0, k1, i0, i1 in chunks(K, m, (j1 - j0) * Q):
                        if normal:
                            a = entries(src, pts, cs, src_of, k0, k1, i0, i1, j0, j1, MODE, True)
                            if MODE == 2:
                                a = fixed_nT[j0:j1, i0:i1].T[None] + a
                            out_nT[k0:k1, j0:j1, i0:i1] = a.transpose(1, 2).expand(k1 - k0, -1, -1)
                        else:
                            v = entries(src, pts, cs, src_of, k0, k1, i0, i1, j0, j1, MODE, False)
                            if MODE == 2:
                                v = fixed_vT[j0:j1, i0:i1].transpose(0, 1)[None] + v
                            if store_v:
                                out_vT[k0:k1, j0:j1, i0:i1] = v.transpose(1, 2).expand(k1 - k0, -1, -1, -1)
                            N = pts.N[i0:i1][None, :, None, :]
                            out_nT[k0:k1, j0:j1, i0:i1] = _dot(v, N).transpose(1, 2).expand(k1 - k0, -1, -1)

        return _torch_kernel(run)

    tensors = {mode: _tensor_like(mode, False) for mode in (0, 1, 2)}
    normals = {mode: _tensor_like(mode, True) for mode in (0, 1, 2)}

    def _weighted_sum(src, pts, cs, out, G, S_all, parts, img, sign, K, m, accumulate):
        # out[k, i] (+)= sign * sum_s v_s(i, k) G[k, s] (float64), the sources
        # S_all in chunks.
        n_s = int(S_all.shape[0])
        budget = pair_budget(src.A.device)
        sc = max(1, min(n_s, budget))
        with torch.no_grad():
            for s0 in range(0, n_s, sc):
                S = S_all[s0:s0 + sc]
                for k0, k1, i0, i1 in chunks(K, m, int(S.shape[0])):
                    v = hs(src, pts, cs, k0, k1, i0, i1, S, parts, img)
                    g = G[k0:k1, s0:s0 + sc]
                    acc = torch.einsum("kisc,ks->kic", v.to(_F64).expand(k1 - k0, -1, -1, -1), g)
                    if sign < 0:
                        acc = -acc
                    if accumulate or s0 > 0:
                        out[k0:k1, i0:i1] += acc
                    else:
                        out[k0:k1, i0:i1] = acc

    @_torch_kernel
    def induced(dim, src, pts, cs, G, out):
        # Induced velocity at point i of case k from all panels with the
        # circulation G[k, s] (and their ground images with -G[k, s]).
        K, m = int(dim[0]), int(dim[1])
        src_device[0] = src.A.device
        allS = torch.arange(src.A.shape[0], device=src.A.device)
        _weighted_sum(src, pts, cs, out, G, allS, 0, False, 1, K, m, False)
        if cs.n_img:
            _weighted_sum(src, pts, cs, out, G, allS, 0, True, -1, K, m, True)

    @_torch_kernel
    def wake_table(dim, src, pts, cs, rep_panel, img, out):
        # Normal velocity at point i (case k) of the wake legs of wake group w
        # per unit circulation (out[k, w, i]; img 1: the ground image legs).
        K, nw, m = int(dim[0]), int(dim[1]), int(dim[2])
        if out.dim() == 2:
            out = out.reshape(K, nw, m)  # the folded case axis (see the Warp make_tensor)
        src_device[0] = src.A.device
        S_all = rep_panel.long()
        budget = pair_budget(src.A.device)
        wc = max(1, min(nw, budget))
        with torch.no_grad():
            for w0 in range(0, nw, wc):
                S = S_all[w0:w0 + wc]
                for k0, k1, i0, i1 in chunks(K, m, int(S.shape[0])):
                    v = hs(src, pts, cs, k0, k1, i0, i1, S, 2, bool(img))
                    a = _dot(v, pts.N[i0:i1][None, :, None, :])
                    out[k0:k1, w0:w0 + wc, i0:i1] = a.transpose(1, 2)

    @_torch_kernel
    def normal_from_table(dim, src, pts, cs, src_of, wgroup, fixed_nT, table, table_img, out_nT):
        # The influence matrix of mode 2 (transposed): the cached fixed legs,
        # the wake legs from the wake table, and the ground images (their
        # fixed legs per panel, their wake legs from the image wake table).
        K, n, m = int(dim[0]), int(dim[1]), int(dim[2])
        if out_nT.dim() == 2:
            # The folded case axis: (K n, n) and (K nw, n), row k n + j (see the Warp make_tensor).
            out_nT = out_nT.reshape(K, n, m)
            table = table.reshape(K, -1, m)
            table_img = table_img.reshape(K, -1, m)
        src_device[0] = src.A.device
        Q = int(src_of.shape[1])
        wg = wgroup.long()
        with torch.no_grad():
            cols = wg[src_of.long()]                                      # (n, Q)
            acc = table[:, cols.reshape(-1), :].reshape(K, n, Q, m).sum(2)
            if cs.n_img:
                acc = acc - table_img[:, cols.reshape(-1), :].reshape(K, n, Q, m).sum(2)
                budget = pair_budget(src.A.device)
                jc = max(1, min(n, budget // max(1, Q)))
                for j0 in range(0, n, jc):
                    j1 = min(n, j0 + jc)
                    S, nj, _ = _cols(src_of, j0, j1)
                    for k0, k1, i0, i1 in chunks(K, m, nj * Q):
                        v = hs(src, pts, cs, k0, k1, i0, i1, S, 1, True)
                        a = _dot(v, pts.N[i0:i1][None, :, None, :]).reshape(k1 - k0, i1 - i0, nj, Q).sum(-1)
                        acc[k0:k1, j0:j1, i0:i1] -= a.transpose(1, 2)
            out_nT.copy_(fixed_nT[None] + acc)

    @_torch_kernel
    def fixed_points(dim, src, pts, cs, cols, out):
        # Velocity of the bound vortices and chordwise legs at point i per unit
        # circulation of column c (the sum of the panels cols[c, :]), stored
        # as out[i, component, c] in float64.
        m, nc = int(dim[0]), int(dim[1])
        src_device[0] = src.A.device
        Q = int(cols.shape[1])
        budget = pair_budget(src.A.device)
        cc = max(1, min(nc, budget // max(1, Q)))
        with torch.no_grad():
            for c0 in range(0, nc, cc):
                c1 = min(nc, c0 + cc)
                S = cols[c0:c1].reshape(-1).long()
                for _, _, i0, i1 in chunks(1, m, int(S.shape[0])):
                    v = hs(src, pts, cs, 0, 1, i0, i1, S, 1, False)[0]
                    v = v.reshape(i1 - i0, c1 - c0, Q, 3).sum(2)
                    out[i0:i1, :, c0:c1] = v.to(_F64).transpose(1, 2)

    @_torch_kernel
    def induced_wakes(dim, src, pts, cs, rep_panel, Gw, out):
        # Add the wake legs of all wake groups to out[k, i] (one panel per
        # group with the summed circulation; ground images with -Gw).
        K, m = int(dim[0]), int(dim[1])
        src_device[0] = src.A.device
        S = rep_panel.long()
        _weighted_sum(src, pts, cs, out, Gw, S, 2, False, 1, K, m, True)
        if cs.n_img:
            _weighted_sum(src, pts, cs, out, Gw, S, 2, True, -1, K, m, True)

    @_torch_kernel
    def induced_img_fixed(dim, src, pts, cs, G, out):
        # Add the bound vortices and chordwise legs of the ground images (-G) to out[k, i].
        K, m = int(dim[0]), int(dim[1])
        src_device[0] = src.A.device
        allS = torch.arange(src.A.shape[0], device=src.A.device)
        _weighted_sum(src, pts, cs, out, G, allS, 1, True, -1, K, m, True)

    # ----------------------------------------------------------------------- section polars
    def polar_index(pol, t, ac):
        # Piece index il of the table t for the angle ac (inside the table):
        # the largest il in [0, n - 2] with x[t, il] <= ac.
        n = pol.npts.long()[t]
        x = pol.x[t]                                          # (..., n_max)
        nm = x.shape[-1]
        m = torch.arange(1, nm, device=x.device)
        valid = m < (n[..., None] - 1)
        return ((x[..., 1:] <= ac[..., None]) & valid).sum(-1), x

    def horner(c, t, il, sx):
        cc = c[t, il]                                         # (..., 4)
        return ((cc[..., 0] * sx + cc[..., 1]) * sx + cc[..., 2]) * sx + cc[..., 3]

    def polar_cl(pol, idx, a):
        # Section lift coefficient and its slope at the angle a [rad] of the
        # strips idx (the formulas of the CPU path and of the Warp kernels).
        kind = pol.kind.long()[idx]
        t = pol.tab.long()[idx]
        n = pol.npts.long()[t]
        lo = pol.x[t, 0]
        hi = torch.gather(pol.x[t], -1, (n - 1)[..., None])[..., 0]
        ac = torch.minimum(torch.maximum(a, lo), hi)
        il, x = polar_index(pol, t, ac)
        sx = ac - torch.gather(x, -1, il[..., None])[..., 0]
        cl_t = horner(pol.ccl, t, il, sx)
        dcl_t = torch.where((a >= lo) & (a <= hi), horner(pol.cdcl, t, il, sx), 0.0)
        a0 = pol.a0[idx]
        lin = kind == 0
        cl = torch.where(lin, a0 * (a - pol.aL0[idx]), cl_t)
        dcl = torch.where(lin, a0, dcl_t)
        return cl, dcl

    def polar_cd_cm(pol, idx, a):
        # Section drag and moment coefficients at the angle a [rad] of the strips idx.
        kind = pol.kind.long()[idx]
        t = pol.tab.long()[idx]
        n = pol.npts.long()[t]
        lo = pol.x[t, 0]
        hi = torch.gather(pol.x[t], -1, (n - 1)[..., None])[..., 0]
        ac = torch.minimum(torch.maximum(a, lo), hi)
        il, x = polar_index(pol, t, ac)
        sx = ac - torch.gather(x, -1, il[..., None])[..., 0]
        cd_t = horner(pol.ccd, t, il, sx)
        cm_t = torch.where(pol.has_cm.long()[t] != 0, horner(pol.ccm, t, il, sx), 0.0)
        lin = kind == 0
        return torch.where(lin, pol.cd0[idx], cd_t), torch.where(lin, pol.cm0[idx], cm_t)

    # ----------------------------------------------------------------------- nonlinear lifting line
    def nl_residual(W, g, c, nv, sv, pol, idx, rule, s0):
        # Residual R_i = 2 G - c |W_s| Cl(alpha_s) of the strips (the
        # equations of ventorum.aero.section_speed). A strip of the onset-speed
        # rule (rule != 0) has the chordwise speed s0. None: no strip has it.
        w_n = _dot(W, nv)
        w_s = _dot(W, sv) if rule is None else torch.where(rule != 0, s0, _dot(W, sv))
        cl, _ = polar_cl(pol, idx, torch.atan2(w_n, w_s))
        return 2.0 * g - c * torch.sqrt(w_n * w_n + w_s * w_s) * cl

    @_torch_kernel
    def nl_state(dim, W, g, chord, nrm, axis, pol, rule, s0, R, alpha, c_n, c_s, d2):
        # The state of strip i of case k (see the Warp kernel nl_state).
        K, n = int(dim[0]), int(dim[1])
        with torch.no_grad():
            idx = torch.arange(n, device=W.device)[None, :].expand(K, n)
            w_n = _dot(W, nrm[None])
            marked = None if rule is None else rule != 0
            w_s = _dot(W, axis[None])
            if marked is not None:
                w_s = torch.where(marked, s0, w_s)
            speed = torch.sqrt(w_n * w_n + w_s * w_s)
            al = torch.atan2(w_n, w_s)
            cl, dcl = polar_cl(pol, idx, al)
            lift = chord[None] * speed * cl
            alpha.copy_(al)
            R.copy_(2.0 * g - lift)
            fac = chord[None] / torch.clamp(speed, min=1e-300)
            c_n.copy_(fac * (cl * w_n + dcl * w_s))
            c_s_value = fac * (cl * w_s - dcl * w_n)
            c_s.copy_(c_s_value if marked is None else torch.where(marked, 0.0, c_s_value))
            d2.copy_(0.5 * lift - g)

    @_torch_kernel
    def nl_reduce(dim, R, scale, tol, first, accepted, active0, conv, active, f0, res):
        # Merit 0.5 sum (R / (V c))^2, residual max |R| / (V c) (a NaN
        # residual is infinite), and the flags converged and still iterating.
        with torch.no_grad():
            q = R / scale
            f0.copy_(0.5 * (q * q).sum(1))
            aq = torch.where(torch.isnan(q), torch.full_like(q, math.inf), q.abs())
            r = aq.max(dim=1).values if q.shape[1] else torch.zeros_like(f0)
            res.copy_(r)
            if first:
                c = r < tol
                conv.copy_(c.to(conv.dtype))
                active.copy_(((~c) & (active0 != 0)).to(active.dtype))
            else:
                acc = accepted != 0
                newc = (conv != 0) | (acc & (r < tol))
                conv.copy_(newc.to(conv.dtype))
                active.copy_((acc & ~newc).to(active.dtype))

    @_torch_kernel
    def nl_update(dim, mer, f0, lam, sel, n_ls, has_step, active, step, d2, U1, U2, g, W, accepted, iters):
        # The first trial of case k that the rules of solve_llt_nonlinear
        # accept, and the new circulation and velocity of its strips.
        with torch.no_grad():
            L = mer.shape[1]
            ls = torch.arange(L, device=mer.device) < int(n_ls)
            f = f0[:, None]
            acc_ls = (has_step[:, None] != 0) & (mer <= (1.0 - 1.0e-4 * lam[None, :]) * f)
            acc_fp = mer < f
            acc = torch.where(ls[None, :], acc_ls, acc_fp) & (active[:, None] != 0)
            ok = acc.any(dim=1)
            first = torch.argmax(acc.to(torch.int32), dim=1)
            lam_f = lam[first]
            sel_f = sel.long()[first]
            t_step = torch.where(ok & (sel_f == 0), lam_f, 0.0)
            t_fp = torch.where(ok & (sel_f != 0), lam_f, 0.0)
            okc = ok[:, None]
            g.copy_(torch.where(okc, g + t_step[:, None] * step + t_fp[:, None] * d2, g))
            W.copy_(torch.where(okc[..., None], W + t_step[:, None, None] * U1 + t_fp[:, None, None] * U2, W))
            accepted.copy_(ok.to(accepted.dtype))
            iters.add_((active != 0).to(iters.dtype))

    @_torch_kernel
    def nl_trials(dim, W0, U1, U2, g, d1, d2, lam, sel, chord, nrm, axis, scale, pol, rule, s0, rr):
        # Squared scaled residual of strip i at the trial point l of case k.
        # The polar tables are copied for each trial point and strip.
        K, L, n = int(dim[0]), int(dim[1]), int(dim[2])
        t = lam[None, :, None]
        newton = (sel.long() == 0)[None, :, None]

        def block(k0, k1):
            c = slice(k0, k1)
            Wt = W0[c, None] + t[..., None] * torch.where(newton[..., None], U1[c, None], U2[c, None])
            gt = g[c, None] + t * torch.where(newton, d1[c, None], d2[c, None])
            idx = torch.arange(n, device=W0.device)[None, None, :].expand(k1 - k0, L, n)
            sc = scale[c, None, :]
            r = nl_residual(Wt, gt, chord[None, None], nrm[None, None], axis[None, None], pol, idx,
                            None if rule is None else rule[c, None], None if s0 is None else s0[c, None]) / sc
            rr[c].copy_(r * r)

        with torch.no_grad():
            _in_blocks(K, K, block)

    @_torch_kernel
    def nl_merit(dim, rr, merit):
        # Merit 0.5 sum_i (R_i / (V_i c_i))^2 of the trial point l of case k.
        with torch.no_grad():
            merit.copy_(0.5 * rr.sum(2))

    @_torch_kernel
    def nl_jacobian(dim, cases, AnT, AsT, c_n, c_s, JT):
        # Transposed Jacobian of the case cases[c] (see the Warp kernel nl_jacobian).
        # Folded matrices are 2-D (K n, n), row k n + j (see the Warp make_tensor).
        m, n = int(dim[0]), int(dim[1])
        if m == 0:
            return
        if AnT.dim() == 2:
            AnT = AnT.reshape(-1, n, n)
            AsT = AsT.reshape(-1, n, n)
            JT = JT.reshape(-1, n, n)

        def block(c0, c1):
            ks = cases[c0:c1].long()
            v = -(c_n[ks].to(T)[:, None, :] * AnT[ks] + c_s[ks].to(T)[:, None, :] * AsT[ks])
            v.diagonal(dim1=1, dim2=2).add_(2.0)
            JT[c0:c1] = v

        with torch.no_grad():
            _in_blocks(m, max(1, BLOCK_BYTES // max(1, n * n * 3 * AnT.element_size())), block)

    # ----------------------------------------------------------------------- loads
    def _strip_loads(dim, G, vmid, vla, vlb, use_leg, D, V, rho, omega, rp, lvec, mid, lega, legb, nla, nlb,
                     lmida, lmidb, n_c, chord, width, nrm, cdir, dl, qc, a0, aL0, ae_in, has_ae, pol, pgb, wn,
                     segl, span, sforce, part, use_aft, vlc, vld, legc, legd, nlc, nld, lmidc, lmidd, GL, qd,
                     cax, ckc, ckf, washed=0, qc_wash=None, aft_wash=None):
        # The loads of strip s of case k (the equations of compute_loads_batch);
        # omega None: without body rates. qd (K, n_s) is 1/2 rho |W|^2 [Pa]
        # of the profile drag (ventorum.gpu.engine.drag_pressure).
        K, n_s = int(dim[0]), int(dim[1])
        n_c = int(n_c)
        dev = G.device
        with torch.no_grad():
            rp = _as_vec(rp, dev)
            d = D[:, None, :]
            Vk = V
            rk = rho
            Vd = (Vk[:, None] * D)[:, None, :]                       # (K, 1, 3)
            rkg = (rk[:, None] * G)[..., None]                       # (K, n_p, 1)
            rkgl = (rk[:, None] * GL)[..., None]

            def onset(points):
                if omega is None:
                    return Vd
                return Vd - _cross(omega[:, None, :], points[None] - rp)

            Fp = rkg * _cross(onset(mid) + vmid, lvec[None])
            M = _cross(mid[None] - rp, Fp)
            if use_leg:
                def leg(vl, nl, legv, lmid):
                    va = onset(lmid) + vl
                    va = va - _dot(va, nl[None])[..., None] * nl[None]
                    Fa = rkgl * _cross(va, legv[None])
                    return Fa, _cross(lmid[None] - rp, Fa)

                Fa, Ma = leg(vla, nla, lega, lmida)
                Fb, Mb = leg(vlb, nlb, legb, lmidb)
                M = M + Ma + Mb
                Fp = Fp + Fa + Fb
                if use_aft:
                    Fc, Mc = leg(vlc, nlc, legc, lmidc)
                    Fd, Md = leg(vld, nld, legd, lmidd)
                    M = M + Mc + Md
                    Fp = Fp + Fc + Fd
            F = Fp.reshape(K, n_s, n_c, 3).sum(2)
            M = M.reshape(K, n_s, n_c, 3).sum(2)
            sg = G.reshape(K, n_s, n_c).sum(2)
            c = chord[None]
            w = width[None]
            sidx = torch.arange(n_s, device=dev)[None, :].expand(K, n_s)
            # The chord axis of the geometric angle (see the Warp function geometric_angle).
            axis = section_axis(cdir, dl) if int(has_ae) == 2 else cdir
            if omega is None:
                cl = 2.0 * sg / (Vk[:, None] * c)
                ag = torch.atan2(_dot(nrm[None], d), _dot(axis[None], d))
            else:
                u_qc = onset(qc)
                if washed:
                    u_qc = u_qc + qc_wash
                speed = torch.linalg.vector_norm(u_qc, dim=-1)
                cl = 2.0 * sg / (speed * c)
                p34 = qc + 0.5 * chord[:, None] * cdir
                u34 = onset(p34)
                if washed:
                    u34 = u34 + aft_wash
                ag = torch.atan2(_dot(nrm[None], u34), _dot(axis[None], u34))
            ae = aL0[None] + cl / (torch.clamp(a0[None], min=1e-9) / pgb)
            if has_ae:
                ae = ae_in
            cd, cm_sec = polar_cd_cm(pol, sidx, ae)
            # Couple coefficient on the dynamic pressure of Cl (see the Warp function section_couple).
            cm0 = polar_cd_cm(pol, sidx, pol.aL0[sidx])[1]
            one = torch.ones_like(cm_sec)
            beta = torch.where(pol.kind.long()[sidx] == 0, pgb * one, one)
            onset_dir = d if omega is None else u_qc
            across = dl - _dot(dl, cdir)[..., None] * cdir
            plane = onset_dir - dl[None] * (_dot(onset_dir, across[None]) / _dot(across, across)[None])[..., None]
            ratio2 = _dot(plane, plane) / torch.clamp(_dot(onset_dir, onset_dir), min=1e-300)
            cm_sec = (cm_sec / beta - ckc[None] * (cm0 / beta) + ckf[None] / beta) * torch.clamp(ratio2, min=1e-18)
            if omega is None:
                q = (0.5 * rk * Vk * Vk)[:, None]
                d_loc = d.expand(K, n_s, 3)
            else:
                d_loc = u_qc / torch.clamp(speed, min=1e-300)[..., None]
                q = 0.5 * rk[:, None] * speed * speed
            Dp = qd * c * w * cd
            Fprof = Dp[..., None] * d_loc
            M = M + _cross(qc[None] - rp, Fprof)
            # The couple turns normal to the onset (the Warp function couple_parts): along cax + chordwise cdir.
            along, chordwise = couple_axis_parts(cdir, dl, onset_dir, torch)
            couple_axis = cax[None] * along[..., None] + cdir[None] * chordwise[..., None]
            M = M + (q * c * c * w * cm_sec)[..., None] * couple_axis
            cm_sec = cm_sec * along
            if omega is not None and n_c == 1:
                # The pitch damping of one chordwise panel acts about the axis normal to the onset.
                slope = -_dot(nrm[None], _cross(omega[:, None, :], cdir[None]))
                damp = -0.39269908169872414 * slope * c / (pgb * torch.linalg.vector_norm(u34, dim=-1))
                nl = _cross(d_loc, dl[None])
                nl = nl / torch.clamp(torch.linalg.vector_norm(nl, dim=-1), min=1e-300)[..., None]
                ax = _cross(nl, d_loc)
                ax = ax / torch.clamp(torch.linalg.vector_norm(ax, dim=-1), min=1e-300)[..., None]
                M = M + (q * c * c * w * damp)[..., None] * ax
                cm_sec = cm_sec + damp
            di = sg * wn * segl
            span[:, 0] = sg
            span[:, 1] = cl
            span[:, 2] = -di / ((Vk * Vk)[:, None] * c * w)
            span[:, 3] = cd
            span[:, 4] = ae
            span[:, 5] = ag - ae
            span[:, 6] = rk[:, None] * Vk[:, None] * sg
            span[:, 7] = cm_sec
            sforce.copy_(F)
            part[..., 0:3] = F
            part[..., 3:6] = M
            part[..., 6:9] = Fprof
            part[..., 9] = Dp
            part[..., 10] = di
            part[..., 11] = (cd != 0.0).to(_F64)

    @_torch_kernel
    def loads_strip(dim, G, vmid, vla, vlb, use_leg, D, V, rho, rp, lvec, mid, lega, legb, nla, nlb, lmida, lmidb,
                    n_c, chord, width, nrm, cdir, dl, qc, a0, aL0, ae_in, has_ae, pol, pgb, wn, segl, span, sforce,
                    part, use_aft, vlc, vld, legc, legd, nlc, nld, lmidc, lmidd, GL, qd, cax, ckc, ckf):
        # The loads of strip s of case k (see the Warp kernel loads_strip).
        _strip_loads(dim, G, vmid, vla, vlb, use_leg, D, V, rho, None, rp, lvec, mid, lega, legb, nla, nlb, lmida,
                     lmidb, n_c, chord, width, nrm, cdir, dl, qc, a0, aL0, ae_in, has_ae, pol, pgb, wn, segl, span,
                     sforce, part, use_aft, vlc, vld, legc, legd, nlc, nld, lmidc, lmidd, GL, qd, cax, ckc, ckf)

    @_torch_kernel
    def loads_strip_rates(dim, G, vmid, vla, vlb, use_leg, D, V, rho, omega, rp, lvec, mid, lega, legb, nla, nlb,
                          lmida, lmidb, n_c, chord, width, nrm, cdir, dl, qc, a0, aL0, ae_in, has_ae, pol, pgb, wn,
                          segl, span, sforce, part, use_aft, vlc, vld, legc, legd, nlc, nld, lmidc, lmidd, GL, qd,
                          washed, qc_wash, aft_wash, cax, ckc, ckf):
        # The loads of strip s of case k with body rates (see the Warp kernel loads_strip_rates).
        _strip_loads(dim, G, vmid, vla, vlb, use_leg, D, V, rho, omega, rp, lvec, mid, lega, legb, nla, nlb, lmida,
                     lmidb, n_c, chord, width, nrm, cdir, dl, qc, a0, aL0, ae_in, has_ae, pol, pgb, wn, segl, span,
                     sforce, part, use_aft, vlc, vld, legc, legd, nlc, nld, lmidc, lmidd, GL, qd,
                     cax, ckc, ckf, washed=washed, qc_wash=qc_wash, aft_wash=aft_wash)

    def _sign_change_run(gam, edge, s0, s1, gmax):
        # Longest run of consecutive sign changes of the strip-to-strip step
        # of the circulation on strips s0..s1 (K,), with the scale gmax (K,).
        dg = gam[:, s0 + 1:s1] - gam[:, s0:s1 - 1]                  # (K, n - 1)
        tol = (1e-6 * torch.clamp(gmax, min=1e-300))[:, None]
        sgn = (dg > tol).to(torch.int64) - (dg < -tol).to(torch.int64)
        sgn = torch.where(edge[s0:s1 - 1][None, :] != 0, 0, sgn)
        last = torch.cat([torch.zeros_like(sgn[:, :1]), sgn[:, :-1]], dim=1)
        change = (sgn != 0) & (last != 0) & (sgn != last)
        # cnt[t] = number of consecutive changes that end at step t.
        pos = torch.arange(change.shape[1], device=gam.device)[None, :].expand_as(change)
        reset = torch.where(change, torch.full_like(pos, -1), pos)
        last_reset = torch.cummax(reset, dim=1).values
        cnt = torch.where(change, pos - last_reset, 0)
        return cnt.max(dim=1).values if cnt.shape[1] else torch.zeros(gam.shape[0], dtype=torch.int64,
                                                                         device=gam.device)

    @_torch_kernel
    def loads_totals(dim, part, D, V, rho, alpha, S_ref, b_ref, c_ref, span, surf0, surf1, edge, out):
        # Totals of case k, the coefficients of compute_loads_batch, and the
        # statistics of the trust score (see the Warp kernel loads_totals).
        K = int(dim[0])
        dev = part.device
        S_ref, b_ref, c_ref = float(S_ref), float(b_ref), float(c_ref)
        with torch.no_grad():
            F = part[..., 0:3].sum(1)
            M = part[..., 3:6].sum(1)
            Fp = part[..., 6:9].sum(1)
            Dp = part[..., 9].sum(1)
            Di = part[..., 10].sum(1)
            hp = torch.clamp(part[..., 11].max(dim=1).values, min=0.0) if part.shape[1] else torch.zeros_like(Dp)
            qS = 0.5 * rho * V * V * S_ref
            sa, ca = torch.sin(alpha), torch.cos(alpha)
            L_dir = torch.stack([-sa, torch.zeros_like(sa), ca], dim=-1)
            S_dir = _cross(L_dir, D)
            AR = b_ref * b_ref / S_ref
            Ft = F + Fp
            CL = _dot(Ft, L_dir) / qS
            CDi = (-0.5 * rho * Di) / qS
            CDp = Dp / qS
            e = torch.where(CDi > 1e-12, CL * CL / (math.pi * AR * torch.where(CDi > 1e-12, CDi, 1.0)),
                            torch.full_like(CL, math.nan))
            out[:, 0] = CL
            out[:, 1] = CDi
            out[:, 2] = CDp
            out[:, 3] = CDi + hp * CDp
            out[:, 4] = e
            out[:, 5] = -M[:, 0] / (qS * b_ref)
            out[:, 6] = M[:, 1] / (qS * c_ref)
            out[:, 7] = -M[:, 2] / (qS * b_ref)
            out[:, 8] = _dot(Ft, S_dir) / qS
            out[:, 9] = _dot(F, D) / qS
            out[:, 10] = hp
            out[:, 11] = AR
            out[:, 12:15] = Ft
            out[:, 15:18] = M
            s0s = surf0.cpu().tolist()
            s1s = surf1.cpu().tolist()
            gam = span[:, 0]
            finite = torch.ones(K, dtype=_F64, device=dev)
            mcl = torch.zeros(K, dtype=_F64, device=dev)
            mae = torch.zeros(K, dtype=_F64, device=dev)
            n_run = torch.zeros(K, dtype=torch.int64, device=dev)
            cmax = torch.zeros(K, dtype=_F64, device=dev)
            cfin = torch.ones(K, dtype=torch.bool, device=dev)
            for s0, s1 in zip(s0s, s1s):
                if s1 > s0:
                    ga = gam[:, s0:s1].abs()
                    cfin &= torch.isfinite(ga).all(dim=1)
                    cmax = torch.maximum(cmax, torch.nan_to_num(ga, nan=0.0).max(dim=1).values)
            use_c = cfin & (cmax > 0.0)
            for s0, s1 in zip(s0s, s1s):
                if s1 <= s0:
                    continue
                blk = span[:, :, s0:s1]
                finite = torch.where(torch.isfinite(blk).all(dim=2).all(dim=1), finite, 0.0)
                mcl = torch.maximum(mcl, torch.nan_to_num(blk[:, 1].abs(), nan=0.0).max(dim=1).values)
                mae = torch.maximum(mae, torch.nan_to_num(blk[:, 4].abs(), nan=0.0).max(dim=1).values)
                gmax = torch.nan_to_num(blk[:, 0].abs(), nan=0.0).max(dim=1).values
                quiet = use_c & (gmax < 1e-6 * cmax)
                gmax = torch.where(use_c, cmax, gmax)
                if s1 - s0 >= 4:
                    run = _sign_change_run(gam, edge, s0, s1, gmax)
                    n_run = torch.maximum(n_run, torch.where(quiet, 0, run))
            out[:, 18] = finite
            out[:, 19] = mcl
            out[:, 20] = mae * 57.29577951308232
            out[:, 21] = n_run.to(_F64)

    # ----------------------------------------------------------------------- dense algebra
    @_torch_kernel
    def residual(dim, MT, x, b, diag, mode, out):
        # r = b - A x for A = M (mode 0) or A = diag(diag) - M (mode 1), with a
        # float64 accumulator; MT is the transpose of M. A folded MT is 2-D
        # (K n, n), row k n + j (see the Warp kernel make_tensor).
        K, n = int(dim[0]), int(dim[1])
        if MT.dim() == 2:
            MT = MT.reshape(K, n, n)

        def block(k0, k1):
            acc = torch.einsum("kji,kj->ki", MT[k0:k1].to(_F64), x[k0:k1])
            if int(mode) == 0:
                out[k0:k1] = b[k0:k1] - acc
            else:
                out[k0:k1] = b[k0:k1] - (diag[k0:k1] * x[k0:k1] - acc)

        with torch.no_grad():
            _in_blocks(K, max(1, BLOCK_BYTES // max(1, n * n * 8)), block)

    @_torch_kernel
    def contract(dim, VtT, g, out):
        # out[k, i] = sum_j Vt[k, i, j] g[k, j] with a float64 accumulator.
        # A folded VtT is 2-D (K n, n, 3), row k n + j (see the Warp kernel).
        K, n = int(dim[0]), int(dim[1])
        if VtT.dim() == 3:
            VtT = VtT.reshape(K, n, n, 3)

        def block(k0, k1):
            out[k0:k1] = torch.einsum("kjic,kj->kic", VtT[k0:k1].to(_F64), g[k0:k1])

        with torch.no_grad():
            _in_blocks(K, max(1, BLOCK_BYTES // max(1, VtT.shape[1] * n * 3 * 8)), block)

    @_torch_kernel
    def contract2(dim, VtT, g1, g2, out1, out2):
        # The contraction of contract for two vectors.
        K, n = int(dim[0]), int(dim[1])
        if VtT.dim() == 3:
            VtT = VtT.reshape(K, n, n, 3)

        def block(k0, k1):
            V64 = VtT[k0:k1].to(_F64)
            out1[k0:k1] = torch.einsum("kjic,kj->kic", V64, g1[k0:k1])
            out2[k0:k1] = torch.einsum("kjic,kj->kic", V64, g2[k0:k1])

        with torch.no_grad():
            _in_blocks(K, max(1, BLOCK_BYTES // max(1, VtT.shape[1] * n * 3 * 8)), block)

    # ----------------------------------------------------------------------- Trefftz plane
    @_torch_kernel
    def trefftz(dim, Qh, Ql, Q, QN, PVh, PVl, PV, GV, D, rc2, sgroup, tgroup, trc2, use_tg, out):
        # Normal wash at Trefftz point i of case k from the 2-D point vortices
        # PV[k, :] with the circulation GV[k, :] about the wake direction D[k].
        K, m = int(dim[0]), int(dim[1])
        nv = int(GV.shape[1])
        dev = Q.device
        with torch.no_grad():
            budget = pair_budget(dev)
            for k0 in range(K):
                mc = max(1, min(m, budget // max(1, nv)))
                for i0 in range(0, m, mc):
                    i1 = min(m, i0 + mc)
                    r = (Q[k0, i0:i1, None, :] - PV[k0, None, :, :]).to(T)       # (mc, nv, 3)
                    c2 = rc2[None, :]
                    if use_tg:
                        other = tgroup[i0:i1, None] != sgroup[None, :]
                        c2 = c2 + torch.where(other, trc2[i0:i1, None], torch.zeros((), dtype=T, device=dev))
                    w = _INV_2PI * _dot(_cross(D[k0][None, None, :], r), QN[k0, i0:i1, None, :]) / (_dot(r, r) + c2)
                    out[k0, i0:i1] = (w.to(_F64) * GV[k0][None, :]).sum(1)

    @_torch_kernel
    def case_te(dim, *inputs):
        # The float32 pair data of the Warp kernels: not used by this backend.
        return None

    @_torch_kernel
    def case_points(dim, *inputs):
        # The float32 pair data of the Warp kernels: not used by this backend.
        return None

    @_torch_kernel
    def trefftz_prep(dim, WD, te_l, te_r, cp_frac, GK, GO, n_img, sg, eval_pos, Q, Qh, Ql, QN, seg_len, PV, PVh, PVl,
                     GV, Dn):
        # The Trefftz-plane geometry of strip s for case k (see the Warp kernel trefftz_prep).
        n_s = int(dim[1])
        with torch.no_grad():
            d = WD / torch.linalg.vector_norm(WD, dim=-1, keepdim=True)          # (K, 3)
            dd = d[:, None, :]
            pl = te_l[None] - _dot(te_l[None], dd)[..., None] * dd
            pr = te_r[None] - _dot(te_r[None], dd)[..., None] * dd
            sv = pr - pl
            seg_len.copy_(torch.linalg.vector_norm(sv, dim=-1))
            PV[:, :n_s] = pr
            PV[:, n_s:2 * n_s] = pl
            GV[:, :n_s] = sg
            GV[:, n_s:2 * n_s] = -sg
            if n_img:
                gk = GK[:, None, :]
                go = GO[:, None]
                for e, t in enumerate((te_r, te_l)):
                    refl = _mirror_points(t[None], gk, go)
                    pi = refl - _dot(refl, dd)[..., None] * dd
                    c0 = 2 * n_s + e * n_s
                    PV[:, c0:c0 + n_s] = pi
                    GV[:, c0:c0 + n_s] = -sg if e == 0 else sg
            pos = eval_pos.long()
            sel = torch.nonzero(pos >= 0).flatten()
            if sel.numel():
                q = pl[:, sel] + cp_frac[sel][None, :, None] * sv[:, sel]
                qn = _cross(dd, sv[:, sel])
                qn = qn / torch.clamp(torch.linalg.vector_norm(qn, dim=-1), min=1e-300)[..., None]
                Q[:, pos[sel]] = q
                QN[:, pos[sel]] = qn.to(QN.dtype)
            Dn.copy_(d.to(Dn.dtype))

    @_torch_kernel
    def llt_rhs(dim, D, V, direction, chord, a0, diag, rhs, vinf):
        # The terms of the linear lifting line of strip i for case k (solve_llt_linear).
        with torch.no_grad():
            vinf.copy_(V[:, None] * D)
            diag.copy_((2.0 / (a0 * chord))[None])
            rhs.copy_(_dot(vinf[:, None, :], direction[None]))

    @_torch_kernel
    def llt_rhs_rates(dim, D, V, omega, rp, p34, direction, chord, a0, diag, rhs, onset):
        # The terms of the linear lifting line of strip i for case k with body rates.
        with torch.no_grad():
            rp = _as_vec(rp, D.device)
            onset.copy_((V[:, None] * D)[:, None, :] - _cross(omega[:, None, :], (p34 - rp)[None]))
            diag.copy_((2.0 / (a0 * chord))[None])
            rhs.copy_(_dot(onset, direction[None]))

    vec = VEC3D if precision == "float64" else VEC3F
    # The folded variants: the kernels accept the 2-D (K n, n) matrices and
    # reshape them (the case axis fold of ventorum.gpu.engine).
    fold = SimpleNamespace(tensors={2: tensors[2]}, contract=contract, contract2=contract2,
                           nl_jacobian=nl_jacobian, residual=residual, normals={2: normals[2]},
                           wake_table=wake_table, normal_from_table=normal_from_table)
    return SimpleNamespace(T=precision, vec=vec, precision=precision, backend="torch", torch_dtype=T,
                           Sources=Sources, Points=Points, Cases=Cases, Polars=Polars, fold=fold,
                           tensors=tensors, normals=normals, induced=induced, contract=contract, residual=residual,
                           fixed_points=fixed_points, induced_wakes=induced_wakes, induced_img_fixed=induced_img_fixed,
                           nl_state=nl_state, nl_trials=nl_trials, nl_jacobian=nl_jacobian,
                           nl_reduce=nl_reduce, nl_update=nl_update, contract2=contract2, nl_merit=nl_merit,
                           wake_table=wake_table, normal_from_table=normal_from_table,
                           loads_strip=loads_strip, loads_strip_rates=loads_strip_rates, loads_totals=loads_totals,
                           trefftz=trefftz, case_te=case_te, case_points=case_points, trefftz_prep=trefftz_prep,
                           llt_rhs=llt_rhs, llt_rhs_rates=llt_rhs_rates,
                           # The filament functions (the ring kernels of ventorum.gpu.ring_kernels_torch use them).
                           seg=seg, ray=ray)
