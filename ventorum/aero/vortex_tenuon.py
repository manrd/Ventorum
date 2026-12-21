# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Optional Tenuon C++20/OpenMP/AVX2 CPU backend for bent-horseshoe vortex kernels.

This module implements the same interface and sign conventions as
:mod:`ventorum.aero.vortex_torch` using fused domain-neutral open-polyline and
2-D projected Biot-Savart operators from ``tenuon.ops``.

Tenuon is optional and loads on the first call of a kernel (see
:mod:`ventorum.utils.tenuon`).

Notes
-----
* Finite segments and semi-infinite rays use ``regularization="finite_scully"``.
* Cross-group target cores, shared vertex norms, and column scatter run in a
  single pass inside Tenuon C++/AVX2 kernels.
* Chained trailing legs (``leg_next``) evaluate the bound segment separately
  and pass the aft trailing polyline with forward-accumulated weights (eval) or
  suffix-folded columns (matrix / tensor).
* :func:`trefftz_normalwash_kernel` calls ``tenuon._tenuon.biot_savart_2d_proj_into``.

References
----------
* J. Katz and A. Plotkin, "Low-Speed Aerodynamics", 2nd ed., Cambridge
  University Press, 2001.
* M. P. Scully, "Computation of helicopter rotor wake geometry and its
  influence on rotor harmonic airloads", ASRL TR 178-1, MIT, 1975.
"""

from __future__ import annotations

import numpy as np

from ventorum.utils import tenuon as _tp

_F64 = np.dtype(np.float64)
_I32 = np.dtype(np.int32)
_I64 = np.dtype(np.int64)

__all__ = [
    "induced_velocity_kernel",
    "normal_influence_kernel",
    "polyline_diff_eval_kernel",
    "polyline_diff_tensor_kernel",
    "trefftz_normalwash_kernel",
    "velocity_tensor_kernel",
]


def _require_tenuon() -> None:
    """Raise ``RuntimeError`` when the optional tenuon package is not available."""
    _tp.require()


def _f64_c(arr: np.ndarray) -> np.ndarray:
    """Return a C-contiguous float64 array (Tenuon accepts read-only ndarrays)."""
    if type(arr) is np.ndarray and arr.dtype == _F64 and arr.flags.c_contiguous:
        return arr
    return np.ascontiguousarray(arr, dtype=_F64)


def _i64_c(arr: np.ndarray) -> np.ndarray:
    """Return a C-contiguous int64 array (zero-copy when already int64 C-contiguous)."""
    if type(arr) is np.ndarray and arr.dtype == _I64 and arr.flags.c_contiguous:
        return arr
    return np.ascontiguousarray(arr, dtype=_I64)


def _i32_or_i64_c(arr: np.ndarray) -> np.ndarray:
    """Pass contiguous int32/int64 arrays zero-copy; coerce otherwise to int64."""
    if type(arr) is np.ndarray and arr.flags.c_contiguous and (arr.dtype == _I64 or arr.dtype == _I32):
        return arr
    return np.ascontiguousarray(arr, dtype=_I64)


def _build_polyline_tuple(a, b, a_te, b_te, a_kink, b_kink, a_end, b_end) -> tuple[np.ndarray, ...]:
    """Return ordered vertex array tuple without allocating a stacked copy."""
    if a_kink is None:
        return (a_te, a, b, b_te)
    ae = a_te if a_end is None else _f64_c(a_end)
    be = b_te if b_end is None else _f64_c(b_end)
    return (ae, _f64_c(a_kink), a, b, _f64_c(b_kink), be)


def _core_kwargs(src_group, tg_group, tg_rc2, use_tg: bool) -> dict:
    """Build optional cross-group regularization keyword arguments."""
    if not use_tg:
        return {"use_cross_group": False}
    return {
        "src_group": _i32_or_i64_c(src_group),
        "target_group": _i32_or_i64_c(tg_group),
        "target_rc2": _f64_c(tg_rc2),
        "use_cross_group": True,
    }


def _chain_weights(g_src: np.ndarray, leg_next) -> np.ndarray:
    """Accumulate effective weights forward along chained trailing legs."""
    nxt = np.asarray(leg_next) != 0
    g_chain = np.array(g_src, dtype=np.float64, copy=True)
    for j in range(g_chain.size - 1):
        if nxt[j]:
            g_chain[j + 1] += g_chain[j]
    return g_chain


def _own_leg_vertices(ac, bc, atec, btec, ak, bk, ae, be, kink):
    """Return own-leg vertex tuples of the left and right legs for the chain branch."""
    if kink:
        return (ae, _f64_c(ak), ac), (bc, _f64_c(bk), be)
    return (atec, ac), (bc, btec)


def induced_velocity_kernel(
    P,
    a,
    b,
    a_te,
    b_te,
    d,
    rc2_src,
    src_group,
    g_src,
    tg_group,
    tg_rc2,
    use_tg,
    parts=0,
    a_kink=None,
    b_kink=None,
    a_end=None,
    b_end=None,
    leg_next=None,
) -> np.ndarray:
    """Return total induced velocity [m/s] for source strengths *g_src* using Tenuon."""
    _require_tenuon()
    tops = _tp.ops()
    Pc = _f64_c(P)
    m = Pc.shape[0]
    if m == 0:
        return np.empty((0, 3), dtype=np.float64)
    ac, bc, atec, btec, dc = _f64_c(a), _f64_c(b), _f64_c(a_te), _f64_c(b_te), _f64_c(d)
    rc2c = _f64_c(rc2_src)
    gc = _f64_c(g_src)
    inc_seg = parts != 2
    inc_ray = parts != 1
    ckw = _core_kwargs(src_group, tg_group, tg_rc2, bool(use_tg))

    if parts == 2:
        return tops.biot_savart_open_polyline_eval(
            Pc, (atec, btec), ray_dir=dc, strength=gc, rc2=rc2c,
            include_segments=False, include_rays=True, regularization="finite_scully", **ckw,
        )
    if leg_next is None:
        verts = _build_polyline_tuple(ac, bc, atec, btec, a_kink, b_kink, None, None)
        return tops.biot_savart_open_polyline_eval(
            Pc,
            verts,
            ray_dir=dc if inc_ray else None,
            strength=gc,
            rc2=rc2c,
            include_segments=inc_seg,
            include_rays=inc_ray,
            regularization="finite_scully",
            **ckw,
        )

    # Chained legs: bound segment uses g_src; aft legs use forward-accumulated g_chain.
    g_chain = _chain_weights(gc, leg_next)
    ae = atec if a_end is None else _f64_c(a_end)
    be = btec if b_end is None else _f64_c(b_end)
    left, right = _own_leg_vertices(ac, bc, atec, btec, a_kink, b_kink, ae, be, a_kink is not None)
    v = tops.biot_savart_open_polyline_eval(
        Pc, (ac, bc), strength=gc, rc2=rc2c,
        include_segments=True, include_rays=False, regularization="finite_scully", **ckw,
    )
    v += tops.biot_savart_open_polyline_eval(
        Pc, left, strength=g_chain, rc2=rc2c,
        include_segments=True, include_rays=False, regularization="finite_scully", **ckw,
    )
    v += tops.biot_savart_open_polyline_eval(
        Pc, right, strength=g_chain, rc2=rc2c,
        include_segments=True, include_rays=False, regularization="finite_scully", **ckw,
    )
    if inc_ray:
        v += tops.biot_savart_open_polyline_eval(
            Pc, (atec, btec), ray_dir=dc, strength=gc, rc2=rc2c,
            include_segments=False, include_rays=True, regularization="finite_scully", **ckw,
        )
    return v


def normal_influence_kernel(
    P,
    normals,
    a,
    b,
    a_te,
    b_te,
    d,
    rc2_src,
    src_group,
    sign,
    column,
    n_unknowns,
    tg_group,
    tg_rc2,
    use_tg,
    parts=0,
    a_kink=None,
    b_kink=None,
    a_end=None,
    b_end=None,
    leg_next=None,
) -> np.ndarray:
    """Return the normal-velocity influence matrix [1/m] using Tenuon."""
    _require_tenuon()
    tops = _tp.ops()
    Pc = _f64_c(P)
    m = Pc.shape[0]
    if m == 0:
        return np.empty((0, int(n_unknowns)), dtype=np.float64)
    Nc = _f64_c(normals)
    ac, bc, atec, btec, dc = _f64_c(a), _f64_c(b), _f64_c(a_te), _f64_c(b_te), _f64_c(d)
    rc2c = _f64_c(rc2_src)
    signc = _f64_c(sign)
    col_idx = _i32_or_i64_c(column)
    inc_seg = parts != 2
    inc_ray = parts != 1
    ckw = _core_kwargs(src_group, tg_group, tg_rc2, bool(use_tg))

    if parts == 2:
        return tops.biot_savart_open_polyline_matrix(
            Pc, Nc, (atec, btec), ray_dir=dc, scale=signc, rc2=rc2c,
            col_index=col_idx, n_cols=int(n_unknowns),
            include_segments=False, include_rays=True, regularization="finite_scully", **ckw,
        )
    if leg_next is None:
        verts = _build_polyline_tuple(ac, bc, atec, btec, a_kink, b_kink, None, None)
        return tops.biot_savart_open_polyline_matrix(
            Pc,
            Nc,
            verts,
            ray_dir=dc if inc_ray else None,
            scale=signc,
            rc2=rc2c,
            col_index=col_idx,
            n_cols=int(n_unknowns),
            include_segments=inc_seg,
            include_rays=inc_ray,
            regularization="finite_scully",
            **ckw,
        )

    from ventorum.aero.vortex import _fold_columns, chain_suffix

    ae = atec if a_end is None else _f64_c(a_end)
    be = btec if b_end is None else _f64_c(b_end)
    left, right = _own_leg_vertices(ac, bc, atec, btec, a_kink, b_kink, ae, be, a_kink is not None)
    own = tops.biot_savart_open_polyline_matrix(
        Pc, Nc, left, rc2=rc2c, include_segments=True, include_rays=False,
        regularization="finite_scully", **ckw,
    )
    own += tops.biot_savart_open_polyline_matrix(
        Pc, Nc, right, rc2=rc2c, include_segments=True, include_rays=False,
        regularization="finite_scully", **ckw,
    )
    own += chain_suffix(own, np.asarray(leg_next) != 0, axis=1)
    mat = own + tops.biot_savart_open_polyline_matrix(
        Pc, Nc, (ac, bc), rc2=rc2c, include_segments=True, include_rays=False,
        regularization="finite_scully", **ckw,
    )
    if inc_ray:
        mat += tops.biot_savart_open_polyline_matrix(
            Pc, Nc, (atec, btec), ray_dir=dc, rc2=rc2c, include_segments=False, include_rays=True,
            regularization="finite_scully", **ckw,
        )
    mat *= signc[None, :]
    return _fold_columns(mat, column, int(n_unknowns))


def velocity_tensor_kernel(
    P,
    a,
    b,
    a_te,
    b_te,
    d,
    rc2_src,
    src_group,
    sign,
    tg_group,
    tg_rc2,
    use_tg,
    parts=0,
    a_kink=None,
    b_kink=None,
    a_end=None,
    b_end=None,
    leg_next=None,
) -> np.ndarray:
    """Return velocity per source circulation [1/m], shape ``(m, n, 3)``, using Tenuon."""
    _require_tenuon()
    tops = _tp.ops()
    Pc = _f64_c(P)
    ac, bc, atec, btec, dc = _f64_c(a), _f64_c(b), _f64_c(a_te), _f64_c(b_te), _f64_c(d)
    m, n = Pc.shape[0], ac.shape[0]
    if m == 0:
        return np.empty((0, n, 3), dtype=np.float64)
    rc2c = _f64_c(rc2_src)
    signc = _f64_c(sign)
    inc_seg = parts != 2
    inc_ray = parts != 1
    ckw = _core_kwargs(src_group, tg_group, tg_rc2, bool(use_tg))

    if parts == 2:
        return tops.biot_savart_open_polyline_tensor(
            Pc, (atec, btec), ray_dir=dc, scale=signc, rc2=rc2c,
            include_segments=False, include_rays=True, regularization="finite_scully", **ckw,
        )
    if leg_next is None:
        verts = _build_polyline_tuple(ac, bc, atec, btec, a_kink, b_kink, None, None)
        return tops.biot_savart_open_polyline_tensor(
            Pc,
            verts,
            ray_dir=dc if inc_ray else None,
            scale=signc,
            rc2=rc2c,
            include_segments=inc_seg,
            include_rays=inc_ray,
            regularization="finite_scully",
            **ckw,
        )

    from ventorum.aero.vortex import chain_suffix

    ae = atec if a_end is None else _f64_c(a_end)
    be = btec if b_end is None else _f64_c(b_end)
    left, right = _own_leg_vertices(ac, bc, atec, btec, a_kink, b_kink, ae, be, a_kink is not None)
    own = tops.biot_savart_open_polyline_tensor(
        Pc, left, rc2=rc2c, include_segments=True, include_rays=False,
        regularization="finite_scully", **ckw,
    )
    own += tops.biot_savart_open_polyline_tensor(
        Pc, right, rc2=rc2c, include_segments=True, include_rays=False,
        regularization="finite_scully", **ckw,
    )
    own += chain_suffix(own, np.asarray(leg_next) != 0, axis=1)
    out = own + tops.biot_savart_open_polyline_tensor(
        Pc, (ac, bc), rc2=rc2c, include_segments=True, include_rays=False,
        regularization="finite_scully", **ckw,
    )
    if inc_ray:
        out += tops.biot_savart_open_polyline_tensor(
            Pc, (atec, btec), ray_dir=dc, rc2=rc2c, include_segments=False, include_rays=True,
            regularization="finite_scully", **ckw,
        )
    out *= signc[None, :, None]
    return out


def _polyline_diff_kwargs(group, extra, edge, src, rc2, direction):
    """Return the contiguous arrays of one relaxed-wake path correction."""
    return (
        _f64_c(direction),
        _i64_c(edge),
        _f64_c(rc2),
        _i64_c(src),
        _i64_c(group),
        _f64_c(extra),
    )


def polyline_diff_eval_kernel(
    points, group, extra, paths, edge, src, rc2, direction, weight
) -> np.ndarray:
    """Return the summed velocity change [m/s], shape ``(m, 1, 3)``, of curved wake paths."""
    _require_tenuon()
    tops = _tp.ops()
    d_c, ed_c, rc_c, sr_c, g_c, ex_c = _polyline_diff_kwargs(group, extra, edge, src, rc2, direction)
    v = tops.biot_savart_polyline_diff_eval(
        _f64_c(points), _f64_c(paths), ed_c, d_c,
        weight=_f64_c(weight), rc2=rc_c, src_group=sr_c, target_group=g_c,
        target_rc2=ex_c, use_cross_group=True,
    )
    return v[:, None, :]


def polyline_diff_tensor_kernel(
    points, group, extra, paths, edge, src, rc2, direction
) -> np.ndarray:
    """Return the velocity tensor [1/m], shape ``(m, n_edge, 3)``, of curved wake paths."""
    _require_tenuon()
    tops = _tp.ops()
    d_c, ed_c, rc_c, sr_c, g_c, ex_c = _polyline_diff_kwargs(group, extra, edge, src, rc2, direction)
    return tops.biot_savart_polyline_diff_tensor(
        _f64_c(points), _f64_c(paths), ed_c, d_c,
        rc2=rc_c, src_group=sr_c, target_group=g_c,
        target_rc2=ex_c, use_cross_group=True,
    )


def trefftz_normalwash_kernel(
    q, q_normal, p, gamma, d, rc2, src_group, tg_group, tg_rc2, use_tg
) -> np.ndarray:
    """Return normal wash [m/s] of 2-D point vortices in the Trefftz plane using Tenuon."""
    _require_tenuon()
    tcore = _tp.core()
    qc = _f64_c(q)
    nt = qc.shape[0]
    if nt == 0:
        return np.empty((0,), dtype=_F64)
    out = np.empty((nt,), dtype=_F64)
    if use_tg:
        sg = _i32_or_i64_c(src_group)
        tg = _i32_or_i64_c(tg_group)
        tr = _f64_c(tg_rc2)
        flag = True
    else:
        sg = None
        tg = None
        tr = None
        flag = False
    tcore.biot_savart_2d_proj_into(
        qc,
        _f64_c(q_normal),
        _f64_c(p),
        _f64_c(gamma),
        (float(d[0]), float(d[1]), float(d[2])),
        _f64_c(rc2),
        0.0,
        sg,
        tg,
        tr,
        flag,
        out,
        None,
        0,
    )
    return out
