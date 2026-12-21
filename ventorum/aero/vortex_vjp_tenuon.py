# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Optional Tenuon C++20/OpenMP/AVX2 CPU backend for deterministic VJP kernels.

Wraps the domain-neutral masked open-polyline and 2-D projected Biot-Savart
forward and reverse-mode VJP operators from ``tenuon.ops``. Every VJP uses a
fixed row-block partition depending only on the target count so outputs are
bitwise invariant across CPU thread counts.

Tenuon is optional and loads on the first call of a kernel (see
:mod:`ventorum.utils.tenuon`).
"""

from __future__ import annotations

import numpy as np

from ventorum.utils import tenuon as _tp

__all__ = [
    "horseshoe_forward",
    "horseshoe_vjp",
    "trefftz_forward",
    "trefftz_vjp",
]


def _require_tenuon() -> None:
    """Raise ``RuntimeError`` when the optional tenuon package is not available."""
    _tp.require()


def _f64_c(arr: np.ndarray) -> np.ndarray:
    if isinstance(arr, np.ndarray) and arr.dtype == np.float64 and arr.flags["C_CONTIGUOUS"]:
        return arr
    return np.ascontiguousarray(arr, dtype=np.float64)


def _i64_c(arr: np.ndarray) -> np.ndarray:
    if isinstance(arr, np.ndarray) and arr.dtype in (np.int32, np.int64) and arr.flags["C_CONTIGUOUS"]:
        return arr
    return np.ascontiguousarray(arr, dtype=np.int64)


def _i8_c(arr: np.ndarray) -> np.ndarray:
    if isinstance(arr, np.ndarray) and arr.dtype == np.int8 and arr.flags["C_CONTIGUOUS"]:
        return arr
    return np.ascontiguousarray(arr, dtype=np.int8)


def _kink_kwargs(kink) -> dict:
    # kernels.py kink tuple order: (ak, bk, kfl, seka, sekb[, ae, be, nxt]).
    if kink is None:
        return {}
    kw = {
        "node_a": _f64_c(kink[0]),
        "node_b": _f64_c(kink[1]),
        "node_flags": _i8_c(kink[2]),
        "edge_ka": _i64_c(kink[3]),
        "edge_kb": _i64_c(kink[4]),
    }
    if len(kink) > 5:
        kw.update(
            chain_end_a=_f64_c(kink[5]),
            chain_end_b=_f64_c(kink[6]),
            chain_next=_i8_c(kink[7]),
        )
    return kw


def _threads() -> int:
    from ventorum.utils.parallel import kernel_threads

    return int(kernel_threads())


def horseshoe_forward(
    mode,
    P,
    X,
    a,
    b,
    at,
    bt,
    d,
    rc2s,
    tgrc2,
    sg,
    tg,
    own,
    sp,
    edge,
    sea,
    seb,
    s,
    col,
    n_u,
    use_tg,
    kink=None,
    num_threads=None,
):
    """Evaluate masked open-polyline forward matrix (mode=0) or velocity sum (mode=1)."""
    _require_tenuon()
    tops = _tp.ops()
    matrix_mode = int(mode) == 0
    nt = _threads() if num_threads is None else int(num_threads)
    return tops.biot_savart_open_polyline_masked_forward(
        _f64_c(P),
        _f64_c(a),
        _f64_c(b),
        _f64_c(at),
        _f64_c(bt),
        _f64_c(d),
        _f64_c(rc2s),
        target_vec=_f64_c(X) if matrix_mode else None,
        target_rc2=_f64_c(tgrc2) if use_tg else None,
        src_group=_i64_c(sg) if use_tg else None,
        target_group=_i64_c(tg) if use_tg else None,
        target_id=_i64_c(own),
        src_id=_i64_c(sp),
        target_edge=_i64_c(edge),
        edge_a=_i64_c(sea),
        edge_b=_i64_c(seb),
        weight=_f64_c(s),
        col_index=_i64_c(col) if matrix_mode else None,
        n_cols=int(n_u),
        matrix_mode=matrix_mode,
        use_cross_group=bool(use_tg),
        num_threads=nt,
        **_kink_kwargs(kink),
    )


def horseshoe_vjp(
    P,
    X,
    a,
    b,
    at,
    bt,
    d,
    rc2s,
    tgrc2,
    sg,
    tg,
    own,
    sp,
    edge,
    sea,
    seb,
    s,
    col,
    W,
    use_tg,
    kink=None,
    num_threads=None,
):
    """Evaluate deterministic reverse-mode VJP of masked open-polyline Biot-Savart."""
    _require_tenuon()
    tops = _tp.ops()
    has_w = W is not None
    nt = _threads() if num_threads is None else int(num_threads)
    return tops.biot_savart_open_polyline_vjp(
        _f64_c(P),
        _f64_c(X),
        _f64_c(a),
        _f64_c(b),
        _f64_c(at),
        _f64_c(bt),
        _f64_c(d),
        _f64_c(rc2s),
        target_rc2=_f64_c(tgrc2) if use_tg else None,
        src_group=_i64_c(sg) if use_tg else None,
        target_group=_i64_c(tg) if use_tg else None,
        target_id=_i64_c(own),
        src_id=_i64_c(sp),
        target_edge=_i64_c(edge),
        edge_a=_i64_c(sea),
        edge_b=_i64_c(seb),
        weight=_f64_c(s),
        col_index=_i64_c(col) if has_w else None,
        adj_matrix=_f64_c(W) if has_w else None,
        use_cross_group=bool(use_tg),
        num_threads=nt,
        **_kink_kwargs(kink),
    )


def trefftz_forward(
    q, qn, p, gamma, d, rc2, tgrc2, sg, tg, use_tg, num_threads=None
):
    """Evaluate 2-D projected Biot-Savart normal wash using Tenuon."""
    _require_tenuon()
    tops = _tp.ops()
    nt = _threads() if num_threads is None else int(num_threads)
    return tops.biot_savart_2d_proj(
        _f64_c(q),
        _f64_c(qn),
        _f64_c(p),
        _f64_c(gamma),
        _f64_c(d),
        rc2=_f64_c(rc2),
        src_group=_i64_c(sg) if use_tg else None,
        target_group=_i64_c(tg) if use_tg else None,
        target_rc2=_f64_c(tgrc2) if use_tg else None,
        use_cross_group=bool(use_tg),
        num_threads=nt,
    )


def trefftz_vjp(
    q, qn, p, gamma, d, rc2, tgrc2, sg, tg, use_tg, gw, num_threads=None
):
    """Evaluate deterministic reverse-mode VJP of 2-D projected Biot-Savart."""
    _require_tenuon()
    tops = _tp.ops()
    nt = _threads() if num_threads is None else int(num_threads)
    return tops.biot_savart_2d_proj_vjp(
        _f64_c(q),
        _f64_c(qn),
        _f64_c(p),
        _f64_c(gamma),
        _f64_c(d),
        _f64_c(gw),
        rc2=_f64_c(rc2),
        src_group=_i64_c(sg) if use_tg else None,
        target_group=_i64_c(tg) if use_tg else None,
        target_rc2=_f64_c(tgrc2) if use_tg else None,
        use_cross_group=bool(use_tg),
        num_threads=nt,
    )
