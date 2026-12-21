# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Optional Tenuon C++20/AVX2+FMA3 CPU backend for vortex-ring Biot-Savart kernels.

Wraps domain-neutral closed-loop and open-polyline operators from ``tenuon.ops``
with the exact same API and FiniteScully conventions as
:mod:`ventorum.aero.vortex_ring` and :mod:`ventorum.aero.vortex_ring_numba`.

Tenuon is optional and loads on the first call of a kernel (see
:mod:`ventorum.utils.tenuon`).
"""

from __future__ import annotations

import numpy as np

from ventorum.utils import tenuon as _tp

__all__ = [
    "pack_rc2",
    "ring_normal_influence_tenuon",
    "ring_normal_sum_tenuon",
    "ring_velocity_sum_tenuon",
    "ring_velocity_tenuon",
    "steady_wake_normal_influence_tenuon",
    "steady_wake_velocity_tenuon",
]


def _require_tenuon() -> None:
    """Raise ``RuntimeError`` when the optional tenuon package is not available."""
    _tp.require()


def pack_rc2(rc: np.ndarray | float, m: int, n: int) -> tuple[np.ndarray | float, bool]:
    """Pack squared core radius [m^2] for compact periodic or full Tenuon calls."""
    arr = np.asarray(rc, dtype=np.float64)
    if arr.ndim == 0:
        return float(arr) ** 2, False
    if arr.ndim == 1:
        if arr.shape[0] <= 0 or (n > 0 and n % arr.shape[0] != 0):
            raise ValueError(f"Expected 1-D rc length dividing {n}, got {arr.shape}.")
        return np.ascontiguousarray(arr ** 2, dtype=np.float64), False
    if arr.ndim == 2:
        if arr.shape[0] != m or arr.shape[1] <= 0 or (n > 0 and n % arr.shape[1] != 0):
            raise ValueError(f"Expected 2-D rc of shape ({m}, C) with C dividing {n}, got {arr.shape}.")
        return np.ascontiguousarray(arr ** 2, dtype=np.float64), True
    raise ValueError(f"Expected rc to be scalar, 1-D or 2-D, got shape {arr.shape}.")


def _as_f64_c(arr: np.ndarray) -> np.ndarray:
    if isinstance(arr, np.ndarray) and arr.dtype == np.float64 and arr.flags.c_contiguous:
        return arr
    return np.ascontiguousarray(arr, dtype=np.float64)


def _side_kwargs(side_nodes, side_counts) -> dict:
    if side_nodes is None and side_counts is None:
        return {}
    return {
        "side_nodes": _as_f64_c(side_nodes) if side_nodes is not None else None,
        "side_counts": np.ascontiguousarray(side_counts, dtype=np.int64) if side_counts is not None else None,
    }


def ring_velocity_tenuon(
    P: np.ndarray,
    corners: np.ndarray,
    rc2: np.ndarray | float,
    *,
    side_nodes: np.ndarray | None = None,
    side_counts: np.ndarray | None = None,
) -> np.ndarray:
    """Compute unit-weight closed-loop velocity tensor ``(M, N, 3)`` with Tenuon."""
    _require_tenuon()
    tops = _tp.ops()
    return tops.biot_savart_closed_loop_tensor(
        _as_f64_c(P),
        _as_f64_c(corners),
        rc2=rc2,
        **_side_kwargs(side_nodes, side_counts),
    )


def ring_velocity_sum_tenuon(
    P: np.ndarray,
    corners: np.ndarray,
    gamma: np.ndarray,
    rc2: np.ndarray | float,
    *,
    side_nodes: np.ndarray | None = None,
    side_counts: np.ndarray | None = None,
) -> np.ndarray:
    """Compute strength-weighted closed-loop velocity sum ``(M, 3)`` with Tenuon."""
    _require_tenuon()
    tops = _tp.ops()
    return tops.biot_savart_closed_loop_eval(
        _as_f64_c(P),
        _as_f64_c(corners),
        weight=_as_f64_c(gamma),
        rc2=rc2,
        **_side_kwargs(side_nodes, side_counts),
    )


def ring_normal_influence_tenuon(
    P: np.ndarray,
    normals: np.ndarray,
    corners: np.ndarray,
    rc2: np.ndarray | float,
    *,
    side_nodes: np.ndarray | None = None,
    side_counts: np.ndarray | None = None,
) -> np.ndarray:
    """Compute closed-loop normal-velocity influence matrix ``(M, N)`` with Tenuon."""
    _require_tenuon()
    tops = _tp.ops()
    return tops.biot_savart_closed_loop_matrix(
        _as_f64_c(P),
        _as_f64_c(normals),
        _as_f64_c(corners),
        rc2=rc2,
        layout="row_major",
        **_side_kwargs(side_nodes, side_counts),
    )


def ring_normal_sum_tenuon(
    P: np.ndarray,
    normals: np.ndarray,
    corners: np.ndarray,
    gamma: np.ndarray,
    rc2: np.ndarray | float,
) -> np.ndarray:
    """Compute fused strength-weighted normal velocity ``(M,)`` without an ``(M, N)`` matrix."""
    _require_tenuon()
    tops = _tp.ops()
    v = tops.biot_savart_closed_loop_eval(
        _as_f64_c(P), _as_f64_c(corners), weight=_as_f64_c(gamma), rc2=rc2,
    )
    n_c = _as_f64_c(normals)
    return v[:, 0] * n_c[:, 0] + v[:, 1] * n_c[:, 1] + v[:, 2] * n_c[:, 2]


def steady_wake_velocity_tenuon(
    P: np.ndarray,
    te_left: np.ndarray,
    te_right: np.ndarray,
    wake_dir: np.ndarray,
    rc2: np.ndarray | float,
) -> np.ndarray:
    """Compute steady semi-infinite horseshoe velocity tensor ``(M, N, 3)`` with Tenuon."""
    _require_tenuon()
    tops = _tp.ops()
    return tops.biot_savart_open_polyline_tensor(
        _as_f64_c(P),
        (_as_f64_c(te_left), _as_f64_c(te_right)),
        ray_dir=_as_f64_c(wake_dir),
        rc2=rc2,
        include_segments=True,
        include_rays=True,
        regularization="finite_scully",
    )


def steady_wake_normal_influence_tenuon(
    P: np.ndarray,
    normals: np.ndarray,
    te_left: np.ndarray,
    te_right: np.ndarray,
    wake_dir: np.ndarray,
    rc2: np.ndarray | float,
) -> np.ndarray:
    """Compute steady semi-infinite horseshoe normal influence matrix ``(M, N)`` with Tenuon."""
    _require_tenuon()
    tops = _tp.ops()
    return tops.biot_savart_open_polyline_matrix(
        _as_f64_c(P),
        _as_f64_c(normals),
        (_as_f64_c(te_left), _as_f64_c(te_right)),
        ray_dir=_as_f64_c(wake_dir),
        rc2=rc2,
        include_segments=True,
        include_rays=True,
        regularization="finite_scully",
        layout="row_major",
    )
