# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Optional Tenuon CPU compute kernels for ``ventorum.panel2d``.

All public helpers preserve the exact signatures, branch-cut conventions,
and floating-point accuracy of the NumPy/Numba reference implementations.
"""

from __future__ import annotations

import contextlib
import threading

import numpy as np

from ventorum.utils import tenuon as _tp

#: None follows the vortex kernel backend switch (default off); True or
#: False is an explicit override from set_enabled for tests and tools.
_ENABLED: bool | None = None
_F64 = np.dtype(np.float64)
_I64 = np.dtype(np.int64)
_BOOL = np.dtype(np.bool_)
_DAG_CACHE: dict[tuple[bytes, int, int], tuple[np.ndarray, np.ndarray]] = {}
_DAG_CACHE_MAX = 16
_run_state = threading.local()


def _note_tenuon_run() -> None:
    """Record that one 2D panel Tenuon kernel call ran in this thread."""
    _run_state.count = int(getattr(_run_state, "count", 0)) + 1


def reset_tenuon_run() -> None:
    """Forget the 2D panel Tenuon kernel calls of earlier solves in this thread."""
    _run_state.count = 0


def consume_tenuon_run() -> bool:
    """Return True when a 2D panel Tenuon kernel ran since the reset, and reset the mark."""
    used = int(getattr(_run_state, "count", 0)) > 0
    _run_state.count = 0
    return used


def tenuon_run_count() -> int:
    """Return the number of 2D panel Tenuon kernel calls in this thread since the last reset.

    The matrix caches of the 2D panel solvers compare the count before and
    after an assembly to find the backend that built a cache entry. The
    count does not change the mark.
    """
    return int(getattr(_run_state, "count", 0))


def is_enabled() -> bool:
    """Return True when Tenuon panel2d acceleration is active.

    By default the 2D panel backend follows the kernel backend switch:
    Tenuon is used only after ``set_kernel_backend("tenuon")`` (or the
    environment variable) passed the capability probe and parity gate.
    """
    forced = getattr(_run_state, "enabled", None)
    if forced is None:
        forced = _ENABLED
    if forced is not None:
        return bool(forced) and _tp.available()
    from ventorum.aero import vortex as _vortex

    if _vortex._backend_setting() != "tenuon":
        return False
    if not _tp.available():
        return False
    return _vortex.get_kernel_backend() == "tenuon"


def set_enabled(enabled: bool | None) -> None:
    """Enable, disable or reset (None) the Tenuon panel2d override."""
    global _ENABLED
    if enabled is None:
        _ENABLED = None
        return
    _ENABLED = bool(enabled) and _tp.available()


@contextlib.contextmanager
def _enabled_in_this_thread(enabled: bool):
    """Enable or disable the Tenuon panel2d kernels in the calling thread only (for the parity check)."""
    old = getattr(_run_state, "enabled", None)
    _run_state.enabled = bool(enabled)
    try:
        yield
    finally:
        _run_state.enabled = old


def _require_tenuon() -> None:
    """Raise ``RuntimeError`` when the optional tenuon package is not available."""
    _tp.require()


def _ops():
    """Return the Tenuon ops module after the capability check."""
    _require_tenuon()
    return _tp.ops()


def _core():
    """Return the private Tenuon core module after the capability check."""
    _require_tenuon()
    return _tp.core()


def _as_contig_f64(arr) -> np.ndarray:
    if type(arr) is np.ndarray and arr.dtype == _F64 and arr.flags.c_contiguous:
        return arr
    return np.ascontiguousarray(arr, dtype=_F64)


def _as_contig_i64(arr) -> np.ndarray:
    if type(arr) is np.ndarray and arr.dtype == _I64 and arr.flags.c_contiguous:
        return arr
    return np.ascontiguousarray(arr, dtype=_I64)


def _as_contig_bool(arr) -> np.ndarray:
    if type(arr) is np.ndarray and arr.dtype == _BOOL and arr.flags.c_contiguous:
        return arr
    return np.ascontiguousarray(arr, dtype=_BOOL)


def vortex_stream_matrix_parts(field, ps, pe, ground: bool):
    """Return ``(a1, a2)`` linear-vortex stream influence matrices, shape ``(Nc, Np)``."""
    out = _ops().laplace_2d_segment_stream_linear(
        _as_contig_f64(field),
        _as_contig_f64(ps),
        _as_contig_f64(pe),
        mirror_y_sign=-1.0 if ground else 0.0,
        clean_eta_tol=1.0e-12,
    )
    _note_tenuon_run()
    return out


def body_source_stream_matrix(field, ps, pe, ground: bool):
    """Return body constant-source stream influence matrix, shape ``(Nc, Np)``."""
    out = _ops().laplace_2d_segment_stream_const(
        _as_contig_f64(field),
        _as_contig_f64(ps),
        _as_contig_f64(pe),
        branch="neg_normal",
        include_theta=False,
        mirror_y_sign=1.0 if ground else 0.0,
        clean_eta_tol=1.0e-12,
    )
    _note_tenuon_run()
    return out


def wake_source_stream_matrix(field, wps, wpe, ground: bool):
    """Return wake constant-source stream influence matrix, shape ``(Nc, Nw - 1)``."""
    out = _ops().laplace_2d_segment_stream_const(
        _as_contig_f64(field),
        _as_contig_f64(wps),
        _as_contig_f64(wpe),
        branch="pos_tangent",
        include_theta=False,
        mirror_y_sign=1.0 if ground else 0.0,
        clean_eta_tol=1.0e-12,
    )
    _note_tenuon_run()
    return out


def velocity_matrices_parts(field, ps, pe, wps, wpe, ground: bool):
    """Return ``(g1, g2, vs_body, vs_wake)`` velocity influence tensors."""
    f = _as_contig_f64(field)
    p_s = _as_contig_f64(ps)
    p_e = _as_contig_f64(pe)
    w_s = _as_contig_f64(wps)
    w_e = _as_contig_f64(wpe)
    ms_v = -1.0 if ground else 0.0
    ms_s = 1.0 if ground else 0.0
    g1, g2 = _ops().laplace_2d_segment_velocity_linear(f, p_s, p_e, mirror_y_sign=ms_v)
    vs_body = _ops().laplace_2d_segment_velocity_const(
        f, p_s, p_e, mirror_y_sign=ms_s, clean_eta_tol=1.0e-12
    )
    vs_wake = _ops().laplace_2d_segment_velocity_const(
        f, w_s, w_e, mirror_y_sign=ms_s, clean_eta_tol=1.0e-12
    )
    _note_tenuon_run()
    return g1, g2, vs_body, vs_wake


def _gap_panel_vel(px: float, py: float, sx: float, sy: float, ex: float, ey: float, v_c: float, s_c: float):
    """Inline global velocity contribution of a single blunt trailing-edge gap segment."""
    import math

    dx = ex - sx
    dy = ey - sy
    length = math.hypot(dx, dy)
    tx = dx / length
    ty = dy / length
    rx = px - sx
    ry = py - sy
    xi = rx * tx + ry * ty
    eta = -rx * ty + ry * tx
    t2 = xi - length
    e_s = 0.0 if abs(eta) < 1.0e-12 * length else eta
    r1 = xi * xi + eta * eta
    r2 = t2 * t2 + eta * eta
    i0 = math.atan2(eta, t2) - math.atan2(eta, xi)
    j0 = 0.5 * math.log(r1 / r2)
    inv_2pi = 0.5 / math.pi
    inv_4pi = 0.25 / math.pi
    # Constant-strength vortex (s1 == s2 == v_c): u = v_c * i0 / 2pi, v = -v_c * j0 / 2pi.
    uv = v_c * i0 * inv_2pi
    vv = -v_c * j0 * inv_2pi
    # Constant-strength source (s_c).
    r1s = xi * xi + e_s * e_s
    r2s = t2 * t2 + e_s * e_s
    us = s_c * math.log(r1s / r2s) * inv_4pi
    vs = s_c * (math.atan2(e_s, t2) - math.atan2(e_s, xi)) * inv_2pi
    ug = uv + us
    vg = vv + vs
    return ug * tx - vg * ty, ug * ty + vg * tx


def vortex_velocity(points, nodes, layout, gamma, ground: bool, v_inf):
    """Return inviscid velocity ``(Nc, 2)`` from free stream plus a single-body sheet."""
    pts = _as_contig_f64(points)
    nd = _as_contig_f64(nodes)
    ga = _as_contig_f64(gamma)
    nt = pts.shape[0]
    vel = np.empty((nt, 2), dtype=_F64)
    _core().laplace_2d_segment_velocity_eval_into(
        pts,
        nd[:-1],
        nd[1:],
        ga[:-1],
        ga[1:],
        None,
        -1.0 if ground else 0.0,
        0.0,
        1.0e-12,
        vel,
        None,
        0,
    )
    _note_tenuon_run()
    if layout.te_panel[0] >= 0:
        n = nd.shape[0]
        dg = float(ga[0] - ga[n - 1])
        v_c = float(layout.te_kv[0]) * dg
        s_c = float(layout.te_ks[0]) * dg
        sx = float(nd[n - 1, 0])
        sy = float(nd[n - 1, 1])
        ex = float(nd[0, 0])
        ey = float(nd[0, 1])
        for i in range(nt):
            px = float(pts[i, 0])
            py = float(pts[i, 1])
            du, dv = _gap_panel_vel(px, py, sx, sy, ex, ey, v_c, s_c)
            if ground:
                mu, mv = _gap_panel_vel(px, py, sx, -sy, ex, -ey, -v_c, s_c)
                du += mu
                dv += mv
            vel[i, 0] += du
            vel[i, 1] += dv
    if nt == 1:
        vel[0, 0] += float(v_inf[0])
        vel[0, 1] += float(v_inf[1])
    else:
        vel[:, 0] += float(v_inf[0])
        vel[:, 1] += float(v_inf[1])
    return vel


def build_dag_order_and_parents(split, n: int, wall: int):
    """Build (or reuse cached) topological elimination order ``(B, N)`` and parents ``(B, N, 2)``."""
    split_arr = _as_contig_i64(split)
    key = (split_arr.tobytes(), n, wall)
    cached = _DAG_CACHE.get(key)
    if cached is not None:
        return cached
    nb = int(split_arr.shape[0])
    order = np.empty((nb, n), dtype=_I64)
    parents = np.full((nb, n, 2), -1, dtype=_I64)
    idx = np.arange(n, dtype=_I64)
    for k in range(nb):
        sp = int(split_arr[k])
        order[k] = np.where(idx <= sp, sp - idx, idx)
        # Upper surface: g in [0, sp] -> (g + 1 if g < sp else -1, g + 2 if g + 2 <= sp else -1)
        if sp >= 0:
            up_n = min(sp + 1, wall)
            gu = np.arange(up_n, dtype=_I64)
            parents[k, gu, 0] = np.where(gu < sp, gu + 1, -1)
            parents[k, gu, 1] = np.where(gu + 2 <= sp, gu + 2, -1)
        # Lower surface: g in [sp + 1, wall - 1] -> (g - 1 if g - 1 > sp else -1, g - 2 if g - 2 > sp else -1)
        lo_start = max(sp + 1, 0)
        if lo_start < wall:
            gl = np.arange(lo_start, wall, dtype=_I64)
            parents[k, gl, 0] = np.where(gl - 1 > sp, gl - 1, -1)
            parents[k, gl, 1] = np.where(gl - 2 > sp, gl - 2, -1)
        # Wake stations: g == wall -> (0, wall - 1); g > wall -> (g - 1, -1)
        if wall < n:
            parents[k, wall, 0] = 0
            parents[k, wall, 1] = wall - 1
            if wall + 1 < n:
                gw = np.arange(wall + 1, n, dtype=_I64)
                parents[k, gw, 0] = gw - 1
    if len(_DAG_CACHE) >= _DAG_CACHE_MAX:
        _DAG_CACHE.clear()
    _DAG_CACHE[key] = (order, parents)
    return order, parents


def reduce_stations_steps(jac, rhs, split, wall: int):
    """Run batched 3-DOF block-DAG Schur elimination via Tenuon."""
    j = _as_contig_f64(jac)
    r = _as_contig_f64(rhs)
    n = r.shape[1] // 3
    order, parents = build_dag_order_and_parents(split, n, int(wall))
    out = _ops().block3_schur_reduce(j, r, order, parents)
    _note_tenuon_run()
    return out


def reduce_right_side(jac, rhs, split, wall: int, b0, bad, pivots, scale):
    """Replay saved Schur row operations on a new right-hand side via Tenuon."""
    j = _as_contig_f64(jac)
    r = _as_contig_f64(rhs)
    b0_c = _as_contig_f64(b0)
    n = r.shape[1] // 3
    order, parents = build_dag_order_and_parents(split, n, int(wall))
    b = np.empty(b0_c.shape, dtype=_F64)
    _core().block3_schur_rhs_reduce_into(
        j,
        r,
        order,
        parents,
        b0_c,
        _as_contig_bool(bad),
        _as_contig_i64(pivots),
        _as_contig_f64(scale),
        b,
        None,
        0,
    )
    _note_tenuon_run()
    return b


def recover(rhs, a, b, mass, bad):
    """Recover local station steps from the reduced solution via Tenuon."""
    del rhs
    out = _ops().block3_schur_recover(
        _as_contig_f64(a),
        _as_contig_f64(b),
        _as_contig_f64(mass),
        np.ascontiguousarray(bad, dtype=np.bool_),
    )
    _note_tenuon_run()
    return out


def check_residual(jac, rhs, step):
    """Run backward-error row residual check via Tenuon."""
    out = _ops().linear_residual_check(
        _as_contig_f64(jac),
        _as_contig_f64(rhs),
        _as_contig_f64(step),
    )
    _note_tenuon_run()
    return out


def newton_matrix_inplace(jac, ju, dd_dx, dd_du, mat_m) -> None:
    """Apply sparse-dense chain-rule Jacobian update in place via Tenuon."""
    _ops().sparse_dense_chain_update(
        jac,
        _as_contig_f64(ju),
        _as_contig_f64(dd_dx),
        _as_contig_f64(dd_du),
        _as_contig_f64(mat_m),
    )
    _note_tenuon_run()
