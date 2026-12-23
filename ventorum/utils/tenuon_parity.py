# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Parity check of the Tenuon CPU backend against the numpy reference kernels.

The tuner may choose Tenuon only after this check has passed on the machine.
A manual Tenuon selection without a valid record runs this check once, stores
the record in the active machine profile (schema 4 and later, ``settings["tenuon"]`` and
``measurements["tenuon"]``) or in ``tenuon_parity.json`` without an active
profile, and refuses the selection with the measured errors if a kernel
fails. A failed record is stored and reused. A record is valid only for the
same Tenuon version and capability set, the same list of checks, the same
Ventorum version and the same version number of the check suite
(:data:`CHECK_SUITE_VERSION`); a record without the last two keys is stale.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from ventorum.utils import tenuon_parity_store as _store

#: Round-off bound of the kernel parity checks: 64 * eps * 64 (about 9.1e-13),
#: a wide margin over the measured errors of the small fixed cases.
_EPS = float(np.finfo(np.float64).eps)


def _rel(new: np.ndarray, ref: np.ndarray) -> float:
    """Return max |new - ref| / max |ref| (or the largest absolute error if ref is zero)."""
    new = np.asarray(new, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    scale = float(np.max(np.abs(ref))) if ref.size else 0.0
    diff = float(np.max(np.abs(new - ref))) if ref.size else 0.0
    return diff if scale == 0.0 else diff / scale


def _vortex_cases():
    """Return packed arguments of the small vortex cases used by the parity checks."""
    from ventorum.aero import vortex as V
    from ventorum.aero import vortex_numba as nb

    rng = np.random.default_rng(20261221)
    m, n = 10, 6
    P = rng.uniform(-1.0, 4.0, size=(m, 3))
    N = rng.normal(size=(m, 3))
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    a = np.column_stack((np.zeros(n), np.linspace(-2.0, 2.0, n), np.zeros(n)))
    b = a + np.array([0.0, 0.4, 0.05])
    a_te = a + np.array([1.0, 0.0, -0.02])
    b_te = b + np.array([1.0, 0.0, -0.02])
    a_kink = 0.5 * (a + a_te) + np.array([0.0, 0.0, 0.08])
    b_kink = 0.5 * (b + b_te) + np.array([0.0, 0.0, -0.05])
    leg_next = np.zeros(n, dtype=bool)
    leg_next[0] = True
    leg_next[3] = True
    d = np.tile(np.array([1.0, 0.0, 0.05]), (n, 1))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    rc = rng.uniform(0.01, 0.05, size=n)
    col = np.arange(n, dtype=np.int64)
    sign = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    group = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    hs = V.HorseshoeSet(
        a=a, b=b, a_te=a_te, b_te=b_te, wake_dir=d, rc=rc, sign=sign, column=col,
        group=group, a_kink=a_kink, b_kink=b_kink, leg_next=leg_next,
    )
    tg = V.Targets(group=np.array([0, 1] * (m // 2), dtype=np.int64), rc=np.full(m, 0.03))
    gamma = rng.normal(size=n)
    return V, nb, P, N, hs, tg, gamma


def _check_vortex_tensor() -> float:
    from ventorum.utils import tenuon as tp

    V, nb, P, N, hs, tg, gamma = _vortex_cases()
    a, b, a_te, b_te, d, rc2, grp, sign = nb.pack_sources(hs)
    tg_group, tg_rc2, use_tg = nb.pack_targets(P.shape[0], hs, tg)
    kin = nb.pack_kinks(hs)
    args = (np.ascontiguousarray(P, dtype=float), a, b, a_te, b_te, d, rc2, grp, sign, tg_group, tg_rc2, use_tg)
    old = V._kernel_backend
    try:
        V._kernel_backend = "numpy"
        ref = V.horseshoe_velocity_tensor(P, hs, tg)
    finally:
        V._kernel_backend = old
    tp.require()
    new = V._kernel_call("velocity_tensor_kernel", "tenuon", args, 0, kin)
    return _rel(new, ref)


def _check_vortex_influence() -> float:
    from ventorum.utils import tenuon as tp

    V, nb, P, N, hs, tg, gamma = _vortex_cases()
    a, b, a_te, b_te, d, rc2, grp, sign = nb.pack_sources(hs)
    tg_group, tg_rc2, use_tg = nb.pack_targets(P.shape[0], hs, tg)
    kin = nb.pack_kinks(hs)
    args = (
        np.ascontiguousarray(P, dtype=float), np.ascontiguousarray(N, dtype=float),
        a, b, a_te, b_te, d, rc2, grp, sign, np.ascontiguousarray(hs.column, dtype=np.int64),
        6, tg_group, tg_rc2, use_tg,
    )
    old = V._kernel_backend
    try:
        V._kernel_backend = "numpy"
        ref = V.influence_matrix(P, N, hs, 6, tg)
    finally:
        V._kernel_backend = old
    tp.require()
    new = V._kernel_call("normal_influence_kernel", "tenuon", args, 0, kin)
    return _rel(new, ref)


def _check_vortex_induced() -> float:
    from ventorum.utils import tenuon as tp

    V, nb, P, N, hs, tg, gamma = _vortex_cases()
    a, b, a_te, b_te, d, rc2, grp, sign = nb.pack_sources(hs)
    tg_group, tg_rc2, use_tg = nb.pack_targets(P.shape[0], hs, tg)
    kin = nb.pack_kinks(hs)
    g_src = gamma[hs.column] * sign
    args = (
        np.ascontiguousarray(P, dtype=float), a, b, a_te, b_te, d, rc2, grp, g_src,
        tg_group, tg_rc2, use_tg,
    )
    old = V._kernel_backend
    try:
        V._kernel_backend = "numpy"
        ref = V.induced_velocity(P, hs, gamma, tg)
    finally:
        V._kernel_backend = old
    tp.require()
    new = V._kernel_call("induced_velocity_kernel", "tenuon", args, 0, kin)
    return _rel(new, ref)


def _check_vortex_trefftz() -> float:
    from ventorum.utils import tenuon as tp

    rng = np.random.default_rng(20261222)
    q = rng.normal(size=(24, 3))
    qn = rng.normal(size=(24, 3))
    p = rng.normal(size=(30, 3))
    g = rng.normal(size=30)
    d = np.array([1.0, 0.0, 0.0])
    rc = rng.uniform(0.01, 0.1, size=30)
    from ventorum.aero import vortex as V
    prep = V.trefftz_prepare(q.shape[0], p.shape[0], rc)
    old = V._kernel_backend
    try:
        V._kernel_backend = "numpy"
        ref = V.trefftz_normalwash(q, qn, p, g, d, rc)
    finally:
        V._kernel_backend = old
    tp.require()
    args = (
        np.ascontiguousarray(q, dtype=float), np.ascontiguousarray(qn, dtype=float),
        np.ascontiguousarray(p, dtype=float), np.ascontiguousarray(g, dtype=float),
        np.ascontiguousarray(d, dtype=float), prep[0], prep[1], prep[2], prep[3], prep[4],
    )
    from ventorum.aero import vortex_tenuon as vtn

    new = vtn.trefftz_normalwash_kernel(*args)
    return _rel(new, ref)


def _check_wake_polyline_diff() -> float:
    from ventorum.aero import vortex_tenuon as vtn
    from ventorum.aero._wake_paths import _difference

    from ventorum.utils import tenuon as tp

    rng = np.random.default_rng(20261223)
    m, n_path, n_node, n_edge = 9, 4, 5, 6
    points = rng.uniform(-1.0, 2.0, size=(m, 3))
    group = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0], dtype=np.int64)
    extra = rng.uniform(0.001, 0.004, size=m)
    paths = rng.uniform(-1.0, 2.0, size=(n_path, n_node, 3))
    edge = np.array([0, 1, 2, 3, 0, 1], dtype=np.int64)
    src = np.array([0, 0, 1, 1, 0, 1], dtype=np.int64)
    rc2 = rng.uniform(0.001, 0.004, size=n_edge)
    direction = np.array([1.0, 0.0, 0.1])
    direction /= np.linalg.norm(direction)
    weight = rng.normal(size=n_edge)
    ref_eval = _difference(points, group, extra, paths, edge, src, rc2, direction, weight, False)
    ref_tensor = _difference(points, group, extra, paths, edge, src, rc2, direction, np.ones(n_edge), True)
    tp.require()
    new_eval = vtn.polyline_diff_eval_kernel(points, group, extra, paths, edge, src, rc2, direction, weight)
    new_tensor = vtn.polyline_diff_tensor_kernel(points, group, extra, paths, edge, src, rc2, direction)
    return max(_rel(new_eval, ref_eval), _rel(new_tensor, ref_tensor))


def _check_vjp() -> float:
    from ventorum.sensitivity import kernels as K

    from ventorum.utils import tenuon as tp

    tp.require()
    rng = np.random.default_rng(20261224)
    m, n, nu = 17, 8, 4
    P = rng.uniform(-2.0, 2.0, size=(m, 3))
    X = rng.normal(size=(m, 3))
    a = rng.uniform(-2.0, 2.0, size=(n, 3))
    b = rng.uniform(-2.0, 2.0, size=(n, 3))
    at = rng.uniform(-2.0, 2.0, size=(n, 3))
    bt = rng.uniform(-2.0, 2.0, size=(n, 3))
    ak = rng.uniform(-2.0, 2.0, size=(n, 3))
    bk = rng.uniform(-2.0, 2.0, size=(n, 3))
    ae = rng.uniform(-2.0, 2.0, size=(n, 3))
    be = rng.uniform(-2.0, 2.0, size=(n, 3))
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    rc2s = rng.uniform(5e-3, 5e-2, size=n)
    tgrc2 = rng.uniform(5e-3, 5e-2, size=m)
    sg = (np.arange(n) % 2).astype(np.int64)
    tg = (np.arange(m) % 2).astype(np.int64)
    own = (np.arange(m) % 3).astype(np.int64)
    sp = (np.arange(n) % 3).astype(np.int64)
    edge = (np.arange(m) % 5).astype(np.int64)
    sea = ((np.arange(n) * 2) % 5).astype(np.int64)
    seb = ((np.arange(n) * 2 + 1) % 5).astype(np.int64)
    seka = ((np.arange(n) * 3) % 5).astype(np.int64)
    sekb = ((np.arange(n) * 3 + 2) % 5).astype(np.int64)
    s = rng.normal(size=n)
    col = (np.arange(n) % nu).astype(np.int64)
    W = rng.normal(size=(m, nu))
    kfl = (np.arange(n) % 3 != 0).astype(np.int8)
    ak[kfl == 0] = at[kfl == 0]
    bk[kfl == 0] = bt[kfl == 0]
    nxt = np.zeros(n, dtype=np.int8)
    nxt[1:-1:4] = 1
    kink5 = (ak, bk, kfl, seka, sekb)
    kink8 = (ak, bk, kfl, seka, sekb, ae, be, nxt)
    f_ref, v_ref, tf_ref, tv_ref = K._cpu_impl("numpy")
    f_tn, v_tn, tf_tn, tv_tn = K._cpu_impl("tenuon")
    worst = 0.0
    for use_tg in (False, True):
        for mode in (0, 1):
            for kin in (None, kink5, kink8):
                args = (mode, P, X, a, b, at, bt, d, rc2s, tgrc2, sg, tg, own, sp, edge, sea, seb, s, col, nu, use_tg, kin)
                worst = max(worst, _rel(f_tn(*args), f_ref(*args)))
        for warp in (W, None):
            for kin in (None, kink5, kink8):
                args = (P, X, a, b, at, bt, d, rc2s, tgrc2, sg, tg, own, sp, edge, sea, seb, s, col, warp, use_tg, kin)
                for got, ref in zip(v_tn(*args), v_ref(*args)):
                    worst = max(worst, _rel(got, ref))
    q = rng.normal(size=(m, 3))
    qn = rng.normal(size=(m, 3))
    p = rng.normal(size=(n, 3))
    gamma = rng.normal(size=n)
    gdir = np.array([1.0, 0.0, 0.0])
    gw = rng.normal(size=m)
    for use_tg in (False, True):
        worst = max(worst, _rel(tf_tn(q, qn, p, gamma, gdir, rc2s, tgrc2, sg, tg, use_tg),
                                tf_ref(q, qn, p, gamma, gdir, rc2s, tgrc2, sg, tg, use_tg)))
        for got, ref in zip(
            tv_tn(q, qn, p, gamma, gdir, rc2s, tgrc2, sg, tg, use_tg, gw),
            tv_ref(q, qn, p, gamma, gdir, rc2s, tgrc2, sg, tg, use_tg, gw),
        ):
            worst = max(worst, _rel(got, ref))
    return worst


def _panel3d_case():
    """Return small planar quad panels [m] and target points [m] for the 3-D panel checks."""
    nx, ny = 3, 2
    panels = []
    for iy in range(ny):
        for ix in range(nx):
            x0, x1 = ix / nx, (ix + 1) / nx
            y0, y1 = iy / ny, (iy + 1) / ny
            panels.append([[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]])
    panels = np.asarray(panels, dtype=np.float64)
    rng = np.random.default_rng(20261225)
    points = np.column_stack((rng.uniform(0.0, 1.0, 8), rng.uniform(0.0, 1.0, 8), rng.uniform(0.15, 0.5, 8)))
    return points, panels


def _check_panel3d() -> float:
    from ventorum.panel3d import kernels as pk

    from ventorum.utils import tenuon as tp

    tp.require()
    from ventorum.panel3d import kernels_tenuon as pkt

    points, panels = _panel3d_case()
    sigma = np.linspace(-0.5, 0.5, len(panels))
    sigma2 = np.column_stack((sigma, sigma * 0.5))
    worst = 0.0
    for far_ratio in (5.0, 6.0, np.inf):
        b_ref, c_ref = pk.influence_matrices(points, panels, far_ratio=far_ratio)
        b_tn, c_tn = pkt.influence_matrices_tenuon(points, panels, far_ratio=far_ratio)
        worst = max(worst, _rel(b_tn, b_ref), _rel(c_tn, c_ref))
        worst = max(
            worst,
            _rel(pkt.doublet_pair_matrix_tenuon(points, panels, None, far_ratio=far_ratio),
                 pk.doublet_potential(points, panels, far_ratio=far_ratio)),
            _rel(pkt.doublet_pair_matrix_tenuon(points, panels, panels, -1.0, far_ratio=far_ratio),
                 pk.doublet_pair_matrix(points, panels, panels, -1.0, far_ratio=far_ratio)),
        )
        for sig in (sigma, sigma2):
            worst = max(
                worst,
                _rel(pkt.source_rhs_tenuon(points, panels, sig, far_ratio=far_ratio),
                     pk.source_rhs(points, panels, sig, far_ratio=far_ratio)),
                _rel(pkt.source_pair_rhs_tenuon(points, panels, panels, -1.0, sig, far_ratio=far_ratio),
                     pk.source_pair_rhs(points, panels, panels, -1.0, sig, far_ratio=far_ratio)),
            )
            c_tn, r_tn = pkt.pair_system_tenuon(points, panels, panels, -1.0, sig, far_ratio=far_ratio)
            c_ref, r_ref = pk.pair_system(points, panels, panels, -1.0, sig, far_ratio=far_ratio)
            worst = max(worst, _rel(c_tn, c_ref), _rel(r_tn, r_ref))
        mirror = panels[:, ::-1, :].copy()
        mirror[:, :, 1] *= -1.0
        image = panels.copy()
        image[:, :, 2] = -2.0 - image[:, :, 2]
        sets = [panels, mirror, image, mirror.copy()]
        sets[3][:, :, 2] = -2.0 - sets[3][:, :, 2]
        ref_sets = sum(pk.doublet_potential(points, p, far_ratio=far_ratio) for p in sets)
        worst = max(worst, _rel(pkt.doublet_pair_sets_tenuon(points, sets, far_ratio=far_ratio), ref_sets))
        worst = max(
            worst,
            _rel(pkt.source_velocity_tenuon(points, panels, far_ratio=far_ratio),
                 pk.source_velocity(points, panels, far_ratio=far_ratio)),
            _rel(pkt.doublet_velocity_tenuon(points, panels, far_ratio=far_ratio),
                 pk.doublet_velocity(points, panels, far_ratio=far_ratio)),
        )
    a = np.arange(20.0, dtype=np.float64).reshape(4, 5)
    b = a * 0.5
    worst = max(
        worst,
        _rel(pkt.copy_to_fortran_tenuon(a), np.array(a, order="F", copy=True)),
        _rel(pkt.add_to_fortran_tenuon(a, b), np.add(a, b, order="F")),
    )
    return worst


def _check_panel2d() -> float:
    from ventorum.airfoil import airfoil
    from ventorum.panel2d import _elimination as elim
    from ventorum.panel2d import coupling, kernels_tenuon as ktn, solver as sv

    from ventorum.utils import tenuon as tp

    tp.require()
    nodes = airfoil("2412", n_points=41).coords
    layout = sv.panel_layout([nodes])
    field = nodes[:12] + np.array([0.01, 0.02])
    wake = np.array([nodes[-1], nodes[-1] + [0.3, 0.01], nodes[-1] + [0.8, 0.02]])
    ground = False
    gamma = np.linspace(0.1, 0.5, len(nodes))
    v_inf = np.array([1.0, 0.0])
    old = ktn._ENABLED
    try:
        ktn.set_enabled(False)
        ref = {
            "vortex": sv.vortex_stream_matrix(nodes, layout, field=field, ground=ground),
            "body": sv.body_source_stream_matrix(nodes, layout, field=field, ground=ground),
            "wake": sv.wake_source_stream_matrix(field, wake, ground=ground),
            "vel": coupling._velocity_matrices(field, nodes, layout, wake, ground),
            "vortex_vel": coupling._vortex_velocity(field, nodes, layout, gamma, ground, v_inf),
        }
        ktn.set_enabled(True)
        new = {
            "vortex": sv.vortex_stream_matrix(nodes, layout, field=field, ground=ground),
            "body": sv.body_source_stream_matrix(nodes, layout, field=field, ground=ground),
            "wake": sv.wake_source_stream_matrix(field, wake, ground=ground),
            "vel": coupling._velocity_matrices(field, nodes, layout, wake, ground),
            "vortex_vel": coupling._vortex_velocity(field, nodes, layout, gamma, ground, v_inf),
        }
    finally:
        ktn.set_enabled(old)
    worst = 0.0
    for name in ("vortex", "body", "wake", "vortex_vel"):
        worst = max(worst, _rel(new[name], ref[name]))
    for got, want in zip(new["vel"], ref["vel"]):
        worst = max(worst, _rel(got, want))

    rng = np.random.default_rng(20261226)
    nb, n = 2, 5
    jac = rng.normal(size=(nb, 3 * n, 3 * n))
    jac += 4.0 * np.eye(3 * n)[None, :, :]
    rhs = rng.normal(size=(nb, 3 * n))
    split = np.array([2, 1], dtype=np.int64)
    wall = 3
    mass = rng.normal(size=(nb, n))
    step = rng.normal(size=(nb, 3 * n))
    ju = rng.normal(size=(nb, 3 * n, n))
    dd_dx = rng.normal(size=(nb, n))
    dd_du = rng.normal(size=(nb, n))
    mat_m = rng.normal(size=(nb, n, n))
    jac_ref = jac.copy()
    jd = jac_ref[:, :, 1::3]
    jac_ref[:, :, 1::3] = jd * dd_dx[:, None, :] + (ju + jd * dd_du[:, None, :]) @ mat_m
    try:
        ktn.set_enabled(False)
        ref_steps = elim.reduce_stations_steps(jac, rhs, split, wall)
        ref_b2 = elim.reduce_right_side(
            jac, rhs * 0.5, split, wall, ref_steps[1], ref_steps[2], ref_steps[3], ref_steps[4]
        )
        ref_rec = elim.recover(rhs, ref_steps[0], ref_steps[1], mass, ref_steps[2])
        ref_cs = elim.check_serial(jac, rhs, step)
        ref_cp = elim.check_parallel(jac, rhs, step)
        ktn.set_enabled(True)
        a, b, bad, piv, scale = elim.reduce_stations_steps(jac, rhs, split, wall)
        b2 = elim.reduce_right_side(jac, rhs * 0.5, split, wall, b, bad, piv, scale)
        rec = elim.recover(rhs, a, b, mass, bad)
        cs = elim.check_serial(jac, rhs, step)
        cp = elim.check_parallel(jac, rhs, step)
        jac_tn = jac.copy()
        ktn.newton_matrix_inplace(jac_tn, ju, dd_dx, dd_du, mat_m)
    finally:
        ktn.set_enabled(old)
    worst = max(
        worst,
        _rel(a, ref_steps[0]),
        _rel(b, ref_steps[1]),
        _rel(b2, ref_b2),
        _rel(bad.astype(np.float64), ref_steps[2].astype(np.float64)),
        _rel(piv.astype(np.float64), ref_steps[3].astype(np.float64)),
        _rel(scale, ref_steps[4]),
        _rel(rec, ref_rec),
        _rel(cs.astype(np.float64), ref_cs.astype(np.float64)),
        _rel(cp.astype(np.float64), ref_cp.astype(np.float64)),
        _rel(jac_tn, jac_ref),
    )
    return worst


def _check_rings() -> float:
    from ventorum.aero import vortex_ring as VR
    from ventorum.aero import vortex_ring_tenuon as vrt

    from ventorum.utils import tenuon as tp

    tp.require()
    rng = np.random.default_rng(20261228)
    m, n = 19, 12
    P = rng.uniform(-1.5, 4.0, size=(m, 3))
    normals = rng.normal(size=(m, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    y = np.linspace(-2.0, 2.0, n)
    c0 = np.column_stack((np.zeros(n), y, 0.05 * y))
    c1 = c0 + np.array([0.0, 0.35, 0.02])
    c2 = c1 + np.array([0.9, 0.0, -0.03])
    c3 = c0 + np.array([0.9, 0.0, -0.03])
    corners = np.stack((c0, c1, c2, c3), axis=1)
    gamma = rng.normal(size=n)
    side_nodes = np.zeros((n, 2, 3, 3), dtype=np.float64)
    side_counts = np.zeros((n, 2), dtype=np.int64)
    for j in range(0, n, 2):
        cnt_r = (j % 3) + 1
        cnt_l = ((j + 1) % 3) + 1
        side_counts[j, 0] = cnt_r
        side_counts[j, 1] = cnt_l
        for s in range(cnt_r):
            frac = (s + 1) / (cnt_r + 1)
            side_nodes[j, 0, s] = (
                (1.0 - frac) * c1[j] + frac * c2[j] + np.array([0.0, 0.02, 0.04 * (s + 1)])
            )
        for s in range(cnt_l):
            frac = (s + 1) / (cnt_l + 1)
            side_nodes[j, 1, s] = (
                (1.0 - frac) * c3[j] + frac * c0[j] + np.array([0.0, -0.02, -0.03 * (s + 1)])
            )
    rc = rng.uniform(0.01, 0.05, size=n)
    rc2, _ = vrt.pack_rc2(rc, m, n)
    worst = 0.0
    for bent in (False, True):
        kw = {"side_nodes": side_nodes, "side_counts": side_counts} if bent else {}
        ref = VR.ring_velocity(P, corners, rc, backend="numpy", **kw)
        got = vrt.ring_velocity_tenuon(P, corners, rc2, **kw)
        worst = max(worst, _rel(got, ref))
        ref = VR._ring_velocity_sum(P, corners, rc, gamma, backend="numpy", **kw)
        got = vrt.ring_velocity_sum_tenuon(P, corners, gamma, rc2, **kw)
        worst = max(worst, _rel(got, ref))
        ref = VR.ring_normal_influence(P, normals, corners, rc, backend="numpy", **kw)
        got = vrt.ring_normal_influence_tenuon(P, normals, corners, rc2, **kw)
        worst = max(worst, _rel(got, ref))
    v_sum = VR._ring_velocity_sum(P, corners, rc, gamma, backend="numpy")
    ref_dot = (
        v_sum[:, 0] * normals[:, 0] + v_sum[:, 1] * normals[:, 1] + v_sum[:, 2] * normals[:, 2]
    )
    got_dot = vrt.ring_normal_sum_tenuon(P, normals, corners, gamma, rc2)
    worst = max(worst, _rel(got_dot, ref_dot))
    wake_dir = np.array([1.0, 0.0, 0.05])
    wake_dir /= np.linalg.norm(wake_dir)
    wake_dir_n = np.ascontiguousarray(np.broadcast_to(wake_dir, (n, 3)))
    for rc_w in (0.04, rc):
        rc2_w, _ = vrt.pack_rc2(rc_w, m, n)
        ref = VR.steady_wake_velocity(P, c3, c2, wake_dir, rc_w, backend="numpy")
        got = vrt.steady_wake_velocity_tenuon(P, c3, c2, wake_dir_n, rc2_w)
        worst = max(worst, _rel(got, ref))
        ref = VR.steady_wake_normal_influence(P, normals, c3, c2, wake_dir, rc_w, backend="numpy")
        got = vrt.steady_wake_normal_influence_tenuon(P, normals, c3, c2, wake_dir_n, rc2_w)
        worst = max(worst, _rel(got, ref))
    return worst


def _check_bodies() -> float:
    from ventorum.utils import tenuon as tp

    tp.require()
    core = tp.core()
    rng = np.random.default_rng(20261227)
    targets = rng.uniform(-2.0, 2.0, size=(23, 3))
    targets[:, 2] += 2.5
    points = rng.uniform(-1.5, 1.5, size=(11, 3))
    sources = rng.normal(size=11)
    doublets = rng.normal(size=(11, 3))
    out = np.empty((len(targets), 3), dtype=np.float64)
    core.laplace_line_singularity_eval_into(
        np.ascontiguousarray(targets), np.ascontiguousarray(points),
        np.ascontiguousarray(sources), np.ascontiguousarray(doublets), out, None, 0,
    )
    ref = np.empty_like(targets)
    for i, target in enumerate(targets):
        delta = target - points
        r2 = np.einsum("ij,ij->i", delta, delta)
        radial = sources - 3 * np.einsum("ij,ij->i", doublets, delta) / r2
        ref[i] = np.sum((radial[:, None] * delta + doublets) / (r2 * np.sqrt(r2))[:, None], axis=0)
    return _rel(out, ref / (4.0 * np.pi))


def _tolerance(scale_n: int) -> float:
    """Return the round-off tolerance of a kernel parity check for *scale_n* terms."""
    return float(64.0 * _EPS * max(1, scale_n))


#: Check name -> callable returning the largest relative error.
_CHECKS: dict[str, Callable[[], float]] = {
    "vortex.tensor": _check_vortex_tensor,
    "vortex.influence": _check_vortex_influence,
    "vortex.induced": _check_vortex_induced,
    "vortex.trefftz": _check_vortex_trefftz,
    "ring.kernels": _check_rings,
    "wake.polyline_diff": _check_wake_polyline_diff,
    "vjp.kernels": _check_vjp,
    "panel3d.kernels": _check_panel3d,
    "panel2d.kernels": _check_panel2d,
    "bodies.line_velocity": _check_bodies,
}
#: Check name -> tolerance.
_TOL: dict[str, float] = {name: _tolerance(64) for name in _CHECKS}
#: Version number of this parity check suite. Raise it when a check case, a
#: tolerance or the list of checks changes: saved ok and failed records of an
#: older suite are then stale, and the next selection runs the check again.
CHECK_SUITE_VERSION = 1

_last_record: dict[str, Any] | None = None
_last_failed: dict[str, Any] | None = None
#: Where the failed record of this process is kept: "file", "profile" or "memory".
_last_failed_where = "memory"
_parity_local = threading.local()


def check_names() -> list[str]:
    """Return the sorted names of the parity checks of this build."""
    return sorted(_CHECKS)


def _record_matches(record: Any, result: Any) -> bool:
    """Return True when *record* has the keys of *result* and of this Ventorum and check suite.

    The keys are the Tenuon version and capability key of *result*, the
    check names, the Ventorum version and :data:`CHECK_SUITE_VERSION`. A
    record without the last two keys (from an older Ventorum) does not match.
    """
    if not isinstance(record, dict):
        return False
    return (
        isinstance(record.get("parity_ok"), bool)
        and record.get("capability_key") == result.capability_key
        and record.get("version") == result.version
        and record.get("checks") == check_names()
        and record.get("ventorum_version") == _store.ventorum_version()
        and record.get("check_suite") == CHECK_SUITE_VERSION
    )


def _record_valid(record: Any) -> bool:
    """Return True when *record* belongs to the current capability set and build."""
    if not isinstance(record, dict) or record.get("parity_ok") is not True:
        return False
    from ventorum.utils import tenuon as tp

    result = tp.probe()
    if not result.ok:
        return False
    return _record_matches(record, result)


def profile_record_valid() -> bool:
    """Return True when the active machine profile holds a valid Tenuon parity record."""
    from ventorum.hardware import profile

    prof = profile.active_profile()
    if prof is None:
        return False
    settings = prof.get("settings")
    if not isinstance(settings, dict):
        return False
    return _record_valid(settings.get("tenuon"))


def _newer_failure(result: Any) -> dict[str, Any] | None:
    """Return the failed record of the last check of this process when no file holds it, or None.

    Such a record is newer than the records of the profile and of the parity
    file. The tuner check gives it (:func:`remember`, also without a tuner
    run that saves), and a write that fails. *result* is the capability probe
    of the installed Tenuon.
    """
    if _last_failed is None or _last_failed_where != "memory":
        return None
    return _matching_failed(_last_failed, result)


def tuned_tenuon_allowed() -> bool:
    """Return True when a tuned profile entry may select Tenuon.

    The capability probe must pass, the active profile must hold a valid
    parity record, and no later check of this process may have failed.
    """
    from ventorum.utils import tenuon as tp

    result = tp.probe()
    return bool(result.ok and _newer_failure(result) is None and profile_record_valid())


def run_parity_check() -> dict[str, Any]:
    """Run every wrapped-kernel parity check against the numpy reference and return the record.

    The record has the keys ``version``, ``capability_key``, ``parity_ok``,
    ``max_rel`` (largest relative error per check), ``tolerance``, ``failed``
    (error text per failed check), ``checks``, ``ventorum_version``,
    ``check_suite``, ``date`` (UTC, ISO 8601) and ``seconds``.
    """
    from ventorum.utils import tenuon as tp

    result = tp.probe()
    if not result.ok:
        detail = result.error or ", ".join(result.missing) or "unknown reason"
        raise RuntimeError(f"The Tenuon backend is not available: {detail}")
    start = time.perf_counter()
    max_rel: dict[str, float] = {}
    failed: dict[str, str] = {}
    # One check at a time: the checks switch the kernel backend of the process.
    with _store.check_lock:
        for name in check_names():
            try:
                max_rel[name] = float(_CHECKS[name]())
            except Exception as exc:  # noqa: BLE001 - report any failure in the record
                failed[name] = f"{type(exc).__name__}: {exc}"
    parity_ok = not failed and all(max_rel[name] <= _TOL[name] for name in check_names())
    return {
        "version": result.version,
        "capability_key": result.capability_key,
        "parity_ok": bool(parity_ok),
        "checks": check_names(),
        "max_rel": max_rel,
        "tolerance": {name: _TOL[name] for name in check_names()},
        "failed": failed,
        "ventorum_version": _store.ventorum_version(),
        "check_suite": CHECK_SUITE_VERSION,
        "date": _store.utc_date(),
        "seconds": float(time.perf_counter() - start),
    }


def failure_text(record: dict[str, Any]) -> str:
    """Return a short sentence with the measured errors of a failed parity record."""
    failed = record.get("failed", {})
    max_rel = record.get("max_rel", {})
    parts = []
    for name in record.get("checks", ()):
        if name in failed:
            continue
        value = max_rel.get(name)
        tol = _TOL.get(name)
        if value is None or tol is None or value > tol:
            parts.append(f"{name}: {value!r} > {tol!r}")
    parts += [f"{name}: {text}" for name, text in failed.items()]
    return "; ".join(parts) or "unknown error"


def _record_for_storage(record: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of *record* with the reason text of a failed record."""
    payload = dict(record)
    if not payload.get("parity_ok") and not payload.get("reason"):
        payload["reason"] = failure_text(payload)
    return payload


#: Prefix of the failure reason of the tuner gate (``ventorum.hardware.tuner._tenuon_gate``).
_GATE_REASON_PREFIX = "tenuon parity check failed: "


def _failed_reason(record: dict[str, Any]) -> str:
    """Return the saved failure reason of *record*, or its computed failure text.

    A reason that the tuner gate saved starts with "Tenuon parity check
    failed: ". The prefix is removed, because the refusal text says it.
    """
    reason = record.get("reason")
    if isinstance(reason, str) and reason.strip():
        text = reason.strip()
        if text.lower().startswith(_GATE_REASON_PREFIX):
            text = text[len(_GATE_REASON_PREFIX):]
        return text
    return failure_text(record)


def _matching_failed(record: Any, result: Any) -> dict[str, Any] | None:
    """Return the failed payload of *record* when it matches *result*, or None."""
    if not isinstance(record, dict) or record.get("parity_ok") is not False:
        return None
    if not _record_matches(record, result):
        return None
    return _record_for_storage(record)


def _fresh_failure_message(payload: dict[str, Any], where: str) -> str:
    """Return the refusal text of a parity check that ran now and failed; *where* is the place of its record."""
    text = "The tenuon parity check failed on this machine: " + _failed_reason(payload) + "."
    if where != "memory":
        place, how = _store.place_text(where)
        text += f" The result is saved {place}; a later selection is refused without a new check. To check again, {how}."
    return text


def _saved_failure_message(payload: dict[str, Any], where: str) -> str:
    """Return the refusal text of a saved failed record (no check ran now); *where* is the place of the record."""
    date = payload.get("date") or "an unknown date"
    place, how = _store.place_text(where)
    return (f"The tenuon parity check failed on this machine on {date} (a saved record {place}; "
            f"no new check ran): {_failed_reason(payload)}. To check again, {how}.")


def _save_active_profile(record: dict[str, Any]) -> bool:
    """Store the parity record in the active profile file when one exists (schema 4 and later keys)."""
    from ventorum.hardware import profile

    if profile.active_profile() is None:
        return False
    raw = profile.read_profile()
    if not isinstance(raw, dict) or raw.get("schema") not in profile.ACCEPTED_SCHEMAS:
        return False
    settings = raw.setdefault("settings", {})
    measurements = raw.setdefault("measurements", {})
    if not isinstance(settings, dict) or not isinstance(measurements, dict):
        return False
    payload = _record_for_storage(record)
    summary = {
        "parity_ok": bool(payload["parity_ok"]),
        "capability_key": payload["capability_key"],
        "version": payload["version"],
        "checks": list(payload["checks"]),
        "ventorum_version": payload.get("ventorum_version"),
        "check_suite": payload.get("check_suite"),
        "date": payload.get("date"),
    }
    if not payload["parity_ok"]:
        summary["failed"] = dict(payload.get("failed", {}))
        summary["reason"] = _failed_reason(payload)
    settings["tenuon"] = summary
    measurements["tenuon"] = payload
    try:
        profile.save_profile(raw)
    except OSError as exc:
        _store.warn_write_failed(profile.profile_path(), exc)
        return False
    return True


def _save_parity_file(record: dict[str, Any]) -> bool:
    """Store the parity record in ``tenuon_parity.json`` (without an active profile)."""
    payload = _record_for_storage(record)
    entry = {
        "version": payload.get("version"),
        "capability_key": payload.get("capability_key"),
        "fingerprint": _store.machine_fingerprint(),
        "ventorum_version": payload.get("ventorum_version"),
        "check_suite": payload.get("check_suite"),
        "record": payload,
    }
    try:
        return _store.save_entry("cpu", entry)
    except Exception as exc:  # noqa: BLE001 - a record write never fails the solve
        _store.warn_write_failed(_store.parity_file_path(), exc)
        return False


def _save_record(record: dict[str, Any]) -> bool:
    """Store *record* in the active profile when one exists, else in the parity file."""
    from ventorum.hardware import profile

    if profile.active_profile() is not None:
        return _save_active_profile(record)
    return _save_parity_file(record)


def ensure_parity() -> dict[str, Any]:
    """Return a valid parity record, or run the check once and record it.

    Without an active machine profile, the record is stored in
    ``tenuon_parity.json`` in the configuration folder. With an active
    profile, the record goes to the profile (schema 4 keys).

    Raises
    ------
    ValueError
        When Tenuon is not available, or when the parity check fails. The
        message includes the measured relative errors of each failed check.
        For a saved failed record (no check ran now), it also gives the date
        of the record, its place and how to run the check again.
    """
    global _last_record, _last_failed, _last_failed_where
    from ventorum.hardware import profile
    from ventorum.utils import tenuon as tp

    result = tp.probe()
    if not result.ok:
        raise ValueError("The tenuon kernel backend needs the tenuon package.")
    record = _saved_record(result)
    if record is not None:
        return record
    if getattr(_parity_local, "running", False):
        raise RuntimeError("The Tenuon parity check is already in progress.")
    with _store.check_lock:
        # Another thread can have run the check while this thread waited.
        record = _saved_record(result)
        if record is not None:
            return record
        prof = profile.active_profile()
        _parity_local.running = True
        try:
            record = run_parity_check()
        finally:
            _parity_local.running = False
        if not record["parity_ok"]:
            payload = _record_for_storage(record)
            _last_failed = payload
            saved = _save_record(payload)
            where = ("profile" if prof is not None else "file") if saved else "memory"
            _last_failed_where = where
            raise ValueError(_fresh_failure_message(payload, where))
        _last_record = record
        _last_failed = None
        _save_record(record)
        return record


def _saved_record(result: Any) -> dict[str, Any] | None:
    """Return the valid parity record of this process, the active profile or the parity file, or None.

    Raises
    ------
    ValueError
        When a saved failed record matches *result*, the capability probe of
        the installed Tenuon (see :func:`ensure_parity`).
    """
    global _last_record, _last_failed, _last_failed_where
    from ventorum.hardware import profile

    if _record_valid(_last_record):
        return _last_record  # type: ignore[return-value]
    newer = _newer_failure(result)
    if newer is not None:
        raise ValueError(_saved_failure_message(newer, "memory"))
    prof = profile.active_profile()
    if prof is not None:
        settings = prof.get("settings") if isinstance(prof.get("settings"), dict) else {}
        cand = settings.get("tenuon")
        if _record_valid(cand):
            _last_record = cand
            return cand
        measurements = prof.get("measurements") if isinstance(prof.get("measurements"), dict) else {}
        cand_m = measurements.get("tenuon")
        if _record_valid(cand_m):
            _last_record = cand_m
            return cand_m
        for candidate in (cand_m, cand):
            failed = _matching_failed(candidate, result)
            if failed is not None:
                _last_failed, _last_failed_where = failed, "profile"
                raise ValueError(_saved_failure_message(failed, "profile"))
        if _last_failed is not None and _matching_failed(_last_failed, result) is not None:
            raise ValueError(_saved_failure_message(_last_failed, _last_failed_where))
    else:
        if _last_failed is not None and _matching_failed(_last_failed, result) is not None:
            raise ValueError(_saved_failure_message(_last_failed, _last_failed_where))
        cand = _store.load_entry("cpu", result.version, result.capability_key, check_suite=CHECK_SUITE_VERSION)
        if _record_valid(cand):
            _last_record = cand
            return cand
        failed = _matching_failed(cand, result)
        if failed is not None:
            _last_failed, _last_failed_where = failed, _store.entry_place("cpu", cand)
            raise ValueError(_saved_failure_message(failed, _last_failed_where))
    return None


def remember(record: Any) -> bool:
    """Keep *record* as the parity record of this process when it matches this build.

    A matching ok record is kept for reuse and returns True. A matching failed
    record is kept to refuse the selection without a new check and returns
    False.

    Parameters
    ----------
    record : dict or None
        Parity record from the check.

    Returns
    -------
    bool
        True when *record* is a valid ok record for the current capability set.
    """
    global _last_record, _last_failed, _last_failed_where
    if not isinstance(record, dict):
        return False
    from ventorum.utils import tenuon as tp

    result = tp.probe()
    if not result.ok or not _record_matches(record, result):
        return False
    if record.get("parity_ok") is True:
        _last_record = record
        _last_failed = None
        return True
    if record.get("parity_ok") is False:
        _last_failed = _record_for_storage(record)
        _last_failed_where = "memory"
        _last_record = None
    return False


def note_saved_in_profile() -> None:
    """Record that the active profile now holds the last record of this process (after a saved tuner run)."""
    global _last_failed_where
    if _last_failed is not None:
        _last_failed_where = "profile"


def reset_cache() -> None:
    """Forget the in-process parity records and the parity file cache (for tests and tools)."""
    global _last_record, _last_failed, _last_failed_where
    _last_record = None
    _last_failed = None
    _last_failed_where = "memory"
    _store.reset_cache()
