# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Machine parity check of the Tenuon GPU kernel set against the Ventorum reference kernels.

The check runs fixed small cases of every Tenuon kernel family on the GPU
and compares the Tenuon results with the Ventorum numpy reference kernels
(float64 to round-off, float32 to the documented tolerance). The result is a
report with the largest error of every case, the tolerance table and the
capability set of the installed Tenuon build. :func:`record_tenuon_parity`
writes the report summary into the machine profile (keys ``gpu.tenuon`` of
schema 4 and later) when one is active, or into ``tenuon_parity.json`` in the
configuration folder otherwise. The GPU kernel choice accepts Tenuon only
with an ok record of the installed capability set, the current GPU, this
Ventorum version and this version of the check suite
(:data:`CHECK_SUITE_VERSION`); a record without the last two keys is stale.
"""

from __future__ import annotations

import math
import time

import numpy as np

#: Relative tolerances of the parity cases (max abs error over max abs reference, float64 arithmetic).
#: ``"float64"`` is the round-off tolerance of the kernel parity tests of Ventorum. It applies to every
#: float64 case, also to the solutions and the backward error of the dense solves. ``"float32"`` applies
#: to kernels and factors in float32, and ``"float32_output"`` to a float64 kernel with float32 output.
TOLERANCES = {
    "float64": 1.0e-12,
    "float32": 2.0e-5,
    "float32_output": 2.0e-7,
}

#: Cases of each kernel family. A case of this table that does not run fails the check.
CASES = {
    "lattice": ("normal_free", "tensor_free", "eval_free", "tensor_projected_free", "normal_ground", "tensor_ground",
                "eval_ground", "tensor_projected_ground", "kinked_6vertex"),
    "trefftz": ("wash_free", "wash_ground"),
    "vjp": ("g_targets", "g_target_vec", "g_target_rc2", "g_seg_a", "g_seg_b", "g_end_a", "g_end_b", "g_ray_dir",
            "g_src_rc2", "g_weight", "gq", "gqn", "g_tg_rc2", "gp", "ggamma", "g_rc2", "gd", "masked_forward_matrix",
            "masked_forward_vector"),
    "panel3d": ("B", "C", "source_rhs", "pair_C", "pair_R", "double_sets", "B_float32_output", "C_float32_output",
                "pair_C_float32_output", "double_sets_float32_output"),
    "panel2d": ("stream1_float64", "stream2_float64", "velocity1_float64", "velocity2_float64", "stream1_float32",
                "stream2_float32", "velocity1_float32", "velocity2_float32"),
    "bodies": ("line_velocity_float64", "line_velocity_float32"),
    "dense": ("float64", "float64_backward", "float32", "mixed_float64_precision"),
}

#: Kernel families of the parity check.
FAMILIES = tuple(CASES)

#: Version number of this GPU parity check suite. Raise it when a case, a
#: tolerance or the list of families changes: saved ok and failed records of
#: an older suite are then stale, and the next selection runs the check again.
#: A test pins the families, the case names and the tolerances to the number.
#: Version 2: the eval, masked-forward and double-sets cases, the float32
#: output of the pair and double-sets matrices, and the tolerance 1e-12 of
#: every float64 case.
CHECK_SUITE_VERSION = 2


def _rel(got, ref) -> tuple[float, float]:
    """Return (max abs difference, relative error) of *got* against *ref* in float64 arithmetic."""
    g = np.asarray(got, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    scale = float(np.max(np.abs(r))) if r.size else 0.0
    diff = float(np.max(np.abs(g - r))) if r.size else 0.0
    return diff, (diff / scale if scale > 0.0 else diff)


def _case(got, ref, tolerance: float) -> dict:
    """Return the result record of one parity comparison."""
    max_abs, rel = _rel(got, ref)
    return {"max_abs": max_abs, "rel": rel, "tolerance": float(tolerance), "pass": bool(rel <= tolerance)}


def _finish_family(name: str, cases: dict) -> tuple[dict, list[str]]:
    """Return the family report and its failure messages from the case records.

    A case of :data:`CASES` that is not in *cases* did not run (for example
    because an operator returned fewer outputs): it fails the family.
    """
    worst_case, worst = None, None
    errors = []
    for case_name, rec in cases.items():
        ratio = rec["rel"] / rec["tolerance"] if rec["tolerance"] > 0 else math.inf
        if worst is None or ratio > worst["ratio"]:
            worst = {"case": case_name, "rel": rec["rel"], "tolerance": rec["tolerance"], "ratio": ratio}
            worst_case = case_name
        if not rec["pass"]:
            errors.append(f"{name}.{case_name}: relative error {rec['rel']:.3e} > tolerance {rec['tolerance']:.1e}")
    missing = [case_name for case_name in CASES[name] if case_name not in cases]
    errors.extend(f"{name}.{case_name}: the case did not run" for case_name in missing)
    report = {"ok": not missing and all(rec["pass"] for rec in cases.values()),
              "worst": worst if worst is not None else {"case": worst_case, "rel": 0.0, "tolerance": 1.0, "ratio": 0.0},
              "cases": cases}
    return report, errors


# --------------------------------------------------------------------------- lattice and Trefftz
def _wing_and_tail(vt):
    wing = vt.LiftingSurface(name="parity wing", semi_span=4.0, dihedral=np.radians(5.0),
                             sections=[vt.WingSection(y_frac=0.0, chord=1.2),
                                       vt.WingSection(y_frac=1.0, chord=0.6)])
    tail = vt.LiftingSurface(name="parity tail", semi_span=1.2, position=np.array([3.5, 0.0, 0.2]),
                             sections=[vt.WingSection(y_frac=0.0, chord=0.5),
                                       vt.WingSection(y_frac=1.0, chord=0.4)])
    return vt.Aircraft(surfaces=[wing, tail])


def _lattice_data(vt, ground_flag: bool, K: int = 2):
    from ventorum.aero.system import (UnknownMap, build_sources, freestream_direction, make_ground_plane,
                                      panel_targets)
    from ventorum.geometry.lattice import build_lattice

    ac = _wing_and_tail(vt)
    lat = build_lattice(ac, vt.SolverSettings(n_panels=16, n_chord=4), collocation="vlm")
    n = lat.n_panels
    umap = UnknownMap(np.arange(n), np.arange(n), False)
    alphas = [math.radians(3.0), math.radians(8.0)][:K]
    wd = np.array([freestream_direction(a, 0.0) for a in alphas])
    grounds = [make_ground_plane(lat, 0.8, a, 0.0, 0.0, height_ref="min") if ground_flag else None for a in alphas]
    hs = [build_sources(lat, wd[k], umap, grounds[k]) for k in range(K)]
    tg = panel_targets(lat, np.arange(n))
    return lat, hs, tg, alphas, wd, grounds


def _vertices(hs) -> np.ndarray:
    if hs.a_kink is not None:
        return np.stack([hs.a_te, hs.a_kink, hs.a, hs.b, hs.b_kink, hs.b_te], axis=1)
    return np.stack([hs.a_te, hs.a, hs.b, hs.b_te], axis=1)


def _torus(a, dtype=None, device=None):
    """Return *a* as a device tensor (a copy when the numpy array is read-only)."""
    import torch

    if isinstance(a, np.ndarray) and not a.flags.writeable:
        a = a.copy()
    return torch.as_tensor(a, dtype=dtype, device=device)


def _check_lattice(vt, V, ops, device) -> dict:
    import torch

    cases: dict = {}
    for ground_flag in (False, True):
        tag = "ground" if ground_flag else "free"
        lat, hs, tg, alphas, wd, grounds = _lattice_data(vt, ground_flag, K=2)
        n = lat.n_panels
        K = len(alphas)
        P = np.ascontiguousarray(lat.cp)
        Nrm = np.ascontiguousarray(lat.normal_bc)
        tg_plain = V.Targets(group=tg.group, rc=tg.rc)
        use_tg = bool(np.unique(tg.group).size > 1)
        gamma_eval = np.ascontiguousarray(np.random.default_rng(13).uniform(0.2, 1.2, size=n))
        ref_n = np.zeros((K, n, n))
        ref_v = np.zeros((K, n, n, 3))
        ref_e = np.zeros((K, n, 3))
        for kk in range(K):
            ref_n[kk] = V.influence_matrix(P, Nrm, hs[kk], n, targets=tg_plain, ground=ground_flag).T
            ten = V.horseshoe_velocity_tensor(P, hs[kk], targets=tg_plain)
            acc = np.zeros((n, n, 3))
            np.add.at(acc, hs[kk].column, ten.transpose(1, 0, 2))
            ref_v[kk] = acc
            ref_e[kk] = V.induced_velocity(P, hs[kk], gamma_eval, targets=tg_plain)
        Pg = _torus(P, dtype=torch.float64, device=device)
        Ng = _torus(Nrm, dtype=torch.float64, device=device)
        tg_group = _torus(np.ascontiguousarray(tg.group.astype(np.int32)), dtype=torch.int32, device=device)
        tg_rc2 = _torus(np.ascontiguousarray(np.asarray(tg.rc, dtype=float) ** 2), dtype=torch.float64, device=device)
        got_n = np.zeros((K, n, n))
        got_v = np.zeros((K, n, n, 3))
        got_e = np.zeros((K, n, 3))
        for kk in range(K):
            h = hs[kk]
            vertices = _torus(np.ascontiguousarray(_vertices(h)), dtype=torch.float64, device=device)
            ray_dir = _torus(np.ascontiguousarray(h.wake_dir), dtype=torch.float64, device=device)
            scale = _torus(np.ascontiguousarray(h.sign), dtype=torch.float64, device=device)
            rc2 = _torus(np.ascontiguousarray(np.asarray(h.rc, dtype=float) ** 2), dtype=torch.float64, device=device)
            col = _torus(np.ascontiguousarray(h.column.astype(np.int32)), dtype=torch.int32, device=device)
            grp = _torus(np.ascontiguousarray(h.group.astype(np.int32)), dtype=torch.int32, device=device)
            res = ops.biot_savart_open_polyline_matrix(
                Pg, Ng, vertices, ray_dir=ray_dir, scale=scale, rc2=rc2, src_group=grp, col_index=col, n_cols=n,
                target_group=tg_group, target_rc2=tg_rc2, use_cross_group=use_tg, layout="col_major")
            got_n[kk] = res.T.to(torch.float64).cpu().numpy()
            ten_t = ops.biot_savart_open_polyline_tensor(
                Pg, vertices, ray_dir=ray_dir, scale=scale, rc2=rc2, src_group=grp, target_group=tg_group,
                target_rc2=tg_rc2, use_cross_group=use_tg)
            colsum = torch.zeros((n, res.shape[0], 3), dtype=torch.float64, device=device)
            colsum.index_add_(0, _torus(np.ascontiguousarray(h.column.astype(np.int64)), dtype=torch.int64,
                                        device=device), ten_t.permute(1, 0, 2))
            got_v[kk] = colsum.cpu().numpy()
            strength_e = gamma_eval if not ground_flag else np.concatenate([gamma_eval, -gamma_eval])
            got_e[kk] = ops.biot_savart_open_polyline_eval(
                Pg, vertices, ray_dir=ray_dir,
                strength=_torus(np.ascontiguousarray(strength_e), dtype=torch.float64, device=device),
                rc2=rc2, src_group=grp, target_group=tg_group, target_rc2=tg_rc2,
                use_cross_group=use_tg).to(torch.float64).cpu().numpy()
            del ten_t, colsum
        cases[f"normal_{tag}"] = _case(got_n, ref_n, TOLERANCES["float64"])
        cases[f"tensor_{tag}"] = _case(got_v, ref_v, TOLERANCES["float64"])
        cases[f"eval_{tag}"] = _case(got_e, ref_e, TOLERANCES["float64"])
        proj = np.einsum("kjic,ic->kji", got_v, Nrm)
        cases[f"tensor_projected_{tag}"] = _case(proj, got_n, TOLERANCES["float64"])
    # Deflected chordwise legs (6-vertex polyline, two core groups).
    from ventorum.aero.vortex import HorseshoeSet, Targets

    rng = np.random.default_rng(4)
    nk, mk = 14, 20
    ka = rng.uniform([0.2, -1.5, -0.1], [0.5, 1.5, 0.1], size=(nk, 3))
    kb = ka + np.array([0.02, 0.25, 0.0]) * rng.uniform(0.7, 1.3, size=(nk, 1))
    kat = ka + np.array([0.5, 0.0, 0.0])
    kbt = kb + np.array([0.5, 0.0, 0.0])
    kak = kat + 0.4 * (ka - kat)
    kbk = kb + 0.4 * (kbt - kb)
    kak[:, 2] -= 0.03
    kbk[:, 2] -= 0.03
    kwake = np.tile([math.cos(0.1), 0.0, math.sin(0.1)], (nk, 1))
    krc = np.full(nk, 0.04)
    kcol = np.arange(nk)
    kgrp = (np.arange(nk) % 2).astype(np.int64)
    khs = HorseshoeSet(a=ka, b=kb, a_te=kat, b_te=kbt, wake_dir=kwake, rc=krc, sign=np.ones(nk), column=kcol,
                       group=kgrp, a_kink=kak, b_kink=kbk)
    kP = rng.uniform([-1.0, -2.0, -0.5], [2.5, 2.0, 0.8], size=(mk, 3))
    kN = rng.normal(size=(mk, 3))
    kN /= np.linalg.norm(kN, axis=1, keepdims=True)
    ktg = Targets(group=(np.arange(mk) % 2).astype(np.int64), rc=np.full(mk, 0.03))
    kref = V.influence_matrix(kP, kN, khs, nk, targets=ktg).T
    kverts = np.stack([kat, kak, ka, kb, kbk, kbt], axis=1)
    kres = ops.biot_savart_open_polyline_matrix(
        _torus(kP, dtype=torch.float64, device=device), _torus(kN, dtype=torch.float64, device=device),
        _torus(np.ascontiguousarray(kverts), dtype=torch.float64, device=device),
        ray_dir=_torus(np.ascontiguousarray(kwake), dtype=torch.float64, device=device),
        scale=_torus(np.ones(nk), dtype=torch.float64, device=device),
        rc2=_torus(krc ** 2, dtype=torch.float64, device=device),
        src_group=_torus(kgrp.astype(np.int32), dtype=torch.int32, device=device),
        col_index=_torus(kcol.astype(np.int32), dtype=torch.int32, device=device), n_cols=nk,
        target_group=_torus(ktg.group.astype(np.int32), dtype=torch.int32, device=device),
        target_rc2=_torus(ktg.rc ** 2, dtype=torch.float64, device=device), use_cross_group=True,
        layout="col_major")
    cases["kinked_6vertex"] = _case(kres.T.cpu().numpy(), kref, TOLERANCES["float64"])
    return _finish_family("lattice", cases)


def _check_trefftz(vt, V, ops, device) -> dict:
    import torch
    from ventorum.aero.loads import _trefftz_core_data
    from ventorum.aero.vortex import Targets

    cases: dict = {}
    for ground_flag in (False, True):
        tag = "ground" if ground_flag else "free"
        lat, hs, tg, alphas, wd, grounds = _lattice_data(vt, ground_flag, K=2)
        K, n_s = len(alphas), lat.n_strips
        rng = np.random.default_rng(5)
        strip_gamma = np.ascontiguousarray(0.2 + rng.random((K, n_s)))
        WD = np.ascontiguousarray(wd, dtype=float)
        rc2_arr, sgroup, tgroup, trc2, use_tg = _trefftz_core_data(lat, ground_flag)
        rc2_arr = np.asarray(rc2_arr, dtype=float)
        n_vort = rc2_arr.size
        ref_w = np.zeros((K, n_s))
        got_w = np.zeros((K, n_s))
        rc2_g = _torus(rc2_arr, dtype=torch.float64, device=device)
        sgroup_g = _torus(np.ascontiguousarray(sgroup.astype(np.int32)), dtype=torch.int32, device=device)
        tgroup_g = _torus(np.ascontiguousarray(tgroup.astype(np.int32)), dtype=torch.int32, device=device)
        trc2_g = _torus(np.ascontiguousarray(trc2, dtype=float), dtype=torch.float64, device=device)
        tg_strip = Targets(group=np.asarray(tgroup), rc=np.sqrt(np.asarray(trc2, dtype=float)))
        te_l = np.asarray(lat.te_left, dtype=float)
        te_r = np.asarray(lat.te_right, dtype=float)
        cp_frac = np.asarray(lat.cp_frac, dtype=float)
        for kk in range(K):
            w = WD[kk]
            d = w / np.linalg.norm(w)
            gk_go = None if grounds[kk] is None else (np.asarray(grounds[kk].normal, dtype=float),
                                                       float(grounds[kk].offset))
            pl = te_l - (te_l @ d)[:, None] * d
            pr = te_r - (te_r @ d)[:, None] * d
            sv = pr - pl
            q = pl + cp_frac[:, None] * sv
            qn = np.cross(d, sv)
            qn = qn / np.maximum(np.linalg.norm(qn, axis=1), 1e-300)[:, None]
            pv = np.zeros((n_vort, 3))
            gv = np.zeros(n_vort)
            g = strip_gamma[kk]
            pv[:n_s] = pr
            pv[n_s:2 * n_s] = pl
            gv[:n_s] = g
            gv[n_s:2 * n_s] = -g
            if ground_flag:
                gk, go = gk_go
                for e, t in ((0, te_r), (1, te_l)):
                    refl = t - (2.0 * ((t @ gk) - go))[:, None] * gk
                    pi = refl - (refl @ d)[:, None] * d
                    sl = slice(2 * n_s + e * n_s, 2 * n_s + (e + 1) * n_s)
                    pv[sl] = pi
                    gv[sl] = -g if e == 0 else g
            if use_tg:
                ref_w[kk] = V.trefftz_normalwash(q, qn, pv, gv, d, np.sqrt(rc2_arr), group=np.asarray(sgroup),
                                                 targets=tg_strip)
            else:
                ref_w[kk] = V.trefftz_normalwash(q, qn, pv, gv, d, np.sqrt(rc2_arr))
            got = ops.biot_savart_2d_proj(
                _torus(np.ascontiguousarray(q), dtype=torch.float64, device=device),
                _torus(np.ascontiguousarray(qn), dtype=torch.float64, device=device),
                _torus(np.ascontiguousarray(pv), dtype=torch.float64, device=device),
                _torus(np.ascontiguousarray(gv), dtype=torch.float64, device=device),
                (float(d[0]), float(d[1]), float(d[2])), rc2=rc2_g, src_group=sgroup_g, target_group=tgroup_g,
                target_rc2=trc2_g, use_cross_group=bool(use_tg))
            got_w[kk] = got.cpu().numpy()
        cases[f"wash_{tag}"] = _case(got_w, ref_w, TOLERANCES["float64"])
    return _finish_family("trefftz", cases)


# --------------------------------------------------------------------------- panel3d
def _sphere_case(n_lat=6, n_lon=12, radius=1.0):
    from ventorum.reference.analytic3d import sphere_quad_mesh

    nodes, panels_idx = sphere_quad_mesh(radius, n_lat, n_lon)
    corners = np.ascontiguousarray(nodes[panels_idx])
    centroids = corners.mean(axis=1)
    far = np.array([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0], [4.0, 4.0, 4.0], [3.0, 0.0, 0.5]])
    targets = np.ascontiguousarray(np.vstack([centroids, far]))
    return corners, targets


def _check_panel3d(vt, ops, device) -> dict:
    import torch
    from ventorum.panel3d import kernels as PK

    rng = np.random.default_rng(21)
    corners, targets = _sphere_case(6, 12)
    M = corners.shape[0]
    corners_b = corners[:, ::-1, :].copy()
    corners_b[..., 2] = -1.6 - corners_b[..., 2]
    corners_b = np.ascontiguousarray(corners_b)
    sigma6 = np.ascontiguousarray(rng.standard_normal((M, 6)))
    sign = -1.0
    B_ref, C_ref = PK.influence_matrices(targets, corners, far_ratio=5.0)
    R_ref = PK.source_rhs(targets, corners, sigma6, far_ratio=5.0)
    Cpair_ref, Rpair_ref = PK.pair_system(targets, corners, corners_b, sign, sigma6, far_ratio=5.0)
    tg = _torus(targets, dtype=torch.float64, device=device)
    cg = _torus(corners, dtype=torch.float64, device=device)
    cbg = _torus(corners_b, dtype=torch.float64, device=device)
    geom = ops.precompute_polygons_3d(cg)
    geom_b = ops.precompute_polygons_3d(cbg)
    C_t, B_t = ops.laplace_polygon_matrices(tg, geom, plane_limit="minus_normal", far_field_ratio=5.0,
                                            far_field_mode="quadrupole", out_dtype="float64")
    s6g = _torus(sigma6, dtype=torch.float64, device=device)
    R_t = ops.laplace_polygon_single_matvec(tg, geom, s6g, far_field_ratio=5.0)
    Cpair_t, Rpair_t = ops.laplace_polygon_pair_system(tg, geom, geom_b, sign, s6g, far_field_ratio=5.0,
                                                       out_dtype="float64")
    Csets_t = ops.laplace_polygon_double_sets(
        tg, [geom, geom_b], weights=[1.0, sign], plane_limit="minus_normal", far_field_ratio=5.0,
        far_field_mode="quadrupole", out_dtype="float64", layout="row_major",
        stream=torch.cuda.current_stream(device))
    cases = {
        "B": _case(B_t.cpu().numpy(), B_ref, TOLERANCES["float64"]),
        "C": _case(C_t.cpu().numpy(), C_ref, TOLERANCES["float64"]),
        "source_rhs": _case(R_t.cpu().numpy(), R_ref, TOLERANCES["float64"]),
        "pair_C": _case(Cpair_t.cpu().numpy(), Cpair_ref, TOLERANCES["float64"]),
        "pair_R": _case(Rpair_t.cpu().numpy(), Rpair_ref, TOLERANCES["float64"]),
        "double_sets": _case(Csets_t.cpu().numpy(), Cpair_ref, TOLERANCES["float64"]),
    }
    C_t32, B_t32 = ops.laplace_polygon_matrices(tg, geom, plane_limit="minus_normal", far_field_ratio=5.0,
                                                far_field_mode="quadrupole", out_dtype="float32")
    # The two ground-effect operators with the float32 output that a float32 panel solve asks for.
    Cpair_t32, _ = ops.laplace_polygon_pair_system(tg, geom, geom_b, sign, s6g, far_field_ratio=5.0, out_dtype="float32")
    Csets_t32 = ops.laplace_polygon_double_sets(
        tg, [geom, geom_b], weights=[1.0, sign], plane_limit="minus_normal", far_field_ratio=5.0,
        far_field_mode="quadrupole", out_dtype="float32", layout="row_major",
        stream=torch.cuda.current_stream(device))
    for name, got, ref in (("B", B_t32, B_ref), ("C", C_t32, C_ref), ("pair_C", Cpair_t32, Cpair_ref),
                           ("double_sets", Csets_t32, Cpair_ref)):
        cases[f"{name}_float32_output"] = _case(got.to(torch.float64).cpu().numpy(), ref, TOLERANCES["float32_output"])
    return _finish_family("panel3d", cases)


# --------------------------------------------------------------------------- VJP
def _vjp_inputs(nt, ns, seed=600):
    rng = np.random.default_rng(seed)
    n_cols = max(4, ns // 4)

    def u(*shape):
        return rng.uniform(-2.0, 2.0, size=shape)

    c = {"targets": u(nt, 3), "target_vec": rng.normal(size=(nt, 3)),
         "seg_a": u(ns, 3), "seg_b": u(ns, 3), "end_a": u(ns, 3), "end_b": u(ns, 3)}
    rd = rng.normal(size=(ns, 3))
    c["ray_dir"] = rd / np.linalg.norm(rd, axis=1, keepdims=True)
    c["src_rc2"] = rng.uniform(5.0e-3, 5.0e-2, size=ns)
    c["target_rc2"] = rng.uniform(5.0e-3, 5.0e-2, size=nt)
    c["weight"] = rng.normal(size=ns)
    js, it = np.arange(ns), np.arange(nt)
    c["src_group"] = (js % 2).astype(np.int64)
    c["target_group"] = (it % 2).astype(np.int64)
    c["target_id"] = (it % 5).astype(np.int64)
    c["src_id"] = (js % 5).astype(np.int64)
    c["target_edge"] = (it % 11).astype(np.int64)
    c["edge_a"] = ((js * 2) % 11).astype(np.int64)
    c["edge_b"] = ((js * 2 + 1) % 11).astype(np.int64)
    c["col_index"] = (js % n_cols).astype(np.int64)
    c["adj_matrix"] = rng.normal(size=(nt, n_cols))
    c["n_cols"] = n_cols
    c["axis"] = np.array([0.0, 1.0, 0.0])
    c["p2d_src"] = u(ns, 3)
    c["p2d_str"] = rng.normal(size=ns)
    c["adj_2d"] = rng.normal(size=nt)
    return {k: (np.ascontiguousarray(v) if isinstance(v, np.ndarray) else v) for k, v in c.items()}


def _check_vjp(vt, ops, device) -> dict:
    import torch
    from ventorum.aero import vortex_vjp as NV

    c = _vjp_inputs(40, 40)
    ref = NV.horseshoe_vjp(
        c["targets"], c["target_vec"], c["seg_a"], c["seg_b"], c["end_a"], c["end_b"], c["ray_dir"],
        c["src_rc2"], c["target_rc2"], c["src_group"], c["target_group"], c["target_id"], c["src_id"],
        c["target_edge"], c["edge_a"], c["edge_b"], c["weight"], c["col_index"], c["adj_matrix"], True)
    g = {}
    for key, value in c.items():
        if not isinstance(value, np.ndarray):
            continue
        if value.dtype == np.float64:
            g[key] = _torus(value, dtype=torch.float64, device=device)
        else:
            g[key] = _torus(value.astype(np.int64), dtype=torch.int64, device=device)
    t_out = ops.biot_savart_open_polyline_vjp(
        g["targets"], g["target_vec"], g["seg_a"], g["seg_b"], g["end_a"], g["end_b"], g["ray_dir"], g["src_rc2"],
        target_rc2=g["target_rc2"], src_group=g["src_group"], target_group=g["target_group"],
        target_id=g["target_id"], src_id=g["src_id"], target_edge=g["target_edge"], edge_a=g["edge_a"],
        edge_b=g["edge_b"], weight=g["weight"], col_index=g["col_index"], adj_matrix=g["adj_matrix"],
        use_cross_group=True)
    names = ("g_targets", "g_target_vec", "g_target_rc2", "g_seg_a", "g_seg_b", "g_end_a", "g_end_b",
             "g_ray_dir", "g_src_rc2", "g_weight")
    cases = {}
    for i, name in enumerate(names):
        if i >= len(t_out):
            break
        cases[name] = _case(t_out[i].cpu().numpy(), ref[i], TOLERANCES["float64"])
    ref_t = NV.trefftz_vjp(c["targets"], c["target_vec"], c["p2d_src"], c["p2d_str"], c["axis"], c["src_rc2"],
                           c["target_rc2"], c["src_group"], c["target_group"], True, c["adj_2d"])
    sg_t = _torus(c["src_group"].astype(np.int32), dtype=torch.int32, device=device)
    tg_t = _torus(c["target_group"].astype(np.int32), dtype=torch.int32, device=device)
    t2 = ops.biot_savart_2d_proj_vjp(
        g["targets"], g["target_vec"], g["p2d_src"], g["p2d_str"], g["axis"], g["adj_2d"],
        rc2=g["src_rc2"], src_group=sg_t, target_group=tg_t, target_rc2=g["target_rc2"], use_cross_group=True)
    tnames = ("gq", "gqn", "g_tg_rc2", "gp", "ggamma", "g_rc2", "gd")
    for i, name in enumerate(tnames):
        if i >= len(t2):
            break
        cases[name] = _case(t2[i].cpu().numpy(), ref_t[i], TOLERANCES["float64"])
    i32 = {"src_group": c["src_group"], "target_group": c["target_group"], "target_id": c["target_id"],
           "src_id": c["src_id"], "target_edge": c["target_edge"], "edge_a": c["edge_a"], "edge_b": c["edge_b"],
           "col_index": c["col_index"]}
    i32 = {key: _torus(value.astype(np.int32), dtype=torch.int32, device=device) for key, value in i32.items()}
    common = dict(
        target_rc2=g["target_rc2"], src_group=i32["src_group"], target_group=i32["target_group"],
        target_id=i32["target_id"], src_id=i32["src_id"], target_edge=i32["target_edge"],
        edge_a=i32["edge_a"], edge_b=i32["edge_b"], weight=g["weight"], col_index=i32["col_index"],
        n_cols=int(c["n_cols"]), use_cross_group=True,
    )
    for mode, name in ((0, "masked_forward_matrix"), (1, "masked_forward_vector")):
        ref_m = NV.horseshoe_forward(
            c["targets"], c["target_vec"], c["seg_a"], c["seg_b"], c["end_a"], c["end_b"], c["ray_dir"],
            c["src_rc2"], c["target_rc2"], c["src_group"], c["target_group"], c["target_id"], c["src_id"],
            c["target_edge"], c["edge_a"], c["edge_b"], c["weight"], c["col_index"], c["n_cols"], mode, True)
        got_m = ops.biot_savart_open_polyline_masked_forward(
            g["targets"], g["seg_a"], g["seg_b"], g["end_a"], g["end_b"], g["ray_dir"], g["src_rc2"],
            target_vec=g["target_vec"] if mode == 0 else None, matrix_mode=(mode == 0),
            stream=torch.cuda.current_stream(device), **common)
        cases[name] = _case(got_m.to(torch.float64).cpu().numpy(), ref_m, TOLERANCES["float64"])
    return _finish_family("vjp", cases)


# --------------------------------------------------------------------------- 2D panel
def _naca0012_coordinates(n: int = 61) -> np.ndarray:
    beta = np.linspace(0.0, np.pi, n)
    x = 0.5 * (1.0 - np.cos(beta))
    yt = 5.0 * 0.12 * (0.2969 * np.sqrt(np.maximum(x, 1e-12)) - 0.1260 * x - 0.3516 * x**2
                       + 0.2843 * x**3 - 0.1036 * x**4)
    upper = np.column_stack([x, yt])[::-1]
    lower = np.column_stack([x, -yt])[1:]
    return np.vstack([upper, lower])


def _check_panel2d(vt, ops, device) -> dict:
    import torch
    from ventorum.panel2d import influence as inf

    nodes = _naca0012_coordinates(65)
    ps = np.ascontiguousarray(nodes[:-1])
    pe = np.ascontiguousarray(nodes[1:])
    mid = 0.5 * (ps + pe)
    dx = pe[:, 0] - ps[:, 0]
    dy = pe[:, 1] - ps[:, 1]
    ln = np.hypot(dx, dy)
    tx = dx / ln
    ty = dy / ln
    targets = np.ascontiguousarray(mid + 0.05 * np.stack([-ty, tx], axis=1))
    xi, eta, length, _ = inf.compute_panel_local_coordinates_numpy(targets, ps, pe)
    eta_c = inf._clean_eta(np, eta, length)
    psi1_np, psi2_np = inf.linear_vortex_stream_influence(xi, eta_c, length)
    u1, v1, u2, v2 = inf.linear_vortex_velocity_influence(xi, eta, length)
    g1_np = np.stack([u1 * tx[None, :] - v1 * ty[None, :], u1 * ty[None, :] + v1 * tx[None, :]], axis=1)
    g2_np = np.stack([u2 * tx[None, :] - v2 * ty[None, :], u2 * ty[None, :] + v2 * tx[None, :]], axis=1)
    cases = {}
    for precision, dtype in (("float64", torch.float64), ("float32", torch.float32)):
        tol = TOLERANCES["float64"] if precision == "float64" else TOLERANCES["float32"]
        tg_t = _torus(targets, dtype=dtype, device=device)
        ps_t = _torus(ps, dtype=dtype, device=device)
        pe_t = _torus(pe, dtype=dtype, device=device)
        s1, s2 = ops.laplace_2d_segment_stream_linear(tg_t, ps_t, pe_t)
        t1, t2 = ops.laplace_2d_segment_velocity_linear(tg_t, ps_t, pe_t)
        cases[f"stream1_{precision}"] = _case(s1.to(torch.float64).cpu().numpy(), psi1_np, tol)
        cases[f"stream2_{precision}"] = _case(s2.to(torch.float64).cpu().numpy(), psi2_np, tol)
        cases[f"velocity1_{precision}"] = _case(t1.to(torch.float64).cpu().numpy(), g1_np, tol)
        cases[f"velocity2_{precision}"] = _case(t2.to(torch.float64).cpu().numpy(), g2_np, tol)
    return _finish_family("panel2d", cases)


# --------------------------------------------------------------------------- bodies
def _check_bodies(vt, ops, device) -> dict:
    import torch
    from ventorum.bodies import aerodynamics as BA

    rng = np.random.default_rng(91)
    targets = np.ascontiguousarray(rng.uniform(-2.0, 2.0, size=(64, 3)))
    sources = np.ascontiguousarray(rng.uniform(-0.5, 0.5, size=(32, 3)) * np.array([3.0, 0.2, 0.2]))
    mono = np.ascontiguousarray(rng.standard_normal(32))
    dip = np.ascontiguousarray(rng.standard_normal((32, 3)))
    ref = BA.line_velocity(targets, sources, mono, dip)
    cases = {}
    for precision, dtype in (("float64", torch.float64), ("float32", torch.float32)):
        tol = TOLERANCES["float64"] if precision == "float64" else TOLERANCES["float32"]
        got = ops.laplace_line_singularity_eval(
            _torus(targets, dtype=dtype, device=device), _torus(sources, dtype=dtype, device=device),
            _torus(mono, dtype=dtype, device=device), _torus(dip, dtype=dtype, device=device))
        cases[f"line_velocity_{precision}"] = _case(got.to(torch.float64).cpu().numpy(), ref, tol)
    return _finish_family("bodies", cases)


# --------------------------------------------------------------------------- dense solves
def _f_order(a, np_dtype: str) -> np.ndarray:
    return np.asfortranarray(np.asarray(a, dtype=np_dtype))


def _backward(A, x, b) -> float:
    r = A.astype(np.float64) @ x.astype(np.float64) - b.astype(np.float64)
    den = (np.linalg.norm(A.astype(np.float64)) * np.linalg.norm(x.astype(np.float64))
           + np.linalg.norm(b.astype(np.float64)))
    return float(np.linalg.norm(r.reshape(-1)) / max(den, 1e-300))


def _check_dense(vt, ops, device) -> dict:
    import torch

    rng = np.random.default_rng(77)
    n = 64
    A = rng.standard_normal((n, n)) / math.sqrt(n) + 4.0 * np.eye(n)
    B = rng.standard_normal((n, 3))
    x_ref = np.linalg.solve(A, B)
    Af = torch.from_numpy(_f_order(A, np.float64)).to(device)
    Bf = torch.from_numpy(_f_order(B, np.float64)).to(device)
    lu = ops.DenseLU("float64")
    lu.factorize(Af)
    lu.solve(Bf)
    x_ten = Bf.cpu().numpy().astype(np.float64)
    cases = {"float64": _case(x_ten, x_ref, TOLERANCES["float64"])}
    backward = _backward(A, x_ten, B)
    cases["float64_backward"] = {"max_abs": backward, "rel": backward, "tolerance": TOLERANCES["float64"],
                                 "pass": bool(backward <= TOLERANCES["float64"])}
    n2 = 320
    A64 = (rng.standard_normal((n2, n2)) / math.sqrt(n2) + 4.0 * np.eye(n2)).astype(np.float64)
    B64 = rng.standard_normal((n2, 6))
    x64_ref = np.linalg.solve(A64, B64)
    A32 = A64.astype(np.float32)
    A32f = torch.from_numpy(_f_order(A32, np.float32)).to(device)
    B32f = torch.from_numpy(_f_order(B64.astype(np.float32), np.float32)).to(device)
    lu32 = ops.DenseLU("float32")
    lu32.factorize(A32f)
    lu32.solve(B32f)
    x32 = B32f.cpu().numpy().astype(np.float64)
    cases["float32"] = _case(x32, x64_ref, TOLERANCES["float32"])
    A64f = torch.from_numpy(_f_order(A64, np.float64)).to(device)
    B64f = torch.from_numpy(_f_order(B64, np.float64)).to(device)
    lu_mix = ops.DenseLU("float64", mixed_precision=True)
    lu_mix.factorize(A64f)
    lu_mix.solve(B64f)
    x_mix = B64f.cpu().numpy()
    cases["mixed_float64_precision"] = _case(x_mix, x64_ref, TOLERANCES["float64"])
    return _finish_family("dense", cases)


# --------------------------------------------------------------------------- entry points
def check_tenuon_parity(families=None, device=None) -> dict:
    """Run the fixed parity cases of Tenuon on the GPU and return the report.

    The numpy reference kernels of the check apply in the calling thread
    only. The CPU solves of other threads keep their kernels during the
    check. A solve that needs a Tenuon record that does not exist yet waits
    for the check.

    Parameters
    ----------
    families : sequence of str or None, optional
        Kernel families to check (subset of :data:`FAMILIES`); None checks
        all families.
    device : str, torch.device or None, optional
        PyTorch device of the cases. None uses the GPU of the lattice
        pipelines (``"cuda:0"``), also when another CUDA device is current.

    Returns
    -------
    dict
        Report with ``ok`` (all cases pass), ``worst`` (largest error per
        family), ``families`` (per-case errors and tolerances), ``errors``
        (failed cases with their measured errors), ``tolerances``,
        ``version``, ``device`` and ``gpu`` (the device of the cases and its
        GPU name), ``capabilities``, ``ventorum_version``, ``check_suite``,
        ``date`` (UTC, ISO 8601) and ``seconds``.

    Raises
    ------
    RuntimeError
        If the free GPU memory is too small for the cases, or Tenuon is not
        available.
    """
    from ventorum.gpu import tenuon_support
    from ventorum.gpu.tenuon_support import tenuon_available

    t0 = time.perf_counter()
    ok_avail, reason = tenuon_available()
    if not ok_avail:
        raise RuntimeError(f"Tenuon is not available: {reason}")
    import torch

    # The operators get tensors of this device while the current CUDA device
    # stays as it is, as in the lattice pipelines.
    device = tenuon_support.lattice_device() if device is None else torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    free, _total = torch.cuda.mem_get_info(device)
    if free < 0.5 * 1024 ** 3:
        raise RuntimeError(f"Not enough free GPU memory for the Tenuon parity check: {free / 2**30:.2f} GiB free.")
    meta = tenuon_support.tenuon_metadata()
    selected = list(FAMILIES) if families is None else list(families)
    unknown = [name for name in selected if name not in FAMILIES]
    if unknown:
        raise ValueError(f"Unknown parity families {unknown}; use a subset of {FAMILIES}.")
    from tenuon import ops

    import ventorum as vt
    from ventorum.aero import vortex as V
    from ventorum.utils import tenuon_parity_store as store

    checks = {
        "lattice": lambda: _check_lattice(vt, V, ops, device),
        "trefftz": lambda: _check_trefftz(vt, V, ops, device),
        "vjp": lambda: _check_vjp(vt, ops, device),
        "panel3d": lambda: _check_panel3d(vt, ops, device),
        "panel2d": lambda: _check_panel2d(vt, ops, device),
        "bodies": lambda: _check_bodies(vt, ops, device),
        "dense": lambda: _check_dense(vt, ops, device),
    }
    families_report: dict = {}
    worst: dict = {}
    errors: list[str] = []
    # One check at a time. The numpy reference applies in this thread only: the
    # CPU kernel setting of the process, and the solves of other threads, stay.
    with store.check_lock, V._backend_in_this_thread("numpy"):
        for name in selected:
            try:
                family_report, family_errors = checks[name]()
            except Exception as exc:  # noqa: BLE001 - a failed family is a failed parity check
                message = f"{name}: {type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"
                families_report[name] = {"ok": False, "worst": {}, "cases": {}, "error": message}
                worst[name] = {"case": "error", "rel": math.inf, "tolerance": 1.0, "ratio": math.inf}
                errors.append(message)
                continue
            families_report[name] = family_report
            worst[name] = family_report["worst"]
            errors.extend(family_errors)
    ok = bool(errors == [] and all(rep["ok"] for rep in families_report.values()))

    return {
        "ok": ok,
        "parity": "ok" if ok else "failed",
        "version": meta.get("version"),
        "device": str(device),
        "gpu": tenuon_support.device_name(device),
        "capabilities": meta.get("capabilities"),
        "ventorum_version": store.ventorum_version(),
        "check_suite": CHECK_SUITE_VERSION,
        "date": store.utc_date(),
        "tolerances": dict(TOLERANCES),
        "worst": worst,
        "families": families_report,
        "errors": errors,
        "seconds": round(time.perf_counter() - t0, 2),
    }


def parity_record(report: dict) -> dict:
    """Return the profile record of a parity *report* without writing the profile.

    The record holds the parity result (``"ok"`` only when the report is ok
    and covers every family), the version, the GPU name, the capability set,
    the Ventorum version and the check-suite version of the report (the
    running Ventorum and :data:`CHECK_SUITE_VERSION` when the report has no
    such key), the date of the check (UTC; now when the report has no date),
    the tolerances, the worst errors, the family results, the errors and the
    run time.
    """
    from ventorum.utils import tenuon_parity_store as store

    families = {name: bool(rep.get("ok")) for name, rep in report.get("families", {}).items()}
    errors = list(report.get("errors", []))
    complete = all(families.get(name) is True for name in FAMILIES)
    if report.get("ok") and not complete:
        errors.append("The parity check did not cover every kernel family: " + ", ".join(sorted(families)) + ".")
    return {
        "parity": "ok" if report.get("ok") and complete else "failed",
        "version": report.get("version"),
        "gpu": report.get("gpu"),
        "capabilities": report.get("capabilities"),
        "ventorum_version": report.get("ventorum_version", store.ventorum_version()),
        "check_suite": report.get("check_suite", CHECK_SUITE_VERSION),
        "date": report.get("date") or store.utc_date(),
        "tolerances": report.get("tolerances"),
        "worst": {name: report["worst"][name] for name in report.get("worst", {})},
        "families": families,
        "errors": errors,
        "seconds": report.get("seconds"),
    }


def _store_entry(record: dict) -> dict:
    """Return the entry of the parity *record* for :mod:`ventorum.utils.tenuon_parity_store`."""
    from ventorum.utils import tenuon_parity_store as store

    return {
        "version": record.get("version"),
        "capability_key": store.capability_key(record.get("capabilities")),
        "fingerprint": store.machine_fingerprint(),
        "gpu": record.get("gpu"),
        "ventorum_version": record.get("ventorum_version"),
        "check_suite": record.get("check_suite"),
        "record": record,
    }


def remember_tenuon_parity(record: dict) -> None:
    """Keep the parity *record* of a new check in the memory of this process, without a write.

    A record in memory is newer than the profile that the process loaded, so
    it is the one that applies. The tuner calls this after its own check: it
    saves the record later, with the new profile.
    """
    from ventorum.utils import tenuon_parity_store as store

    store.remember_entry("gpu", _store_entry(record))


def record_from_parity_file(memory_only: bool = False) -> dict | None:
    """Return the stored GPU parity record from memory or ``tenuon_parity.json``, or None.

    The entry must match the Tenuon version, the capability key, the machine
    fingerprint, the GPU name, the Ventorum version and the check-suite
    version (:data:`CHECK_SUITE_VERSION`) of this process. A missing, stale
    or unreadable file gives None. With *memory_only* the file does not
    count: the result is the record of the last check of this process, or None.
    """
    from ventorum.gpu import tenuon_support
    from ventorum.utils import tenuon_parity_store as store

    if memory_only and not store.in_memory("gpu"):
        return None
    capabilities = tenuon_support.tenuon_capabilities()
    if capabilities is None:
        return None
    meta = tenuon_support.tenuon_metadata()
    cap_key = store.capability_key(capabilities)
    return store.load_entry("gpu", meta.get("version"), cap_key, check_suite=CHECK_SUITE_VERSION,
                            gpu=meta.get("gpu"), memory_only=memory_only)


def record_tenuon_parity(report: dict) -> dict:
    """Write the parity summary of *report* and return the record.

    With an active machine profile, the record goes to ``settings.gpu.tenuon``
    (schema 4 and later) and the other keys of the profile stay. Without an
    active profile, the record goes to ``tenuon_parity.json`` in the
    configuration folder and no machine profile is created. In both cases the
    record also stays in the memory of this process, where it applies before
    the record of the profile: a write that fails does not lose it, and an
    older record that stays on the disk does not hide it. The record holds
    the parity result, the version, the GPU name, the capability set, the
    Ventorum version, the check-suite version, the tolerances, the worst
    errors, the family results, the errors and the run time.

    A partial check (some families only) that passes says nothing about the
    other families. It is not stored: a complete record stays as it is, and
    without one the next selection runs every family. A partial check that
    fails is a failed check: it is stored and stops Tenuon. A check on
    another GPU than the one of the lattice pipelines (``report["device"]``)
    is not stored either: the record says whether these pipelines may use
    Tenuon.
    """
    from ventorum.gpu import tenuon_support
    from ventorum.hardware import profile as prof
    from ventorum.utils import tenuon_parity_store as store

    record = parity_record(report)
    if report.get("ok") and record["parity"] != "ok":
        return record
    if report.get("device") not in (None, str(tenuon_support.lattice_device())):
        return record
    entry = _store_entry(record)
    if prof.active_profile() is None:
        store.save_entry("gpu", entry)
        return record
    data = prof.read_profile()
    if (not isinstance(data, dict) or data.get("schema") not in prof.ACCEPTED_SCHEMAS
            or data.get("fingerprint") != entry["fingerprint"]):
        store.remember_entry("gpu", entry)
        return record
    settings = data.setdefault("settings", {})
    if not isinstance(settings, dict):
        settings = data["settings"] = {}
    gpu_settings = settings.setdefault("gpu", {})
    if not isinstance(gpu_settings, dict):
        gpu_settings = settings["gpu"] = {}
    gpu_settings["tenuon"] = record
    try:
        prof.save_profile(data)
    except OSError as exc:
        store.warn_write_failed(prof.profile_path(), exc)
    # Keep the record in memory also after a write that worked: this process
    # loads the profile again, and it can find an older record there when
    # another process replaces the file.
    store.remember_entry("gpu", entry)
    return record
