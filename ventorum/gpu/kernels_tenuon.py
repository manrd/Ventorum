# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tenuon kernels of the lattice GPU pipelines.

The functions call the public Tenuon CUDA operators (https://github.com/manrd/Tenuon,
MIT) for the lattice steps that Tenuon covers in float64: the VLM normal
influence matrix, the lifting-line velocity tensor and normal influence, the
induced velocities at the load points and the Trefftz-plane normal wash.
Ground images are appended to the source list as mirrored sources with the
opposite sign (Tenuon has no ground-plane argument). Tenuon has no batch
axis, so a batch of K cases is K calls.

The lattice geometry (vertex tables, core radii, groups) is kept on the GPU
cache of the device lattice (``dl._cache``); the tensors count in the GPU
memory accounting of the cached lattices.
"""

from __future__ import annotations

import torch

_F64 = torch.float64


def _ops():
    """Return the Tenuon operator module (imported only when a Tenuon call runs)."""
    from tenuon import ops

    return ops


def _stream(device) -> torch.cuda.Stream:
    """Return the current PyTorch CUDA stream of *device*."""
    return torch.cuda.current_stream(device)


def _vertices(dl) -> torch.Tensor:
    """Return the cached polyline vertices ``(n_panels, n_verts, 3)`` of the lattice (float64, GPU)."""
    key = "tenuon_vertices"
    verts = dl._cache.get(key)
    if verts is None:
        t = dl.t
        kinked = int(getattr(getattr(dl, "sources", None), "n_kink", 0)) > 0
        if kinked:
            verts = torch.stack([t["ATE"], t["AK"], t["A"], t["B"], t["BK"], t["BTE"]], dim=1)
        else:
            verts = torch.stack([t["ATE"], t["A"], t["B"], t["BTE"]], dim=1)
        verts = verts.to(_F64).contiguous()
        dl._cache[key] = verts
    return verts


def _base_source_data(dl) -> dict:
    """Return the cached per-lattice Tenuon source data (core radii, groups, signs)."""
    data = dl._cache.get("tenuon_base")
    if data is None:
        n = dl.n_panels
        dev = dl.t["rc2"].device
        ones = torch.ones(n, dtype=_F64, device=dev)
        rc2 = dl.t["rc2"].to(_F64).contiguous()
        group = dl.t["group"].to(torch.int32).contiguous()
        data = {
            "ones": ones, "rc2": rc2, "group": group,
            "scale_img": torch.cat([ones, -ones]).contiguous(),
            "rc2_img": torch.cat([rc2, rc2]).contiguous(),
            "group_img": torch.cat([group, group]).contiguous(),
        }
        dl._cache["tenuon_base"] = data
    return data


def _columns(dl, md) -> dict:
    """Return the cached source-to-unknown column indices of the unknown map of *md*."""
    data = md.get("_tenuon_columns")
    if data is None:
        col64 = md["panel_column"].contiguous()
        col32 = col64.to(torch.int32).contiguous()
        data = {"col64": col64, "col32": col32,
                "col32_img": torch.cat([col32, col32]).contiguous(),
                "col64_img": torch.cat([col64, col64]).contiguous()}
        md["_tenuon_columns"] = data
    return data


def _mirror_points(points: torch.Tensor, gk: torch.Tensor, go: torch.Tensor) -> torch.Tensor:
    """Return the mirror images of *points* ``(n, ..., 3)`` in the plane (gk, go)."""
    dot = torch.matmul(points, gk)
    return points - (2.0 * (dot - go)).unsqueeze(-1) * gk


def _mirror_direction(d: torch.Tensor, gk: torch.Tensor) -> torch.Tensor:
    """Return the mirror image of the unit direction *d* in the plane normal *gk*."""
    return d - 2.0 * torch.dot(d, gk) * gk


def _sources(dl, cs, k: int, md: dict | None = None) -> tuple:
    """Return the Tenuon source arrays of case *k*: vertices, ray_dir, scale, rc2, group, col32, col64.

    Without ground effect the real sources are one polyline per panel. With
    ground effect the mirrored sources of the case are appended with sign -1
    and the same column map; the targets are the same.
    """
    n = dl.n_panels
    base = _base_source_data(dl)
    verts = _vertices(dl)
    d = cs.D[k].to(_F64).contiguous()
    ray_dir = d[None, :].expand(n, 3).contiguous()
    cols = _columns(dl, md) if md is not None else None
    if not cs.n_img:
        return verts, ray_dir, base["ones"], base["rc2"], base["group"], cols, None
    gk = cs.GK[k].to(_F64).contiguous()
    go = cs.GO[k].to(_F64).reshape(())
    img_verts = _mirror_points(verts, gk, go).contiguous()
    img_dir = _mirror_direction(d, gk)[None, :].expand(n, 3).contiguous()
    vertices = torch.cat([verts, img_verts], dim=0).contiguous()
    ray_dir = torch.cat([ray_dir, img_dir], dim=0).contiguous()
    return (vertices, ray_dir, base["scale_img"], base["rc2_img"], base["group_img"], cols, True)


def _col_arrays(cols: dict, img: bool) -> tuple[torch.Tensor, torch.Tensor]:
    if cols is None:
        raise ValueError("A Tenuon influence matrix needs the unknown map columns.")
    if img:
        return cols["col32_img"], cols["col64_img"]
    return cols["col32"], cols["col64"]


def vlm_influence(dl, md: dict, cs, k0: int, k1: int) -> torch.Tensor:
    """Return the transposed normal-velocity influence matrices ``(K, n, n)`` of cases k0..k1."""
    ops = _ops()
    pts = md["pts"]
    P = pts.P.to(_F64).contiguous()
    N = pts.N.to(_F64).contiguous()
    tgroup = pts.group.contiguous()
    trc2 = pts.rc2.to(_F64).contiguous()
    n = md["n"]
    K = k1 - k0
    dev = P.device
    out = torch.empty((K, n, n), dtype=_F64, device=dev)
    stream = _stream(dev)
    use_tg = bool(dl.use_tg)
    for j in range(K):
        vertices, ray_dir, scale, rc2, group, cols, img = _sources(dl, cs, k0 + j, md)
        col32, _ = _col_arrays(cols, img)
        res = ops.biot_savart_open_polyline_matrix(
            P, N, vertices, ray_dir=ray_dir, scale=scale, rc2=rc2, src_group=group, col_index=col32,
            n_cols=n, target_group=tgroup, target_rc2=trc2, use_cross_group=use_tg, layout="col_major",
            stream=stream)
        out[j] = res.T
    return out


def llt_influence(dl, md: dict, cs, k0: int, k1: int, want_v: bool = True, *, section: bool = False):
    """Return the velocity tensor ``(K, n, n, 3)`` and the normal influence ``(K, n, n)`` of cases k0..k1."""
    ops = _ops()
    pts = md["section"] if section else md["pts"]
    P = pts.P.to(_F64).contiguous()
    N = pts.N.to(_F64).contiguous()
    tgroup = pts.group.contiguous()
    trc2 = pts.rc2.to(_F64).contiguous()
    n = md["n"]
    K = k1 - k0
    dev = P.device
    stream = _stream(dev)
    use_tg = bool(dl.use_tg)
    An = torch.empty((K, n, n), dtype=_F64, device=dev)
    Vt = torch.empty((K, n, n, 3) if want_v else (1, 1, 1, 3), dtype=_F64, device=dev)
    m = P.shape[0]
    for j in range(K):
        vertices, ray_dir, scale, rc2, group, cols, img = _sources(dl, cs, k0 + j, md)
        col32, col64 = _col_arrays(cols, img)
        if not want_v:
            res = ops.biot_savart_open_polyline_matrix(
                P, N, vertices, ray_dir=ray_dir, scale=scale, rc2=rc2, src_group=group, col_index=col32,
                n_cols=n, target_group=tgroup, target_rc2=trc2, use_cross_group=use_tg, layout="col_major",
                stream=stream)
            An[j] = res.T
            continue
        ten = ops.biot_savart_open_polyline_tensor(
            P, vertices, ray_dir=ray_dir, scale=scale, rc2=rc2, src_group=group, target_group=tgroup,
            target_rc2=trc2, use_cross_group=use_tg, stream=stream)
        acc = torch.zeros((n, m, 3), dtype=_F64, device=dev)
        acc.index_add_(0, col64, ten.permute(1, 0, 2))
        Vt[j] = acc
        proj = torch.sum(ten * N[:, None, :], dim=-1)
        an = torch.zeros((n, m), dtype=_F64, device=dev)
        an.index_add_(0, col64, proj.T)
        An[j] = an
        del ten, acc, proj, an
    return Vt, An


def load_velocities(dl, cs, G: torch.Tensor, lp: dict) -> torch.Tensor:
    """Return the induced velocity ``(K, m, 3)`` at the load points of *lp* for the circulations *G*."""
    ops = _ops()
    pts = lp["pts"]
    P = pts.P.to(_F64).contiguous()
    tgroup = pts.group.contiguous()
    trc2 = pts.rc2.to(_F64).contiguous()
    K = G.shape[0]
    dev = P.device
    out = torch.empty((K, pts.m, 3), dtype=_F64, device=dev)
    stream = _stream(dev)
    use_tg = bool(dl.use_tg)
    for k in range(K):
        vertices, ray_dir, _scale, rc2, group, _cols, img = _sources(dl, cs, k)
        g = G[k].to(_F64).contiguous()
        if img:
            strength = torch.cat([g, -g]).contiguous()
        else:
            strength = g
        got = ops.biot_savart_open_polyline_eval(
            P, vertices, ray_dir=ray_dir, strength=strength, rc2=rc2, src_group=group, target_group=tgroup,
            target_rc2=trc2, use_cross_group=use_tg, stream=stream)
        out[k] = got
    return out


def trefftz_wash(dl, lattice, tc: dict, strip_gamma: torch.Tensor, WD: torch.Tensor, GK, GO,
                 with_img: bool, half: bool):
    """Return the Trefftz-plane normal wash ``(K, n_strips)`` [m/s] and the projected strip lengths [m].

    Uses the cached Trefftz core data of *tc* (target and source core arrays
    and groups of :func:`ventorum.gpu.engine.trefftz`). The geometry is the
    same as the Trefftz preparation kernel of the Warp path, computed here in
    float64 with PyTorch operations on the device. With *half* the wash is
    evaluated on the right strips only and mapped to all strips as in the
    Warp path.
    """
    ops = _ops()
    K, n_s = strip_gamma.shape
    dev = strip_gamma.device
    lt = dl.lat
    te_l = lt["wake_left"].to(_F64).contiguous()
    te_r = lt["wake_right"].to(_F64).contiguous()
    cp_frac = lt["cp_frac"].to(_F64).contiguous()
    sg = strip_gamma.to(_F64).contiguous()
    WD64 = WD.to(_F64).contiguous()
    d = WD64 / torch.linalg.vector_norm(WD64, dim=1, keepdim=True)
    d_host = d.detach().cpu().numpy()
    if half:
        sel = torch.nonzero(tc["eval_right"] >= 0, as_tuple=False).flatten()
        tgroup, trc2 = tc["tgroup_r"], tc["trc2_r"]
        m = int(tc["n_right"])
    else:
        sel = torch.arange(n_s, dtype=torch.long, device=dev)
        tgroup, trc2 = tc["tgroup"], tc["trc2"]
        m = n_s
    use_tg = bool(tc["use_tg"])
    n_vort = (4 if with_img else 2) * n_s
    stream = _stream(dev)
    out = torch.empty((K, m), dtype=_F64, device=dev)
    seg_len = torch.empty((K, n_s), dtype=_F64, device=dev)
    for k in range(K):
        dk = d[k]
        proj_l = te_l @ dk
        proj_r = te_r @ dk
        pl = te_l - proj_l[:, None] * dk
        pr = te_r - proj_r[:, None] * dk
        sv = pr - pl
        seg_len[k] = torch.linalg.vector_norm(sv, dim=-1)
        sv_s = sv[sel]
        pl_s = pl[sel]
        q = pl_s + cp_frac[sel, None] * sv_s
        qn = torch.linalg.cross(dk[None, :].expand_as(sv_s), sv_s)
        qn = qn / torch.clamp(torch.linalg.vector_norm(qn, dim=-1, keepdim=True), min=1e-300)
        pv = torch.empty((n_vort, 3), dtype=_F64, device=dev)
        gv = torch.empty(n_vort, dtype=_F64, device=dev)
        g = sg[k]
        pv[:n_s] = pr
        pv[n_s:2 * n_s] = pl
        gv[:n_s] = g
        gv[n_s:2 * n_s] = -g
        if with_img:
            gk = GK[k].to(_F64).contiguous()
            go = GO[k].to(_F64).reshape(())
            refl_r = te_r - (2.0 * (te_r @ gk - go))[:, None] * gk
            refl_l = te_l - (2.0 * (te_l @ gk - go))[:, None] * gk
            pv[2 * n_s:3 * n_s] = refl_r - (refl_r @ dk)[:, None] * dk
            pv[3 * n_s:4 * n_s] = refl_l - (refl_l @ dk)[:, None] * dk
            gv[2 * n_s:3 * n_s] = -g
            gv[3 * n_s:4 * n_s] = g
        axis = (float(d_host[k][0]), float(d_host[k][1]), float(d_host[k][2]))
        got = ops.biot_savart_2d_proj(
            q, qn, pv, gv, axis, rc2=tc["rc2"], src_group=tc["sgroup"], target_group=tgroup,
            target_rc2=trc2, use_cross_group=use_tg, stream=stream)
        out[k] = got.to(_F64)
    if half:
        out = out[:, tc["wn_index"]]
    return out, seg_len
