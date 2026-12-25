# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Differentiable planform geometry for the adjoint gradients.

A PyTorch port of :func:`ventorum.geometry.lattice.surface_edge_geometry` and of the
spanwise station rule for a fixed panel count. The adjoint gradients contract the node
gradients with the derivatives of the nodes with respect to the planform parameters
through this port (reverse mode), not by finite differences.

The mesh topology stays fixed: the panel count, the spacing choice, the section-break
and control-break assignment of each snapped edge, the section order and the mirror
structure do not change. The spanwise stations move with the parameters (a snapped
edge tracks the span fraction of its section); their count does not change. Where
surfaces meet at their ends, the automatic spacing gives their strips one width
(:func:`ventorum.geometry.lattice._aircraft_spacings`), so the stations of one surface
also move with the span of the other one. The end that sets this width stays the same.

References
----------
* J. Katz and A. Plotkin, "Low-Speed Aerodynamics", 2nd ed., Cambridge University
  Press, 2001: the horseshoe geometry (leading edge, trailing edge, quarter chord).
* The spacing rules are the rules of :mod:`ventorum.geometry.discretization`
  (uniform and cosine families with control points at the mid parameter).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ventorum.sensitivity.reference import require_torch, rod_rot


@dataclass
class SurfaceTrace:
    """Frozen topology and base values of one surface for the torch port.

    Attributes
    ----------
    name : str
        Surface name.
    is_symmetric : bool
        True for a surface mirrored about y = 0.
    mirror_y : bool
        True for a mirror copy (y -> -y).
    n_sp : int
        Spanwise panels of the defining half (fixed count).
    spacing : str
        Resolved spacing name (fixed choice).
    n_sections : int
        Number of sections (fixed order, root first).
    eta_base : np.ndarray
        Base edge stations (n_edges,) [-].
    mid_base : np.ndarray
        Base control-point stations (n_edges - 1,) [-] (mid parameter, with
        the snap updates of the numpy builder).
    snap_sec : list
        Per edge the section index whose span fraction it tracks, or None.
    fixed : np.ndarray or None
        Edge indices of the cubic knots for chordwise controls.
    snap_moved : list
        Per edge True when the edge moved to its break at the base point.
        An edge that lies exactly on its break keeps the spacing midpoints
        at the base point (same rule as the numpy builder); any nonzero
        change of the span fraction of its section moves the edge, and the
        neighbour control stations become the edge means.
    root_mask : np.ndarray
        Per edge True at the root of a surface whose root section turns
        about the y axis (frozen).
    root_blend : bool
        True when the twist axis blends from the y axis at the root (see
        :func:`ventorum.geometry.lattice.surface_edge_geometry`).
    sec_has_x : list of bool
        Per section True when x_le is set explicitly.
    has_z : bool
        True when every section sets z_le explicitly.
    sec_base : list of dict
        Per section the base values (chord [m], twist [rad], x_le [m] or None,
        z_le [m] or None, y_frac [-], alpha_L0 [rad]).
    surf_base : dict
        Surface base values (semi_span [m], sweep_le [rad], dihedral [rad],
        incidence [rad], position [m] shape (3,)).
    undef : dict
        Undeformed defining-half nodes from the numpy builder
        (keys 'eta', 'le', 'te').
    n_full : int
        Strips of the full surface in the lattice.
    full_perm : np.ndarray
        Defining-half strip index of each full strip.
    full_complement : np.ndarray
        Per full strip True when the fraction is one minus the defining value.
    """

    name: str = ""
    is_symmetric: bool = True
    mirror_y: bool = False
    n_sp: int = 0
    spacing: str = "half-cosine"
    n_sections: int = 0
    eta_base: np.ndarray = field(default_factory=lambda: np.zeros(0))
    mid_base: np.ndarray = field(default_factory=lambda: np.zeros(0))
    snap_sec: list = field(default_factory=list)
    snap_moved: list = field(default_factory=list)
    fixed: np.ndarray | None = None
    root_mask: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    root_blend: bool = False
    sec_has_x: list = field(default_factory=list)
    has_z: bool = False
    sec_base: list = field(default_factory=list)
    surf_base: dict = field(default_factory=dict)
    undef: dict = field(default_factory=dict)
    n_full: int = 0
    full_perm: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    full_complement: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))


@dataclass
class PlanformGeometry:
    """Frozen planform topology of an aircraft for the torch port.

    Attributes
    ----------
    surfaces : dict
        Surface name to :class:`SurfaceTrace`.
    order : list of str
        Surface names in the order of the aircraft.
    main_index : int
        Index of the main surface.
    ref_surfaces : list of str
        The main surface and its mirror copies (automatic reference values).
    ref_factors : dict
        Surface name to the area factor (2 for a symmetric surface, else 1).
    auto_refs : list of str
        Reference values that are automatic (``"S_ref"``, ``"b_ref"``,
        ``"c_ref"``).
    mirror_ref_auto : list of str
        The surfaces of a mirror pair that gives automatic reference values
        (empty when there is no such pair).
    coincident : list of tuple
        ``(surface, section)`` of each section whose break lies exactly on a
        spacing edge at the base point.
    notes : list of str
        Result notes about the planform topology.
    joints : _JointSpacing or None
        Spacing angles of the surfaces that meet at their ends
        (:func:`ventorum.geometry.lattice._aircraft_spacings`).
    """

    surfaces: dict = field(default_factory=dict)
    order: list = field(default_factory=list)
    main_index: int = 0
    ref_surfaces: list = field(default_factory=list)
    ref_factors: dict = field(default_factory=dict)
    auto_refs: list = field(default_factory=list)
    mirror_ref_auto: list = field(default_factory=list)
    coincident: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    joints: Any = None


@dataclass
class PlanformTensors:
    """Torch tensors of the planform port (nodes, stations, strips, references)."""

    params: dict = field(default_factory=dict)
    nodes: dict = field(default_factory=dict)
    strips: dict = field(default_factory=dict)
    refs: dict = field(default_factory=dict)


def _eta_trace(surf: Any, n_sp: int, spacing: str, smooth: bool) -> tuple:
    """Trace each accepted section and the fixed indices of the spacing map."""
    from ventorum.geometry.lattice import _station_trace

    edges, mids, snaps, fixed = _station_trace(surf, n_sp, spacing, smooth)
    fr = [float(s.y_frac) for s in surf.sections]
    snap = [None] * len(edges)
    snap_moved = [False] * len(edges)
    for i, (value, moved) in snaps.items():
        snap[i] = fr.index(value)
        snap_moved[i] = moved
    return edges, mids, snap, snap_moved, fixed


def build_planform(aircraft: Any, settings: Any, collocation: str) -> PlanformGeometry:
    """Freeze the planform topology of *aircraft* for the torch port.

    Parameters
    ----------
    aircraft : Aircraft
        Aircraft model (not changed).
    settings : SolverSettings
        Discretisation settings (panel counts, spacing).
    collocation : str
        ``"vlm"`` or ``"llt"`` (selects the spacing rule of ``"auto"``; the
        linear lifting line uses ``"llt"``).

    Returns
    -------
    PlanformGeometry
        Frozen traces per surface, main-surface index, reference surfaces,
        coincident breaks and result notes.

    Raises
    ------
    ValueError
        For an unknown collocation, or sections that are not ordered by
        y_frac (the numpy builder sorts them; the section index of the
        jacobian must be the index in the surface list).
    """
    from ventorum.geometry.deformation import undeformed_nodes
    from ventorum.geometry.discretization import compute_surface_n_panels
    from ventorum.geometry.lattice import _aircraft_spacings, _root_on_plane, _surface_mesh_eta, root_axis_pairs

    if collocation not in ("vlm", "llt"):
        raise ValueError(f"Unknown collocation {collocation!r}; use 'vlm' or 'llt'.")
    for surf in aircraft.surfaces:
        fracs = [float(s.y_frac) for s in surf.sections]
        if fracs != sorted(fracs):
            raise ValueError(
                f"[{surf.name}] Sections must be ordered by y_frac for the planform chain. "
                f"Got: {fracs}.")
    solver = "vlm" if collocation == "vlm" else "linear"
    ref_semi = max((float(s.semi_span) for s in aircraft.surfaces), default=1.0)
    undef = undeformed_nodes(aircraft, settings, solver=solver)
    geom = PlanformGeometry()
    geom.main_index = aircraft.main_surface_index()
    geom.ref_surfaces = [s.name for s in aircraft.reference_surfaces()]
    ac_ref = aircraft.clone()
    ac_ref.compute_reference_values()
    geom.auto_refs = sorted(set(getattr(ac_ref, "_auto_ref", set())) & {"S_ref", "b_ref", "c_ref"})
    if len(geom.ref_surfaces) > 1 and geom.auto_refs:
        geom.mirror_ref_auto = list(geom.ref_surfaces)
        names = ", ".join(f"'{n}'" for n in geom.ref_surfaces)
        geom.notes.append(
            f"Surfaces {names} form a mirror pair that gives the automatic reference values "
            f"({', '.join(geom.auto_refs)}). The planform gradient is per copy with the pair "
            "kept; a joint change of both copies is the sum of the gradients of the copies. "
            "A change of one copy alone breaks the mirror pair, so the production reference "
            "values change and the production output jumps: finite differences of one copy "
            "do not converge to this gradient. Set explicit reference values to remove the jump.")
    geom.joints = _aircraft_spacings(aircraft, settings, collocation)
    for surf, paired, spacing in zip(aircraft.surfaces, root_axis_pairs(aircraft), geom.joints.names):
        tr = SurfaceTrace()
        tr.name = surf.name
        tr.is_symmetric = bool(surf.is_symmetric)
        tr.mirror_y = bool(getattr(surf, "mirror_y", False))
        if getattr(settings, "proportional_panels", False) and surf.n_panels is None:
            n_sp = compute_surface_n_panels(
                surf, base_n_panels=settings.n_panels, reference_semi_span=ref_semi,
                min_panels=getattr(settings, "min_panels", 8))
        else:
            n_sp = surf.n_panels if surf.n_panels is not None else settings.n_panels
        tr.n_sp = int(n_sp)
        tr.spacing = str(spacing)
        eta_e, eta_mid = _surface_mesh_eta(surf, settings, collocation, ref_semi, spacing=spacing)
        smooth = collocation == "vlm" and settings.n_chord != 1
        edges, mids, snap, snap_moved, tr.fixed = _eta_trace(surf, tr.n_sp, tr.spacing, smooth)
        if edges.shape != eta_e.shape or float(np.max(np.abs(edges - eta_e))) != 0.0:
            raise RuntimeError(
                f"[{surf.name}] the station trace does not reproduce the mesh stations; "
                "the planform chain cannot run.")
        if mids.shape != eta_mid.shape or float(np.max(np.abs(mids - eta_mid))) != 0.0:
            raise RuntimeError(
                f"[{surf.name}] the station trace does not reproduce the control stations; "
                "the planform chain cannot run.")
        tr.eta_base = np.asarray(eta_e, dtype=float).copy()
        tr.mid_base = np.asarray(eta_mid, dtype=float).copy()
        tr.snap_sec = list(snap)
        tr.snap_moved = list(snap_moved)
        for i, sec_idx in enumerate(tr.snap_sec):
            if tr.fixed is None and sec_idx is not None and not bool(tr.snap_moved[i]):
                geom.coincident.append((surf.name, int(sec_idx)))
                geom.notes.append(
                    f"Surface '{surf.name}', section {int(sec_idx)} (y_frac "
                    f"{float(surf.sections[int(sec_idx)].y_frac):.6g}) lies exactly on a mesh "
                    "edge. Any nonzero change of its y_frac moves the edge with the section and "
                    "the control stations of the two neighbour strips change from the spacing "
                    "rule to the edge means, so the production output jumps at the base point. "
                    "The y_frac gradient of this section is the derivative of the branch that "
                    "production follows for any nonzero step (central differences converge to "
                    "it); the other gradients are the derivatives at the base point.")
        tr.n_sections = len(surf.sections)
        secs = list(surf.sections)
        tr.sec_has_x = [bool(s.x_le is not None) for s in secs]
        tr.has_z = bool(any(s.z_le is not None for s in secs))
        for s in secs:
            tr.sec_base.append({
                "chord": float(s.chord),
                "twist": float(s.twist),
                "x_le": None if s.x_le is None else float(s.x_le),
                "z_le": None if s.z_le is None else float(s.z_le),
                "y_frac": float(s.y_frac),
                "alpha_L0": float(s.airfoil.alpha_L0),
                "a0": float(s.airfoil.a0),
                "Cd0": float(s.airfoil.Cd0),
                "Cm0": float(s.airfoil.Cm0),
            })
        tr.surf_base = {
            "semi_span": float(surf.semi_span),
            "sweep_le": float(surf.sweep_le),
            "dihedral": float(surf.dihedral),
            "incidence": float(surf.incidence),
            "position": np.asarray(surf.position, dtype=float).reshape(3).copy(),
        }
        tr.undef = {"eta": np.asarray(undef[surf.name]["eta"], dtype=float).copy(),
                    "le": np.asarray(undef[surf.name]["le"], dtype=float).copy(),
                    "te": np.asarray(undef[surf.name]["te"], dtype=float).copy()}
        tr.root_blend = _root_on_plane(surf, paired)
        tr.root_mask = (tr.eta_base == 0.0) & (tr.root_blend or tr.is_symmetric)
        n_r = tr.n_sp
        if tr.is_symmetric:
            tr.n_full = 2 * n_r
            tr.full_perm = np.concatenate([np.arange(n_r)[::-1], np.arange(n_r)]).astype(int)
            tr.full_complement = np.concatenate([np.ones(n_r, bool), np.zeros(n_r, bool)])
        elif tr.mirror_y:
            tr.n_full = n_r
            tr.full_perm = np.arange(n_r)[::-1].astype(int)
            tr.full_complement = np.ones(n_r, bool)
        else:
            tr.n_full = n_r
            tr.full_perm = np.arange(n_r).astype(int)
            tr.full_complement = np.zeros(n_r, bool)
        geom.surfaces[surf.name] = tr
        geom.order.append(surf.name)
        geom.ref_factors[surf.name] = 2.0 if tr.is_symmetric else 1.0
    return geom


def _interp_torch(x: Any, xp: Any, fp: Any) -> Any:
    """Linear interpolation of *fp* at *x* over ascending knots *xp* (torch).

    Matches ``np.interp`` (clamped ends) in value; differentiable in the values,
    the queries and the knots except at the knots.
    """
    import torch

    n = int(xp.shape[0])
    if n == 1:
        return fp[0].expand_as(x).clone()
    idx = torch.searchsorted(xp, x)
    j = torch.clamp(idx - 1, 0, n - 2)
    x0, x1 = xp[j], xp[j + 1]
    f0, f1 = fp[j], fp[j + 1]
    denom = x1 - x0
    tiny = float(torch.finfo(x.dtype).tiny)
    w = torch.where(denom > 0, (x - x0) / torch.clamp_min(denom, tiny), torch.zeros_like(x))
    out = (1.0 - w) * f0 + w * f1
    out = torch.where(x <= xp[0], fp[0], out)
    out = torch.where(x >= xp[-1], fp[-1], out)
    return out


def _gradient_torch(y: Any, x: Any) -> Any:
    """Spanwise derivative dy/dx on a non-uniform grid (torch).

    Lagrange three-point central differences inside, first differences at the
    ends: the rule of ``np.gradient`` with the default edge order.
    """
    import torch

    n = int(x.shape[0])
    if n == 1:
        return torch.zeros_like(y)
    h = x[1:] - x[:-1]
    d = (y[1:] - y[:-1]) / h
    out = torch.empty_like(y)
    out[0] = d[0]
    out[-1] = d[-1]
    if n > 2:
        hm, hp = h[:-1], h[1:]
        denom = hm * hp * (hm + hp)
        a = -hp * hp / denom
        b = (hp - hm) * (hm + hp) / denom
        c = hm * hm / denom
        out[1:-1] = a * y[:-2] + b * y[1:-1] + c * y[2:]
    return out


def _surface_params_torch(tr: SurfaceTrace, device: Any, dtype: Any,
                          differentiable: bool) -> dict:
    """Return the torch parameters of one surface (leaves when *differentiable*)."""
    import torch

    dev = torch.device(device)

    def _leaf(value: float) -> Any:
        t = torch.tensor(float(value), dtype=dtype, device=dev)
        if differentiable:
            t.requires_grad_(True)
        return t

    def _const(value: float) -> Any:
        return torch.tensor(float(value), dtype=dtype, device=dev)

    p: dict = {}
    for key in ("semi_span", "sweep_le", "dihedral", "incidence"):
        p[key] = _leaf(tr.surf_base[key])
    pos = torch.as_tensor(np.ascontiguousarray(tr.surf_base["position"]),
                          dtype=dtype, device=dev)
    if differentiable:
        pos.requires_grad_(True)
    p["position"] = pos
    secs = []
    n = tr.n_sections
    for j, sb in enumerate(tr.sec_base):
        d: dict = {"chord": _leaf(sb["chord"]), "twist": _leaf(sb["twist"])}
        if j == 0 or j == n - 1:
            d["y_frac"] = _const(sb["y_frac"])
        else:
            d["y_frac"] = _leaf(sb["y_frac"])
        d["x_le"] = _leaf(sb["x_le"]) if sb["x_le"] is not None else None
        d["z_le"] = _leaf(sb["z_le"]) if sb["z_le"] is not None else None
        d["alpha_L0"] = _leaf(sb["alpha_L0"])
        secs.append(d)
    p["sec"] = secs
    return p


def _joint_angles_torch(geom: PlanformGeometry, params: dict) -> dict:
    """Return the two spacing angles [rad] of each surface with a matched joint, as torch functions.

    The angles solve the width conditions of
    :func:`ventorum.geometry.lattice._match_strips`: at each joint the width
    of an end is the width of the narrowest end [m]. The value is the solved
    one. The derivative comes from the residual of these conditions at the
    current spans and the frozen inverse of its matrix (implicit function
    theorem). An end without narrow strips and an end at the limit pi/2 keep
    their angle.
    """
    import torch

    from ventorum.geometry.discretization import _end_strip_fraction, _end_strip_slopes
    from ventorum.gpu import linalg

    state = geom.joints
    if state is None or not state.groups:
        return {}
    free = [end for group in state.groups for end in group
            if state.angles[end[0]] is not None and 0.0 < state.angles[end[0]][end[1]] < 0.5 * np.pi]
    if not free:
        return {}

    def fraction(end: tuple) -> float:
        i, e = end
        if state.angles[i] is None:
            return state.fixed[end]
        return _end_strip_fraction(state.counts[i], state.angles[i][e], state.angles[i][1 - e])

    def rate(end: tuple) -> Any:
        i, e = end
        tr, p = geom.surfaces[geom.order[i]], params[geom.order[i]]
        if not tr.has_z:
            return p["semi_span"]
        a, b = (0, 1) if e == 0 else (-2, -1)
        sec = p["sec"]
        rise = (sec[b]["z_le"] - sec[a]["z_le"]) / (sec[b]["y_frac"] - sec[a]["y_frac"])
        return torch.sqrt(p["semi_span"] ** 2 + rise ** 2)

    matrix = np.zeros((len(free), len(free)))
    residual = []
    for row, end in enumerate(free):
        group = next(g for g in state.groups if end in g)
        narrow = min((e for e in group if e not in free), key=lambda e: state.rates[e] * fraction(e), default=None)
        if narrow is None:
            return {}
        for sign, (i, e) in ((1.0, end), (-1.0, narrow)):
            if state.angles[i] is None:
                continue
            near, far = _end_strip_slopes(state.counts[i], state.angles[i][e], state.angles[i][1 - e])
            for key, slope in (((i, e), near), ((i, 1 - e), far)):
                if key in free:
                    matrix[row, free.index(key)] += sign * state.rates[i, e] * slope
        residual.append(rate(end) * fraction(end) - rate(narrow) * fraction(narrow))
    residual = torch.stack(residual)
    step = -linalg.solve(residual.new_tensor(matrix), residual)
    step = step - step.detach()
    out = {}
    for i in {i for i, _ in free}:
        angles = [residual.new_tensor(a) for a in state.angles[i]]
        for e in (0, 1):
            if (i, e) in free:
                angles[e] = angles[e] + step[free.index((i, e))]
        out[geom.order[i]] = (-angles[0], angles[1])
    return out


def _arc_shift(tr: SurfaceTrace, arc: tuple) -> tuple:
    """Return the changes of the edges and of the control stations [-] with the spacing angles (zero in value).

    An edge that the builder moved to a section or a control limit does not
    follow the spacing. The control station next to it is a mean of edges:
    its flag is False.
    """
    import torch

    from ventorum.geometry.discretization import _arc_angles, _arc_spacing

    parts = _arc_spacing(tr.n_sp, *arc, xp=torch)
    plain = _arc_spacing(tr.n_sp, *_arc_angles(tr.spacing))
    kept = [np.abs(base - value) < 1e-12 for base, value in zip((tr.eta_base, tr.mid_base), plain)]
    keep_edges = kept[0] & np.array([s is None for s in tr.snap_sec])
    edges = (parts[0] - parts[0].detach()) * parts[0].new_tensor(keep_edges.astype(float))
    return edges, parts[1] - parts[1].detach(), kept[1]


def _eta_torch(tr: SurfaceTrace, p: dict, device: Any, dtype: Any, arc: tuple | None = None) -> Any:
    """Return the torch edge stations of one surface (snapped edges track y_frac).

    *arc* holds the spacing angles [rad] of a surface with a matched joint.
    """
    import torch

    eta = torch.as_tensor(np.ascontiguousarray(tr.eta_base), dtype=dtype,
                          device=torch.device(device)).clone()
    if arc is not None and tr.fixed is None:
        eta = eta + _arc_shift(tr, arc)[0]
    if any(s is not None for s in tr.snap_sec):
        yf_base = torch.as_tensor(np.array([sb["y_frac"] for sb in tr.sec_base]),
                                  dtype=dtype, device=torch.device(device))
        yf_now = torch.stack([p["sec"][j]["y_frac"] for j in range(tr.n_sections)])
        shift = yf_now - yf_base
        for i, sec_idx in enumerate(tr.snap_sec):
            if sec_idx is not None:
                step = torch.zeros_like(eta)
                step[i] = shift[sec_idx]
                eta = eta + step
    if tr.fixed is not None and (arc is not None or any(s is not None for s in tr.snap_sec)):
        from ventorum.geometry.lattice import _smooth_stations

        eta, _ = _smooth_stations(eta, tr.fixed, tr.spacing, torch, arc)
    return eta


def edge_nodes_torch(tr: SurfaceTrace, p: dict, device: Any, dtype: Any, arc: tuple | None = None) -> tuple:
    """Return (le, te, eta) of the defining half of one surface (torch port).

    Parameters
    ----------
    tr : SurfaceTrace
        Frozen trace of the surface.
    p : dict
        Torch parameters from :func:`planform_tensors` (leaves or constants).
    device : str
        Torch device.
    dtype : torch.dtype
        Torch dtype.
    arc : tuple or None
        Spacing angles [rad] of a surface with a matched joint
        (:func:`_joint_angles_torch`).

    Returns
    -------
    tuple
        ``(le, te, eta)``: leading edge [m], trailing edge [m] and stations [-].
    """
    import torch

    require_torch()
    dev = torch.device(device)
    eta = _eta_torch(tr, p, device, dtype, arc)
    fr = torch.stack([d["y_frac"] for d in p["sec"]])
    b = p["semi_span"]
    sweep = p["sweep_le"]
    dih = p["dihedral"]
    inc = p["incidence"]
    if any(tr.sec_has_x):
        xv = torch.stack([
            d["x_le"] if d["x_le"] is not None
            else d["y_frac"] * b * torch.tan(sweep) for d in p["sec"]])
        x_le = _interp_torch(eta, fr, xv)
    else:
        x_le = eta * b * torch.tan(sweep)
    if tr.has_z:
        y = eta * b
        zv = torch.stack([d["z_le"] for d in p["sec"]])
        z = _interp_torch(eta, fr, zv)
    else:
        y = eta * b * torch.cos(dih)
        z = eta * b * torch.sin(dih)
    chord = _interp_torch(eta, fr, torch.stack([d["chord"] for d in p["sec"]]))
    twist = _interp_torch(eta, fr, torch.stack([d["twist"] for d in p["sec"]])) + inc
    dy = _gradient_torch(y, eta)
    dz = _gradient_torch(z, eta)
    axis = torch.stack([torch.zeros_like(eta), dy, dz], dim=1)
    axis = axis / torch.clamp_min(torch.linalg.norm(axis, dim=1, keepdim=True), 1e-300)
    if tr.root_blend:
        from ventorum.geometry.lattice import _root_twist_axis, _span_distance

        root_dihedral = torch.atan2(zv[1] - zv[0], b * (fr[1] - fr[0])) if tr.has_z else dih
        distance = _span_distance(eta, fr, b, zv if tr.has_z else None, torch)
        axis = _root_twist_axis(axis, distance, p["sec"][0]["chord"], p["sec"][0]["twist"] + inc,
                                root_dihedral, torch)
    elif tr.root_mask.any():
        # A symmetric surface with cos(dihedral) <= 0 turns only its root section.
        mask = torch.as_tensor(np.ascontiguousarray(tr.root_mask), dtype=torch.bool, device=dev)
        yaxis = torch.tensor([0.0, 1.0, 0.0], dtype=dtype, device=dev).expand_as(axis)
        axis = torch.where(mask[:, None], yaxis, axis)
    n = int(eta.shape[0])
    x_hat = torch.tensor([1.0, 0.0, 0.0], dtype=dtype, device=dev).expand(n, 3)
    chord_dir = rod_rot(x_hat, axis, twist)
    offset = p["position"]
    le_flat = torch.stack([x_le, y, z], dim=1) + offset
    qc = le_flat + 0.25 * chord[:, None] * x_hat
    le = qc - 0.25 * chord[:, None] * chord_dir
    te = qc + 0.75 * chord[:, None] * chord_dir
    return le, te, eta


def planform_tensors(geom: PlanformGeometry, device: Any, dtype: Any,
                     differentiable: bool = True,
                     means_at: tuple | None = None) -> PlanformTensors:
    """Build all torch tensors of the planform port.

    Parameters
    ----------
    geom : PlanformGeometry
        Frozen topology from :func:`build_planform`.
    device : str
        Torch device.
    dtype : torch.dtype
        Torch dtype.
    differentiable : bool
        True makes the parameters leaves (gradient path); False makes them
        constants (parity checks). The airfoil incidence (``alpha_L0``) always
        comes from the section parameters; the other section properties
        (``a0``, ``Cd0``, ``Cm0``) come from the frozen base values.
    means_at : tuple or None
        ``(surface, section)`` of a coincident break (see
        :attr:`PlanformGeometry.coincident`). None gives the production
        branch at the base point: the control stations next to an edge that
        lies exactly on its break keep the spacing rule. A tuple gives the
        branch that production follows for any nonzero change of the span
        fraction of that section: those control stations are the edge means.

    Returns
    -------
    PlanformTensors
        Parameters, defining-half nodes, defining-half strips and references.
    """
    require_torch()
    out = PlanformTensors()
    for name in geom.order:
        out.params[name] = _surface_params_torch(geom.surfaces[name], device, dtype, differentiable)
    arcs = _joint_angles_torch(geom, out.params)
    for name in geom.order:
        tr, p, arc = geom.surfaces[name], out.params[name], arcs.get(name)
        le, te, eta = edge_nodes_torch(tr, p, device, dtype, arc)
        out.nodes[name] = {"le": le, "te": te, "eta": eta}
        means_sec = means_at[1] if means_at is not None and means_at[0] == name else None
        out.strips[name] = _strip_tensors_with_consts(tr, p, eta, device, dtype, means_sec, arc)
    out.refs = _auto_refs_torch(geom, out.params, device, dtype)
    return out


def _strip_tensors_with_consts(tr: SurfaceTrace, p: dict, eta: Any, device: Any, dtype: Any,
                               means_sec: int | None = None, arc: tuple | None = None) -> dict:
    """Return the defining-half strip tensors with frozen non-planform properties.

    The control station of a strip next to a moved snapped edge is the mean
    of its edges (it follows the edge). Next to an edge that lies exactly on
    its break, the station keeps the spacing rule (the production value at
    the base point), except for the edges of section *means_sec*, where it is
    the edge mean (the branch of any nonzero change of that span fraction).
    The branch is a fixed choice from the float64 station trace, so no
    coincidence test runs in the gradient precision.
    """
    import torch

    dev = torch.device(device)
    n_r = tr.n_sp
    base = torch.as_tensor(np.ascontiguousarray(tr.mid_base), dtype=dtype, device=dev)
    means = 0.5 * (eta[:-1] + eta[1:])
    if arc is not None and tr.fixed is None:
        _, shift, plain = _arc_shift(tr, arc)
        base = base + torch.where(torch.as_tensor(plain, device=dev), shift, means - means.detach())
    use_means = [False] * n_r
    for i, sec_idx in enumerate(tr.snap_sec):
        if sec_idx is None:
            continue
        if bool(tr.snap_moved[i]) or (means_sec is not None and sec_idx == means_sec):
            for k in (i - 1, i):
                if 0 <= k < n_r:
                    use_means[k] = True
    mask = torch.as_tensor(np.array(use_means, dtype=bool), device=dev)
    mid = torch.where(mask, means, base)
    if tr.fixed is not None and (arc is not None or any(s is not None for s in tr.snap_sec)):
        from ventorum.geometry.lattice import _smooth_stations

        _, mid = _smooth_stations(eta, tr.fixed, tr.spacing, torch, arc)
    span = torch.clamp_min(eta[1:] - eta[:-1], 1e-300)
    frac = (mid - eta[:-1]) / span
    fr = torch.stack([d["y_frac"] for d in p["sec"]])
    out: dict = {"eta": mid, "frac": frac}
    for prop in ("a0", "alpha_L0", "Cd0", "Cm0"):
        if prop == "alpha_L0":
            vals = torch.stack([d["alpha_L0"] for d in p["sec"]])
        else:
            base = np.array([sb[prop] for sb in tr.sec_base], dtype=float)
            vals = torch.as_tensor(np.ascontiguousarray(base), dtype=dtype, device=dev)
        out[prop] = _interp_torch(mid, fr, vals)
    return out


def _auto_refs_torch(geom: PlanformGeometry, params: dict, device: Any, dtype: Any) -> dict:
    """Return the automatic reference values as torch functions of the parameters."""
    import torch

    dev = torch.device(device)
    span = torch.zeros((), dtype=dtype, device=dev)
    area = torch.zeros((), dtype=dtype, device=dev)
    int_c2 = torch.zeros((), dtype=dtype, device=dev)
    for name in geom.ref_surfaces:
        tr = geom.surfaces[name]
        p = params[name]
        fr = torch.stack([d["y_frac"] for d in p["sec"]])
        chords = torch.stack([d["chord"] for d in p["sec"]])
        b = p["semi_span"]
        if tr.has_z:
            yk = fr * b
        else:
            yk = fr * b * torch.cos(p["dihedral"])
        dy = torch.abs(yk[1:] - yk[:-1])
        tiny = max(float(tr.surf_base["semi_span"]), 1e-12) * 1e-9
        use_proj = float(torch.sum(dy).detach().cpu()) > tiny
        if not use_proj:
            dy = (fr[1:] - fr[:-1]) * b
        f = float(geom.ref_factors[name])
        span = span + f * torch.sum(dy)
        area = area + f * torch.sum(0.5 * (chords[:-1] + chords[1:]) * dy)
        int_c2 = int_c2 + f * torch.sum(
            dy / 3.0 * (chords[:-1] ** 2 + chords[:-1] * chords[1:] + chords[1:] ** 2))
    out = {"b_ref": span, "S_ref": area}
    out["c_ref"] = torch.where(area > 0, int_c2 / torch.clamp_min(area, 1e-300),
                               torch.ones((), dtype=dtype, device=dev))
    return out


def full_strip_tensor(geom: PlanformGeometry, per_surf: dict) -> Any:
    """Concatenate defining-half strip tensors to the full-strip order of the lattice."""
    import torch

    parts = []
    for name in geom.order:
        tr = geom.surfaces[name]
        d = per_surf[name]
        perm = torch.as_tensor(np.ascontiguousarray(tr.full_perm), dtype=torch.int64,
                               device=d.device)
        parts.append(d[perm])
    return torch.cat(parts, dim=0)


def full_frac_tensor(geom: PlanformGeometry, per_surf: dict) -> Any:
    """Concatenate defining-half fractions with the mirror complement on left strips."""
    import torch

    parts = []
    for name in geom.order:
        tr = geom.surfaces[name]
        d = per_surf[name]
        perm = torch.as_tensor(np.ascontiguousarray(tr.full_perm), dtype=torch.int64,
                               device=d.device)
        comp = torch.as_tensor(np.ascontiguousarray(tr.full_complement), dtype=torch.bool,
                               device=d.device)
        g = d[perm]
        parts.append(torch.where(comp, 1.0 - g, g))
    return torch.cat(parts, dim=0)
