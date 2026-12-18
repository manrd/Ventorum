# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Wake shedding and wake geometry for the 3D panel method.

This module builds the flat wake panels that shed from the trailing edges
of lifting surfaces in Ventorum-3DP. In free air the wake follows the body
+x axis, so the influence matrix does not depend on the flight condition.
In ground effect the solver sheds the wake along the free stream (parallel
to the ground), so that no wake panel goes below the ground plane.
The free-air wake does not turn with the free stream, so the Trefftz
plane is normal to the body x axis. The far-field drag is then the induced
force along the body x axis, not along the free stream: it has a relative
term of order sin^2(alpha) (an estimate: about 1 % of CDi at alpha 6 deg
and 7 % at 15 deg).

Published sources
-----------------
* Morino, L. and Kuo, C. C., 1974, Subsonic potential aerodynamics for
  complex configurations: A general theory, AIAA Journal, Vol. 12, No. 2,
  pp. 191-197.
* Katz, J. and Plotkin, A., 2001, Low-Speed Aerodynamics, 2nd ed.,
  Cambridge University Press, section 9.4 and chapter 12.
* Maskew, B., 1987, Program VSAERO Theory Document, NASA CR-4023.

Conventions
-----------
* Wake panels extend along the wake direction (default the body +x axis,
  [1.0, 0.0, 0.0]).
* The panel normal vector is oriented to point in the same direction as the
  outward normal of the upper trailing-edge panel.
* Each wake strip carries doublet strength mu_w = mu_upper - mu_lower.
* The default wake length is 50 times the largest streamwise chord.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

__all__ = [
    "DEFAULT_WAKE_CHORDS",
    "PanelWake",
    "build_wake",
    "check_wake_crossing",
    "largest_streamwise_chord",
]

#: Default wake length in multiples of the largest streamwise chord [-].
DEFAULT_WAKE_CHORDS = 50.0


@dataclass(slots=True)
class PanelWake:
    """Precomputed wake geometry and connectivity for the 3D panel solver.

    Attributes
    ----------
    panels : numpy.ndarray
        Coordinates of wake panel corners with shape (Nw_total, 4, 3) in m.
    wake_up : numpy.ndarray
        Indices of upper trailing-edge body panels for each wake strip,
        shape (Nw_strips,).
    wake_lo : numpy.ndarray
        Indices of lower trailing-edge body panels for each wake strip,
        shape (Nw_strips,).
    strip_panel_indices : list of list of int
        List of wake panel indices belonging to each wake strip.
    p_left : numpy.ndarray
        Left endpoint of each wake strip in the Trefftz plane with shape
        (Nw_strips, 3) in m (smaller y coordinate).
    p_right : numpy.ndarray
        Right endpoint of each wake strip in the Trefftz plane with shape
        (Nw_strips, 3) in m (larger y coordinate).
    wake_edges : numpy.ndarray
        Original wake edge array with shape (Nw_strips, 4).
    cp_frac : numpy.ndarray or None, default=None
        Span evaluation fraction in [0, 1] along ``p_left -> p_right`` for
        each strip with shape (Nw_strips,) [-]. When None, Trefftz
        evaluation falls back to the geometric midpoint 0.5.
    """

    panels: np.ndarray
    wake_up: np.ndarray
    wake_lo: np.ndarray
    strip_panel_indices: list[list[int]]
    p_left: np.ndarray
    p_right: np.ndarray
    wake_edges: np.ndarray
    cp_frac: np.ndarray | None = None


def _wake_triangles(wake: PanelWake) -> PanelWake:
    """Split each wake face [m] on diagonal 0 to 2 for the potential kernels.

    A bent face need not be planar. A projection of the four corners can
    open a gap between two strips. Both triangles have the same strength.
    The two contributions of their common edge cancel in the velocity.
    """
    triangles = wake.panels[:, [[0, 1, 2, 2], [0, 2, 3, 3]]].reshape(-1, 4, 3)
    indices = [[j for i in strip for j in (2 * i, 2 * i + 1)] for strip in wake.strip_panel_indices]
    return replace(wake, panels=triangles, strip_panel_indices=indices)


def _wake_body_contact(body, faces, n_wake, node_b):
    """Check both directions of contact on the triangulated surfaces [m].

    Include the shedding body. Exclude only a narrow band at the attached
    edge of the first row. Use the same diagonal as the doublet integral.
    """
    tol = 1e-9 * max(float(np.ptp(body.reshape(-1, 3), axis=0).max()), 1.0)
    free = faces.copy()
    first = free[::n_wake]
    # Corner 0 is pinned. Its pinned neighbour is either 1 or 3.
    pinned = np.where(np.all(first[:, 1] == node_b, axis=1), 1, 3)
    rows = np.arange(len(first))
    for k, end in ((0, 4 - pinned), (pinned, 2)):
        step = first[rows, end] - first[rows, k]
        first[rows, k] += step * (8 * tol / np.linalg.norm(step, axis=1))[:, None]
    # On an isolated rectangular wing all body panels end upstream.
    keep = np.all((body.max(axis=1) >= free.min(axis=(0, 1)) - tol)
                  & (body.min(axis=1) <= free.max(axis=(0, 1)) + tol), axis=1)
    if not keep.any():
        return False
    triangles = body[keep][:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3, 3)
    lo, hi = triangles.min(axis=1) - tol, triangles.max(axis=1) + tol
    wake = free[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3, 3)
    for start in range(0, len(wake), 32):
        block = wake[start:start + 32]
        i, j = np.nonzero(np.all(
            (block.max(axis=1)[:, None] >= lo) & (block.min(axis=1)[:, None] <= hi), axis=2,
        ))
        if not len(i):
            continue
        a, b = block[i], triangles[j]
        for edges, targets in ((a, b), (b, a)):
            for k in range(3):
                if np.any(_segment_triangle_hits(edges[:, k - 1], edges[:, k], targets, tol)):
                    return True
    return False


def largest_streamwise_chord(
    nodes: np.ndarray,
    panels: np.ndarray,
    wake_edges: np.ndarray | None,
    component: np.ndarray | None = None,
) -> float:
    """Return the largest streamwise chord of the lifting surfaces of a mesh.

    For each trailing-edge node of a wake edge, the section nodes are the
    nodes of the same component that lie in the station plane through the
    node (the plane normal to the span direction of the wake strip in the
    y-z plane, within a quarter of the strip width). The streamwise chord
    of the section is the x extent of these nodes.

    Parameters
    ----------
    nodes : numpy.ndarray
        Mesh node coordinates with shape (Nn, 3) in m.
    panels : numpy.ndarray
        Panel corner node indices with shape (Np, 4).
    wake_edges : numpy.ndarray or None
        Wake shedding edges with shape (Ns, 4): upper panel, lower panel,
        node a, node b.
    component : numpy.ndarray or None, optional
        Component index of each panel with shape (Np,). None puts all
        panels in one component.

    Returns
    -------
    float
        Largest streamwise chord in m. Without wake edges, or when no
        section is found, the x extent of the mesh in m.
    """
    pts = np.asarray(nodes, dtype=float)
    pan = np.asarray(panels, dtype=int)
    x_extent = float(np.max(pts[:, 0]) - np.min(pts[:, 0])) if pts.size else 0.0
    w_edges = (
        np.empty((0, 4), dtype=int)
        if wake_edges is None
        else np.asarray(wake_edges, dtype=int).reshape(-1, 4)
    )
    if w_edges.shape[0] == 0 or pan.shape[0] == 0:
        return x_extent
    comp = (
        np.zeros(pan.shape[0], dtype=int)
        if component is None or np.asarray(component).size != pan.shape[0]
        else np.asarray(component, dtype=int).reshape(-1)
    )
    sections: dict[int, np.ndarray] = {}
    best = 0.0
    # Neighbour strips share a trailing-edge node. With the same station
    # normal the distances of that node are the same array: keep the
    # distances of the previous edge and do not compute them again.
    previous: dict[tuple, np.ndarray] = {}
    for up_idx, _lo_idx, na, nb in w_edges:
        c = int(comp[int(up_idx)])
        if c not in sections:
            sections[c] = pts[np.unique(pan[comp == c].reshape(-1))]
        sec = sections[c]
        pa = pts[int(na)]
        pb = pts[int(nb)]
        span = np.array([0.0, pb[1] - pa[1], pb[2] - pa[2]])
        width = float(np.linalg.norm(span))
        if width <= 1.0e-12:
            continue
        s_hat = span / width
        current = {}
        for node, te in ((int(na), pa), (int(nb), pb)):
            key = (c, node, s_hat.tobytes())
            dist = previous.get(key)
            if dist is None:
                dist = np.abs((sec - te[None, :]) @ s_hat)
            current[key] = dist
            x_on = sec[dist <= 0.25 * width, 0]
            if x_on.shape[0] >= 2:
                best = max(best, float(np.max(x_on) - np.min(x_on)))
        previous = current
    return best if best > 0.0 else x_extent


def _component_edges(panels: np.ndarray) -> np.ndarray:
    """Return the unique edges (node index pairs) of a set of panels, shape (Ne, 2)."""
    pan = np.asarray(panels, dtype=int).reshape(-1, 4)
    edges = np.concatenate([pan[:, [k, (k + 1) % 4]] for k in range(4)])
    edges = np.sort(edges, axis=1)
    edges = edges[edges[:, 0] != edges[:, 1]]
    return np.unique(edges, axis=0)


def _segment_triangle_hits(a, b, triangles, tol):
    """Intersect paired segments and triangles, including coplanar overlap.

    Coordinates and the plane tolerance are in m. Clip the segment against
    the triangle barycentric half planes and the plane tolerance band.
    The surviving parameter interval includes boundary contact. Degenerate
    triangles have no area and do not count as a contact.
    """
    e1 = triangles[:, 1] - triangles[:, 0]
    e2 = triangles[:, 2] - triangles[:, 0]
    normal = np.cross(e1, e2)
    norm = np.linalg.norm(normal, axis=1)
    good = norm > tol * tol
    normal = normal / np.where(good, norm, 1.0)[:, None]
    # Cross products avoid cancellation in the Gram determinant for thin triangles.
    denom = np.where(good, norm**2, 1.0)

    def coordinates(points):
        rel = points - triangles[:, 0]
        u = np.einsum("ij,ij->i", np.cross(rel, e2), normal) / np.sqrt(denom)
        v = np.einsum("ij,ij->i", np.cross(e1, rel), normal) / np.sqrt(denom)
        distance = np.einsum("ij,ij->i", rel, normal)
        return np.column_stack([u + 1e-9, v + 1e-9, 1.0 + 1e-9 - u - v,
                                tol - distance, tol + distance])

    ca, cb = coordinates(a), coordinates(b)
    lower = np.zeros(len(a))
    upper = np.ones(len(a))
    for j in range(ca.shape[1]):
        start, end = ca[:, j], cb[:, j]
        delta = end - start
        moving = delta != 0.0
        good &= moving | (start >= 0.0)
        bound = -start / np.where(moving, delta, 1.0)
        lower = np.where(delta > 0.0, np.maximum(lower, bound), lower)
        upper = np.where(delta < 0.0, np.minimum(upper, bound), upper)
    return good & (lower <= upper)


def check_wake_crossing(
    nodes: np.ndarray,
    panels: np.ndarray,
    component: np.ndarray | None,
    wake: PanelWake,
    *,
    chunk: int = 32,
) -> dict:
    """Find the closed surfaces that the wake sheet of another surface touches or crosses.

    The wake is a rigid flat sheet of constant doublet strength. When the
    sheet of one component passes through another closed component, the
    perturbation potential of the sheet jumps by the wake strength inside
    that component. The internal Dirichlet condition (zero perturbation
    potential inside each body) then has no solution, and the discrete
    system gives loads that can be wrong by orders of magnitude. The check
    tests body edges against wake panels and wake edges against body
    panels. It includes coplanar overlap (segment and triangle intersection,
    with a tolerance of 1e-9 times the mesh size [m]). A wake
    sheet that passes near a surface without touching it is not flagged:
    the potential of the sheet is continuous on each side of the sheet.

    The check does not examine the wake of a component against the same
    component.

    Parameters
    ----------
    nodes : numpy.ndarray
        Mesh node coordinates with shape (Nn, 3) in m.
    panels : numpy.ndarray
        Panel corner node indices with shape (Np, 4). The trailing-edge
        panel indices of the wake refer to these panels.
    component : numpy.ndarray or None
        Component index of each panel with shape (Np,). None puts all
        panels in one component (nothing to check).
    wake : PanelWake
        Wake of the mesh (for example from :func:`build_wake`).
    chunk : int, default=32
        Number of wake triangles that one vectorized pass examines [-].

    Returns
    -------
    dict
        n_crossing_edges : number of flagged body and wake edges.
        crossing_pairs : list of tuples (wake component, crossed component,
        number of flagged body and wake edges for that pair).
        min_gap : smallest distance [m] from a node of a component to a
        wake panel of another component, over the nodes whose projection on
        the plane of the wake panel falls inside the wake panel (inf when
        there is none).
    """
    pts = np.asarray(nodes, dtype=float)
    pan = np.asarray(panels, dtype=int).reshape(-1, 4)
    result = {"n_crossing_edges": 0, "crossing_pairs": [], "min_gap": float("inf")}
    wake_pan = np.asarray(wake.panels, dtype=float).reshape(-1, 4, 3)
    if component is None or wake_pan.shape[0] == 0 or pan.shape[0] == 0:
        return result
    comp = np.asarray(component, dtype=int).reshape(-1)
    if comp.shape[0] != pan.shape[0]:
        return result
    comp_ids = sorted({int(c) for c in comp})
    if len(comp_ids) < 2:
        return result
    tol = 1.0e-9 * max(float(np.max(np.ptp(pts, axis=0))), 1.0)
    step = max(int(chunk), 1)

    # Component of each wake panel: the component of its upper trailing-edge panel.
    wake_comp = np.empty(wake_pan.shape[0], dtype=int)
    for k, idx in enumerate(wake.strip_panel_indices):
        wake_comp[np.asarray(idx, dtype=int)] = comp[int(wake.wake_up[k])]

    # Two triangles per wake panel (each wake panel is a plane parallelogram).
    tri = np.concatenate([wake_pan[:, [0, 1, 2]], wake_pan[:, [0, 2, 3]]])
    tri_comp = np.concatenate([wake_comp, wake_comp])
    e1 = tri[:, 1] - tri[:, 0]
    e2 = tri[:, 2] - tri[:, 0]
    nrm = np.cross(e1, e2)
    nrm_len = np.linalg.norm(nrm, axis=1)
    good = nrm_len > tol * tol
    tri, tri_comp, e1, e2 = tri[good], tri_comp[good], e1[good], e2[good]
    nrm = nrm[good] / nrm_len[good, None]
    lo = tri.min(axis=1) - tol
    hi = tri.max(axis=1) + tol
    g11 = np.einsum("ij,ij->i", e1, e1)
    g12 = np.einsum("ij,ij->i", e1, e2)
    g22 = np.einsum("ij,ij->i", e2, e2)
    det = g11 * g22 - g12 * g12

    def inside(points, t_idx):
        """Return True where a point projects inside its triangle (one triangle per point)."""
        r = points - tri[t_idx, 0]
        b1 = np.einsum("...j,...j->...", r, e1[t_idx])
        b2 = np.einsum("...j,...j->...", r, e2[t_idx])
        u = (g22[t_idx] * b1 - g12[t_idx] * b2) / det[t_idx]
        v = (g11[t_idx] * b2 - g12[t_idx] * b1) / det[t_idx]
        eps = 1.0e-9
        return (u >= -eps) & (v >= -eps) & (u + v <= 1.0 + eps)

    for c in comp_ids:
        others = np.flatnonzero(tri_comp != c)
        if others.size == 0:
            continue
        edges = _component_edges(pan[comp == c])
        a_pts = pts[edges[:, 0]]
        b_pts = pts[edges[:, 1]]
        e_lo = np.minimum(a_pts, b_pts)
        e_hi = np.maximum(a_pts, b_pts)
        n_pts = pts[np.unique(edges.reshape(-1))]
        hit_by: dict[int, set] = {}
        for start in range(0, others.size, step):
            t_set = others[start:start + step]
            # Edges that touch or cross a triangle: endpoints on the two
            # sides of the triangle plane, crossing point inside the triangle.
            box = np.all(
                (e_hi[None, :, :] >= lo[t_set, None, :]) & (e_lo[None, :, :] <= hi[t_set, None, :]),
                axis=2,
            )
            ti, ei = np.nonzero(box)
            if ti.size:
                t_idx = t_set[ti]
                ok = _segment_triangle_hits(a_pts[ei], b_pts[ei], tri[t_idx], tol)
                for src, e in zip(tri_comp[t_idx[ok]], ei[ok]):
                    hit_by.setdefault(int(src), set()).add(("body", int(e)))
            # Smallest gap of the nodes that project inside a triangle.
            t_grid = np.broadcast_to(t_set[:, None], (t_set.size, n_pts.shape[0]))
            p_grid = np.broadcast_to(n_pts[None, :, :], (t_set.size, n_pts.shape[0], 3))
            gap = np.abs(np.einsum("tnj,tj->tn", p_grid - tri[t_set, 0][:, None, :], nrm[t_set]))
            ok = inside(p_grid, t_grid)
            if np.any(ok):
                result["min_gap"] = min(result["min_gap"], float(np.min(gap[ok])))
        # A narrow wake can enter a body through panel interiors without
        # touching any body edge. Test the reverse edge direction too.
        body = pts[pan[comp == c]]
        body_tri = np.concatenate([body[:, [0, 1, 2]], body[:, [0, 2, 3]]])
        wake_ids = np.flatnonzero(wake_comp != c)
        edge_a = wake_pan[wake_ids].reshape(-1, 3)
        edge_b = np.roll(wake_pan[wake_ids], -1, axis=1).reshape(-1, 3)
        edge_src = np.repeat(wake_comp[wake_ids], 4)
        edge_ids = (4 * wake_ids[:, None] + np.arange(4)).reshape(-1)
        edge_lo, edge_hi = np.minimum(edge_a, edge_b), np.maximum(edge_a, edge_b)
        for start in range(0, len(body_tri), step):
            triangles = body_tri[start:start + step]
            box = np.all(
                (edge_hi[None, :, :] >= triangles.min(axis=1)[:, None, :] - tol)
                & (edge_lo[None, :, :] <= triangles.max(axis=1)[:, None, :] + tol), axis=2,
            )
            ti, ei = np.nonzero(box)
            if ti.size:
                ok = _segment_triangle_hits(edge_a[ei], edge_b[ei], triangles[ti], tol)
                for src, e in zip(edge_src[ei[ok]], edge_ids[ei[ok]]):
                    hit_by.setdefault(int(src), set()).add(("wake", int(e)))
        flagged = set()
        for src in sorted(hit_by):
            flagged |= hit_by[src]
            result["crossing_pairs"].append((src, int(c), len(hit_by[src])))
        result["n_crossing_edges"] += len(flagged)
    return result


def build_wake(
    nodes: np.ndarray,
    panels: np.ndarray,
    wake_edges: np.ndarray | None,
    normals: np.ndarray,
    *,
    wake_length: float | None = None,
    n_wake: int = 1,
    wake_dir: np.ndarray | None = None,
    component: np.ndarray | None = None,
    cp_frac: np.ndarray | None = None,
) -> PanelWake:
    """Build flat wake panels shed along a given direction from trailing edges.

    Parameters
    ----------
    nodes : numpy.ndarray
        Mesh node coordinates with shape (Nn, 3) in m.
    panels : numpy.ndarray
        Mesh panel corner node indices with shape (Np, 4).
    wake_edges : numpy.ndarray or None
        Wake edge definitions with shape (Nw_strips, 4): upper panel index,
        lower panel index, node a, node b.
    normals : numpy.ndarray
        Unit normal vectors of body panels with shape (Np, 3).
    wake_length : float or None, optional
        Length of the wake in m. If None, defaults to 50 times the largest
        streamwise chord of the mesh (see :func:`largest_streamwise_chord`).
    n_wake : int, default=1
        Number of panels along each wake strip. Must be at least 1.
    wake_dir : numpy.ndarray or None, optional
        Unit direction vector along which wake panels extend. If None,
        defaults to the body +x axis ([1.0, 0.0, 0.0]). The solver gives
        the free-stream direction in ground effect.
    component : numpy.ndarray or None, optional
        Component index of each panel with shape (Np,), used only for the
        default wake length.
    cp_frac : numpy.ndarray or None, optional
        Control-point span fraction along ``na -> nb`` of each wake edge
        with shape (Nw_strips,) [-]. Stored on the returned wake after
        reversing to ``1 - cp_frac`` whenever ``pa`` and ``pb`` swap to
        order ``p_left`` and ``p_right``. When None, Trefftz evaluation
        uses 0.5.

    Returns
    -------
    PanelWake
        Precomputed wake panels and strip connectivity.
    """
    if n_wake < 1:
        raise ValueError(f"n_wake must be at least 1, got {n_wake}.")

    w_edges = (
        np.empty((0, 4), dtype=int)
        if wake_edges is None
        else np.asarray(wake_edges, dtype=int).reshape(-1, 4)
    )
    n_strips = w_edges.shape[0]
    cp_in: np.ndarray | None = None
    if cp_frac is not None:
        cp_in = np.asarray(cp_frac, dtype=float).reshape(-1)
        if cp_in.shape != (n_strips,):
            raise ValueError(
                f"cp_frac must have shape ({n_strips},), got {cp_in.shape}."
            )

    if n_strips == 0:
        return PanelWake(
            panels=np.empty((0, 4, 3), dtype=float),
            wake_up=np.empty(0, dtype=int),
            wake_lo=np.empty(0, dtype=int),
            strip_panel_indices=[],
            p_left=np.empty((0, 3), dtype=float),
            p_right=np.empty((0, 3), dtype=float),
            wake_edges=w_edges,
            cp_frac=None if cp_in is None else np.empty(0, dtype=float),
        )

    # Determine wake length if not given
    if wake_length is None:
        chord_estimate = max(largest_streamwise_chord(nodes, panels, w_edges, component), 1.0e-3)
        wake_len = DEFAULT_WAKE_CHORDS * chord_estimate
    else:
        wake_len = float(wake_length)
        if not np.isfinite(wake_len) or wake_len <= 0.0:
            raise ValueError(f"wake_length must be positive and finite, got {wake_len}.")

    x_stations = np.linspace(0.0, wake_len, n_wake + 1)
    if wake_dir is None:
        x_hat = np.array([1.0, 0.0, 0.0], dtype=float)
    else:
        d_arr = np.asarray(wake_dir, dtype=float).reshape(3)
        d_norm = float(np.linalg.norm(d_arr))
        if d_norm <= 1.0e-12:
            raise ValueError(f"wake_dir must be a non-zero vector, got {wake_dir}.")
        x_hat = d_arr / d_norm

    wake_panels_list = []
    strip_indices = []
    p_left_list = []
    p_right_list = []
    wake_up = np.empty(n_strips, dtype=int)
    wake_lo = np.empty(n_strips, dtype=int)
    cp_out = np.empty(n_strips, dtype=float) if cp_in is not None else None

    panel_counter = 0
    for k in range(n_strips):
        up_idx, lo_idx, na, nb = w_edges[k]
        wake_up[k] = up_idx
        wake_lo[k] = lo_idx

        pa = np.asarray(nodes[na], dtype=float)
        pb = np.asarray(nodes[nb], dtype=float)
        n_up = normals[up_idx]

        # Order endpoints so that p_left has smaller y coordinate
        if pa[1] < pb[1]:
            p_l, p_r = pa, pb
            if cp_out is not None:
                cp_out[k] = cp_in[k]
        else:
            p_l, p_r = pb, pa
            if cp_out is not None:
                cp_out[k] = 1.0 - cp_in[k]
        p_left_list.append(p_l)
        p_right_list.append(p_r)

        strip_p_idx = []
        for m in range(n_wake):
            x0 = x_stations[m]
            x1 = x_stations[m + 1]

            q1 = pa + x0 * x_hat
            q2 = pa + x1 * x_hat
            q3 = pb + x1 * x_hat
            q4 = pb + x0 * x_hat

            # Ensure wake normal points in the same direction as upper panel normal
            n_raw = np.cross(q3 - q1, q4 - q2)
            if np.dot(n_raw, n_up) < 0.0:
                q1, q2, q3, q4 = q1, q4, q3, q2

            wake_panels_list.append([q1, q2, q3, q4])
            strip_p_idx.append(panel_counter)
            panel_counter += 1

        strip_indices.append(strip_p_idx)

    return PanelWake(
        panels=np.array(wake_panels_list, dtype=float),
        wake_up=wake_up,
        wake_lo=wake_lo,
        strip_panel_indices=strip_indices,
        p_left=np.array(p_left_list, dtype=float),
        p_right=np.array(p_right_list, dtype=float),
        wake_edges=w_edges,
        cp_frac=cp_out,
    )
