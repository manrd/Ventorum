# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Geometric reflection and image methods for Ventorum-3DP.

This module provides symmetry folding about the y = 0 plane and ground-effect
image representations for constant-strength source-doublet panels.

Published sources
-----------------
* Katz, J. and Plotkin, A., 2001, Low-Speed Aerodynamics, 2nd ed.,
  Cambridge University Press, section 9.4 and chapter 12.
* Morino, L. and Kuo, C. C., 1974, Subsonic potential aerodynamics for
  complex configurations: A general theory, AIAA Journal, Vol. 12, No. 2,
  pp. 191-197.
* Wieselsberger, C., 1921, Ueber den Fluegelwiderstand in der Naehe des Bodens,
  Zeitschrift fuer Flugtechnik und Motorluftschiffahrt, Vol. 12, No. 10.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from ventorum.aero.system import ground_normal
from ventorum.core.datatypes import FlightCondition
from ventorum.core.errors import GroundStrikeError
from ventorum.panel3d.kernels import _corner_tolerance
from ventorum.panel3d.mesh import _Y_ROOT_REL, PanelMesh

__all__ = [
    "check_ground_clearance",
    "ground_plane_parameters",
    "mirror_panels_y",
    "mirror_points_y",
    "reconstruct_full_mesh",
    "reflect_panels_plane",
    "reflect_points_plane",
    "standardize_panel_corners",
]


def mirror_points_y(pts: np.ndarray) -> np.ndarray:
    """Reflect 3D coordinates across the y = 0 plane.

    Parameters
    ----------
    pts : numpy.ndarray
        Array of coordinates with shape (..., 3) in m.

    Returns
    -------
    numpy.ndarray
        Reflected coordinates with y inverted in m.
    """
    out = np.array(pts, dtype=float, copy=True)
    out[..., 1] = -out[..., 1]
    return out


def reflect_points_plane(
    pts: np.ndarray,
    normal: np.ndarray,
    offset: float,
) -> np.ndarray:
    """Reflect 3D coordinates across an arbitrary plane.

    The plane equation is dot(x, normal) = offset, where normal is a unit vector.

    Parameters
    ----------
    pts : numpy.ndarray
        Array of coordinates with shape (..., 3) in m.
    normal : numpy.ndarray
        Unit normal vector of the plane with shape (3,).
    offset : float
        Plane offset constant in m.

    Returns
    -------
    numpy.ndarray
        Reflected coordinates in m.
    """
    p = np.asarray(pts, dtype=float)
    n = np.asarray(normal, dtype=float)
    h = np.sum(p * n, axis=-1, keepdims=True) - float(offset)
    return p - 2.0 * h * n


def _corner_diameter(corners: np.ndarray) -> np.ndarray:
    """Return the largest distance [m] between two corners of each panel.

    *corners* has shape (..., 4, 3) in m. The result has shape (...).
    """
    diam_sq = np.zeros(corners.shape[:-2], dtype=float)
    for i in range(4):
        for j in range(i + 1, 4):
            d_sq = np.sum((corners[..., i, :] - corners[..., j, :]) ** 2, axis=-1)
            diam_sq = np.fmax(diam_sq, d_sq)
    return np.sqrt(diam_sq)


def _corner_limit(corners: np.ndarray) -> np.ndarray:
    """Return the repeated-corner limit [m] of each panel.

    *corners* has shape (..., 4, 3) in m (float64). The limit is
    ``_DEGENERATE_EDGE`` times the panel diameter, with a floor of a few ulp
    of the largest absolute corner coordinate (see
    :func:`ventorum.panel3d.kernels._corner_tolerance`). The result has
    shape (...).
    """
    corners = np.asarray(corners, dtype=float)
    with np.errstate(invalid="ignore"):
        scale = np.max(np.abs(corners), axis=(-2, -1))
    return _corner_tolerance(_corner_diameter(corners), scale, float(np.finfo(float).eps))


def _repeated_corner(a: np.ndarray, b: np.ndarray, limit: np.ndarray) -> np.ndarray:
    """Return True where two panel corners [m] are the same point.

    This is the one criterion of a repeated corner (the closing edge of a
    triangle) in Ventorum-3DP: equal coordinates, or a distance not larger
    than the *limit* of the panel from :func:`_corner_limit` [m]. The
    kernels use the same limit for a degenerate edge (see
    :func:`ventorum.panel3d.kernels._precompute_geometry`). The limit is
    ``_DEGENERATE_EDGE`` times the panel diameter, with a floor at the
    round-off of the coordinates, so the test gives the same result when
    the mesh moves far from the origin.

    Parameters
    ----------
    a, b : numpy.ndarray
        Corner coordinates with shape (..., 3) in m.
    limit : numpy.ndarray
        Repeated-corner limits with shape (...) in m.

    Returns
    -------
    numpy.ndarray
        Boolean array with shape (...).
    """
    with np.errstate(invalid="ignore"):
        dist = np.linalg.norm(a - b, axis=-1)
        return np.all(a == b, axis=-1) | (dist <= limit)


def standardize_panel_corners(panels: np.ndarray) -> np.ndarray:
    """Standardize triangle panels to repeat the third vertex in the fourth position.

    Parameters
    ----------
    panels : numpy.ndarray
        Panel corner node coordinates with shape (M, 4, 3) in m.

    Returns
    -------
    numpy.ndarray
        Standardized panel corner coordinates with shape (M, 4, 3) in m.
    """
    out = np.array(panels, dtype=float, copy=True)
    limit = _corner_limit(out)
    # These adjacent pairs are corners 2 and 3 after shifts 0, 1, 2, 3.
    close = _repeated_corner(out[:, [2, 3, 0, 1]], out[:, [3, 0, 1, 2]], limit[:, None])
    # argmax returns zero for a row with no match, so its order stays fixed.
    shifts = np.argmax(close, axis=1)
    order = (np.arange(4)[None, :] + shifts[:, None]) % 4
    return out[np.arange(len(out))[:, None], order]


def _standardize_panel_corners_reference(panels: np.ndarray) -> np.ndarray:
    """Provide the loop reference of the panel corner parity tests.

    Parameters
    ----------
    panels : numpy.ndarray
        Panel corner node coordinates with shape (M, 4, 3) in m.

    Returns
    -------
    numpy.ndarray
        Standardized panel corner coordinates with shape (M, 4, 3) in m.
    """
    out = np.array(panels, dtype=float, copy=True)
    m = out.shape[0]
    for i in range(m):
        row = out[i]
        limit = _corner_limit(row)
        # Check if already standardized (corner 2 equal to corner 3)
        if _repeated_corner(row[2], row[3], limit):
            continue
        # Search which adjacent pair is identical
        for shift in range(1, 4):
            shifted = np.roll(row, -shift, axis=0)
            if _repeated_corner(shifted[2], shifted[3], limit):
                out[i] = shifted
                break
    return out


def mirror_panels_y(panels: np.ndarray) -> np.ndarray:
    """Reflect panel coordinates across y = 0 with outward normal preservation.

    Parameters
    ----------
    panels : numpy.ndarray
        Panel corner coordinates with shape (M, 4, 3) in m.

    Returns
    -------
    numpy.ndarray
        Mirrored panel coordinates with reversed vertex order in m.
    """
    p_mirr = mirror_points_y(panels)
    # Reverse vertex order [0, 3, 2, 1] to keep the outward normal pointing outward
    p_rev = p_mirr[:, [0, 3, 2, 1], :]
    return standardize_panel_corners(p_rev)


def reflect_panels_plane(
    panels: np.ndarray,
    normal: np.ndarray,
    offset: float,
) -> np.ndarray:
    """Reflect panel coordinates across an arbitrary plane with outward normal preservation.

    Parameters
    ----------
    panels : numpy.ndarray
        Panel corner coordinates with shape (M, 4, 3) in m.
    normal : numpy.ndarray
        Unit normal vector of the plane with shape (3,).
    offset : float
        Plane offset constant in m.

    Returns
    -------
    numpy.ndarray
        Reflected panel coordinates with reversed vertex order in m.
    """
    p_ref = reflect_points_plane(panels, normal, offset)
    p_rev = p_ref[:, [0, 3, 2, 1], :]
    return standardize_panel_corners(p_rev)


def ground_plane_parameters(
    condition: FlightCondition,
    ref_point: np.ndarray | None = None,
) -> tuple[np.ndarray, float] | None:
    """Compute ground plane unit normal and offset for a flight condition.

    Parameters
    ----------
    condition : FlightCondition
        Flight condition with optional height condition.h.
    ref_point : numpy.ndarray or None, optional
        Moment reference center in geometry axes with shape (3,) in m.

    Returns
    -------
    tuple of (numpy.ndarray, float) or None
        (normal, offset) of the ground plane in m, or None if condition.h is None.

    Raises
    ------
    ValueError
        If condition.h is not strictly positive.
    """
    if condition.h is None:
        return None
    h = float(condition.h)
    if h <= 0.0:
        raise ValueError(f"Ground height h={h} must be strictly positive.")
    alpha = float(condition.alpha)
    beta = float(condition.beta)
    phi = float(getattr(condition, "phi", 0.0))
    k = ground_normal(alpha, beta, phi)
    rp = np.zeros(3, dtype=float) if ref_point is None else np.asarray(ref_point, dtype=float)
    offset = float(np.dot(rp, k) - h)
    return k, offset


def check_ground_clearance(
    nodes: np.ndarray,
    normal: np.ndarray,
    offset: float,
) -> float:
    """Verify that all nodes remain strictly above the ground plane.

    Parameters
    ----------
    nodes : numpy.ndarray
        Node coordinates with shape (N, 3) in m.
    normal : numpy.ndarray
        Ground unit normal vector with shape (3,).
    offset : float
        Ground plane offset in m.

    Returns
    -------
    float
        Minimum clearance of any node above the ground in m.

    Raises
    ------
    GroundStrikeError
        If any node touches or crosses the ground plane (a ValueError).
    """
    h = np.asarray(nodes, dtype=float).reshape(-1, 3) @ np.asarray(normal, dtype=float) - float(offset)
    min_h = float(np.min(h))
    if min_h <= 0.0:
        raise GroundStrikeError(
            f"Geometry touches or crosses the ground plane (minimum clearance {min_h:.4e} m). "
            "No solution is computed for a ground strike."
        )
    return min_h


def _mirror_cut_edges(cut_edges: np.ndarray, index_map: np.ndarray) -> np.ndarray:
    """Return the cut edges of a half mesh and their mirror images, shape (2 Nc, 2).

    *index_map* gives the node index of the mirror image of each node. The
    mirror rows keep the direction of each edge (node b downstream).
    """
    cut = np.asarray(cut_edges, dtype=int).reshape(-1, 2)
    return np.concatenate([cut, index_map[cut]])


def _lowest_component(node_comp: np.ndarray, panels: np.ndarray, component: np.ndarray) -> np.ndarray:
    """Return the lowest component index of the panels at each node, shape (Nn,)."""
    lowest = np.array(node_comp, copy=True)
    np.minimum.at(lowest, panels.ravel(), np.repeat(component, panels.shape[1]))
    return lowest


def reconstruct_full_mesh(half_mesh: PanelMesh) -> PanelMesh:
    """Reconstruct full symmetric PanelMesh from a half mesh.

    Parameters
    ----------
    half_mesh : PanelMesh
        Right-half surface mesh.

    Returns
    -------
    PanelMesh
        Full mesh with both halves and half=False.
    """
    if not half_mesh.half:
        return half_mesh

    right_n = len(half_mesh.nodes)
    node_array = np.asarray(half_mesh.nodes)
    size = float(np.max(np.ptp(node_array, axis=0))) if right_n else 1.0
    y_tol = _Y_ROOT_REL * max(size, 1e-300)
    mirrored_nodes = np.flatnonzero(~(np.abs(node_array[:, 1]) <= y_tol))
    index_map = np.arange(right_n)
    index_map[mirrored_nodes] = right_n + np.arange(len(mirrored_nodes))
    mirror = np.array(node_array[mirrored_nodes], dtype=float, copy=True)
    mirror[:, 1] = -mirror[:, 1]
    nodes = np.concatenate([node_array, mirror]) if right_n else np.array([], dtype=float)

    panel_array = np.asarray(half_mesh.panels, dtype=int)
    shift_pan = len(panel_array)
    panels = (
        np.concatenate([panel_array, index_map[panel_array[:, [0, 3, 2, 1]]]])
        if shift_pan else np.array([], dtype=int)
    )
    wake_array = np.asarray(half_mesh.wake_edges, dtype=int).reshape(-1, 4)
    wake_mirror = np.empty_like(wake_array)
    wake_mirror[:, :2] = wake_array[:, :2] + shift_pan
    wake_mirror[:, 2:] = index_map[wake_array[:, 2:]]
    wake_edges = np.concatenate([wake_array, wake_mirror])
    comp = np.concatenate([half_mesh.component, half_mesh.component])
    kind = np.concatenate([half_mesh.kind, half_mesh.kind])

    # Metadata of the mesh builder, when the mesh carries it. The mirror
    # panels keep the chordwise index and the side. The strips are numbered
    # from the left tip to the right tip per component, as the builder
    # numbers a full mesh: left strip n_c - 1 - s, right strip n_c + s, plus
    # the strips of the components before; tip and side panels keep -1. An
    # original node gets the station n_st - 1 + st and its mirror node
    # n_st - 1 - st (n_st station rows of the component). Other per-panel
    # or per-node arrays are copied to the mirror panels or nodes.
    field_names = {fld.name for fld in dataclasses.fields(half_mesh) if fld.init}
    known = {"nodes", "panels", "component", "kind", "wake_edges", "half", "cut_edges"}
    extra = {}
    n_half = len(half_mesh.panels)
    comp_half = np.asarray(half_mesh.component, dtype=int).reshape(-1)
    node_comp = np.zeros(right_n, dtype=int)
    if comp_half.size == n_half and n_half:
        # Shared nodes take the component of the last panel that uses them.
        last_panel = np.full(right_n, -1, dtype=int)
        np.maximum.at(last_panel, panel_array.ravel(), np.repeat(np.arange(n_half), 4))
        used = last_panel >= 0
        node_comp[used] = comp_half[last_panel[used]]
    if "cut_edges" in field_names and half_mesh.cut_edges is not None:
        extra["cut_edges"] = _mirror_cut_edges(half_mesh.cut_edges, index_map)
        # In a wing-body mesh the junction nodes belong to the lifting surface,
        # the lowest component index: their station is a wing station.
        node_comp = _lowest_component(node_comp, panel_array, comp_half)
    for name in sorted(field_names - known):
        value = getattr(half_mesh, name)
        if value is None:
            extra[name] = None
            continue
        arr = np.asarray(value)
        if name == "strip" and arr.ndim == 1 and arr.shape[0] == n_half:
            strip_half = arr.astype(int)
            right = np.full(n_half, -1, dtype=int)
            left = np.full(n_half, -1, dtype=int)
            offset = 0
            for c in np.unique(comp_half):
                sel = (comp_half == c) & (strip_half >= 0)
                if not np.any(sel):
                    continue
                first = int(np.min(strip_half[sel]))
                n_c = int(np.max(strip_half[sel])) - first + 1
                local = strip_half[sel] - first
                right[sel] = offset + n_c + local
                left[sel] = offset + n_c - 1 - local
                offset += 2 * n_c
            extra[name] = np.concatenate([right, left])
        elif name == "node_station" and arr.ndim == 1 and arr.shape[0] == right_n:
            st = arr.astype(int)
            station_max = np.empty(right_n, dtype=int)
            for c in np.unique(node_comp):
                sel = node_comp == c
                station_max[sel] = np.max(st[sel])
            orig = station_max + st
            mirror = station_max[mirrored_nodes] - st[mirrored_nodes]
            extra[name] = np.concatenate([orig, mirror])
        elif name == "wake_cp_frac" and arr.ndim == 1 and arr.shape[0] == len(half_mesh.wake_edges):
            # Mirrored wake_edges keep the na -> nb node order; build_wake reverses
            # cp_frac to 1 - cp_frac when it orders endpoints by increasing y.
            extra[name] = np.concatenate([arr, arr])
        elif arr.ndim >= 1 and arr.shape[0] == n_half:
            extra[name] = np.concatenate([arr, arr])
        elif arr.ndim >= 1 and arr.shape[0] == right_n:
            extra[name] = np.concatenate([arr, arr[mirrored_nodes]])
        else:
            extra[name] = value

    return type(half_mesh)(
        nodes=np.array(nodes, dtype=float),
        panels=np.array(panels, dtype=int),
        component=comp,
        kind=kind,
        wake_edges=np.array(wake_edges, dtype=int).reshape(-1, 4),
        half=False,
        **extra,
    )


def _reconstruct_full_mesh_reference(half_mesh: PanelMesh) -> PanelMesh:
    """Provide the loop reference of the full mesh parity tests.

    Parameters
    ----------
    half_mesh : PanelMesh
        Right-half surface mesh.

    Returns
    -------
    PanelMesh
        Full mesh with both halves and half=False.
    """
    if not half_mesh.half:
        return half_mesh

    nodes = list(half_mesh.nodes)
    right_n = len(nodes)
    node_array = np.asarray(half_mesh.nodes, dtype=float)
    size = float(np.max(np.ptp(node_array, axis=0))) if right_n else 1.0
    y_tol = _Y_ROOT_REL * max(size, 1e-300)
    index_map = np.full(right_n, -1, dtype=int)

    for i in range(right_n):
        if abs(nodes[i][1]) <= y_tol:
            index_map[i] = i
        else:
            p = np.array(nodes[i], dtype=float)
            p[1] = -p[1]
            nodes.append(p)
            index_map[i] = len(nodes) - 1

    panels = list(half_mesh.panels)
    shift_pan = len(half_mesh.panels)
    for quad in half_mesh.panels:
        p1, p2, p3, p4 = quad
        panels.append([
            int(index_map[p1]),
            int(index_map[p4]),
            int(index_map[p3]),
            int(index_map[p2]),
        ])

    wake_edges = list(half_mesh.wake_edges)
    if len(half_mesh.wake_edges) > 0:
        for w in half_mesh.wake_edges:
            up_idx, lo_idx, na, nb = w
            wake_edges.append([
                int(up_idx + shift_pan),
                int(lo_idx + shift_pan),
                int(index_map[na]),
                int(index_map[nb]),
            ])

    comp = np.concatenate([half_mesh.component, half_mesh.component])
    kind = np.concatenate([half_mesh.kind, half_mesh.kind])
    mirrored_nodes = [i for i in range(right_n) if index_map[i] != i]

    # Metadata of the mesh builder, when the mesh carries it. The mirror
    # panels keep the chordwise index and the side. The strips are numbered
    # from the left tip to the right tip per component, as the builder
    # numbers a full mesh: left strip n_c - 1 - s, right strip n_c + s, plus
    # the strips of the components before; tip and side panels keep -1. An
    # original node gets the station n_st - 1 + st and its mirror node
    # n_st - 1 - st (n_st station rows of the component). Other per-panel
    # or per-node arrays are copied to the mirror panels or nodes.
    field_names = {fld.name for fld in dataclasses.fields(half_mesh) if fld.init}
    known = {"nodes", "panels", "component", "kind", "wake_edges", "half", "cut_edges"}
    extra = {}
    n_half = len(half_mesh.panels)
    comp_half = np.asarray(half_mesh.component, dtype=int).reshape(-1)
    node_comp = np.zeros(right_n, dtype=int)
    for pi, quad in enumerate(np.asarray(half_mesh.panels, dtype=int)):
        node_comp[quad] = comp_half[pi] if comp_half.size == n_half else 0
    if "cut_edges" in field_names and half_mesh.cut_edges is not None:
        extra["cut_edges"] = _mirror_cut_edges(half_mesh.cut_edges, index_map)
        for pi, quad in enumerate(np.asarray(half_mesh.panels, dtype=int)):
            for node in quad:
                node_comp[node] = min(node_comp[node], comp_half[pi])
    for name in sorted(field_names - known):
        value = getattr(half_mesh, name)
        if value is None:
            extra[name] = None
            continue
        arr = np.asarray(value)
        if name == "strip" and arr.ndim == 1 and arr.shape[0] == n_half:
            strip_half = arr.astype(int)
            right = np.full(n_half, -1, dtype=int)
            left = np.full(n_half, -1, dtype=int)
            offset = 0
            for c in np.unique(comp_half):
                sel = (comp_half == c) & (strip_half >= 0)
                if not np.any(sel):
                    continue
                first = int(np.min(strip_half[sel]))
                n_c = int(np.max(strip_half[sel])) - first + 1
                local = strip_half[sel] - first
                right[sel] = offset + n_c + local
                left[sel] = offset + n_c - 1 - local
                offset += 2 * n_c
            extra[name] = np.concatenate([right, left])
        elif name == "node_station" and arr.ndim == 1 and arr.shape[0] == right_n:
            st = arr.astype(int)
            n_st = {int(c): int(np.max(st[node_comp == c])) + 1 for c in np.unique(node_comp)}
            orig = np.array([n_st[int(node_comp[i])] - 1 + st[i] for i in range(right_n)], dtype=int)
            mirror = np.array([n_st[int(node_comp[i])] - 1 - st[i] for i in mirrored_nodes], dtype=int)
            extra[name] = np.concatenate([orig, mirror])
        elif name == "wake_cp_frac" and arr.ndim == 1 and arr.shape[0] == len(half_mesh.wake_edges):
            # Mirrored wake_edges keep the na -> nb node order; build_wake reverses
            # cp_frac to 1 - cp_frac when it orders endpoints by increasing y.
            extra[name] = np.concatenate([arr, arr])
        elif arr.ndim >= 1 and arr.shape[0] == n_half:
            extra[name] = np.concatenate([arr, arr])
        elif arr.ndim >= 1 and arr.shape[0] == right_n:
            extra[name] = np.concatenate([arr, arr[mirrored_nodes]])
        else:
            extra[name] = value

    return type(half_mesh)(
        nodes=np.array(nodes, dtype=float),
        panels=np.array(panels, dtype=int),
        component=comp,
        kind=kind,
        wake_edges=np.array(wake_edges, dtype=int).reshape(-1, 4),
        half=False,
        **extra,
    )
