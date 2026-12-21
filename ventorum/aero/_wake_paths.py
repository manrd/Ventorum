"""Replace the straight wake legs in the Katz and Plotkin (2001) horseshoes.

Use the same finite-segment and ray cores as the rigid lattice. Keep the
remote parts of a curved filament in the Biot-Savart sum. See W. Van
Hoydonck, M. Gerritsma and M. van Tooren (2012), arXiv:1204.2699.
"""

import numpy as np
from numba import njit, prange

from ventorum.aero.vortex_numba import _ray_terms, _seg_terms


@njit(cache=True, parallel=True)
def _difference(points, group, extra, paths, edge, source_group, rc2, direction, strength, tensor):
    # Each path replaces one outgoing ray. Sum directly into one velocity
    # for convection. Only the small bound system needs separate columns.
    out = np.zeros((len(points), len(edge) if tensor else 1, 3))
    dx, dy, dz = direction
    # Segment vectors of every path, once per call instead of per point.
    n_path, n_node = paths.shape[0], paths.shape[1]
    seg = np.empty((n_path, n_node - 1, 3))
    for j in range(n_path):
        for k in range(n_node - 1):
            seg[j, k, 0] = paths[j, k + 1, 0] - paths[j, k, 0]
            seg[j, k, 1] = paths[j, k + 1, 1] - paths[j, k, 1]
            seg[j, k, 2] = paths[j, k + 1, 2] - paths[j, k, 2]
    for i in prange(len(points)):
        px, py, pz = points[i]
        for j in range(len(edge)):
            core = rc2[j]
            if group[i] != source_group[j]:
                core += extra[i]
            w = paths[edge[j]]
            sg = seg[edge[j]]
            x, y, z = px - w[0, 0], py - w[0, 1], pz - w[0, 2]
            r = np.sqrt(x * x + y * y + z * z + 1e-300)
            a, b, c = _ray_terms(x, y, z, r, dx, dy, dz, core)
            u, v, t = -a, -b, -c
            for k in range(1, len(w)):
                X, Y, Z = px - w[k, 0], py - w[k, 1], pz - w[k, 2]
                R = np.sqrt(X * X + Y * Y + Z * Z + 1e-300)
                a, b, c = _seg_terms(
                    x, y, z, X, Y, Z, sg[k - 1, 0], sg[k - 1, 1], sg[k - 1, 2], r, R, core
                )
                u, v, t = u + a, v + b, t + c
                x, y, z, r = X, Y, Z, R
            a, b, c = _ray_terms(x, y, z, r, dx, dy, dz, core)
            col = j if tensor else 0
            out[i, col, 0] += strength[j] * (u + a)
            out[i, col, 1] += strength[j] * (v + b)
            out[i, col, 2] += strength[j] * (t + c)
    return out


class Paths:
    """Map panel strengths to attached wake paths with the original source cores."""

    def __init__(self, lattice, direction, ground):
        self.direction, self.ground = direction, ground
        groups = lattice.strip_core_group
        if groups is None:
            groups = lattice.strip_surface
        self.sheets = []
        for surf in lattice.surfaces:
            idx = np.flatnonzero(lattice.strip_surface[lattice.panel_strip] == surf.index)
            left = lattice.panel_strip[idx] - surf.strips.start
            # Shared edges can have different source radii. Combine only
            # contributions with identical kernels, including the group.
            keys = np.column_stack(
                (np.r_[left, left + 1], np.tile(groups[lattice.panel_strip[idx]], 2), np.tile(lattice.rc[idx], 2))
            )
            unique, inv = np.unique(keys, axis=0, return_inverse=True)
            self.sheets.append((idx, inv.ravel(), unique[:, 0].astype(int), unique[:, 1].astype(int), unique[:, 2] ** 2))

    def correction(self, nodes, points, targets, gamma=None):
        """Return the velocity change [m/s] or its panel tensor [1/m] at points [m]."""
        if targets is None:
            group, extra = np.zeros(len(points), dtype=int), np.zeros(len(points))
        else:
            group, extra = targets.group, targets.rc**2
        tensor = gamma is None
        if tensor:
            out = np.empty((len(points), sum(len(sheet[0]) for sheet in self.sheets), 3))
        else:
            out = np.zeros_like(points, dtype=float)
        p = points if self.ground is None else np.vstack((points, self.ground.reflect_points(points)))
        if self.ground is not None:
            group, extra = np.tile(group, 2), np.tile(extra, 2)
        from ventorum.aero import vortex as _vortex

        for w, (idx, inv, edge, src, rc2) in zip(nodes, self.sheets, strict=True):
            weight = np.ones(len(edge)) if tensor else np.bincount(inv, np.r_[-gamma[idx], gamma[idx]])
            paths = np.ascontiguousarray(w.transpose(1, 0, 2))
            if _vortex.kernel_backend_for("induced", len(edge)) == "tenuon":
                from ventorum.aero import vortex_tenuon as _vtn

                if tensor:
                    v = _vtn.polyline_diff_tensor_kernel(
                        p, group, extra, paths, edge, src, rc2, self.direction
                    )
                else:
                    v = _vtn.polyline_diff_eval_kernel(
                        p, group, extra, paths, edge, src, rc2, self.direction, weight
                    )
            else:
                v = _difference(p, group, extra, paths, edge, src, rc2, self.direction, weight, tensor)
            if self.ground is not None:
                # This reflection includes the negative image circulation.
                v = v[: len(points)] + self.ground.reflect_directions(v[len(points) :])
            if tensor:
                out[:, idx] = v[:, inv[len(idx) :]] - v[:, inv[: len(idx)]]
            else:
                out += v[:, 0]
        return out
