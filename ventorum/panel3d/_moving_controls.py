"""Sealed plain controls for the private source-doublet march.

Use the steady section construction of H. Glauert (1927, R&M 1095)
with Ventorum's spanwise transition. For the moving boundary see
L. Morino and M. Gennaretti (1992) and J. Katz and A. Plotkin (2001,
chapter 13). The section grid can slide along the moving surface.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.sparse import csr_matrix

from ventorum.core.errors import InputError
from ventorum.geometry.controls import MAX_CONTROL_DEFLECTION_DEG, validate_controls
from ventorum.geometry.lattice import _sorted_sections
from ventorum.panel3d.images import mirror_panels_y, reconstruct_full_mesh
from ventorum.panel3d.kernels import _precompute_geometry
from ventorum.panel3d.mesh import CONTROL_TRANSITION, _span_length_rate, mesh_aircraft
from ventorum.panel3d.post import build_surface_gradient_operator

_LIMIT = np.radians(MAX_CONTROL_DEFLECTION_DEG)
# The steady builder omits a control at exactly zero. Keep its stations
# with a normal float whose rotation is below the resolution of the mesh.
_NEUTRAL = np.finfo(float).tiny


def _ramp_width(surf, control, eta):
    """Return the nominal sealed transition width at a side edge [-].

    The steady builder uses this span parameter width unless another
    edge, the root or the tip limits it.
    """
    sections = _sorted_sections(surf)
    chord = np.interp(eta, [s.y_frac for s in sections], [s.chord for s in sections])
    width = CONTROL_TRANSITION * chord / max(_span_length_rate(surf, eta), 1e-300)
    return min(width, control.eta_end - control.eta_start)


def _rig_aircraft(aircraft, names):
    """Keep the hinge and transition stations at the trim angles [rad]."""
    ac = aircraft.clone()
    trim = {}
    for i, surf in enumerate(ac.surfaces):
        validate_controls(surf)
        active = []
        for j, control in enumerate(surf.controls):
            if control.name in names:
                trim[i, j] = control.deflection
                control.deflection = control.deflection or _NEUTRAL
            if control.deflection:
                active.append(control)
        if not any(c.name in names for c in active):
            continue
        # At a shared edge the steady mesh makes a gap closure. Its
        # triangle count depends on crossings of the two outlines. If two
        # transitions overlap, the steady builder shortens them to the gap.
        # A small gap then gives sliver panels and incorrect loads.
        active.sort(key=lambda c: c.eta_start)
        if (any(b.eta_start - a.eta_end
                < 0.5 * (_ramp_width(surf, a, a.eta_end) + _ramp_width(surf, b, b.eta_start))
                for a, b in zip(active, active[1:]))
                or any(surf.is_symmetric and not c.symmetric and c.eta_start == 0 for c in active)):
            raise InputError(
                "Moving controls need separate edges whose sealed transitions do not overlap."
            )
    if set(names) - set(ac.control_names()):
        raise InputError("Unknown moving control name.")
    return ac, trim


def _corner_mean(values, panels):
    """Average corner velocities [m/s] at each collocation point."""
    result = values.mean(axis=1)
    tri = panels[:, 2] == panels[:, 3]
    result[tri] = values[tri, :3].mean(axis=1)
    return result


class _ControlRig:
    """Keep fixed panel indices and the local hinge axes of a thick mesh."""

    def __init__(self, aircraft, trim, coords, geometry, settings, nc):
        self.trim = trim
        self.current = trim
        self._aircraft = aircraft
        self._controls = {(i, j): aircraft.surfaces[i].controls[j] for i, j in trim}
        self._names = {c.name for c in self._controls.values()}
        self._coords = coords
        self._template = geometry.mesh
        self.partner = None
        if not geometry.mesh.half and all(s.is_symmetric for s in aircraft.surfaces) and all(
            c.symmetric or not c.deflection for s in aircraft.surfaces for c in s.controls
        ):
            # The steady transition builder appends the exact mirror of
            # each component in the same panel order, at every angle.
            pairs = []
            for i in range(len(aircraft.surfaces)):
                ids = np.flatnonzero(geometry.mesh.component == i)
                pairs.append(np.roll(ids, len(ids) // 2))
            self.partner = np.concatenate(pairs)
        self._options = dict(
            n_chord=nc, chord_spacing=settings.panel_chord_spacing, half=geometry.mesh.half,
            spacing=settings.spacing, scale_root_thickness=settings.panel_scale_root_thickness,
        )
        # Use the actual counts, including proportional span divisions.
        for surface, meta in zip(aircraft.surfaces, geometry.geom_meta):
            surface.n_panels = len(meta["area"])
        self._hinges = {}
        neutral = dict.fromkeys(trim, 0.0)
        base = self._nodes(neutral)
        # Linked controls can have different hinge lines on the same surface.
        for key in trim:
            probe = self._nodes({**neutral, key: _LIMIT})
            self._hinges[key] = self._hinge_map(key, base, probe)

    def _nodes(self, angles):
        """Return station positions [m] from the steady sealed section mesh."""
        for key, angle in angles.items():
            self._controls[key].deflection = angle or _NEUTRAL
        mesh = mesh_aircraft(self._aircraft, self._coords, **self._options)
        if (not np.array_equal(mesh.panels, self._template.panels)
                or not np.array_equal(mesh.wake_edges, self._template.wake_edges)):
            raise InputError("The moving control changed the mesh topology.")
        return mesh.nodes

    def _hinge_map(self, key, base, probe):
        """Get hinge points [m] and signed rotation vectors per radian.

        The neutral upper and lower hinge nodes give the pivot. The
        trailing edge rotates exactly. Its turn in a known deflection
        gives the local axis and ramp factor, also at a mirrored station.
        """
        mesh = self._template
        pan = mesh.panels
        # Each internal chord station starts the next surface panel.
        column = np.zeros(len(base), dtype=int)
        np.maximum.at(column, pan, mesh.chord_index[:, None])
        column[np.unique(mesh.wake_edges[:, 2:])] += 1
        ids = np.flatnonzero(mesh.component == key[0])
        nodes = np.unique(pan[ids])
        te = nodes[column[nodes] == column[nodes].max()]
        te = te[np.argsort(mesh.node_station[te])]
        # Read the chord fractions of one neutral section. Project along
        # the chord, perpendicular to the first upper-lower node pair.
        row = np.argmax(np.linalg.norm(probe[te] - base[te], axis=1))
        section = nodes[mesh.node_station[nodes] == row]
        a, b = base[section[column[section] == 1]]
        thickness = a - b
        le = base[section[column[section] == 0][0]]
        chord = base[te[row]] - le
        chord -= thickness * ((chord @ thickness) / (thickness @ thickness))
        fractions = (base[section] - le) @ chord / (chord @ chord)
        k = column[section[np.argmin(abs(fractions - self._controls[key].hinge_x_c))]]
        hinge_nodes = nodes[column[nodes] == k]
        hinge = np.zeros((len(te), 3))
        np.add.at(hinge, mesh.node_station[hinge_nodes], 0.5 * base[hinge_nodes])
        arm, moved = base[te] - hinge, probe[te] - hinge
        cross = np.cross(arm, moved)
        length = np.linalg.norm(cross, axis=1)
        angle = np.arctan2(length, np.sum(arm * moved, axis=1))
        axis = cross * (angle / (_LIMIT * np.maximum(length, 1e-300)))[:, None]
        # Include both hinge corners on the aft panel only.
        aft = ids[column[pan[ids]].max(axis=1) > k]
        station = mesh.node_station[pan[aft]]
        return aft, hinge[station], axis[station]

    def pose(self, mesh, controls, rates):
        """Return the requested mesh [m] and angles [rad]."""
        if (controls.keys() | rates.keys()) - self._names:
            raise InputError("Unknown moving control name.")
        angles = {key: controls.get(c.name, self.trim[key]) for key, c in self._controls.items()}
        if any(not np.isfinite(a) or abs(a) > _LIMIT for a in angles.values()):
            raise InputError(f"Use finite deflections up to {MAX_CONTROL_DEFLECTION_DEG:g} deg.")
        if any(not np.isfinite(r) for r in rates.values()):
            raise InputError("Use finite control rates [rad/s].")
        if angles != self.current:
            mesh = replace(self._template, nodes=self._nodes(angles))
        return mesh, angles

    def velocities(self, mesh, angles, rates):
        """Return material and grid velocities in body axes [m/s].

        Differentiate the steady resampling in angle, independent of the
        time step. Balance second-order truncation and round-off. Use an
        inward second-order difference at a travel limit.
        """
        panels = mesh.panels
        material = np.zeros((len(panels), 3))
        grid = np.zeros_like(mesh.nodes)
        h = np.cbrt(np.finfo(float).eps)
        for key, control in self._controls.items():
            rate = rates.get(control.name, 0.0)
            if not rate:
                continue
            ids, hinge, axis = self._hinges[key]
            corners = panels[ids]
            v = np.cross(rate * axis, mesh.nodes[corners] - hinge)
            material[ids] += _corner_mean(v, corners)
            angle = angles[key]
            if abs(angle) + h <= _LIMIT:
                plus = self._nodes({**angles, key: angle + h})
                minus = self._nodes({**angles, key: angle - h})
                grid += rate * (plus - minus) / (2 * h)
            else:
                step = -np.copysign(h, angle)
                near = self._nodes({**angles, key: angle + step})
                far = self._nodes({**angles, key: angle + 2 * step})
                grid += rate * (4 * (near - mesh.nodes) - (far - mesh.nodes)) / (2 * step)
        return material, _corner_mean(grid[panels], panels)


def _update_gradient(solver, moved):
    """Replace the affected rows of the full surface gradient [1/m]."""
    mesh, geom = solver._full_mesh, solver._full_geom
    panels = solver._standardized_full_panels

    def neighbours(selected):
        used = np.zeros(len(mesh.nodes), dtype=bool)
        used[panels[selected]] = True
        return used[panels].any(axis=1)

    # A corner fit uses all incident panels. Keep an extra ring for the
    # fits of the affected neighbours. A swept nose also uses the whole
    # root section to find its chord frame and nose radius.
    target = neighbours(moved)
    root = (mesh.nodes[panels, 1] == 0).sum(axis=1) >= 2
    if np.any(root & target):
        target |= root
    patch = neighbours(target)
    # Preserve the cut rule by panel kind, even for an interior flap.
    patch[np.flatnonzero(mesh.kind == "tip")[0]] = True
    wake = mesh.wake_edges
    wake = wake[patch[wake[:, :2]].any(axis=1)].copy()
    patch[wake[:, :2]] = True
    ids = np.flatnonzero(patch)
    wake[:, :2] = np.searchsorted(ids, wake[:, :2])
    local = build_surface_gradient_operator(
        mesh.nodes, panels[ids], geom.centroid[ids], geom.normal[ids], geom.area[ids],
        wake, kinds=mesh.kind[ids],
    ).tocoo()
    # A weight can become zero or appear for the first time at neutral.
    # Replace complete rows, including their sparse column indices.
    old = solver._grad_op.tocoo()
    rows = 3 * ids[local.row // 3] + local.row % 3
    add, keep = target[rows // 3], ~target[old.row // 3]
    return csr_matrix((
        np.r_[old.data[keep], local.data[add]],
        (np.r_[old.row[keep], rows[add]], np.r_[old.col[keep], ids[local.col[add]]]),
    ), shape=old.shape)


def _proposed_geometry(solver, mesh):
    """Compute the moved collocation points [m] before sampling the gust."""
    full = reconstruct_full_mesh(mesh)
    geom = _precompute_geometry(full.nodes[solver._standardized_full_panels])
    return full, geom


def _move_geometry(solver, mesh, full, geom):
    """Update the owned solver geometry [m] and return the moved panel mask."""
    vertices = mesh.nodes[solver.standardized_panels]
    moved = np.any(vertices != solver.body_verts, axis=(1, 2))
    n = len(vertices)
    solver.mesh, solver._full_mesh = mesh, full
    solver.body_verts, solver._full_geom = vertices, geom
    solver.centroids, solver.normals, solver.areas = geom.centroid[:n], geom.normal[:n], geom.area[:n]
    if mesh.half:
        solver._body_verts_m = mirror_panels_y(vertices)
    solver._grad_op = _update_gradient(solver, np.tile(moved, 2) if mesh.half else moved)
    solver.wake = solver._build_wake(
        mesh.nodes, solver.standardized_panels, mesh.wake_edges, solver.normals, mesh.wake_cp_frac, None,
    )
    solver._full_wake = solver._build_wake(
        full.nodes, solver._standardized_full_panels, full.wake_edges, geom.normal, full.wake_cp_frac, None,
    ) if mesh.half else solver.wake
    # Unit onsets for p, q, r have the signs of the AVL body axes.
    solver._v_unit[3:] = np.cross(np.diag([1., -1., 1.])[:, None], solver.centroids - solver.ref_point)
    solver._unit_sigma = -np.sum(solver.normals * solver._v_unit, axis=2).T
    # A steady comparison can have populated the caches at the old pose.
    solver._configs.clear()
    solver._attitude_cache.clear()
    solver._body_parts = solver._full_solver = None
    return moved
