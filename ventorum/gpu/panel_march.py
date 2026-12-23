"""CUDA time march for the source-doublet panel method.

Use the wake jump of L. Morino, L. T. Chen and E. O. Suciu (1975) and
the unsteady Bernoulli equation of J. Katz and A. Plotkin (2001, chapter
13). For moving controls see L. Morino and M. Gennaretti (1992). Use
the images of A. O. Nuhait and D. T. Mook (1989) in ground effect.
For pressure closure see S. A. Kinnas and C. Y. Hsin (1992) and
the edge potential of N. Bose (1994).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from ventorum.core.errors import GroundStrikeError
from ventorum.gpu.memory import DeviceMemoryShort
from ventorum.gpu.panel_march_solve import PanelMarchSolve
from ventorum.gpu.panel_march_wake import _march_wake, _wake_workspace, _wake_workspace_bytes
from ventorum.panel3d import gpu as panel_gpu
from ventorum.panel3d._moving_controls import _move_geometry, _proposed_geometry
from ventorum.panel3d.images import mirror_points_y, reflect_panels_plane
from ventorum.panel3d.mesh import PanelMesh
from ventorum.panel3d.unsteady import _SHED_FRACTION, _MarchLoads, _PanelStepper
from ventorum.unsteady.gusts import _OneMinusCosineGust, _SharpEdgedGust, _flow_basis, _resolve_direction_vector
from ventorum.unsteady.timedomain import _TimeDomainGPUState, _check_wake_memory

# Relative two-norm of the complete Morino residual after two corrections.
# Allow for variation in the LU pivots and reductions across CUDA devices.
REFINEMENT_FLOOR = 1e-12


@dataclass(slots=True)
class _Loads(_MarchLoads):
    """Integrated loads and diagnostics. The surface fields stay on the device."""

    peak_onset_speed: float  # m/s
    clearance: float | None  # m


@dataclass(slots=True)
class _Trial:
    """Accepted state before a free-flight trial. The wake stays on the GPU."""

    device: _TimeDomainGPUState
    step: int
    n_initial_wake: int
    n_rows: int
    steady: bool
    shift: np.ndarray
    prev_gust: np.ndarray
    prev_gust2: np.ndarray
    prev_gust_uniform: bool
    prev_gust2_uniform: bool
    prev_step_uniform: bool
    mesh: PanelMesh
    angles: dict | None
    residual: float


class _MarchMemoryError(DeviceMemoryShort):
    """The estimated panel system and wake exceed the free CUDA memory."""


def _check_memory(solver, rows, dense, ground, gust):
    """Include the wake, Krylov basis, strip solves and sparse gradient [B]."""
    n, ns = len(solver.centroids), len(solver.wake.wake_up)
    # Keep the float64 operator, also for the mixed-precision solve.
    size = panel_gpu.required_bytes(n, torch.float64, half=solver.mesh.half, ground=ground,
                                    assembly="parts" if dense else "fused")
    count = rows * ns
    # Corners, trial copy, body transform and RK4 work vectors.
    size += 8 * count * (4 * 12 + 2 + (8 * 12 if gust else 0))
    # The final block also holds the attached row and its influence columns.
    # Use the same buffers as the march allocates in _initialize_system.
    size += _wake_workspace_bytes(n, count, ns)
    size += 8 * (8 * ns + 18)
    size += 8 * (n * (4 * ns + 128) + 3 * ns * ns) + 16 * solver._grad_op.nnz
    if solver.kutta == "pressure":
        # Multiple right-hand sides, solutions and refinement work arrays.
        size += 8 * (8 * n * ns + 2 * ns * ns)
    free = panel_gpu.free_device_bytes(solver._gpu_device)
    if size > free:
        raise _MarchMemoryError(
            "The CUDA panel march for the system and wake",
            size, free, solver._gpu_device,
            hint="Use a coarser mesh or fewer steps.",
        )


class GPUPanelStepper(_PanelStepper):
    """Advance the same prescribed panel wake with CUDA arrays.

    The host prepares the fixed-topology mesh, the pose and user inputs.
    The registered device state owns the dense operators, LU, sparse
    gradient, wake buffers and doublet histories. Only the integrated
    loads and diagnostics are needed by the flight equations.
    """

    _backends = ("gpu",)

    def __init__(self, solver, condition, *, precision, n_steps, **kwargs):
        self.precision = precision
        self._capacity = n_steps + (3 if kwargs.get("initial_wake") == "steady" else 0)
        self.max_residual = 0.0
        self._n_rows = 0
        self._state = _TimeDomainGPUState(precision)
        with self._state.step_scope():
            super().__init__(solver, condition, **kwargs)

    @property
    def n_rows(self):
        """Number of occupied rows in the shed wake buffer [-]."""
        return self._n_rows

    def _array(self, data, dtype=torch.float64):
        """Put a geometry or input array on the current CUDA device."""
        if isinstance(data, np.ndarray) and (not data.flags.writeable or any(s < 0 for s in data.strides)):
            data = data.copy()
        return torch.as_tensor(data, device=self.solver._gpu_device, dtype=dtype)

    def _initialize_system(self):
        """Check the full march budget before any dense allocation."""
        solver, t = self.solver, self._state.tensors
        ns = len(self._te)
        _check_wake_memory(self._capacity, ns, self.dt, self._field is not None)
        _check_memory(solver, self._capacity, self._dense_sources, self.ground is not None, self._field is not None)
        t["body"], t["source"] = self._system(solver.body_verts)
        # The steady operator uses the host unit sources for assembly.
        # Give the device copy to the registered state.
        t["unit_sigma"], solver._gpu_unit_sigma = solver._gpu_unit_sigma, None
        t["up"] = self._array(solver.wake.wake_up, torch.long)
        t["lo"] = self._array(solver.wake.wake_lo, torch.long)
        t["ref"] = self._array(solver.ref_point)
        t["pose"] = t["ref"].new_empty((6, 3))
        t["wind"] = self._array(self.wind)
        t["sheet"] = self._array(self._sheet)
        t["sheet_dir"] = self._array(self._sheet_dir)
        # Gather the shed and attached rows from three successive edge lines.
        # Each line has two endpoints per strip in the steady mesh order.
        indices = 2 * np.arange(ns)[:, None] + [0, 2 * ns, 2 * ns + 1, 1]
        indices[self._reverse] = indices[self._reverse][:, [0, 3, 2, 1]]
        t["row_indices"] = self._array(np.concatenate((indices + 2 * ns, indices)).ravel(), torch.long)
        t["rows"] = t["ref"].new_empty((self._capacity, ns, 4, 3))
        t["strengths"] = t["ref"].new_empty((self._capacity, ns))
        t["shifted"] = t["ref"].new_empty((self._capacity * ns, 4, 3))
        t["wake_body"] = torch.empty_like(t["shifted"])
        t["mu"] = t["mu2"] = t["jump"] = t["edge"] = t["shed"] = None
        t["strip_area"] = self._array(self.strip_area)
        strips = solver._full_mesh.strip if ns else np.empty(0, dtype=int)
        t["keep"] = self._array(np.flatnonzero(strips >= 0), torch.long)
        t["strip"] = self._array(strips[strips >= 0], torch.long)
        self._upload_geometry()
        t["wake_work"] = _wake_workspace(t["points"], self._capacity * ns, ns)

    def _upload_geometry(self):
        """Refresh the geometry [m], unit onsets and gradient [1/m] of a pose."""
        solver, t = self.solver, self._state.tensors
        t["te"] = self._array(self._te)
        t["points"] = self._array(solver.centroids)
        t["normals"] = self._array(solver._full_geom.normal)
        t["area"] = self._array(solver._full_geom.area)
        t["arm"] = self._array(solver._moment_points - solver.ref_point)
        t["onset"] = self._array(solver._v_unit.reshape(6, -1))
        grad = solver._grad_op[:3 * len(solver.centroids)].tocsr()
        # Store the three buffers separately. The device registry can move
        # each of their storages to the host on an external release.
        t["gradient"] = (self._array(grad.indptr, torch.int32), self._array(grad.indices, torch.int32),
                         self._array(grad.data))

    def _system_at_pose(self, plane, moved=None):
        """Update changed real blocks and assemble the current image in body axes."""
        solver, t = self.solver, self._state.tensors
        if moved is not None:
            self._update_blocks(moved, solver.body_verts, t["body"], t["source"])
            self._upload_geometry()
        changed = moved is not None
        if plane is not None:
            same = self._plane is not None and plane[1] == self._plane[1] and np.array_equal(plane[0], self._plane[0])
            if not same or changed:
                image = reflect_panels_plane(solver.body_verts, *plane)
                t.pop("combined", None)
                if same:
                    self._update_blocks(moved, image, t["image"], t["image_source"])
                else:
                    t.pop("image", None)
                    t.pop("image_source", None)
                    t["image"], t["image_source"] = self._system(image)
                t["combined"] = t["body"] + t["image"]
                self._plane = plane
                changed = True
        if changed:
            t["changed"] = True

    def _edge_values(self, values, indices):
        """Download only rows needed for the pressure Kutta fit."""
        return values[self._array(indices, torch.long)].cpu().numpy()

    def _solve_sample(self, rhs, first):
        """Solve for body doublets [m^2/s] and check the complete residual."""
        t = self._state.tensors
        solver = PanelMarchSolve(panel_gpu.resolve_dtype(self.precision), t["up"], t["lo"],
                                 record=self.solver._record_tenuon_solve)
        solver.lu = t.pop("lu", None)
        initial = t["mu"]
        solver._current = t.get("current", False)
        if (not solver._current or t.get("changed")) and initial is not None and t["mu2"] is not None:
            initial = 2 * initial - t["mu2"]
        columns = self._pressure_kutta and first is not None
        if columns:
            rhs = torch.column_stack((rhs, -first))
        mu, residual = solver.solve(
            t.get("combined", t["body"]), rhs, first, initial, changed=t.pop("changed", False),
        )
        # Keep only tensor storages in the registered holder between steps.
        t["lu"], t["current"] = solver.lu, solver._current
        # A steady start can solve twice before the first load download.
        if "residual" in t:
            residual = torch.maximum(t["residual"], residual)
        t["residual"] = residual
        return (mu[:, 0], mu[:, 1:]) if columns else (mu, None)

    def _rhs(self, vector):
        """Return the potential of the body sources and their images [m^2/s]."""
        t = self._state.tensors
        rhs = -(t["source"] @ vector)
        if self.ground is not None:
            rhs -= t["image_source"] @ vector
        return rhs

    def _row(self, edge, back):
        """Build a row [m] with the orientation of the steady mesh."""
        indices = self._state.tensors["row_indices"][4 * len(edge):]
        return torch.index_select(torch.cat((edge, back)).view(-1, 3), 0, indices).view(-1, 4, 3)

    def _attached(self, rhs, origin, rot, starting):
        """Shed the old jump, subtract its potential and return the new columns."""
        if not len(self._te):
            return None
        t = self._state.tensors
        previous = t["edge"]
        edge = t["edge"] = (t["te"] - t["ref"]) @ rot.T + origin
        options = dict(half=self.solver.mesh.half, plane=self._plane, far_ratio=self.solver.far_ratio)
        if starting:
            length = min(_SHED_FRACTION * self.speed * self.dt, self.solver.wake_length)
            direction = rot @ t["sheet_dir"]
            t["shed"] = edge + length * direction
            self._n_rows = int(length < self.solver.wake_length)
            if self.n_rows:
                t["rows"][0] = self._row(t["shed"], edge + self.solver.wake_length * direction)
            first = t["sheet"]
        elif previous is None:
            return None
        else:
            shed = edge + _SHED_FRACTION * (previous - edge)
            back, t["shed"] = t["shed"], shed
            if back is not None:
                # The next empty row holds the attached panels for this
                # solve only. Transform all active rows together.
                rows = t["rows"]
                pair = rows[self.n_rows:self.n_rows + 2].view(-1, 3)
                lines = torch.cat((edge, shed, back)).view(-1, 3)
                torch.index_select(lines, 0, t["row_indices"], out=pair)
                t["strengths"][self.n_rows] = t["jump"]
                self._n_rows += 1
                panels = rows[:self.n_rows + 1].view(-1, 4, 3)
                shifted = t["shifted"][:len(panels)]
                body = t["wake_body"][:len(panels)]
                torch.sub(panels, origin, out=shifted)
                torch.matmul(shifted, rot, out=body)
                body.add_(t["ref"])
                first, potential = _march_wake(
                    t["points"], body, t["strengths"][:self.n_rows].flatten(), t["wake_work"], **options,
                )
                rhs -= potential
                return first
            first = (self._row(edge, shed) - origin) @ rot + t["ref"]
        return _march_wake(t["points"], first, None, t["wake_work"], **options)[0]

    def _start_steady(self, gust):
        """Solve the undisturbed sample before the first command."""
        t = self._state.tensors
        origin = np.zeros(3) if self._field is not None else self.dt * (self._convection + self._parallel(gust) / 6)
        self._system_at_pose(self._body_plane(np.eye(3), 0, 0)[0])
        weights = self._array(np.r_[self._stream, np.zeros(3)])
        rhs = self._rhs(t["unit_sigma"] @ weights if self._dense_sources else weights)
        first = self._attached(rhs, self._array(origin), self._array(np.eye(3)), True)
        mu, sensitivity = self._solve_sample(rhs, first)
        if self._pressure_kutta:
            onset = (weights @ t["onset"]).view(-1, 3)
            result, _ = self._fit_pressure(mu, sensitivity, onset)
            delta = self._array(result.delta)
            mu = mu + sensitivity @ delta
        t["mu"] = mu
        t["jump"] = mu[t["up"]] - mu[t["lo"]]
        if self._pressure_kutta:
            t["jump"] += delta
        if self.n_rows:
            t["strengths"][0] = t["jump"]
        if self._pressure_kutta:
            return result.n_iters, result.residual, result.converged
        return None

    def _wake_gust(self, points, time):
        """Sample a convected gust [m/s] at wake points [m] and time [s]."""
        if time < 0:
            return torch.zeros_like(points)
        field = self._field
        if not isinstance(field, (_SharpEdgedGust, _OneMinusCosineGust)):
            # A Python field can depend on all its points. Keep its NumPy
            # interface and call it once per RK stage in the CPU point order.
            return self._array(self._sample_field(points.cpu().numpy(), time))
        axis = self._array(_flow_basis(field._condition, field._ground)[0])
        direction = self._array(_resolve_direction_vector(field.direction, field._condition, field._ground))
        xi = field.x_front + field._V_inf * time - points @ axis
        if isinstance(field, _SharpEdgedGust):
            return (xi >= 0)[:, None] * (field.amplitude * direction)
        value = (0.5 * field.amplitude) * (1 - torch.cos((2 * math.pi / field.length) * xi))
        return torch.where((xi >= 0) & (xi <= field.length), value, 0.0)[:, None] * direction

    def _advect_field(self):
        """Move the saved lines and older panels [m] on CUDA with classical RK4."""
        t = self._state.tensors
        if t["edge"] is None:
            return False
        ns = len(self._te)
        lines = [t["edge"]]
        rows = t["rows"][:self.n_rows]
        if t["shed"] is not None:
            lines.append(t["shed"])
        # Match the two packed sets of endpoints in the lattice integrator.
        parts = torch.cat([torch.stack(lines), rows.reshape(-1, ns, 2, 3)])
        points = parts.permute(2, 0, 1, 3).reshape(-1, 3) + t["ref"]
        dt, start = self.dt, (self.step - 1) * self.dt
        base = self._array(self._convection)
        normal = None if self.ground is None else self._array(self.ground.normal)
        disturbed = torch.zeros((), device=points.device, dtype=torch.bool)

        def velocity(p, time):
            v = self._wake_gust(p, time)
            disturbed.logical_or_(v.any())
            if normal is not None:
                v = v - (v @ normal)[:, None] * normal
            return base + v

        k1 = velocity(points, start)
        k2 = velocity(points + (0.5 * dt) * k1, start + 0.5 * dt)
        k3 = velocity(points + (0.5 * dt) * k2, start + 0.5 * dt)
        k4 = velocity(points + dt * k3, start + dt)
        points += (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        if normal is not None:
            gap = (points @ normal).min().item() - self.ground.offset
            if gap <= 0:
                raise GroundStrikeError(f"Wake touches or crosses the ground plane (minimum clearance {gap:.4e} m).")
        moved = (points - t["ref"]).view(2, -1, ns, 3).permute(1, 2, 0, 3)
        t["edge"] = moved[0].contiguous()
        if t["shed"] is not None:
            t["shed"] = moved[1].contiguous()
            rows.copy_(moved[2:].reshape_as(rows))
        return bool(disturbed)

    def advance(self, **pose):
        """Advance one sample. Defer an external release until the sample ends."""
        with self._state.step_scope():
            return super().advance(**pose)

    def _advance_sample(self, rot, offset, shift, weights, gust, at_rest, plane, clearance, moved, material, grid, field):
        """Solve the moving boundary condition and advance the doublet history."""
        t = self._state.tensors
        self._system_at_pose(plane, moved)
        pose = t["pose"]
        pose.copy_(torch.from_numpy(np.vstack((rot, weights.reshape(2, 3), offset - shift))), non_blocking=True)
        rot, weights, origin = pose[:3], pose[3:5].view(-1), pose[5]
        onset = (weights @ t["onset"]).view(-1, 3)
        normal = t["normals"][:len(onset)]
        if material is not None:
            material, grid = self._array(material), self._array(grid)
            material += normal * ((grid - material) * normal).sum(dim=1, keepdim=True)
            onset -= material
        if field is not None:
            onset += self._array(field[:-1]) @ rot
            disturbed = self._advect_field()
            at_rest = at_rest and not disturbed
            if self.step == 0 and at_rest:
                t["mu"] = None
        sigma = -(onset * normal).sum(dim=1) if self._dense_sources else t["unit_sigma"] @ weights
        rhs = self._rhs(sigma if self._dense_sources else weights)
        steady = self._steady and at_rest and (self.ground is not None or not np.any(self._convection[1:]))
        starting = steady or (self._steady and t["mu"] is None)
        first = self._attached(rhs, origin, rot, starting)
        mu, sensitivity = self._solve_sample(rhs, first)
        edge_grad = None
        if self._pressure_kutta:
            result, edge_grad = self._fit_pressure(
                mu, sensitivity, onset, None if starting else t["mu"], t["mu2"],
                None if material is None else grid - material,
            )
            delta = self._array(result.delta)
            if sensitivity is not None:
                mu = mu + sensitivity @ delta
        t["jump"] = mu[t["up"]] - mu[t["lo"]]
        if self._pressure_kutta:
            t["jump"] += delta
        if starting and self.n_rows:
            t["strengths"][0] = t["jump"]
        if self.step == 0:
            self.n_initial_wake = self.n_rows + int(t["shed"] is not None)
        cp = self._pressure(mu, onset, normal, material, grid, edge_grad)
        loads = self._loads_on_device(rot, gust, cp, onset, clearance)
        if self._pressure_kutta:
            loads.record_kutta(result, cp[t["up"]] - cp[t["lo"]])
        t["mu2"], t["mu"], t["cp"], t["sigma"] = t["mu"], mu, cp, sigma
        self._steady = steady
        self._shift_gust_history(gust)
        self._shift = shift
        self.step += 1
        return loads

    def _pressure(self, mu, onset, normal, material, grid, edge_grad):
        """Compute BDF1 or BDF2 and the unsteady pressure coefficient [-]."""
        t = self._state.tensors
        prev, prev2 = t["mu"], t["mu2"]
        if prev is None:
            rate = torch.zeros_like(mu)
        elif prev2 is None:
            rate = (mu - prev) / self.dt
        elif material is not None or self._pressure_kutta:
            rate = (3 * (mu - prev) - (prev - prev2)) / (2 * self.dt)
        else:
            rate = (3 * mu - 4 * prev + prev2) / (2 * self.dt)
        full = mu.repeat(2) if self.solver.mesh.half else mu
        op = torch.sparse_csr_tensor(*t["gradient"], size=(3 * len(mu), len(full)), device=mu.device)
        gradient = (op @ full).view(-1, 3)
        if edge_grad is not None:
            gradient[self._array(self._edge_ids, torch.long)] = self._array(edge_grad)
        surface = onset - (onset * normal).sum(dim=1, keepdim=True) * normal - gradient
        cp = torch.zeros_like(mu)
        if self.speed > 1e-12:
            cp = (onset.square().sum(dim=1) - surface.square().sum(dim=1)) / self.speed**2
        cp += (2 / self.speed**2) * rate
        if material is not None:
            cp -= (2 / self.speed**2) * ((grid - material) * gradient).sum(dim=1)
        return cp

    def _loads_on_device(self, rot, gust, cp, onset, clearance):
        """Integrate panel forces [N] and moments [N m] in mean geometry axes."""
        t, solver = self._state.tensors, self.solver
        full_cp = cp.repeat(2) if solver.mesh.half else cp
        forces = (-self.q_inf * full_cp * t["area"])[:, None] * t["normals"]
        force = rot @ forces.sum(dim=0)
        moment = rot @ torch.linalg.cross(t["arm"], forces).sum(dim=0)
        fk = self._fk_load
        if fk is not None:
            force = force + torch.as_tensor(fk[0], dtype=force.dtype, device=force.device)
            moment = moment + torch.as_tensor(fk[1], dtype=moment.dtype, device=moment.device)
        scale = self.q_inf * solver.S_ref
        coeffs = t["wind"] @ force / scale
        lift = forces[t["keep"]] @ (t["wind"][2] @ rot)
        strips = torch.zeros_like(t["strip_area"]).index_add_(0, t["strip"], lift)
        strips /= self.q_inf * t["strip_area"]
        peak = onset.square().sum(dim=1).max().sqrt()
        data = torch.cat((force, moment, coeffs, peak[None], strips, t.pop("residual")[None])).cpu().numpy()
        self.max_residual = float(np.maximum(self.max_residual, data[-1]))
        return _Loads(
            CL=float(data[8]), CD=float(data[6]), CY=float(data[7]),
            Cl=float(-data[3] / (scale * solver.b_ref)), Cm=float(data[4] / (scale * solver.c_ref)),
            Cn=float(-data[5] / (scale * solver.b_ref)), F_tot=data[:3], M_tot=data[3:6],
            strip_cl=data[10:-1], gust_ref=gust, peak_onset_speed=float(data[9]), clearance=clearance,
        )

    def save_state(self):
        """Keep the accepted buffers on CUDA for repeated free-flight trials."""
        saved = _TimeDomainGPUState(self.precision)
        with self._state.step_scope(), saved.step_scope():
            t = self._state.tensors
            # Only the wake buffers change in place. New samples replace
            # the two doublets and the surface fields without changing them.
            saved.tensors.update({key: t.get(key) for key in ("mu", "mu2", "jump", "edge", "shed", "cp", "sigma")})
            for key in ("rows", "strengths"):
                saved.tensors[key] = t[key][:self.n_rows].clone()
        return _Trial(saved, self.step, self.n_initial_wake, self.n_rows, self._steady, self._shift,
                      self._prev_gust, self._prev_gust2,
                      self._prev_gust_uniform, self._prev_gust2_uniform, self._prev_step_uniform,
                      self.solver.mesh,
                      None if self._rig is None else self._rig.current, self.max_residual)

    def restore_state(self, saved):
        """Discard the trial. Reuse the dense operators if the control pose agrees."""
        with self._state.step_scope(), saved.device.step_scope():
            self.step, self.n_initial_wake = saved.step, saved.n_initial_wake
            self._n_rows, self._steady = saved.n_rows, saved.steady
            self._shift, self._prev_gust, self._prev_gust2 = saved.shift, saved.prev_gust, saved.prev_gust2
            self._prev_gust_uniform = saved.prev_gust_uniform
            self._prev_gust2_uniform = saved.prev_gust2_uniform
            self._prev_step_uniform = saved.prev_step_uniform
            self.max_residual = saved.residual
            t = self._state.tensors
            for key, value in saved.device.tensors.items():
                if key in ("rows", "strengths"):
                    t[key][:self.n_rows].copy_(value)
                else:
                    t[key] = value
            if self._rig is not None and self._rig.current != saved.angles:
                mesh = saved.mesh
                moved = _move_geometry(self.solver, mesh, *_proposed_geometry(self.solver, mesh))
                self._rig.current = saved.angles
                self._te = mesh.nodes[mesh.wake_edges[:, 2:]]
                self._plane = None
                if saved.step == 0:
                    # Rebuild in the original order after a trim probe.
                    t.pop("lu", None)
                    t["current"] = False
                    t["body"], t["source"] = self._system(self.solver.body_verts)
                    self._upload_geometry()
                else:
                    self._system_at_pose(None, moved)

    def surface_fields(self, loads):
        """Download the accepted doublets [m^2/s], sources [m/s] and pressure [-]."""
        with self._state.step_scope():
            return tuple(self._state.tensors[key].cpu().numpy() for key in ("mu", "sigma", "cp"))

    def wake_corners(self):
        """Return mean-frame wake corners [m] in full strip order."""
        with self._state.step_scope():
            t = self._state.tensors
            if t["shed"] is None:
                return np.empty((0, len(self.strip_area), 4, 3))
            first = self._row(t["edge"], t["shed"])
            rows = torch.cat((first[None], t["rows"][:self.n_rows].flip(0))).cpu().numpy()
            rows += self._shift + self.solver.ref_point
            if self.solver.mesh.half:
                rows = np.concatenate((rows, mirror_points_y(rows[:, :, [0, 3, 2, 1]])), axis=1)
            return rows[:, self._strip_order()]

    def wake_strengths(self):
        """Return the wake jumps [m^2/s] in the order of wake_corners()."""
        with self._state.step_scope():
            t = self._state.tensors
            if t["shed"] is None:
                return np.empty((0, len(self.strip_area)))
            rows = torch.cat((t["jump"][None], t["strengths"][:self.n_rows].flip(0))).cpu().numpy()
            return (np.tile(rows, 2) if self.solver.mesh.half else rows)[:, self._strip_order()]

    def release_gpu(self, *, force=False):
        """Release the CUDA state. Discard it at the end of the march."""
        return self._state.release_gpu(force=force)
