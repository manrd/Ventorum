"""Device response matrices for the viscous 3D panel coupling.

Use the Morino system of :class:`ventorum.panel3d.solver.PanelSolver`.
All strip corrections have the same left-hand side as the unit onsets.
The pressure Kutta wake columns also use this system. The nonlinear
strip equations and the edge conditions stay in the coupling.
"""

import numpy as np

from ventorum.gpu.memory import DeviceMemoryShort
from ventorum.panel3d import gpu
from ventorum.panel3d.kernels import _CHUNK_BUDGET
from ventorum.panel3d.solver import PanelSolver


def _sparse(operator, device):
    """Copy a host sparse operator to the device without a dense work array."""
    import torch

    coo = operator.tocoo()
    indices = np.stack([coo.row, coo.col]).astype(np.int64)
    return torch.sparse_coo_tensor(indices, coo.data, coo.shape, device=device).coalesce()


def source_response(solver, cfg, parity, sources):
    """Solve the body doublets of unit source panels on the device.

    Parameters
    ----------
    solver : PanelSolver
        GPU solver with the factors of *parity* stored.
    cfg : _Configuration
        Configuration of the solve (ground plane and wake strips).
    parity : str
        System name: "full", "sym" or "asym".
    sources : numpy.ndarray
        Source panels with shape (Ns, 4, 3) in m: the body panels and the
        wake source sheet.

    Returns
    -------
    numpy.ndarray
        Doublets with shape (N, Ns) in m^2/s per unit source strength,
        float64 on the host. With float32 LU factors the result takes one
        step of Carson and Higham (2018), Algorithm 1.1, as the unit
        solutions do.

    Notes
    -----
    The source matrix is built in float64 on the device, block by block of
    the collocation points, with the images of the half mesh and of the
    ground. The stored factorization solves all columns at once.
    """
    import torch

    from ventorum import gpu as gpu_select
    from ventorum.panel3d import gpu as gpu_mod
    from ventorum.panel3d.images import mirror_panels_y, reflect_panels_plane

    device = solver._gpu_device
    sets = [sources]
    if solver.mesh.half:
        sets.append(mirror_panels_y(sources))
    if cfg.ground is not None:
        normal, offset = cfg.ground
        sets += [reflect_panels_plane(panels, normal, offset) for panels in list(sets)]
    b = torch.empty((len(solver.centroids), sources.shape[0]), dtype=torch.float64, device=device)
    size = max(1, _CHUNK_BUDGET // len(solver.centroids))
    for start in range(0, len(solver.centroids), size):
        block = slice(start, start + size)
        part = None
        for panels in sets:
            if gpu_select.kernel_backend("panel3d") == "tenuon":
                from ventorum.panel3d import kernels_tenuon as kt

                mat = kt.source_matrix_tenuon(
                    solver.centroids[block], panels, device=device, dtype=torch.float64, far_ratio=solver.far_ratio,
                )
            else:
                mat = gpu_mod.influence_matrices_device(
                    solver.centroids[block], panels, device=device, dtype=torch.float64, far_ratio=solver.far_ratio,
                )[0]
            part = mat if part is None else part + mat
        b[block] = part
    lu_info = cfg.systems[parity]
    solution = solver._lu_solve(lu_info, (-b).to(solver._gpu_dtype))
    if solver._float32_gpu:
        # A Morino solve drops the strip matrices after its unit solutions.
        solver._config_strips(cfg)
        image, image_m = solver._ground_images(cfg)
        residual = solver._unit_defect(cfg, parity, b, solution, image, image_m)
        correction = solver._lu_solve(lu_info, residual.to(solver._gpu_dtype))
        solution = solution.to(torch.float64) + correction.to(torch.float64)
        # Relative residual of the refined field, for the dispatch record.
        final = solver._unit_defect(cfg, parity, b, solution, image, image_m)
        norm_r = torch.linalg.vector_norm(final, dim=0)
        norm_b = torch.linalg.vector_norm(b.to(torch.float64), dim=0)
        relative = torch.where(norm_b > 0.0, norm_r / torch.where(norm_b > 0.0, norm_b, 1.0), norm_r)
        worst = float(torch.max(relative))
        kept = getattr(cfg, "refinement_residual", None)
        cfg.refinement_residual = worst if kept is None else max(float(kept), worst)
    return solution.cpu().numpy()


class ViscousPanelSolver(PanelSolver):
    """Solve the onset, strip and wake responses together on the GPU."""

    def _set_viscous_strips(self, strips, lateral=False):
        """Map each panel to its strip before the first assembly."""
        import torch

        if self._configs or self._body_parts is not None:
            raise ValueError("Set viscous strips before the first panel solve.")
        n = len(self.centroids)
        if not strips or not np.array_equal(np.sort(np.concatenate(strips)), np.arange(n)):
            raise ValueError("Viscous strips must partition every body panel exactly once.")
        # Leave _viscous_strips unset. That switch selects separate CPU
        # solves. The device uses the ordinary combined unit solve hook.
        owner = np.empty(n, dtype=np.int64)
        for j, ids in enumerate(strips):
            owner[ids] = j
        self._strip_owner = torch.as_tensor(owner, device=self._gpu_device)
        self._strip_count = len(strips)
        self._viscous_components = (0, 2, 1) if lateral else (0, 2)
        self.gradient = _sparse(self._grad_op, self._gpu_device)
        self.incidence = torch.sparse_coo_tensor(
            torch.stack([self._strip_owner, torch.arange(n, device=self._gpu_device)]),
            torch.ones(n, dtype=torch.float64, device=self._gpu_device), (len(strips), n),
        ).coalesce()

    def _check_gpu_memory(self, half, ground, n_systems, body_cached):
        """Check the dense solve, response blocks and surface work [bytes]."""
        if getattr(self, "_strip_owner", None) is None:
            # V2 has no strip-angle columns, but it solves dense source
            # columns on the device: count the source response (N panels
            # times Ns source panels in float64) and one block of it.
            from ventorum.panel3d.kernels_warp import _active_matrix_store
            from ventorum.viscous.strip_ibl import _N_WAKE

            n = len(self.centroids)
            # The body panels and the wake source sheet of every strip.
            columns = n + len(self.wake.wake_up) * _N_WAKE
            block = max(1, _CHUNK_BUDGET // n)
            need = gpu.required_bytes(
                n, self._gpu_dtype, n_systems, half=half, ground=ground,
                body_cached=body_cached, assembly="fused",
            ) + 8 * (n * columns + min(n, block) * columns)
            self._trim_factors((0, need))
            free = gpu.free_device_bytes(self._gpu_device)
            if need > free:
                # The CPU retry of the panel solve takes this error: a short
                # device memory warns and solves on the CPU, it does not refuse.
                raise DeviceMemoryShort(
                    f"The V2 panel solve with {n} panels",
                    need, free, self._gpu_device,
                    hint="Use a coarser mesh or a GPU with more memory.",
                )
            store = _active_matrix_store()
            if store is not None:
                store.budget = max(int(free) - int(need), 0)
            return
        n = len(self.centroids)
        need = gpu.required_bytes(
            n, self._gpu_dtype, n_systems, half=half, ground=ground,
            body_cached=body_cached, assembly="fused",
        )
        # Keep B and C for one target block and its mirror. The response
        # solve needs source sums, the right-hand sides, the solution,
        # the defect, the correction and the updated field in float64.
        pair = (4 if half else 2) * min(n * n, _CHUNK_BUDGET)
        wake = len(self.wake.wake_up) if self.kutta == "pressure" else 0
        columns = gpu.N_ONSETS + len(self._viscous_components) * self._strip_count + wake
        solve = 6 * n * columns
        # Full doublets, three gradient and three velocity components,
        # Cp and its derivative. Include the unperturbed field.
        surface = len(self._full_geom.centroid) * 9 * (1 + self._strip_count + wake)
        need += 8 * (pair + solve + surface)
        self._trim_factors((0, need))
        free = gpu.free_device_bytes(self._gpu_device)
        if need > free:
            raise DeviceMemoryShort(
                f"The viscous panel solve with {n} panels",
                need, free, self._gpu_device,
                hint="Use a coarser mesh or a GPU with more memory.",
            )

    def _pair_system(self, panels_a, panels_b, sign, cols):
        """Return doublet influence [-] and source sums [m^2/s per unit onset]."""
        import torch

        if sign < 0:
            raise ValueError("Viscous panel coupling needs a full mesh for asymmetric flow.")
        if getattr(self, "_strip_owner", None) is None:
            # V2 reads no strip-angle columns: use the ordinary unit sums.
            return PanelSolver._pair_system(self, panels_a, panels_b, sign, cols)
        n = len(self.centroids)
        k = len(cols)
        ns = self._strip_count
        device = self._gpu_device
        # A strip source column has the unit onset of one component on
        # its own panels and zero on all other panels.
        sigma = torch.as_tensor(self._unit_sigma, dtype=torch.float64, device=device)
        strengths = sigma.new_zeros((n, k + ns * len(self._viscous_components)))
        strengths[:, :k] = sigma[:, list(cols)]
        rows = torch.arange(n, device=device)
        for block, component in enumerate(self._viscous_components):
            strengths[rows, k + block * ns + self._strip_owner] = sigma[:, component]

        def influence(points, panels):
            return gpu.influence_matrices_device(
                points, panels, device=device, dtype=torch.float64, far_ratio=self.far_ratio,
            )

        # Keep only the doublet matrix in the solve precision. Use each
        # source block once for all the columns before the next block.
        matrix = torch.empty((n, n), dtype=self._gpu_dtype, device=device)
        rhs = torch.empty_like(strengths)
        size = max(1, _CHUNK_BUDGET // n)
        for start in range(0, n, size):
            block = slice(start, start + size)
            b, c = influence(self.centroids[block], panels_a)
            if panels_b is not None:
                bm, cm = influence(self.centroids[block], panels_b)
                b.add_(bm, alpha=sign)
                c.add_(cm, alpha=sign)
                del bm, cm
            matrix[block] = c
            torch.mm(b, strengths, out=rhs[block])
            del b, c
        return matrix, rhs

    def _unit_solutions(self, cfg, lu_info, rhs, cols, parity, image=None, image_m=None):
        """Solve all response columns and refine the float32 LU result.

        Use Carson and Higham (2018), Algorithm 1.1, as in PanelSolver.
        Evaluate the defect with the original float64 body, images and
        wake. Keep the float64 update through surface differentiation.
        """
        import torch

        end = rhs.shape[1]
        if self.kutta == "pressure":
            wake = torch.as_tensor(self._strip_system(cfg, parity), device=self._gpu_device)
            rhs = torch.cat((rhs, wake), dim=1)
        sol = self._lu_solve(lu_info, -rhs)
        self._viscous_solve_count += 1
        self._viscous_rhs_count += rhs.shape[1]
        cfg.refinement_residual = None
        if self._float32_gpu:
            defect = self._unit_defect(cfg, parity, rhs, sol, image, image_m)
            sol = sol.double().add_(self._lu_solve(lu_info, defect))
            del defect
            residuals = self._float64_unit_residuals(cfg, parity, rhs, sol, image, image_m)
            cfg.float64_residuals.update(zip(cols, residuals[:len(cols)].tolist()))
            cfg.refinement_residual = float(np.max(residuals))

        # A half mesh solves only symmetric unit onsets. Keep the same
        # six onset indices as a full mesh for the condition weights.
        if self.mesh.half:
            cfg.unit_mu_t = sol.new_zeros((len(self.centroids), gpu.N_ONSETS))
            cfg.unit_mu_t[:, list(cols)] = sol[:, :len(cols)]
        else:
            cfg.unit_mu_t = sol[:, :len(cols)]
        cfg.viscous_units = sol[:, len(cols):end]
        cfg.viscous_wake = (sol[:, end:],) if self.kutta == "pressure" else None
        if getattr(self, "_strip_owner", None) is None:
            # The V2 strip coupling reads the six host unit doublets.
            cfg.unit_mu[:, list(cols)] = sol[:, :len(cols)].to(torch.float64).cpu().numpy()

    def _update_unit_gradients(self, cfg):
        """Keep the host data of the V2 strip coupling, else release it.

        The V1 coupling takes the surface gradient on the device after it
        combines the unit onsets for each condition, so its host unit
        doublets are released. The V2 strip coupling reads the host unit
        doublets and their surface gradients.
        """
        if getattr(self, "_strip_owner", None) is None:
            super()._update_unit_gradients(cfg)
            return
        cfg.unit_mu = None

    @staticmethod
    def _factor_bytes(cfg):
        """Count LU factors and the shared storage of device responses [bytes]."""
        host, device = PanelSolver._factor_bytes(cfg)
        if cfg.unit_mu is not None:
            host += cfg.unit_mu.nbytes
        # The strip and wake columns are views of the same solution.
        # The six onset columns have separate storage on a half mesh.
        storage = {}
        for field in (cfg.unit_mu_t, cfg.viscous_units):
            if field is not None:
                data = field.untyped_storage()
                storage[data.data_ptr()] = data.nbytes()
        return host, device + sum(storage.values())

    def _drop_factors(self, cfg):
        """Release the device responses with the factors of this configuration."""
        super()._drop_factors(cfg)
        cfg.unit_mu_t = cfg.viscous_units = cfg.viscous_wake = None
        cfg.systems.clear()


class PanelSurface:
    """Superpose a condition and its angle and wake derivatives on the full mesh.

    Use the surface gradient and pressure law of Ventorum's Morino solve
    (Katz and Plotkin, 2001). Only the solved half has independent angles
    on a symmetric mesh. Its mirror has the same doublets.
    """

    def __init__(self, solver, cfg, condition, coeffs, directions):
        import torch

        self.device = solver._gpu_device
        self.speed = float(condition.V_inf)
        self.n = len(solver.centroids)
        self.ns = solver._strip_count
        self.incidence = solver.incidence
        self.half = solver.mesh.half
        self.up = torch.as_tensor(cfg.wake.wake_up, device=self.device)
        self.lo = torch.as_tensor(cfg.wake.wake_lo, device=self.device)
        self.mu0 = cfg.unit_mu_t @ self._tensor(coeffs)
        if directions is None:
            directions = np.cos(condition.beta) * np.array([-np.sin(condition.alpha), 0., np.cos(condition.alpha)])
            directions = np.broadcast_to(directions, (self.ns, 3))
        # Unit solutions are ordered by onset component, then by strip.
        components = solver._viscous_components
        units = cfg.viscous_units.reshape(self.n, len(components), self.ns)
        g = -self.speed * (units * self._tensor(directions[:, components].T)).sum(dim=1)
        self.response = g if cfg.viscous_wake is None else torch.cat((g, cfg.viscous_wake[0]), dim=1)
        fields = torch.cat((self.mu0[:, None], self.response), dim=1)
        if self.half:
            fields = fields.repeat(2, 1)
        gradients = torch.sparse.mm(solver.gradient, fields).reshape(len(fields), 3, -1)
        self.grad0 = gradients[:, :, 0].cpu().numpy()
        self.dv = gradients[:, :, 1:]

    def _tensor(self, values):
        """Copy host values to a float64 device tensor."""
        import torch

        return torch.as_tensor(np.ascontiguousarray(values), dtype=torch.float64, device=self.device)

    def prepare(self, velocity0, owners, tangential, edge, weights, area, onset_sq):
        """Prepare surface velocities [m/s] and the strip integration weights [m^2]."""
        import torch

        self.velocity0 = self._tensor(velocity0)
        self.onset_sq = None if onset_sq is None else self._tensor(onset_sq)
        self.weights = self._tensor(weights)
        self.area = self._tensor(area)
        if edge is not None:
            # Apply the same edge reconstruction as _EdgeGradient.apply
            # (Bose, 1994). Only wake columns have a direct jump.
            pair = torch.as_tensor(edge.pair, device=self.device)
            target = torch.as_tensor(edge.target, device=self.device)
            along = (self._tensor(edge.offsets)[..., None] * self.dv[pair]).sum(dim=2)
            defect = along[:, 1] - along[:, 0]
            strip = torch.as_tensor(edge.strip, device=self.device)
            defect[torch.arange(len(strip), device=self.device), self.ns + strip] += 1
            self.dv[target] += self._tensor(edge.weight)[..., None] * defect[:, None, :]
        self.dv.neg_()
        rows = torch.arange(len(owners), device=self.device)
        self.dv[rows, :, torch.as_tensor(owners, device=self.device)] += self._tensor(tangential)
        if edge is not None:
            return self.dv[target[:len(self.up)]].cpu().numpy()
        return None

    def evaluate(self, x):
        """Return velocity [m/s], Cp, strip lift [-] and their required derivatives."""
        import torch

        velocity = self.velocity0 + self.dv @ self._tensor(x)
        speed_sq = (velocity * velocity).sum(dim=1)
        if self.onset_sq is None:
            cp = 1.0 - speed_sq / self.speed**2
        else:
            cp = (self.onset_sq - speed_sq) / self.speed**2
        dcp = -2 * torch.bmm(velocity[:, None, :], self.dv).squeeze(1) / self.speed**2
        columns = torch.cat((cp[:self.n, None], dcp[:self.n]), dim=1)
        strips = torch.sparse.mm(self.incidence, self.weights[:, None] * columns) / self.area[:, None]
        # The host needs the edge rows of the pressure derivative only.
        jumps = dcp[self.up] - dcp[self.lo]
        parts = (velocity, cp, strips, jumps)
        data = torch.cat([part.flatten() for part in parts]).cpu().numpy()
        offsets = np.cumsum([part.numel() for part in parts[:-1]])
        v, pressure, lift, rows = np.split(data, offsets)
        lift = lift.reshape(strips.shape)
        # Keep the derivative buffers out of the returned panel fields.
        return v.reshape(velocity.shape).copy(), pressure.copy(), lift[:, 0].copy(), lift[:, 1:], rows.reshape(jumps.shape)

    def doublets(self, x):
        """Return the doublets [m^2/s] of the solved and full meshes."""
        mu = (self.mu0 + self.response @ self._tensor(x)).cpu().numpy()
        return mu, np.tile(mu, 2) if self.half else mu
