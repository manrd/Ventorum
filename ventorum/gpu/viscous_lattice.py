"""Device response of the viscous vortex lattice and linear lifting line.

Use the raw influence kernels of :mod:`ventorum.gpu.engine`. The section
polar supplies the lift law, so there is no steady section slope correction.
Solve all the forcing columns with the same LU. For a float32 LU, use
iterative refinement with float64 residuals and updates (J. H. Wilkinson,
1963, Rounding Errors in Algebraic Processes, and N. J. Higham, 2002,
Accuracy and Stability of Numerical Algorithms, chapter 12).
"""

from __future__ import annotations

import numpy as np
import torch

from ventorum.aero.loads import (
    compute_loads,
    loads_result,
    stretched_wake_direction,
    strip_onset_speed,
    trefftz_lateral_batch,
)
from ventorum.aero.polar_table import _SourcePolar
from ventorum.core.datatypes import LinearAirfoil, TabulatedAirfoil
from ventorum.gpu import engine, linalg
from ventorum.gpu.memory import DeviceMemoryShort
from ventorum.panel3d import gpu as panel_gpu
from ventorum.solvers.core import _vlm_rhs


def _check_memory(lattice, model, n, precision, two_variable):
    """Check the dense storage [B] before the first allocation.

    Raises
    ------
    ventorum.gpu.memory.DeviceMemoryShort
        If the dense systems do not fit in the free device memory. The
        caller falls back to the CPU with one warning.
    """
    item = 4 if precision == "float32" else 8
    columns = 1 + (n // lattice.n_chord) * (2 if two_variable else 1)
    # Fixed and case influences. The lifting line keeps three velocity
    # components as well as the normal component. Include the float64
    # residual matrix, LU, its input, the forcing, solution and updates.
    influences = 8 if model == "llt" else 4
    need = n * n * ((influences + 2) * item + 8) + n * columns * (4 * 8 + 2 * item)
    if model == "vlm":
        sets = 3 if lattice.a_kink is None else 5
        fixed = sets * 3 * n * n * 8
        if fixed <= engine.FIXED_POINTS_BYTES:
            need += fixed
    free = panel_gpu.free_device_bytes(engine.DEVICE)
    if need > free:
        raise DeviceMemoryShort(
            f"The viscous lattice ({model}) with {int(n)} unknowns",
            need, free, engine.DEVICE,
            hint="Use a smaller case or a GPU with more memory.",
        )


def prepare(lattice, model, condition, ground, wd, ref_point, umap, precision, two_variable):
    """Prepare one response or return None for an unsupported unknown map.

    The wake direction *wd* is a unit vector. The moment reference point
    *ref_point* [m] is also the centre of the body rates [rad/s].
    """
    _check_memory(lattice, model, umap.n, precision, two_variable)
    transform = None
    if condition.mach is not None and condition.mach > 0.0:
        transform = engine.MachTransform(condition.mach, condition.alpha, condition.beta, ref_point)
    dl = engine.device_lattice(lattice, precision, mach_transform=transform)
    md = dl.unknown_map(lattice, umap)
    if md is None:
        return None
    return _Response(lattice, model, condition, ground, wd, ref_point, umap, dl, md)


class _Response:
    """Keep the influence and circulation data for all branches of one condition."""

    def __init__(self, lattice, model, condition, ground, wd, ref_point, umap, dl, md):
        self.lattice = lattice
        self.vlm = model == "vlm"
        self.condition = condition
        self.ground = ground
        self.wd = wd
        self.ref_point = ref_point
        self.umap = umap
        self.dl = dl
        self.md = md
        self.refinement_residual = None
        self.loads_reason = None
        self.data = engine.batch_data([condition], [wd], [ground])
        self.omega = self.data["omega"] if self.data["has_rates"] else None
        wake = self.data["WD"]
        if dl.mach_transform is not None:
            wake = engine._f64([stretched_wake_direction(condition, wd)])
        self.cases = engine.CaseData(dl, wake, [ground], GK=self.data["GK"], GO=self.data["GO"])

    def solve(self, B, fact):
        """Return base circulation [m^2/s], responses [m^2/(s rad)] and the new LU flag."""
        dl, md = self.dl, self.md
        if self.vlm:
            # Keep the control points. Omit the inviscid slope correction.
            mt = engine._vlm_influence(dl, md, self.cases, 0, 1, self.lattice)
            matrix = engine._system64(mt, None)[0]
            rhs0 = engine._f64(_vlm_rhs(self.lattice, self.umap, self.condition, self.ref_point))
        else:
            self.velocity, mt = engine.llt_tensors(dl, md, self.cases, 0, 1)
            diag, rhs, _ = engine.llt_terms(dl, md, self.data["D"], self.data["V"], self.omega, self.ref_point)
            matrix = engine._system64(mt, diag)[0]
            rhs0 = rhs[0]
        factorized = fact.device_matrix is None or not torch.equal(fact.device_matrix, matrix)
        if factorized:
            fact.device_lu = linalg.lu_factor(matrix.to(dl.T))
            fact.device_matrix = matrix
            fact.count += 1
        forcing = torch.cat((rhs0[:, None], engine._f64(B)), dim=1)
        response = linalg.lu_solve(*fact.device_lu, forcing.to(dl.T)).double()
        if dl.T == torch.float32:
            for _ in range(2):
                defect = forcing - matrix @ response
                response += linalg.lu_solve(*fact.device_lu, defect.float()).double()
            scale = torch.linalg.vector_norm(forcing, dim=0).clamp_min(1e-300)
            error = torch.linalg.vector_norm(forcing - matrix @ response, dim=0)
            self.refinement_residual = float((error / scale).max())
        self.response = response
        host = response.cpu().numpy()
        return host[:, 0], host[:, 1:], factorized

    def loads(self, lattice, delta, alpha_eff, S_ref, b_ref, c_ref):
        """Return the loads and the independent circulation [m^2/s] of one branch.

        The corrections and polar angles are in rad. The reference area
        is in m^2. The span and reference chord are in m.
        """
        dl, md = self.dl, self.md
        gamma = (self.response[:, 0] + self.response[:, 1:] @ engine._f64(delta))[None, :]
        # A subclass can supply its own Cd or Cm law. The device tables
        # describe only the built-in laws.
        if not all(type(p) in (LinearAirfoil, TabulatedAirfoil, _SourcePolar) for p in lattice.airfoils):
            self.loads_reason = "The CPU evaluates the custom section load law."
            host = gamma[0].cpu().numpy()
            return compute_loads(
                lattice, host[self.umap.panel_column], self.condition, S_ref, b_ref, c_ref,
                ground=self.ground, ref_point=self.ref_point, alpha_eff_strip=alpha_eff, wake_dir=self.wd,
            ), host
        data = self.data
        # Keep the device geometry on the original cached lattice. The
        # load lattice has the final polars and goes into the host result.
        physical = engine.device_lattice(self.lattice, dl.precision) if dl.mach_transform is not None else dl
        q_drag = None
        if self.vlm:
            panels = gamma[:, md["panel_column"]]
            # Before the load velocities, so that the device memory is not at its peak.
            q_drag = engine.drag_pressure(physical, lattice, panels, data["V"], data["D"], data["rho"], data["WD"],
                                          [self.ground], data["GK"], data["GO"], self.omega, self.ref_point, None,
                                          md["symmetric"])
            points = engine.vlm_load_velocities(dl, lattice, self.cases, panels, md["symmetric"])
        else:
            velocity = gamma.new_empty((1, md["n"], 3))
            engine.launch(dl.k.contract, (1, md["n"]), [
                engine.view(self.velocity, dl.k.vec), engine.view(gamma, engine.wp.float64),
                engine.view(velocity, engine.wp.vec3d),
            ])
            panels, induced = engine.to_panels(lattice, md, gamma, velocity)
            points = [induced]
        arrays = engine.loads(
            physical, lattice, panels, points, data["D"], data["V"], data["rho"], data["alpha"],
            data["WD"], [self.ground], S_ref, b_ref, c_ref, self.ref_point, engine._f64(alpha_eff[None, :]),
            use_leg=self.vlm, extra={"gamma": gamma}, symmetric=md["symmetric"],
            GK=data["GK"], GO=data["GO"], omega=self.omega,
            pg_beta=dl.mach_transform.beta if dl.mach_transform is not None else 1.0, q_drag=q_drag,
        )
        return self._result(lattice, arrays, S_ref, b_ref), arrays["gamma"][0]

    def _result(self, lattice, arrays, S_ref, b_ref):
        """Use the same strip and far-field conventions as the inviscid GPU pipeline."""
        condition = self.condition
        span = arrays["span"][0]
        cy, cn = trefftz_lateral_batch(
            lattice, span[0:1], arrays["w_n"], np.asarray([self.wd]), [condition],
            [self.ground], S_ref, b_ref, self.ref_point,
        )
        speed = condition.V_inf if self.omega is None else strip_onset_speed(lattice, condition, self.ref_point)
        t = arrays["totals"][0].tolist()
        out = loads_result(
            lattice, CL=t[0], CDi=t[1], CDp=t[2] if t[10] else None, CD_total=t[3] if t[10] else None,
            e=t[4], Cl=t[5], Cm=t[6], Cn=t[7], CY=t[8], CDi_nearfield=t[9], AR=t[11],
            strip_gamma=span[0], Cl_strip=span[1], Cl_freestream=2.0 * span[0] / (condition.V_inf * lattice.chord),
            Cd_i=span[2], Cd_profile=span[3] if t[10] else None, alpha_eff=span[4], alpha_i=span[5],
            local_lift_factor=condition.rho * speed, Cm_section=span[7], strip_force=arrays["strip_force"][0],
            trefftz_normalwash=arrays["w_n"][0], force_total=arrays["F_total"][0], moment_total=arrays["M"][0],
            CY_farfield=float(cy[0]), Cn_trefftz=float(cn[0]),
        )
        for name in ("circulation_force", "mixed_edge_force"):
            if name in arrays:
                out.extras[name] = arrays[name][0].copy()
        return out
