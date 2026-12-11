"""CUDA reuse of displaced-tail scalar integrals in complex128.

The contour rule and Biot-Savart formulas follow ``ventorum.unsteady.tail``
and its CUDA reference in ``ventorum.gpu.ring_kernels``. The source is
Katz and Plotkin, Low-Speed Aerodynamics, 2001, chapters 10 and 13.
"""

import math

import torch

from ventorum.gpu import engine
from ventorum.gpu import ring_kernels as RK


class _DisplacedTailPlanGPU:
    """Cache one frequency and geometry; keep motion vectors independent.

    Inputs use the units of ``displaced_steady_tail_velocity_gpu``. Aft
    points retain that reference path, including its graded core rule.
    The GPU memory manager can release every cached tensor.
    """

    def __init__(self, P, p_left, p_right, wake_dir, kappa, wake_length, rc, *, ground=None):
        self.args = (P, p_left, p_right, wake_dir)
        self.kappa, self.wake_length, self.rc, self.ground = kappa, wake_length, rc, ground
        self.tensors = {}
        self.nbytes = 0
        self.fallback = kappa == 0.0
        self.valid = True
        RK.register_device_holder(self)
        if self.fallback:
            return
        points, left, right = (RK._as_cuda_f64(value) for value in (P, p_left, p_right))
        self.n_strips = len(left)
        if isinstance(wake_dir, torch.Tensor):
            wd = wake_dir.to(device=engine._dev(), dtype=torch.float64)
            if wd.ndim == 1:
                wd = wd[None].expand(self.n_strips, 3).contiguous()
        else:
            wd = engine._f64(RK._broadcast_wake_dir(wake_dir, self.n_strips))
        wd = wd / torch.linalg.vector_norm(wd, dim=1, keepdim=True)
        keys = torch.cat([torch.cat([right, left]), wd.repeat(2, 1)], dim=1)
        unique, inverse = torch.unique(keys, dim=0, return_inverse=True)
        self.tensors["inverse"] = inverse
        self.tensors["d"] = unique[:, 3:]
        targets = [points]
        if ground is not None:
            _, normal, offset = RK._ground_params(ground, None)
            normal = torch.tensor([normal[0], normal[1], normal[2]], device=engine._dev(), dtype=torch.float64)
            self.tensors["normal"] = normal
            targets.append(points - (2.0 * (points @ normal - offset))[:, None] * normal[None])
        self.n_sides = len(targets)
        quad = RK._get_tail_quad()
        for side, target in enumerate(targets):
            r = target[:, None] - unique[None, :, :3]
            d = self.tensors["d"][None].expand_as(r)
            a = -torch.sum(r * d, dim=-1)
            if not bool((a > 0.0).all().item()):
                self.fallback = True
                self.tensors.clear()
                return
            dx = torch.linalg.cross(d, r, dim=-1)
            rho2 = torch.sum(dx * dx, dim=-1)
            norm = torch.sqrt(a * a + rho2)
            integrals = torch.empty((*a.shape, 4), device=engine._dev(), dtype=torch.complex128)
            step = max(1, RK._TAIL_CHUNK_BYTES // max(1, len(unique) * 64 * 16))
            for i0 in range(0, len(target), step):
                slc = slice(i0, i0 + step)
                scale = torch.clamp(norm[slc], max=2.0 / kappa)
                uv = scale[..., None] * quad["tan2_64"]
                xi = torch.complex(uv, -uv)
                du_w = scale[..., None] * quad["dtan2_w_64"]
                decay = torch.exp(-torch.clamp(kappa * uv, max=700.0))
                ang = -kappa * uv
                wt = (1.0 - 1.0j) * du_w * decay * torch.complex(torch.cos(ang), torch.sin(ang))
                s = xi + a[slc, :, None]
                r2 = s * s + rho2[slc, :, None]
                inv_r3 = 1.0 / (torch.sqrt(r2) * r2)
                inv_r5 = inv_r3 / r2
                integrals[slc] = torch.stack([
                    torch.sum(wt * inv_r3, dim=-1), torch.sum((wt * xi) * inv_r3, dim=-1),
                    torch.sum(wt * inv_r5, dim=-1), torch.sum((wt * xi) * inv_r5, dim=-1),
                ], dim=-1)
            self.tensors.update({f"{side}_{key}": value for key, value in
                                 (("r", r), ("a", a), ("dx", dx), ("norm", norm), ("j", integrals))})
        self.nbytes = self.device_bytes()

    def device_bytes(self):
        """Return the cached CUDA storage [B]."""
        from ventorum.gpu import memory

        return memory._tensor_bytes(self.tensors, set())

    def release_gpu(self):
        """Release cached CUDA arrays and mark the plan invalid."""
        size = self.device_bytes()
        self.tensors.clear()
        self.args = ()
        self.valid = False
        return size

    def velocity(self, u_left, u_right):
        """Combine cached integrals with displacements [m or m/rad] on CUDA."""
        if not self.valid:
            raise RuntimeError("The displaced-tail GPU plan was released. Build a new plan.")
        if self.fallback:
            return RK.displaced_steady_tail_velocity_gpu(
                *self.args, u_left, u_right, self.kappa, self.wake_length, self.rc,
                ground=self.ground, out_tensor=True,
            )
        n = self.n_strips
        ul, ur = RK._as_cuda_disp(u_left, n, "u_left"), RK._as_cuda_disp(u_right, n, "u_right")
        st = self.tensors
        result = None
        for side in range(self.n_sides):
            out = torch.zeros((len(st[f"{side}_r"]), n, 3), device=engine._dev(), dtype=torch.complex128)
            for sign, ids, u in ((1.0, st["inverse"][:n], ur), (-1.0, st["inverse"][n:], ul)):
                r, a, dxr, norm, j = (st[f"{side}_{name}"][:, ids] for name in ("r", "a", "dx", "norm", "j"))
                d = st["d"][None, ids].expand_as(r)
                u = u[None].expand_as(r)
                dxu = torch.linalg.cross(d, u, dim=-1)
                uxr = torch.linalg.cross(u, r, dim=-1)
                rdu, ddu = torch.sum(r * u, dim=-1), torch.sum(d * u, dim=-1)
                D = norm * (norm + a)
                dD = -(2.0 + a / norm) * rdu + norm * ddu
                static = RK._INV_4PI * (-dxu / D[..., None] - dxr * (dD / (D * D))[..., None])
                j30, j31, j50, j51 = j.unbind(dim=-1)
                kap = self.kappa
                osc = RK._INV_4PI * (
                    ((-1j * kap) * uxr - dxu) * j30[..., None]
                    + (1j * kap) * (-dxu) * j31[..., None]
                    + 3.0 * dxr * (rdu * j50 - ddu * j51)[..., None]
                )
                phi = complex(math.cos(-kap * self.wake_length), math.sin(-kap * self.wake_length))
                out = out + sign * (phi * osc - static)
            if side:
                normal = st["normal"].to(torch.complex128)
                out = out - 2.0 * torch.sum(out * normal[None, None], dim=-1, keepdim=True) * normal[None, None]
            result = out if result is None else result + out
        return result
