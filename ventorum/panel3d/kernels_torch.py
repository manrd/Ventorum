# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""PyTorch versions of the 3D panel influence kernels for any PyTorch GPU (CUDA or ROCm).

This module is the PyTorch counterpart of :mod:`ventorum.panel3d.kernels_warp`
(NVIDIA Warp). It has the same functions with the same arguments and
results (names with ``_torch`` in place of ``_warp``), and the same
formulas and branches as the numpy reference
:mod:`ventorum.panel3d.kernels`: the planar projection done on the host,
the van Oosterom and Strackee solid angle, the body-side limit in the
on-plane band, the analytic edge sums, and the far-field multipole
expansions about the area centroid beyond ``far_ratio`` panel diameters.

The kernels evaluate a block of target rows against all panels at a time
with vectorised tensor operations; each branch is a selection
(``torch.where``) between the formulas. The block size follows the free
device memory (at most :data:`WORK_BYTES` of work tensors), so the device
holds one block of work tensors and never a full matrix of them. The
source sums ``(B_a + sign * B_b) @ sigma`` are a product of each block
with *sigma* (no atomic additions), so the result does not change from
run to run.

The integrals use the kernel precision, except the triangle solid
angles of the float32 path: they use float64 arithmetic from the float64
targets and the float64 panel frame of the band test, and the kernel
rounds their sum to float32. The band test uses float64
panel coordinates. It uses the machine epsilon of the coarser of the input dtype
and the kernel precision. The float32 band follows the nearest edge
(see :func:`ventorum.panel3d.kernels._local_band_factor`).
Float32 arithmetic is refused outside the
developer path :func:`ventorum.panel3d.kernels.unsafe_float32_kernels`.

References
----------
* J. L. Hess and A. M. O. Smith, "Calculation of potential flow about arbitrary
  bodies", Progress in Aeronautical Sciences 8 (1967) 1-138, Pergamon Press.
* J. Katz and A. Plotkin, "Low-Speed Aerodynamics", 2nd ed., Cambridge University
  Press, 2001, section 10.4 and chapters 11 and 12.
* B. Maskew, "Program VSAERO Theory Document", NASA CR-4023, 1987,
  section 3.2.1.1 (near-field doublet and limiting values).
* J. N. Newman, "Distributions of sources and normal dipoles over a quadrilateral
  panel", Journal of Engineering Mathematics 20 (1986) 113-126.
* A. van Oosterom and J. Strackee, "The solid angle of a plane triangle", IEEE
  Transactions on Biomedical Engineering 30 (1983) 125-126.
"""

from __future__ import annotations

import math

import numpy as np

from ventorum.panel3d.kernels import _BAND32, _PLANE_TOL_FACTOR, _angle_cancellation_ratio

__all__ = [
    "influence_matrices_torch",
    "doublet_pair_matrix_torch",
    "doublet_pair_matvec_torch",
    "source_rhs_torch",
    "source_pair_rhs_torch",
    "pair_system_torch",
]

_INV_4PI = 1.0 / (4.0 * math.pi)

#: Device bytes of one block of rows of the doublet output when the output
#: dtype differs from the kernel precision (as in the Warp kernels).
BLOCK_BYTES = 64 * 2**20

#: Panels of one partial source sum of the Warp kernels [-]. The PyTorch
#: kernels have no partial sums; the value is kept for the memory estimate
#: of :mod:`ventorum.panel3d.gpu`.
RHS_CHUNK = 128

#: Largest device bytes of the work tensors of one block of rows.
WORK_BYTES = 256 * 2**20

#: Fraction of the free device memory that the work tensors can use.
WORK_FRACTION = 0.25

#: Work values of one target-panel pair (an upper estimate of the live
#: temporary tensors of the source and doublet formulas).
PAIR_VALUES = 96


def _require_precision(precision: str) -> None:
    from ventorum.panel3d.kernels import _require_float64

    if precision not in ("float32", "float64"):
        raise ValueError(f"Unknown precision {precision!r}; use 'float32' or 'float64'.")
    if precision == "float32":
        _require_float64("float32 arithmetic of the PyTorch panel kernels")


def _resolve_precision(dtype, collocation, panels) -> str:
    """Return 'float32' or 'float64' for the requested *dtype* (None reads the inputs)."""
    import torch

    if dtype is None:
        target = np.result_type(np.asarray(collocation).dtype, np.asarray(panels).dtype)
        return "float32" if target == np.dtype(np.float32) else "float64"
    if isinstance(dtype, torch.dtype):
        if dtype == torch.float32:
            return "float32"
        if dtype == torch.float64:
            return "float64"
        raise ValueError(f"The PyTorch panel kernels use float32 or float64, not {dtype}.")
    if isinstance(dtype, str):
        key = dtype.strip().lower()
        if key in ("float32", "float64"):
            return key
        raise ValueError(f"The PyTorch panel kernels use float32 or float64, not {dtype!r}.")
    resolved = np.dtype(dtype)
    return "float32" if resolved == np.dtype(np.float32) else "float64"


def _gpu_device(device):
    """Return the torch device of the computation (a CUDA or ROCm device of PyTorch).

    Raises
    ------
    RuntimeError
        If PyTorch finds no GPU.
    ValueError
        If *device* is not a GPU device of PyTorch.
    """
    import torch

    if device is None:
        if not torch.cuda.is_available():
            raise RuntimeError("The PyTorch panel kernels need a GPU, but PyTorch finds none.")
        return torch.device("cuda", torch.cuda.current_device())
    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type != "cuda":
        raise ValueError(f"The PyTorch panel kernels run on a GPU device of PyTorch, not on {dev}.")
    if not torch.cuda.is_available():
        raise RuntimeError("The PyTorch panel kernels need a GPU, but PyTorch finds none.")
    return dev


def _torch_dtype(dtype, default):
    """Return the torch dtype for a torch, numpy or string *dtype* (None gives *default*)."""
    import torch

    if dtype is None:
        return default
    return torch.float32 if _resolve_precision(dtype, None, None) == "float32" else torch.float64


def _block_rows(n_rows: int, n_panels: int, item: int, dev) -> int:
    """Return the target rows of one block (from the free device memory)."""
    import torch

    try:
        free, _ = torch.cuda.mem_get_info(dev)
    except (RuntimeError, AssertionError, ValueError):  # no device information
        free = 4 * WORK_BYTES
    budget = min(WORK_BYTES, WORK_FRACTION * free)
    rows = int(budget // max(1, n_panels * PAIR_VALUES * item))
    return max(1, min(n_rows, rows))


class _Frame:
    """Panel axes, origin and local vertices [m] on the device."""

    def __init__(self, geom, move):
        self.cen = move(geom.centroid)
        self.nor = move(geom.normal)
        self.lax = move(geom.l_axis)
        self.max = move(geom.m_axis)
        self.xl = move(geom.x_loc)
        self.yl = move(geom.y_loc)
        self.el = move(geom.edge_len)


class _Geometry(_Frame):
    """Panel geometry of one panel set on the device, in the kernel precision."""

    def __init__(self, pans: np.ndarray, eps: float, dtype, dev):
        import torch

        from ventorum.panel3d.kernels import _precompute_geometry

        geom = _precompute_geometry(pans, eps)

        def full(x):
            return torch.as_tensor(np.ascontiguousarray(x, dtype=np.float64), device=dev)

        def t(x):
            return full(x).to(dtype)

        super().__init__(geom, t)
        self.fc = t(geom.far_centre)
        self.qxx, self.qxy, self.qyy = t(geom.q_xx), t(geom.q_xy), t(geom.q_yy)
        self.dx = t(geom.dx)
        self.dy = t(geom.dy)
        self.act = torch.as_tensor(np.ascontiguousarray(geom.edge_active) != 0, device=dev)
        self.band_act = self.act
        self.area = t(geom.area)
        self.diam = t(geom.diameter)
        self.plane_floor = None if geom.plane_floor is None else full(geom.plane_floor)
        if self.plane_floor is not None:
            self.tol = full(geom.plane_tol)
            self.band_act = torch.as_tensor(geom.band_active, device=dev)
            self.band = _Frame(geom, full)
            self.tangent_tol = full(geom.tangent_tol)
        else:
            self.tol = t(geom.plane_tol)


def _tri_omega(x, y, z, x0, y0, x1, y1, x2, y2, r0, r1, r2):
    import torch

    area2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
    num = -(area2 * z)
    d01 = (x0 - x) * (x1 - x) + (y0 - y) * (y1 - y) + z * z
    d02 = (x0 - x) * (x2 - x) + (y0 - y) * (y2 - y) + z * z
    d12 = (x1 - x) * (x2 - x) + (y1 - y) * (y2 - y) + z * z
    den = r0 * r1 * r2 + d01 * r2 + d02 * r1 + d12 * r0
    omega = 2.0 * torch.atan2(num, den)
    # Regroup at the common corner of the two obtuse angles when the four
    # terms of den cancel (see ventorum.panel3d.kernels._opposed_angle).
    ratio = _angle_cancellation_ratio(torch.finfo(den.dtype).eps)
    cancel = torch.maximum(torch.abs(num), torch.abs(den)) < ratio * (r0 * r1 * r2)
    p0 = (d01 < 0.0) & (d02 < 0.0) & (d12 >= 0.0)
    p1 = (d01 < 0.0) & (d12 < 0.0) & (d02 >= 0.0)
    p2 = (d02 < 0.0) & (d12 < 0.0) & (d01 >= 0.0)
    use = cancel & (p0 | p1 | p2)

    def pick(v0, v1, v2):
        return torch.where(p0, v0, torch.where(p1, v1, v2))

    dx = (x0 - x, x1 - x, x2 - x)
    dy = (y0 - y, y1 - y, y2 - y)
    ax, bx, cx = pick(*dx), pick(dx[1], dx[2], dx[0]), pick(dx[2], dx[0], dx[1])
    ay, by, cy = pick(*dy), pick(dy[1], dy[2], dy[0]), pick(dy[2], dy[0], dy[1])
    ra, rb, rc = pick(r0, r1, r2), pick(r1, r2, r0), pick(r2, r0, r1)
    inv = 1.0 / torch.where(use, ra, torch.ones_like(ra))
    ux = ax * inv
    uy = ay * inv
    uz = z * inv
    den_u = ((bx + rb * ux) * (cx + rc * ux)
             + (by + rb * uy) * (cy + rc * uy)
             + (z + rb * uz) * (z + rc * uz))
    return torch.where(use, 2.0 * torch.atan2(num * inv, den_u), omega)


def _local(px, py, pz, g: _Frame):
    """Return the local coordinates (x, y, z) (R, M) of the targets in the panel frames."""
    rx = px - g.cen[None, :, 0]
    ry = py - g.cen[None, :, 1]
    rz = pz - g.cen[None, :, 2]
    x = rx * g.lax[None, :, 0] + ry * g.lax[None, :, 1] + rz * g.lax[None, :, 2]
    y = rx * g.max[None, :, 0] + ry * g.max[None, :, 1] + rz * g.max[None, :, 2]
    z = rx * g.nor[None, :, 0] + ry * g.nor[None, :, 1] + rz * g.nor[None, :, 2]
    return x, y, z


def _solid_angle(x, y, z, g: _Geometry, points=None):
    import torch

    tol = g.tol[None, :]
    frame = g
    u, v, h = x, y, z
    if g.plane_floor is not None:
        # Transform the original targets before either point or origin rounds.
        frame = g.band
        u, v, h = _local(points[:, None, 0], points[:, None, 1], points[:, None, 2], frame)
        radius = torch.abs(h) / _BAND32
        above_floor = torch.abs(h) > g.plane_floor[None, :]
        vertex, midpoint = g.tangent_tol[None, :, 0], g.tangent_tol[None, :, 1]
        straight = torch.zeros_like(x, dtype=torch.bool)
    on_plane = torch.abs(h) <= tol
    # Body-side limit in the on-plane band: the in-plane angle of the panel.
    zero_w = torch.zeros_like(u)
    wind = zero_w
    for k in range(4):
        kn = (k + 1) % 4
        ax = frame.xl[None, :, k] - u
        ay = frame.yl[None, :, k] - v
        bx = frame.xl[None, :, kn] - u
        by = frame.yl[None, :, kn] - v
        cr = ax * by - ay * bx
        dt = ax * bx + ay * by
        if g.plane_floor is not None:
            end_sq = torch.minimum(ax * ax + ay * ay, bx * bx + by * by)
            close = (dt <= end_sq) & (torch.abs(cr) < radius * frame.el[None, :, k])
            near = (end_sq < radius * radius) | close
            on_plane = on_plane & ~(above_floor & g.band_act[None, :, k] & near)
            at_a = (torch.abs(ax) <= vertex) & (torch.abs(ay) <= vertex)
            at_b = (torch.abs(bx) <= vertex) & (torch.abs(by) <= vertex)
            mid = (torch.abs(ax + bx) <= 2 * midpoint) & (torch.abs(ay + by) <= 2 * midpoint)
            bound = g.tangent_tol[None, :, 2 + k]
            bound = torch.where(mid, bound * (_PLANE_TOL_FACTOR / 2), bound)
            bound = torch.maximum(bound, vertex * frame.el[None, :, k])
            on_edge = ((torch.abs(cr) <= bound) & (dt <= 0.0)) | at_a | at_b
            straight = straight | (g.band_act[None, :, k] & on_edge & ~(at_a | at_b))
        else:
            ra = torch.sqrt(ax * ax + ay * ay)
            rb = torch.sqrt(bx * bx + by * by)
            on_edge = ((torch.abs(cr) <= tol * g.el[None, :, k]) & (dt <= 0.0)) | (ra <= tol) | (rb <= tol)
        use = g.band_act[None, :, k] & ~on_edge
        wind = wind + torch.where(use, torch.atan2(cr, dt), zero_w)
    if g.plane_floor is not None:
        wind = torch.where(straight, math.pi, wind).to(x.dtype)
    if g.plane_floor is not None and x.dtype == torch.float32:
        # Float32 arithmetic cannot resolve the small residual vectors of the
        # regrouped denominator near a long panel edge. Evaluate the same van
        # Oosterom and Strackee formula in float64 from the original float64
        # targets and the float64 panel frame of the band test. Round the sum
        # of the two triangles to float32.
        om = _quad_omega(u, v, h, frame, g.act).to(x.dtype)
    else:
        om = _quad_omega(x, y, z, g, g.act)
    return torch.where(on_plane, wind, om)


def _quad_omega(x, y, z, frame: _Frame, act):
    """Return the solid angle (R, M) of the two triangles of each panel [sr].

    The arithmetic is the dtype of the local coordinates (x, y, z) [m] and
    of the panel frame.
    """
    import torch

    z2 = z * z
    r = [torch.sqrt((x - frame.xl[None, :, k]) * (x - frame.xl[None, :, k])
                    + (y - frame.yl[None, :, k]) * (y - frame.yl[None, :, k]) + z2) for k in range(4)]
    xl = [frame.xl[None, :, k] for k in range(4)]
    yl = [frame.yl[None, :, k] for k in range(4)]
    om = _tri_omega(x, y, z, xl[0], yl[0], xl[1], yl[1], xl[2], yl[2], r[0], r[1], r[2])
    om4 = _tri_omega(x, y, z, xl[0], yl[0], xl[2], yl[2], xl[3], yl[3], r[0], r[2], r[3])
    return om + torch.where(act[None, :, 2] & act[None, :, 3], om4, torch.zeros_like(om4))


def _edge_sum(x, y, z, g: _Geometry, floor: float):
    """Return the analytic edge sum of the source potential (R, M)."""
    import torch

    zero = torch.zeros_like(x)
    z2 = z * z
    s_tot = zero
    for k in range(4):
        kn = (k + 1) % 4
        dk = g.el[None, :, k]
        dk_safe = torch.clamp(dk, min=floor)
        xa, ya = g.xl[None, :, k], g.yl[None, :, k]
        xb, yb = g.xl[None, :, kn], g.yl[None, :, kn]
        ax = xa - x
        ay = ya - y
        bx = xb - x
        by = yb - y
        ra = torch.sqrt(ax * ax + ay * ay + z2)
        rb = torch.sqrt(bx * bx + by * by + z2)
        dot = ax * bx + ay * by + z2
        rr = ra * rb
        cr = ax * by - ay * bx
        dd = torch.clamp(rr - dot, min=floor)
        # ln((ra + rb + dk) / (ra + rb - dk)) without cancellation.
        s = torch.where(dot >= 0.0, rr + dot, (cr * cr + z2 * dk * dk) / dd)
        pos = s > 0.0
        safe_s = torch.where(pos, s, 1.0 + zero)
        if x.dtype == torch.float32:
            # Hess and Smith (1967), equation 4.4.15. For a short side
            # the two logarithms nearly cancel. Form the excess over 1.
            lk = torch.where(pos, torch.log1p(dk * (ra + rb + dk) / safe_s), zero)
        else:
            lk = torch.where(pos, 2.0 * torch.log(ra + rb + dk) - torch.log(2.0 * safe_s), zero)
        rperp = ((x - xa) * g.dy[None, :, k] - (y - ya) * g.dx[None, :, k]) / dk_safe
        s_tot = s_tot + torch.where(g.act[None, :, k], rperp * lk, zero)
    return s_tot


def _far_frame(px, py, pz, g: _Geometry, floor: float):
    import torch

    rx = px - g.fc[None, :, 0]
    ry = py - g.fc[None, :, 1]
    rz = pz - g.fc[None, :, 2]
    r = torch.clamp(torch.sqrt(rx * rx + ry * ry + rz * rz), min=floor)
    x = rx * g.lax[None, :, 0] + ry * g.lax[None, :, 1] + rz * g.lax[None, :, 2]
    y = rx * g.max[None, :, 0] + ry * g.max[None, :, 1] + rz * g.max[None, :, 2]
    a = g.qxx[None, :] * x * x + 2.0 * g.qxy[None, :] * x * y + g.qyy[None, :] * y * y
    q = (g.qxx + g.qyy)[None, :]
    return rx, ry, rz, r, a, q


def _far_mask(px, py, pz, g: _Geometry, far_ratio: float, use_far: bool):
    import torch

    if not use_far:
        return None
    fx = px - g.fc[None, :, 0]
    fy = py - g.fc[None, :, 1]
    fz = pz - g.fc[None, :, 2]
    return torch.sqrt(fx * fx + fy * fy + fz * fz) > far_ratio * g.diam[None, :]


def _panel_block(P, g: _Geometry, far_ratio: float, use_far: bool, floor: float, want_b: bool, want_c: bool):
    """Return (B, C) (R, M) of the target points P (R, 3) and one panel set (None for an output not wanted)."""
    import torch

    pts = P.to(g.cen.dtype)
    px, py, pz = pts[:, None, 0], pts[:, None, 1], pts[:, None, 2]
    x, y, z = _local(px, py, pz, g)
    om = _solid_angle(x, y, z, g, P)
    far = _far_mask(px, py, pz, g, far_ratio, use_far)
    if far is not None:
        rx, ry, rz, r, a, q = _far_frame(px, py, pz, g, floor)
        inv_r2 = 1.0 / (r * r)
        r3 = r * r * r
    B = C = None
    if want_c:
        C = _INV_4PI * om
        if far is not None:
            zf = rx * g.nor[None, :, 0] + ry * g.nor[None, :, 1] + rz * g.nor[None, :, 2]
            f = (1.5 * q - 7.5 * a * inv_r2) * inv_r2 / r3
            C = torch.where(far, _INV_4PI * zf * (f - g.area[None, :] / r3), C)
    if want_b:
        B = _INV_4PI * (_edge_sum(x, y, z, g, floor) - z * om)
        if far is not None:
            t = (1.5 * a * inv_r2 - 0.5 * q) / r3
            B = torch.where(far, -(_INV_4PI * (g.area[None, :] / r + t)), B)
    return B, C


class _PairSetup:
    """Device, precision and geometry of one pair kernel call."""

    def __init__(self, points, panels_a, panels_b, sigma, device, dtype):
        import torch

        from ventorum.panel3d.kernels import _pair_inputs

        _, pts, pa, pb, sig, flat, _, in_eps = _pair_inputs(points, panels_a, panels_b, sigma)
        self.dev = _gpu_device(device)
        inputs = [points, panels_a] + ([] if panels_b is None else [panels_b])
        if dtype is None:
            target = np.result_type(*[np.asarray(a).dtype for a in inputs])
            self.precision = "float32" if target == np.dtype(np.float32) else "float64"
        else:
            self.precision = _resolve_precision(dtype, None, None)
        _require_precision(self.precision)
        self.torch_dtype = torch.float32 if self.precision == "float32" else torch.float64
        # Include the float64 coordinates of the band test in the block budget.
        self.item = 8
        self.floor = 1e-300 if self.precision == "float64" else 1e-30
        self.n_targets = int(pts.shape[0])
        self.n_panels = int(pa.shape[0])
        self.has_b = pb is not None
        self.sigma = sig
        self.flat = flat
        self.empty = self.n_targets == 0 or self.n_panels == 0
        if self.empty:
            return
        # The on-plane band follows the coarser of the input and the kernel precision.
        np_dtype = np.float32 if self.precision == "float32" else np.float64
        eps = max(in_eps, float(np.finfo(np_dtype).eps))
        self.pts = torch.as_tensor(np.ascontiguousarray(pts, dtype=np.float64), device=self.dev)
        self.geom_a = _Geometry(pa, eps, self.torch_dtype, self.dev)
        self.geom_b = _Geometry(pb, eps, self.torch_dtype, self.dev) if self.has_b else None

    def block(self, r0: int, r1: int, sign: float, far_ratio: float, want_b: bool, want_c: bool):
        """Return (B, C) of the target rows r0..r1: the panel set a plus *sign* times the set b."""
        use_far = not np.isinf(far_ratio)
        P = self.pts[r0:r1]
        B, C = _panel_block(P, self.geom_a, float(far_ratio), use_far, self.floor, want_b, want_c)
        if self.has_b:
            B2, C2 = _panel_block(P, self.geom_b, float(far_ratio), use_far, self.floor, want_b, want_c)
            B = B + sign * B2 if want_b else None
            C = C + sign * C2 if want_c else None
        return B, C

    def rows(self) -> int:
        """Return the target rows of one block of work tensors."""
        return _block_rows(self.n_targets, self.n_panels * (2 if self.has_b else 1), self.item, self.dev)

    def sigma_tensor(self):
        import torch

        return torch.as_tensor(np.ascontiguousarray(self.sigma, dtype=np.float64), device=self.dev).to(
            self.torch_dtype)


def _run(setup: _PairSetup, sign: float, far_ratio: float, out_dtype, block_rows, want_c: bool, want_r: bool):
    """Return (C, R) of one set-up (None for an output not wanted), one block of rows at a time."""
    import torch

    n_p, n_m = setup.n_targets, setup.n_panels
    out_t = _torch_dtype(out_dtype, setup.torch_dtype)
    n_k = 0 if setup.sigma is None else int(setup.sigma.shape[1])
    C = torch.empty((n_p, n_m), dtype=out_t, device=setup.dev) if want_c else None
    R = torch.zeros((n_p, n_k), dtype=setup.torch_dtype, device=setup.dev) if want_r else None
    if setup.empty:
        return C, R
    rows = setup.rows()
    if want_c and out_t != setup.torch_dtype and block_rows is not None:
        rows = max(1, min(rows, int(block_rows)))
    sig = setup.sigma_tensor() if want_r else None
    with torch.no_grad():
        for r0 in range(0, n_p, rows):
            r1 = min(r0 + rows, n_p)
            B, Cb = setup.block(r0, r1, float(sign), far_ratio, want_r, want_c)
            if want_c:
                C[r0:r1] = Cb.to(out_t)
            if want_r:
                R[r0:r1] = B @ sig
    return C, R


def influence_matrices_torch(collocation, panels, far_ratio: float = 5.0, device=None, dtype=None):
    """Compute aerodynamic influence matrices B and C on a PyTorch GPU.

    Same results as :func:`ventorum.panel3d.kernels.influence_matrices`
    and :func:`ventorum.panel3d.kernels_warp.influence_matrices_warp`.

    Parameters
    ----------
    collocation : array_like
        Collocation point coordinates with shape (P, 3) in m.
    panels : array_like
        Panel corner coordinates with shape (M, 4, 3) in m.
    far_ratio : float, default=5.0
        Distance-to-diameter ratio of the far-field transition.
    device : optional
        GPU device of PyTorch (for example ``"cuda:0"``). None selects the
        current device.
    dtype : optional
        Arithmetic of the kernels: ``"float32"`` or ``"float64"`` (also as
        torch or numpy dtypes). None reads the inputs.

    Returns
    -------
    tuple of torch.Tensor
        (B, C) on the device, each with shape (P, M): the source and the
        doublet potentials [-].
    """
    import torch

    from ventorum.panel3d.kernels import _input_eps

    dev = _gpu_device(device)
    precision = _resolve_precision(dtype, collocation, panels)
    _require_precision(precision)
    tdt = torch.float32 if precision == "float32" else torch.float64
    np_dtype = np.float32 if precision == "float32" else np.float64
    pts = np.ascontiguousarray(np.asarray(collocation, dtype=np.float64))
    pans = np.ascontiguousarray(np.asarray(panels, dtype=np.float64))
    n_t, n_m = pts.shape[0], pans.shape[0]
    B = torch.empty((n_t, n_m), dtype=tdt, device=dev)
    C = torch.empty((n_t, n_m), dtype=tdt, device=dev)
    if n_t == 0 or n_m == 0:
        return B, C
    eps = max(_input_eps(collocation, panels), float(np.finfo(np_dtype).eps))
    g = _Geometry(pans, eps, tdt, dev)
    P = torch.as_tensor(pts, device=dev)
    floor = 1e-300 if precision == "float64" else 1e-30
    use_far = not np.isinf(far_ratio)
    rows = _block_rows(n_t, n_m, 8, dev)
    with torch.no_grad():
        for r0 in range(0, n_t, rows):
            r1 = min(r0 + rows, n_t)
            B[r0:r1], C[r0:r1] = _panel_block(P[r0:r1], g, float(far_ratio), use_far, floor, True, True)
    return B, C


def doublet_pair_matrix_torch(points, panels_a, panels_b, sign: float = 1.0, far_ratio: float = 5.0,
                              device=None, dtype=None, out_dtype=None, block_rows: int | None = None):
    """Compute ``C(points, panels_a) + sign * C(points, panels_b)`` on a PyTorch GPU.

    The arguments and the result are those of
    :func:`ventorum.panel3d.kernels_warp.doublet_pair_matrix_warp`.

    Returns
    -------
    torch.Tensor
        Doublet potential sum [-] on the device with shape (P, M).
    """
    setup = _PairSetup(points, panels_a, panels_b, None, device, dtype)
    return _run(setup, sign, far_ratio, out_dtype, block_rows, True, False)[0]


def doublet_pair_matvec_torch(points, panels_a, panels_b, sign: float, x, far_ratio: float = 5.0,
                              device=None, block_rows: int | None = None):
    """Compute ``(C(points, panels_a) + sign * C(points, panels_b)) @ x`` in float64 on a PyTorch GPU.

    The arguments and the result are those of
    :func:`ventorum.panel3d.kernels_warp.doublet_pair_matvec_warp`: each
    float64 block of rows is multiplied by *x* and released, so the full
    matrix is never stored.

    Returns
    -------
    torch.Tensor
        Product with shape (P, K) in float64 on the device, in m^2/s.
    """
    import torch

    setup = _PairSetup(points, panels_a, panels_b, None, device, "float64")
    x64 = torch.as_tensor(x, device=setup.dev).to(torch.float64)
    squeeze = x64.ndim == 1
    if squeeze:
        x64 = x64.reshape(-1, 1)
    n_p, n_m = setup.n_targets, setup.n_panels
    if x64.shape[0] != n_m:
        raise ValueError(f"x has {x64.shape[0]} rows; the panel set has {n_m} panels.")
    out = torch.zeros((n_p, x64.shape[1]), dtype=torch.float64, device=setup.dev)
    if setup.empty:
        return out.reshape(-1) if squeeze else out
    rows = setup.rows()
    if block_rows is not None:
        rows = max(1, min(rows, int(block_rows)))
    with torch.no_grad():
        for r0 in range(0, n_p, rows):
            r1 = min(r0 + rows, n_p)
            out[r0:r1] = setup.block(r0, r1, float(sign), far_ratio, False, True)[1] @ x64
    return out.reshape(-1) if squeeze else out


def source_pair_rhs_torch(points, panels_a, panels_b, sign: float, sigma, far_ratio: float = 5.0,
                          device=None, dtype=None):
    """Compute ``(B(points, panels_a) + sign * B(points, panels_b)) @ sigma`` on a PyTorch GPU.

    The arguments and the result are those of
    :func:`ventorum.panel3d.kernels_warp.source_pair_rhs_warp`. The
    source matrix is never stored.

    Returns
    -------
    torch.Tensor
        Source potentials on the device with shape (P, K), or (P,) for a
        one-dimensional *sigma*, in m^2/s.
    """
    setup = _PairSetup(points, panels_a, panels_b, sigma, device, dtype)
    R = _run(setup, sign, far_ratio, None, None, False, True)[1]
    return R.reshape(-1) if setup.flat else R


def source_rhs_torch(points, panels, sigma, far_ratio: float = 5.0, device=None, dtype=None):
    """Compute ``B(points, panels) @ sigma`` on a PyTorch GPU (see :func:`source_pair_rhs_torch`).

    Returns
    -------
    torch.Tensor
        Source potentials on the device with shape (P, K), or (P,), in m^2/s.
    """
    return source_pair_rhs_torch(points, panels, None, 1.0, sigma, far_ratio=far_ratio, device=device,
                                 dtype=dtype)


def pair_system_torch(points, panels_a, panels_b, sign: float, sigma, far_ratio: float = 5.0, device=None,
                      dtype=None, out_dtype=None, block_rows: int | None = None):
    """Compute the doublet pair matrix and the source pair right-hand sides on a PyTorch GPU.

    The arguments and the result are those of
    :func:`ventorum.panel3d.kernels_warp.pair_system_warp`. The doublet and
    the source potentials of a block share the local coordinates and the
    solid angle.

    Returns
    -------
    tuple of torch.Tensor
        (C, R) on the device: C with shape (P, M) [-] and R with shape
        (P, K) in m^2/s.
    """
    setup = _PairSetup(points, panels_a, panels_b, sigma, device, dtype)
    C, R = _run(setup, sign, far_ratio, out_dtype, block_rows, True, True)
    return C, (R.reshape(-1) if setup.flat else R)
