# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Warp (CUDA) versions of the 3D panel influence kernels of :mod:`ventorum.panel3d.kernels`.

The kernels compute the same matrices as the numpy reference: the source
potentials ``B`` and the doublet potentials ``C``, with the same formulas
and the same branches (planar projection done on the host, the van
Oosterom and Strackee solid angle, the body-side limit in the on-plane
band, the analytic edge sums, and the far-field multipole expansions about
the area centroid (area and second moments of area, computed on the host)
beyond ``far_ratio`` panel diameters).

The on-plane band (the body-side limit of the doublet potential) uses a
tolerance relative to the panel size and the coordinate magnitude, with the
machine epsilon of the coarser of the input dtype and the kernel precision.
The band test uses float64 panel coordinates. The float32 band follows
the nearest edge and keeps a round-off floor
for the self term (see :func:`ventorum.panel3d.kernels._local_band_factor`).

In the float32 developer path the triangle solid angles use float64
arithmetic. They take the original float64 target coordinates and the
float64 panel frame stored for the band test. This removes the near-edge
cancellation of the float32 residual vectors, which is amplified as the
height falls. The kernel uses the float64 cancellation test, the same
regrouped form and the same sign branches. It stores the result rounded to
float32. The source edge sums and the far-field formulas stay in the kernel
precision.

The pair kernels evaluate a panel and its mirror (or image) for the same
target: :func:`doublet_pair_matrix_warp` returns ``C_a + sign * C_b`` and
:func:`source_pair_rhs_warp` returns ``(B_a + sign * B_b) @ sigma``
without the source matrix. The source sums use a fixed chunk of panels
per thread and a plain reduction over the chunks (no atomic additions),
so the result does not change from run to run.

Thread map: one thread computes one (target, panel) pair, so the launch
has ``(P, M)`` threads. Each precision (float32, float64) builds its own
kernels once per process. Warp and PyTorch are imported lazily inside the
functions, so importing this module never loads them. The outputs are
PyTorch tensors on the CUDA device (``wp.to_torch``).

Device geometry reuse: a solve calls the pair kernels many times with the
same panel sets (the body, its mirror, the ground images, the wakes) and
the same targets. The pair kernels keep the device arrays of the host
precompute of each panel set and of each point set, and use them again in
the next call with the same array. A kept entry serves a call only when
the array is the same object, it has the same bits as when the entry was
made (an array edited in place gets new device arrays), and the epsilon,
the kernel precision, the device and the geometry functions and constants
of :mod:`ventorum.panel3d.kernels` are the same. An entry goes when its
array goes. At most :data:`GEOMETRY_CACHE_ENTRIES` entries and
:data:`GEOMETRY_CACHE_BYTES` bytes of device memory are kept. The kept
arrays are the arrays that each call made before, so the results do not
change.

Float64 matrix reuse: the float32 solve assembles the doublet pair matrix
in float64 blocks of rows and rounds each block to float32. The float64
residuals of the solve (:func:`doublet_pair_matvec_warp`) need the same
float64 blocks again. Inside a matrix scope (:func:`_matrix_scope`, which
the solver opens for each solve call and empties at its end) the assembly
keeps a copy of its float64 blocks in the store of the scope when they
fit: at most :data:`MATRIX_CACHE_BYTES` in the store, at most
:data:`MATRIX_CACHE_FRACTION` of the usable device memory for one matrix,
and at most the budget of the store (the solver sets it to the device
memory that is free beyond its memory estimate). The product then uses
them, block by block in the same order, instead of a second kernel pass.
A kept matrix serves only the same target and panel arrays with the same
device geometry (see above), the same sign, far-field ratio, kernel and
block rows. It goes when one of its arrays goes. Outside a scope nothing
is kept. At the end of the call the solver also drops the device geometry
that the call used, so the solver holds none of these arrays after the
call. :func:`release_kept_matrices` empties the store of the scope; the
memory checks of :mod:`ventorum.panel3d.gpu` call it before they refuse a
solve.

References
----------
* J. L. Hess and A. M. O. Smith, "Calculation of non-lifting potential flow
  about arbitrary three-dimensional bodies", Journal of Ship Research 8 (1964)
  22-44.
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

import contextlib
import contextvars
import functools
import math
import threading
import weakref
from collections import OrderedDict

import numpy as np

from ventorum.panel3d.kernels import MAX_RHS_COLUMNS, _BAND32, _PLANE_TOL_FACTOR, _angle_cancellation_ratio

__all__ = [
    "influence_matrices_warp",
    "doublet_pair_matrix_warp",
    "source_rhs_warp",
    "source_pair_rhs_warp",
    "pair_system_warp",
]

_INV_4PI = 1.0 / (4.0 * math.pi)


#: Device bytes of one block of rows of the doublet pair kernel when the
#: output dtype differs from the kernel precision.
BLOCK_BYTES = 64 * 2**20

#: Panels summed by one GPU thread of the source pair kernel [-].
RHS_CHUNK = 128

#: Largest number of panel sets and point sets whose device arrays the
#: pair kernels keep between calls [-]. Zero turns the reuse off.
GEOMETRY_CACHE_ENTRIES = 64

#: Largest device memory of the kept arrays [bytes] (256 MiB).
GEOMETRY_CACHE_BYTES = 256 * 2**20

#: Largest device memory of the kept float64 doublet pair matrices of one
#: store [bytes] (512 MiB, a matrix of about 8190 panels). Larger systems are close to the
#: device memory limit, where the GPU LU itself can need much more memory
#: than its matrices. Zero turns the reuse off.
MATRIX_CACHE_BYTES = 512 * 2**20

#: Largest share of the usable device memory that one kept float64 matrix
#: can take when it is kept [-].
MATRIX_CACHE_FRACTION = 0.25

_lock = threading.Lock()
_built: dict[str, object] = {}
_initialised = False


def _kernels(precision: str):
    """Build and cache the Warp kernels of one precision.

    Float32 arithmetic is refused outside the developer path
    :func:`ventorum.panel3d.kernels.unsafe_float32_kernels`.
    """
    import warp as wp

    from ventorum.panel3d.kernels import _require_float64

    if precision == "float32":
        _require_float64("float32 arithmetic of the Warp panel kernels")

    global _initialised
    with _lock:
        found = _built.get(precision)
        if found is not None:
            return found
        if precision not in ("float32", "float64"):
            raise ValueError(f"Unknown precision {precision!r}; use 'float32' or 'float64'.")
        if not _initialised:
            wp.init()
            _initialised = True
        T = wp.float64 if precision == "float64" else wp.float32
        single = precision == "float32"
        floor = 1e-300 if precision == "float64" else 1e-30
        # Cancellation threshold of the triangle solid angle in this precision.
        cancellation = _angle_cancellation_ratio(np.finfo(precision).eps)
        cancellation64 = _angle_cancellation_ratio(np.finfo(np.float64).eps)
        module = f"ventorum_panel3d_{precision}"
        wp.set_module_options({"enable_backward": False}, wp.get_module(module))

        @wp.func(module=module)
        def opposed_angle(
            num: T, z: T, ax: T, ay: T, bx: T, by: T, cx: T, cy: T, ra: T, rb: T, rc: T,
        ):
            # Divide both arguments of van Oosterom and Strackee by ra.
            # For u = a / ra the denominator is (b + rb u) dot (c + rc u).
            # Add opposite vectors before the dot product. Off the corners ra > 0.
            inv = T(1.0) / ra
            ux = ax * inv
            uy = ay * inv
            uz = z * inv
            den = ((bx + rb * ux) * (cx + rc * ux)
                   + (by + rb * uy) * (cy + rc * uy)
                   + (z + rb * uz) * (z + rc * uz))
            return T(2.0) * wp.atan2(num * inv, den)

        @wp.func(module=module)
        def tri_omega(
            x: T,
            y: T,
            z: T,
            x0: T,
            y0: T,
            x1: T,
            y1: T,
            x2: T,
            y2: T,
            r0: T,
            r1: T,
            r2: T,
        ):
            area2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
            num = T(0.0) - area2 * z
            d01 = (x0 - x) * (x1 - x) + (y0 - y) * (y1 - y) + z * z
            d02 = (x0 - x) * (x2 - x) + (y0 - y) * (y2 - y) + z * z
            d12 = (x1 - x) * (x2 - x) + (y1 - y) * (y2 - y) + z * z
            den = r0 * r1 * r2 + d01 * r2 + d02 * r1 + d12 * r0
            # Keep the product in den available for fused multiply-add.
            if wp.max(wp.abs(num), wp.abs(den)) < T(cancellation) * r0 * r1 * r2:
                # Use the common corner of the two obtuse angles. On a
                # thin panel both vector sums are then small.
                if d01 < T(0.0) and d02 < T(0.0) and d12 >= T(0.0):
                    return opposed_angle(num, z, x0 - x, y0 - y, x1 - x, y1 - y, x2 - x, y2 - y, r0, r1, r2)
                if d01 < T(0.0) and d12 < T(0.0) and d02 >= T(0.0):
                    return opposed_angle(num, z, x1 - x, y1 - y, x2 - x, y2 - y, x0 - x, y0 - y, r1, r2, r0)
                if d02 < T(0.0) and d12 < T(0.0) and d01 >= T(0.0):
                    return opposed_angle(num, z, x2 - x, y2 - y, x0 - x, y0 - y, x1 - x, y1 - y, r2, r0, r1)
            return T(2.0) * wp.atan2(num, den)

        @wp.func(module=module)
        def opposed_angle64(
            num: wp.float64, z: wp.float64, ax: wp.float64, ay: wp.float64,
            bx: wp.float64, by: wp.float64, cx: wp.float64, cy: wp.float64,
            ra: wp.float64, rb: wp.float64, rc: wp.float64,
        ):
            # Float64 regrouped denominator: see opposed_angle.
            inv = wp.float64(1.0) / ra
            ux = ax * inv
            uy = ay * inv
            uz = z * inv
            den = ((bx + rb * ux) * (cx + rc * ux)
                   + (by + rb * uy) * (cy + rc * uy)
                   + (z + rb * uz) * (z + rc * uz))
            return wp.float64(2.0) * wp.atan2(num * inv, den)

        @wp.func(module=module)
        def tri_omega64(
            x: wp.float64, y: wp.float64, z: wp.float64,
            x0: wp.float64, y0: wp.float64, x1: wp.float64, y1: wp.float64,
            x2: wp.float64, y2: wp.float64,
            r0: wp.float64, r1: wp.float64, r2: wp.float64,
        ):
            # Float64 van Oosterom and Strackee triangle solid angle.
            area2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
            num = wp.float64(0.0) - area2 * z
            d01 = (x0 - x) * (x1 - x) + (y0 - y) * (y1 - y) + z * z
            d02 = (x0 - x) * (x2 - x) + (y0 - y) * (y2 - y) + z * z
            d12 = (x1 - x) * (x2 - x) + (y1 - y) * (y2 - y) + z * z
            den = r0 * r1 * r2 + d01 * r2 + d02 * r1 + d12 * r0
            if wp.max(wp.abs(num), wp.abs(den)) < wp.float64(cancellation64) * r0 * r1 * r2:
                if d01 < wp.float64(0.0) and d02 < wp.float64(0.0) and d12 >= wp.float64(0.0):
                    return opposed_angle64(num, z, x0 - x, y0 - y, x1 - x, y1 - y, x2 - x, y2 - y,
                                           r0, r1, r2)
                if d01 < wp.float64(0.0) and d12 < wp.float64(0.0) and d02 >= wp.float64(0.0):
                    return opposed_angle64(num, z, x1 - x, y1 - y, x2 - x, y2 - y, x0 - x, y0 - y,
                                           r1, r2, r0)
                if d02 < wp.float64(0.0) and d12 < wp.float64(0.0) and d01 >= wp.float64(0.0):
                    return opposed_angle64(num, z, x2 - x, y2 - y, x0 - x, y0 - y, x1 - x, y1 - y,
                                           r2, r0, r1)
            return wp.float64(2.0) * wp.atan2(num, den)

        @wp.func(module=module)
        def plane_winding(
            x: T,
            y: T,
            j: int,
            xloc: wp.array2d(dtype=T),
            yloc: wp.array2d(dtype=T),
            elen: wp.array2d(dtype=T),
            act: wp.array2d(dtype=int),
            tol: T,
        ):
            # Body-side limit in the on-plane band: in-plane angle of the panel.
            total = T(0.0)
            for k in range(4):
                if act[j, k] != 0:
                    kn = k + 1
                    if kn == 4:
                        kn = 0
                    ax = xloc[j, k] - x
                    ay = yloc[j, k] - y
                    bx = xloc[j, kn] - x
                    by = yloc[j, kn] - y
                    cr = ax * by - ay * bx
                    dt = ax * bx + ay * by
                    on_edge = False
                    ra = wp.sqrt(ax * ax + ay * ay)
                    rb = wp.sqrt(bx * bx + by * by)
                    if wp.abs(cr) <= tol * elen[j, k] and dt <= T(0.0):
                        on_edge = True
                    if ra <= tol or rb <= tol:
                        on_edge = True
                    if not on_edge:
                        total = total + wp.atan2(cr, dt)
            return total

        @wp.func(module=module)
        def local_band(
            px: wp.float64, py: wp.float64, pz: wp.float64, j: int,
            band: wp.array2d(dtype=wp.float64),
        ):
            # See _PanelGeometry.plane_bounds. The first eight entries are
            # limits. The origin, axes and local corners retain float64.
            rx = px - band[j, 8]
            ry = py - band[j, 9]
            rz = pz - band[j, 10]
            h = wp.abs(rx * band[j, 17] + ry * band[j, 18] + rz * band[j, 19])
            if h > band[j, 0]:
                return False, T(0.0)
            x = rx * band[j, 11] + ry * band[j, 12] + rz * band[j, 13]
            y = rx * band[j, 14] + ry * band[j, 15] + rz * band[j, 16]
            radius = h / wp.float64(_BAND32)
            vertex = band[j, 2]
            twice_mid = wp.float64(2.0) * band[j, 3]
            straight = False
            total = wp.float64(0.0)
            for k in range(4):
                length = band[j, 28 + k]
                if length > wp.float64(0.0):
                    kn = (k + 1) % 4
                    ax = band[j, 20 + k] - x
                    ay = band[j, 24 + k] - y
                    bx = band[j, 20 + kn] - x
                    by = band[j, 24 + kn] - y
                    cr = ax * by - ay * bx
                    dt = ax * bx + ay * by
                    if h > band[j, 1]:
                        end_sq = wp.min(ax * ax + ay * ay, bx * bx + by * by)
                        if end_sq < radius * radius or (dt <= end_sq and wp.abs(cr) < radius * length):
                            return False, T(0.0)
                    at_a = wp.abs(ax) <= vertex and wp.abs(ay) <= vertex
                    at_b = wp.abs(bx) <= vertex and wp.abs(by) <= vertex
                    if not at_a and not at_b:
                        bound = band[j, 4 + k]
                        if wp.abs(ax + bx) <= twice_mid and wp.abs(ay + by) <= twice_mid:
                            bound = bound * wp.float64(_PLANE_TOL_FACTOR / 2.0)
                        if wp.abs(cr) <= wp.max(bound, vertex * length) and dt <= wp.float64(0.0):
                            straight = True
                        else:
                            total = total + wp.atan2(cr, dt)
            if straight:
                return True, T(math.pi)
            return True, T(total)

        @wp.func(module=module)
        def solid_angle(
            px: wp.float64,
            py: wp.float64,
            pz: wp.float64,
            x: T,
            y: T,
            z: T,
            j: int,
            xloc: wp.array2d(dtype=T),
            yloc: wp.array2d(dtype=T),
            elen: wp.array2d(dtype=T),
            act: wp.array2d(dtype=int),
            ptol: wp.array2d(dtype=wp.float64),
        ):
            if wp.static(single):
                # Float32 arithmetic cannot resolve the small residual vectors
                # of the regrouped denominator near a long panel edge. Evaluate
                # the same van Oosterom and Strackee formula in float64 from the
                # original float64 target and the float64 panel frame in ptol.
                # ptol has only two columns when the geometry has no local
                # band (plane_floor is None). Float32 and float64 inputs to
                # this float32 kernel always give the local band, so they
                # cannot reach the branch below. Only an input dtype coarser
                # than float32, such as float16, reaches it. That table has
                # no float64 frame, so the branch uses the fixed band, the
                # in-plane winding and the float32 solid angles.
                if ptol.shape[1] == 2:
                    if wp.abs(z) <= T(ptol[j, 0]):
                        return plane_winding(x, y, j, xloc, yloc, elen, act, T(ptol[j, 0]))
                    r0s = wp.sqrt((x - xloc[j, 0]) * (x - xloc[j, 0])
                                  + (y - yloc[j, 0]) * (y - yloc[j, 0]) + z * z)
                    r1s = wp.sqrt((x - xloc[j, 1]) * (x - xloc[j, 1])
                                  + (y - yloc[j, 1]) * (y - yloc[j, 1]) + z * z)
                    r2s = wp.sqrt((x - xloc[j, 2]) * (x - xloc[j, 2])
                                  + (y - yloc[j, 2]) * (y - yloc[j, 2]) + z * z)
                    r3s = wp.sqrt((x - xloc[j, 3]) * (x - xloc[j, 3])
                                  + (y - yloc[j, 3]) * (y - yloc[j, 3]) + z * z)
                    oms = tri_omega(x, y, z, xloc[j, 0], yloc[j, 0], xloc[j, 1], yloc[j, 1],
                                    xloc[j, 2], yloc[j, 2], r0s, r1s, r2s)
                    if act[j, 2] != 0 and act[j, 3] != 0:
                        oms = oms + tri_omega(x, y, z, xloc[j, 0], yloc[j, 0], xloc[j, 2], yloc[j, 2],
                                              xloc[j, 3], yloc[j, 3], r0s, r2s, r3s)
                    return oms
                on_plane, om_band = local_band(px, py, pz, j, ptol)
                if on_plane:
                    return T(om_band)
                rx = px - ptol[j, 8]
                ry = py - ptol[j, 9]
                rz = pz - ptol[j, 10]
                xf = rx * ptol[j, 11] + ry * ptol[j, 12] + rz * ptol[j, 13]
                yf = rx * ptol[j, 14] + ry * ptol[j, 15] + rz * ptol[j, 16]
                zf = rx * ptol[j, 17] + ry * ptol[j, 18] + rz * ptol[j, 19]
                x0f = ptol[j, 20]
                x1f = ptol[j, 21]
                x2f = ptol[j, 22]
                x3f = ptol[j, 23]
                y0f = ptol[j, 24]
                y1f = ptol[j, 25]
                y2f = ptol[j, 26]
                y3f = ptol[j, 27]
                rf0 = wp.sqrt((xf - x0f) * (xf - x0f) + (yf - y0f) * (yf - y0f) + zf * zf)
                rf1 = wp.sqrt((xf - x1f) * (xf - x1f) + (yf - y1f) * (yf - y1f) + zf * zf)
                rf2 = wp.sqrt((xf - x2f) * (xf - x2f) + (yf - y2f) * (yf - y2f) + zf * zf)
                rf3 = wp.sqrt((xf - x3f) * (xf - x3f) + (yf - y3f) * (yf - y3f) + zf * zf)
                omf = tri_omega64(xf, yf, zf, x0f, y0f, x1f, y1f, x2f, y2f, rf0, rf1, rf2)
                if act[j, 2] != 0 and act[j, 3] != 0:
                    omf = omf + tri_omega64(xf, yf, zf, x0f, y0f, x2f, y2f, x3f, y3f, rf0, rf2, rf3)
                return T(omf)
            om = T(0.0)
            on_plane = False
            if ptol.shape[1] == 2:
                on_plane = wp.abs(z) <= T(ptol[j, 0])
                if on_plane:
                    om = plane_winding(x, y, j, xloc, yloc, elen, act, T(ptol[j, 0]))
            else:
                on_plane, om = local_band(px, py, pz, j, ptol)
            if not on_plane:
                r0 = wp.sqrt((x - xloc[j, 0]) * (x - xloc[j, 0]) + (y - yloc[j, 0]) * (y - yloc[j, 0]) + z * z)
                r1 = wp.sqrt((x - xloc[j, 1]) * (x - xloc[j, 1]) + (y - yloc[j, 1]) * (y - yloc[j, 1]) + z * z)
                r2 = wp.sqrt((x - xloc[j, 2]) * (x - xloc[j, 2]) + (y - yloc[j, 2]) * (y - yloc[j, 2]) + z * z)
                r3 = wp.sqrt((x - xloc[j, 3]) * (x - xloc[j, 3]) + (y - yloc[j, 3]) * (y - yloc[j, 3]) + z * z)
                om = tri_omega(x, y, z, xloc[j, 0], yloc[j, 0], xloc[j, 1], yloc[j, 1],
                               xloc[j, 2], yloc[j, 2], r0, r1, r2)
                if act[j, 2] != 0 and act[j, 3] != 0:
                    om = om + tri_omega(x, y, z, xloc[j, 0], yloc[j, 0], xloc[j, 2], yloc[j, 2],
                                        xloc[j, 3], yloc[j, 3], r0, r2, r3)
            return om

        @wp.func(module=module)
        def edge_log(x: T, y: T, z: T, xa: T, ya: T, xb: T, yb: T, dk: T):
            # Edge logarithm ln((ra + rb + dk) / (ra + rb - dk)) without cancellation.
            ax = xa - x
            ay = ya - y
            bx = xb - x
            by = yb - y
            z2 = z * z
            ra = wp.sqrt(ax * ax + ay * ay + z2)
            rb = wp.sqrt(bx * bx + by * by + z2)
            dot = ax * bx + ay * by + z2
            rr = ra * rb
            s = T(0.0)
            if dot >= T(0.0):
                s = rr + dot
            else:
                cr = ax * by - ay * bx
                dd = rr - dot
                if dd < T(floor):
                    dd = T(floor)
                s = (cr * cr + z2 * dk * dk) / dd
            lk = T(0.0)
            if s > T(0.0):
                if wp.static(single):
                    # Hess and Smith (1967), equation 4.4.15. Evaluate
                    # log(1 + u) without losing the short side in the sum.
                    u = dk * (ra + rb + dk) / s
                    v = T(1.0) + u
                    lk = u
                    if v > T(1.0):
                        lk = wp.log(v) * (u / (v - T(1.0)))
                else:
                    lk = T(2.0) * wp.log(ra + rb + dk) - wp.log(T(2.0) * s)
            return lk

        @wp.func(module=module)
        def far_b(
            px: T,
            py: T,
            pz: T,
            j: int,
            fc: wp.array2d(dtype=T),
            qm: wp.array2d(dtype=T),
            lax: wp.array2d(dtype=T),
            maxis: wp.array2d(dtype=T),
            area: wp.array(dtype=T),
        ):
            # Far-field source potential: monopole and second moments.
            rx = px - fc[j, 0]
            ry = py - fc[j, 1]
            rz = pz - fc[j, 2]
            r = wp.sqrt(rx * rx + ry * ry + rz * rz)
            if r < T(floor):
                r = T(floor)
            x = rx * lax[j, 0] + ry * lax[j, 1] + rz * lax[j, 2]
            y = rx * maxis[j, 0] + ry * maxis[j, 1] + rz * maxis[j, 2]
            a = qm[j, 0] * x * x + T(2.0) * qm[j, 1] * x * y + qm[j, 2] * y * y
            q = qm[j, 0] + qm[j, 2]
            inv_r2 = T(1.0) / (r * r)
            t = (T(1.5) * a * inv_r2 - T(0.5) * q) / (r * r * r)
            return T(0.0) - T(_INV_4PI) * (area[j] / r + t)

        @wp.func(module=module)
        def far_c(
            px: T,
            py: T,
            pz: T,
            j: int,
            fc: wp.array2d(dtype=T),
            qm: wp.array2d(dtype=T),
            nor: wp.array2d(dtype=T),
            lax: wp.array2d(dtype=T),
            maxis: wp.array2d(dtype=T),
            area: wp.array(dtype=T),
        ):
            # Far-field doublet potential: point doublet and second moments.
            rx = px - fc[j, 0]
            ry = py - fc[j, 1]
            rz = pz - fc[j, 2]
            r = wp.sqrt(rx * rx + ry * ry + rz * rz)
            if r < T(floor):
                r = T(floor)
            x = rx * lax[j, 0] + ry * lax[j, 1] + rz * lax[j, 2]
            y = rx * maxis[j, 0] + ry * maxis[j, 1] + rz * maxis[j, 2]
            z = rx * nor[j, 0] + ry * nor[j, 1] + rz * nor[j, 2]
            a = qm[j, 0] * x * x + T(2.0) * qm[j, 1] * x * y + qm[j, 2] * y * y
            q = qm[j, 0] + qm[j, 2]
            inv_r2 = T(1.0) / (r * r)
            r3 = r * r * r
            f = (T(1.5) * q - T(7.5) * a * inv_r2) * inv_r2 / r3
            return T(_INV_4PI) * z * (f - area[j] / r3)

        @wp.kernel(module=module)
        def bc_kernel(
            P: wp.array2d(dtype=wp.float64),
            cen: wp.array2d(dtype=T),
            fc: wp.array2d(dtype=T),
            qm: wp.array2d(dtype=T),
            nor: wp.array2d(dtype=T),
            lax: wp.array2d(dtype=T),
            maxis: wp.array2d(dtype=T),
            xloc: wp.array2d(dtype=T),
            yloc: wp.array2d(dtype=T),
            dxe: wp.array2d(dtype=T),
            dye: wp.array2d(dtype=T),
            elen: wp.array2d(dtype=T),
            act: wp.array2d(dtype=int),
            area: wp.array(dtype=T),
            diam: wp.array(dtype=T),
            ptol: wp.array2d(dtype=wp.float64),
            far_ratio: T,
            use_far: int,
            B: wp.array2d(dtype=T),
            C: wp.array2d(dtype=T),
        ):
            i, j = wp.tid()
            rx = T(P[i, 0]) - cen[j, 0]
            ry = T(P[i, 1]) - cen[j, 1]
            rz = T(P[i, 2]) - cen[j, 2]
            is_far = False
            if use_far != 0:
                fx = T(P[i, 0]) - fc[j, 0]
                fy = T(P[i, 1]) - fc[j, 1]
                fz = T(P[i, 2]) - fc[j, 2]
                if wp.sqrt(fx * fx + fy * fy + fz * fz) > far_ratio * diam[j]:
                    is_far = True
            b = T(0.0)
            c = T(0.0)
            if is_far:
                b = far_b(T(P[i, 0]), T(P[i, 1]), T(P[i, 2]), j, fc, qm, lax, maxis, area)
                c = far_c(T(P[i, 0]), T(P[i, 1]), T(P[i, 2]), j, fc, qm, nor, lax, maxis, area)
            else:
                x = rx * lax[j, 0] + ry * lax[j, 1] + rz * lax[j, 2]
                y = rx * maxis[j, 0] + ry * maxis[j, 1] + rz * maxis[j, 2]
                z = rx * nor[j, 0] + ry * nor[j, 1] + rz * nor[j, 2]
                om = solid_angle(P[i, 0], P[i, 1], P[i, 2], x, y, z, j, xloc, yloc, elen, act, ptol)
                s = T(0.0)
                for k in range(4):
                    if act[j, k] != 0:
                        kn = k + 1
                        if kn == 4:
                            kn = 0
                        dk = elen[j, k]
                        dk_safe = dk
                        if dk_safe < T(floor):
                            dk_safe = T(floor)
                        lk = edge_log(x, y, z, xloc[j, k], yloc[j, k], xloc[j, kn], yloc[j, kn], dk)
                        rperp = ((x - xloc[j, k]) * dye[j, k] - (y - yloc[j, k]) * dxe[j, k]) / dk_safe
                        s = s + rperp * lk
                b = T(_INV_4PI) * (s - z * om)
                c = T(_INV_4PI) * om
            B[i, j] = b
            C[i, j] = c

        @wp.func(module=module)
        def pair_c(
            px: wp.float64,
            py: wp.float64,
            pz: wp.float64,
            j: int,
            cen: wp.array2d(dtype=T),
            fc: wp.array2d(dtype=T),
            qm: wp.array2d(dtype=T),
            nor: wp.array2d(dtype=T),
            lax: wp.array2d(dtype=T),
            maxis: wp.array2d(dtype=T),
            xloc: wp.array2d(dtype=T),
            yloc: wp.array2d(dtype=T),
            elen: wp.array2d(dtype=T),
            act: wp.array2d(dtype=int),
            area: wp.array(dtype=T),
            diam: wp.array(dtype=T),
            ptol: wp.array2d(dtype=wp.float64),
            far_ratio: T,
            use_far: int,
        ):
            # Doublet potential of one target-panel pair (the C part of bc_kernel).
            rx = T(px) - cen[j, 0]
            ry = T(py) - cen[j, 1]
            rz = T(pz) - cen[j, 2]
            is_far = False
            if use_far != 0:
                # Distance from the expansion centre (area centroid).
                fx = T(px) - fc[j, 0]
                fy = T(py) - fc[j, 1]
                fz = T(pz) - fc[j, 2]
                if wp.sqrt(fx * fx + fy * fy + fz * fz) > far_ratio * diam[j]:
                    is_far = True
            c = T(0.0)
            if is_far:
                c = far_c(T(px), T(py), T(pz), j, fc, qm, nor, lax, maxis, area)
            else:
                x = rx * lax[j, 0] + ry * lax[j, 1] + rz * lax[j, 2]
                y = rx * maxis[j, 0] + ry * maxis[j, 1] + rz * maxis[j, 2]
                z = rx * nor[j, 0] + ry * nor[j, 1] + rz * nor[j, 2]
                om = solid_angle(px, py, pz, x, y, z, j, xloc, yloc, elen, act, ptol)
                c = T(_INV_4PI) * om
            return c

        @wp.func(module=module)
        def pair_b(
            px: wp.float64,
            py: wp.float64,
            pz: wp.float64,
            j: int,
            cen: wp.array2d(dtype=T),
            fc: wp.array2d(dtype=T),
            qm: wp.array2d(dtype=T),
            nor: wp.array2d(dtype=T),
            lax: wp.array2d(dtype=T),
            maxis: wp.array2d(dtype=T),
            xloc: wp.array2d(dtype=T),
            yloc: wp.array2d(dtype=T),
            dxe: wp.array2d(dtype=T),
            dye: wp.array2d(dtype=T),
            elen: wp.array2d(dtype=T),
            act: wp.array2d(dtype=int),
            area: wp.array(dtype=T),
            far_lim: wp.array(dtype=T),
            ptol: wp.array2d(dtype=wp.float64),
            use_far: int,
        ):
            # Source potential of one target-panel pair (the B part of bc_kernel).
            # far_lim holds far_ratio * diameter of each panel in the kernel
            # precision, the product that pair_c forms for each pair.
            rx = T(px) - cen[j, 0]
            ry = T(py) - cen[j, 1]
            rz = T(pz) - cen[j, 2]
            is_far = False
            if use_far != 0:
                # Distance from the expansion centre (area centroid).
                fx = T(px) - fc[j, 0]
                fy = T(py) - fc[j, 1]
                fz = T(pz) - fc[j, 2]
                if wp.sqrt(fx * fx + fy * fy + fz * fz) > far_lim[j]:
                    is_far = True
            b = T(0.0)
            if is_far:
                b = far_b(T(px), T(py), T(pz), j, fc, qm, lax, maxis, area)
            else:
                x = rx * lax[j, 0] + ry * lax[j, 1] + rz * lax[j, 2]
                y = rx * maxis[j, 0] + ry * maxis[j, 1] + rz * maxis[j, 2]
                z = rx * nor[j, 0] + ry * nor[j, 1] + rz * nor[j, 2]
                om = solid_angle(px, py, pz, x, y, z, j, xloc, yloc, elen, act, ptol)
                s = T(0.0)
                for k in range(4):
                    if act[j, k] != 0:
                        kn = k + 1
                        if kn == 4:
                            kn = 0
                        dk = elen[j, k]
                        dk_safe = dk
                        if dk_safe < T(floor):
                            dk_safe = T(floor)
                        lk = edge_log(x, y, z, xloc[j, k], yloc[j, k], xloc[j, kn], yloc[j, kn], dk)
                        rperp = ((x - xloc[j, k]) * dye[j, k] - (y - yloc[j, k]) * dxe[j, k]) / dk_safe
                        s = s + rperp * lk
                b = T(_INV_4PI) * (s - z * om)
            return b

        @wp.kernel(module=module)
        def doublet_pair_kernel(
            P: wp.array2d(dtype=wp.float64),
            row0: int,
            cen_a: wp.array2d(dtype=T),
            fc_a: wp.array2d(dtype=T),
            qm_a: wp.array2d(dtype=T),
            nor_a: wp.array2d(dtype=T),
            lax_a: wp.array2d(dtype=T),
            max_a: wp.array2d(dtype=T),
            xl_a: wp.array2d(dtype=T),
            yl_a: wp.array2d(dtype=T),
            el_a: wp.array2d(dtype=T),
            act_a: wp.array2d(dtype=int),
            ar_a: wp.array(dtype=T),
            di_a: wp.array(dtype=T),
            tol_a: wp.array2d(dtype=wp.float64),
            cen_b: wp.array2d(dtype=T),
            fc_b: wp.array2d(dtype=T),
            qm_b: wp.array2d(dtype=T),
            nor_b: wp.array2d(dtype=T),
            lax_b: wp.array2d(dtype=T),
            max_b: wp.array2d(dtype=T),
            xl_b: wp.array2d(dtype=T),
            yl_b: wp.array2d(dtype=T),
            el_b: wp.array2d(dtype=T),
            act_b: wp.array2d(dtype=int),
            ar_b: wp.array(dtype=T),
            di_b: wp.array(dtype=T),
            tol_b: wp.array2d(dtype=wp.float64),
            has_b: int,
            sign: T,
            far_ratio: T,
            use_far: int,
            C: wp.array2d(dtype=T),
        ):
            # One thread per (target row of the block, panel) pair.
            i, j = wp.tid()
            t = row0 + i
            px = P[t, 0]
            py = P[t, 1]
            pz = P[t, 2]
            c = pair_c(px, py, pz, j, cen_a, fc_a, qm_a, nor_a, lax_a, max_a, xl_a, yl_a, el_a, act_a, ar_a, di_a,
                       tol_a, far_ratio, use_far)
            c2 = T(0.0)
            if has_b != 0:
                c2 = pair_c(px, py, pz, j, cen_b, fc_b, qm_b, nor_b, lax_b, max_b, xl_b, yl_b, el_b, act_b, ar_b,
                            di_b, tol_b, far_ratio, use_far)
                c = c + sign * c2
            C[i, j] = c

        @wp.kernel(module=module)
        def source_pair_kernel(
            P: wp.array2d(dtype=wp.float64),
            cen_a: wp.array2d(dtype=T),
            fc_a: wp.array2d(dtype=T),
            qm_a: wp.array2d(dtype=T),
            nor_a: wp.array2d(dtype=T),
            lax_a: wp.array2d(dtype=T),
            max_a: wp.array2d(dtype=T),
            xl_a: wp.array2d(dtype=T),
            yl_a: wp.array2d(dtype=T),
            dx_a: wp.array2d(dtype=T),
            dy_a: wp.array2d(dtype=T),
            el_a: wp.array2d(dtype=T),
            act_a: wp.array2d(dtype=int),
            ar_a: wp.array(dtype=T),
            fl_a: wp.array(dtype=T),
            tol_a: wp.array2d(dtype=wp.float64),
            cen_b: wp.array2d(dtype=T),
            fc_b: wp.array2d(dtype=T),
            qm_b: wp.array2d(dtype=T),
            nor_b: wp.array2d(dtype=T),
            lax_b: wp.array2d(dtype=T),
            max_b: wp.array2d(dtype=T),
            xl_b: wp.array2d(dtype=T),
            yl_b: wp.array2d(dtype=T),
            dx_b: wp.array2d(dtype=T),
            dy_b: wp.array2d(dtype=T),
            el_b: wp.array2d(dtype=T),
            act_b: wp.array2d(dtype=int),
            ar_b: wp.array(dtype=T),
            fl_b: wp.array(dtype=T),
            tol_b: wp.array2d(dtype=wp.float64),
            has_b: int,
            sign: T,
            sigma: wp.array2d(dtype=T),
            n_k: int,
            chunk: int,
            n_panels: int,
            use_far: int,
            partial: wp.array3d(dtype=T),
        ):
            # One thread per (panel chunk, target): the partial sum over the
            # panels of one chunk. The chunk index is the slow index, so the
            # threads of a warp read the same panel at the same time. A
            # deterministic sum over the chunks follows on the device. Only
            # the first n_k columns of sigma are used; the other columns of
            # the partial sums stay zero.
            q, i = wp.tid()
            px = P[i, 0]
            py = P[i, 1]
            pz = P[i, 2]
            j0 = q * chunk
            j1 = j0 + chunk
            if j1 > n_panels:
                j1 = n_panels
            s0 = T(0.0)
            s1 = T(0.0)
            s2 = T(0.0)
            s3 = T(0.0)
            s4 = T(0.0)
            s5 = T(0.0)
            for j in range(j0, j1):
                b = pair_b(px, py, pz, j, cen_a, fc_a, qm_a, nor_a, lax_a, max_a, xl_a, yl_a, dx_a, dy_a, el_a, act_a,
                           ar_a, fl_a, tol_a, use_far)
                if has_b != 0:
                    b2 = pair_b(px, py, pz, j, cen_b, fc_b, qm_b, nor_b, lax_b, max_b, xl_b, yl_b, dx_b, dy_b, el_b,
                                act_b, ar_b, fl_b, tol_b, use_far)
                    b = b + sign * b2
                s0 = s0 + b * sigma[j, 0]
                if n_k > 1:
                    s1 = s1 + b * sigma[j, 1]
                if n_k > 2:
                    s2 = s2 + b * sigma[j, 2]
                if n_k > 3:
                    s3 = s3 + b * sigma[j, 3]
                if n_k > 4:
                    s4 = s4 + b * sigma[j, 4]
                if n_k > 5:
                    s5 = s5 + b * sigma[j, 5]
            partial[q, i, 0] = s0
            partial[q, i, 1] = s1
            partial[q, i, 2] = s2
            partial[q, i, 3] = s3
            partial[q, i, 4] = s4
            partial[q, i, 5] = s5

        found = {
            "bc": bc_kernel,
            "doublet_pair": doublet_pair_kernel,
            "source_pair": source_pair_kernel,
        }
        _built[precision] = found
        return found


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
        raise ValueError(f"The Warp panel kernels use float32 or float64, not {dtype}.")
    if isinstance(dtype, str):
        key = dtype.strip().lower()
        if key in ("float32", "float64"):
            return key
        raise ValueError(f"The Warp panel kernels use float32 or float64, not {dtype!r}.")
    resolved = np.dtype(dtype)
    return "float32" if resolved == np.dtype(np.float32) else "float64"


def influence_matrices_warp(
    collocation,
    panels,
    far_ratio: float = 5.0,
    device=None,
    dtype=None,
):
    """Compute aerodynamic influence matrices B and C on a CUDA GPU.

    Same results as :func:`ventorum.panel3d.kernels.influence_matrices`:
    ``B`` holds the source potentials and ``C`` the doublet potentials.
    One GPU thread computes one (target, panel) pair.

    Parameters
    ----------
    collocation : array_like
        Collocation point coordinates with shape (P, 3) in m.
    panels : array_like
        Panel corner coordinates with shape (M, 4, 3) in m.
    far_ratio : float, default=5.0
        Distance-to-diameter ratio of the far-field transition.
    device : optional
        CUDA device of the computation (for example ``"cuda:0"``).
        None selects the current CUDA device.
    dtype : optional
        Arithmetic of the kernels: ``"float32"`` or ``"float64"``
        (also as torch or numpy dtypes). None reads the inputs:
        float32 only when both inputs are float32, else float64.

    Returns
    -------
    tuple of torch.Tensor
        (B, C) on the CUDA device: B with shape (P, M) holds the
        source potentials and C with shape (P, M) the doublet potentials.

    Raises
    ------
    RuntimeError
        If no CUDA GPU is available.
    ValueError
        If *device* is not a CUDA device or *dtype* is not supported.
    """
    import torch
    import warp as wp

    from ventorum.panel3d.kernels import _input_eps, _precompute_geometry

    dev, dev_str = _cuda_device(device)

    precision = _resolve_precision(dtype, collocation, panels)
    torch_dtype = torch.float32 if precision == "float32" else torch.float64
    numpy_dtype = np.float32 if precision == "float32" else np.float64
    kernel = _kernels(precision)["bc"]
    warp_type = wp.float32 if precision == "float32" else wp.float64

    pts = np.ascontiguousarray(np.asarray(collocation, dtype=np.float64))
    pans = np.ascontiguousarray(np.asarray(panels, dtype=np.float64))
    n_targets, n_panels = pts.shape[0], pans.shape[0]
    if n_targets == 0 or n_panels == 0:
        empty_b = torch.empty((n_targets, n_panels), dtype=torch_dtype, device=dev)
        empty_c = torch.empty((n_targets, n_panels), dtype=torch_dtype, device=dev)
        return empty_b, empty_c

    # The on-plane band follows the coarser of the input and the kernel precision.
    eps = max(_input_eps(collocation, panels), float(np.finfo(numpy_dtype).eps))
    geom = _precompute_geometry(pans, eps)

    def _move(data: np.ndarray):
        return wp.array(np.ascontiguousarray(data, dtype=numpy_dtype), dtype=warp_type, device=dev_str)

    w_pts = wp.array(pts, dtype=wp.float64, device=dev_str)
    w_cen = _move(geom.centroid)
    w_fc = _move(geom.far_centre)
    w_qm = _move(np.stack([geom.q_xx, geom.q_xy, geom.q_yy], axis=1))
    w_nor = _move(geom.normal)
    w_lax = _move(geom.l_axis)
    w_max = _move(geom.m_axis)
    w_xl = _move(geom.x_loc)
    w_yl = _move(geom.y_loc)
    w_dx = _move(geom.dx)
    w_dy = _move(geom.dy)
    w_el = _move(geom.edge_len)
    w_act = wp.array(np.ascontiguousarray(geom.edge_active, dtype=np.int32), dtype=wp.int32, device=dev_str)
    w_area = _move(geom.area)
    w_diam = _move(geom.diameter)
    w_tol = wp.array(geom.plane_bounds(), dtype=wp.float64, device=dev_str)
    w_b = wp.empty((n_targets, n_panels), dtype=warp_type, device=dev_str)
    w_c = wp.empty((n_targets, n_panels), dtype=warp_type, device=dev_str)

    use_far = 0 if np.isinf(far_ratio) else 1
    wp.launch(
        kernel,
        dim=(n_targets, n_panels),
        inputs=[w_pts, w_cen, w_fc, w_qm, w_nor, w_lax, w_max, w_xl, w_yl, w_dx, w_dy, w_el, w_act, w_area,
                w_diam, w_tol, float(far_ratio), use_far, w_b, w_c],
        device=dev_str,
    )
    if hasattr(wp, "synchronize"):
        wp.synchronize()
    return wp.to_torch(w_b), wp.to_torch(w_c)


def _cuda_device(device):
    """Return (torch device, Warp device string) of the CUDA device to use.

    Raises
    ------
    RuntimeError
        If no CUDA GPU is available.
    ValueError
        If *device* is not a CUDA device.
    """
    import torch

    if device is None:
        if not torch.cuda.is_available():
            raise RuntimeError("The Warp panel kernels need a CUDA GPU, but PyTorch finds none.")
        dev = torch.device("cuda", torch.cuda.current_device())
    else:
        dev = device if isinstance(device, torch.device) else torch.device(device)
        if dev.type != "cuda":
            raise ValueError(f"The Warp panel kernels run on a CUDA device, not on {dev}.")
        if not torch.cuda.is_available():
            raise RuntimeError("The Warp panel kernels need a CUDA GPU, but PyTorch finds none.")
    dev_str = f"cuda:{dev.index}" if dev.index is not None else "cuda"
    return dev, dev_str


def _geometry_arrays(pans: np.ndarray, eps: float, numpy_dtype, dev_str: str) -> dict:
    """Move the precomputed geometry of a panel set to the device.

    Parameters
    ----------
    pans : numpy.ndarray
        Float64 panel corners with shape (M, 4, 3) in m.
    eps : float
        Machine epsilon [-] of the on-plane band.
    numpy_dtype
        Kernel precision (numpy.float32 or numpy.float64).
    dev_str : str
        Warp device string.

    Returns
    -------
    dict
        Warp arrays of the panel geometry, keyed by the field name.
    """
    import warp as wp

    from ventorum.panel3d.kernels import _precompute_geometry

    warp_type = wp.float32 if numpy_dtype == np.float32 else wp.float64
    geom = _precompute_geometry(pans, eps)

    def _move(data: np.ndarray):
        return wp.array(np.ascontiguousarray(data, dtype=numpy_dtype), dtype=warp_type, device=dev_str)

    return {
        "cen": _move(geom.centroid),
        "fc": _move(geom.far_centre),
        "qm": _move(np.stack([geom.q_xx, geom.q_xy, geom.q_yy], axis=1)),
        "nor": _move(geom.normal),
        "lax": _move(geom.l_axis),
        "max": _move(geom.m_axis),
        "xl": _move(geom.x_loc),
        "yl": _move(geom.y_loc),
        "dx": _move(geom.dx),
        "dy": _move(geom.dy),
        "el": _move(geom.edge_len),
        "act": wp.array(np.ascontiguousarray(geom.edge_active, dtype=np.int32), dtype=wp.int32,
                        device=dev_str),
        "area": _move(geom.area),
        "diam": _move(geom.diameter),
        "tol": wp.array(geom.plane_bounds(), dtype=wp.float64, device=dev_str),
        # Host copy of the diameters [m] in the kernel precision (far-field limits).
        "diam_host": np.array(geom.diameter, dtype=numpy_dtype),
    }


class _Kept:
    """Device arrays of one host array, kept while the host array exists and keeps its bits."""

    __slots__ = ("ref", "bits", "arrays", "nbytes")

    def __init__(self, ref, bits: np.ndarray, arrays, nbytes: int):
        self.ref = ref
        self.bits = bits
        self.arrays = arrays
        self.nbytes = nbytes


_kept: OrderedDict[tuple, _Kept] = OrderedDict()
_kept_bytes = 0
# A weak reference callback can run in the thread that holds the lock.
_kept_lock = threading.RLock()


def _bit_view(data: np.ndarray) -> np.ndarray:
    """Return the bits of a C-contiguous array as unsigned integers (one per item when possible)."""
    size = data.dtype.itemsize
    kind = {8: np.uint64, 4: np.uint32, 2: np.uint16}.get(size, np.uint8)
    return data.reshape(-1).view(kind)


def _same_bits(kept: np.ndarray, source: np.ndarray) -> bool:
    """Return True when *source* has the shape, dtype and bits of the kept copy."""
    if kept.shape != source.shape or kept.dtype != source.dtype:
        return False
    return bool(np.array_equal(_bit_view(kept), _bit_view(np.ascontiguousarray(source))))


def _forget(key: tuple, ref) -> None:
    """Drop the kept entry of *key* when its host array goes (weak reference callback)."""
    global _kept_bytes
    with _kept_lock:
        entry = _kept.get(key)
        if entry is not None and entry.ref is ref:
            del _kept[key]
            _kept_bytes -= entry.nbytes


def _warp_bytes(arrays) -> int:
    """Return the device bytes of one Warp array or of a dict of Warp arrays [bytes]."""
    items = arrays.values() if isinstance(arrays, dict) else (arrays,)
    return int(sum(getattr(a, "capacity", 0) for a in items))


def _kept_arrays(source: np.ndarray, params: tuple, build):
    """Return the device arrays of *source*: kept arrays when possible, else ``build()``.

    Parameters
    ----------
    source : numpy.ndarray
        Host array (panel corners in m or target points in m).
    params : tuple
        The other inputs of *build* (hashable): epsilon, precision,
        device and the geometry functions and constants.
    build : callable
        Function without arguments that makes the device arrays.

    Returns
    -------
    object
        The device arrays that *build* gives for *source*.
    """
    global _kept_bytes
    if GEOMETRY_CACHE_ENTRIES <= 0:
        return build()
    key = (id(source), source.shape, source.dtype.str, params)
    store = _active_store.get()
    if store is not None:
        # The solve call in work owns this entry: it goes when the call ends.
        with store.lock:
            store.geometry_keys.add(key)
    with _kept_lock:
        entry = _kept.get(key)
        if entry is not None and entry.ref() is source and _same_bits(entry.bits, source):
            _kept.move_to_end(key)
            return entry.arrays
    arrays = build()
    nbytes = _warp_bytes(arrays)
    if nbytes > GEOMETRY_CACHE_BYTES:
        return arrays
    try:
        ref = weakref.ref(source, functools.partial(_forget, key))
    except TypeError:
        return arrays
    bits = np.array(source, order="C", copy=True)
    bits.flags.writeable = False
    with _kept_lock:
        old = _kept.pop(key, None)
        if old is not None:
            _kept_bytes -= old.nbytes
        _kept[key] = _Kept(ref, bits, arrays, nbytes)
        _kept_bytes += nbytes
        while _kept and (len(_kept) > GEOMETRY_CACHE_ENTRIES or _kept_bytes > GEOMETRY_CACHE_BYTES):
            _, oldest = _kept.popitem(last=False)
            _kept_bytes -= oldest.nbytes
    return arrays


class _KeptMatrix:
    """Float64 blocks of rows of one doublet pair matrix, kept while its arrays exist."""

    __slots__ = ("refs", "inputs", "rows", "blocks", "nbytes")

    def __init__(self, refs, inputs, rows: int, blocks: list, nbytes: int):
        self.refs = refs
        self.inputs = inputs
        self.rows = rows
        self.blocks = blocks
        self.nbytes = nbytes


class _MatrixStore:
    """Float64 doublet pair matrices kept for the residual products of one solve call.

    Attributes
    ----------
    entries : collections.OrderedDict
        Kept matrices by key (arrays, sign, far-field ratio, device).
    nbytes : int
        Device memory of the kept matrices [bytes].
    budget : int or None
        Device memory [bytes] that new kept matrices can still take, or
        None for no budget. The solver sets it after each memory check.
    geometry_keys : set
        Keys of the kept device geometry that the call used; :meth:`close`
        drops these entries.
    """

    def __init__(self):
        self.entries: OrderedDict[tuple, _KeptMatrix] = OrderedDict()
        self.nbytes = 0
        self.budget: int | None = None
        self.geometry_keys: set = set()
        self.lock = threading.RLock()

    def clear(self) -> int:
        """Drop every kept matrix; return their device memory [bytes]."""
        with self.lock:
            freed = self.nbytes
            self.entries.clear()
            self.nbytes = 0
        return int(freed)

    def close(self) -> int:
        """Drop the kept matrices and the kept device geometry of the call; return the bytes [bytes]."""
        global _kept_bytes
        freed = self.clear()
        with self.lock:
            keys, self.geometry_keys = self.geometry_keys, set()
        with _kept_lock:
            for key in keys:
                entry = _kept.pop(key, None)
                if entry is not None:
                    _kept_bytes -= entry.nbytes
                    freed += entry.nbytes
        return int(freed)


_active_store: contextvars.ContextVar = contextvars.ContextVar("ventorum_panel3d_float64_store", default=None)


@contextlib.contextmanager
def _matrix_scope(store: _MatrixStore):
    """Keep float64 assembly matrices in *store* while the block runs (this thread and context).

    Parameters
    ----------
    store : _MatrixStore
        Store of the kept matrices. The caller owns it and empties it.

    Yields
    ------
    _MatrixStore
        The store.
    """
    token = _active_store.set(store)
    try:
        yield store
    finally:
        _active_store.reset(token)


def _active_matrix_store() -> _MatrixStore | None:
    """Return the store of the matrix scope of this thread and context, or None."""
    return _active_store.get()


def _forget_matrix(store_ref, key: tuple, ref) -> None:
    """Drop the kept matrix of *key* when one of its arrays goes (weak reference callback)."""
    store = store_ref()
    if store is None:
        return
    with store.lock:
        entry = store.entries.get(key)
        if entry is not None and any(r is ref for r in entry.refs):
            del store.entries[key]
            store.nbytes -= entry.nbytes


def release_kept_matrices() -> int:
    """Drop the kept float64 doublet pair matrices of the active matrix scope.

    Returns
    -------
    int
        Device memory of the dropped matrices [bytes]. Zero outside a scope.
    """
    store = _active_store.get()
    return 0 if store is None else store.clear()


def _matrix_key(setup, sign, far_ratio) -> tuple:
    """Return the key of the kept matrix of a set-up: the arrays, the sign and the far-field ratio."""
    pts, pa, pb = setup.sources
    return (id(pts), id(pa), None if pb is None else id(pb), float(sign), float(far_ratio), setup.dev_str)


def _matrix_inputs(setup) -> tuple:
    """Return the device objects that prove the same inputs: points, geometries and kernel."""
    return (setup.w_pts, setup.geom_a, setup.geom_b, setup.kernels["doublet_pair"])


def _keep_matrix(setup, n_p: int, n_m: int, block_rows):
    """Return the store that keeps the float64 blocks of this assembly, or None (see the module notes)."""
    import torch

    store = _active_store.get()
    if (store is None or block_rows is not None or GEOMETRY_CACHE_ENTRIES <= 0
            or setup.precision != "float64"):
        return None
    need = 8 * n_p * n_m
    with store.lock:
        if store.nbytes + need > MATRIX_CACHE_BYTES:
            return None
        if store.budget is not None and need > store.budget:
            return None
    free, _ = torch.cuda.mem_get_info(setup.dev)
    usable = int(free) + max(int(torch.cuda.memory_reserved(setup.dev)) - int(torch.cuda.memory_allocated(setup.dev)), 0)
    return store if need <= MATRIX_CACHE_FRACTION * usable else None


def _store_matrix(store: _MatrixStore, setup, sign, far_ratio, rows: int, blocks: list) -> None:
    """Keep the float64 blocks of one assembly in *store* (see :func:`_keep_matrix`)."""
    key = _matrix_key(setup, sign, far_ratio)
    callback = functools.partial(_forget_matrix, weakref.ref(store), key)
    try:
        refs = tuple(weakref.ref(a, callback) for a in setup.sources if a is not None)
    except TypeError:
        return
    nbytes = int(sum(b.numel() * b.element_size() for b in blocks))
    with store.lock:
        old = store.entries.pop(key, None)
        if old is not None:
            store.nbytes -= old.nbytes
        store.entries[key] = _KeptMatrix(refs, _matrix_inputs(setup), rows, blocks, nbytes)
        store.nbytes += nbytes
        if store.budget is not None:
            store.budget = max(store.budget - nbytes, 0)


def _find_matrix(setup, sign, far_ratio, rows: int):
    """Return the kept float64 blocks of a set-up in the active store, or None (see the module notes)."""
    store = _active_store.get()
    if store is None or MATRIX_CACHE_BYTES <= 0:
        return None
    key = _matrix_key(setup, sign, far_ratio)
    with store.lock:
        entry = store.entries.get(key)
        if entry is None or entry.rows != rows:
            return None
        sources = [a for a in setup.sources if a is not None]
        if len(sources) != len(entry.refs) or any(r() is not a for r, a in zip(entry.refs, sources)):
            return None
        if any(x is not y for x, y in zip(entry.inputs, _matrix_inputs(setup))):
            return None
        store.entries.move_to_end(key)
        return entry.blocks


def _geometry_signature() -> tuple:
    """Return the geometry functions and constants of the host precompute (part of each key)."""
    from ventorum.panel3d import kernels as k

    return (k._precompute_geometry, k._triangle_layout, k._corner_tolerance, k._local_band_factor,
            k._area_moments, k._PanelGeometry.plane_bounds, k._DEGENERATE_EDGE, k._CORNER_ULP_FACTOR,
            k._PLANE_TOL_FACTOR, k._EPS64, k._EPS32, k._BAND32)


def _device_geometry(pans: np.ndarray, eps: float, numpy_dtype, dev_str: str) -> dict:
    """Return the device geometry of a panel set (see :func:`_geometry_arrays`), kept between calls."""
    params = ("geometry", float(eps), np.dtype(numpy_dtype).str, dev_str, _geometry_signature())
    return _kept_arrays(pans, params, lambda: _geometry_arrays(pans, eps, numpy_dtype, dev_str))


def _device_points(pts: np.ndarray, dev_str: str):
    """Return the float64 device array of target points with shape (P, 3) in m, kept between calls."""
    import warp as wp

    return _kept_arrays(pts, ("points", dev_str), lambda: wp.array(pts, dtype=wp.float64, device=dev_str))


def _doublet_args(g: dict) -> list:
    """Return the geometry arguments of the doublet pair kernel."""
    return [g["cen"], g["fc"], g["qm"], g["nor"], g["lax"], g["max"], g["xl"], g["yl"], g["el"],
            g["act"], g["area"], g["diam"], g["tol"]]


def _source_args(g: dict, far_lim) -> list:
    """Return the geometry arguments of the source pair kernel (*far_lim*: see :func:`_far_limit`)."""
    return [g["cen"], g["fc"], g["qm"], g["nor"], g["lax"], g["max"], g["xl"], g["yl"], g["dx"],
            g["dy"], g["el"], g["act"], g["area"], far_lim, g["tol"]]


def _far_limit(g: dict, far_ratio: float, numpy_dtype, dev_str: str):
    """Return ``far_ratio * diameter`` [m] of each panel as a device array of the kernel precision.

    The product is formed on the host in the kernel precision, with the
    operands of the per-pair product of the doublet kernel, so the far-field
    test of the source kernel takes the same branch.
    """
    import warp as wp

    diam = np.asarray(g["diam_host"], dtype=numpy_dtype)
    if np.isinf(far_ratio):
        # No far-field test (use_far = 0): the limits are not read.
        limit = np.full_like(diam, np.inf)
    else:
        limit = np.asarray(far_ratio, dtype=numpy_dtype) * diam
    warp_type = wp.float32 if numpy_dtype == np.float32 else wp.float64
    return wp.array(np.ascontiguousarray(limit, dtype=numpy_dtype), dtype=warp_type, device=dev_str)


def _torch_dtype(dtype, default):
    """Return the torch dtype for a torch, numpy or string *dtype* (None gives *default*)."""
    import torch

    if dtype is None:
        return default
    return torch.float32 if _resolve_precision(dtype, None, None) == "float32" else torch.float64


class _PairSetup:
    """Device, precision and uploaded geometry of one pair kernel call."""

    def __init__(self, points, panels_a, panels_b, sigma, device, dtype):
        import torch

        from ventorum.panel3d.kernels import _pair_inputs

        _, pts, pa, pb, sig, flat, _, in_eps = _pair_inputs(points, panels_a, panels_b, sigma)
        self.dev, self.dev_str = _cuda_device(device)
        inputs = [points, panels_a] + ([] if panels_b is None else [panels_b])
        if dtype is None:
            target = np.result_type(*[np.asarray(a).dtype for a in inputs])
            self.precision = "float32" if target == np.dtype(np.float32) else "float64"
        else:
            self.precision = _resolve_precision(dtype, None, None)
        self.torch_dtype = torch.float32 if self.precision == "float32" else torch.float64
        self.numpy_dtype = np.float32 if self.precision == "float32" else np.float64
        self.kernels = _kernels(self.precision)
        self.pts = np.ascontiguousarray(pts)
        self.n_targets = int(pts.shape[0])
        self.n_panels = int(pa.shape[0])
        self.has_b = pb is not None
        self.sigma = sig
        self.flat = flat
        self.empty = self.n_targets == 0 or self.n_panels == 0
        if self.empty:
            return
        # The on-plane band follows the coarser of the input and the kernel precision.
        eps = max(in_eps, float(np.finfo(self.numpy_dtype).eps))
        self.w_pts = _device_points(self.pts, self.dev_str)
        self.geom_a = _device_geometry(pa, eps, self.numpy_dtype, self.dev_str)
        self.geom_b = _device_geometry(pb, eps, self.numpy_dtype, self.dev_str) if self.has_b else self.geom_a
        # The host arrays of the call (the key of a kept float64 matrix).
        self.sources = (self.pts, pa, pb)


def _doublet_pair(setup: _PairSetup, sign, far_ratio, out_dtype, block_rows):
    """Run the doublet pair kernel of one set-up; return a torch tensor (P, M)."""
    import torch
    import warp as wp

    out_t = _torch_dtype(out_dtype, setup.torch_dtype)
    n_p, n_m = setup.n_targets, setup.n_panels
    if setup.empty:
        return torch.empty((n_p, n_m), dtype=out_t, device=setup.dev)
    kernel = setup.kernels["doublet_pair"]
    warp_type = wp.float32 if setup.precision == "float32" else wp.float64
    use_far = 0 if np.isinf(far_ratio) else 1
    tail = [1 if setup.has_b else 0, float(sign), float(far_ratio), use_far]
    geo = _doublet_args(setup.geom_a) + _doublet_args(setup.geom_b)
    if out_t == setup.torch_dtype:
        w_c = wp.empty((n_p, n_m), dtype=warp_type, device=setup.dev_str)
        wp.launch(kernel, dim=(n_p, n_m), inputs=[setup.w_pts, 0, *geo, *tail, w_c],
                  device=setup.dev_str)
        if hasattr(wp, "synchronize"):
            wp.synchronize()
        return wp.to_torch(w_c)
    # Kernel precision differs from the output dtype: compute blocks of
    # target rows in the kernel precision, then round each block to the
    # output dtype. Only one block of the kernel precision is on the device,
    # unless the float64 blocks are kept for the residuals (module notes).
    item = 4 if setup.precision == "float32" else 8
    rows = int(block_rows) if block_rows is not None else max(1, BLOCK_BYTES // (n_m * item))
    rows = max(1, min(rows, n_p))
    out = torch.empty((n_p, n_m), dtype=out_t, device=setup.dev)
    store = _keep_matrix(setup, n_p, n_m, block_rows)
    kept = [] if store is not None else None
    w_block = wp.empty((rows, n_m), dtype=warp_type, device=setup.dev_str)
    block_t = wp.to_torch(w_block)
    for r0 in range(0, n_p, rows):
        r1 = min(r0 + rows, n_p)
        wp.launch(kernel, dim=(r1 - r0, n_m), inputs=[setup.w_pts, r0, *geo, *tail, w_block],
                  device=setup.dev_str)
        wp.synchronize()
        out[r0:r1] = block_t[: r1 - r0].to(out_t)
        if kept is not None:
            kept.append(block_t[: r1 - r0].clone())
        torch.cuda.synchronize(setup.dev)
    del block_t, w_block
    if kept is not None:
        _store_matrix(store, setup, sign, far_ratio, rows, kept)
    return out


def _source_pair(setup: _PairSetup, sign, far_ratio):
    """Run the source pair kernel of one set-up; return a torch tensor (P, K)."""
    import torch
    import warp as wp

    n_p, n_m = setup.n_targets, setup.n_panels
    n_k = setup.sigma.shape[1]
    if setup.empty:
        out = torch.zeros((n_p, n_k), dtype=setup.torch_dtype, device=setup.dev)
        return out.reshape(-1) if setup.flat else out
    warp_type = wp.float32 if setup.precision == "float32" else wp.float64
    padded = np.zeros((n_m, MAX_RHS_COLUMNS), dtype=setup.numpy_dtype)
    padded[:, :n_k] = setup.sigma
    w_sigma = wp.array(padded, dtype=warp_type, device=setup.dev_str)
    n_chunks = -(-n_m // RHS_CHUNK)
    w_part = wp.zeros((n_chunks, n_p, MAX_RHS_COLUMNS), dtype=warp_type, device=setup.dev_str)
    use_far = 0 if np.isinf(far_ratio) else 1
    lim_a = _far_limit(setup.geom_a, far_ratio, setup.numpy_dtype, setup.dev_str)
    lim_b = _far_limit(setup.geom_b, far_ratio, setup.numpy_dtype, setup.dev_str) if setup.has_b else lim_a
    geo = _source_args(setup.geom_a, lim_a) + _source_args(setup.geom_b, lim_b)
    wp.launch(
        setup.kernels["source_pair"],
        dim=(n_chunks, n_p),
        inputs=[setup.w_pts, *geo, 1 if setup.has_b else 0, float(sign), w_sigma, int(n_k), RHS_CHUNK, n_m,
                use_far, w_part],
        device=setup.dev_str,
    )
    wp.synchronize()
    # A plain reduction over the chunk axis (no atomic additions): the
    # result does not change from run to run.
    out = wp.to_torch(w_part).sum(dim=0)[:, :n_k].contiguous()
    torch.cuda.synchronize(setup.dev)
    del w_part
    return out.reshape(-1) if setup.flat else out


def doublet_pair_matrix_warp(
    points,
    panels_a,
    panels_b,
    sign: float = 1.0,
    far_ratio: float = 5.0,
    device=None,
    dtype=None,
    out_dtype=None,
    block_rows: int | None = None,
):
    """Compute ``C(points, panels_a) + sign * C(points, panels_b)`` on a CUDA GPU.

    Same results as :func:`ventorum.panel3d.kernels.doublet_pair_matrix`.
    One GPU thread computes one target, one panel and its mirror (or
    image); the two separate matrices are never stored.

    Parameters
    ----------
    points : array_like
        Target coordinates with shape (P, 3) in m.
    panels_a : array_like
        Panel corner coordinates with shape (M, 4, 3) in m.
    panels_b : array_like or None
        Second panel set with shape (M, 4, 3) in m. None gives
        ``C(points, panels_a)``.
    sign : float, default=1.0
        Factor of the second panel set [-] (+1 or -1).
    far_ratio : float, default=5.0
        Distance-to-diameter ratio of the far-field transition.
    device : optional
        CUDA device (for example ``"cuda:0"``). None selects the current
        CUDA device.
    dtype : optional
        Arithmetic of the kernel: ``"float32"`` or ``"float64"`` (also as
        torch or numpy dtypes). None reads the inputs.
    out_dtype : optional
        Dtype of the output. None keeps the kernel precision. A different
        dtype (for example float64 arithmetic and a float32 output) rounds
        blocks of rows; only one block of the kernel precision is kept.
    block_rows : int or None, optional
        Rows of one block [-] when *out_dtype* differs from the kernel
        precision. None uses blocks of about 64 MiB.

    Returns
    -------
    torch.Tensor
        Doublet potential sum [-] on the CUDA device with shape (P, M).
    """
    setup = _PairSetup(points, panels_a, panels_b, None, device, dtype)
    return _doublet_pair(setup, sign, far_ratio, out_dtype, block_rows)


def doublet_pair_matvec_warp(
    points,
    panels_a,
    panels_b,
    sign: float,
    x,
    far_ratio: float = 5.0,
    device=None,
    block_rows: int | None = None,
):
    """Compute ``(C(points, panels_a) + sign * C(points, panels_b)) @ x`` in float64 on a CUDA GPU.

    The doublet pair kernel runs in float64 on blocks of target rows. Each
    block is multiplied by *x* at once and then released, so the device
    holds one float64 block (about :data:`BLOCK_BYTES`) and never the
    full matrix. The matrix entries are the same as those of
    :func:`doublet_pair_matrix_warp` with float64 arithmetic. When a
    float32 assembly of the same arrays kept its float64 blocks (see the
    module notes), the product uses them in the same order and runs no
    kernel.

    Parameters
    ----------
    points : array_like
        Target coordinates with shape (P, 3) in m.
    panels_a : array_like
        Panel corner coordinates with shape (M, 4, 3) in m.
    panels_b : array_like or None
        Second panel set with shape (M, 4, 3) in m, or None.
    sign : float
        Factor of the second panel set [-] (+1 or -1).
    x : torch.Tensor
        Doublet strengths with shape (M, K) in m^2/s on the CUDA device.
        They are converted to float64.
    far_ratio : float, default=5.0
        Distance-to-diameter ratio of the far-field transition.
    device : optional
        CUDA device. None selects the current CUDA device.
    block_rows : int or None, optional
        Rows of one block [-]. None uses blocks of about 64 MiB.

    Returns
    -------
    torch.Tensor
        Product with shape (P, K) in float64 on the CUDA device, in m^2/s.
    """
    import torch
    import warp as wp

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
    kernel = setup.kernels["doublet_pair"]
    use_far = 0 if np.isinf(far_ratio) else 1
    tail = [1 if setup.has_b else 0, float(sign), float(far_ratio), use_far]
    geo = _doublet_args(setup.geom_a) + _doublet_args(setup.geom_b)
    rows = int(block_rows) if block_rows is not None else max(1, BLOCK_BYTES // (n_m * 8))
    rows = max(1, min(rows, n_p))
    blocks = _find_matrix(setup, sign, far_ratio, rows)
    if blocks is not None:
        # The kept float64 blocks of the assembly: the same products in the same order.
        for block, r0 in zip(blocks, range(0, n_p, rows)):
            out[r0:min(r0 + rows, n_p)] = block @ x64
        return out.reshape(-1) if squeeze else out
    w_block = wp.empty((rows, n_m), dtype=wp.float64, device=setup.dev_str)
    block_t = wp.to_torch(w_block)
    for r0 in range(0, n_p, rows):
        r1 = min(r0 + rows, n_p)
        wp.launch(kernel, dim=(r1 - r0, n_m), inputs=[setup.w_pts, r0, *geo, *tail, w_block],
                  device=setup.dev_str)
        wp.synchronize()
        out[r0:r1] = block_t[: r1 - r0] @ x64
        torch.cuda.synchronize(setup.dev)
    del block_t, w_block
    return out.reshape(-1) if squeeze else out


def source_pair_rhs_warp(
    points,
    panels_a,
    panels_b,
    sign: float,
    sigma,
    far_ratio: float = 5.0,
    device=None,
    dtype=None,
):
    """Compute ``(B(points, panels_a) + sign * B(points, panels_b)) @ sigma`` on a CUDA GPU.

    Same results as :func:`ventorum.panel3d.kernels.source_pair_rhs` to
    round-off. One GPU thread sums one target over a chunk of panels;
    a reduction over the chunks follows. The source matrix is never
    stored.

    Parameters
    ----------
    points : array_like
        Target coordinates with shape (P, 3) in m.
    panels_a : array_like
        Panel corner coordinates with shape (M, 4, 3) in m.
    panels_b : array_like or None
        Second panel set with shape (M, 4, 3) in m, or None.
    sign : float
        Factor of the second panel set [-] (+1 or -1).
    sigma : array_like
        Source strengths with shape (M, K), K at most 6, or (M,) in m/s.
    far_ratio : float, default=5.0
        Distance-to-diameter ratio of the far-field transition.
    device : optional
        CUDA device. None selects the current CUDA device.
    dtype : optional
        Arithmetic of the kernel. None reads the inputs.

    Returns
    -------
    torch.Tensor
        Source potentials on the CUDA device with shape (P, K), or (P,)
        for a one-dimensional *sigma*, in m^2/s.
    """
    setup = _PairSetup(points, panels_a, panels_b, sigma, device, dtype)
    return _source_pair(setup, sign, far_ratio)


def source_rhs_warp(points, panels, sigma, far_ratio: float = 5.0, device=None, dtype=None):
    """Compute ``B(points, panels) @ sigma`` on a CUDA GPU.

    Same results as :func:`ventorum.panel3d.kernels.source_rhs` to
    round-off (see :func:`source_pair_rhs_warp`).

    Parameters
    ----------
    points : array_like
        Target coordinates with shape (P, 3) in m.
    panels : array_like
        Panel corner coordinates with shape (M, 4, 3) in m.
    sigma : array_like
        Source strengths with shape (M, K), K at most 6, or (M,) in m/s.
    far_ratio : float, default=5.0
        Distance-to-diameter ratio of the far-field transition.
    device : optional
        CUDA device. None selects the current CUDA device.
    dtype : optional
        Arithmetic of the kernel. None reads the inputs.

    Returns
    -------
    torch.Tensor
        Source potentials on the CUDA device with shape (P, K), or (P,),
        in m^2/s.
    """
    return source_pair_rhs_warp(points, panels, None, 1.0, sigma, far_ratio=far_ratio, device=device,
                                dtype=dtype)


def pair_system_warp(
    points,
    panels_a,
    panels_b,
    sign: float,
    sigma,
    far_ratio: float = 5.0,
    device=None,
    dtype=None,
    out_dtype=None,
    block_rows: int | None = None,
):
    """Compute the doublet pair matrix and the source pair right-hand sides on a CUDA GPU.

    Same results as :func:`ventorum.panel3d.kernels.pair_system` to
    round-off. The geometry of both panel sets goes to the device once.

    Parameters
    ----------
    points : array_like
        Target coordinates with shape (P, 3) in m.
    panels_a : array_like
        Panel corner coordinates with shape (M, 4, 3) in m.
    panels_b : array_like or None
        Second panel set with shape (M, 4, 3) in m, or None.
    sign : float
        Factor of the second panel set [-] (+1 or -1).
    sigma : array_like
        Source strengths with shape (M, K), K at most 6, or (M,) in m/s.
    far_ratio : float, default=5.0
        Distance-to-diameter ratio of the far-field transition.
    device : optional
        CUDA device. None selects the current CUDA device.
    dtype : optional
        Arithmetic of the kernels. None reads the inputs.
    out_dtype : optional
        Dtype of the doublet matrix (see :func:`doublet_pair_matrix_warp`).
        The right-hand sides keep the kernel precision.
    block_rows : int or None, optional
        Rows of one block of the doublet matrix [-] (see
        :func:`doublet_pair_matrix_warp`).

    Returns
    -------
    tuple of torch.Tensor
        (C, R) on the CUDA device: C with shape (P, M) [-] and R with
        shape (P, K) in m^2/s.
    """
    setup = _PairSetup(points, panels_a, panels_b, sigma, device, dtype)
    return (_doublet_pair(setup, sign, far_ratio, out_dtype, block_rows),
            _source_pair(setup, sign, far_ratio))
