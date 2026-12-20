# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Compiled (Numba) versions of the 3D panel kernels of :mod:`ventorum.panel3d.kernels`.

The functions here compute the same quantities as the numpy reference
kernels, with the same formulas and the same branches: planar projection of
the corners, the van Oosterom and Strackee solid angle of the two panel
triangles, the body-side limit in the on-plane band, the analytic edge sums,
the vortex-ring velocity of the doublet, and the far-field multipole
expansions about the area centroid (area and second moments of area)
beyond ``far_ratio`` panel diameters. The outer loop runs in parallel
(``prange``) over the target points, or over blocks of target points in
the pair kernels, and no temporary array of target-panel pairs is built.
The numpy kernels stay the reference: the tests require both paths to
agree to round-off.

The pair kernels (:func:`doublet_pair_matrix_numba`,
:func:`source_pair_rhs_numba`, :func:`pair_system_numba`) evaluate a panel
and its mirror (or image) for the same target in one pass. They return the
parity system ``C_a + sign * C_b`` and the source right-hand sides
``(B_a + sign * B_b) @ sigma`` without storing the separate matrices or
the source matrix. They run in parallel over blocks of target points. In
a block, the kernel loads the scalars of each panel once and decides the
far-field branch of a pair once for the source and the doublet
potential. The block size follows from the number of targets and the
Numba thread count, so that a call with few targets also gives work to
all threads. Each target has its own sums, so the block size does not
change the results.

As in the reference, the computation runs in float64 and the outputs take
the dtype of the inputs. For float32 inputs the local band uses the nearest
edge distance and a floor for coordinate round-off. See
:func:`ventorum.panel3d.kernels._local_band_factor`. The velocities are the gradient
of the potential, V = +grad(Phi).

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

import math

import numpy as np

from ventorum.panel3d import kernels
from ventorum.panel3d.kernels import (
    _BAND32,
    _CORNER_ULP_FACTOR,
    _DEGENERATE_EDGE,
    _EPS64,
    _PLANE_TOL_FACTOR,
    _angle_cancellation_ratio,
    _input_eps,
)

try:
    from numba import get_num_threads, njit, prange

    HAVE_NUMBA = True
except ImportError:  # pragma: no cover - numba is an allowed dependency
    HAVE_NUMBA = False

__all__ = [
    "add_to_fortran_numba",
    "copy_to_fortran_numba",
    "source_velocity_numba",
    "doublet_velocity_numba",
    "influence_matrices_numba",
    "doublet_pair_matrix_numba",
    "doublet_pair_sets_numba",
    "source_rhs_numba",
    "source_pair_rhs_numba",
    "pair_system_numba",
]

_INV_4PI = 1.0 / (4.0 * math.pi)
_FLOOR = 1e-300
_FORTRAN_TILE_SIZE = 64
#: Largest number of targets per block (tile) of the pair kernel. The block
#: keeps the panel scalars in registers and has private accumulators. The
#: block size does not change the results.
_PAIR_TILE = 32
#: Smallest number of target blocks per Numba thread of the pair kernel [-].
_PAIR_TILES_PER_THREAD = 4
#: Cancellation threshold of the float64 triangle solid angle [-].
_ANGLE_RATIO = _angle_cancellation_ratio(np.finfo(np.float64).eps)


if HAVE_NUMBA:

    @njit(cache=True, parallel=True, fastmath=False)
    def _add_to_fortran_nb(a, b, out):
        # Each thread owns column tiles. Both layouts reuse cache within a tile.
        rows, cols = a.shape
        for tile in prange((cols + _FORTRAN_TILE_SIZE - 1) // _FORTRAN_TILE_SIZE):
            j0 = tile * _FORTRAN_TILE_SIZE
            for i0 in range(0, rows, _FORTRAN_TILE_SIZE):
                for i in range(i0, min(i0 + _FORTRAN_TILE_SIZE, rows)):
                    for j in range(j0, min(j0 + _FORTRAN_TILE_SIZE, cols)):
                        out[i, j] = a[i, j] + b[i, j]

    @njit(cache=True, parallel=True, fastmath=False)
    def _copy_to_fortran_nb(a, out):
        # Read and write only a small tile before moving to the next row block.
        rows, cols = a.shape
        for tile in prange((cols + _FORTRAN_TILE_SIZE - 1) // _FORTRAN_TILE_SIZE):
            j0 = tile * _FORTRAN_TILE_SIZE
            for i0 in range(0, rows, _FORTRAN_TILE_SIZE):
                for i in range(i0, min(i0 + _FORTRAN_TILE_SIZE, rows)):
                    for j in range(j0, min(j0 + _FORTRAN_TILE_SIZE, cols)):
                        out[i, j] = a[i, j]

    @njit(cache=True, inline="always")
    def _opposed_angle(num, z, ax, ay, bx, by, cx, cy, ra, rb, rc):
        # Regrouped solid angle of one triangle; ra > 0 off the corners.
        inv = 1.0 / ra
        ux = ax * inv
        uy = ay * inv
        uz = z * inv
        den = ((bx + rb * ux) * (cx + rc * ux)
               + (by + rb * uy) * (cy + rc * uy)
               + (z + rb * uz) * (z + rc * uz))
        return 2.0 * math.atan2(num * inv, den)

    @njit(cache=True, inline="always")
    def _tri_omega(x, y, z, x0, y0, x1, y1, x2, y2, r0, r1, r2):
        # Solid angle of one triangle from the van Oosterom and Strackee formula.
        area2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        num = -area2 * z
        d01 = (x0 - x) * (x1 - x) + (y0 - y) * (y1 - y) + z * z
        d02 = (x0 - x) * (x2 - x) + (y0 - y) * (y2 - y) + z * z
        d12 = (x1 - x) * (x2 - x) + (y1 - y) * (y2 - y) + z * z
        den = r0 * r1 * r2 + d01 * r2 + d02 * r1 + d12 * r0
        if max(abs(num), abs(den)) < _ANGLE_RATIO * r0 * r1 * r2:
            # Regroup at the common corner of the two obtuse angles
            # (see ventorum.panel3d.kernels._opposed_angle).
            if d01 < 0.0 and d02 < 0.0 and d12 >= 0.0:
                return _opposed_angle(num, z, x0 - x, y0 - y, x1 - x, y1 - y, x2 - x, y2 - y, r0, r1, r2)
            if d01 < 0.0 and d12 < 0.0 and d02 >= 0.0:
                return _opposed_angle(num, z, x1 - x, y1 - y, x2 - x, y2 - y, x0 - x, y0 - y, r1, r2, r0)
            if d02 < 0.0 and d12 < 0.0 and d01 >= 0.0:
                return _opposed_angle(num, z, x2 - x, y2 - y, x0 - x, y0 - y, x1 - x, y1 - y, r2, r0, r1)
        return 2.0 * math.atan2(num, den)

    @njit(cache=True, inline="always")
    def _plane_winding(x, y, xl, yl, elen, act, tol):
        # Body-side limit in the on-plane band: in-plane angle of the panel.
        total = 0.0
        for k in range(4):
            active = act[k] if tol.size == 2 else elen[k] > tol[8]
            if active:
                kn = k + 1 if k < 3 else 0
                ax = xl[k] - x
                ay = yl[k] - y
                bx = xl[kn] - x
                by = yl[kn] - y
                cr = ax * by - ay * bx
                dt = ax * bx + ay * by
                if tol.size == 2:
                    ra = math.hypot(ax, ay)
                    rb = math.hypot(bx, by)
                    on_edge = (abs(cr) <= tol[0] * elen[k] and dt <= 0.0) or ra <= tol[0] or rb <= tol[0]
                else:
                    vertex, midpoint = tol[2], tol[3]
                    at_a = abs(ax) <= vertex and abs(ay) <= vertex
                    at_b = abs(bx) <= vertex and abs(by) <= vertex
                    on_edge = at_a or at_b
                    bound = tol[4 + k]
                    if abs(ax + bx) <= 2 * midpoint and abs(ay + by) <= 2 * midpoint:
                        bound *= _PLANE_TOL_FACTOR / 2
                    bound = max(bound, vertex * elen[k])
                    if not on_edge and abs(cr) <= bound and dt <= 0.0:
                        return math.pi
                if not on_edge:
                    total += math.atan2(cr, dt)
        return total

    @njit(cache=True, inline="always")
    def _near_edge(x, y, height, xl, yl, elen, local_tiny):
        # Compare the distance to each finite segment with height / (32 eps).
        radius = height / _BAND32
        for k in range(4):
            if elen[k] > local_tiny:
                kn = k + 1 if k < 3 else 0
                ax, ay = xl[k] - x, yl[k] - y
                bx, by = xl[kn] - x, yl[kn] - y
                end_sq = min(ax * ax + ay * ay, bx * bx + by * by)
                if end_sq < radius * radius:
                    return True
                if ax * bx + ay * by <= end_sq and abs(ax * by - ay * bx) < radius * elen[k]:
                    return True
        return False

    @njit(cache=True, inline="always")
    def _solid_angle(x, y, z, xl, yl, elen, act, tol):
        # Solid angle of the panel: triangles (0, 1, 2) and (0, 2, 3).
        # In the on-plane band the body-side limit holds.
        if abs(z) <= tol[0]:
            if tol.size == 2 or abs(z) <= tol[1] or not _near_edge(x, y, abs(z), xl, yl, elen, tol[8]):
                return _plane_winding(x, y, xl, yl, elen, act, tol)
        r0 = math.sqrt((x - xl[0]) ** 2 + (y - yl[0]) ** 2 + z * z)
        r1 = math.sqrt((x - xl[1]) ** 2 + (y - yl[1]) ** 2 + z * z)
        r2 = math.sqrt((x - xl[2]) ** 2 + (y - yl[2]) ** 2 + z * z)
        r3 = math.sqrt((x - xl[3]) ** 2 + (y - yl[3]) ** 2 + z * z)
        om = _tri_omega(x, y, z, xl[0], yl[0], xl[1], yl[1], xl[2], yl[2], r0, r1, r2)
        if act[2] and act[3]:
            om += _tri_omega(x, y, z, xl[0], yl[0], xl[2], yl[2], xl[3], yl[3], r0, r2, r3)
        return om

    @njit(cache=True, inline="always")
    def _geom_row(pan, cen, nor, lax, maxis, xl, yl, dx, dy, elen, act, cor, fc, qm, eps):
        # Geometry of one panel: frame, projection, edges, area, diameter,
        # area centroid fc and second moments of area qm (xx, xy, yy) about
        # fc. Same steps as the reference precompute. Returns (area,
        # diameter, tol).
        diam = 0.0
        for a in range(4):
            for b in range(a + 1, 4):
                dd = math.sqrt((pan[a, 0] - pan[b, 0]) ** 2 + (pan[a, 1] - pan[b, 1]) ** 2
                               + (pan[a, 2] - pan[b, 2]) ** 2)
                if dd > diam:
                    diam = dd
        scale = 0.0
        for a in range(4):
            for c in range(3):
                if abs(pan[a, c]) > scale:
                    scale = abs(pan[a, c])
        tiny = max(_DEGENERATE_EDGE * diam, _CORNER_ULP_FACTOR * eps * scale)
        d13x = pan[2, 0] - pan[0, 0]
        d13y = pan[2, 1] - pan[0, 1]
        d13z = pan[2, 2] - pan[0, 2]
        d24x = pan[3, 0] - pan[1, 0]
        d24y = pan[3, 1] - pan[1, 1]
        d24z = pan[3, 2] - pan[1, 2]
        nrx = d13y * d24z - d13z * d24y
        nry = d13z * d24x - d13x * d24z
        nrz = d13x * d24y - d13y * d24x
        nn = math.sqrt(nrx * nrx + nry * nry + nrz * nrz)
        area = 0.5 * nn
        inv = 1.0 / (nn if nn > _FLOOR else _FLOOR)
        nor[0] = nrx * inv
        nor[1] = nry * inv
        nor[2] = nrz * inv
        pax = 0.25 * (pan[0, 0] + pan[1, 0] + pan[2, 0] + pan[3, 0])
        pay = 0.25 * (pan[0, 1] + pan[1, 1] + pan[2, 1] + pan[3, 1])
        paz = 0.25 * (pan[0, 2] + pan[1, 2] + pan[2, 2] + pan[3, 2])
        for k in range(4):
            dist = (pan[k, 0] - pax) * nor[0] + (pan[k, 1] - pay) * nor[1] + (pan[k, 2] - paz) * nor[2]
            cor[k, 0] = pan[k, 0] - dist * nor[0]
            cor[k, 1] = pan[k, 1] - dist * nor[1]
            cor[k, 2] = pan[k, 2] - dist * nor[2]
        t43 = math.sqrt((pan[3, 0] - pan[2, 0]) ** 2 + (pan[3, 1] - pan[2, 1]) ** 2
                        + (pan[3, 2] - pan[2, 2]) ** 2)
        if t43 <= tiny:
            cen[0] = (cor[0, 0] + cor[1, 0] + cor[2, 0]) / 3.0
            cen[1] = (cor[0, 1] + cor[1, 1] + cor[2, 1]) / 3.0
            cen[2] = (cor[0, 2] + cor[1, 2] + cor[2, 2]) / 3.0
        else:
            cen[0] = 0.25 * (cor[0, 0] + cor[1, 0] + cor[2, 0] + cor[3, 0])
            cen[1] = 0.25 * (cor[0, 1] + cor[1, 1] + cor[2, 1] + cor[3, 1])
            cen[2] = 0.25 * (cor[0, 2] + cor[1, 2] + cor[2, 2] + cor[3, 2])
        v12x = cor[1, 0] - cor[0, 0]
        v12y = cor[1, 1] - cor[0, 1]
        v12z = cor[1, 2] - cor[0, 2]
        l12 = math.sqrt(v12x * v12x + v12y * v12y + v12z * v12z)
        v13x = cor[2, 0] - cor[0, 0]
        v13y = cor[2, 1] - cor[0, 1]
        v13z = cor[2, 2] - cor[0, 2]
        l13 = math.sqrt(v13x * v13x + v13y * v13y + v13z * v13z)
        if l12 <= tiny:
            lrx, lry, lrz, ln = v13x, v13y, v13z, l13
        else:
            lrx, lry, lrz, ln = v12x, v12y, v12z, l12
        linv = 1.0 / (ln if ln > _FLOOR else _FLOOR)
        lax[0] = lrx * linv
        lax[1] = lry * linv
        lax[2] = lrz * linv
        maxis[0] = nor[1] * lax[2] - nor[2] * lax[1]
        maxis[1] = nor[2] * lax[0] - nor[0] * lax[2]
        maxis[2] = nor[0] * lax[1] - nor[1] * lax[0]
        for k in range(4):
            ddx = cor[k, 0] - cen[0]
            ddy = cor[k, 1] - cen[1]
            ddz = cor[k, 2] - cen[2]
            xl[k] = ddx * lax[0] + ddy * lax[1] + ddz * lax[2]
            yl[k] = ddx * maxis[0] + ddy * maxis[1] + ddz * maxis[2]
        for k in range(4):
            kn = k + 1 if k < 3 else 0
            dx[k] = xl[kn] - xl[k]
            dy[k] = yl[kn] - yl[k]
            elen[k] = math.hypot(dx[k], dy[k])
            act[k] = elen[k] > tiny
        cnorm = math.sqrt(cen[0] * cen[0] + cen[1] * cen[1] + cen[2] * cen[2])
        tol = _PLANE_TOL_FACTOR * eps * (cnorm + diam)
        # Area centroid and second moments of area (polygon formulas).
        a2 = 0.0
        sx = 0.0
        sy = 0.0
        sxx = 0.0
        syy = 0.0
        sxy = 0.0
        for k in range(4):
            kn = k + 1 if k < 3 else 0
            cr = xl[k] * yl[kn] - xl[kn] * yl[k]
            a2 += cr
            sx += (xl[k] + xl[kn]) * cr
            sy += (yl[k] + yl[kn]) * cr
            sxx += (xl[k] * xl[k] + xl[k] * xl[kn] + xl[kn] * xl[kn]) * cr
            syy += (yl[k] * yl[k] + yl[k] * yl[kn] + yl[kn] * yl[kn]) * cr
            sxy += (xl[k] * yl[kn] + 2.0 * xl[k] * yl[k] + 2.0 * xl[kn] * yl[kn] + xl[kn] * yl[k]) * cr
        a_poly = 0.5 * a2
        a_inv = 1.0 / (a_poly if abs(a_poly) > 0.0 else 1.0)
        cx = sx * a_inv / 6.0
        cy = sy * a_inv / 6.0
        sgn = 1.0 if a_poly > 0.0 else (-1.0 if a_poly < 0.0 else 0.0)
        qm[0] = sgn * (sxx / 12.0 - a_poly * cx * cx)
        qm[1] = sgn * (sxy / 24.0 - a_poly * cx * cy)
        qm[2] = sgn * (syy / 12.0 - a_poly * cy * cy)
        for c in range(3):
            fc[c] = cen[c] + cx * lax[c] + cy * maxis[c]
        return area, diam, tol

    @njit(cache=True, inline="always")
    def _far_distance(tx, ty, tz, fc):
        # Distance of a target from the expansion centre (area centroid) in m.
        rx = tx - fc[0]
        ry = ty - fc[1]
        rz = tz - fc[2]
        return math.sqrt(rx * rx + ry * ry + rz * rz)

    @njit(cache=True, inline="always")
    def _far_frame(tx, ty, tz, fc, qm, nor, lax, maxis):
        # Far-field frame of one pair: R from the area centroid, its length,
        # the local coordinates and the second-moment scalars a and q.
        rx = tx - fc[0]
        ry = ty - fc[1]
        rz = tz - fc[2]
        r = math.sqrt(rx * rx + ry * ry + rz * rz)
        r = r if r > _FLOOR else _FLOOR
        x = rx * lax[0] + ry * lax[1] + rz * lax[2]
        y = rx * maxis[0] + ry * maxis[1] + rz * maxis[2]
        z = rx * nor[0] + ry * nor[1] + rz * nor[2]
        a = qm[0] * x * x + 2.0 * qm[1] * x * y + qm[2] * y * y
        q = qm[0] + qm[2]
        return rx, ry, rz, r, x, y, z, a, q

    @njit(cache=True, inline="always")
    def _far_b(tx, ty, tz, fc, qm, nor, lax, maxis, area):
        # Far-field source potential: monopole and second moments.
        rx, ry, rz, r, x, y, z, a, q = _far_frame(tx, ty, tz, fc, qm, nor, lax, maxis)
        inv_r2 = 1.0 / (r * r)
        t = (1.5 * a * inv_r2 - 0.5 * q) / (r * r * r)
        return -_INV_4PI * (area / r + t)

    @njit(cache=True, inline="always")
    def _far_c(tx, ty, tz, fc, qm, nor, lax, maxis, area):
        # Far-field doublet potential: point doublet and second moments.
        rx, ry, rz, r, x, y, z, a, q = _far_frame(tx, ty, tz, fc, qm, nor, lax, maxis)
        inv_r2 = 1.0 / (r * r)
        r3 = r * r * r
        f = (1.5 * q - 7.5 * a * inv_r2) * inv_r2 / r3
        return _INV_4PI * z * (f - area / r3)

    @njit(cache=True, inline="always")
    def _edge_log(x, y, z, xa, ya, xb, yb, dk):
        # Edge logarithm ln((ra + rb + dk) / (ra + rb - dk)) without cancellation.
        ax = xa - x
        ay = ya - y
        bx = xb - x
        by = yb - y
        z2 = z * z
        ra = math.sqrt(ax * ax + ay * ay + z2)
        rb = math.sqrt(bx * bx + by * by + z2)
        dot = ax * bx + ay * by + z2
        rr = ra * rb
        if dot >= 0.0:
            s = rr + dot
        else:
            cr = ax * by - ay * bx
            dd = rr - dot
            s = (cr * cr + z2 * dk * dk) / (dd if dd > _FLOOR else _FLOOR)
        if s > 0.0:
            return 2.0 * math.log(ra + rb + dk) - math.log(2.0 * s)
        return 0.0

    @njit(cache=True, inline="always")
    def _pair_bc(tx, ty, tz, cen, fc, qm, nor, lax, maxis, xl, yl, dx, dy, elen, act, area, diam,
                 tol, far_ratio, use_far):
        # Source (B) and doublet (C) potentials of one target-panel pair.
        if use_far and _far_distance(tx, ty, tz, fc) > far_ratio * diam:
            b = _far_b(tx, ty, tz, fc, qm, nor, lax, maxis, area)
            c = _far_c(tx, ty, tz, fc, qm, nor, lax, maxis, area)
            return b, c
        rx = tx - cen[0]
        ry = ty - cen[1]
        rz = tz - cen[2]
        x = rx * lax[0] + ry * lax[1] + rz * lax[2]
        y = rx * maxis[0] + ry * maxis[1] + rz * maxis[2]
        z = rx * nor[0] + ry * nor[1] + rz * nor[2]
        om = _solid_angle(x, y, z, xl, yl, elen, act, tol)
        s = 0.0
        for k in range(4):
            if act[k]:
                kn = k + 1 if k < 3 else 0
                dk = elen[k]
                dk_safe = dk if dk > _FLOOR else _FLOOR
                lk = _edge_log(x, y, z, xl[k], yl[k], xl[kn], yl[kn], dk)
                rperp = ((x - xl[k]) * dy[k] - (y - yl[k]) * dx[k]) / dk_safe
                s += rperp * lk
        b = _INV_4PI * (s - z * om)
        c = _INV_4PI * om
        return b, c

    @njit(cache=True, inline="always")
    def _pair_source_vel(tx, ty, tz, cen, fc, qm, nor, lax, maxis, xl, yl, dx, dy, elen, act, area,
                         diam, tol, far_ratio, use_far):
        # Induced velocity (+grad Phi) per unit source strength of one pair in m/s.
        if use_far and _far_distance(tx, ty, tz, fc) > far_ratio * diam:
            rx, ry, rz, r, x, y, z, a, q = _far_frame(tx, ty, tz, fc, qm, nor, lax, maxis)
            inv_r2 = 1.0 / (r * r)
            r3 = r * r * r
            r5 = r3 * r * r
            qrx = qm[0] * x + qm[1] * y
            qry = qm[1] * x + qm[2] * y
            radial = area / r3 - (1.5 * q - 7.5 * a * inv_r2) / r5
            cq = 3.0 / r5
            gx = _INV_4PI * (radial * rx - cq * (qrx * lax[0] + qry * maxis[0]))
            gy = _INV_4PI * (radial * ry - cq * (qrx * lax[1] + qry * maxis[1]))
            gz = _INV_4PI * (radial * rz - cq * (qrx * lax[2] + qry * maxis[2]))
            return gx, gy, gz
        rx = tx - cen[0]
        ry = ty - cen[1]
        rz = tz - cen[2]
        x = rx * lax[0] + ry * lax[1] + rz * lax[2]
        y = rx * maxis[0] + ry * maxis[1] + rz * maxis[2]
        z = rx * nor[0] + ry * nor[1] + rz * nor[2]
        om = _solid_angle(x, y, z, xl, yl, elen, act, tol)
        svx = 0.0
        svy = 0.0
        for k in range(4):
            if act[k]:
                kn = k + 1 if k < 3 else 0
                dk = elen[k]
                inv_dk = 1.0 / (dk if dk > _FLOOR else _FLOOR)
                lk = _edge_log(x, y, z, xl[k], yl[k], xl[kn], yl[kn], dk)
                svx += dy[k] * inv_dk * lk
                svy += -dx[k] * inv_dk * lk
        vx = _INV_4PI * svx
        vy = _INV_4PI * svy
        vz = -_INV_4PI * om
        gx = vx * lax[0] + vy * maxis[0] + vz * nor[0]
        gy = vx * lax[1] + vy * maxis[1] + vz * nor[1]
        gz = vx * lax[2] + vy * maxis[2] + vz * nor[2]
        return gx, gy, gz

    @njit(cache=True, inline="always")
    def _seg_vel(tx, ty, tz, sax, say, saz, eax, eay, eaz, tol):
        # Biot-Savart velocity of one straight vortex segment with unit circulation.
        r1x = tx - sax
        r1y = ty - say
        r1z = tz - saz
        r2x = tx - eax
        r2y = ty - eay
        r2z = tz - eaz
        r0x = eax - sax
        r0y = eay - say
        r0z = eaz - saz
        cx = r1y * r2z - r1z * r2y
        cy = r1z * r2x - r1x * r2z
        cz = r1x * r2y - r1y * r2x
        cr2 = cx * cx + cy * cy + cz * cz
        n1 = math.sqrt(r1x * r1x + r1y * r1y + r1z * r1z)
        n2 = math.sqrt(r2x * r2x + r2y * r2y + r2z * r2z)
        dot = r1x * r2x + r1y * r2y + r1z * r2z
        nn = n1 * n2
        r0_sq = r0x * r0x + r0y * r0y + r0z * r0z
        if n1 <= tol or n2 <= tol:
            return 0.0, 0.0, 0.0
        if dot < 0.0 and cr2 <= tol * tol * r0_sq:
            return 0.0, 0.0, 0.0
        if dot >= 0.0:
            den = nn + dot
        else:
            dd = nn - dot
            den = cr2 / (dd if dd > _FLOOR else _FLOOR)
        q = nn * den
        if not q > 0.0:
            return 0.0, 0.0, 0.0
        f = _INV_4PI * (n1 + n2) / q
        if not math.isfinite(f):
            return 0.0, 0.0, 0.0
        return cx * f, cy * f, cz * f

    @njit(cache=True, inline="always")
    def _pair_doublet_vel(tx, ty, tz, fc, qm, nor, lax, maxis, act, cor, area, diam, tol, far_ratio,
                          use_far):
        # Induced velocity (+grad Phi) per unit doublet strength of one pair in m/s.
        if use_far and _far_distance(tx, ty, tz, fc) > far_ratio * diam:
            rx, ry, rz, r, x, y, z, a, q = _far_frame(tx, ty, tz, fc, qm, nor, lax, maxis)
            inv_r2 = 1.0 / (r * r)
            r3 = r * r * r
            r5 = r3 * r * r
            r7 = r5 * r * r
            qrx = qm[0] * x + qm[1] * y
            qry = qm[1] * x + qm[2] * y
            c_n = (1.5 * q - 7.5 * a * inv_r2) / r5 - area / r3
            c_r = z * ((52.5 * a * inv_r2 - 7.5 * q) / r7 + 3.0 * area / r5)
            c_q = -15.0 * z / r7
            gx = _INV_4PI * (c_n * nor[0] + c_r * rx + c_q * (qrx * lax[0] + qry * maxis[0]))
            gy = _INV_4PI * (c_n * nor[1] + c_r * ry + c_q * (qrx * lax[1] + qry * maxis[1]))
            gz = _INV_4PI * (c_n * nor[2] + c_r * rz + c_q * (qrx * lax[2] + qry * maxis[2]))
            return gx, gy, gz
        ringx = 0.0
        ringy = 0.0
        ringz = 0.0
        for k in range(4):
            if act[k]:
                kn = k + 1 if k < 3 else 0
                sx, sy, sz = _seg_vel(tx, ty, tz, cor[k, 0], cor[k, 1], cor[k, 2],
                                      cor[kn, 0], cor[kn, 1], cor[kn, 2], tol)
                ringx += sx
                ringy += sy
                ringz += sz
        return ringx, ringy, ringz

    @njit(cache=True)
    def _geometry_nb(panels, eps, factor=0.0):
        # Geometry of all panels (serial loop, cheap next to the pair loop).
        nM = panels.shape[0]
        cen = np.empty((nM, 3), dtype=np.float64)
        nor = np.empty((nM, 3), dtype=np.float64)
        lax = np.empty((nM, 3), dtype=np.float64)
        maxis = np.empty((nM, 3), dtype=np.float64)
        xl = np.empty((nM, 4), dtype=np.float64)
        yl = np.empty((nM, 4), dtype=np.float64)
        dx = np.empty((nM, 4), dtype=np.float64)
        dy = np.empty((nM, 4), dtype=np.float64)
        elen = np.empty((nM, 4), dtype=np.float64)
        act = np.empty((nM, 4), dtype=np.bool_)
        cor = np.empty((nM, 4, 3), dtype=np.float64)
        area = np.empty(nM, dtype=np.float64)
        diam = np.empty(nM, dtype=np.float64)
        # Height and point bounds [m], cross product bounds [m^2] and edge cutoff [m].
        tol = np.empty((nM, 9 if factor else 2), dtype=np.float64)
        fc = np.empty((nM, 3), dtype=np.float64)
        qm = np.empty((nM, 3), dtype=np.float64)
        for j in range(nM):
            area[j], diam[j], limit = _geom_row(panels[j], cen[j], nor[j], lax[j], maxis[j], xl[j],
                                                yl[j], dx[j], dy[j], elen[j], act[j], cor[j], fc[j],
                                                qm[j], eps)
            lower = limit
            if factor:
                scale = 0.0
                tol[j, 2] = _PLANE_TOL_FACTOR * _EPS64 * diam[j]
                tol[j, 3] = factor * diam[j]
                tol[j, 8] = _DEGENERATE_EDGE * diam[j]
                for k in range(4):
                    tol[j, 4 + k] = 0.0
                for c in range(3):
                    coord = 0.0
                    span = 0.0
                    for k in range(4):
                        coord = max(coord, abs(panels[j, k, c]))
                        span = max(span, abs(cor[j, k, c] - cen[j, c]))
                    scale += coord * abs(nor[j, c])
                    tol[j, 8] = max(tol[j, 8], _CORNER_ULP_FACTOR * eps * span)
                    # A constant component along the edge has no rounding spread.
                    for k in range(4):
                        if cor[j, (k + 1) % 4, c] != cor[j, k, c]:
                            perp = dx[j, k] * maxis[j, c] - dy[j, k] * lax[j, c]
                            tol[j, 4 + k] += 2.0 * eps * abs(perp) * span
                fixed = limit * (_EPS64 / eps)
                width = factor * area[j] / max(diam[j], _FLOOR)
                lower = max(fixed, 2.0 * eps * scale)
                limit = max(lower, width)
            tol[j, 0], tol[j, 1] = limit, lower
        return cen, nor, lax, maxis, xl, yl, dx, dy, elen, act, cor, area, diam, tol, fc, qm

    @njit(cache=True, parallel=True, fastmath=False)
    def _influence_nb(P, panels, B, C, far_ratio, use_far, eps, factor):
        # Influence matrices: prange over the target points.
        geo = _geometry_nb(panels, eps, factor)
        cen, nor, lax, maxis, xl, yl, dx, dy, elen, act, cor, area, diam, tol, fc, qm = geo
        nM = panels.shape[0]
        for i in prange(P.shape[0]):
            for j in range(nM):
                b, c = _pair_bc(P[i, 0], P[i, 1], P[i, 2], cen[j], fc[j], qm[j], nor[j], lax[j], maxis[j],
                                xl[j], yl[j], dx[j], dy[j], elen[j], act[j], area[j], diam[j],
                                tol[j], far_ratio, use_far)
                B[i, j] = b
                C[i, j] = c

    @njit(cache=True, parallel=True, fastmath=False)
    def _source_vel_nb(P, panels, V, far_ratio, use_far, eps, factor):
        # Source velocities: prange over the target points.
        geo = _geometry_nb(panels, eps, factor)
        cen, nor, lax, maxis, xl, yl, dx, dy, elen, act, cor, area, diam, tol, fc, qm = geo
        nM = panels.shape[0]
        for i in prange(P.shape[0]):
            for j in range(nM):
                gx, gy, gz = _pair_source_vel(P[i, 0], P[i, 1], P[i, 2], cen[j], fc[j], qm[j], nor[j],
                                              lax[j],
                                              maxis[j], xl[j], yl[j], dx[j], dy[j], elen[j], act[j],
                                              area[j], diam[j], tol[j], far_ratio, use_far)
                V[i, j, 0] = gx
                V[i, j, 1] = gy
                V[i, j, 2] = gz

    @njit(cache=True, parallel=True, fastmath=False)
    def _doublet_vel_nb(P, panels, V, far_ratio, use_far, eps):
        # The vortex segments use the original fixed cutoff in both precisions.
        geo = _geometry_nb(panels, eps)
        cen, nor, lax, maxis, xl, yl, dx, dy, elen, act, cor, area, diam, tol, fc, qm = geo
        nM = panels.shape[0]
        for i in prange(P.shape[0]):
            for j in range(nM):
                gx, gy, gz = _pair_doublet_vel(P[i, 0], P[i, 1], P[i, 2], fc[j], qm[j], nor[j], lax[j],
                                               maxis[j], act[j], cor[j], area[j], diam[j], tol[j, 0],
                                               far_ratio, use_far)
                V[i, j, 0] = gx
                V[i, j, 1] = gy
                V[i, j, 2] = gz

    @njit(cache=True, inline="always")
    def _pair_c(tx, ty, tz, cen, fc, qm, nor, lax, maxis, xl, yl, elen, act, area, diam, tol,
                far_ratio, use_far):
        # Doublet (C) potential of one target-panel pair: the same steps as the
        # C part of _pair_bc, without the edge sums of the source potential.
        if use_far and _far_distance(tx, ty, tz, fc) > far_ratio * diam:
            return _far_c(tx, ty, tz, fc, qm, nor, lax, maxis, area)
        rx = tx - cen[0]
        ry = ty - cen[1]
        rz = tz - cen[2]
        x = rx * lax[0] + ry * lax[1] + rz * lax[2]
        y = rx * maxis[0] + ry * maxis[1] + rz * maxis[2]
        z = rx * nor[0] + ry * nor[1] + rz * nor[2]
        om = _solid_angle(x, y, z, xl, yl, elen, act, tol)
        return _INV_4PI * om

    @njit(cache=True, inline="always")
    def _far_pair_bc(tx, ty, tz, fx, fy, fz, q0, q1, q2, n0, n1, n2, l0, l1, l2, m0, m1, m2, area, diam,
                     far_ratio, use_far):
        # Far-field source (b) and doublet (c) potentials of one pair from ONE
        # far frame. The panel scalars come in registers. Returns
        # (is_far, b, c); the near branch stays with the caller. The far
        # test is the same as the test in _pair_bc.
        if not use_far:
            return False, 0.0, 0.0
        rx = tx - fx
        ry = ty - fy
        rz = tz - fz
        r = math.sqrt(rx * rx + ry * ry + rz * rz)
        if r > far_ratio * diam:
            if r < _FLOOR:
                r = _FLOOR
            x = rx * l0 + ry * l1 + rz * l2
            y = rx * m0 + ry * m1 + rz * m2
            z = rx * n0 + ry * n1 + rz * n2
            a = q0 * x * x + 2.0 * q1 * x * y + q2 * y * y
            q = q0 + q2
            inv_r2 = 1.0 / (r * r)
            r3 = r * r * r
            t = (1.5 * a * inv_r2 - 0.5 * q) / (r * r * r)
            b = -_INV_4PI * (area / r + t)
            f = (1.5 * q - 7.5 * a * inv_r2) * inv_r2 / r3
            c = _INV_4PI * z * (f - area / r3)
            return True, b, c
        return False, 0.0, 0.0

    @njit(cache=True, inline="always")
    def _far_pair_c(tx, ty, tz, fx, fy, fz, q0, q1, q2, n0, n1, n2, l0, l1, l2, m0, m1, m2, area, diam,
                    far_ratio, use_far):
        # Far-field doublet potential of one pair from ONE far frame.
        # Returns (is_far, c); the near branch stays with the caller. The
        # far test is the same as the test in _pair_c.
        if not use_far:
            return False, 0.0
        rx = tx - fx
        ry = ty - fy
        rz = tz - fz
        r = math.sqrt(rx * rx + ry * ry + rz * rz)
        if r > far_ratio * diam:
            if r < _FLOOR:
                r = _FLOOR
            x = rx * l0 + ry * l1 + rz * l2
            y = rx * m0 + ry * m1 + rz * m2
            z = rx * n0 + ry * n1 + rz * n2
            a = q0 * x * x + 2.0 * q1 * x * y + q2 * y * y
            q = q0 + q2
            inv_r2 = 1.0 / (r * r)
            r3 = r * r * r
            f = (1.5 * q - 7.5 * a * inv_r2) * inv_r2 / r3
            return True, _INV_4PI * z * (f - area / r3)
        return False, 0.0

    @njit(cache=True, parallel=True, fastmath=False)
    def _pair_nb(P, pan_a, pan_b, sign, has_b, S, C, R, want_c, want_rhs, far_ratio, use_far, eps, factor,
                 tile=_PAIR_TILE):
        # Pair kernel: C = C_a + sign * C_b and R = (B_a + sign * B_b) @ S.
        # prange over blocks (tiles) of targets; each block has private
        # accumulators, so the sums need no atomic additions. The panel
        # scalars load once per block, the far branch of a pair decides
        # once and serves B and C from the same frame. A near pair then
        # calls _pair_bc or _pair_c with use_far False, so that the far
        # test does not run again. With has_b False the second panel set
        # is not read.
        ga = _geometry_nb(pan_a, eps, factor)
        gb = _geometry_nb(pan_b, eps, factor)
        cen_a, nor_a, lax_a, max_a, xl_a, yl_a, dx_a, dy_a, el_a, act_a, cor_a, ar_a, di_a, tol_a = ga[:14]
        cen_b, nor_b, lax_b, max_b, xl_b, yl_b, dx_b, dy_b, el_b, act_b, cor_b, ar_b, di_b, tol_b = gb[:14]
        fc_a, qm_a = ga[14], ga[15]
        fc_b, qm_b = gb[14], gb[15]
        n_points = P.shape[0]
        nM = pan_a.shape[0]
        nK = S.shape[1]
        n_tiles = (n_points + tile - 1) // tile
        for t in prange(n_tiles):
            i0 = t * tile
            i1 = min(i0 + tile, n_points)
            acc = np.zeros((tile, nK), dtype=np.float64)
            for j in range(nM):
                # Scalars of panel a, loaded once per tile.
                fxa = fc_a[j, 0]
                fya = fc_a[j, 1]
                fza = fc_a[j, 2]
                qa0 = qm_a[j, 0]
                qa1 = qm_a[j, 1]
                qa2 = qm_a[j, 2]
                na0 = nor_a[j, 0]
                na1 = nor_a[j, 1]
                na2 = nor_a[j, 2]
                la0 = lax_a[j, 0]
                la1 = lax_a[j, 1]
                la2 = lax_a[j, 2]
                ma0 = max_a[j, 0]
                ma1 = max_a[j, 1]
                ma2 = max_a[j, 2]
                ara = ar_a[j]
                dia = di_a[j]
                # Scalars of panel b. With has_b False the second set is
                # empty: the kernel does not read it, and the zeros are
                # not used.
                fxb = 0.0
                fyb = 0.0
                fzb = 0.0
                qb0 = 0.0
                qb1 = 0.0
                qb2 = 0.0
                nb0 = 0.0
                nb1 = 0.0
                nb2 = 0.0
                lb0 = 0.0
                lb1 = 0.0
                lb2 = 0.0
                mb0 = 0.0
                mb1 = 0.0
                mb2 = 0.0
                arb = 0.0
                dib = 0.0
                if has_b:
                    fxb = fc_b[j, 0]
                    fyb = fc_b[j, 1]
                    fzb = fc_b[j, 2]
                    qb0 = qm_b[j, 0]
                    qb1 = qm_b[j, 1]
                    qb2 = qm_b[j, 2]
                    nb0 = nor_b[j, 0]
                    nb1 = nor_b[j, 1]
                    nb2 = nor_b[j, 2]
                    lb0 = lax_b[j, 0]
                    lb1 = lax_b[j, 1]
                    lb2 = lax_b[j, 2]
                    mb0 = max_b[j, 0]
                    mb1 = max_b[j, 1]
                    mb2 = max_b[j, 2]
                    arb = ar_b[j]
                    dib = di_b[j]
                for i in range(i0, i1):
                    px = P[i, 0]
                    py = P[i, 1]
                    pz = P[i, 2]
                    if want_rhs:
                        far, b, c = _far_pair_bc(px, py, pz, fxa, fya, fza, qa0, qa1, qa2, na0, na1, na2,
                                                 la0, la1, la2, ma0, ma1, ma2, ara, dia, far_ratio, use_far)
                        if not far:
                            b, c = _pair_bc(px, py, pz, cen_a[j], fc_a[j], qm_a[j], nor_a[j], lax_a[j], max_a[j],
                                            xl_a[j], yl_a[j], dx_a[j], dy_a[j], el_a[j], act_a[j], ar_a[j],
                                            di_a[j], tol_a[j], far_ratio, False)
                        if has_b:
                            far2, b2, c2 = _far_pair_bc(px, py, pz, fxb, fyb, fzb, qb0, qb1, qb2, nb0, nb1, nb2,
                                                       lb0, lb1, lb2, mb0, mb1, mb2, arb, dib, far_ratio, use_far)
                            if not far2:
                                b2, c2 = _pair_bc(px, py, pz, cen_b[j], fc_b[j], qm_b[j], nor_b[j], lax_b[j],
                                                 max_b[j], xl_b[j], yl_b[j], dx_b[j], dy_b[j], el_b[j], act_b[j],
                                                 ar_b[j], di_b[j], tol_b[j], far_ratio, False)
                            b = b + sign * b2
                            c = c + sign * c2
                        for k in range(nK):
                            acc[i - i0, k] += b * S[j, k]
                    else:
                        far, c = _far_pair_c(px, py, pz, fxa, fya, fza, qa0, qa1, qa2, na0, na1, na2,
                                             la0, la1, la2, ma0, ma1, ma2, ara, dia, far_ratio, use_far)
                        if not far:
                            c = _pair_c(px, py, pz, cen_a[j], fc_a[j], qm_a[j], nor_a[j], lax_a[j], max_a[j], xl_a[j],
                                        yl_a[j], el_a[j], act_a[j], ar_a[j], di_a[j], tol_a[j], far_ratio,
                                        False)
                        if has_b:
                            far2, c2 = _far_pair_c(px, py, pz, fxb, fyb, fzb, qb0, qb1, qb2, nb0, nb1, nb2,
                                                   lb0, lb1, lb2, mb0, mb1, mb2, arb, dib, far_ratio, use_far)
                            if not far2:
                                c2 = _pair_c(px, py, pz, cen_b[j], fc_b[j], qm_b[j], nor_b[j], lax_b[j], max_b[j],
                                             xl_b[j], yl_b[j], el_b[j], act_b[j], ar_b[j], di_b[j], tol_b[j],
                                             far_ratio, False)
                            c = c + sign * c2
                    if want_c:
                        C[i, j] = c
            if want_rhs:
                for i in range(i0, i1):
                    for k in range(nK):
                        R[i, k] = acc[i - i0, k]

    @njit(cache=True, parallel=True, fastmath=False)
    def _pair_sets_nb(P, panels, n_sets, C, far_ratio, use_far, eps, factor, tile=_PAIR_TILE):
        # Sum of the doublet potentials of n_sets panel sets in one pass:
        # C = C_0 + C_1 + ... + C_{n_sets-1}, added left to right, which is
        # the order of separate pair-kernel calls. panels holds the sets
        # one after the other, shape (n_sets * M, 4, 3), so set s panel j
        # is row s * M + j. prange over blocks (tiles) of targets; the
        # panel scalars load once per tile and set.
        nM = panels.shape[0] // n_sets
        geo = _geometry_nb(panels, eps, factor)
        cen, nor, lax, max_a, xl, yl, dx, dy, el, act, cor, ar, di, tol, fc, qm = geo
        n_points = P.shape[0]
        n_tiles = (n_points + tile - 1) // tile
        for t in prange(n_tiles):
            i0 = t * tile
            i1 = min(i0 + tile, n_points)
            scal = np.empty((n_sets, 17), dtype=np.float64)
            for j in range(nM):
                for s in range(n_sets):
                    idx = s * nM + j
                    scal[s, 0] = fc[idx, 0]
                    scal[s, 1] = fc[idx, 1]
                    scal[s, 2] = fc[idx, 2]
                    scal[s, 3] = qm[idx, 0]
                    scal[s, 4] = qm[idx, 1]
                    scal[s, 5] = qm[idx, 2]
                    scal[s, 6] = nor[idx, 0]
                    scal[s, 7] = nor[idx, 1]
                    scal[s, 8] = nor[idx, 2]
                    scal[s, 9] = lax[idx, 0]
                    scal[s, 10] = lax[idx, 1]
                    scal[s, 11] = lax[idx, 2]
                    scal[s, 12] = max_a[idx, 0]
                    scal[s, 13] = max_a[idx, 1]
                    scal[s, 14] = max_a[idx, 2]
                    scal[s, 15] = ar[idx]
                    scal[s, 16] = di[idx]
                for i in range(i0, i1):
                    px = P[i, 0]
                    py = P[i, 1]
                    pz = P[i, 2]
                    c = 0.0
                    for s in range(n_sets):
                        idx = s * nM + j
                        far, cs = _far_pair_c(px, py, pz, scal[s, 0], scal[s, 1], scal[s, 2],
                                              scal[s, 3], scal[s, 4], scal[s, 5], scal[s, 6],
                                              scal[s, 7], scal[s, 8], scal[s, 9], scal[s, 10],
                                              scal[s, 11], scal[s, 12], scal[s, 13], scal[s, 14],
                                              scal[s, 15], scal[s, 16], far_ratio, use_far)
                        if not far:
                            cs = _pair_c(px, py, pz, cen[idx], fc[idx], qm[idx], nor[idx], lax[idx],
                                         max_a[idx], xl[idx], yl[idx], el[idx], act[idx], ar[idx],
                                         di[idx], tol[idx], far_ratio, False)
                        if s == 0:
                            c = cs
                        else:
                            c = c + cs
                    C[i, j] = c


def _work_arrays(collocation, panels):
    """Return the target dtype, the float64 work arrays and the input epsilon [-]."""
    from ventorum.panel3d.kernels import _triangle_layout

    pts = np.asarray(collocation)
    pans = _triangle_layout(np.asarray(panels))
    target_dtype = np.result_type(pts.dtype, pans.dtype)
    eps = _input_eps(pts, pans)
    return (target_dtype,
            np.ascontiguousarray(pts, dtype=np.float64),
            np.ascontiguousarray(pans, dtype=np.float64),
            eps)


def _require_numba():
    """Raise a clear error when Numba is missing."""
    if not HAVE_NUMBA:
        raise RuntimeError("Numba is not installed, so the Numba panel kernels cannot run.")


def _fortran_input(a, name):
    """Refuse inputs that need a dtype or dimension conversion."""
    if not isinstance(a, np.ndarray) or a.ndim != 2 or a.dtype != np.float64:
        raise ValueError(f"{name} must be a 2D float64 array.")


def _fortran_output(a, out):
    """Allocate or validate a writable Fortran-order float64 work matrix."""
    if out is None:
        return np.empty(a.shape, dtype=np.float64, order="F")
    _fortran_input(out, "out")
    if out.shape != a.shape or not out.flags.f_contiguous or not out.flags.writeable:
        raise ValueError("out must have the input shape and be writable in Fortran order.")
    return out


def add_to_fortran_numba(a: np.ndarray, b: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    """Add two float64 matrices into a Fortran-order work matrix.

    Use square tiles and the current Numba thread setting. Each element
    uses one addition with fastmath disabled, as in the NumPy reference.

    Parameters
    ----------
    a, b : numpy.ndarray
        Two-dimensional float64 arrays of the same shape, in any layout.
        Both arrays must use the same units.
    out : numpy.ndarray or None, optional
        Writable Fortran-order float64 array of the input shape. None
        allocates a new array.

    Returns
    -------
    numpy.ndarray
        Element sums in Fortran order, with the same units as the inputs.

    Raises
    ------
    ValueError
        If a dtype, dimension, shape or output layout is invalid.
    """
    _require_numba()
    _fortran_input(a, "a")
    _fortran_input(b, "b")
    if a.shape != b.shape:
        raise ValueError("a and b must have the same shape.")
    out = _fortran_output(a, out)
    _add_to_fortran_nb(a, b, out)
    return out


def copy_to_fortran_numba(a: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    """Copy a float64 matrix into a Fortran-order work matrix.

    Use square tiles and the current Numba thread setting. Values keep
    their original bit patterns.

    Parameters
    ----------
    a : numpy.ndarray
        Two-dimensional float64 array in any layout, in the input units.
    out : numpy.ndarray or None, optional
        Writable Fortran-order float64 array of the input shape. None
        allocates a new array.

    Returns
    -------
    numpy.ndarray
        Copied values in Fortran order, with the same units as the input.

    Raises
    ------
    ValueError
        If a dtype, dimension, shape or output layout is invalid.
    """
    _require_numba()
    _fortran_input(a, "a")
    out = _fortran_output(a, out)
    _copy_to_fortran_nb(a, out)
    return out


def source_velocity_numba(
    points: np.ndarray,
    panels: np.ndarray,
    far_ratio: float = 5.0,
) -> np.ndarray:
    """Compute induced velocity per unit source strength at target points.

    Same results as :func:`ventorum.panel3d.kernels.source_velocity`,
    in compiled code on the CPU. The velocity is +grad(Phi).

    Parameters
    ----------
    points : numpy.ndarray
        Target coordinates with shape (P, 3) in m.
    panels : numpy.ndarray
        Panel corner coordinates with shape (M, 4, 3) in m.
    far_ratio : float, default=5.0
        Distance-to-diameter ratio beyond which the far-field source expansion is used.
        Setting to numpy.inf forces exact integration everywhere.

    Returns
    -------
    numpy.ndarray
        Induced velocity vectors with shape (P, M, 3) in m/s per unit source
        strength [m/s]. Dtype matches input.
    """
    _require_numba()
    target_dtype, pts, pans, eps = _work_arrays(points, panels)
    out = np.empty((pts.shape[0], pans.shape[0], 3), dtype=np.float64)
    if pts.shape[0] == 0 or pans.shape[0] == 0:
        return out.astype(target_dtype)
    use_far = not np.isinf(far_ratio)
    _source_vel_nb(pts, pans, out, float(far_ratio), use_far, eps, kernels._local_band_factor(eps))
    return out.astype(target_dtype)


def doublet_velocity_numba(
    points: np.ndarray,
    panels: np.ndarray,
    far_ratio: float = 5.0,
) -> np.ndarray:
    """Compute induced velocity per unit doublet strength at target points.

    Same results as :func:`ventorum.panel3d.kernels.doublet_velocity`,
    in compiled code on the CPU. The velocity is +grad(Phi).

    Parameters
    ----------
    points : numpy.ndarray
        Target coordinates with shape (P, 3) in m.
    panels : numpy.ndarray
        Panel corner coordinates with shape (M, 4, 3) in m.
    far_ratio : float, default=5.0
        Distance-to-diameter ratio beyond which the far-field doublet expansion is used.
        Setting to numpy.inf forces exact integration everywhere.

    Returns
    -------
    numpy.ndarray
        Induced velocity vectors with shape (P, M, 3) in m/s per unit doublet
        strength [m^2/s]. Dtype matches input.
    """
    _require_numba()
    target_dtype, pts, pans, eps = _work_arrays(points, panels)
    out = np.empty((pts.shape[0], pans.shape[0], 3), dtype=np.float64)
    if pts.shape[0] == 0 or pans.shape[0] == 0:
        return out.astype(target_dtype)
    use_far = not np.isinf(far_ratio)
    _doublet_vel_nb(pts, pans, out, float(far_ratio), use_far, eps)
    return out.astype(target_dtype)


def influence_matrices_numba(
    collocation: np.ndarray,
    panels: np.ndarray,
    far_ratio: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute aerodynamic influence matrices B and C in compiled code.

    Same results as :func:`ventorum.panel3d.kernels.influence_matrices`,
    in compiled code on the CPU.

    Parameters
    ----------
    collocation : numpy.ndarray
        Collocation point coordinates with shape (P, 3) in m.
    panels : numpy.ndarray
        Panel corner coordinates with shape (M, 4, 3) in m.
    far_ratio : float, default=5.0
        Distance-to-diameter ratio of the far-field transition.

    Returns
    -------
    tuple of numpy.ndarray
        (B, C) where B has shape (P, M) for source potentials and C has shape
        (P, M) for doublet potentials. Dtype matches input.
    """
    _require_numba()
    target_dtype, pts, pans, eps = _work_arrays(collocation, panels)
    mat_b = np.empty((pts.shape[0], pans.shape[0]), dtype=np.float64)
    mat_c = np.empty((pts.shape[0], pans.shape[0]), dtype=np.float64)
    if pts.shape[0] == 0 or pans.shape[0] == 0:
        return mat_b.astype(target_dtype, copy=False), mat_c.astype(target_dtype, copy=False)
    use_far = not np.isinf(far_ratio)
    _influence_nb(pts, pans, mat_b, mat_c, float(far_ratio), use_far, eps, kernels._local_band_factor(eps))
    return mat_b.astype(target_dtype, copy=False), mat_c.astype(target_dtype, copy=False)


def _pair_tile(n_points):
    """Return the number of targets per block of the pair kernel.

    The pair kernel runs in parallel over blocks of targets. A large
    block reuses the panel scalars for more targets. A call with few
    targets needs enough blocks to give work to all Numba threads of the
    calling thread (``numba.get_num_threads()``). The block size is the
    target count divided by ``_PAIR_TILES_PER_THREAD`` blocks per thread,
    rounded up, and limited to the range 1 to ``_PAIR_TILE``. Each target
    has its own sums, so the block size does not change the results.

    Parameters
    ----------
    n_points : int
        Number of target points [-].

    Returns
    -------
    int
        Number of targets per block [-].
    """
    n_blocks = _PAIR_TILES_PER_THREAD * get_num_threads()
    return max(1, min(_PAIR_TILE, -(-n_points // n_blocks)))


def _run_pair_numba(points, panels_a, panels_b, sign, sigma, far_ratio, want_c, want_rhs):
    """Run the compiled pair kernel and return (C, R, target dtype, R dtype)."""
    from ventorum.panel3d.kernels import _pair_inputs, _triangle_layout

    _require_numba()
    target_dtype, pts, pa, pb, sig, flat, rhs_dtype, eps = _pair_inputs(
        points, panels_a, panels_b, sigma if want_rhs else None
    )
    pts = np.ascontiguousarray(pts)
    pa = np.ascontiguousarray(_triangle_layout(pa))
    has_b = pb is not None
    pb = np.ascontiguousarray(_triangle_layout(pb)) if has_b else np.empty((0, 4, 3), dtype=np.float64)
    n_p, n_m = pts.shape[0], pa.shape[0]
    mat = np.empty((n_p, n_m) if want_c else (1, 1), dtype=np.float64)
    if want_rhs:
        sig = np.ascontiguousarray(sig)
        rhs = np.zeros((n_p, sig.shape[1]), dtype=np.float64)
    else:
        sig = np.zeros((1, 0), dtype=np.float64)
        rhs = np.zeros((1, 0), dtype=np.float64)
    if n_p > 0 and n_m > 0:
        use_far = not np.isinf(far_ratio)
        _pair_nb(pts, pa, pb, float(sign), has_b, sig, mat, rhs, bool(want_c), bool(want_rhs),
                 float(far_ratio), use_far, eps, kernels._local_band_factor(eps), _pair_tile(n_p))
    if want_rhs and flat:
        rhs = rhs.reshape(-1)
    return (mat if want_c else None), (rhs if want_rhs else None), target_dtype, rhs_dtype


def doublet_pair_matrix_numba(
    points: np.ndarray,
    panels_a: np.ndarray,
    panels_b: np.ndarray | None,
    sign: float = 1.0,
    far_ratio: float = 5.0,
) -> np.ndarray:
    """Compute ``C(points, panels_a) + sign * C(points, panels_b)`` in compiled code.

    Same results as :func:`ventorum.panel3d.kernels.doublet_pair_matrix`,
    in compiled code on the CPU. Each target evaluates a panel and its
    mirror (or image) in the same pass; the two separate matrices are
    never stored.

    Parameters
    ----------
    points : numpy.ndarray
        Target coordinates with shape (P, 3) in m.
    panels_a : numpy.ndarray
        Panel corner coordinates with shape (M, 4, 3) in m.
    panels_b : numpy.ndarray or None
        Second panel set with shape (M, 4, 3) in m. None gives
        ``C(points, panels_a)``.
    sign : float, default=1.0
        Factor of the second panel set [-] (+1 or -1).
    far_ratio : float, default=5.0
        Distance-to-diameter ratio beyond which the far-field doublet expansion is used.

    Returns
    -------
    numpy.ndarray
        Doublet potential sum [-] with shape (P, M). Dtype matches the inputs.
    """
    mat, _, target_dtype, _ = _run_pair_numba(
        points, panels_a, panels_b, sign, None, far_ratio, True, False
    )
    return mat.astype(target_dtype, copy=False)


def doublet_pair_sets_numba(
    points: np.ndarray,
    panels_sets: list[np.ndarray],
    far_ratio: float = 5.0,
) -> np.ndarray:
    """Sum the doublet potentials of several panel sets in one compiled pass.

    Returns ``C(points, panels_0) + C(points, panels_1) + ...``, added left
    to right. This is the same arithmetic and the same order as separate
    pair-kernel calls, so the result is bit-identical to them. The separate
    matrices are never stored. Use it for a panel set with its symmetry
    mirror, its ground image and the mirror of the image.

    Parameters
    ----------
    points : numpy.ndarray
        Target coordinates with shape (P, 3) in m.
    panels_sets : list of numpy.ndarray
        Panel corner coordinates, each with shape (M, 4, 3) in m. All sets
        must have the same shape.
    far_ratio : float, default=5.0
        Distance-to-diameter ratio beyond which the far-field doublet
        expansion is used.

    Returns
    -------
    numpy.ndarray
        Sum of the doublet potentials [-] with shape (P, M). Dtype matches
        the inputs.

    Raises
    ------
    ValueError
        If the list is empty, a set is not a (M, 4, 3) array, or the sets
        have different shapes.
    """
    _require_numba()
    sets = [np.asarray(p) for p in panels_sets]
    if not sets:
        raise ValueError("Supply at least one panel set.")
    shape = sets[0].shape
    if len(shape) != 3 or shape[1:] != (4, 3):
        raise ValueError(f"Each panel set must have shape (M, 4, 3), got {shape}.")
    for panels in sets[1:]:
        if panels.shape != shape:
            raise ValueError(
                "The panel sets of a stacked pair kernel must have the same shape, "
                f"got {shape} and {panels.shape}."
            )
    pts = np.asarray(points)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points must have shape (P, 3), got {pts.shape}.")
    arrays = [pts, *sets]
    target_dtype = np.result_type(*[a.dtype for a in arrays])
    eps = _input_eps(*arrays)
    pts64 = np.ascontiguousarray(pts, dtype=np.float64)
    flat = np.concatenate(
        [kernels._triangle_layout(p.astype(np.float64, copy=False)) for p in sets], axis=0
    )
    flat = np.ascontiguousarray(flat)
    n_p, n_m = pts64.shape[0], shape[0]
    out = np.empty((n_p, n_m), dtype=np.float64)
    if n_p > 0 and n_m > 0:
        use_far = not np.isinf(far_ratio)
        _pair_sets_nb(pts64, flat, len(sets), out, float(far_ratio), use_far, eps,
                      kernels._local_band_factor(eps), _pair_tile(n_p))
    return out.astype(target_dtype, copy=False)


def source_pair_rhs_numba(
    points: np.ndarray,
    panels_a: np.ndarray,
    panels_b: np.ndarray | None,
    sign: float,
    sigma: np.ndarray,
    far_ratio: float = 5.0,
) -> np.ndarray:
    """Compute ``(B(points, panels_a) + sign * B(points, panels_b)) @ sigma`` in compiled code.

    Same results as :func:`ventorum.panel3d.kernels.source_pair_rhs` to
    round-off (the sum over the panels runs in panel order). The source
    matrix is never stored.

    Parameters
    ----------
    points : numpy.ndarray
        Target coordinates with shape (P, 3) in m.
    panels_a : numpy.ndarray
        Panel corner coordinates with shape (M, 4, 3) in m.
    panels_b : numpy.ndarray or None
        Second panel set with shape (M, 4, 3) in m, or None.
    sign : float
        Factor of the second panel set [-] (+1 or -1).
    sigma : numpy.ndarray
        Source strengths with shape (M, K), K at most 6, or (M,) in m/s.
    far_ratio : float, default=5.0
        Distance-to-diameter ratio beyond which the far-field source expansion is used.

    Returns
    -------
    numpy.ndarray
        Source potentials with shape (P, K), or (P,) for a one-dimensional
        *sigma*, in m^2/s.
    """
    _, rhs, _, rhs_dtype = _run_pair_numba(
        points, panels_a, panels_b, sign, sigma, far_ratio, False, True
    )
    return rhs.astype(rhs_dtype, copy=False)


def source_rhs_numba(
    points: np.ndarray,
    panels: np.ndarray,
    sigma: np.ndarray,
    far_ratio: float = 5.0,
) -> np.ndarray:
    """Compute ``B(points, panels) @ sigma`` in compiled code.

    Same results as :func:`ventorum.panel3d.kernels.source_rhs` to
    round-off. The source matrix is never stored.

    Parameters
    ----------
    points : numpy.ndarray
        Target coordinates with shape (P, 3) in m.
    panels : numpy.ndarray
        Panel corner coordinates with shape (M, 4, 3) in m.
    sigma : numpy.ndarray
        Source strengths with shape (M, K), K at most 6, or (M,) in m/s.
    far_ratio : float, default=5.0
        Distance-to-diameter ratio beyond which the far-field source expansion is used.

    Returns
    -------
    numpy.ndarray
        Source potentials with shape (P, K), or (P,) for a one-dimensional
        *sigma*, in m^2/s.
    """
    return source_pair_rhs_numba(points, panels, None, 1.0, sigma, far_ratio=far_ratio)


def pair_system_numba(
    points: np.ndarray,
    panels_a: np.ndarray,
    panels_b: np.ndarray | None,
    sign: float,
    sigma: np.ndarray,
    far_ratio: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the doublet pair matrix and the source pair right-hand sides in one pass.

    Same results as :func:`ventorum.panel3d.kernels.pair_system` to
    round-off. Each target-panel pair computes the source and the doublet
    potential together (they share the solid angle), so one pass gives
    the system matrix and the right-hand sides of a parity system.

    Parameters
    ----------
    points : numpy.ndarray
        Target coordinates with shape (P, 3) in m.
    panels_a : numpy.ndarray
        Panel corner coordinates with shape (M, 4, 3) in m.
    panels_b : numpy.ndarray or None
        Second panel set with shape (M, 4, 3) in m, or None.
    sign : float
        Factor of the second panel set [-] (+1 or -1).
    sigma : numpy.ndarray
        Source strengths with shape (M, K), K at most 6, or (M,) in m/s.
    far_ratio : float, default=5.0
        Distance-to-diameter ratio of the far-field expansions.

    Returns
    -------
    tuple of numpy.ndarray
        (C, R): C with shape (P, M) [-] is ``C_a + sign * C_b`` and R with
        shape (P, K) in m^2/s is ``(B_a + sign * B_b) @ sigma``.
    """
    mat, rhs, target_dtype, rhs_dtype = _run_pair_numba(
        points, panels_a, panels_b, sign, sigma, far_ratio, True, True
    )
    return mat.astype(target_dtype, copy=False), rhs.astype(rhs_dtype, copy=False)
