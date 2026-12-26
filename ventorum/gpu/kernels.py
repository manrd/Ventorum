# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Fused CUDA kernels of the batched lattice pipelines (NVIDIA Warp).

The kernels compute, for K flight conditions on one lattice in one launch:

* ``tensor``: the velocity per unit circulation of each unknown at each
  evaluation point (the velocity tensor) and its component along a normal
  (the influence matrix);
* ``normal``: the influence matrix only;
* ``induced``: the induced velocity at a set of points for a given
  circulation of every panel;
* ``trefftz``: the normal wash of the 2-D point vortices in the Trefftz plane;
* ``case_te``, ``case_points``, ``trefftz_prep``, ``llt_rhs``: the per-case
  data of a batch (wake-leg data, Trefftz-plane points, right-hand sides) in
  one launch each.

Physics and regularisation are the same as in the reference kernels of
:mod:`ventorum.aero.vortex`: the Biot-Savart law of the bent horseshoe (finite
segments and semi-infinite wake legs), the core radius ``rc`` that acts on
the distance to the finite filament (over the filament the denominators
``|r1 x r2|^2 + rc^2 |r0|^2`` and ``|d x r|^2 + rc^2``; outside it the exact
law times the Scully factor ``D^2 / (D^2 + rc^2)``, with ``D`` the distance
to the nearest end point; see :mod:`ventorum.aero.vortex`), and the
cross-surface core of :class:`ventorum.aero.vortex.Targets`. The ground images
are made inside the kernels from the ground plane of each case (method of
images: the source points are mirrored in the plane, the circulation changes
sign).

Method: Biot-Savart law for straight vortex filaments (Katz, J. and Plotkin,
A., "Low-Speed Aerodynamics", 2nd ed., Cambridge University Press, 2001,
section 2.11; Anderson, J. D., "Fundamentals of Aerodynamics", 5th ed.,
McGraw-Hill, 2011). One GPU thread computes one matrix entry (or one point)
with all its sources, so no tensor of point-source pairs is stored.

The one-row pitch damping uses the Prandtl-Glauert pressure factor
(H. Glauert, 1928), as in :func:`ventorum.aero.loads.compute_loads_batch`.

Precision
---------
Each kernel is made for float32 or float64 (the type ``T``).

* float64: the formulas of the reference kernels.
* float32: three steps keep the digits that plain float32 arithmetic loses
  when the coordinates are large compared with the distances.

  1. A float64 value x is stored as a pair of float32 values (hi, lo) with
     ``x = hi + lo`` to about 1e-15. A difference ``x - y`` is made as
     ``(hi_x - hi_y) + (lo_x - lo_y)``: a float32 subtraction is exact to
     round-off relative to its result, so the difference keeps its digits
     also when x and y are almost equal (Dekker, T. J., "A floating-point
     technique for extending the available precision", Numerische
     Mathematik 18, 1971, pp. 224-242). The point-source vectors use this.
  2. The cross product ``d x r`` and the product ``d . r`` of a wake leg are
     differences of ``d x P``, ``d . P`` (per case and point) and ``d x TE``,
     ``d . TE`` (per case and trailing-edge point), made in float64 per case
     and stored as pairs; ``1 + cos(theta)`` uses a form without
     cancellation. A wake leg near an evaluation point (the wing wake near a
     tail) then keeps its distance to the point.
  3. The cross product ``r1 x r2`` of a bound vortex is
     ``(b - a) x (P - a) = (P - a) x (P - b)``, a compensated float32
     product of the double-float differences ``P - a`` and ``P - b`` made
     from the pairs (error-free transformations TwoSum and TwoProduct with
     FMA; Ogita, T., Rump, S. M. and Oishi, S., "Accurate sum and dot
     product", SIAM J. Sci. Comput. 26(6), 2005, pp. 1955-1988; see
     :mod:`ventorum.gpu.compensated`). A point on the line of the bound
     vortex (the lifting-line control points, the force points of the
     loads) so gives zero to the accuracy of the pairs and not float32
     rounding noise. The legs with a node (a deflected flap) use the same
     product. So do oblique straight legs inside the core, for example
     after the Goethert stretch. The kernel cache computes this part
     once per lattice.

  Sums over many sources use float64 accumulators.

The module needs the ``warp-lang`` package (optional dependency ``gpu``).
"""

# No "from __future__ import annotations": Warp reads the type annotations of the
# kernels at definition time, with the types of the closure (T, vec).
import math
import threading
from types import SimpleNamespace

import warp as wp

from ventorum.gpu.compensated import fma32, fma64, mul32, mul64, pair_cross3, pair_sub3

_INV_4PI = 1.0 / (4.0 * math.pi)
_INV_2PI = 1.0 / (2.0 * math.pi)

# Floors of the denominators and of the squared norms, per type. float64 uses
# the values of the reference kernels; float32 uses a value that is
# representable (1e-300 is zero in float32).
_FLOORS = {"float64": 1e-300, "float32": 1e-30}

_lock = threading.Lock()
_built: dict[tuple[str, bool], SimpleNamespace] = {}


def kernels(precision: str, kinks: bool = True) -> SimpleNamespace:
    """Return the kernels and structs for *precision* (``"float32"`` or ``"float64"``); build them on the first call.

    Warp compiles the kernels on their first launch and keeps the binaries
    in its kernel cache on disk.

    *kinks* False gives the set for a lattice without leg nodes (no source
    with ``kink[s] != 0``, the usual case: no deflected chordwise control
    and no mean-line leg chain). Its horseshoe functions have only the code
    of the straight legs, which is the code that the full set runs for a
    source without a node. The kernels without the node code use fewer
    registers and run faster. The two sets are separate Warp modules with
    their own structs: use the structs of the set that runs the kernels.

    Each set has a second set of influence kernels, ``set.free``, for a
    batch without ground images (``cs.n_img == 0``): ``tensors``,
    ``normals``, ``induced``, ``induced_wakes`` and ``normal_from_table``
    without the code of the images. For such a batch they run the same
    code as the kernels with the images (the images are compile-time
    branches), so they give the same bits and need fewer registers. Both
    sets of kernels use the structs of the set; the other attributes of
    ``free`` are those of the set. Use
    :func:`ventorum.gpu.engine.influence_kernels` to take the kernels of a
    batch.
    """
    key = (precision, bool(kinks))
    with _lock:
        ns = _built.get(key)
        if ns is None:
            if precision not in _FLOORS:
                raise ValueError(f"Unknown precision {precision!r}; use 'float32' or 'float64'.")
            wp.config.log_level = getattr(wp, "LOG_WARNING", wp.config.log_level)
            wp.init()
            ns = _build(precision, bool(kinks))
            _built[key] = ns
        return ns


def _build(precision: str, kinks: bool = True) -> SimpleNamespace:  # noqa: C901 - one closure per kernel type
    T = wp.float64 if precision == "float64" else wp.float32
    vec = wp.vec3d if precision == "float64" else wp.vec3f
    floor = _FLOORS[precision]
    is64 = precision == "float64"
    module = f"ventorum_gpu_{precision}" if kinks else f"ventorum_gpu_{precision}_straight"
    # No adjoint kernels (faster compile, smaller binaries).
    wp.set_module_options({"enable_backward": False}, wp.get_module(module))

    class Sources:
        """The panels as sources (the float32 pair arrays are used only by the float32 kernels)."""

        A: wp.array(dtype=wp.vec3d)      # bound vortex start a [m]
        B: wp.array(dtype=wp.vec3d)      # bound vortex end b [m]
        ATE: wp.array(dtype=wp.vec3d)    # trailing-edge point of the a leg [m]
        BTE: wp.array(dtype=wp.vec3d)    # trailing-edge point of the b leg [m]
        Ah: wp.array(dtype=wp.vec3f)     # a as a float32 pair (high part)
        Al: wp.array(dtype=wp.vec3f)     # a as a float32 pair (low part)
        Bh: wp.array(dtype=wp.vec3f)     # b as a float32 pair (high part)
        Bl: wp.array(dtype=wp.vec3f)     # b as a float32 pair (low part)
        r0b: wp.array(dtype=vec)         # b - a
        r0a: wp.array(dtype=vec)         # a - a_te
        r0t: wp.array(dtype=vec)         # b_te - b
        rc2: wp.array(dtype=T)           # squared core radius [m^2]
        group: wp.array(dtype=wp.int32)  # core group
        # Leg nodes (see ventorum.aero.vortex.HorseshoeSet): the a leg runs
        # a_te -> AK -> a and the b leg b -> BK -> b_te where kink[s] != 0
        # (AK is a_te and BK is b_te on a straight leg of such a strip).
        # n_kink = 0: no source has a node (the arrays are then not read).
        n_kink: int
        kink: wp.array(dtype=wp.int32)
        AK: wp.array(dtype=wp.vec3d)     # node of the a leg [m]
        BK: wp.array(dtype=wp.vec3d)     # node of the b leg [m]
        AKh: wp.array(dtype=wp.vec3f)    # AK as a float32 pair (high part)
        AKl: wp.array(dtype=wp.vec3f)    # AK as a float32 pair (low part)
        BKh: wp.array(dtype=wp.vec3f)    # BK as a float32 pair (high part)
        BKl: wp.array(dtype=wp.vec3f)    # BK as a float32 pair (low part)
        r0ka: wp.array(dtype=vec)        # a - AK
        r0kb: wp.array(dtype=vec)        # BK - b
        r0ta: wp.array(dtype=vec)        # AK - AE
        r0tb: wp.array(dtype=vec)        # BE - BK
        # Leg chains (see ventorum.aero.vortex.HorseshoeSet.leg_next): the
        # aft segments of the own legs end at AE, BE (the trailing edge, or
        # the bound points of the next source where nxt[s] != 0), and the
        # legs continue on the legs of source s + 1. n_chain = 0: no chains
        # (nxt is then not read).
        n_chain: int
        nxt: wp.array(dtype=wp.int32)
        AE: wp.array(dtype=wp.vec3d)     # end of the own a leg [m]
        BE: wp.array(dtype=wp.vec3d)     # end of the own b leg [m]
        AEh: wp.array(dtype=wp.vec3f)    # AE as a float32 pair (high part)
        AEl: wp.array(dtype=wp.vec3f)    # AE as a float32 pair (low part)
        BEh: wp.array(dtype=wp.vec3f)    # BE as a float32 pair (high part)
        BEl: wp.array(dtype=wp.vec3f)    # BE as a float32 pair (low part)

    class Points:
        """Evaluation points (float64 and float32 pair), their normals, and their cross-surface core data."""

        P: wp.array(dtype=wp.vec3d)
        Ph: wp.array(dtype=wp.vec3f)
        Pl: wp.array(dtype=wp.vec3f)
        N: wp.array(dtype=vec)
        group: wp.array(dtype=wp.int32)
        rc2: wp.array(dtype=T)
        use_tg: int

    class Cases:
        """Per-case data: wake direction, ground plane, and the wake-leg data of the float32 kernels.

        The wake-leg data (float32 pairs) are ``d x P`` and ``d . P`` per
        point (K, m), and ``d x TE`` and ``d . TE`` per panel and
        trailing-edge point (K, n, 2), for the real horseshoes and for the
        images (``*_i``); ``Aih``, ``Ail`` are the image points of a (K, n).
        """

        D: wp.array(dtype=vec)
        GK: wp.array(dtype=wp.vec3d)
        GO: wp.array(dtype=wp.float64)
        n_img: int
        dxPh: wp.array2d(dtype=wp.vec3f)
        dxPl: wp.array2d(dtype=wp.vec3f)
        dPh: wp.array2d(dtype=wp.float32)
        dPl: wp.array2d(dtype=wp.float32)
        dxTh: wp.array3d(dtype=wp.vec3f)
        dxTl: wp.array3d(dtype=wp.vec3f)
        dTh: wp.array3d(dtype=wp.float32)
        dTl: wp.array3d(dtype=wp.float32)
        dxPh_i: wp.array2d(dtype=wp.vec3f)
        dxPl_i: wp.array2d(dtype=wp.vec3f)
        dPh_i: wp.array2d(dtype=wp.float32)
        dPl_i: wp.array2d(dtype=wp.float32)
        dxTh_i: wp.array3d(dtype=wp.vec3f)
        dxTl_i: wp.array3d(dtype=wp.vec3f)
        dTh_i: wp.array3d(dtype=wp.float32)
        dTl_i: wp.array3d(dtype=wp.float32)
        Aih: wp.array2d(dtype=wp.vec3f)
        Ail: wp.array2d(dtype=wp.vec3f)

    class Polars:
        """Section polars of the strips of the unknowns (the nonlinear lifting line).

        ``aL0`` is the zero-lift angle [rad] of each strip. ``kind`` is 0 for
        a linear airfoil (``a0``, ``aL0``) and 1 for a
        tabulated polar (table ``tab``): breakpoints ``x`` (padded), their
        count ``npts``, and the cubic pieces of Cl and of dCl/dalpha
        (highest power first; the pieces of the slope have a leading zero).
        """

        kind: wp.array(dtype=wp.int32)
        tab: wp.array(dtype=wp.int32)
        a0: wp.array(dtype=wp.float64)
        aL0: wp.array(dtype=wp.float64)
        cd0: wp.array(dtype=wp.float64)
        cm0: wp.array(dtype=wp.float64)
        x: wp.array2d(dtype=wp.float64)
        npts: wp.array(dtype=wp.int32)
        has_cm: wp.array(dtype=wp.int32)
        ccl: wp.array3d(dtype=wp.float64)
        cdcl: wp.array3d(dtype=wp.float64)
        ccd: wp.array3d(dtype=wp.float64)
        ccm: wp.array3d(dtype=wp.float64)

    # One struct type per precision: the names carry the precision.
    Polars.__name__ = Polars.__qualname__ = f"Polars_{precision}"
    Polars = wp.struct(Polars)
    Sources.__name__ = Sources.__qualname__ = f"Sources_{precision}"
    Points.__name__ = Points.__qualname__ = f"Points_{precision}"
    Cases.__name__ = Cases.__qualname__ = f"Cases_{precision}"
    Sources = wp.struct(Sources)
    Points = wp.struct(Points)
    Cases = wp.struct(Cases)

    @wp.func(module=module)
    def tvec(x: wp.vec3d):
        return vec(T(x[0]), T(x[1]), T(x[2]))

    @wp.func(module=module)
    def rsqrt(x: T):
        # 1 / sqrt(x). float64: a float32 estimate and two Newton steps in
        # float64 (each step doubles the correct bits: 24, 48, 96), which
        # avoids the slow float64 square root and division of GPUs with a low
        # float64 rate; the result is within one or two units in the last
        # place. Outside the float32 range the exact formula is used.
        if wp.static(is64):
            if x > T(1.0e-30) and x < T(1.0e30):
                y = T(wp.float32(1.0) / wp.sqrt(wp.float32(x)))
                y = y * (T(1.5) - T(0.5) * x * y * y)
                y = y * (T(1.5) - T(0.5) * x * y * y)
                return y
            return T(1.0) / wp.sqrt(x)
        else:
            return T(1.0) / wp.sqrt(x)

    @wp.func(module=module)
    def rcp(x: T):
        # 1 / x. float64: a float32 estimate and two Newton steps (see rsqrt).
        if wp.static(is64):
            ax = wp.abs(x)
            if ax > T(1.0e-30) and ax < T(1.0e30):
                y = T(wp.float32(1.0) / wp.float32(x))
                y = y * (T(2.0) - x * y)
                y = y * (T(2.0) - x * y)
                return y
            return T(1.0) / x
        else:
            return T(1.0) / x

    @wp.func(module=module)
    def inv_norm(r: vec):
        return rsqrt(wp.dot(r, r) + T(floor))

    @wp.func(module=module)
    def seg_c(c: vec, r1: vec, r2: vec, r0: vec, i1: T, i2: T, rc2: T):
        # Finite segment with the cross product c = r1 x r2 given, the vectors
        # to its two end points (r1, r2), its direction r0 and the inverse
        # norms of r1 and r2. The core acts on the distance to the finite
        # segment (see ventorum.aero.vortex): over the segment the denominator
        # is |c|^2 + rc2 |r0|^2; outside it (before the start point or after
        # the end point) the exact law is multiplied by D2 / (D2 + rc2), with
        # D2 the squared distance to the nearest end point.
        a1 = wp.dot(r0, r1)
        a2 = wp.dot(r0, r2)
        k = T(0.0)
        if a1 < T(0.0) or a2 > T(0.0):
            D2 = T(0.0)
            if a1 < T(0.0):
                D2 = wp.dot(r1, r1) + T(floor)
            else:
                D2 = wp.dot(r2, r2) + T(floor)
            # e = |r1| |r2| + r1 . r2 has no cancellation outside the segment.
            e = rcp(i1 * i2) + wp.dot(r1, r2)
            if e > T(floor):
                k = T(_INV_4PI) * (i1 + i2) * rcp(e) * D2 * rcp(D2 + rc2)
        else:
            proj = wp.dot(r0, r1 * i1 - r2 * i2)
            den = wp.dot(c, c) + rc2 * wp.dot(r0, r0)
            if den > T(floor):
                k = T(_INV_4PI) * proj * rcp(den)
        return c * k

    @wp.func(module=module)
    def seg(r1: vec, r2: vec, r0: vec, i1: T, i2: T, rc2: T):
        # The same finite segment; the cross product is computed here.
        return seg_c(wp.cross(r1, r2), r1, r2, r0, i1, i2, rc2)

    @wp.func(module=module)
    def ray(r: vec, ir: T, d: vec, rc2: T):
        # Semi-infinite line from the point at -r along the unit vector d
        # (float64 formula of the reference kernels). In front of the start
        # point (d . r >= 0) the denominator is |d x r|^2 + rc2; behind it the
        # exact law (no cancellation) is multiplied by D2 / (D2 + rc2), with
        # D2 = |r|^2 (see ventorum.aero.vortex).
        c = wp.cross(d, r)
        dr = wp.dot(d, r)
        k = T(0.0)
        if dr < T(0.0):
            D2 = wp.dot(r, r) + T(floor)
            rn = D2 * ir
            e = rn * (rn - dr)
            if e > T(floor):
                k = T(_INV_4PI) * rcp(e) * D2 * rcp(D2 + rc2)
        else:
            den = wp.dot(c, c) + rc2
            if den > T(floor):
                k = T(_INV_4PI) * (T(1.0) + dr * ir) * rcp(den)
        return c * k

    @wp.func(module=module)
    def ray_pre(c: vec, dr: T, rn: T, rc2: T):
        # Semi-infinite line from c = d x r, dr = d . r and rn = |r| (float32
        # kernels; rn includes the floor). The same branches as `ray`:
        # behind the start point D2 = rn^2.
        k = T(0.0)
        if dr < T(0.0):
            D2 = rn * rn
            e = rn * (rn - dr)
            if e > T(floor):
                k = T(_INV_4PI) / e * D2 / (D2 + rc2)
        else:
            den = wp.dot(c, c) + rc2
            if den > T(floor):
                k = T(_INV_4PI) * (T(1.0) + dr / rn) / den
        return c * k

    @wp.func(module=module)
    def mirror_point(x: wp.vec3d, gk: wp.vec3d, go: wp.float64):
        return x - (wp.float64(2.0) * (wp.dot(x, gk) - go)) * gk

    @wp.func(module=module)
    def mirror_dir(v: vec, gk: vec):
        return v - (T(2.0) * wp.dot(v, gk)) * gk

    @wp.func(module=module)
    def diff2(ah: wp.vec3f, al: wp.vec3f, bh: wp.vec3f, bl: wp.vec3f):
        # (a - b) from float32 pairs.
        return (ah - bh) + (al - bl)

    @wp.func(module=module)
    def split3(x: wp.vec3d):
        # The float32 pair (hi, lo) of x: x = hi + lo to about 1e-15 relative.
        h = wp.vec3f(x)
        return h, wp.vec3f(x - wp.vec3d(h))

    @wp.func(module=module)
    def rel_pair(
        Ph: wp.vec3f,
        Pl: wp.vec3f,
        xh: wp.array(dtype=wp.vec3f),
        xl: wp.array(dtype=wp.vec3f),
        x64: wp.array(dtype=wp.vec3d),
        s: int,
    ):
        # P - x[s] as a double-float pair (see ventorum.gpu.compensated). The
        # pair of x comes from xh, xl. A Sources struct without these arrays
        # (empty) gets the pair from the float64 point here.
        h = wp.vec3f()
        lo = wp.vec3f()
        if xh.shape[0] > 0:
            h = xh[s]
            lo = xl[s]
        else:
            x = x64[s]
            h = wp.vec3f(x)
            lo = wp.vec3f(x - wp.vec3d(h))
        return pair_sub3(Ph, Pl, h, lo)

    @wp.func(module=module)
    def split1(x: wp.float64):
        h = wp.float32(x)
        return h, wp.float32(x - wp.float64(h))

    def make_own_legs(IMG: int):
        """Return the function of the own leg segments of a source with a node (a chain step).

        The segments are ``AE -> AK -> A`` and ``B -> BK -> BE``, as the node
        path of the horseshoe function, with the core *rc2* of the source.
        """

        def own(src: Sources, pts: Points, cs: Cases, k: int, i: int, s: int, rc2: T):
            P = pts.P[i]
            v = vec()
            if wp.static(is64):
                pa = src.A[s]
                pb = src.B[s]
                pak = src.AK[s]
                pbk = src.BK[s]
                pae = src.AE[s]
                pbe = src.BE[s]
                if wp.static(IMG == 1):
                    gk = cs.GK[k]
                    go = cs.GO[k]
                    pa = mirror_point(pa, gk, go)
                    pb = mirror_point(pb, gk, go)
                    pak = mirror_point(pak, gk, go)
                    pbk = mirror_point(pbk, gk, go)
                    pae = mirror_point(pae, gk, go)
                    pbe = mirror_point(pbe, gk, go)
                r1 = P - pa
                r2 = P - pb
                qk = P - pak
                wk = P - pbk
                qe = P - pae
                we = P - pbe
                i1 = inv_norm(r1)
                i2 = inv_norm(r2)
                iqk = inv_norm(qk)
                iwk = inv_norm(wk)
                v = seg(qk, r1, pa - pak, iqk, i1, rc2) + seg(qe, qk, pak - pae, inv_norm(qe), iqk, rc2)
                v = v + seg(r2, wk, pbk - pb, i2, iwk, rc2) + seg(wk, we, pbe - pbk, iwk, inv_norm(we), rc2)
            else:
                vb = src.r0b[s]
                vka = src.r0ka[s]
                vkb = src.r0kb[s]
                vta = src.r0ta[s]
                vtb = src.r0tb[s]
                r1 = vec()
                if wp.static(IMG == 1):
                    gkt = tvec(cs.GK[k])
                    vb = mirror_dir(vb, gkt)
                    vka = mirror_dir(vka, gkt)
                    vkb = mirror_dir(vkb, gkt)
                    vta = mirror_dir(vta, gkt)
                    vtb = mirror_dir(vtb, gkt)
                    r1 = diff2(pts.Ph[i], pts.Pl[i], cs.Aih[k, s], cs.Ail[k, s])
                else:
                    r1 = diff2(pts.Ph[i], pts.Pl[i], src.Ah[s], src.Al[s])
                r2 = r1 - vb
                qk = r1 + vka
                wk = r2 - vkb
                qe = qk + vta
                we = wk - vtb
                i1 = inv_norm(r1)
                i2 = inv_norm(r2)
                iqk = inv_norm(qk)
                iwk = inv_norm(wk)
                iqe = inv_norm(qe)
                iwe = inv_norm(we)
                if wp.static(IMG == 1):
                    v = seg(qk, r1, vka, iqk, i1, rc2) + seg(qe, qk, vta, iqe, iqk, rc2)
                    v = v + seg(r2, wk, vkb, i2, iwk, rc2) + seg(wk, we, vtb, iwk, iwe, rc2)
                else:
                    # Compensated cross products, as on the node path.
                    Ph = pts.Ph[i]
                    Pl = pts.Pl[i]
                    rah, ral = pair_sub3(Ph, Pl, src.Ah[s], src.Al[s])
                    rbh, rbl = rel_pair(Ph, Pl, src.Bh, src.Bl, src.B, s)
                    rkah, rkal = rel_pair(Ph, Pl, src.AKh, src.AKl, src.AK, s)
                    rkbh, rkbl = rel_pair(Ph, Pl, src.BKh, src.BKl, src.BK, s)
                    reah, real = rel_pair(Ph, Pl, src.AEh, src.AEl, src.AE, s)
                    rebh, rebl = rel_pair(Ph, Pl, src.BEh, src.BEl, src.BE, s)
                    v = seg_c(pair_cross3(rkah, rkal, rah, ral), qk, r1, vka, iqk, i1, rc2)
                    v = v + seg_c(pair_cross3(reah, real, rkah, rkal), qe, qk, vta, iqe, iqk, rc2)
                    v = v + seg_c(pair_cross3(rbh, rbl, rkbh, rkbl), r2, wk, vkb, i2, iwk, rc2)
                    v = v + seg_c(pair_cross3(rkbh, rkbl, rebh, rebl), wk, we, vtb, iwk, iwe, rc2)
            return v

        return wp.func(own, name=f"own_legs_{precision}_{IMG}", module=module)

    def make_chain_tail(IMG: int):
        """Return the function of the legs that source s takes from the sources after it on its chain."""
        own = make_own_legs(IMG)

        def tail(src: Sources, pts: Points, cs: Cases, k: int, i: int, s: int):
            v = vec()
            t = s
            while src.nxt[t] != 0:
                t = t + 1
                c = src.rc2[t]
                if pts.use_tg != 0:
                    if pts.group[i] != src.group[t]:
                        c = c + pts.rc2[i]
                v = v + own(src, pts, cs, k, i, t, c)
            return v

        return wp.func(tail, name=f"chain_tail_{precision}_{IMG}", module=module)

    chain_tails = {0: make_chain_tail(0), 1: make_chain_tail(1)}

    def make_horseshoe(PARTS: int, IMG: int):
        """Return the horseshoe function for the legs PARTS (0 all, 1 bound vortex and chordwise legs, 2 wake legs).

        IMG = 1 gives the ground image of the horseshoe (without the sign
        change). Both are compile-time constants: each variant computes only
        what it needs. A source on a leg chain adds the legs of the sources
        after it on the chain (one step per source).
        """
        chain_tail = chain_tails[IMG]

        def hs(src: Sources, pts: Points, cs: Cases, k: int, i: int, s: int, rc2: T):
            d = cs.D[k]
            r1 = vec()
            r2 = vec()
            q1 = vec()
            w2 = vec()
            vb = vec()
            va = vec()
            vt = vec()
            cbound = vec()
            P = pts.P[i]
            if wp.static(is64):
                pa = src.A[s]
                pb = src.B[s]
                pat = src.ATE[s]
                pbt = src.BTE[s]
                if wp.static(IMG == 1):
                    gk = cs.GK[k]
                    go = cs.GO[k]
                    pa = mirror_point(pa, gk, go)
                    pb = mirror_point(pb, gk, go)
                    pat = mirror_point(pat, gk, go)
                    pbt = mirror_point(pbt, gk, go)
                    d = mirror_dir(d, gk)
                r1 = P - pa
                r2 = P - pb
                q1 = P - pat
                w2 = P - pbt
                vb = pb - pa
                va = pa - pat
                vt = pbt - pb
            else:
                vb = src.r0b[s]
                va = src.r0a[s]
                vt = src.r0t[s]
                if wp.static(IMG == 1):
                    gkt = tvec(cs.GK[k])
                    vb = mirror_dir(vb, gkt)
                    va = mirror_dir(va, gkt)
                    vt = mirror_dir(vt, gkt)
                    r1 = diff2(pts.Ph[i], pts.Pl[i], cs.Aih[k, s], cs.Ail[k, s])
                else:
                    r1 = diff2(pts.Ph[i], pts.Pl[i], src.Ah[s], src.Al[s])
                    if wp.static(PARTS != 2):
                        # (b - a) x (P - a) = (P - a) x (P - b), compensated
                        # (see the module notes).
                        rah, ral = pair_sub3(pts.Ph[i], pts.Pl[i], src.Ah[s], src.Al[s])
                        rbh, rbl = rel_pair(pts.Ph[i], pts.Pl[i], src.Bh, src.Bl, src.B, s)
                        cbound = pair_cross3(rah, ral, rbh, rbl)
                r2 = r1 - vb
                q1 = r1 + va
                w2 = r2 - vt
            iq = inv_norm(q1)
            iw = inv_norm(w2)
            v = vec()
            if wp.static(PARTS != 2):
                i1 = inv_norm(r1)
                i2 = inv_norm(r2)
                if wp.static(is64 or IMG == 1):
                    v = seg(r1, r2, vb, i1, i2, rc2)
                else:
                    v = seg_c(cbound, r1, r2, vb, i1, i2, rc2)
                has_kink = 0
                if wp.static(kinks):
                    # The full set: a source with a node takes the node path.
                    if src.n_kink != 0:
                        has_kink = src.kink[s]
                    if has_kink != 0:
                        # Legs with a node: forward segment to the node, then
                        # the aft segment from the node to the trailing edge.
                        vka = vec()
                        vkb = vec()
                        vta = vec()
                        vtb = vec()
                        # Start of the a aft segment and end of the b aft
                        # segment: the trailing edge, or on a chain the bound
                        # points of the next source.
                        qe = q1
                        we = w2
                        chained = 0
                        if src.n_chain != 0:
                            chained = src.nxt[s]
                        if wp.static(is64):
                            pak = src.AK[s]
                            pbk = src.BK[s]
                            pae = pat
                            pbe = pbt
                            if chained != 0:
                                pae = src.AE[s]
                                pbe = src.BE[s]
                            if wp.static(IMG == 1):
                                pak = mirror_point(pak, cs.GK[k], cs.GO[k])
                                pbk = mirror_point(pbk, cs.GK[k], cs.GO[k])
                                if chained != 0:
                                    pae = mirror_point(pae, cs.GK[k], cs.GO[k])
                                    pbe = mirror_point(pbe, cs.GK[k], cs.GO[k])
                            vka = pa - pak
                            vkb = pbk - pb
                            vta = pak - pae
                            vtb = pbe - pbk
                            if chained != 0:
                                qe = P - pae
                                we = P - pbe
                        else:
                            vka = src.r0ka[s]
                            vkb = src.r0kb[s]
                            vta = src.r0ta[s]
                            vtb = src.r0tb[s]
                            if wp.static(IMG == 1):
                                gkk = tvec(cs.GK[k])
                                vka = mirror_dir(vka, gkk)
                                vkb = mirror_dir(vkb, gkk)
                                vta = mirror_dir(vta, gkk)
                                vtb = mirror_dir(vtb, gkk)
                        qk = r1 + vka
                        wk = r2 - vkb
                        iqk = inv_norm(qk)
                        iwk = inv_norm(wk)
                        iqe = iq
                        iwe = iw
                        if chained != 0:
                            if wp.static(not is64):
                                qe = qk + vta
                                we = wk - vtb
                            iqe = inv_norm(qe)
                            iwe = inv_norm(we)
                        if wp.static(is64 or IMG == 1):
                            v = v + seg(qk, r1, vka, iqk, i1, rc2) + seg(qe, qk, vta, iqe, iqk, rc2)
                            v = v + seg(r2, wk, vkb, i2, iwk, rc2) + seg(wk, we, vtb, iwk, iwe, rc2)
                        else:
                            # The load points lie on the oblique leg lines of a
                            # deflected flap: compensated cross products, as for
                            # the bound vortex (see the module notes).
                            Ph = pts.Ph[i]
                            Pl = pts.Pl[i]
                            rah, ral = pair_sub3(Ph, Pl, src.Ah[s], src.Al[s])
                            rbh, rbl = rel_pair(Ph, Pl, src.Bh, src.Bl, src.B, s)
                            rkah, rkal = rel_pair(Ph, Pl, src.AKh, src.AKl, src.AK, s)
                            rkbh, rkbl = rel_pair(Ph, Pl, src.BKh, src.BKl, src.BK, s)
                            rtah, rtal = rel_pair(Ph, Pl, src.AEh, src.AEl, src.AE, s)
                            rtbh, rtbl = rel_pair(Ph, Pl, src.BEh, src.BEl, src.BE, s)
                            v = v + seg_c(pair_cross3(rkah, rkal, rah, ral), qk, r1, vka, iqk, i1, rc2)
                            v = v + seg_c(pair_cross3(rtah, rtal, rkah, rkal), qe, qk, vta, iqe, iqk, rc2)
                            v = v + seg_c(pair_cross3(rbh, rbl, rkbh, rkbl), r2, wk, vkb, i2, iwk, rc2)
                            v = v + seg_c(pair_cross3(rkbh, rkbl, rtbh, rtbl), wk, we, vtb, iwk, iwe, rc2)
                        if chained != 0:
                            v = v + chain_tail(src, pts, cs, k, i, s)
                if has_kink == 0:
                    ca_leg = wp.cross(q1, r1)
                    cb_leg = wp.cross(r2, w2)
                    if wp.static(not is64 and IMG == 0):
                        # The Mach stretch can tilt a straight leg. At its
                        # mid-point, the small core amplifies cancellation
                        # in the cross product into a false pitch moment.
                        # Inside the core use the same pairs as for a flap.
                        if va[1] != T(0.0) or va[2] != T(0.0):
                            if wp.dot(ca_leg, ca_leg) <= rc2 * wp.dot(va, va):
                                rah, ral = pair_sub3(pts.Ph[i], pts.Pl[i], src.Ah[s], src.Al[s])
                                rtah, rtal = rel_pair(pts.Ph[i], pts.Pl[i], src.AEh, src.AEl, src.ATE, s)
                                ca_leg = pair_cross3(rtah, rtal, rah, ral)
                        if vt[1] != T(0.0) or vt[2] != T(0.0):
                            if wp.dot(cb_leg, cb_leg) <= rc2 * wp.dot(vt, vt):
                                rbh, rbl = rel_pair(pts.Ph[i], pts.Pl[i], src.Bh, src.Bl, src.B, s)
                                rtbh, rtbl = rel_pair(pts.Ph[i], pts.Pl[i], src.BEh, src.BEl, src.BTE, s)
                                cb_leg = pair_cross3(rbh, rbl, rtbh, rtbl)
                    v = v + seg_c(ca_leg, q1, r1, va, iq, i1, rc2) + seg_c(cb_leg, r2, w2, vt, i2, iw, rc2)
            if wp.static(PARTS != 1):
                if wp.static(is64):
                    v = v + ray(w2, iw, d, rc2) - ray(q1, iq, d, rc2)
                else:
                    cb = vec()
                    ca = vec()
                    drb = T(0.0)
                    dra = T(0.0)
                    if wp.static(IMG == 0):
                        cb = diff2(cs.dxPh[k, i], cs.dxPl[k, i], cs.dxTh[k, s, 1], cs.dxTl[k, s, 1])
                        ca = diff2(cs.dxPh[k, i], cs.dxPl[k, i], cs.dxTh[k, s, 0], cs.dxTl[k, s, 0])
                        drb = (cs.dPh[k, i] - cs.dTh[k, s, 1]) + (cs.dPl[k, i] - cs.dTl[k, s, 1])
                        dra = (cs.dPh[k, i] - cs.dTh[k, s, 0]) + (cs.dPl[k, i] - cs.dTl[k, s, 0])
                    else:
                        cb = diff2(cs.dxPh_i[k, i], cs.dxPl_i[k, i], cs.dxTh_i[k, s, 1], cs.dxTl_i[k, s, 1])
                        ca = diff2(cs.dxPh_i[k, i], cs.dxPl_i[k, i], cs.dxTh_i[k, s, 0], cs.dxTl_i[k, s, 0])
                        drb = (cs.dPh_i[k, i] - cs.dTh_i[k, s, 1]) + (cs.dPl_i[k, i] - cs.dTl_i[k, s, 1])
                        dra = (cs.dPh_i[k, i] - cs.dTh_i[k, s, 0]) + (cs.dPl_i[k, i] - cs.dTl_i[k, s, 0])
                    v = v + ray_pre(cb, drb, T(1.0) / iw, rc2) - ray_pre(ca, dra, T(1.0) / iq, rc2)
            return v

        return wp.func(hs, name=f"hs_{precision}_{PARTS}{IMG}", module=module)

    # Names of the kernels and functions of the sets with and without the ground-image code.
    suffix = {True: "", False: "_free"}

    hs_full = make_horseshoe(0, 0)
    hs_fixed = make_horseshoe(1, 0)
    hs_wake = make_horseshoe(2, 0)
    hs_img = make_horseshoe(0, 1)
    hs_img_fixed = make_horseshoe(1, 1)
    hs_img_wake = make_horseshoe(2, 1)

    @wp.func(module=module)
    def core2(src: Sources, s: int, pts: Points, i: int):
        c = src.rc2[s]
        if pts.use_tg != 0:
            if pts.group[i] != src.group[s]:
                c = c + pts.rc2[i]
        return c

    def make_entry(MODE: int, images: bool = True):
        """Return the sum over the sources of unknown j at point i (case k) for MODE.

        MODE 0: all legs of the real horseshoes and of the images; 1: the
        bound vortices and chordwise legs of the real horseshoes (the kernel
        cache); 2: the wake legs of the real horseshoes and all legs of the
        images (the part that changes with the case).

        *images* False gives the function without the code of the ground
        images, for a batch without images (``cs.n_img == 0``): it runs the
        same code as the function with the images for such a batch. MODE 1
        has no image code in either.
        """

        def entry(src: Sources, pts: Points, cs: Cases, src_of: wp.array2d(dtype=wp.int32), k: int, i: int, j: int):
            acc = vec()
            for q in range(src_of.shape[1]):
                s = src_of[j, q]
                c2 = core2(src, s, pts, i)
                if wp.static(MODE == 0):
                    acc = acc + hs_full(src, pts, cs, k, i, s, c2)
                elif wp.static(MODE == 1):
                    acc = acc + hs_fixed(src, pts, cs, k, i, s, c2)
                else:
                    acc = acc + hs_wake(src, pts, cs, k, i, s, c2)
            if wp.static(MODE != 1 and images):
                if cs.n_img != 0:
                    for q in range(src_of.shape[1]):
                        s = src_of[j, q]
                        acc = acc - hs_img(src, pts, cs, k, i, s, core2(src, s, pts, i))
            return acc

        return wp.func(entry, name=f"entry_{precision}_{MODE}{suffix[images]}", module=module)

    entries = {mode: make_entry(mode) for mode in (0, 1, 2)}
    free_entries = {mode: make_entry(mode, False) for mode in (0, 2)}

    # The matrices are stored transposed (column-major per case): entry (i, j)
    # of case k is at [k, j, i], and the thread index is (k, j, i). The
    # threads of one warp then have the same unknown j (the same sources: one
    # read for the warp) and consecutive points i (contiguous reads and
    # writes), and the residual kernel reads the matrix contiguously.
    def make_tensor(MODE: int, images: bool = True, fold: bool = False):
        f = (entries if images else free_entries)[MODE]
        M = wp.array2d if fold else wp.array3d

        def tensor(src: Sources, pts: Points, cs: Cases, src_of: wp.array2d(dtype=wp.int32),
                   fixed_vT: wp.array2d(dtype=vec), store_v: int, out_vT: M(dtype=vec),
                   out_nT: M(dtype=T)):
            # Velocity per unit circulation of unknown j at point i (case k), and
            # its component along pts.N[i]. MODE 2 adds the cached fixed part.
            # With *fold* the arrays are 2-D (K n, n): row k n + j, the same
            # memory as the 3-D (K, n, n) arrays, with no dimension stride
            # above 2^31 bytes (Warp's array limit).
            k, j, i = wp.tid()
            acc = f(src, pts, cs, src_of, k, i, j)
            if wp.static(MODE == 2):
                acc = fixed_vT[j, i] + acc
            if wp.static(fold):
                if store_v != 0:
                    out_vT[k * out_nT.shape[1] + j, i] = acc
                out_nT[k * out_nT.shape[1] + j, i] = wp.dot(acc, pts.N[i])
            else:
                if store_v != 0:
                    out_vT[k, j, i] = acc
                out_nT[k, j, i] = wp.dot(acc, pts.N[i])

        name = f"tensor_{precision}_{MODE}{suffix[images]}{'_fold' if fold else ''}"
        return wp.kernel(tensor, name=name, module=module)

    def make_normal(MODE: int, images: bool = True, fold: bool = False):
        M = wp.array2d if fold else wp.array3d

        def normal(src: Sources, pts: Points, cs: Cases, src_of: wp.array2d(dtype=wp.int32),
                   fixed_nT: wp.array2d(dtype=T), out_nT: M(dtype=T)):
            # Normal-velocity influence of unknown j at point i (case k), source by
            # source (the same sum as `tensor`, projected on pts.N[i] per source).
            # With *fold* out_nT is 2-D (K n, n), row k n + j (see make_tensor).
            k, j, i = wp.tid()
            n = pts.N[i]
            acc = T(0.0)
            for q in range(src_of.shape[1]):
                s = src_of[j, q]
                c2 = core2(src, s, pts, i)
                if wp.static(MODE == 0):
                    acc = acc + wp.dot(hs_full(src, pts, cs, k, i, s, c2), n)
                elif wp.static(MODE == 1):
                    acc = acc + wp.dot(hs_fixed(src, pts, cs, k, i, s, c2), n)
                else:
                    acc = acc + wp.dot(hs_wake(src, pts, cs, k, i, s, c2), n)
            if wp.static(MODE != 1 and images):
                if cs.n_img != 0:
                    for q in range(src_of.shape[1]):
                        s = src_of[j, q]
                        acc = acc - wp.dot(hs_img(src, pts, cs, k, i, s, core2(src, s, pts, i)), n)
            if wp.static(MODE == 2):
                acc = fixed_nT[j, i] + acc
            if wp.static(fold):
                out_nT[k * out_nT.shape[1] + j, i] = acc
            else:
                out_nT[k, j, i] = acc

        name = f"normal_{precision}_{MODE}{suffix[images]}{'_fold' if fold else ''}"
        return wp.kernel(normal, name=name, module=module)

    tensors = {mode: make_tensor(mode) for mode in (0, 1, 2)}
    normals = {mode: make_normal(mode) for mode in (0, 1, 2)}
    free_tensors = {**tensors, 2: make_tensor(2, False)}
    free_normals = {**normals, 2: make_normal(2, False)}

    def make_induced(images: bool):
        def induced(src: Sources, pts: Points, cs: Cases, G: wp.array2d(dtype=wp.float64),
                    out: wp.array2d(dtype=wp.vec3d)):
            # Induced velocity at point i of case k from all panels s with the
            # circulation G[k, s] (and their ground images with -G[k, s]).
            k, i = wp.tid()
            acc = wp.vec3d()
            n_src = src.A.shape[0]
            for s in range(n_src):
                g = G[k, s]
                if g != wp.float64(0.0):
                    v = hs_full(src, pts, cs, k, i, s, core2(src, s, pts, i))
                    acc = acc + wp.vec3d(wp.float64(v[0]) * g, wp.float64(v[1]) * g, wp.float64(v[2]) * g)
            if wp.static(images):
                if cs.n_img != 0:
                    for s in range(n_src):
                        g = G[k, s]
                        if g != wp.float64(0.0):
                            v = hs_img(src, pts, cs, k, i, s, core2(src, s, pts, i))
                            acc = acc - wp.vec3d(wp.float64(v[0]) * g, wp.float64(v[1]) * g, wp.float64(v[2]) * g)
            out[k, i] = acc

        return wp.kernel(induced, name=f"induced_{precision}{suffix[images]}", module=module)

    induced, induced_free = make_induced(True), make_induced(False)

    def make_wake_table(fold: bool = False):
        M = wp.array2d if fold else wp.array3d

        def wake_table(src: Sources, pts: Points, cs: Cases, rep_panel: wp.array(dtype=wp.int32),
                       img: int, out: M(dtype=T)):
            # Normal velocity at point i (case k) of the wake legs of wake group w
            # per unit circulation (out[k, w, i]; img = 1: the ground image legs).
            # The panels of a wake group (one strip, one core radius) share their
            # wake legs, so the matrix needs them once per group, not per panel.
            # With *fold* out is 2-D (K nw, n), row k nw + w.
            k, w, i = wp.tid()
            s = rep_panel[w]
            v = vec()
            if img == 0:
                v = hs_wake(src, pts, cs, k, i, s, core2(src, s, pts, i))
            else:
                v = hs_img_wake(src, pts, cs, k, i, s, core2(src, s, pts, i))
            if wp.static(fold):
                # The table has nw rows per case (one per wake group, the
                # length of rep_panel), not n: case k starts at row k nw.
                out[k * rep_panel.shape[0] + w, i] = wp.dot(v, pts.N[i])
            else:
                out[k, w, i] = wp.dot(v, pts.N[i])

        name = f"wake_table_{precision}{'_fold' if fold else ''}"
        return wp.kernel(wake_table, name=name, module=module)

    def make_normal_from_table(images: bool, fold: bool = False):
        M = wp.array2d if fold else wp.array3d

        def normal_from_table(src: Sources, pts: Points, cs: Cases, src_of: wp.array2d(dtype=wp.int32),
                              wgroup: wp.array(dtype=wp.int32), fixed_nT: wp.array2d(dtype=T),
                              table: M(dtype=T), table_img: M(dtype=T),
                              out_nT: M(dtype=T)):
            # The influence matrix of mode 2 (transposed, out_nT[k, j, i]): the
            # cached fixed legs, the wake legs from the wake table, and the ground
            # images (their bound vortices and chordwise legs per panel, their wake
            # legs from the image wake table). With *fold* the matrices are 2-D
            # (K n, n), row k n + j (the wake table: (K nw, n), row k nw + w).
            k, j, i = wp.tid()
            acc = T(0.0)
            if wp.static(fold):
                # out_nT has n rows per case (it is square per case), the
                # tables have nw rows per case: case k starts at row k nw.
                nw = table.shape[0] // (out_nT.shape[0] // out_nT.shape[1])
                for q in range(src_of.shape[1]):
                    acc = acc + table[k * nw + wgroup[src_of[j, q]], i]
                if wp.static(images):
                    if cs.n_img != 0:
                        n = pts.N[i]
                        for q in range(src_of.shape[1]):
                            s = src_of[j, q]
                            acc = acc - (wp.dot(hs_img_fixed(src, pts, cs, k, i, s, core2(src, s, pts, i)), n)
                                         + table_img[k * nw + wgroup[s], i])
                out_nT[k * out_nT.shape[1] + j, i] = fixed_nT[j, i] + acc
            else:
                for q in range(src_of.shape[1]):
                    acc = acc + table[k, wgroup[src_of[j, q]], i]
                if wp.static(images):
                    if cs.n_img != 0:
                        n = pts.N[i]
                        for q in range(src_of.shape[1]):
                            s = src_of[j, q]
                            acc = acc - (wp.dot(hs_img_fixed(src, pts, cs, k, i, s, core2(src, s, pts, i)), n)
                                         + table_img[k, wgroup[s], i])
                out_nT[k, j, i] = fixed_nT[j, i] + acc

        name = f"normal_from_table_{precision}{suffix[images]}{'_fold' if fold else ''}"
        return wp.kernel(normal_from_table, name=name, module=module)

    normal_from_table, normal_from_table_free = make_normal_from_table(True), make_normal_from_table(False)
    wake_table = make_wake_table()

    @wp.kernel(module=module)
    def fixed_points(src: Sources, pts: Points, cs: Cases, cols: wp.array2d(dtype=wp.int32),
                     out: wp.array3d(dtype=wp.float64)):
        # Velocity of the bound vortices and chordwise legs at point i per unit
        # circulation of column c (the sum of the panels cols[c, :]), stored as
        # out[i, component, c] (the matrix of a product with the circulation).
        i, c = wp.tid()
        acc = vec()
        for q in range(cols.shape[1]):
            s = cols[c, q]
            acc = acc + hs_fixed(src, pts, cs, 0, i, s, core2(src, s, pts, i))
        out[i, 0, c] = wp.float64(acc[0])
        out[i, 1, c] = wp.float64(acc[1])
        out[i, 2, c] = wp.float64(acc[2])

    def make_induced_wakes(images: bool):
        def induced_wakes(src: Sources, pts: Points, cs: Cases, rep_panel: wp.array(dtype=wp.int32),
                          Gw: wp.array2d(dtype=wp.float64), out: wp.array2d(dtype=wp.vec3d)):
            # Add the wake legs of all wake groups to out[k, i]: the panels of one
            # group (one strip, one core radius) share their trailing-edge points,
            # so one panel (rep_panel[w]) with the summed circulation Gw[k, w]
            # stands for the group (ground images with -Gw).
            k, i = wp.tid()
            acc = out[k, i]
            for w in range(rep_panel.shape[0]):
                g = Gw[k, w]
                if g != wp.float64(0.0):
                    s = rep_panel[w]
                    v = hs_wake(src, pts, cs, k, i, s, core2(src, s, pts, i))
                    acc = acc + wp.vec3d(wp.float64(v[0]) * g, wp.float64(v[1]) * g, wp.float64(v[2]) * g)
            if wp.static(images):
                if cs.n_img != 0:
                    for w in range(rep_panel.shape[0]):
                        g = Gw[k, w]
                        if g != wp.float64(0.0):
                            s = rep_panel[w]
                            v = hs_img_wake(src, pts, cs, k, i, s, core2(src, s, pts, i))
                            acc = acc - wp.vec3d(wp.float64(v[0]) * g, wp.float64(v[1]) * g, wp.float64(v[2]) * g)
            out[k, i] = acc

        return wp.kernel(induced_wakes, name=f"induced_wakes_{precision}{suffix[images]}", module=module)

    induced_wakes, induced_wakes_free = make_induced_wakes(True), make_induced_wakes(False)

    @wp.kernel(module=module)
    def induced_img_fixed(src: Sources, pts: Points, cs: Cases, G: wp.array2d(dtype=wp.float64),
                          out: wp.array2d(dtype=wp.vec3d)):
        # Add the bound vortices and chordwise legs of the ground images (-G[k, s]) to out[k, i].
        k, i = wp.tid()
        acc = out[k, i]
        for s in range(src.A.shape[0]):
            g = G[k, s]
            if g != wp.float64(0.0):
                v = hs_img_fixed(src, pts, cs, k, i, s, core2(src, s, pts, i))
                acc = acc - wp.vec3d(wp.float64(v[0]) * g, wp.float64(v[1]) * g, wp.float64(v[2]) * g)
        out[k, i] = acc

    @wp.func(module=module)
    def polar_cl(pol: Polars, i: int, a: wp.float64):
        # Section lift coefficient and its slope at the angle a [rad] (strip i):
        # the formulas of the CPU path (linear airfoil, or the cubic pieces of
        # the shape-preserving interpolation with the end values outside the
        # table and a zero slope there).
        if pol.kind[i] == 0:
            return wp.vec2d(pol.a0[i] * (a - pol.aL0[i]), pol.a0[i])
        t = pol.tab[i]
        n = pol.npts[t]
        lo = pol.x[t, 0]
        hi = pol.x[t, n - 1]
        ac = wp.min(wp.max(a, lo), hi)
        il = wp.int32(0)
        ih = n - 1
        while ih - il > 1:
            mid = (il + ih) // 2
            if pol.x[t, mid] <= ac:
                il = mid
            else:
                ih = mid
        sx = ac - pol.x[t, il]
        cl = ((pol.ccl[t, il, 0] * sx + pol.ccl[t, il, 1]) * sx + pol.ccl[t, il, 2]) * sx + pol.ccl[t, il, 3]
        dcl = wp.float64(0.0)
        if a >= lo and a <= hi:
            dcl = ((pol.cdcl[t, il, 0] * sx + pol.cdcl[t, il, 1]) * sx + pol.cdcl[t, il, 2]) * sx + pol.cdcl[t, il, 3]
        return wp.vec2d(cl, dcl)

    @wp.func(module=module)
    def polar_cd_cm(pol: Polars, i: int, a: wp.float64):
        # Section drag and moment coefficients at the angle a [rad] (strip i):
        # Cd0 and Cm0 of a linear airfoil, or the cubic pieces of the table
        # with the end values outside it (no Cm data gives zero).
        if pol.kind[i] == 0:
            return wp.vec2d(pol.cd0[i], pol.cm0[i])
        t = pol.tab[i]
        n = pol.npts[t]
        ac = wp.min(wp.max(a, pol.x[t, 0]), pol.x[t, n - 1])
        il = wp.int32(0)
        ih = n - 1
        while ih - il > 1:
            mid = (il + ih) // 2
            if pol.x[t, mid] <= ac:
                il = mid
            else:
                ih = mid
        sx = ac - pol.x[t, il]
        cd = ((pol.ccd[t, il, 0] * sx + pol.ccd[t, il, 1]) * sx + pol.ccd[t, il, 2]) * sx + pol.ccd[t, il, 3]
        cm = wp.float64(0.0)
        if pol.has_cm[t] != 0:
            cm = ((pol.ccm[t, il, 0] * sx + pol.ccm[t, il, 1]) * sx + pol.ccm[t, il, 2]) * sx + pol.ccm[t, il, 3]
        return wp.vec2d(cd, cm)

    @wp.func(module=module)
    def section_couple(cm: wp.float64, cm0: wp.float64, linear: wp.bool, pgb: wp.float64, kc: wp.float64,
                       kf: wp.float64, U: wp.vec3d, cdv: wp.vec3d, dlv: wp.vec3d):
        # Couple coefficient of a strip on the dynamic pressure of its Cl
        # (ventorum.aero.section_couple): the moment cm at the section angle and
        # cm0 at zero lift, the factor kc = 1 - cos of the mid-chord sweep, the
        # flap term kf, and |U_s|^2 / |U|^2 of the onset U. The moment of a
        # linear airfoil scales by 1 / beta (Glauert 1928), with its flap part.
        beta = wp.float64(1.0)
        if linear:
            beta = pgb
        across = dlv - wp.dot(dlv, cdv) * cdv
        plane = U - dlv * (wp.dot(U, across) / wp.dot(across, across))
        ratio2 = wp.max(wp.dot(plane, plane) / wp.max(wp.dot(U, U), wp.float64(1e-300)), wp.float64(1e-18))
        return (cm / beta - kc * (cm0 / beta) + kf / beta) * ratio2

    @wp.func(module=module)
    def couple_parts(U: wp.vec3d, cdv: wp.vec3d, dlv: wp.vec3d):
        # (along, chordwise) of ventorum.aero.section_couple.couple_axis_parts: the couple of a strip is
        # its coefficient times along e + chordwise a, normal to the onset U. It is (1, 0) without flow
        # along the span.
        across = dlv - wp.dot(dlv, cdv) * cdv
        square = wp.dot(across, across)
        flow = wp.dot(U, across) / square
        along_chord = wp.dot(dlv, cdv)
        section = wp.dot(U, cdv) - flow * along_chord
        floor = wp.float64(1e-9) * wp.length(U)
        if wp.abs(section) <= floor:
            if section < wp.float64(0.0):
                section = -floor
            else:
                section = floor
        return wp.vec2d(wp.float64(1.0) + flow * along_chord / section, -flow * wp.sqrt(square) / section)

    @wp.func(module=module)
    def nl_residual(W: wp.vec3d, g: wp.float64, c: wp.float64, nv: wp.vec3d, sv: wp.vec3d, pol: Polars, i: int,
                    marked: int, s0: wp.float64):
        # Residual R_i = 2 G - c |W_s| Cl(alpha_s) of one strip (the equations
        # of ventorum.aero.section_speed) with the normal nv and the axis sv.
        # A strip of the onset-speed rule (marked != 0) has the chordwise speed s0.
        w_n = wp.dot(W, nv)
        w_s = wp.dot(W, sv)
        if marked != 0:
            w_s = s0
        cl = polar_cl(pol, i, wp.atan2(w_n, w_s))
        return wp.float64(2.0) * g - c * wp.sqrt(w_n * w_n + w_s * w_s) * cl[0]

    @wp.kernel(module=module)
    def nl_state(W: wp.array2d(dtype=wp.vec3d), g: wp.array2d(dtype=wp.float64), chord: wp.array(dtype=wp.float64),
                 nrm: wp.array(dtype=wp.vec3d), axis: wp.array(dtype=wp.vec3d), pol: Polars,
                 rule: wp.array2d(dtype=wp.int32), s0: wp.array2d(dtype=wp.float64),
                 R: wp.array2d(dtype=wp.float64), alpha: wp.array2d(dtype=wp.float64),
                 c_n: wp.array2d(dtype=wp.float64), c_s: wp.array2d(dtype=wp.float64),
                 d2: wp.array2d(dtype=wp.float64)):
        # The state of strip i of case k (ventorum.aero.section_speed): the
        # angle alpha_s, the residual R = 2 G - c |W_s| Cl, the Jacobian terms
        # c_n = c (Cl W.n + Cl' W.a_s) / |W_s| and c_s = c (Cl W.a_s - Cl' W.n)
        # / |W_s|, and the damped fixed-point direction d2 = c |W_s| Cl / 2 - G.
        # A strip of the onset-speed rule has the chordwise speed s0 [m/s] in
        # place of W.a_s, so its Jacobian has no part along the axis: c_s = 0.
        # Without strips of the rule in the batch, rule and s0 are empty.
        k, i = wp.tid()
        w_n = wp.dot(W[k, i], nrm[i])
        w_s = wp.dot(W[k, i], axis[i])
        marked = 0
        if rule.shape[0] > 0:
            marked = rule[k, i]
        if marked != 0:
            w_s = s0[k, i]
        speed = wp.sqrt(w_n * w_n + w_s * w_s)
        al = wp.atan2(w_n, w_s)
        c = polar_cl(pol, i, al)
        gi = g[k, i]
        lift = chord[i] * speed * c[0]
        alpha[k, i] = al
        R[k, i] = wp.float64(2.0) * gi - lift
        fac = chord[i] / wp.max(speed, wp.float64(1e-300))
        c_n[k, i] = fac * (c[0] * w_n + c[1] * w_s)
        c_s_i = fac * (c[0] * w_s - c[1] * w_n)
        if marked != 0:
            c_s_i = wp.float64(0.0)
        c_s[k, i] = c_s_i
        d2[k, i] = wp.float64(0.5) * lift - gi

    @wp.kernel(module=module)
    def nl_reduce(R: wp.array2d(dtype=wp.float64), scale: wp.array2d(dtype=wp.float64), tol: wp.float64,
                  first: int, accepted: wp.array(dtype=wp.int32), active0: wp.array(dtype=wp.int32),
                  conv: wp.array(dtype=wp.int32), active: wp.array(dtype=wp.int32),
                  f0: wp.array(dtype=wp.float64), res: wp.array(dtype=wp.float64)):
        # The merit 0.5 sum (R / (V c))^2 and the residual max |R| / (V c) of
        # case k (V is the onset speed of the strip), and its flags:
        # converged, and still iterating (a case with
        # no accepted trial stops; its state did not change). wp.max ignores a
        # NaN operand, so a NaN residual is set to infinity: a case with a NaN
        # state is never converged. The merit is then NaN, and no trial passes
        # the sufficient-decrease test against it.
        k = wp.tid()
        m = wp.float64(0.0)
        r = wp.float64(0.0)
        for i in range(R.shape[1]):
            q = R[k, i] / scale[k, i]
            m = m + q * q
            if wp.isnan(q):
                r = wp.float64(wp.inf)
            r = wp.max(r, wp.abs(q))
        f0[k] = wp.float64(0.5) * m
        res[k] = r
        if first != 0:
            c = wp.int32(0)
            if r < tol:
                c = wp.int32(1)
            conv[k] = c
            if c == 0 and active0[k] != 0:
                active[k] = 1
            else:
                active[k] = 0
        else:
            if accepted[k] != 0 and r < tol:
                conv[k] = 1
            if accepted[k] != 0 and conv[k] == 0:
                active[k] = 1
            else:
                active[k] = 0

    @wp.kernel(module=module)
    def nl_update(mer: wp.array2d(dtype=wp.float64), f0: wp.array(dtype=wp.float64),
                  lam: wp.array(dtype=wp.float64), sel: wp.array(dtype=wp.int32), n_ls: int,
                  has_step: wp.array(dtype=wp.int32), active: wp.array(dtype=wp.int32),
                  step: wp.array2d(dtype=wp.float64), d2: wp.array2d(dtype=wp.float64),
                  U1: wp.array2d(dtype=wp.vec3d), U2: wp.array2d(dtype=wp.vec3d), g: wp.array2d(dtype=wp.float64),
                  W: wp.array2d(dtype=wp.vec3d), accepted: wp.array(dtype=wp.int32),
                  iters: wp.array(dtype=wp.int32)):
        # The first trial of case k that the rules of solve_llt_nonlinear accept
        # (the Newton step lengths with the sufficient-decrease test, then the
        # damped fixed-point steps with a lower merit), and the new circulation
        # and velocity of strip i.
        k, i = wp.tid()
        ok = wp.int32(0)
        t_step = wp.float64(0.0)
        t_fp = wp.float64(0.0)
        if active[k] != 0:
            f = f0[k]
            for l in range(mer.shape[1]):
                if ok == 0:
                    acc = wp.int32(0)
                    if l < n_ls:
                        if has_step[k] != 0 and mer[k, l] <= (wp.float64(1.0) - wp.float64(1.0e-4) * lam[l]) * f:
                            acc = wp.int32(1)
                    else:
                        if mer[k, l] < f:
                            acc = wp.int32(1)
                    if acc != 0:
                        ok = wp.int32(1)
                        if sel[l] == 0:
                            t_step = lam[l]
                        else:
                            t_fp = lam[l]
        if ok != 0:
            g[k, i] = g[k, i] + t_step * step[k, i] + t_fp * d2[k, i]
            W[k, i] = W[k, i] + t_step * U1[k, i] + t_fp * U2[k, i]
        if i == 0:
            accepted[k] = ok
            if active[k] != 0:
                iters[k] = iters[k] + 1

    @wp.kernel(module=module)
    def nl_trials(W0: wp.array2d(dtype=wp.vec3d), U1: wp.array2d(dtype=wp.vec3d), U2: wp.array2d(dtype=wp.vec3d),
                  g: wp.array2d(dtype=wp.float64), d1: wp.array2d(dtype=wp.float64), d2: wp.array2d(dtype=wp.float64),
                  lam: wp.array(dtype=wp.float64), sel: wp.array(dtype=wp.int32),
                  chord: wp.array(dtype=wp.float64), nrm: wp.array(dtype=wp.vec3d), axis: wp.array(dtype=wp.vec3d),
                  scale: wp.array2d(dtype=wp.float64), pol: Polars, rule: wp.array2d(dtype=wp.int32),
                  s0: wp.array2d(dtype=wp.float64), rr: wp.array3d(dtype=wp.float64)):
        # The squared scaled residual (R / (V c))^2 of strip i at the trial
        # point l of case k: the circulation g + lam d and the velocity
        # W0 + lam U, with (d, U) the Newton step (sel 0) or the fixed-point
        # direction (sel 1). The velocity is linear in the circulation, so one
        # product per direction serves all trials.
        k, l, i = wp.tid()
        t = lam[l]
        Wt = W0[k, i]
        gt = g[k, i]
        if sel[l] == 0:
            Wt = Wt + t * U1[k, i]
            gt = gt + t * d1[k, i]
        else:
            Wt = Wt + t * U2[k, i]
            gt = gt + t * d2[k, i]
        marked = 0
        onset_speed = wp.float64(0.0)
        if rule.shape[0] > 0:
            marked = rule[k, i]
            onset_speed = s0[k, i]
        r = nl_residual(Wt, gt, chord[i], nrm[i], axis[i], pol, i, marked, onset_speed) / scale[k, i]
        rr[k, l, i] = r * r

    @wp.kernel(module=module)
    def nl_merit(rr: wp.array3d(dtype=wp.float64), merit: wp.array2d(dtype=wp.float64)):
        # Merit 0.5 sum_i (R_i / (V_i c_i))^2 of the trial point l of case k
        # (the strips in order, so the sum does not depend on the launch).
        k, l = wp.tid()
        m = wp.float64(0.0)
        for i in range(rr.shape[2]):
            m = m + rr[k, l, i]
        merit[k, l] = wp.float64(0.5) * m

    def make_jacobian(fold: bool = False):
        M = wp.array2d if fold else wp.array3d

        def nl_jacobian(cases: wp.array(dtype=wp.int32), AnT: M(dtype=T), AsT: M(dtype=T),
                        c_n: wp.array2d(dtype=wp.float64), c_s: wp.array2d(dtype=wp.float64), JT: M(dtype=T)):
            # Transposed Jacobian of the case cases[c]: J[i, j] = 2 delta_ij
            # - c_n[i] (v_ij . n_i) - c_s[i] (v_ij . a_s,i), with c_n and c_s
            # from nl_state (the vector t of ventorum.aero.section_speed).
            # With *fold* the matrices are 2-D (K n, n), row k n + j (see make_tensor).
            c, j, i = wp.tid()
            k = cases[c]
            v = T(0.0)
            if i == j:
                v = T(2.0)
            if wp.static(fold):
                r = k * AnT.shape[1] + j
                JT[c * JT.shape[1] + j, i] = v - T(c_n[k, i]) * AnT[r, i] - T(c_s[k, i]) * AsT[r, i]
            else:
                JT[c, j, i] = v - T(c_n[k, i]) * AnT[k, j, i] - T(c_s[k, i]) * AsT[k, j, i]

        name = f"nl_jacobian_{precision}{'_fold' if fold else ''}"
        return wp.kernel(nl_jacobian, name=name, module=module)

    nl_jacobian = make_jacobian()

    fma, mul = (fma64, mul64) if is64 else (fma32, mul32)

    @wp.func(module=module)
    def ordered_dot(v: vec, d: vec, second: int, fused: int):
        # v . d with a given order of the operations: the x product, then the
        # product of the component *second* (1 is y, 2 is z), then the last
        # one. Bit 0 (bit 1) of *fused*: the first (second) addition and its
        # product are one fused multiply-add. cuBLAS gives +0.0 for three
        # products -0.0; the added +0.0 gives this sign and keeps every other
        # value.
        third = 3 - second
        s = mul(v[0], d[0])
        if (fused & 1) != 0:
            s = fma(v[second], d[second], s)
        else:
            s = s + mul(v[second], d[second])
        if (fused & 2) != 0:
            return fma(v[third], d[third], s) + T(0.0)
        return s + mul(v[third], d[third]) + T(0.0)

    def make_project(fold: bool = False):
        M = wp.array2d if fold else wp.array3d

        def nl_project(VtT: M(dtype=vec), nrm: wp.array(dtype=wp.vec3d), axis: wp.array(dtype=wp.vec3d),
                       second: int, fused: int, AnT: M(dtype=T), AsT: M(dtype=T)):
            # The components of the velocity tensor along the normal and the
            # axis of its strip i, with one read of the tensor. *second* and
            # *fused* give the order of the operations (see ordered_dot and
            # ventorum.gpu.engine._projection_order). With *fold* the arrays
            # are 2-D (K n, n), row k n + j (see make_tensor).
            k, j, i = wp.tid()
            if wp.static(fold):
                r = k * AnT.shape[1] + j
                v = VtT[r, i]
                AnT[r, i] = ordered_dot(v, tvec(nrm[i]), second, fused)
                AsT[r, i] = ordered_dot(v, tvec(axis[i]), second, fused)
            else:
                v = VtT[k, j, i]
                AnT[k, j, i] = ordered_dot(v, tvec(nrm[i]), second, fused)
                AsT[k, j, i] = ordered_dot(v, tvec(axis[i]), second, fused)

        name = f"nl_project_{precision}{'_fold' if fold else ''}"
        return wp.kernel(nl_project, name=name, module=module)

    nl_project = make_project()

    @wp.func(module=module)
    def sum_dot(a: wp.vec3d, b: wp.vec3d):
        # The bits of torch.sum(a * b, -1) on the GPU: no fused multiply-add,
        # and the y product comes last.
        return (mul64(a[0], b[0]) + mul64(a[2], b[2])) + mul64(a[1], b[1])

    @wp.func(module=module)
    def scaled(v: wp.vec3d, s: wp.float64):
        return wp.vec3d(mul64(v[0], s), mul64(v[1], s), mul64(v[2], s))

    @wp.func(module=module)
    def squared(v: wp.vec3d):
        return (mul64(v[0], v[0]) + mul64(v[1], v[1])) + mul64(v[2], v[2])

    @wp.func(module=module)
    def line_angle(U: wp.vec3d, speed: wp.float64, g: wp.float64, dlv: wp.vec3d, av: wp.vec3d, a0: wp.float64,
                   aL0: wp.float64, c: wp.float64, pgb: wp.float64):
        # The section angle alpha_L0 + 2 G / (a0 c |U_s|) of a strip of the
        # linear lifting line with the onset U and its length *speed*: the
        # operations of section_speed_ratio (ventorum.aero.section_speed) and
        # of ventorum.gpu.engine._line_angle, in the order of PyTorch.
        across = dlv - scaled(av, sum_dot(dlv, av))
        plane = U - scaled(dlv, sum_dot(U, across) / sum_dot(across, across))
        part = squared(plane) / squared(U)
        if part < wp.float64(1.0e-18):    # a NaN stays, as in torch.clip
            part = wp.float64(1.0e-18)
        slope = a0 * wp.sqrt(part)
        if slope < wp.float64(1.0e-9):
            slope = wp.float64(1.0e-9)
        return aL0 + (wp.float64(2.0) * g / mul64(speed, c)) / (slope / pgb)

    @wp.kernel(module=module)
    def llt_angle(U: wp.array2d(dtype=wp.vec3d), speed: wp.array2d(dtype=wp.float64), G: wp.array2d(dtype=wp.float64),
                  dl: wp.array(dtype=wp.vec3d), cdir: wp.array(dtype=wp.vec3d), a0: wp.array(dtype=wp.float64),
                  aL0: wp.array(dtype=wp.float64), chord: wp.array(dtype=wp.float64), pgb: wp.float64,
                  alpha: wp.array2d(dtype=wp.float64)):
        # line_angle of strip i of case k with an onset of each strip (body rates).
        k, i = wp.tid()
        alpha[k, i] = line_angle(U[k, i], speed[k, i], G[k, i], dl[i], cdir[i], a0[i], aL0[i], chord[i], pgb)

    @wp.func(module=module)
    def geometric_angle(U: wp.vec3d, nv: wp.vec3d, av: wp.vec3d, dlv: wp.vec3d, has_ae: int):
        # Section angle of the onset U. With has_ae 2 or 3 (the angles of a
        # lifting line) the chord axis is that of its section relation
        # (section_axis of ventorum.aero.section_speed).
        ax = av
        if has_ae >= 2:
            along = wp.dot(dlv, av)
            across = dlv - along * av
            ax = av - across * (along / wp.dot(across, across))
        return wp.atan2(wp.dot(nv, U), wp.dot(ax, U))

    @wp.kernel(module=module)
    def loads_strip(G: wp.array2d(dtype=wp.float64), vmid: wp.array2d(dtype=wp.vec3d),
                    vla: wp.array2d(dtype=wp.vec3d), vlb: wp.array2d(dtype=wp.vec3d), use_leg: int,
                    D: wp.array(dtype=wp.vec3d), V: wp.array(dtype=wp.float64), rho: wp.array(dtype=wp.float64),
                    rp: wp.vec3d, lvec: wp.array(dtype=wp.vec3d), mid: wp.array(dtype=wp.vec3d),
                    lega: wp.array(dtype=wp.vec3d), legb: wp.array(dtype=wp.vec3d),
                    nla: wp.array(dtype=wp.vec3d), nlb: wp.array(dtype=wp.vec3d),
                    lmida: wp.array(dtype=wp.vec3d), lmidb: wp.array(dtype=wp.vec3d), n_c: int,
                    chord: wp.array(dtype=wp.float64), width: wp.array(dtype=wp.float64),
                    nrm: wp.array(dtype=wp.vec3d), cdir: wp.array(dtype=wp.vec3d), dl: wp.array(dtype=wp.vec3d),
                    qc: wp.array(dtype=wp.vec3d), a0: wp.array(dtype=wp.float64), aL0: wp.array(dtype=wp.float64),
                    ae_in: wp.array2d(dtype=wp.float64), has_ae: int, pol: Polars, pgb: wp.float64,
                    wn: wp.array2d(dtype=wp.float64), segl: wp.array2d(dtype=wp.float64),
                    span: wp.array3d(dtype=wp.float64), sforce: wp.array2d(dtype=wp.vec3d),
                    part: wp.array3d(dtype=wp.float64), use_aft: int,
                    vlc: wp.array2d(dtype=wp.vec3d), vld: wp.array2d(dtype=wp.vec3d),
                    legc: wp.array(dtype=wp.vec3d), legd: wp.array(dtype=wp.vec3d),
                    nlc: wp.array(dtype=wp.vec3d), nld: wp.array(dtype=wp.vec3d),
                    lmidc: wp.array(dtype=wp.vec3d), lmidd: wp.array(dtype=wp.vec3d),
                    GL: wp.array2d(dtype=wp.float64), qd: wp.array2d(dtype=wp.float64),
                    cax: wp.array(dtype=wp.vec3d),
                    ckc: wp.array(dtype=wp.float64), ckf: wp.array(dtype=wp.float64)):
        # The loads of strip s of case k (the equations of compute_loads_batch):
        # Kutta-Joukowski forces on the bound vortices (and on the chordwise
        # legs with use_leg), their moments about rp, the section values, the
        # profile drag and the section moment, and the Trefftz-plane drag of
        # the strip. qd[k, s] is 1/2 rho |W|^2 [Pa] of the profile drag (see
        # ventorum.gpu.engine.drag_pressure). span[k, :, s] gets the 8 spanwise arrays; part[k, s, :]
        # the parts of the totals (force 3, moment 3, profile force 3,
        # profile drag, induced drag term, profile flag).
        # pgb is the Prandtl-Glauert factor beta = sqrt(1 - M^2) of the
        # batch (1 without a Mach number): the section slope is a0 / beta
        # and the Cm0 of a linear airfoil scales by 1 / beta (Glauert 1928).
        k, s = wp.tid()
        d = D[k]
        Vk = V[k]
        rk = rho[k]
        q = wp.float64(0.5) * rk * Vk * Vk
        Vd = Vk * d
        sg = wp.float64(0.0)
        F = wp.vec3d()
        M = wp.vec3d()
        for r in range(n_c):
            p = s * n_c + r
            g = G[k, p]
            # Circulation of the own leg segments (the chain sum, see
            # ventorum.aero.loads.leg_strength).
            gl = GL[k, p]
            sg = sg + g
            Fp = (rk * g) * wp.cross(Vd + vmid[k, p], lvec[p])
            M = M + wp.cross(mid[p] - rp, Fp)
            if use_leg != 0:
                # The leg rule of each edge (see leg_force_rules): nla and nlb
                # are the removed normals (zero on a free edge), and lega and
                # legb are zero on a kink edge (no force).
                va = Vd + vla[k, p]
                vb = Vd + vlb[k, p]
                va = va - wp.dot(va, nla[p]) * nla[p]
                vb = vb - wp.dot(vb, nlb[p]) * nlb[p]
                Fa = (rk * gl) * wp.cross(va, lega[p])
                Fb = (rk * gl) * wp.cross(vb, legb[p])
                M = M + wp.cross(lmida[p] - rp, Fa) + wp.cross(lmidb[p] - rp, Fb)
                Fp = Fp + Fa + Fb
                if use_aft != 0:
                    # Aft segments of the legs with a hinge node (zero
                    # vectors on straight legs), see leg_segments.
                    vc = Vd + vlc[k, p]
                    vd = Vd + vld[k, p]
                    vc = vc - wp.dot(vc, nlc[p]) * nlc[p]
                    vd = vd - wp.dot(vd, nld[p]) * nld[p]
                    Fc = (rk * gl) * wp.cross(vc, legc[p])
                    Fd = (rk * gl) * wp.cross(vd, legd[p])
                    M = M + wp.cross(lmidc[p] - rp, Fc) + wp.cross(lmidd[p] - rp, Fd)
                    Fp = Fp + Fc + Fd
            F = F + Fp
        c = chord[s]
        w = width[s]
        cl = wp.float64(2.0) * sg / (Vk * c)
        ag = geometric_angle(d, nrm[s], cdir[s], dl[s], has_ae)
        ae = aL0[s] + cl / (wp.max(a0[s], wp.float64(1e-9)) / pgb)
        if has_ae == 3:
            ae = line_angle(scaled(d, Vk), Vk, sg, dl[s], cdir[s], a0[s], aL0[s], c, pgb)
        elif has_ae != 0:
            ae = ae_in[k, s]
        cdm = polar_cd_cm(pol, s, ae)
        cm_sec = section_couple(cdm[1], polar_cd_cm(pol, s, pol.aL0[s])[1], pol.kind[s] == 0, pgb, ckc[s], ckf[s],
                                d, cdir[s], dl[s])
        Dp = qd[k, s] * c * w * cdm[0]
        Fprof = Dp * d
        M = M + wp.cross(qc[s] - rp, Fprof)
        turn = couple_parts(d, cdir[s], dl[s])
        M = M + (q * c * c * w * cm_sec) * (cax[s] * turn[0] + cdir[s] * turn[1])
        cm_sec = cm_sec * turn[0]
        di = sg * wn[k, s] * segl[k, s]
        span[k, 0, s] = sg
        span[k, 1, s] = cl
        span[k, 2, s] = -di / (Vk * Vk * c * w)
        span[k, 3, s] = cdm[0]
        span[k, 4, s] = ae
        span[k, 5, s] = ag - ae
        span[k, 6, s] = rk * Vk * sg
        span[k, 7, s] = cm_sec
        sforce[k, s] = F
        for j in range(3):
            part[k, s, j] = F[j]
            part[k, s, 3 + j] = M[j]
            part[k, s, 6 + j] = Fprof[j]
        part[k, s, 9] = Dp
        part[k, s, 10] = di
        flag = wp.float64(0.0)
        if cdm[0] != wp.float64(0.0):
            flag = wp.float64(1.0)
        part[k, s, 11] = flag

    @wp.kernel(module=module)
    def loads_strip_rates(G: wp.array2d(dtype=wp.float64), vmid: wp.array2d(dtype=wp.vec3d),
                          vla: wp.array2d(dtype=wp.vec3d), vlb: wp.array2d(dtype=wp.vec3d), use_leg: int,
                          D: wp.array(dtype=wp.vec3d), V: wp.array(dtype=wp.float64),
                          rho: wp.array(dtype=wp.float64), omega: wp.array(dtype=wp.vec3d), rp: wp.vec3d,
                          lvec: wp.array(dtype=wp.vec3d), mid: wp.array(dtype=wp.vec3d),
                          lega: wp.array(dtype=wp.vec3d), legb: wp.array(dtype=wp.vec3d),
                          nla: wp.array(dtype=wp.vec3d), nlb: wp.array(dtype=wp.vec3d),
                          lmida: wp.array(dtype=wp.vec3d), lmidb: wp.array(dtype=wp.vec3d), n_c: int,
                          chord: wp.array(dtype=wp.float64), width: wp.array(dtype=wp.float64),
                          nrm: wp.array(dtype=wp.vec3d), cdir: wp.array(dtype=wp.vec3d), dl: wp.array(dtype=wp.vec3d),
                          qc: wp.array(dtype=wp.vec3d), a0: wp.array(dtype=wp.float64), aL0: wp.array(dtype=wp.float64),
                          ae_in: wp.array2d(dtype=wp.float64), has_ae: int, pol: Polars, pgb: wp.float64,
                          wn: wp.array2d(dtype=wp.float64), segl: wp.array2d(dtype=wp.float64),
                          span: wp.array3d(dtype=wp.float64), sforce: wp.array2d(dtype=wp.vec3d),
                          part: wp.array3d(dtype=wp.float64), use_aft: int,
                          vlc: wp.array2d(dtype=wp.vec3d), vld: wp.array2d(dtype=wp.vec3d),
                          legc: wp.array(dtype=wp.vec3d), legd: wp.array(dtype=wp.vec3d),
                          nlc: wp.array(dtype=wp.vec3d), nld: wp.array(dtype=wp.vec3d),
                          lmidc: wp.array(dtype=wp.vec3d), lmidd: wp.array(dtype=wp.vec3d),
                          GL: wp.array2d(dtype=wp.float64), qd: wp.array2d(dtype=wp.float64),
                          washed: int,
                          qc_wash: wp.array2d(dtype=wp.vec3d), aft_wash: wp.array2d(dtype=wp.vec3d),
                          cax: wp.array(dtype=wp.vec3d), ckc: wp.array(dtype=wp.float64),
                          ckf: wp.array(dtype=wp.float64)):
        # The loads of strip s of case k with body rates (the equations of compute_loads_batch).
        k, s = wp.tid()
        d = D[k]
        Vk = V[k]
        rk = rho[k]
        om = omega[k]
        Vd = Vk * d
        sg = wp.float64(0.0)
        F = wp.vec3d()
        M = wp.vec3d()
        for r in range(n_c):
            p = s * n_c + r
            g = G[k, p]
            # Circulation of the own leg segments (the chain sum, see
            # ventorum.aero.loads.leg_strength).
            gl = GL[k, p]
            sg = sg + g
            u_mid = Vd - wp.cross(om, mid[p] - rp)
            Fp = (rk * g) * wp.cross(u_mid + vmid[k, p], lvec[p])
            M = M + wp.cross(mid[p] - rp, Fp)
            if use_leg != 0:
                ua = Vd - wp.cross(om, lmida[p] - rp)
                ub = Vd - wp.cross(om, lmidb[p] - rp)
                va = ua + vla[k, p]
                vb = ub + vlb[k, p]
                va = va - wp.dot(va, nla[p]) * nla[p]
                vb = vb - wp.dot(vb, nlb[p]) * nlb[p]
                Fa = (rk * gl) * wp.cross(va, lega[p])
                Fb = (rk * gl) * wp.cross(vb, legb[p])
                M = M + wp.cross(lmida[p] - rp, Fa) + wp.cross(lmidb[p] - rp, Fb)
                Fp = Fp + Fa + Fb
                if use_aft != 0:
                    uc = Vd - wp.cross(om, lmidc[p] - rp)
                    ud = Vd - wp.cross(om, lmidd[p] - rp)
                    vc = uc + vlc[k, p]
                    vd = ud + vld[k, p]
                    vc = vc - wp.dot(vc, nlc[p]) * nlc[p]
                    vd = vd - wp.dot(vd, nld[p]) * nld[p]
                    Fc = (rk * gl) * wp.cross(vc, legc[p])
                    Fd = (rk * gl) * wp.cross(vd, legd[p])
                    M = M + wp.cross(lmidc[p] - rp, Fc) + wp.cross(lmidd[p] - rp, Fd)
                    Fp = Fp + Fc + Fd
            F = F + Fp
        c = chord[s]
        w = width[s]
        # Section lift coefficient on the local dynamic pressure: the onset
        # (free stream and body rates) at the quarter-chord mid-point.
        u_qc = Vd - wp.cross(om, qc[s] - rp)
        if washed != 0:
            u_qc = u_qc + qc_wash[k, s]
        speed = wp.length(u_qc)
        cl = wp.float64(2.0) * sg / (speed * c)
        p34 = qc[s] + wp.float64(0.5) * c * cdir[s]
        u34 = Vd - wp.cross(om, p34 - rp)
        if washed != 0:
            u34 = u34 + aft_wash[k, s]
        ag = geometric_angle(u34, nrm[s], cdir[s], dl[s], has_ae)
        ae = aL0[s] + cl / (wp.max(a0[s], wp.float64(1e-9)) / pgb)
        if has_ae != 0:
            ae = ae_in[k, s]
        cdm = polar_cd_cm(pol, s, ae)
        cm_strip = section_couple(cdm[1], polar_cd_cm(pol, s, pol.aL0[s])[1], pol.kind[s] == 0, pgb, ckc[s], ckf[s],
                                  u_qc, cdir[s], dl[s])
        d_loc = u_qc / wp.max(speed, wp.float64(1e-300))
        q_loc = wp.float64(0.5) * rk * speed * speed
        Dp = qd[k, s] * c * w * cdm[0]
        Fprof = Dp * d_loc
        M = M + wp.cross(qc[s] - rp, Fprof)
        turn = couple_parts(u_qc, cdir[s], dl[s])
        M = M + (q_loc * c * c * w * cm_strip) * (cax[s] * turn[0] + cdir[s] * turn[1])
        cm_strip = cm_strip * turn[0]
        if n_c == 1:
            # The pitch damping of one chordwise panel acts about the axis normal to the onset.
            slope = -wp.dot(nrm[s], wp.cross(om, cdir[s]))
            damp = -wp.float64(0.39269908169872414) * slope * c / (pgb * wp.length(u34))
            nl = wp.cross(d_loc, dl[s])
            nl = nl / wp.max(wp.length(nl), wp.float64(1e-300))
            ax = wp.cross(nl, d_loc)
            ax = ax / wp.max(wp.length(ax), wp.float64(1e-300))
            M = M + (q_loc * c * c * w * damp) * ax
            cm_strip = cm_strip + damp
        di = sg * wn[k, s] * segl[k, s]
        span[k, 0, s] = sg
        span[k, 1, s] = cl
        span[k, 2, s] = -di / (Vk * Vk * c * w)
        span[k, 3, s] = cdm[0]
        span[k, 4, s] = ae
        span[k, 5, s] = ag - ae
        span[k, 6, s] = rk * Vk * sg
        span[k, 7, s] = cm_strip
        sforce[k, s] = F
        for j in range(3):
            part[k, s, j] = F[j]
            part[k, s, 3 + j] = M[j]
            part[k, s, 6 + j] = Fprof[j]
        part[k, s, 9] = Dp
        part[k, s, 10] = di
        flag = wp.float64(0.0)
        if cdm[0] != wp.float64(0.0):
            flag = wp.float64(1.0)
        part[k, s, 11] = flag

    @wp.kernel(module=module)
    def loads_totals(part: wp.array3d(dtype=wp.float64), D: wp.array(dtype=wp.vec3d),
                     V: wp.array(dtype=wp.float64), rho: wp.array(dtype=wp.float64),
                     alpha: wp.array(dtype=wp.float64), S_ref: wp.float64, b_ref: wp.float64, c_ref: wp.float64,
                     span: wp.array3d(dtype=wp.float64), surf0: wp.array(dtype=wp.int32),
                     surf1: wp.array(dtype=wp.int32), edge: wp.array(dtype=wp.int32),
                     out: wp.array2d(dtype=wp.float64)):
        # Totals of case k: the sums of the strip parts, the coefficients of
        # compute_loads_batch, and the statistics of the trust score (all
        # spanwise values finite, peak |Cl|, peak |alpha_eff| [deg], longest
        # run of consecutive sign changes of the strip-to-strip step of the
        # circulation on one surface, with the case-wide scale of the steps,
        # as in trust._sign_change_run_rows and trust.spanwise_stats_batch).
        # edge[s] != 0 marks the step from strip s to s + 1 near a control
        # edge (VortexLattice.control_edge_step): it has no sign.
        # out[k] = CL, CDi, CDp, CD_total, e, Cl, Cm, Cn, CY, CDi_nearfield,
        # profile flag, AR, F_total (3), M (3), finite, max |Cl|,
        # max |alpha_eff| [deg], sign-change run.
        k = wp.tid()
        n_s = part.shape[1]
        F = wp.vec3d()
        M = wp.vec3d()
        Fp = wp.vec3d()
        Dp = wp.float64(0.0)
        Di = wp.float64(0.0)
        hp = wp.float64(0.0)
        for s in range(n_s):
            F = F + wp.vec3d(part[k, s, 0], part[k, s, 1], part[k, s, 2])
            M = M + wp.vec3d(part[k, s, 3], part[k, s, 4], part[k, s, 5])
            Fp = Fp + wp.vec3d(part[k, s, 6], part[k, s, 7], part[k, s, 8])
            Dp = Dp + part[k, s, 9]
            Di = Di + part[k, s, 10]
            hp = wp.max(hp, part[k, s, 11])
        d = D[k]
        Vk = V[k]
        qS = wp.float64(0.5) * rho[k] * Vk * Vk * S_ref
        sa = wp.sin(alpha[k])
        ca = wp.cos(alpha[k])
        L_dir = wp.vec3d(-sa, wp.float64(0.0), ca)
        S_dir = wp.cross(L_dir, d)
        AR = b_ref * b_ref / S_ref
        Ft = F + Fp
        CL = wp.dot(Ft, L_dir) / qS
        CDi = (wp.float64(-0.5) * rho[k] * Di) / qS
        CDp = Dp / qS
        e = wp.float64(0.0)
        if CDi > wp.float64(1e-12):
            e = CL * CL / (wp.float64(3.141592653589793) * AR * CDi)
        else:
            e = wp.float64(0.0) / wp.float64(0.0)
        out[k, 0] = CL
        out[k, 1] = CDi
        out[k, 2] = CDp
        out[k, 3] = CDi + hp * CDp
        out[k, 4] = e
        out[k, 5] = -M[0] / (qS * b_ref)
        out[k, 6] = M[1] / (qS * c_ref)
        out[k, 7] = -M[2] / (qS * b_ref)
        out[k, 8] = wp.dot(Ft, S_dir) / qS
        out[k, 9] = wp.dot(F, d) / qS
        out[k, 10] = hp
        out[k, 11] = AR
        for j in range(3):
            out[k, 12 + j] = Ft[j]
            out[k, 15 + j] = M[j]
        # Statistics of the trust score.
        finite = wp.float64(1.0)
        mcl = wp.float64(0.0)
        mae = wp.float64(0.0)
        n_run = wp.int32(0)
        # Largest |Gamma| of all surfaces of the case: the scale of the steps
        # of every surface. A surface below 1e-6 of it (no load, round-off
        # circulation) is skipped. If the scale is zero or not finite, each
        # surface uses its own largest |Gamma| (the same rule with one surface).
        cmax = wp.float64(0.0)
        cfin = wp.int32(1)
        for f in range(surf0.shape[0]):
            for s in range(surf0[f], surf1[f]):
                ga = wp.abs(span[k, 0, s])
                if not wp.isfinite(ga):
                    cfin = wp.int32(0)
                cmax = wp.max(cmax, ga)
        use_c = wp.int32(0)
        if cfin != 0 and cmax > wp.float64(0.0):
            use_c = wp.int32(1)
        for f in range(surf0.shape[0]):
            s0 = surf0[f]
            s1 = surf1[f]
            gmax = wp.float64(0.0)
            for s in range(s0, s1):
                for j in range(8):
                    v = span[k, j, s]
                    if not wp.isfinite(v):
                        finite = wp.float64(0.0)
                mcl = wp.max(mcl, wp.abs(span[k, 1, s]))
                mae = wp.max(mae, wp.abs(span[k, 4, s]))
                gmax = wp.max(gmax, wp.abs(span[k, 0, s]))
            quiet = wp.int32(0)
            if use_c != 0:
                if gmax < wp.float64(1e-6) * cmax:
                    quiet = wp.int32(1)
                gmax = cmax
            if s1 - s0 >= 4 and quiet == 0:
                tol = wp.float64(1e-6) * wp.max(gmax, wp.float64(1e-300))
                # A step at or below tol, or near a control edge, has no
                # sign (0): it is not a sign change and it stops the run.
                last = wp.int32(0)
                cnt = wp.int32(0)
                for s in range(s0, s1 - 1):
                    dg = span[k, 0, s + 1] - span[k, 0, s]
                    sgn = wp.int32(0)
                    if dg > tol:
                        sgn = wp.int32(1)
                    if dg < -tol:
                        sgn = wp.int32(-1)
                    if edge[s] != 0:
                        sgn = wp.int32(0)
                    if sgn != 0 and last != 0 and sgn != last:
                        cnt = cnt + 1
                    else:
                        cnt = wp.int32(0)
                    n_run = wp.max(n_run, cnt)
                    last = sgn
        out[k, 18] = finite
        out[k, 19] = mcl
        out[k, 20] = mae * wp.float64(57.29577951308232)
        out[k, 21] = wp.float64(n_run)

    def make_residual(fold: bool = False):
        M = wp.array2d if fold else wp.array3d

        def residual(MT: M(dtype=T), x: wp.array2d(dtype=wp.float64), b: wp.array2d(dtype=wp.float64),
                     diag: wp.array2d(dtype=wp.float64), mode: int, out: wp.array2d(dtype=wp.float64)):
            # r = b - A x for A = M (mode 0) or A = diag(diag) - M (mode 1), with a
            # float64 accumulator (the entries of M are exact in their type). MT is
            # the transpose of M (MT[k, j, i] = M[k, i, j]): the threads of one warp
            # (consecutive i) then read consecutive memory. With *fold* MT is 2-D
            # (K n, n), row k n + j (see make_tensor).
            k, i = wp.tid()
            acc = wp.float64(0.0)
            for j in range(MT.shape[1]):
                if wp.static(fold):
                    acc = acc + wp.float64(MT[k * MT.shape[1] + j, i]) * x[k, j]
                else:
                    acc = acc + wp.float64(MT[k, j, i]) * x[k, j]
            if mode == 0:
                out[k, i] = b[k, i] - acc
            else:
                out[k, i] = b[k, i] - (diag[k, i] * x[k, i] - acc)

        name = f"residual_{precision}{'_fold' if fold else ''}"
        return wp.kernel(residual, name=name, module=module)

    residual = make_residual()

    def make_contract2(fold: bool = False):
        M = wp.array2d if fold else wp.array3d

        def contract2(VtT: M(dtype=vec), g1: wp.array2d(dtype=wp.float64), g2: wp.array2d(dtype=wp.float64),
                      out1: wp.array2d(dtype=wp.vec3d), out2: wp.array2d(dtype=wp.vec3d)):
            # The contraction of contract for two vectors with one read of the tensor.
            # With *fold* VtT is 2-D (K n, n), row k n + j (see make_tensor).
            k, i = wp.tid()
            a1 = wp.vec3d()
            a2 = wp.vec3d()
            for j in range(VtT.shape[1]):
                if wp.static(fold):
                    v = VtT[k * VtT.shape[1] + j, i]
                else:
                    v = VtT[k, j, i]
                vd = wp.vec3d(wp.float64(v[0]), wp.float64(v[1]), wp.float64(v[2]))
                a1 = a1 + vd * g1[k, j]
                a2 = a2 + vd * g2[k, j]
            out1[k, i] = a1
            out2[k, i] = a2

        name = f"contract2_{precision}{'_fold' if fold else ''}"
        return wp.kernel(contract2, name=name, module=module)

    def make_contract(fold: bool = False):
        M = wp.array2d if fold else wp.array3d

        def contract(VtT: M(dtype=vec), g: wp.array2d(dtype=wp.float64), out: wp.array2d(dtype=wp.vec3d)):
            # out[k, i] = sum_j Vt[k, i, j] g[k, j] with a float64 accumulator; VtT is
            # the transposed tensor (VtT[k, j, i] = Vt[k, i, j]). With *fold* VtT is
            # 2-D (K n, n), row k n + j (see make_tensor).
            k, i = wp.tid()
            acc = wp.vec3d()
            for j in range(VtT.shape[1]):
                if wp.static(fold):
                    v = VtT[k * VtT.shape[1] + j, i]
                else:
                    v = VtT[k, j, i]
                gj = g[k, j]
                acc = acc + wp.vec3d(wp.float64(v[0]) * gj, wp.float64(v[1]) * gj, wp.float64(v[2]) * gj)
            out[k, i] = acc

        name = f"contract_{precision}{'_fold' if fold else ''}"
        return wp.kernel(contract, name=name, module=module)

    contract = make_contract()
    contract2 = make_contract2()

    @wp.kernel(module=module)
    def trefftz(Qh: wp.array2d(dtype=wp.vec3f), Ql: wp.array2d(dtype=wp.vec3f), Q: wp.array2d(dtype=wp.vec3d),
                QN: wp.array2d(dtype=vec),
                PVh: wp.array2d(dtype=wp.vec3f), PVl: wp.array2d(dtype=wp.vec3f), PV: wp.array2d(dtype=wp.vec3d),
                GV: wp.array2d(dtype=wp.float64), D: wp.array(dtype=vec),
                rc2: wp.array(dtype=T), sgroup: wp.array(dtype=wp.int32),
                tgroup: wp.array(dtype=wp.int32), trc2: wp.array(dtype=T), use_tg: int,
                out: wp.array2d(dtype=wp.float64)):
        # Normal wash at Trefftz point i of case k from the 2-D point vortices
        # PV[k, :] with the circulation GV[k, :] about the wake direction D[k].
        k, i = wp.tid()
        qn = QN[k, i]
        d = D[k]
        acc = wp.float64(0.0)
        for j in range(GV.shape[1]):
            r = vec()
            if wp.static(is64):
                r = Q[k, i] - PV[k, j]
            else:
                r = diff2(Qh[k, i], Ql[k, i], PVh[k, j], PVl[k, j])
            c2 = rc2[j]
            if use_tg != 0:
                if tgroup[i] != sgroup[j]:
                    c2 = c2 + trc2[i]
            w = T(_INV_2PI) * wp.dot(wp.cross(d, r), qn) / (wp.dot(r, r) + c2)
            acc = acc + wp.float64(w) * GV[k, j]
        out[k, i] = acc

    @wp.kernel(module=module)
    def case_te(D: wp.array(dtype=wp.vec3d), GK: wp.array(dtype=wp.vec3d), GO: wp.array(dtype=wp.float64),
                ATE: wp.array(dtype=wp.vec3d), BTE: wp.array(dtype=wp.vec3d), A: wp.array(dtype=wp.vec3d),
                n_img: int, dxTh: wp.array3d(dtype=wp.vec3f), dxTl: wp.array3d(dtype=wp.vec3f),
                dTh: wp.array3d(dtype=wp.float32), dTl: wp.array3d(dtype=wp.float32),
                dxTh_i: wp.array3d(dtype=wp.vec3f), dxTl_i: wp.array3d(dtype=wp.vec3f),
                dTh_i: wp.array3d(dtype=wp.float32), dTl_i: wp.array3d(dtype=wp.float32),
                Aih: wp.array2d(dtype=wp.vec3f), Ail: wp.array2d(dtype=wp.vec3f)):
        # The wake-leg data of panel j for case k (see Cases), as float32
        # pairs: d x TE and d . TE of the two trailing-edge points; with ground
        # images also those of the mirrored points with the mirrored
        # direction, and the mirrored bound-vortex point a.
        k, j = wp.tid()
        d = D[k]
        for e in range(2):
            te = ATE[j]
            if e == 1:
                te = BTE[j]
            h, lo = split3(wp.cross(d, te))
            dxTh[k, j, e] = h
            dxTl[k, j, e] = lo
            sh, sl = split1(wp.dot(te, d))
            dTh[k, j, e] = sh
            dTl[k, j, e] = sl
            if n_img != 0:
                gk = GK[k]
                ti = te - (wp.float64(2.0) * (wp.dot(te, gk) - GO[k])) * gk
                di = d - (wp.float64(2.0) * wp.dot(d, gk)) * gk
                h, lo = split3(wp.cross(di, ti))
                dxTh_i[k, j, e] = h
                dxTl_i[k, j, e] = lo
                sh, sl = split1(wp.dot(ti, di))
                dTh_i[k, j, e] = sh
                dTl_i[k, j, e] = sl
        if n_img != 0:
            gk = GK[k]
            a = A[j]
            h, lo = split3(a - (wp.float64(2.0) * (wp.dot(a, gk) - GO[k])) * gk)
            Aih[k, j] = h
            Ail[k, j] = lo

    @wp.kernel(module=module)
    def case_points(D: wp.array(dtype=wp.vec3d), GK: wp.array(dtype=wp.vec3d), P: wp.array(dtype=wp.vec3d),
                    n_img: int, dxPh: wp.array2d(dtype=wp.vec3f), dxPl: wp.array2d(dtype=wp.vec3f),
                    dPh: wp.array2d(dtype=wp.float32), dPl: wp.array2d(dtype=wp.float32),
                    dxPh_i: wp.array2d(dtype=wp.vec3f), dxPl_i: wp.array2d(dtype=wp.vec3f),
                    dPh_i: wp.array2d(dtype=wp.float32), dPl_i: wp.array2d(dtype=wp.float32)):
        # The wake-leg data of evaluation point i for case k (see Cases), as
        # float32 pairs: d x P and d . P, and with ground images the same with
        # the mirrored direction.
        k, i = wp.tid()
        d = D[k]
        p = P[i]
        h, lo = split3(wp.cross(d, p))
        dxPh[k, i] = h
        dxPl[k, i] = lo
        sh, sl = split1(wp.dot(p, d))
        dPh[k, i] = sh
        dPl[k, i] = sl
        if n_img != 0:
            gk = GK[k]
            di = d - (wp.float64(2.0) * wp.dot(d, gk)) * gk
            h, lo = split3(wp.cross(di, p))
            dxPh_i[k, i] = h
            dxPl_i[k, i] = lo
            sh, sl = split1(wp.dot(p, di))
            dPh_i[k, i] = sh
            dPl_i[k, i] = sl

    @wp.kernel(module=module)
    def trefftz_prep(WD: wp.array(dtype=wp.vec3d), te_l: wp.array(dtype=wp.vec3d), te_r: wp.array(dtype=wp.vec3d),
                     cp_frac: wp.array(dtype=wp.float64), GK: wp.array(dtype=wp.vec3d),
                     GO: wp.array(dtype=wp.float64), n_img: int, sg: wp.array2d(dtype=wp.float64),
                     eval_pos: wp.array(dtype=wp.int32), Q: wp.array2d(dtype=wp.vec3d),
                     Qh: wp.array2d(dtype=wp.vec3f), Ql: wp.array2d(dtype=wp.vec3f), QN: wp.array2d(dtype=vec),
                     seg_len: wp.array2d(dtype=wp.float64), PV: wp.array2d(dtype=wp.vec3d),
                     PVh: wp.array2d(dtype=wp.vec3f), PVl: wp.array2d(dtype=wp.vec3f),
                     GV: wp.array2d(dtype=wp.float64), Dn: wp.array(dtype=vec)):
        # The Trefftz-plane geometry of strip s for case k (the geometry of
        # trefftz_induced_drag_batch): the trailing-edge points projected on
        # the plane normal to the wake direction d, the evaluation point at
        # the span fraction of the control point and its normal (written at
        # eval_pos[s] when it is not negative), the projected strip length,
        # and the 2-D point vortices (right and left points, then their
        # ground images) with their circulation.
        k, s = wp.tid()
        n_s = te_l.shape[0]
        w = WD[k]
        d = w / wp.length(w)
        tl = te_l[s]
        tr = te_r[s]
        pl = tl - wp.dot(tl, d) * d
        pr = tr - wp.dot(tr, d) * d
        sv = pr - pl
        seg_len[k, s] = wp.length(sv)
        g = sg[k, s]
        PV[k, s] = pr
        PV[k, n_s + s] = pl
        GV[k, s] = g
        GV[k, n_s + s] = -g
        if wp.static(not is64):
            h, lo = split3(pr)
            PVh[k, s] = h
            PVl[k, s] = lo
            h, lo = split3(pl)
            PVh[k, n_s + s] = h
            PVl[k, n_s + s] = lo
        if n_img != 0:
            gk = GK[k]
            go = GO[k]
            for e in range(2):
                t = tr
                if e == 1:
                    t = tl
                refl = t - (wp.float64(2.0) * (wp.dot(t, gk) - go)) * gk
                pi = refl - wp.dot(refl, d) * d
                c = 2 * n_s + e * n_s + s
                PV[k, c] = pi
                if e == 0:
                    GV[k, c] = -g
                else:
                    GV[k, c] = g
                if wp.static(not is64):
                    h, lo = split3(pi)
                    PVh[k, c] = h
                    PVl[k, c] = lo
        m = eval_pos[s]
        if m >= 0:
            q = pl + cp_frac[s] * sv
            Q[k, m] = q
            if wp.static(not is64):
                h, lo = split3(q)
                Qh[k, m] = h
                Ql[k, m] = lo
            qn = wp.cross(d, sv)
            qn = qn / wp.max(wp.length(qn), wp.float64(1e-300))
            QN[k, m] = tvec(qn)
        if s == 0:
            Dn[k] = tvec(d)

    @wp.kernel(module=module)
    def llt_rhs(D: wp.array(dtype=wp.vec3d), V: wp.array(dtype=wp.float64), direction: wp.array(dtype=wp.vec3d),
                chord: wp.array(dtype=wp.float64), a0: wp.array(dtype=wp.float64),
                diag: wp.array2d(dtype=wp.float64), rhs: wp.array2d(dtype=wp.float64),
                vinf: wp.array(dtype=wp.vec3d)):
        # The terms of the linear lifting line of strip i for case k
        # (solve_llt_linear): the diagonal 2 / (a0 c), the free-stream velocity
        # V u, and its component along the direction n - alpha_L0 a_s (the
        # right-hand side).
        k, i = wp.tid()
        u = V[k] * D[k]
        diag[k, i] = wp.float64(2.0) / (a0[i] * chord[i])
        rhs[k, i] = wp.dot(u, direction[i])
        if i == 0:
            vinf[k] = u

    @wp.kernel(module=module)
    def llt_rhs_rates(D: wp.array(dtype=wp.vec3d), V: wp.array(dtype=wp.float64),
                      omega: wp.array(dtype=wp.vec3d), rp: wp.vec3d, p34: wp.array(dtype=wp.vec3d),
                      direction: wp.array(dtype=wp.vec3d), chord: wp.array(dtype=wp.float64),
                      a0: wp.array(dtype=wp.float64), diag: wp.array2d(dtype=wp.float64),
                      rhs: wp.array2d(dtype=wp.float64), onset: wp.array2d(dtype=wp.vec3d)):
        # The terms of the linear lifting line of strip i for case k with body rates.
        k, i = wp.tid()
        u = V[k] * D[k] - wp.cross(omega[k], p34[i] - rp)
        diag[k, i] = wp.float64(2.0) / (a0[i] * chord[i])
        rhs[k, i] = wp.dot(u, direction[i])
        onset[k, i] = u

    # The variants for arrays whose case stride passes 2^31 bytes: the batched
    # matrices are 2-D (K n, n), so no dimension stride passes Warp's limit
    # (see make_tensor). The results are the same as the 3-D variants.
    fold = SimpleNamespace(tensors={2: make_tensor(2, fold=True)}, contract=make_contract(True),
                           contract2=make_contract2(True), nl_jacobian=make_jacobian(True),
                           nl_project=make_project(True), residual=make_residual(True), normals={2: make_normal(2, fold=True)},
                           wake_table=make_wake_table(True), normal_from_table=make_normal_from_table(True, True))
    ns = SimpleNamespace(T=T, vec=vec, precision=precision, Sources=Sources, Points=Points, Cases=Cases,
                         tensors=tensors, normals=normals, induced=induced, contract=contract, residual=residual,
                         fixed_points=fixed_points, induced_wakes=induced_wakes, induced_img_fixed=induced_img_fixed,
                         Polars=Polars, nl_state=nl_state, nl_trials=nl_trials, nl_jacobian=nl_jacobian,
                         nl_project=nl_project,
                         nl_reduce=nl_reduce, nl_update=nl_update, contract2=contract2, nl_merit=nl_merit,
                         wake_table=wake_table, normal_from_table=normal_from_table, fold=fold,
                         loads_strip=loads_strip, loads_strip_rates=loads_strip_rates, loads_totals=loads_totals,
                         trefftz=trefftz, case_te=case_te, case_points=case_points, trefftz_prep=trefftz_prep,
                         llt_rhs=llt_rhs, llt_rhs_rates=llt_rhs_rates, llt_angle=llt_angle)
    # The influence kernels for a batch without ground images: the same
    # structs, and the kernels that have no code for the images. The wake
    # table keeps its kernel (its image branch is on an argument, and the
    # kernel without it is not faster).
    fold_free = SimpleNamespace(**{**vars(fold), "tensors": {2: make_tensor(2, False, fold=True)},
                                   "normals": {2: make_normal(2, False, fold=True)},
                                   "normal_from_table": make_normal_from_table(False, True)})
    ns.free = SimpleNamespace(**{**vars(ns), "tensors": free_tensors, "normals": free_normals,
                                 "induced": induced_free, "induced_wakes": induced_wakes_free,
                                 "normal_from_table": normal_from_table_free, "fold": fold_free})
    return ns
