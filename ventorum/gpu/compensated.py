# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Compensated float32 arithmetic for the float32 Warp kernels (error-free transformations).

The float32 kernels of :mod:`ventorum.gpu.kernels` and
:mod:`ventorum.gpu.ring_kernels` store each float64 point x as a float32
pair ``(hi, lo)`` with ``x = hi + lo`` to about 1e-15 relative (Dekker 1971).
The functions of this module use these pairs to compute two quantities
that plain float32 arithmetic gets wrong when the coordinates are large
compared with the distances:

* ``pair_sub3``: the difference ``a - b`` of two points [m] as a
  normalised float32 pair (a "double-float" value), with an absolute error
  of about ``2^-47 max(|a|, |b|)``.
* ``pair_cross3``: the cross product ``x x y`` [m^2] of two double-float
  vectors, rounded to float32. With ``x = P - a`` and ``y = P - b`` it is
  the collinearity-sensitive product ``(b - a) x (P - a)`` of a vortex
  segment ``a -> b`` at the point P. A point on the segment line gives a
  result at the level of the pair representation (about
  ``2^-46 |x| |y|``), and not float32 rounding noise
  (``2^-24 |x| |y|``).
* ``pair_dot3``: the dot product ``x . y`` [m^2] of two double-float
  vectors, rounded to float32.

The functions replace a float64 evaluation of the same products. Consumer
GPUs run float64 at 1/32 of the float32 rate or less, so the float32
operations of the error-free transformations cost less than the float64
products.

Method
------
* ``two_sum``: the sum ``a + b = s + e`` with ``s = fl(a + b)`` and the
  exact error e, in six float32 operations, without a condition on the
  magnitudes (the algorithm TwoSum of Knuth, as given by Ogita, Rump
  and Oishi 2005).
* ``two_prod``: the product ``a b = p + e`` with ``p = fl(a b)`` and the
  exact error ``e = fma(a, b, -p)`` (the FMA form of TwoProduct in
  Ogita, Rump and Oishi 2005; the exact product of Dekker 1971).
* The double-float difference and the products then follow the
  compensated dot product ``Dot2`` of Ogita, Rump and Oishi (2005): the
  leading products are error-free, and
  all error terms and the products with a low part are summed in a
  float32 correction term that is added once at the end.

The fused multiply-add is the CUDA ``fmaf`` function (one rounding). The
leading products use the CUDA ``__fmul_rn`` function: the CUDA compiler
contracts a plain product and a following addition into one fused
multiply-add, and the error terms of TwoSum and TwoProduct are then wrong.
The module also needs that the compiler does not reassociate float32
additions: Warp compiles without fast-math by default, and the kernels of
Ventorum do not set the fast-math option.

References
----------
* T. J. Dekker, "A floating-point technique for extending the available
  precision", Numerische Mathematik 18, 1971, pp. 224-242.
* T. Ogita, S. M. Rump and S. Oishi, "Accurate sum and dot product",
  SIAM Journal on Scientific Computing 26(6), 2005, pp. 1955-1988.
"""

# No "from __future__ import annotations": Warp reads the type annotations of
# the functions at definition time.
import warp as wp


@wp.func_native("return fmaf(a, b, c);")
def fma32(a: wp.float32, b: wp.float32, c: wp.float32) -> wp.float32:
    """Return ``a b + c`` with one rounding (CUDA ``fmaf``)."""
    ...


@wp.func_native("return __fmul_rn(a, b);")
def mul32(a: wp.float32, b: wp.float32) -> wp.float32:
    """Return ``fl(a b)`` that the compiler never contracts into a fused multiply-add (CUDA ``__fmul_rn``)."""
    ...


@wp.func_native("return fma(a, b, c);")
def fma64(a: wp.float64, b: wp.float64, c: wp.float64) -> wp.float64:
    """Return ``a b + c`` with one rounding (CUDA ``fma``)."""
    ...


@wp.func_native("""
#ifdef __CUDACC__
    return __dmul_rn(a, b);
#else
    return a * b;
#endif
""")
def mul64(a: wp.float64, b: wp.float64) -> wp.float64:
    """Return ``fl(a b)`` that the compiler never contracts into a fused multiply-add (CUDA ``__dmul_rn``).

    Only the CUDA compiler has this function. The build of a kernel module for
    the CPU device takes the plain product. The solves run these kernels on
    the GPU only.
    """
    ...


@wp.func
def two_sum(a: wp.float32, b: wp.float32):
    """Return ``(s, e)`` with ``s = fl(a + b)`` and the exact error e (``a + b = s + e``): TwoSum."""
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, e


@wp.func
def two_sum3(a: wp.vec3f, b: wp.vec3f):
    """Return :func:`two_sum` per component of two float32 vectors."""
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, e


@wp.func
def two_prod(a: wp.float32, b: wp.float32):
    """Return ``(p, e)`` with ``p = fl(a b)`` and the exact error e (``a b = p + e``): TwoProduct with FMA."""
    # mul32: a plain product p could be contracted with a later addition
    # (p - q into fma(a, b, -q)), and the error terms would then be wrong.
    p = mul32(a, b)
    return p, fma32(a, b, -p)


@wp.func
def pair_sub3(ah: wp.vec3f, al: wp.vec3f, bh: wp.vec3f, bl: wp.vec3f):
    """Return the difference ``(ah + al) - (bh + bl)`` [m] as a normalised float32 pair ``(h, l)``.

    The difference of the high parts is error-free (TwoSum). The low parts
    and the error are added, and TwoSum normalises the result
    (``|l| <= ulp(h) / 2``).
    """
    s, e = two_sum3(ah, -bh)
    t = (al - bl) + e
    return two_sum3(s, t)


@wp.func
def det2(
    ah: wp.float32, al: wp.float32, bh: wp.float32, bl: wp.float32,
    ch: wp.float32, cl: wp.float32, dh: wp.float32, dl: wp.float32,
):
    """Return ``a b - c d`` of double-float values ``(h, l)``, rounded to float32 (Dot2 of length 2).

    The products of the high parts are error-free (TwoProduct), and their
    difference uses TwoSum. The errors and the products with one low part
    go into one float32 correction term. The products of two low parts
    (about 2^-48 relative) are not used.
    """
    p, pe = two_prod(ah, bh)
    q, qe = two_prod(ch, dh)
    s, se = two_sum(p, -q)
    t = se + (pe - qe)
    t = fma32(ah, bl, t)
    t = fma32(al, bh, t)
    t = fma32(-ch, dl, t)
    t = fma32(-cl, dh, t)
    return s + t


@wp.func
def pair_cross3(xh: wp.vec3f, xl: wp.vec3f, yh: wp.vec3f, yl: wp.vec3f):
    """Return the compensated cross product ``x x y`` of double-float vectors, rounded to float32."""
    return wp.vec3f(
        det2(xh[1], xl[1], yh[2], yl[2], xh[2], xl[2], yh[1], yl[1]),
        det2(xh[2], xl[2], yh[0], yl[0], xh[0], xl[0], yh[2], yl[2]),
        det2(xh[0], xl[0], yh[1], yl[1], xh[1], xl[1], yh[0], yl[0]),
    )


@wp.func
def pair_dot3(xh: wp.vec3f, xl: wp.vec3f, yh: wp.vec3f, yl: wp.vec3f):
    """Return the compensated dot product ``x . y`` of double-float vectors, rounded to float32 (Dot2)."""
    p0, e0 = two_prod(xh[0], yh[0])
    p1, e1 = two_prod(xh[1], yh[1])
    p2, e2 = two_prod(xh[2], yh[2])
    s, f1 = two_sum(p0, p1)
    s, f2 = two_sum(s, p2)
    t = (e0 + e1) + (e2 + (f1 + f2))
    t = fma32(xh[0], yl[0], t)
    t = fma32(xl[0], yh[0], t)
    t = fma32(xh[1], yl[1], t)
    t = fma32(xl[1], yh[1], t)
    t = fma32(xh[2], yl[2], t)
    t = fma32(xl[2], yh[2], t)
    return s + t
