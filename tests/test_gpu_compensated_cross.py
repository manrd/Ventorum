# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests of the compensated float32 products of :mod:`ventorum.gpu.compensated`.

The float32 Warp kernels compute the collinearity-sensitive cross product
``(b - a) x (P - a) = (P - a) x (P - b)`` of a vortex segment from float32
pairs with error-free transformations, and not in float64. The tests
compare the compensated products with the float64 products of the same
points: points on the segment line, on the extended line, near the line,
and points in general position, at coordinate offsets from 0 to 1e4 m. A
plain float32 product of the same differences must fail the same bound for
points on the line: there it gives float32 rounding noise and not zero (the
bound is sharp enough to see a missing guard).
"""

from __future__ import annotations

import numpy as np
import pytest

wp = pytest.importorskip("warp")

from ventorum import gpu  # noqa: E402
from ventorum.gpu.compensated import pair_cross3, pair_dot3, pair_sub3  # noqa: E402

# Float32 floor of the GPU guard and parity tests (tests/test_gpu_ring_kernels.py).
TOL32 = 2e-5
OFFSETS = (0.0, 1e2, 1e3, 1e4)


@wp.kernel
def _products(
    Ph: wp.array(dtype=wp.vec3f),
    Pl: wp.array(dtype=wp.vec3f),
    Ah: wp.array(dtype=wp.vec3f),
    Al: wp.array(dtype=wp.vec3f),
    Bh: wp.array(dtype=wp.vec3f),
    Bl: wp.array(dtype=wp.vec3f),
    cross_c: wp.array(dtype=wp.vec3f),
    dot_c: wp.array(dtype=wp.float32),
    cross_plain: wp.array(dtype=wp.vec3f),
):
    i = wp.tid()
    rah, ral = pair_sub3(Ph[i], Pl[i], Ah[i], Al[i])
    rbh, rbl = pair_sub3(Ph[i], Pl[i], Bh[i], Bl[i])
    cross_c[i] = pair_cross3(rah, ral, rbh, rbl)
    dot_c[i] = pair_dot3(rah, ral, rbh, rbl)
    ra = (Ph[i] - Ah[i]) + (Pl[i] - Al[i])
    rb = (Ph[i] - Bh[i]) + (Pl[i] - Bl[i])
    cross_plain[i] = wp.cross(ra, rb)


@pytest.fixture
def cuda():
    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")
    wp.init()
    return "cuda:0"


def _pair(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hi = x.astype(np.float32)
    lo = (x - hi.astype(np.float64)).astype(np.float32)
    return hi, lo


def _guard_points(offset: float, seed: int = 5):
    """Return the segment ends a, b and the points P [m] of the guard cases at *offset*."""
    rng = np.random.default_rng(seed)
    n = 64
    shift = offset * np.array([1.0, -0.7, 0.3])
    a = rng.uniform(-1.0, 1.0, size=(n, 3)) + shift
    u = rng.normal(size=(n, 3))
    u *= rng.uniform(0.01, 1.0, size=(n, 1)) / np.linalg.norm(u, axis=1)[:, None]
    b = a + u
    # A unit normal of each segment for the points near the line.
    nrm = np.cross(u, rng.normal(size=(n, 3)))
    nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    groups = {
        "on the segment": [a + t * u for t in (0.13, 0.5, 0.91)],
        "on the extended line": [a + t * u for t in (-2.0, -0.3, 1.4, 3.0)],
        "near the line": [a + 0.4 * u + h * nrm for h in (1e-6, 1e-4, 1e-2)],
        "general": [a + rng.uniform(-1.0, 1.0, size=(n, 3))],
    }
    out = {}
    for name, pts in groups.items():
        k = len(pts)
        out[name] = (np.tile(a, (k, 1)), np.tile(b, (k, 1)), np.concatenate(pts))
    return out


def _run(dev, a, b, p):
    arrs = []
    for x in (p, a, b):
        hi, lo = _pair(x)
        arrs += [wp.array(hi, dtype=wp.vec3f, device=dev), wp.array(lo, dtype=wp.vec3f, device=dev)]
    m = len(p)
    cc = wp.zeros(m, dtype=wp.vec3f, device=dev)
    dc = wp.zeros(m, dtype=wp.float32, device=dev)
    cp = wp.zeros(m, dtype=wp.vec3f, device=dev)
    wp.launch(_products, dim=m, inputs=[*arrs, cc, dc, cp], device=dev)
    return cc.numpy().astype(float), dc.numpy().astype(float), cp.numpy().astype(float)


def _bound(a, b, p, c64):
    """Return the allowed error [m^2] of the compensated cross product per point.

    The float32 rounding of the result (2^-23 |c64|, two units), plus the
    representation error of the pairs and the float64 reference (about
    2^-46 of the coordinate magnitude times the lengths, and 2^-44 of the
    product of the lengths).
    """
    u = np.linalg.norm(b - a, axis=1)
    w = np.linalg.norm(p - a, axis=1)
    x = np.max(np.abs(np.stack([a, b, p])), axis=(0, 2))
    return 2.0**-23 * np.linalg.norm(c64, axis=1) + 2.0**-46 * x * (u + w) + 2.0**-44 * u * w


@pytest.mark.gpu
@pytest.mark.parametrize("offset", OFFSETS)
def test_compensated_cross_equals_float64_cross_on_guard_cases(cuda, offset):
    """The compensated cross product equals the float64 guard product within the round-off of the pairs."""
    for name, (a, b, p) in _guard_points(offset).items():
        c64 = np.cross(b - a, p - a)
        cc, _, _ = _run(cuda, a, b, p)
        err = np.linalg.norm(cc - c64, axis=1)
        assert np.all(err <= _bound(a, b, p, c64)), (name, offset, float(np.max(err / _bound(a, b, p, c64))))
        # The float32 floor of the guard tests, on the scale |b - a| |P - a| of the product.
        scale = np.linalg.norm(b - a, axis=1) * np.linalg.norm(p - a, axis=1)
        assert np.max(err / scale) <= TOL32, (name, offset, float(np.max(err / scale)))


@pytest.mark.gpu
@pytest.mark.parametrize("offset", OFFSETS)
@pytest.mark.parametrize("case", ["on the segment", "on the extended line"])
def test_plain_float32_cross_fails_the_bound_on_the_line(cuda, offset, case):
    """Without the guard (plain float32 product of the float32 differences) the bound fails on the line."""
    a, b, p = _guard_points(offset)[case]
    c64 = np.cross(b - a, p - a)
    _, _, plain = _run(cuda, a, b, p)
    assert np.any(np.linalg.norm(plain - c64, axis=1) > _bound(a, b, p, c64))


@pytest.mark.gpu
@pytest.mark.parametrize("offset", OFFSETS)
def test_compensated_dot_equals_float64_dot(cuda, offset):
    """The compensated dot product (used by the steady wake rays) equals the float64 dot product."""
    for name, (a, b, p) in _guard_points(offset).items():
        ra, rb = p - a, p - b
        d64 = np.einsum("ij,ij->i", ra, rb)
        _, dc, _ = _run(cuda, a, b, p)
        x = np.max(np.abs(np.stack([a, b, p])), axis=(0, 2))
        na, nb = np.linalg.norm(ra, axis=1), np.linalg.norm(rb, axis=1)
        bound = 2.0**-23 * np.abs(d64) + 2.0**-46 * x * (na + nb) + 2.0**-44 * na * nb
        assert np.all(np.abs(dc - d64) <= bound), (name, offset)
