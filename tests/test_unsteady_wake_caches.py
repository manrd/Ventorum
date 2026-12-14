# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Check compact wake strip cores against the expanded ring cores."""

from __future__ import annotations

import numpy as np
import pytest

from ventorum import gpu
from ventorum.aero import vortex_ring as vr
from ventorum.unsteady import timedomain as td


@pytest.mark.parametrize("backend", ["numpy", "numba"])
@pytest.mark.parametrize("mode", ["scalar", "strip", "pair"])
@pytest.mark.parametrize("bent", [False, True])
def test_prepared_strip_core_matches_tiled_core(backend, mode, bent):
    """Repeated core radii give the same ring tensor, normal matrix and sum."""
    rng = np.random.default_rng(516)
    m, strips, rows = 7, 3, 4
    p = rng.normal(size=(m, 3))
    corners = rng.normal(size=(strips * rows, 4, 3))
    normals = rng.normal(size=(m, 3))
    gamma = rng.normal(size=strips * rows)
    poly = {}
    if bent:
        poly = {"side_nodes": rng.normal(size=(strips * rows, 2, 1, 3)),
                "side_counts": np.ones((strips * rows, 2), dtype=np.int64)}
    rc = {"scalar": 0.01, "strip": rng.uniform(0.01, 0.1, strips),
          "pair": rng.uniform(0.01, 0.1, (m, strips))}[mode]
    cache = td._WakeCoreCache(strips, backend)
    prepared = cache.get(rc, rows, 0, m)
    tiled = td._tile_wake_rc(rc, rows)
    for fn, args in [(vr.ring_velocity, (p, corners)),
                     (vr.ring_normal_influence, (p, normals, corners))]:
        np.testing.assert_array_equal(fn(*args, prepared, backend=backend, **poly),
                                      fn(*args, tiled, backend=backend, **poly))
        np.testing.assert_array_equal(fn(*args, prepared, backend="numpy", **poly),
                                      fn(*args, tiled, backend="numpy", **poly))
    np.testing.assert_array_equal(
        vr._ring_velocity_sum(p, corners, prepared, gamma, backend=backend, **poly),
        vr._ring_velocity_sum(p, corners, tiled, gamma, backend=backend, **poly),
    )
    reference = vr._ring_velocity_sum(p, corners, tiled, gamma, backend="numpy", **poly)
    np.testing.assert_array_equal(vr._ring_velocity_sum(p, corners, prepared, gamma, backend="numpy", **poly),
                                  reference)
    np.testing.assert_allclose(vr._ring_velocity_sum(p, corners, prepared, gamma, backend=backend, **poly),
                               reference, rtol=0.0, atol=max(1e-14, 1e-12 * np.max(np.abs(reference))))
    if backend == "numba":
        assert prepared.packed[0].shape[1] <= strips
        assert cache.get(rc, rows + 1, 0, m) is prepared
    error = np.max(np.abs(vr._ring_velocity_sum(p, corners, prepared, gamma, backend=backend, **poly) - reference))
    print(f"strip cores {backend} {mode} bent={bent}: same-backend difference=0; "
          f"numpy difference={error:.17g}")


@pytest.mark.gpu
@pytest.mark.parametrize("gpu_backend", ["warp", "torch"])
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("pairwise", [False, True])
@pytest.mark.parametrize("bent", [False, True])
def test_gpu_strip_cores_match_tiled_cores(gpu_backend, precision, pairwise, bent):
    """Both GPU backends keep compact wake cores and preserve the ring results."""
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    if gpu_backend == "warp" and not gpu.warp_available():
        pytest.skip("Warp is unavailable.")
    import torch

    from ventorum.gpu import ring_kernels as rk

    old = gpu.get_kernel_backend()
    gpu.set_kernel_backend(gpu_backend)
    try:
        rng = np.random.default_rng(512)
        m, strips, rows = 5, 3, 4
        points = rng.normal(size=(m, 3))
        corners = rng.normal(size=(strips * rows, 4, 3))
        gamma = rng.normal(size=strips * rows)
        normals = rng.normal(size=(m, 3))
        poly = {}
        if bent:
            poly = {"side_nodes": rng.normal(size=(strips * rows, 2, 1, 3)),
                    "side_counts": np.ones((strips * rows, 2), dtype=np.int64)}
        rc = rng.uniform(0.01, 0.1, (m, strips) if pairwise else strips)
        rc_g = torch.tensor(rc, dtype=torch.float64, device="cuda")
        compact = td._tile_wake_rc_gpu(rc_g, rows)
        tiled = td._tile_wake_rc(rc, rows)
        for fn, args in [(rk.ring_velocity_gpu, (points, corners)),
                         (rk.ring_normal_influence_gpu, (points, normals, corners))]:
            np.testing.assert_array_equal(fn(*args, compact, precision=precision, **poly),
                                          fn(*args, tiled, precision=precision, **poly))
        actual = rk.ring_velocity_sum_gpu(points, corners, compact, gamma, precision=precision, **poly).cpu().numpy()
        expected = rk.ring_velocity_sum_gpu(points, corners, tiled, gamma, precision=precision, **poly).cpu().numpy()
        np.testing.assert_array_equal(actual, expected)
        reference = vr._ring_velocity_sum(points, corners, tiled, gamma, backend="numpy", **poly)
        np.testing.assert_allclose(actual, reference, rtol=0.0,
                                   atol=max(1e-14, (1e-12 if precision == "float64" else 1e-5) * np.max(np.abs(reference))))
        packed, _ = rk._pack_rc2_gpu(compact, m, strips * rows, torch.float64)
        assert packed.shape[0] == strips
        print(f"strip cores {gpu_backend} {precision} pairwise={pairwise} bent={bent}: "
              f"same-backend difference=0; numpy difference={np.max(np.abs(actual - reference)):.17g}")
    finally:
        gpu.release()
        gpu.set_kernel_backend(old)
