"""A repeated triangle corner must not add a solid angle at its closing edge."""

import numpy as np
import pytest

from ventorum.panel3d import kernels


def _case():
    axis = np.array([0.3, -0.5, 0.8])
    axis /= np.linalg.norm(axis)
    skew = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    rotation = np.eye(3) + np.sin(0.7) * skew + (1 - np.cos(0.7)) * skew @ skew
    corners = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.3, 0.8, 0.0]]) @ rotation.T
    corners += np.array([0.37, -0.21, 0.13])
    a, b, c = corners
    normal = np.cross(b - a, c - a)
    normal /= np.linalg.norm(normal)
    t = np.linspace(0.05, 0.95, 101)
    edge = c + t[:, None] * (a - c)
    points = np.vstack([edge + h * normal for h in (1e-7, 1e-9, 1e-10, 1e-12)])
    return points, np.array([[a, b, c, c]]), np.array([[a, b, c, a]]), normal


@pytest.mark.parametrize("backend", ["numpy", "numba", "torch"])
def test_triangle_closing_edge_has_no_degenerate_solid_angle(backend):
    points, triangle, equivalent, normal = _case()
    expected = kernels.doublet_potential(points, equivalent, far_ratio=np.inf)
    expected_velocity = kernels.source_velocity(points, equivalent, far_ratio=np.inf) @ normal
    if backend == "numpy":
        potential = kernels.doublet_potential(points, triangle, far_ratio=np.inf)
        velocity = kernels.source_velocity(points, triangle, far_ratio=np.inf) @ normal
    elif backend == "numba":
        from ventorum.panel3d import kernels_numba as module

        potential = module.influence_matrices_numba(points, triangle, far_ratio=np.inf)[1]
        velocity = module.source_velocity_numba(points, triangle, far_ratio=np.inf) @ normal
        expected = module.influence_matrices_numba(points, equivalent, far_ratio=np.inf)[1]
        expected_velocity = module.source_velocity_numba(points, equivalent, far_ratio=np.inf) @ normal
    else:
        torch = pytest.importorskip("torch")
        from ventorum.panel3d import kernels_torch as module

        geometry = module._Geometry(triangle, np.finfo(float).eps, torch.float64, "cpu")
        pts = torch.from_numpy(points)
        local = module._local(pts[:, 0, None], pts[:, 1, None], pts[:, 2, None], geometry)
        potential = module._solid_angle(*local, geometry).numpy() / (4 * np.pi)
        reference_geometry = module._Geometry(equivalent, np.finfo(float).eps, torch.float64, "cpu")
        reference_local = module._local(pts[:, 0, None], pts[:, 1, None], pts[:, 2, None], reference_geometry)
        expected = module._solid_angle(*reference_local, reference_geometry).numpy() / (4 * np.pi)
        # The PyTorch panel backend exposes potentials only.
        velocity = expected_velocity
    np.testing.assert_allclose(potential, expected, atol=1e-6, rtol=0)
    np.testing.assert_allclose(velocity, expected_velocity, atol=1e-6, rtol=0)
    # At h = 1e-12 m, coordinate round-off changes the height-to-edge
    # ratio. The limit still excludes a spurious half turn of solid angle.
    np.testing.assert_allclose(potential, -0.25, atol=1e-4, rtol=0)
    np.testing.assert_allclose(potential[:101], kernels.doublet_potential(points[:101], equivalent, far_ratio=np.inf),
                               atol=1e-6, rtol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["warp", "torch"])
def test_gpu_triangle_closing_edge(backend):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("A CUDA GPU is required.")
    if backend == "warp":
        pytest.importorskip("warp")
        from ventorum.panel3d import kernels_warp as module
    else:
        from ventorum.panel3d import kernels_torch as module
    points, triangle, equivalent, normal = _case()
    influence = getattr(module, "influence_matrices_" + backend)

    def host(value):
        # The kernels take host arrays and can return device tensors.
        return value.cpu().numpy() if hasattr(value, "cpu") else np.asarray(value)

    actual = host(influence(points, triangle, far_ratio=np.inf)[1])
    expected = host(influence(points, equivalent, far_ratio=np.inf)[1])
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)
    # Against numpy, the GPU kernels agree to about 1.5e-5 at the points
    # 1e-12 above the edge, also before the closing-edge fix (a property of
    # the existing GPU arithmetic in this singular limit). The defect was an
    # error of 0.25, so 1e-4 still detects it.
    np.testing.assert_allclose(actual, kernels.doublet_potential(points, equivalent, far_ratio=np.inf),
                               atol=1e-4, rtol=0)
