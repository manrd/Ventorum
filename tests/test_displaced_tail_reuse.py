"""Displaced-tail scalar quadrature reuse against the numpy reference."""

import numpy as np
import pytest

from ventorum import gpu
from ventorum.aero import vortex
from ventorum.unsteady import tail


def _inputs(aft=False):
    points = np.array([[-3.0, 0.1, 0.3], [-0.01, 0.5, 0.02], [-2.0, -0.8, 0.2]])
    if aft:
        points[1, 0] = 0.7
    edges = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    directions = np.tile([1.0, 0.0, 0.0], (2, 1))
    return points, edges[:-1], edges[1:], directions


@pytest.mark.parametrize("backend", ["numpy", "numba"])
@pytest.mark.parametrize("kappa", [0.0, 0.002, 0.2, 20.0])
@pytest.mark.parametrize("aft", [False, True])
def test_displaced_plan_parity(monkeypatch, backend, kappa, aft):
    monkeypatch.setattr(vortex, "_kernel_backend", backend)
    points, left, right, direction = _inputs(aft)
    rc = np.array([[0.001, 0.002], [0.003, 0.004], [0.005, 0.006]])
    plan = tail._DisplacedTailPlan(points, left, right, direction, kappa, 3.0, rc)
    random = np.random.default_rng(14)
    for _ in range(3):
        ul, ur = random.normal(size=(2, 2, 3))
        expected = tail.displaced_steady_tail_velocity(points, left, right, direction, ul, ur, kappa, 3.0, rc)
        got = plan.velocity(ul, ur)
        error = float(np.max(np.abs(got - expected)))
        print("displaced_max_abs", backend, kappa, aft, error)
        assert error <= max(1e-12 * float(np.max(np.abs(expected))), 1e-14)
    if not aft and kappa:
        assert plan.n_filaments == 3


def test_scalar_integrals_reused(monkeypatch):
    count = 0
    original = tail._displaced_contour_integrals
    def counted(*args, **kwargs):
        nonlocal count
        count += args[0].size
        return original(*args, **kwargs)
    monkeypatch.setattr(tail, "_displaced_contour_integrals", counted)
    points, left, right, direction = _inputs()
    plan = tail._DisplacedTailPlan(points, left, right, direction, 0.2, 3.0, 0.001)
    for u in np.eye(3):
        plan.velocity(u, u)
    assert count == len(points) * 3


def test_direction_keys_and_chunks(monkeypatch):
    """Different directions at one start stay separate, with bounded chunks."""
    points, left, right, direction = _inputs()
    direction[1] = [1.0, 0.1, 0.0]
    direction[1] /= np.linalg.norm(direction[1])
    monkeypatch.setattr(tail, "_TAIL_CHUNK_BYTES", 1024)
    plan = tail._DisplacedTailPlan(points, left, right, direction, 0.2, 3.0, 0.001)
    assert plan.n_filaments == 4
    u = np.array([0.1, 0.3, -0.2])
    reference = tail.displaced_steady_tail_velocity(points, left, right, direction, u, -u, 0.2, 3.0, 0.001)
    actual = plan.velocity(u, -u)
    assert np.max(np.abs(actual - reference)) <= max(1e-12 * float(np.max(np.abs(reference))), 1e-14)


def test_empty_plan():
    points, left, right, direction = _inputs()
    plan = tail._DisplacedTailPlan(points[:0], left, right, direction, 0.2, 3.0, 0.001)
    assert plan.velocity(np.zeros(3), np.zeros(3)).shape == (0, 2, 3)


@pytest.mark.gpu
@pytest.mark.parametrize("aft", [False, True])
@pytest.mark.parametrize("ground", [False, True])
@pytest.mark.parametrize("kappa", [0.0, 0.002, 0.2, 20.0])
def test_displaced_plan_gpu(aft, ground, kappa):
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    from ventorum.aero.system import GroundPlane
    from ventorum.gpu import ring_kernels as kernels
    from ventorum.unsteady.tail_gpu import _DisplacedTailPlanGPU

    points, left, right, direction = _inputs(aft)
    plane = GroundPlane(np.array([0.0, 0.0, 1.0]), -0.5) if ground else None
    plan = _DisplacedTailPlanGPU(points, left, right, direction, kappa, 3.0, 0.001, ground=plane)
    random = np.random.default_rng(14)
    for _ in range(3):
        ul, ur = random.normal(size=(2, 2, 3))
        expected = kernels.displaced_steady_tail_velocity_gpu(
            points, left, right, direction, ul, ur, kappa, 3.0, 0.001, ground=plane,
        )
        got = plan.velocity(ul, ur).cpu().numpy()
        error = float(np.max(np.abs(got - expected)))
        print("displaced_gpu_max_abs", kappa, aft, ground, error)
        assert error <= max(1e-12 * float(np.max(np.abs(expected))), 1e-14)
