"""Round-off and work-count checks for harmonic assembly reuse."""

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero import vortex
from ventorum.aero.system import make_ground_plane
from ventorum.geometry.lattice import build_lattice
from ventorum.unsteady.derivatives import _solve_pure_pitch_rate_responses
from ventorum.unsteady.harmonic import _HarmonicRingSystem
from ventorum.unsteady import harmonic, tail


def _system(*, ground=True, alpha=4.0, beta=0.0, control=False):
    """Build a small loaded system; lengths are in m and angles are in deg."""
    wing = vt.LiftingSurface(
        name="wing", semi_span=3.0, n_panels=4,
        sections=[vt.WingSection(y_frac=0.0, chord=1.2), vt.WingSection(y_frac=1.0, chord=0.8)],
        controls=([vt.ControlSurface(name="flap", eta_start=0.0, eta_end=1.0, hinge_x_c=0.75)]
                  if control else []),
    )
    ac = vt.Aircraft(surfaces=[wing], ref_point=np.array([0.25, 0.0, 0.0]))
    ac.compute_reference_values()
    lat = build_lattice(ac, n_chord=4)
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(alpha), beta=np.radians(beta),
                              h=1.0 if ground else None)
    plane = (make_ground_plane(lat, cond.h, cond.alpha, cond.beta, ref_point=ac.ref_point, height_ref="ref")
             if ground else None)
    return _HarmonicRingSystem(lat, cond, S_ref=ac.S_ref, b_ref=ac.b_ref, c_ref=ac.c_ref,
                               ground=plane, ref_point=ac.ref_point, controls=("flap",) if control else ())


def _check_pitch_rate(system, monkeypatch):
    """Compare one extra column with the original separate pass [1/rad]."""
    k = np.array([0.0, 0.001, 0.1, 0.3, 0.1])
    counts = {"wake": 0, "tail": 0}
    for name, label in (("wake_matrix", "wake"), ("_tail_load_matrices", "tail")):
        original = getattr(system, name)
        def counted(*args, _original=original, _label=label, **kwargs):
            counts[_label] += 1
            return _original(*args, **kwargs)
        monkeypatch.setattr(system, name, counted)
    response = system.solve(k, _pure_pitch_rate=True)
    before = counts.copy()
    result, combined = _solve_pure_pitch_rate_responses(system, response, k)
    assert not combined
    assert counts == before
    response.pure_pitch_rate = None
    reference, combined = _solve_pure_pitch_rate_responses(system, response, k)
    assert not combined
    scale = float(np.max(np.abs(reference)))
    error = float(np.max(np.abs(result - reference)))
    backend = f"gpu_{system.precision}" if system.device == "gpu" else f"cpu_{vortex._kernel_backend}"
    print("pure_pitch_rate_max_abs", backend, error)
    assert error <= max(1e-12 * scale, 1e-14)
    np.testing.assert_array_equal(result[0], np.zeros(6))
    np.testing.assert_array_equal(result[2], result[4])
    assert counts["wake"] == before["wake"] + 4
    assert counts["tail"] == before["tail"] + (4 if system.has_mean_load else 0)


@pytest.mark.parametrize("alpha,beta", [(4.0, 0.0), (0.0, 5.0)])
@pytest.mark.parametrize("control", [False, True])
@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_pitch_rate_shared_column(monkeypatch, alpha, beta, control, backend):
    monkeypatch.setattr(vortex, "_kernel_backend", backend)
    _check_pitch_rate(_system(alpha=alpha, beta=beta, control=control), monkeypatch)


@pytest.mark.gpu
@pytest.mark.parametrize("control", [False, True])
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_pitch_rate_shared_column_gpu(monkeypatch, control, precision):
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    previous = gpu.get_device(), gpu.get_precision()
    try:
        gpu.set_device("gpu")
        gpu.set_precision(precision)
        system = _system(control=control)
        assert system.device == "gpu"
        _check_pitch_rate(system, monkeypatch)
    finally:
        gpu.set_device(previous[0])
        gpu.set_precision(previous[1])


def _check_load_points(monkeypatch, control):
    system = _system(control=control)
    assert len(system.P_kernel) < len(system.P_load)
    k = [0.0, 0.001, 0.2]
    result = system.solve(k, _pure_pitch_rate=True)
    monkeypatch.setattr(harmonic, "_load_point_indices", lambda points, single_core:
                        (np.arange(len(points)), np.arange(len(points))))
    original = _system(control=control)
    assert len(original.P_kernel) == len(original.P_load)
    reference = original.solve(k, _pure_pitch_rate=True)
    for motion in ("heave", "pitch", *system.control_names):
        actual = getattr(result, motion) if motion in ("heave", "pitch") else result.controls[motion]
        expected = getattr(reference, motion) if motion in ("heave", "pitch") else reference.controls[motion]
        for name in ("CL", "CD", "CY", "Cl", "Cm", "Cn", "strip_cl"):
            a, b = getattr(actual, name), getattr(expected, name)
            error = float(np.max(np.abs(a - b)))
            backend = f"gpu_{system.precision}" if system.device == "gpu" else f"cpu_{vortex._kernel_backend}"
            print("merged_load_max_abs", backend, motion, name, error)
            assert error <= max(1e-12 * float(np.max(np.abs(b))), 1e-14)
    assert np.max(np.abs(result.pure_pitch_rate - reference.pure_pitch_rate)) <= max(
        1e-12 * float(np.max(np.abs(reference.pure_pitch_rate))), 1e-14,
    )


@pytest.mark.parametrize("control", [False, True])
@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_load_point_reuse(monkeypatch, control, backend):
    monkeypatch.setattr(vortex, "_kernel_backend", backend)
    _check_load_points(monkeypatch, control)


def test_multiple_core_groups_keep_all_points():
    points = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
    first, inverse = harmonic._load_point_indices(points, False)
    np.testing.assert_array_equal(first, [0, 1])
    np.testing.assert_array_equal(inverse, [0, 1])


def test_tail_cache_frequency_and_budget(monkeypatch):
    """Reuse one geometry, replace old frequencies and enforce the byte cap."""
    system = _HarmonicRingSystem.__new__(_HarmonicRingSystem)
    points = np.array([[-2.0, 0.0, 0.1]])
    args = (np.array([[0.0, -0.5, 0.0]]), np.array([[0.0, 0.5, 0.0]]), np.array([1.0, 0.0, 0.0]))
    first = system._displaced_tail_plan(points, *args, 0.2, 5.0, 0.001)
    assert system._displaced_tail_plan(points.copy(), *args, 0.2, 5.0, 0.001) is first
    changed = system._displaced_tail_plan(points, *args, 0.3, 5.0, 0.001)
    assert changed is not first
    assert list(system._tail_plans.values()) == [changed]
    u = np.array([0.0, 0.0, 1.0])
    expected = tail.displaced_steady_tail_velocity(points, *args, u, u, 0.3, 5.0, 0.001)
    np.testing.assert_allclose(changed.velocity(u, u), expected, rtol=1e-12, atol=1e-14)
    monkeypatch.setattr(harmonic, "_GPU_SOLVE_BATCH_BYTES", first.nbytes + 1)
    second = system._displaced_tail_plan(points - 1.0, *args, 0.3, 5.0, 0.001)
    assert list(system._tail_plans.values()) == [second]
    third = system._displaced_tail_plan(points, *args, 0.4, 5.0, 0.001)
    assert list(system._tail_plans.values()) == [third]
    monkeypatch.setattr(harmonic, "_GPU_SOLVE_BATCH_BYTES", 1)
    system._displaced_tail_plan(points, *args, 0.5, 5.0, 0.001)
    assert not system._tail_plans


@pytest.mark.gpu
@pytest.mark.parametrize("control", [False, True])
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_load_point_reuse_gpu(monkeypatch, control, precision):
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    previous = gpu.get_device(), gpu.get_precision()
    try:
        gpu.set_device("gpu")
        gpu.set_precision(precision)
        _check_load_points(monkeypatch, control)
    finally:
        gpu.set_device(previous[0])
        gpu.set_precision(previous[1])


@pytest.mark.parametrize("backend", ["numpy", "numba"])
@pytest.mark.parametrize("ground", [False, True])
@pytest.mark.parametrize("control", [False, True])
def test_cached_tail_system_parity(monkeypatch, backend, ground, control):
    """All motion and strip outputs retain the separate numpy-tail results."""
    monkeypatch.setattr(vortex, "_kernel_backend", backend)
    system = _system(ground=ground, control=control)
    k = [0.0, 0.001, 0.2]
    got = system.solve(k)
    monkeypatch.setattr(system, "_displaced_tail_velocity", tail.displaced_steady_tail_velocity)
    expected = system.solve(k)
    for motion in ("heave", "pitch", *system.control_names):
        a = getattr(got, motion) if motion in ("heave", "pitch") else got.controls[motion]
        b = getattr(expected, motion) if motion in ("heave", "pitch") else expected.controls[motion]
        for name in ("CL", "CD", "CY", "Cl", "Cm", "Cn", "strip_cl"):
            actual, reference = getattr(a, name), getattr(b, name)
            error = float(np.max(np.abs(actual - reference)))
            print("cached_system_max_abs", backend, ground, control, motion, name, error)
            assert error <= max(1e-12 * float(np.max(np.abs(reference))), 1e-14)


@pytest.mark.gpu
def test_cached_tail_gpu_release():
    """A registered scalar cache releases its device storage."""
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    from ventorum.unsteady.tail_gpu import _DisplacedTailPlanGPU

    plan = _DisplacedTailPlanGPU(
        np.array([[-2.0, 0.0, 0.1]]), np.array([[0.0, -0.5, 0.0]]),
        np.array([[0.0, 0.5, 0.0]]), np.array([1.0, 0.0, 0.0]), 0.2, 5.0, 0.001,
    )
    assert plan.device_bytes() > 0
    assert plan.release_gpu() > 0
    assert plan.device_bytes() == 0
    assert not plan.valid
    with pytest.raises(RuntimeError, match="released"):
        plan.velocity(np.zeros(3), np.zeros(3))


@pytest.mark.gpu
def test_gpu_tail_cache_tensor_and_host_outputs():
    """The cache accepts a tensor direction and restores a released plan."""
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    import torch

    from ventorum.gpu import ring_kernels as kernels

    system = _HarmonicRingSystem.__new__(_HarmonicRingSystem)
    points = torch.tensor([[-2.0, 0.0, 0.1]], dtype=torch.float64, device="cuda")
    left = torch.tensor([[0.0, -0.5, 0.0]], dtype=torch.float64, device="cuda")
    right = torch.tensor([[0.0, 0.5, 0.0]], dtype=torch.float64, device="cuda")
    direction = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64, device="cuda")
    normals = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64, device="cuda")
    u = np.array([0.0, 0.0, 1.0])
    args = points, left, right, direction, u, u, 0.2, 5.0, 0.001
    expected = kernels.displaced_steady_tail_velocity_gpu(*args)
    actual = system._displaced_tail_velocity_gpu(*args, ground=None, out_tensor=False)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)
    plan = next(iter(system._tail_plans.values()))
    plan.release_gpu()
    normal = system._displaced_tail_normal_gpu(
        points, normals, *args[1:], ground=None, out_tensor=False,
    )
    np.testing.assert_allclose(normal, expected[:, :, 2], rtol=1e-12, atol=1e-14)
    assert next(iter(system._tail_plans.values())) is not plan
