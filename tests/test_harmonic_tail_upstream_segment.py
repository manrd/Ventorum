"""Real-axis checks of the harmonic tail near its upstream start.

The reference integrates the Biot-Savart decomposition in the repository
theory manual (Katz and Plotkin, 2001; Hall, 1994). It uses adaptive real-axis
integration, not the production contour or graded segment. Lengths are in m,
wavenumbers in 1/m, and velocity influence in 1/m.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad

import ventorum as vt
from ventorum import gpu
from ventorum.aero.vortex_ring import steady_wake_velocity
from ventorum.unsteady import tail
from ventorum.unsteady.derivatives import K_ZERO_PROBE

_PROBE_RTOL = 1e-12


def _geometry(kind, ratio):
    """Set the minimum upstream distance to ratio times the larger radius."""
    sweep = 0.2 if kind == "swept" else 0.0
    left = np.array([-sweep, -0.5, 0.0])
    right = np.array([sweep, 0.5, 0.0])
    direction = np.array([1.0, 0.2, 0.1]) if kind == "skew" else np.array([1.0, 0.0, 0.0])
    direction /= np.linalg.norm(direction)
    y, z = {"edge": (0.49, 0.02), "outboard": (2.0, 0.25)}.get(kind, (0.0, 0.25))
    point = np.array([0.0, y, z])
    us = (right - left) / np.linalg.norm(right - left)
    v0, v1 = np.cross(us, point - left), np.cross(us, direction)
    amin = min(-(point - left) @ direction, -(point - right) @ direction, -(v0 @ v1) / (v1 @ v1))
    rho = max(np.linalg.norm(np.cross(direction, point - edge)) for edge in (left, right))
    point += (amin - ratio * rho) * direction
    return point, left, right, direction


def _velocity(case, kappa, rc=0.0):
    p, left, right, direction = case
    return tail.harmonic_tail_velocity(p[None], left[None], right[None], direction, kappa, rc)[0, 0]


def _real_reference(case, kappa, tol=1e-11, split_factor=1.0):
    """Return closing, trailing and shed velocities from the real axis [1/m].

    The analytic span primitive is t / (q^2 sqrt(q^2 + t^2)). Adaptive
    cosine and sine integrals extend to infinity without a wake truncation.
    Refinement changes both the near interval and the absolute tolerance.
    """
    p, left, right, direction = case
    width = np.linalg.norm(right - left)
    us = (right - left) / width
    rleft = p - left
    tleft, dus = rleft @ us, direction @ us
    v0, v1 = np.cross(us, rleft), np.cross(us, direction)
    cutoff = split_factor * max(10.0, 4.0 * np.linalg.norm(rleft), 4.0 * width)
    centers = [(p - edge) @ direction for edge in (left, right)]
    centers.append((v0 @ v1) / (v1 @ v1))
    cuts = {x for x in centers if 0.0 < x < cutoff}
    if kappa:
        period = 2.0 * np.pi / kappa
        cuts.update((np.arange(1, math.ceil(cutoff / period)) * period).tolist())
    points = sorted(cuts)

    def fourier(f):
        values = []
        for weight, trig in (("cos", np.cos), ("sin", np.sin)):
            if kappa == 0 and weight == "sin":
                values.append(0.0)
                continue
            near = quad(lambda x, trig=trig: f(x) * trig(kappa * x), 0, cutoff,
                        points=points, epsabs=tol, epsrel=tol, limit=max(300, 2 * len(points) + 100))[0]
            if kappa == 0:
                far = quad(f, cutoff, np.inf, epsabs=tol, epsrel=tol, limit=300)[0]
            else:
                far = quad(f, cutoff, np.inf, weight=weight, wvar=kappa,
                           epsabs=tol, limlst=300, limit=300)[0]
            values.append(near + far)
        return values[0] - 1j * values[1]

    def span_scalar(x):
        r = rleft - x * direction
        t = tleft - x * dus
        q2 = float(r @ r - t * t)
        return (t / math.sqrt(q2 + t * t)
                - (t - width) / math.sqrt(q2 + (t - width) ** 2)) / q2

    closing = v0 * span_scalar(0) / (4 * np.pi)
    trailing = np.zeros(3, dtype=complex)
    for sign, edge in ((1.0, right), (-1.0, left)):
        r = p - edge
        a = -r @ direction
        cross = np.cross(direction, r)
        rho2 = cross @ cross
        integral = fourier(lambda x, a=a, rho2=rho2: ((x + a) ** 2 + rho2) ** -1.5)
        trailing += sign * cross * integral / (4 * np.pi)
    shed = np.zeros(3, dtype=complex)
    if kappa:
        for j in range(3):
            if v0[j] != 0 or v1[j] != 0:
                shed[j] = -1j * kappa * fourier(
                    lambda x, j=j: (v0[j] - x * v1[j]) * span_scalar(x)
                ) / (4 * np.pi)
    return np.array([closing, trailing, shed])


def _parts(case, kappa, monkeypatch):
    """Capture scalar integrals and reconstruct each contribution [1/m]."""
    integrals = []

    def capture(function):
        def wrapped(*args, **kwargs):
            result = function(*args, **kwargs)
            integrals.append(np.array([x.item() for x in result]))
            return result
        return wrapped

    with monkeypatch.context() as patch:
        for name in ("_contour_integrals", "_real_segment_integrals"):
            patch.setattr(tail, name, capture(getattr(tail, name)))
        total = _velocity(case, kappa)
    ir, il, s0, s1 = np.sum(integrals, axis=0)
    p, left, right, direction = case
    us = (right - left) / np.linalg.norm(right - left)
    trailing = (ir * np.cross(direction, p - right) - il * np.cross(direction, p - left)) / (4 * np.pi)
    shed = -1j * kappa * (s0 * np.cross(us, p - left) - s1 * np.cross(us, direction)) / (4 * np.pi)
    return np.array([total - trailing - shed, trailing, shed]), total


@pytest.mark.parametrize("kind", ["center", "edge", "outboard", "swept", "skew"])
@pytest.mark.parametrize("ratio", [-1e-4, 0.0, 1e-4, 0.03, 0.5, 0.999, 1.0, 1.001])
@pytest.mark.parametrize("kappa, rtol", [(2 * K_ZERO_PROBE, _PROBE_RTOL), (0.2, 1e-12), (20.0, 5e-9)])
def test_real_axis_parts(kind, ratio, kappa, rtol, monkeypatch):
    """Check both routing boundaries and each vorticity part at each wavenumber."""
    case = _geometry(kind, ratio)
    ref = _real_reference(case, kappa)
    refined = _real_reference(case, kappa, tol=1e-12, split_factor=2.0)
    scale = np.linalg.norm(refined.sum(axis=0))
    uncertainty = np.max(np.linalg.norm(ref - refined, axis=1))
    assert uncertainty < 1e-9 * scale, (kind, ratio, kappa, uncertainty / scale)
    parts, total = _parts(case, kappa, monkeypatch)
    errors = np.r_[np.linalg.norm(parts - refined, axis=1), np.linalg.norm(total - refined.sum(axis=0))]
    print("real_axis", kind, ratio, kappa, "uncertainty", uncertainty / scale,
          "relative_errors", (errors / scale).tolist())
    # The closing segment has no contour quadrature. At the probe, require
    # round-off for all terms even if the coarser reference differs by more.
    assert errors[0] <= 1e-12 * scale, (kind, ratio, kappa, errors[0] / scale)
    if kappa == 2 * K_ZERO_PROBE:
        assert np.all(errors <= _PROBE_RTOL * scale), (kind, ratio, kappa, errors / scale)
    assert np.all(errors <= max(rtol * scale, uncertainty)), (kind, ratio, kappa, errors / scale)


@pytest.mark.parametrize("kind", ["center", "edge", "outboard", "swept", "skew"])
def test_exact_steady_limit(kind):
    """The exact steady branch keeps its original bits near the tail start."""
    p, left, right, direction = case = _geometry(kind, 0.03)
    unit_direction = tail._broadcast_wake_dir(direction, 1)
    expected = steady_wake_velocity(p[None], left[None], right[None], unit_direction, 0.0)[0, 0]
    np.testing.assert_array_equal(_velocity(case, 0.0), expected.astype(complex))
    reference = _real_reference(case, 0.0).sum(axis=0)
    np.testing.assert_allclose(expected, reference, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("kappa", [0.002, 0.2, 20.0])
def test_unselected_bits(monkeypatch, kappa):
    """Safe upstream and existing aft paths retain the original contour bits."""
    cases = [_geometry(kind, ratio) for kind in ("center", "edge", "swept", "skew")
             for ratio in (-2.0, 0.0, 1.001, 4.0)]
    got = np.array([_velocity(case, kappa, 1e-4) for case in cases])
    monkeypatch.setattr(tail, "_upstream_integrals", tail._contour_integrals, raising=False)
    old = np.array([_velocity(case, kappa, 1e-4) for case in cases])
    assert got.tobytes() == old.tobytes()


def test_mixed_unselected_bits(monkeypatch):
    """Selecting a neighboring pair cannot change an unselected pair."""
    points = np.array([[-0.01, 0.0, 0.25], [-4.0, 0.2, 0.25], [0.1, 0.49, 0.02]])
    left, right = np.array([[0.0, -0.5, 0.0]]), np.array([[0.0, 0.5, 0.0]])
    args = (points, left, right, np.array([1.0, 0.0, 0.0]), 0.2, 1e-4)
    got = tail.harmonic_tail_velocity(*args)
    monkeypatch.setattr(tail, "_upstream_integrals", tail._contour_integrals, raising=False)
    old = tail.harmonic_tail_velocity(*args)
    assert got[1:].tobytes() == old[1:].tobytes()


@pytest.mark.parametrize("k", [1e-3, 0.05, 0.2])
def test_existing_aft_points_bits(monkeypatch, k):
    """Keep the exact results of the existing aft-tail regression geometry."""
    # These inputs come from test_tail_aft_points.py. Lengths are in m.
    points = np.array([[4.5, 0.0, 0.1], [4.5, 0.45, 0.02], [4.0, 0.52, 0.01],
                       [8.0, -0.3, -0.2], [5.0, 2.0, 0.3]])
    left, right = np.array([[3.75, -0.5, 0.0]]), np.array([[3.75, 0.5, 0.0]])
    args = (points, left, right, np.array([1.0, 0.0, 0.0]), 2 * k / 0.75, 1e-4)
    got = tail.harmonic_tail_velocity(*args)
    monkeypatch.setattr(tail, "_upstream_integrals", tail._contour_integrals, raising=False)
    old = tail.harmonic_tail_velocity(*args)
    assert got.tobytes() == old.tobytes()


@pytest.mark.parametrize("core_kind", ["scalar", "strip", "pair"])
@pytest.mark.parametrize("budget", [1024, 16384])
def test_mixed_arrays_chunks_and_normals(monkeypatch, core_kind, budget):
    """Mixed routes retain broadcasting, normalized directions and chunk results."""
    points = np.array([[-0.01, 0.0, 0.25], [0.1, 0.49, 0.02], [-4.0, 2.0, 0.25], [0.0, 0.1, 0.2]])
    left = np.array([[0.0, -0.5, 0.0], [-0.2, -0.7, 0.1]])
    right = np.array([[0.0, 0.5, 0.0], [0.2, 0.6, 0.1]])
    directions = np.array([[1.0, 0.0, 0.0], [1.0, 0.2, 0.1]])
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    rc = {"scalar": 1e-3, "strip": np.array([1e-3, 2e-3]),
          "pair": np.arange(1, 9).reshape(4, 2) * 1e-3}[core_kind]
    core = np.broadcast_to(rc, (4, 2))
    expected = np.array([[_velocity((p, l, r, d), 0.2, core[i, j])
                          for j, (l, r, d) in enumerate(zip(left, right, directions, strict=True))]
                         for i, p in enumerate(points)])
    monkeypatch.setattr(tail, "_TAIL_CHUNK_BYTES", budget)
    got = tail.harmonic_tail_velocity(points, left, right, 2 * directions, 0.2, rc)
    np.testing.assert_allclose(got, expected, rtol=2e-14, atol=2e-14)
    normals = np.tile(np.array([0.0, 0.6, 0.8]), (len(points), 1))
    influence = tail.harmonic_tail_normal_influence(points, normals, left, right, directions, 0.2, rc)
    np.testing.assert_allclose(influence, np.einsum("msi,mi->ms", got, normals), rtol=2e-14, atol=2e-14)
    assert tail.harmonic_tail_velocity(points[:0], left, right, directions, 0.2).shape == (0, 2, 3)
    assert tail.harmonic_tail_velocity(points, left[:0], right[:0], directions[:0], 0.2).shape == (4, 0, 3)


@pytest.fixture(params=["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def contour_backend(request):
    """Return the kernel module, velocity function and node integrator name."""
    if request.param == "cpu":
        return tail, tail.harmonic_tail_velocity, "_integrate_contour_nodes"
    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")
    from ventorum.gpu import ring_kernels as kernels

    return kernels, kernels.harmonic_tail_velocity_gpu, "_integrate_contour_nodes_gpu"


def test_contour_nodes_and_chunks(monkeypatch, contour_backend):
    """Check the node budget and both contour scales in the same batch."""
    module, velocity, name = contour_backend

    # At kappa = 0.2 1/m the scale cap is 10 m. Mix direct and shifted
    # rays on both sides of the cap. The repeated points force a second
    # chunk. Each real-segment batch can contain both scales.
    points = np.array([[-1.0, 0.0, 0.25], [-10.0, 0.0, 0.25], [-11.0, 0.0, 0.25],
                       [-2.0, 0.0, 0.25], [-0.1, 0.0, 0.25], [-0.1, 11.0, 0.25],
                       [0.1, 0.0, 0.25], [0.1, 11.0, 0.25]] + [[-3.0, 0.0, 0.25]] * 13)
    left, right = np.array([[0.0, -0.5, 0.0]]), np.array([[0.0, 0.5, 0.0]])
    args = (left, right, np.array([1.0, 0.0, 0.0]), 0.2)
    expected = np.concatenate([tail.harmonic_tail_velocity(p[None], *args) for p in points])
    budget = 13 * 216 * 16
    counts = []
    original = getattr(module, name)

    def count(fields, scale, kappa, shift, tan, weights):
        pairs = math.prod(scale.shape)
        assert pairs * len(tan) * 16 <= budget
        counts.extend([len(tan)] * pairs)
        return original(fields, scale, kappa, shift, tan, weights)

    monkeypatch.setattr(module, "_TAIL_CHUNK_BYTES", budget)
    monkeypatch.setattr(module, name, count)
    got = velocity(points, *args)
    assert sorted(counts) == [32] * 4 + [216] * 17
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("kappa, nodes, budget", [(0.002, 216, 4_000_000), (2.0, 32, 131_072)])
def test_wide_contour_budget(monkeypatch, contour_backend, kappa, nodes, budget):
    """One point can have more strips than one complex node array can hold."""
    module, velocity, name = contour_backend
    point = np.array([[-3.0, 0.0, 0.25]])
    edges = np.zeros((1201, 3))
    edges[:, 1] = np.linspace(-2.0, 2.0, len(edges))
    left, right = edges[:-1], edges[1:]
    direction = np.array([1.0, 0.0, 0.0])
    rc = np.linspace(1e-5, 1e-3, len(left))[None, :]
    expected = np.concatenate([
        tail.harmonic_tail_velocity(point, left[s], right[s], direction, kappa, rc[:, s])
        for s in (slice(0, 400), slice(400, 800), slice(800, None))
    ], axis=1)
    sizes = []
    original = getattr(module, name)

    def count(fields, scale, kappa, shift, tan, weights):
        assert len(tan) == nodes
        sizes.append(math.prod(scale.shape) * len(tan) * 16)
        return original(fields, scale, kappa, shift, tan, weights)

    monkeypatch.setattr(module, "_TAIL_CHUNK_BYTES", budget)
    monkeypatch.setattr(module, name, count)
    got = velocity(point, left, right, direction, kappa, rc)
    print("contour_nodes", nodes, "largest_array_bytes", max(sizes), "budget", budget)
    assert max(sizes) <= budget
    assert sum(sizes) == len(left) * nodes * 16
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-14)


def test_contour_batches_keep_shifts(monkeypatch, contour_backend):
    """Keep each aft ray with its shift and core radius [m] across batch cuts."""
    module, velocity, _ = contour_backend
    point = np.array([[0.3, 0.0, 0.25]])
    edges = np.zeros((15, 3))
    edges[:, 1] = np.arange(len(edges))
    rc = np.linspace(1e-4, 0.01, 14)[None, :]
    args = (point, edges[:-1], edges[1:], np.array([1.0, 0.0, 0.0]), 0.2, rc)
    expected = tail.harmonic_tail_velocity(*args)
    # Keep the real segment in one group. Limit the contour to three
    # uncapped rays at a time, with capped rays in the same input.
    name = "_contour_integrals" if module is tail else "_contour_integrals_gpu"
    original = getattr(module, name)

    def limited(*args, **kwargs):
        with monkeypatch.context() as patch:
            patch.setattr(module, "_TAIL_CHUNK_BYTES", 3 * 216 * 16)
            return original(*args, **kwargs)

    monkeypatch.setattr(module, name, limited)
    np.testing.assert_allclose(velocity(*args), expected, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("x", [-0.2, 0.3], ids=["upstream", "aft"])
def test_capped_wave_groups_keep_bits(monkeypatch, contour_backend, x):
    """Keep the original wave cuts for unequal pads on both sides of a point boundary."""
    module, velocity, _ = contour_backend
    # Each strip is 1 m wide. At kappa = 2 1/m all scales reach the 1 m cap.
    # Point 12 sets the longest real segment in the first group of 12 points.
    points = np.tile([x, 0.0, 0.25], (13, 1))
    points[-2:, 1] = [3.5, -1.0]
    edges = np.zeros((9, 3))
    edges[:, 1] = np.arange(-4, 5)
    rc = np.arange(1, 105).reshape(13, 8) * 1e-5
    args = (edges[:-1], edges[1:], np.array([1.0, 0.0, 0.0]), 2.0)
    # This budget puts one pair in each real-segment batch. Keep that
    # reduction shape on CUDA for the independent point calculations.
    monkeypatch.setattr(module, "_TAIL_CHUNK_BYTES", 12 * 8 * 32 * 16)
    with monkeypatch.context() as patch:
        patch.setattr(module, "_n_wave_panels", lambda kappa, lengths: 8)
        first = [velocity(p[None], *args, r[None]) for p, r in zip(points[:12], rc[:12], strict=True)]
    expected = np.concatenate([*first, velocity(points[12:], *args, rc[12:])])
    groups = []
    original = module._n_wave_panels

    def capture(kappa, lengths):
        panels = original(kappa, lengths)
        groups.append((lengths.size, panels))
        return panels

    monkeypatch.setattr(module, "_n_wave_panels", capture)
    got = velocity(points, *args, rc)
    assert got.tobytes() == expected.tobytes()
    assert groups == [(12 * 8, 8), (8, 6)]


def test_high_frequency_node_count(monkeypatch):
    """Count evaluated nodes and enforce the existing temporary-array budget."""
    original = tail._graded_segment_nodes
    original_contour = tail._integrate_contour_nodes
    sizes = []
    contour_sizes = []
    budget = 1_000_000

    def count(*args, **kwargs):
        xi, weights = original(*args, **kwargs)
        sizes.append(xi.shape)
        assert xi.size * 4 * 16 <= budget
        return xi, weights

    def count_contour(fields, scale, kappa, shift, tan, weights):
        contour_sizes.append(scale.size * tan.size)
        return original_contour(fields, scale, kappa, shift, tan, weights)

    monkeypatch.setattr(tail, "_TAIL_CHUNK_BYTES", budget)
    monkeypatch.setattr(tail, "_graded_segment_nodes", count)
    monkeypatch.setattr(tail, "_integrate_contour_nodes", count_contour)
    p, left, right, direction = _geometry("center", 0.03)
    result = tail.harmonic_tail_velocity(np.tile(p, (13, 1)), left[None], right[None], direction, 200.0)
    assert np.isfinite(result).all()
    # The pad is one strip width. ceil(kappa * pad / 2) gives 100 wave panels.
    assert sum(m * q for m, q in sizes) == 13 * 64 * (3 + 100)
    assert sum(contour_sizes) == 13 * 32
    print("high_k_real_nodes", sum(m * q for m, q in sizes),
          "contour_nodes", sum(contour_sizes), "maximum_node_array_bytes", max(m * q * 16 for m, q in sizes))
    assert len(sizes) > 1
    assert tail._n_wave_panels(1e8, np.array([1.0])) == tail._MAX_WAVE_PANELS


def test_upstream_segment_keeps_zero_added_core(monkeypatch):
    """The upstream extension retains the original zero-core wake integrals."""
    original = tail._real_segment_integrals
    cores = []

    def capture(*args, **kwargs):
        cores.append(args[-1].copy())
        return original(*args, **kwargs)

    monkeypatch.setattr(tail, "_real_segment_integrals", capture)
    case = _geometry("edge", 0.03)
    _velocity(case, 0.2, rc=0.1)
    assert cores
    assert all(np.count_nonzero(core) == 0 for core in cores)


@pytest.mark.slow
def test_public_wing_tail_wake_lengths():
    """The short-wake public pitch derivative agrees within five percent."""
    wing = vt.LiftingSurface(
        name="wing", semi_span=4.0, n_panels=4,
        sections=[vt.WingSection(y_frac=0.0, chord=1.0), vt.WingSection(y_frac=1.0, chord=1.0)],
    )
    rear = vt.LiftingSurface(
        name="tail", semi_span=1.5, n_panels=4, position=np.array([5.5, 0.0, 0.05]),
        sections=[vt.WingSection(y_frac=0.0, chord=0.5), vt.WingSection(y_frac=1.0, chord=0.5)],
    )
    aircraft = vt.Aircraft(surfaces=[wing, rear], ref_point=np.array([0.3, 0.0, 0.0]))
    condition = vt.FlightCondition(V_inf=30.0, alpha=math.radians(4.0))
    settings = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=8)
    values = []
    for wake in (5.0, 10.0, 20.0):
        result = vt.dynamic_derivatives(aircraft, condition, settings, k=(0.0, 0.1), wake_chords=wake)
        assert result.device == "cpu"
        values.append(result.k0["Cm_alpha_dot"])
    print("wake_chords=(5, 10, 20), Cm_alpha_dot(k0)=", values)
    for value in values[:2]:
        assert value == pytest.approx(values[-1], rel=0.05)


@pytest.mark.gpu
@pytest.mark.parametrize("ratio", [0.999, 1.0, 1.001])
def test_gpu_low_frequency_outboard(ratio):
    """Compare outboard velocity with the real axis on both sides of the routing boundary."""
    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")
    from ventorum.gpu import ring_kernels as kernels

    kappa = 2 * K_ZERO_PROBE
    p, left, right, direction = case = _geometry("outboard", ratio)
    reference = _real_reference(case, kappa, tol=1e-12, split_factor=2.0).sum(axis=0)
    got = kernels.harmonic_tail_velocity_gpu(p[None], left[None], right[None], direction, kappa, 0.0)[0, 0]
    scale = np.linalg.norm(reference)
    assert np.linalg.norm(got - reference) <= _PROBE_RTOL * scale
    assert np.linalg.norm(got - _velocity(case, kappa)) <= 1e-12 * scale


@pytest.mark.gpu
@pytest.mark.parametrize("kappa", [0.0, 0.002, 0.2, 20.0])
@pytest.mark.parametrize("with_ground", [False, True])
def test_gpu_routed_parity(monkeypatch, kappa, with_ground):
    """CUDA complex128 agrees with CPU, including routed ground images."""
    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")
    from ventorum.aero.system import GroundPlane
    from ventorum.gpu import ring_kernels as kernels

    p, left, right, direction = _geometry("swept", 0.03)
    points = np.array([p, p + [0.0, 0.1, 0.1], p - [4.0, 0.0, 0.0], p + [1.0, 0.0, 0.0]])
    normals = np.tile([0.0, 0.6, 0.8], (len(points), 1))
    left, right = left[None], right[None]
    rc = np.arange(1, 5)[:, None] * 1e-4
    ground = GroundPlane(np.array([0.0, 0.0, 1.0]), -0.5) if with_ground else None
    expected = tail.harmonic_tail_velocity(points, left, right, direction, kappa, rc)
    if with_ground:
        reflected = points.copy()
        reflected[:, 2] = -1.0 - reflected[:, 2]
        vi = tail.harmonic_tail_velocity(reflected, left, right, direction, kappa, rc)
        vi[:, :, 2] *= -1
        expected += vi
    monkeypatch.setattr(kernels, "_TAIL_CHUNK_BYTES", 32768)
    got = kernels.harmonic_tail_velocity_gpu(points, left, right, direction, kappa, rc, ground=ground)
    scale = max(float(np.max(np.abs(expected))), 1.0)
    assert np.max(np.abs(got - expected)) <= 1e-12 * scale
    influence = kernels.harmonic_tail_normal_influence_gpu(
        points, normals, left, right, direction, kappa, rc, ground=ground,
    )
    np.testing.assert_allclose(influence, np.einsum("msi,mi->ms", got, normals), rtol=1e-13, atol=1e-13)


@pytest.mark.gpu
def test_gpu_unselected_bits(monkeypatch):
    """The unselected GPU contour path retains its original bits."""
    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")
    from ventorum.gpu import ring_kernels as kernels

    points = np.array([[-4.0, 0.0, 0.25], [0.1, 0.49, 0.02], [0.0, 0.1, 0.2]])
    left, right = np.array([[0.0, -0.5, 0.0]]), np.array([[0.0, 0.5, 0.0]])
    args = (points, left, right, np.array([1.0, 0.0, 0.0]), 0.2, 1e-4)
    got = kernels.harmonic_tail_velocity_gpu(*args)
    monkeypatch.setattr(kernels, "_upstream_integrals_gpu", kernels._contour_integrals_gpu, raising=False)
    old = kernels.harmonic_tail_velocity_gpu(*args)
    assert got.tobytes() == old.tobytes()


@pytest.mark.gpu
def test_gpu_mixed_unselected_bits(monkeypatch):
    """The GPU retains safe-pair bits beside a newly routed pair."""
    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")
    from ventorum.gpu import ring_kernels as kernels

    points = np.array([[-0.01, 0.0, 0.25], [-4.0, 0.2, 0.25], [0.1, 0.49, 0.02]])
    left, right = np.array([[0.0, -0.5, 0.0]]), np.array([[0.0, 0.5, 0.0]])
    args = (points, left, right, np.array([1.0, 0.0, 0.0]), 0.2, 1e-4)
    got = kernels.harmonic_tail_velocity_gpu(*args)
    monkeypatch.setattr(kernels, "_upstream_integrals_gpu", kernels._contour_integrals_gpu, raising=False)
    old = kernels.harmonic_tail_velocity_gpu(*args)
    assert got[1:].tobytes() == old[1:].tobytes()
