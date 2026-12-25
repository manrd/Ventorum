# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Work of a sweep that does not depend on the case, and the projections of the GPU velocity tensor.

A sweep must make such work once and not once per case or per kernel. These
changes must not change a result. The tests compare the bits and the texts
with the way that repeats the work.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu


@pytest.fixture
def gpu_device():
    """Run the test with the GPU device and the Warp kernels selected; restore the settings after it."""
    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")
    if not gpu.warp_available():
        pytest.skip("The Warp kernels are not available.")
    old = gpu.get_device(), gpu._precision, gpu._kernels
    gpu.set_device("gpu")
    gpu.set_kernel_backend("warp")
    yield
    gpu.set_kernel_backend(old[2])
    gpu.set_device(old[0])
    gpu.set_precision(old[1])


def _wing(flat=False):
    """Return a swept wing with twist and dihedral, or a flat rectangular wing (its directions have zeros)."""
    if flat:
        return vt.LiftingSurface(name="wing", semi_span=4.0)
    return vt.LiftingSurface(name="wing", semi_span=4.0, sweep_le=0.3, dihedral=0.08,
                             sections=[vt.WingSection(0.0, 1.4, twist=0.03), vt.WingSection(1.0, 0.7, twist=-0.04)])


def _same_results(first, second):
    """Assert that two lists of results have the same bits in their loads, spanwise data and iterations."""
    assert len(first) == len(second)
    for a, b in zip(first, second):
        assert a.totals.to_dict() == b.totals.to_dict()
        assert np.array_equal(a.details["gamma"], b.details["gamma"])
        assert a.iterations == b.iterations and a.residual_history == b.residual_history
        for sa, sb in zip(a.spanwise, b.spanwise):
            for name in ("gamma", "Cl", "Cd_i", "alpha_eff", "alpha_i", "local_lift"):
                assert np.array_equal(getattr(sa, name), getattr(sb, name)), name


# ----------------------------------------------------------------------------- projections of the velocity tensor
def _projection_case(precision, K, n, flat):
    """Return a device lattice of a nonlinear solve, strip directions and a random velocity tensor (K, n, n, 3)."""
    import torch

    from ventorum.geometry.lattice import build_lattice
    from ventorum.gpu import engine

    aircraft = vt.Aircraft(surfaces=[_wing(flat)])
    lattice = build_lattice(aircraft, vt.SolverSettings(solver_type="nonlinear", n_panels=8), collocation="llt")
    dl = engine.device_lattice(lattice, precision)
    generator = torch.Generator("cuda").manual_seed(K * 1000 + n)
    normal, axis = (torch.rand((n, 3), dtype=torch.float64, device="cuda", generator=generator) - 0.5 for _ in range(2))
    if flat:
        normal[:, :2] = 0.0
        axis[:, 1] = 0.0
    Vt = torch.rand((K, n, n, 3), dtype=dl.T, device="cuda", generator=generator) - 0.5
    Vt[:, ::3] *= 1.0e-6
    Vt[:, :, ::4, 1] = 0.0   # a flat wing has zeros in its tensor
    # Rows with three products -0.0: cuBLAS gives +0.0 for their sum.
    for start, direction in ((0, normal), (1, axis)):
        Vt[:, start::5] = torch.copysign(torch.zeros_like(direction), -direction).to(dl.T)
    return dl, {"normal": normal, "axis": axis}, Vt


def _same_bits(first, second):
    """Return True when two real tensors have the same bits; torch.equal does not see the sign of a zero."""
    import torch

    kind = torch.int64 if first.dtype == torch.float64 else torch.int32
    return first.dtype == second.dtype and torch.equal(first.contiguous().view(kind), second.contiguous().view(kind))


@pytest.mark.gpu
@pytest.mark.parametrize("fold", [False, True])
@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_the_projection_kernel_gives_the_bits_of_einsum(gpu_device, monkeypatch, precision, flat, fold):
    """The kernel with the order of a size gives both projections with the bits of the product of PyTorch.

    The bits include the sign of each zero. The solves use the kernel from ``PROJECTION_KERNEL_ENTRIES`` entries on.
    A size there must get an order: without one the projections come from
    PyTorch, and a comparison with PyTorch cannot fail.
    """
    from ventorum.gpu import engine

    threshold = engine.PROJECTION_KERNEL_ENTRIES
    monkeypatch.setattr(engine, "PROJECTION_KERNEL_ENTRIES", 0)
    monkeypatch.setattr(engine, "_projection_orders", {})   # no order of an earlier test
    if fold:
        monkeypatch.setattr(engine, "MAX_CASE_STRIDE", 1)
    for K, n in ((1, 1), (1, 7), (6, 5), (3, 40), (33, 40), (7, 80), (1, 250), (12, 100), (32, 150), (4, 300)):
        dl, md, Vt = _projection_case(precision, K, n, flat)
        order = engine._projection_order(dl, K, n)
        if K * n * n >= threshold:
            assert order is not None, f"no order gives the bits of cuBLAS for the size K={K}, n={n}"
        for got, name in zip(engine._projections(dl, md, Vt, order), ("normal", "axis")):
            assert got.is_contiguous()
            assert _same_bits(got, engine._project(Vt, md[name])), (K, n, name, order)


@pytest.mark.gpu
def test_a_size_with_an_unknown_order_keeps_einsum(gpu_device, monkeypatch):
    """When no order of the list gives the bits of cuBLAS, the projections stay with PyTorch."""
    from ventorum.gpu import engine

    monkeypatch.setattr(engine, "PROJECTION_KERNEL_ENTRIES", 0)
    monkeypatch.setattr(engine, "_projection_orders", {})
    monkeypatch.setattr(engine, "_PROJECTION_ORDERS", ())
    dl, md, Vt = _projection_case("float64", 3, 40, False)
    assert engine._projection_order(dl, 3, 40) is None
    monkeypatch.setattr(engine, "_launch_projections", None)   # a call would fail
    assert all(p.shape == (3, 40, 40) for p in engine._projections(dl, md, Vt, None))


@pytest.mark.gpu
def test_the_search_of_the_order_runs_once_and_keeps_the_random_state(gpu_device, monkeypatch):
    """The first use of a size finds its order. It does not change the random numbers of the user."""
    import torch

    from ventorum.gpu import engine

    monkeypatch.setattr(engine, "PROJECTION_KERNEL_ENTRIES", 0)
    monkeypatch.setattr(engine, "_projection_orders", {})
    calls = []
    real = engine._project
    monkeypatch.setattr(engine, "_project", lambda *a: calls.append(a[0].shape) or real(*a))
    dl, _, _ = _projection_case("float32", 1, 8, False)
    state = torch.cuda.get_rng_state(), torch.get_rng_state()
    first = engine._projection_order(dl, 5, 40)
    assert engine._projection_order(dl, 5, 40) == first and len(calls) == 1
    engine._projection_order(dl, 6, 40)
    assert len(calls) == 2
    assert torch.equal(torch.cuda.get_rng_state(), state[0]) and torch.equal(torch.get_rng_state(), state[1])


@pytest.mark.gpu
@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_a_nonlinear_sweep_does_not_depend_on_the_projection_kernel(gpu_device, monkeypatch, precision, flat):
    """The sweep has the same bits with the kernel and with the products of PyTorch."""
    from ventorum.gpu import engine

    gpu.set_precision(precision)
    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=30)
    angles = np.linspace(-3.0, 9.0, 7)
    launched = []
    real = engine._launch_projections
    monkeypatch.setattr(engine, "_launch_projections", lambda *a: launched.append(1) or real(*a))
    monkeypatch.setattr(engine, "PROJECTION_KERNEL_ENTRIES", 0)
    monkeypatch.setattr(engine, "_projection_orders", {})   # no order of an earlier test
    new = vt.analyze_sweep(_wing(flat), angles, settings=settings)
    count = len(launched)
    # The sweep found an order, so its projections came from the kernel.
    assert any(order is not None for order in engine._projection_orders.values()), engine._projection_orders
    monkeypatch.setattr(engine, "PROJECTION_KERNEL_ENTRIES", 10 ** 12)
    old = vt.analyze_sweep(_wing(flat), angles, settings=settings)
    assert count >= 1 and len(launched) == count
    _same_results(old, new)


# ----------------------------------------------------------------------------- section angle of the linear lifting line
@pytest.mark.gpu
@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_the_kernel_of_the_section_angle_gives_the_bits_of_pytorch(gpu_device, precision, flat):
    """One kernel makes the operations of section_speed_ratio and of the angle in the same order."""
    from types import SimpleNamespace

    import torch

    from ventorum.geometry.lattice import build_lattice
    from ventorum.gpu import engine

    aircraft = vt.Aircraft(surfaces=[_wing(flat)])
    for n, K in ((8, 1), (9, 5), (40, 33), (150, 12)):
        lattice = build_lattice(aircraft, vt.SolverSettings(solver_type="linear", n_panels=n), collocation="llt")
        dl = engine.device_lattice(lattice, precision)
        generator = torch.Generator("cuda").manual_seed(n)

        def random(*shape, generator=generator):
            return torch.rand(shape, dtype=torch.float64, device="cuda", generator=generator) - 0.5

        onset = 50.0 * (random(K, lattice.n_strips, 3) + torch.tensor([1.5, 0.0, 0.0], device="cuda"))
        speed, G = torch.linalg.vector_norm(onset, dim=-1), 5.0 * random(K, lattice.n_strips)
        got = engine._line_angle(dl, onset, speed, G, 1.0)
        reference = SimpleNamespace(lat=dl.lat, k=SimpleNamespace(backend="torch"))
        assert torch.equal(got, engine._line_angle(reference, onset, speed, G, 1.0)), (n, K)
        assert bool(torch.isfinite(got).all())


@pytest.mark.gpu
@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_the_loads_find_the_angle_of_the_free_stream_with_the_bits_of_pytorch(gpu_device, monkeypatch, precision, flat):
    """The kernel of the loads finds the angle of the linear lifting line itself, without a launch for it."""
    from ventorum.gpu import engine

    gpu.set_precision(precision)
    settings = vt.SolverSettings(solver_type="linear", n_panels=30)
    given = []
    real = engine.launch

    def with_the_angle_of_pytorch(kernel, dim, inputs):
        """Give the kernel of the loads the angle of the PyTorch operations, as an input."""
        from types import SimpleNamespace

        k = engine.kernels(precision)
        if any(kernel is x.loads_strip for x in (k, engine.kernels(precision, True))):
            inputs, at = list(inputs), inputs.index(3, 25)
            circulation, D, V = (inputs[i]._ventorum_tensor for i in (0, 5, 6))
            dl = SimpleNamespace(lat=lattice, k=SimpleNamespace(backend="torch"))
            angle = engine._line_angle(dl, V[:, None, None] * D[:, None, :], V[:, None], circulation, 1.0)
            inputs[at - 1:at + 1] = [engine.warp_view(angle.contiguous(), engine.wp.float64), 2]
            given.append(angle)
        return real(kernel, dim, inputs)

    first = vt.analyze_sweep(_wing(flat), np.linspace(-3.0, 9.0, 7), settings=settings)
    lattice = engine.device_lattice(first[0].details["lattice"], precision).lat
    monkeypatch.setattr(engine, "launch", with_the_angle_of_pytorch)
    second = vt.analyze_sweep(_wing(flat), np.linspace(-3.0, 9.0, 7), settings=settings)
    assert len(given) == 1
    _same_results(first, second)


def test_the_section_speed_has_the_bits_of_the_sums_of_numpy():
    """The form of the dot product without an array of the products has the bits of numpy.sum."""
    from ventorum.aero.section_speed import _dot, section_onset, section_speed_ratio, span_part

    rng = np.random.default_rng(5)
    for n, K in ((1, 1), (7, 3), (160, 33), (301, 5)):
        strips = rng.normal(size=(n, 3))
        for onset in (rng.normal(size=3), rng.normal(size=(n, 3)), rng.normal(size=(K, 1, 3)), rng.normal(size=(K, n, 3))):
            assert np.array_equal(_dot(onset, strips), (onset * strips).sum(-1))
            chord_dir = strips / np.linalg.norm(strips, axis=1)[:, None]
            dl = rng.normal(size=(n, 3))
            plane = section_onset(onset, chord_dir, dl)
            squares = [v[..., 0] * v[..., 0] + v[..., 1] * v[..., 1] + v[..., 2] * v[..., 2] for v in (plane, onset)]
            expected = np.sqrt(np.clip(squares[0] / squares[1], 1e-18, None))
            assert np.array_equal(section_speed_ratio(onset, chord_dir, dl, np), expected)
            assert np.array_equal(section_speed_ratio(onset, chord_dir, dl, np, span_part(chord_dir, dl)), expected)


# ----------------------------------------------------------------------------- gradients with a section polar
def _reference_section_speed_ratio(U, chord_dir, dl, xp, span=None):
    """Return the section speed of PyTorch with the operations in the order that the gradients keep their bits.

    This is the plain form of the equations of
    :func:`ventorum.aero.section_speed.section_speed_ratio`. The backward pass
    of PyTorch adds the gradients in the order of the operations, so another
    order gives other last bits.
    """
    along = (dl * chord_dir).sum(-1)[:, None]
    across = dl - along * chord_dir
    plane = U - dl * ((U * across).sum(-1) / (across * across).sum(-1))[..., None]
    squares = [v[..., 0] * v[..., 0] + v[..., 1] * v[..., 1] + v[..., 2] * v[..., 2] for v in (plane, U)]
    return xp.sqrt(xp.clip(squares[0] / squares[1], 1e-18, None))


def _polar_wing():
    """Return a swept wing with dihedral and twist and a tabulated section polar."""
    alpha = np.radians(np.linspace(-12.0, 16.0, 29))
    table = vt.TabulatedAirfoil(name="T", alpha=alpha, Cl_data=6.0 * (alpha + 0.03), Cd_data=0.008 + 0.3 * alpha ** 2,
                                Cm_data=-0.05 + 0.1 * alpha, Re=1e6)
    return vt.LiftingSurface(name="wing", semi_span=4.0, sweep_le=0.2, dihedral=0.05,
                             sections=[vt.WingSection(0.0, 1.1, airfoil=table),
                                       vt.WingSection(1.0, 0.7, twist=-0.04, airfoil=table)])


def _bits(value, path=""):
    """Yield (path, bytes) of each number in *value*, a number, an array or a nest of dicts."""
    if isinstance(value, dict):
        for key in value:
            yield from _bits(value[key], f"{path}/{key}")
    else:
        yield path, np.asarray(value, dtype=np.float64).tobytes()


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_the_gradients_of_a_section_polar_keep_their_bits(monkeypatch, request, precision, device):
    """The gradients, the gradient product and the input error bars of the linear lifting line with a polar.

    The expected values come from the plain form of the section speed, which
    this test computes itself, so that they hold on each processor.
    """
    from ventorum.sensitivity import reference

    if device == "gpu":
        request.getfixturevalue("gpu_device")
    monkeypatch.setattr(gpu, "_precision", precision)
    settings = vt.SolverSettings(solver_type="linear", n_panels=9)
    conditions = [vt.FlightCondition(alpha=alpha, beta=beta) for alpha in (0.03, 0.12) for beta in (0.05, 0.15)]

    def differentiate():
        values = {}
        for k, condition in enumerate(conditions):
            res = vt.gradients(_polar_wing(), condition, settings, outputs=("CL", "CD", "Cl", "Cm", "Cn"),
                               wrt=("alpha", "beta", "nodes"))
            values.update(_bits(res.jacobian, f"gradients{k}"))
            values.update(_bits(vt.gradient_vjp(_polar_wing(), condition, settings, seeds={"CD": 1.0, "Cm": 2.0},
                                                wrt=("alpha", "beta", "nodes")), f"vjp{k}"))
        bars = vt.input_error_bars(_polar_wing(), conditions[1], settings, uncertainties={"beta": 0.01})
        for name, bar in bars.bars.items():
            values.update(_bits({"low": bar.interval_low, "high": bar.interval_high}, f"bars/{name}"))
        return values

    new = differentiate()
    monkeypatch.setattr(reference, "section_speed_ratio", _reference_section_speed_ratio)
    old = differentiate()
    assert new.keys() == old.keys()
    assert [key for key in old if new[key] != old[key]] == []


# ----------------------------------------------------------------------------- one choice per solve
def _sweep(solver, angles=(0.0, 2.0, 4.0, 6.0), panels=12):
    return vt.analyze_sweep(_wing(), np.array(angles), settings=vt.SolverSettings(solver_type=solver, n_panels=panels))


@pytest.mark.gpu
@pytest.mark.parametrize("solver", ["vlm", "linear", "nonlinear"])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_a_gpu_sweep_selects_its_kernels_a_few_times(gpu_device, monkeypatch, precision, solver):
    """The memory check, the device lattice and the dispatch record ask for the backend, not each kernel."""
    gpu.set_precision(precision)
    first = _sweep(solver)
    calls = []
    real = gpu.kernel_backend
    monkeypatch.setattr(gpu, "kernel_backend", lambda *a: calls.append(a) or real(*a))
    second = _sweep(solver)
    assert 1 <= len(calls) <= 3
    assert second[0].details["dispatch"]["backends"] == first[0].details["dispatch"]["backends"]
    _same_results(first, second)


@pytest.mark.gpu
def test_the_device_lattice_gives_the_backend_of_its_steps(gpu_device, monkeypatch):
    """The steps of a solve use the backend of its device lattice. Without one they read the setting."""
    from types import SimpleNamespace

    from ventorum.geometry.lattice import build_lattice
    from ventorum.gpu import engine

    lattice = build_lattice(vt.Aircraft(surfaces=[_wing()]), vt.SolverSettings(n_panels=8), collocation="llt")
    dl = engine.device_lattice(lattice, "float64")
    assert dl.backend == "warp" == engine.step_backend("tensor", "float64", dl)
    monkeypatch.setattr(gpu, "kernel_backend", lambda family="lattice": "tenuon")
    assert engine.step_backend("tensor", "float64", dl) == "warp"
    assert engine.step_backend("tensor", "float64") == "tenuon"
    assert engine.step_backend("tensor", "float64", SimpleNamespace(leg_next=None)) == "tenuon"


@pytest.mark.gpu
@pytest.mark.parametrize("solver", ["vlm", "linear", "nonlinear"])
def test_a_gpu_solve_reads_the_current_stream_once(gpu_device, monkeypatch, solver):
    """All kernels of a solve run on the stream of the first one. The next solve reads the stream again."""
    from ventorum.gpu import engine

    first = _sweep(solver)
    reads, launches = [], []
    read, launch = engine._wp_stream, engine.wp.launch
    monkeypatch.setattr(engine, "_wp_stream", lambda: reads.append(1) or read())
    monkeypatch.setattr(engine.wp, "launch", lambda *a, **k: launches.append(k["stream"]) or launch(*a, **k))
    second = _sweep(solver)
    assert len(reads) == 1 and len(launches) > 5 and all(s is launches[0] for s in launches)
    _sweep(solver)
    assert len(reads) == 2 and engine._solve_stream.stream is None and engine._solve_stream.depth == 0
    _same_results(first, second)


@pytest.mark.gpu
def test_a_solve_runs_on_the_stream_of_the_user(gpu_device, monkeypatch):
    """A stream that the user sets around a solve is the stream of its kernels, and only of this solve."""
    import torch

    from ventorum.gpu import engine

    seen = []
    launch = engine.wp.launch
    monkeypatch.setattr(engine.wp, "launch", lambda *a, **k: seen.append(k["stream"]) or launch(*a, **k))
    first = _sweep("nonlinear")
    default = {id(s) for s in seen}
    seen.clear()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        second = _sweep("nonlinear")
        own = engine._wp_stream()
        stream.synchronize()
    assert {id(s) for s in seen} == {id(own)} and id(own) not in default and len(default) == 1
    seen.clear()
    third = _sweep("nonlinear")
    assert {id(s) for s in seen} == default
    _same_results(first, second)
    _same_results(first, third)


@pytest.mark.gpu
def test_the_stream_of_a_solve_ends_with_an_error(gpu_device):
    """An error inside the block, or a nested block, leaves no stream for a later launch."""
    from ventorum.gpu import engine

    with pytest.raises(RuntimeError, match="stop"), engine.solve_stream():
        with engine.solve_stream():
            engine._solve_stream.stream = engine._wp_stream()
        assert engine._solve_stream.stream is not None   # the outer block still runs
        raise RuntimeError("stop")
    assert engine._solve_stream.stream is None and engine._solve_stream.depth == 0


@pytest.mark.gpu
def test_the_groups_of_a_batch_split_by_symmetry_ground_and_mach(gpu_device):
    """Cases with the same map, ground presence and Mach transformation form one group, in order."""
    from ventorum.aero.system import GroundPlane
    from ventorum.geometry.lattice import build_lattice
    from ventorum.gpu.pipeline import _case_groups

    lattice = build_lattice(vt.Aircraft(surfaces=[_wing()]), vt.SolverSettings(n_panels=6), collocation="vlm", n_chord=2)
    plane = GroundPlane(np.array([0.0, 0.0, 1.0]), -2.0)
    cases = [(vt.FlightCondition(alpha=0.1), None), (vt.FlightCondition(alpha=0.2, beta=0.1), None),
             (vt.FlightCondition(alpha=0.1), plane), (vt.FlightCondition(alpha=0.3), None),
             (vt.FlightCondition(alpha=0.1, mach=0.2), None), (vt.FlightCondition(alpha=0.2, mach=0.2), None),
             (vt.FlightCondition(alpha=0.1, mach=0.2), None), (vt.FlightCondition(alpha=0.1, beta=0.1), None)]
    groups = _case_groups(lattice, [c for c, _ in cases], [(g,) for _, g in cases], True)
    assert [members for _, members in groups] == [[0, 3], [1, 7], [2], [4, 6], [5]]
    assert [umap.symmetric for umap, _ in groups] == [True, False, True, True, True]
    assert groups[0][0] is groups[2][0]   # one map per kind of case
    assert not any(umap.symmetric for umap, _ in _case_groups(lattice, [c for c, _ in cases], [(g,) for _, g in cases],
                                                              False))


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("solver", ["vlm", "linear", "nonlinear"])
def test_a_sweep_reads_the_memory_of_the_machine_once(monkeypatch, request, solver, device):
    """All memory checks of one solve use one value of the physical memory. The next solve reads it again.

    The plan of a vortex-lattice sweep builds the lattice before the solve, with a check of its own.
    """
    from ventorum.utils import validation

    if device == "gpu":
        request.getfixturevalue("gpu_device")
    _sweep(solver)
    calls = []
    real = validation._dense_matrix_limit
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: calls.append(1) or real())
    expected = 2 if solver == "vlm" else 1
    _sweep(solver)
    assert len(calls) == expected
    _sweep(solver)
    assert len(calls) == 2 * expected


def test_the_host_limit_is_read_again_outside_a_solve(monkeypatch):
    """Outside a solve each check reads the machine, and a nested block keeps the value of the outer one."""
    from ventorum.utils import validation

    values = iter(range(1, 10))
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: next(values))
    assert [validation._host_memory_limit() for _ in range(2)] == [1, 2]
    with validation._memory_query_scope():
        first = validation._host_memory_limit()
        with validation._memory_query_scope():
            assert validation._host_memory_limit() == first == 3
        assert validation._host_memory_limit() == 3
    assert validation._host_memory_limit() == 4


@pytest.mark.parametrize("solver", ["linear", "nonlinear"])
def test_the_loads_find_the_section_axes_of_a_lattice_once(monkeypatch, solver):
    """The axes and the span part of the section relation belong to the lattice: the next solve does not make them."""
    from ventorum.aero import loads
    from ventorum.geometry import lattice_cache

    lattice_cache.clear()
    calls = []
    axis, part = loads.section_axis, loads.span_part
    monkeypatch.setattr(loads, "section_axis", lambda *a: calls.append("axis") or axis(*a))
    monkeypatch.setattr(loads, "span_part", lambda *a: calls.append("part") or part(*a))
    first = _sweep(solver)
    second = _sweep(solver)
    assert sorted(calls) == ["axis", "part"]
    _same_results(first, second)
    lattice = first[0].details["lattice"]
    axes, span = loads._section_axes(lattice)
    expected = axis(lattice.chord_dir, lattice.dl), *part(lattice.chord_dir, lattice.dl)
    for kept, value in zip((axes, *span), expected):
        assert np.array_equal(kept, value) and not kept.flags.writeable


# ----------------------------------------------------------------------------- kernels and terms of the CPU sweeps
@pytest.mark.parametrize("kernels", [None, {}, {"influence": "numpy"}, {"induced": "none", "tensor": 3},
                                     {"tensor": "numba", "influence": "cython", "induced": "numpy", "trefftz": "tenuon"}])
@pytest.mark.parametrize("setting", ["auto", "numpy"])
def test_the_backends_of_all_kernels_are_those_of_each_kernel(monkeypatch, kernels, setting):
    """One read of the profile gives the same backends as one read for each kernel."""
    from ventorum.aero import vortex
    from ventorum.hardware import profile

    fake = None if kernels is None else {"settings": {"kernels": {"small": kernels, "medium": {"tensor": "numpy"}}}}
    monkeypatch.setattr(vortex, "_kernel_backend", setting)
    monkeypatch.setattr(profile, "active_profile", lambda: fake)
    for n in (None, 10, 500, 10 ** 5):
        expected = {kernel: vortex.kernel_backend_for(kernel, n) for kernel in vortex.KERNELS}
        assert vortex._all_kernel_backends(n) == expected == vortex._kernel_backends_for(n)
        assert vortex._kernel_cache_tag(("key",), n)[1] == tuple(expected.items())
    assert vortex._kernel_backends_for(10, {"induced"})["induced"] == vortex.BATCH_BACKEND


def test_a_kernel_cache_tag_reads_the_profile_once(monkeypatch):
    """The tag names the backend of four kernels. It reads the machine profile once."""
    from ventorum.aero import vortex
    from ventorum.hardware import profile

    calls = []
    monkeypatch.setattr(profile, "active_profile", lambda: calls.append(1))
    vortex._kernel_cache_tag(("key",), 100)
    assert len(calls) == 1


@pytest.mark.parametrize("rates", [{}, {"q": 0.2, "p": 0.1}])
def test_a_linear_batch_makes_the_terms_of_the_lattice_once(monkeypatch, rates):
    """Only the right-hand side depends on the case. The batch keeps the bits of the single solves."""
    from ventorum.solvers import core
    from ventorum.solvers.linear import LinearLLTSolver

    aircraft = vt.Aircraft(surfaces=[_wing()])
    aircraft.compute_reference_values()
    settings = vt.SolverSettings(solver_type="linear", n_panels=70)   # above the limit of the threaded contractions
    conditions = [vt.FlightCondition(V_inf=30.0 + k, alpha=0.02 * k, **rates) for k in range(5)]
    solver = LinearLLTSolver()
    lattice = solver.build(aircraft, settings, conditions[0])
    reference = (aircraft.S_ref, aircraft.b_ref, aircraft.c_ref)
    single = [solver.solve_lattice(lattice, c, settings, *reference) for c in conditions]
    calls = []
    real = core._linear_llt_terms
    monkeypatch.setattr(core, "_linear_llt_terms", lambda *a: calls.append(1) or real(*a))
    batch = solver.solve_batch(lattice, conditions, settings, *reference)
    assert len(calls) == 1
    _same_results(single, batch)


# ----------------------------------------------------------------------------- rules of the rating
def test_the_short_ways_of_the_rating_agree_with_the_rules():
    """The rating skips a rule only when the rule gives no penalty and no text."""
    from ventorum.core import trust

    rng = np.random.default_rng(3)
    limits = (trust.NEAR_FAR_FLOOR_CY, trust.NEAR_FAR_FLOOR_CN)
    seen = {True: 0, False: 0}
    for _ in range(400):
        near = [float(rng.normal() * limit * 2.0) for limit in limits]
        far = [None if rng.random() < 0.1 else float(value + rng.normal() * limit * 1.2)
               for value, limit in zip(near, limits)]
        if rng.random() < 0.05:
            near[int(rng.integers(2))] = float("nan")
        lift, angle = float(rng.uniform(0.9, 1.4)), float(rng.uniform(9.0, 14.0))
        rated = trust.evaluate_aerodynamic_trust(
            AR=8.0, CL=0.4, CDi=0.01, solver_type="vlm", n_chord=16, n_panels=60, CY=near[0], CY_farfield=far[0],
            Cn_stability=near[1], Cn_trefftz=far[1],
            spanwise_stats={"max_local_cl": lift, "max_alpha_eff_deg": angle, "sign_change_run": 0})
        lateral = trust.near_far_lateral_warnings(near[0], far[0], near[1], far[1])
        penalty, stall, _ = trust._section_stall_outcome(lift, angle, linear_model=True, polar=None)
        assert [w for w in rated.warnings if w.startswith("Near field and far field")] == lateral
        assert [w for w in rated.warnings if "section stall" in w] == stall
        assert rated.factors["stall_proximity"] == penalty
        seen[bool(lateral)] += 1
    assert min(seen.values()) > 20


@pytest.mark.parametrize("CY, CY_farfield", [(np.float32(0.0029372547), 0.001937254678138396),
                                             (np.float32(0.001), np.float32(0.0)), (np.float64(np.inf), np.inf)],
                         ids=["float32_and_float", "float32", "infinity"])
def test_the_short_way_of_the_lateral_rule_reads_numpy_values_as_the_rule_does(CY, CY_farfield):
    """A numpy float32 near a floor gives the note of the rule, and infinities give no numpy warning."""
    from ventorum.core import trust

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        rated = trust.evaluate_aerodynamic_trust(AR=8.0, CL=0.4, CDi=0.01, solver_type="vlm", n_chord=16, n_panels=60,
                                                 CY=CY, CY_farfield=CY_farfield, Cn_stability=0.0, Cn_trefftz=0.0)
    lateral = trust.near_far_lateral_warnings(CY, CY_farfield, 0.0, 0.0)
    assert [w for w in rated.warnings if w.startswith("Near field and far field")] == lateral
    assert not [str(w.message) for w in recorded if issubclass(w.category, RuntimeWarning)]


@pytest.mark.parametrize("drag, negative", [([0.01, 0.02], False), ([0.01, -1e-9], True), ([0.0, np.nan], False),
                                            ([-0.01, np.nan], True), ([], False), ([-0.0, 0.0], False)])
def test_a_negative_section_drag_is_found_beside_a_nan(drag, negative):
    """A negative section drag makes the result UNRELIABLE. A NaN has its own rule."""
    from types import SimpleNamespace

    from ventorum.core import trust

    strips = SimpleNamespace(Cd_profile=np.array(drag, dtype=float), surface_name="W")
    rated = trust.evaluate_aerodynamic_trust(
        AR=8.0, CL=0.4, CDi=0.01, solver_type="vlm", n_chord=16, n_panels=60, spanwise_list=[strips],
        spanwise_stats={"max_local_cl": 0.5, "max_alpha_eff_deg": 4.0, "sign_change_run": 0})
    assert ("negative_drag" in rated.factors) is negative


def test_the_number_checks_keep_their_refusals():
    """The short way of the checks is for a float in its range. Every other value gets the full check."""
    from ventorum.core.errors import InputError
    from ventorum.utils.validation import _check_angle, _finite_value

    for value in (0.1, -3.0, np.float64(0.2), 1, np.float32(0.5)):
        assert type(_check_angle("a", value)) is float and _check_angle("a", value) == float(value)
        assert type(_finite_value("a", value)) is float and _finite_value("a", value) == float(value)
    assert _finite_value("a", 1.0e300) == 1.0e300
    for value in (True, np.bool_(False), float("nan"), float("inf"), "0.1", None, 3.2, -3.2, np.float64("nan")):
        with pytest.raises(InputError):
            _check_angle("a", value)
    for value in (True, float("nan"), float("-inf"), "0.1", None):
        with pytest.raises(InputError):
            _finite_value("a", value)


def test_the_panel_method_reads_the_strips_of_the_mesh_once(monkeypatch):
    """Several ground planes over one mesh share its strips. Each case keeps the result of a single solve."""
    from ventorum.solvers import panel3d
    from ventorum.solvers.factory import make_solver

    wing = vt.LiftingSurface(name="P", semi_span=2.0, sections=[vt.WingSection(0.0, 1.0, shape="0012"),
                                                                vt.WingSection(1.0, 0.7, shape="0012")])
    settings = vt.SolverSettings(solver_type="panel3d", n_panels=4, n_chord=6, panel_cache=False)
    conditions = [vt.FlightCondition(alpha=a, h=h) for a, h in ((0.0, 0.5), (0.04, 0.5), (0.04, 0.8))]
    single = [make_solver("panel3d").solve(wing, c, settings) for c in conditions]
    calls = {"_wing_strips": 0, "_shedding_chords": 0}
    strips, chords = panel3d._wing_strips, panel3d._shedding_chords

    def count(name, function, *args):
        calls[name] += 1
        return function(*args)

    monkeypatch.setattr(panel3d, "_wing_strips", lambda *args: count("_wing_strips", strips, *args))
    monkeypatch.setattr(panel3d, "_shedding_chords", lambda *args: count("_shedding_chords", chords, *args))
    batch = make_solver("panel3d").solve(wing, conditions, settings)
    assert calls == {"_wing_strips": 1, "_shedding_chords": 1}
    for a, b in zip(single, batch):
        assert a.totals.trust.warnings == b.totals.trust.warnings and a.totals.trust.score == b.totals.trust.score
        assert a.details["h_min"] == b.details["h_min"]
