# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Work of a sweep that does not depend on the case, and the projections of the GPU velocity tensor.

A sweep must make such work once and not once per case or per kernel. These
changes must not change a result. The tests compare the bits and the texts
with the way that repeats the work.
"""

from __future__ import annotations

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
    return dl, {"normal": normal, "axis": axis}, Vt


@pytest.mark.gpu
@pytest.mark.parametrize("fold", [False, True])
@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_the_projection_kernel_gives_the_bits_of_einsum(gpu_device, monkeypatch, precision, flat, fold):
    """The kernel with the order of a size gives both projections with the bits of the product of PyTorch."""
    import torch

    from ventorum.gpu import engine

    monkeypatch.setattr(engine, "PROJECTION_KERNEL_ENTRIES", 0)
    if fold:
        monkeypatch.setattr(engine, "MAX_CASE_STRIDE", 1)
    for K, n in ((1, 1), (1, 7), (6, 5), (3, 40), (33, 40), (7, 80), (1, 250), (12, 100), (32, 150), (4, 300)):
        dl, md, Vt = _projection_case(precision, K, n, flat)
        order = engine._projection_order(dl, K, n)
        for got, name in zip(engine._projections(dl, md, Vt, order), ("normal", "axis")):
            assert got.is_contiguous()
            assert torch.equal(got, engine._project(Vt, md[name])), (K, n, name, order)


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
    new = vt.analyze_sweep(_wing(flat), angles, settings=settings)
    count = len(launched)
    monkeypatch.setattr(engine, "PROJECTION_KERNEL_ENTRIES", 10 ** 12)
    old = vt.analyze_sweep(_wing(flat), angles, settings=settings)
    assert count >= 1 and len(launched) == count
    _same_results(old, new)
