# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Keep solved unit fields when one panel solver exceeds the host cache budget."""

from types import SimpleNamespace

import numpy as np
import pytest

from ventorum.core.datatypes import Aircraft, FlightCondition, LiftingSurface, SolverSettings, WingSection
from ventorum.panel3d import cache
from ventorum.solvers.panel3d import PanelMethodSolver


@pytest.fixture(autouse=True)
def _empty_cache():
    cache.clear_cache()
    yield
    cache.clear_cache()


def _solve(backend="numpy", *, alpha=3.0, height=None, cached=True):
    surface = LiftingSurface(
        name="wing", semi_span=2.0,
        sections=[WingSection(y_frac=0.0, chord=0.8, shape="2412"),
                  WingSection(y_frac=1.0, chord=0.5, shape="2412")],
    )
    condition = FlightCondition(V_inf=30.0, alpha=np.radians(alpha), h=height)
    settings = SolverSettings(
        n_panels=5, n_chord=6, panel_backend=backend,
        panel_cache=cached, panel_ground_solver="direct",
    )
    return PanelMethodSolver().solve(Aircraft(surfaces=[surface]), condition, settings)


def _assert_bits(actual, expected):
    for name in ("CL", "CDi", "CY", "Cl", "Cm", "Cn", "CDi_nearfield"):
        assert getattr(actual.totals, name) == getattr(expected.totals, name), name
    for name in ("cp", "mu", "sigma", "velocity", "mu_w"):
        assert np.array_equal(
            getattr(actual.details["panel_result"], name),
            getattr(expected.details["panel_result"], name),
        ), name


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_oversized_solver_keeps_unit_solutions_and_rebuilds_body(monkeypatch, backend):
    """Discard body matrices, reuse free-air units, and rebuild a new ground system."""
    if backend == "numba":
        pytest.importorskip("numba")
    reference = _solve(backend)
    entry = next(iter(cache._entries.values()))
    solver = entry.solver
    configuration = solver._configs[("free",)]
    unit_mu = configuration.unit_mu
    unit_grad = configuration.unit_grad
    full_bytes = cache.solver_bytes(solver)[0]
    body = solver._body_parts
    solver._body_parts = None
    compact_bytes = cache.solver_bytes(solver)[0]
    solver._body_parts = body
    assert compact_bytes < full_bytes
    monkeypatch.setattr(cache, "MAX_BYTES", (full_bytes + compact_bytes) // 2)

    _assert_bits(_solve(backend), reference)
    assert cache.cache_info()["entries"] == 1
    assert entry.host_bytes == cache.solver_bytes(solver)[0]
    assert entry.host_bytes <= cache.MAX_BYTES
    assert solver._body_parts is None
    assert solver._configs[("free",)] is configuration
    assert configuration.unit_mu is unit_mu
    assert configuration.unit_grad is unit_grad
    reused = _solve(backend)
    assert reused.details["dispatch"]["cached_solver"] is True
    assert reused.details["dispatch"]["factorization_count"] == 0
    _assert_bits(reused, reference)

    # A new configuration needs the dropped body influence again.
    ground = _solve(backend, height=2.0)
    assert ground.details["dispatch"]["cached_solver"] is True
    assert ground.details["dispatch"]["factorization_count"] == 1
    _assert_bits(ground, _solve(backend, height=2.0, cached=False))


def _fake_solver(body, units, full=None):
    return SimpleNamespace(
        _body_parts={"A_full": body}, _configs={("free",): {"units": units}},
        _full_solver=full, backend="numpy",
    )


def _fake_entry(solver):
    host, device = cache.solver_bytes(solver)
    entry = cache._Entry(
        key=("entry",), geom_key=("geometry",), geometry=None,
        solver=solver, gpu=False, host_bytes=host, device_bytes=device,
    )
    cache._entries[entry.key] = entry
    return entry


def test_compaction_keeps_fallback_units(monkeypatch):
    """The full-mesh fallback drops its body cache and keeps its solved units too."""
    full_units = np.arange(12.0)
    half_units = np.arange(6.0)
    full = _fake_solver(np.zeros((30, 30)), full_units)
    solver = _fake_solver(np.zeros((15, 15)), half_units, full)
    entry = _fake_entry(solver)
    monkeypatch.setattr(cache, "MAX_BYTES", half_units.nbytes + full_units.nbytes)
    assert cache._enforce_bounds(entry) == []
    assert solver._body_parts is None and full._body_parts is None
    assert solver._full_solver is full
    assert solver._configs[("free",)]["units"] is half_units
    assert full._configs[("free",)]["units"] is full_units
    assert entry.host_bytes == cache.MAX_BYTES
    assert entry.device_bytes == 0
    assert not entry.evicted


def test_compaction_counts_shared_buffers_before_eviction(monkeypatch):
    """A body buffer also held by a unit field is not counted as freed memory."""
    shared = np.ones((20, 20))
    solver = _fake_solver(shared, shared)
    entry = _fake_entry(solver)
    monkeypatch.setattr(cache, "MAX_BYTES", shared.nbytes - 1)
    assert cache._enforce_bounds(entry) == [entry]
    assert entry.host_bytes == shared.nbytes
    assert entry.evicted
    assert cache.cache_info()["entries"] == 0


def test_compaction_leaves_other_solver_in_use_unchanged(monkeypatch):
    """Compaction of the released solver does not touch an active cache lease."""
    busy = _fake_entry(_fake_solver(np.ones((10, 10)), np.ones(5)))
    busy.in_use = True
    body = busy.solver._body_parts
    units = np.ones(6)
    solver = _fake_solver(np.ones((30, 30)), units)
    host, device = cache.solver_bytes(solver)
    latest = cache._Entry(
        key=("latest",), geom_key=("latest-geometry",), geometry=None,
        solver=solver, gpu=False, host_bytes=host, device_bytes=device,
    )
    cache._entries[latest.key] = latest
    monkeypatch.setattr(cache, "MAX_BYTES", busy.host_bytes + units.nbytes)
    assert cache._enforce_bounds(latest) == []
    assert busy.in_use and not busy.evicted
    assert busy.solver._body_parts is body
    assert solver._body_parts is None
    assert cache.cache_info()["entries"] == 2


@pytest.mark.gpu
def test_gpu_compaction_keeps_device_units(monkeypatch):
    """The common compaction path keeps the GPU units and releases device body arrays."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    reference = _solve("gpu")
    entry = next(iter(cache._entries.values()))
    solver = entry.solver
    configuration = solver._configs[("free",)]
    unit_mu = configuration.unit_mu_t
    unit_sigma = solver._gpu_unit_sigma
    host, device = cache.solver_bytes(solver)
    # GPU body matrices live on the device. This extra host buffer exercises
    # the common host-budget branch with a small mesh.
    solver._body_parts["host_buffer"] = np.ones(1024)
    monkeypatch.setattr(cache, "MAX_BYTES", host)
    compacted = _solve("gpu")
    _assert_bits(compacted, reference)
    assert cache.cache_info()["entries"] == 1
    assert solver._body_parts is None
    assert entry.host_bytes <= cache.MAX_BYTES
    assert entry.device_bytes < device
    assert configuration.unit_mu_t is unit_mu
    assert solver._gpu_unit_sigma is unit_sigma
    reused = _solve("gpu")
    assert reused.details["dispatch"]["cached_solver"] is True
    assert reused.details["dispatch"]["factorization_count"] == 0
    _assert_bits(reused, reference)
