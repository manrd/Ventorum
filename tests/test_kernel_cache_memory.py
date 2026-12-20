# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests of the memory of the kernel cache of a sweep.

The results of a sweep keep the lattice (``details["lattice"]``), but not
the kernel cache of the sweep (:func:`ventorum.aero.vortex.kernel_cache_scope`).
The checks use weak references and ``gc.collect``, not timing. The values
of the results do not change: a test compares the bits of the coefficients
with those of the sweep that keeps the kernel cache on its lattice.
"""

from __future__ import annotations

import contextlib
import gc
import tracemalloc
import weakref

import numpy as np
import pytest

import ventorum as vt
from ventorum.aero import vortex
from ventorum.geometry import lattice_cache
from ventorum.solvers.factory import make_solver

ALPHAS = np.arange(-2.0, 8.0, 2.0)

#: Totals and spanwise names compared by the parity tests (see tests/test_batched_sweep_kernels.py).
TOTALS = ("CL", "CDi", "CDp", "CD_total", "Cl", "Cm", "Cn", "CY", "CDi_nearfield", "e")
SPANWISE = ("gamma", "Cl", "Cd_i", "alpha_eff", "alpha_i", "local_lift", "Cm_section", "Cd_profile")
#: Totals that are zero by symmetry on the symmetric wing of these tests. They may differ at machine zero.
MACHINE_ZERO = ("Cl", "Cn", "CY")
MACHINE_ZERO_LIMIT = 1e-12


def _wing(span: float = 5.0) -> vt.LiftingSurface:
    return vt.LiftingSurface(name="w", semi_span=span,
                             sections=[vt.WingSection(y_frac=0.0, chord=2.0),
                                       vt.WingSection(y_frac=1.0, chord=1.0, x_le=0.8)])


def _bits(results) -> list:
    return [(float(r.totals.CL).hex(), float(r.totals.CDi).hex(), float(r.totals.Cm).hex()) for r in results]


@pytest.fixture
def tracked_kernel_caches(monkeypatch):
    """Record a weak reference to each kernel cache that kernel_cache_scope makes, and whether it was filled."""
    refs: list = []

    class Tracked(vortex.KernelCache):
        __slots__ = ("filled",)

        def __init__(self):
            super().__init__()
            self.filled = False
            refs.append(weakref.ref(self))

        def __setitem__(self, key, value):
            self.filled = True
            super().__setitem__(key, value)

    monkeypatch.setattr(vortex, "KernelCache", Tracked)
    return refs


def _old_sweep_bits(span: float = 5.0) -> list:
    """Bits of the sweep with the kernel cache on the lattice that the results keep (the path before the change)."""
    ac = vt.Aircraft(surfaces=[_wing(span)])
    ac.compute_reference_values()
    settings = vt.SolverSettings(solver_type="vlm", n_panels=20)
    solver = make_solver("vlm")
    rp = ac.moment_reference()
    lattice = solver.build(ac, settings, vt.FlightCondition(V_inf=50.0), None, rp)
    lattice.kernel_cache = {}
    conds = [vt.FlightCondition(V_inf=50.0, alpha=float(np.radians(a))) for a in ALPHAS]
    res = solver.solve_batch(lattice, conds, settings, ac.S_ref, ac.b_ref, ac.c_ref, ref_point=rp,
                             main_surface=ac.main_surface_index())
    return _bits(res)


# ---------------------------------------------------------------------------
# Kernel cache of a sweep
# ---------------------------------------------------------------------------


def test_kernel_cache_scope_restores_the_old_value():
    holder = type("Holder", (), {})()   # any object with a kernel_cache attribute
    holder.kernel_cache = None
    with vortex.kernel_cache_scope(holder) as cache:
        assert holder.kernel_cache is cache
        assert isinstance(cache, vortex.KernelCache)
        weakref.ref(cache)   # the cache accepts weak references
    assert holder.kernel_cache is None
    old = {"x": 1}
    holder.kernel_cache = old
    with pytest.raises(RuntimeError), vortex.kernel_cache_scope(holder):
        raise RuntimeError("stop")
    assert holder.kernel_cache is old


def test_sweep_results_do_not_keep_the_kernel_cache(tracked_kernel_caches):
    """A kept sweep result does not keep the kernel cache alive; its values and its lattice stay."""
    lattice_cache.clear()
    res = vt.analyze_sweep(_wing(), ALPHAS, solver="vlm", n_panels=20, n_jobs=1)
    gc.collect()
    assert len(tracked_kernel_caches) == 1
    ref = tracked_kernel_caches[0]
    assert ref() is None, "the results keep the kernel cache of the sweep alive"
    lat = res[0].details["lattice"]
    assert lat.kernel_cache is None
    assert all(r.details["lattice"] is lat for r in res)
    # The result outlives the cache entry: values and lattice geometry stay.
    before = _bits(res)
    n_panels, cp = lat.n_panels, np.array(lat.cp)
    lattice_cache.clear()
    gc.collect()
    assert _bits(res) == before
    assert res[0].details["lattice"].n_panels == n_panels
    np.testing.assert_array_equal(res[0].details["lattice"].cp, cp)
    # The same bits as the sweep with the kernel cache kept on the lattice.
    assert before == _old_sweep_bits()


def test_sweep_uses_the_kernel_cache(tracked_kernel_caches):
    """The sweep still fills its kernel cache (the fixed part is computed once)."""
    seen = []
    orig = vortex.influence_matrix

    def spy(*args, **kwargs):
        cache = kwargs.get("cache")
        seen.append(cache is not None and len(cache) >= 0)
        return orig(*args, **kwargs)

    import ventorum.solvers.core as core

    lattice_cache.clear()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(core, "influence_matrix", spy)
        vt.analyze_sweep(_wing(), ALPHAS, solver="vlm", n_panels=20, n_jobs=1)
    assert seen and all(seen)
    gc.collect()
    assert tracked_kernel_caches[0]() is None


def test_parallel_alpha_sweep_does_not_keep_the_kernel_cache(tracked_kernel_caches):
    """The parallel path of alpha_sweep (pool of workers) drops its kernel cache after the sweep."""
    from ventorum.visualization.drag_polar import alpha_sweep

    lattice_cache.clear()
    settings = vt.SolverSettings(solver_type="vlm", n_panels=24)
    res = alpha_sweep(vt.Aircraft(surfaces=[_wing()]), vt.FlightCondition(V_inf=50.0), settings, np.radians(ALPHAS),
                      n_jobs=2)
    gc.collect()
    assert len(res) == ALPHAS.size
    assert tracked_kernel_caches, "the sweep made no kernel cache"
    assert all(r() is None for r in tracked_kernel_caches)
    for r in res:
        assert r.details["lattice"].kernel_cache is None


def test_rate_derivatives_do_not_keep_the_kernel_cache(tracked_kernel_caches):
    lattice_cache.clear()
    cond = vt.FlightCondition(V_inf=50.0, alpha=float(np.radians(3.0)))
    out = vt.rate_derivatives(_wing(), cond, settings=vt.SolverSettings(solver_type="vlm", n_panels=16))
    gc.collect()
    assert len(tracked_kernel_caches) == 1
    assert tracked_kernel_caches[0]() is None
    assert np.isfinite(out.derivatives["CL_q"])


# ---------------------------------------------------------------------------
# Induced-velocity tensor of the loads
# ---------------------------------------------------------------------------


@pytest.fixture
def compiled_backend():
    """Force the Numba backend: the induced-velocity tensor exists only on a compiled backend."""
    old = vortex._kernel_backend
    vortex.set_kernel_backend("numba")
    try:
        yield
    finally:
        vortex.set_kernel_backend(old)


@pytest.fixture
def held_kernel_caches(monkeypatch):
    """Keep a strong reference to every kernel cache that a sweep makes (the sweep drops its own)."""
    held: list = []

    class Held(vortex.KernelCache):
        __slots__ = ()

        def __init__(self):
            super().__init__()
            held.append(self)

    monkeypatch.setattr(vortex, "KernelCache", Held)
    return held


def _sweep(n_panels: int = 24, k: int = 1) -> list:
    """Run solve_sweep of a free-air wing with *k* angles and return the results."""
    lattice_cache.clear()
    ac = vt.Aircraft(surfaces=[_wing()])
    settings = vt.SolverSettings(solver_type="vlm", n_panels=n_panels)
    return make_solver("vlm").solve_sweep(ac, vt.FlightCondition(V_inf=50.0), settings,
                                         np.radians(np.linspace(2.0, 10.0, k)))


def _keep_tensor(monkeypatch) -> None:
    """Make the sweep keep the tensor cache, as the code did before the change (for A/B tests)."""
    import ventorum.solvers.lattice_base as lattice_base

    monkeypatch.setattr(lattice_base, "_tensor_cache_policy", lambda allow: contextlib.nullcontext())


def _assert_bits_equal(a, b, what: str) -> None:
    """Assert that two arrays (or floats) have the same bits."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape, what
    np.testing.assert_array_equal(a.view(np.uint64), b.view(np.uint64), err_msg=what)


def test_tensor_cache_policy_restores_the_previous_value():
    """The policy is True outside a block, nests, and is restored after an error."""
    assert vortex._tensor_cache_allowed()
    with vortex._tensor_cache_policy(False):
        assert not vortex._tensor_cache_allowed()
        with vortex._tensor_cache_policy(True):
            assert vortex._tensor_cache_allowed()
        assert not vortex._tensor_cache_allowed()
    assert vortex._tensor_cache_allowed()
    with pytest.raises(RuntimeError), vortex._tensor_cache_policy(False):
        raise RuntimeError("stop")
    assert vortex._tensor_cache_allowed()


def test_one_angle_sweep_does_not_cache_the_induced_velocity_tensor(compiled_backend, held_kernel_caches):
    """A one-angle sweep keeps the fixed matrix A in its kernel cache, but not the loads tensor T."""
    _sweep(k=1)
    assert len(held_kernel_caches) == 1
    one = held_kernel_caches[0]
    assert any(key[0] == "A" for key in one if isinstance(key, tuple))
    assert not any(key[0] == "T" for key in one if isinstance(key, tuple))
    held_kernel_caches.clear()
    _sweep(k=2)
    many = held_kernel_caches[0]
    assert any(key[0] == "T" for key in many if isinstance(key, tuple)), "the two-angle sweep lost the tensor cache"


def test_one_angle_tensor_cache_changes_only_machine_zero_totals(compiled_backend, monkeypatch):
    """The one-angle sweep with and without the tensor cache has the same bits, except at machine zero."""
    without_t = _sweep(k=1)     # the new path: no tensor cache for one angle
    _keep_tensor(monkeypatch)
    with_t = _sweep(k=1)        # the path before the change
    for r, s in zip(with_t, without_t, strict=True):
        _assert_bits_equal(r.details["gamma"], s.details["gamma"], "gamma")
        for name in TOTALS:
            a, b = getattr(r.totals, name), getattr(s.totals, name)
            if name in MACHINE_ZERO:
                if a != b:
                    assert abs(a) < MACHINE_ZERO_LIMIT and abs(b) < MACHINE_ZERO_LIMIT, (name, a, b)
            else:
                assert a == b, (name, a, b)
        for sw_r, sw_s in zip(r.spanwise, s.spanwise, strict=True):
            for name in SPANWISE:
                _assert_bits_equal(getattr(sw_r, name), getattr(sw_s, name), name)


def test_one_angle_sweep_peak_memory_without_the_tensor(compiled_backend, monkeypatch):
    """A one-angle sweep without the tensor cache peaks well below the same sweep with it."""
    _sweep(n_panels=20)   # warm up the compilation

    def peak(keep: bool) -> int:
        with monkeypatch.context() as mp:
            if keep:
                _keep_tensor(mp)
            tracemalloc.start()
            try:
                _sweep(n_panels=100)
                return int(tracemalloc.get_traced_memory()[1])
            finally:
                tracemalloc.stop()

    with_t = peak(True)
    without_t = peak(False)
    assert without_t < 0.8 * with_t, (with_t, without_t)


