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
import dataclasses
import gc
import os
import tracemalloc
import weakref

import numpy as np
import pytest

import ventorum as vt
from ventorum.aero import vortex
from ventorum.core.datatypes import IntegratedResult, SpanwiseResult
from ventorum.geometry import lattice_cache
from ventorum.solvers.factory import make_solver

ALPHAS = np.arange(-2.0, 8.0, 2.0)

#: Totals that sum the surface forces. The path without the tensor sums them in another order.
FORCE_TOTALS = ("CDi_nearfield", "CY", "Cl", "Cm", "Cn")
#: Round-off bound of the force totals (see :func:`_assert_round_off`).
PARITY_RTOL = 2e-13
PARITY_ATOL = 1e-13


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


def _review_wing(dihedral: float = 0.0) -> vt.LiftingSurface:
    """The tapered wing of the independent review: 80 spanwise strips, twist and a linear airfoil."""
    af = vt.LinearAirfoil(Cd0=0.008, Cm0=-0.03)
    return vt.LiftingSurface(
        name="w", semi_span=5.0, n_panels=40, dihedral=dihedral,
        sections=[vt.WingSection(y_frac=0.0, chord=1.25, airfoil=af),
                  vt.WingSection(y_frac=1.0, chord=0.8, airfoil=af, twist=np.radians(-2.0))])


def _review_sweep(dihedral: float = 0.0, beta: float = 0.0) -> list:
    """Run one angle (2 deg) of the review's wing with the default settings."""
    lattice_cache.clear()
    ac = vt.Aircraft(surfaces=[_review_wing(dihedral)])
    cond = vt.FlightCondition(V_inf=50.0, beta=beta)
    return make_solver("vlm").solve_sweep(ac, cond, vt.SolverSettings(solver_type="vlm"), np.radians([2.0]))


def _one_angle_pair(monkeypatch, **kw) -> tuple:
    """Return the one-angle results with the tensor cache and without it."""
    without_t = _review_sweep(**kw)      # the new path: no tensor cache for one angle
    with monkeypatch.context() as mp:
        _keep_tensor(mp)
        with_t = _review_sweep(**kw)     # the path before the change
    return with_t[0], without_t[0]


def _keep_tensor(monkeypatch) -> None:
    """Make the sweep keep the tensor cache, as the code did before the change (for A/B tests)."""
    import ventorum.solvers.lattice_base as lattice_base

    monkeypatch.setattr(lattice_base, "_tensor_cache_policy", lambda allow: contextlib.nullcontext())


def _assert_bits_equal(a, b, what: str) -> None:
    """Assert that two arrays (or floats) have the same bits."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape, what
    np.testing.assert_array_equal(a.view(np.uint64), b.view(np.uint64), err_msg=what)


def _assert_same_value(a, b, what: str) -> None:
    """Assert that two floats (or None) have the same bits."""
    if a is None or b is None:
        assert a is None and b is None, (what, a, b)
        return
    assert np.float64(a).tobytes() == np.float64(b).tobytes(), (what, a, b)


def _assert_round_off(a, b, what: str) -> None:
    """Assert that two force totals agree within the round-off bound.

    The bound is ``PARITY_RTOL * max(|a|, |b|) + PARITY_ATOL``. Each force
    total is a sum of ``n = 320`` panel terms (the panels of the test mesh),
    normalized by the dynamic pressure times the area. A floating-point sum
    of n terms has an error of at most ``gamma_n * sum|x_i|``, with
    ``gamma_n = n u / (1 - n u)`` and ``u = 2**-53 = 1.11e-16``; two
    summation orders differ by at most twice that, ``2 n u = 7.1e-14`` for
    n = 320. The terms of these attached-flow cases add mostly in phase, so
    the sum of the absolute terms is a small multiple of the total:
    ``PARITY_RTOL = 2e-13`` covers ``2 n u`` with a factor of about 3. The
    largest measured change is 4.1e-14 relative (``CDi_nearfield`` at 2000
    panels, the independent review). The absolute floor covers the totals
    that are zero by symmetry, where a relative bound says nothing: their
    absolute round-off is of the order of u times the force and moment
    scale (about 1e-14 in the worst case) and the measured changes are
    1e-21 to 3e-19. A real change is far larger: a perturbation of one term
    by 1e-10 fails this bound.
    """
    assert a is not None and b is not None, (what, a, b)
    a, b = float(a), float(b)
    bound = PARITY_RTOL * max(abs(a), abs(b)) + PARITY_ATOL
    assert abs(a - b) <= bound, (what, a, b, abs(a - b), bound)


def _assert_same_trust(a, b) -> None:
    """Assert that two trust scores have the same values."""
    for name in ("score", "uncertainty_CL", "uncertainty_CDi", "uncertainty_LD"):
        _assert_same_value(getattr(a, name), getattr(b, name), f"trust.{name}")
    assert a.rating == b.rating and a.drag_rating == b.drag_rating
    assert a.factors.keys() == b.factors.keys()
    for key in a.factors:
        _assert_same_value(a.factors[key], b.factors[key], f"trust.factors[{key!r}]")
    assert a.warnings == b.warnings and a.recommendations == b.recommendations


def _assert_parity(r, s, force_totals: tuple = FORCE_TOTALS) -> None:
    """Compare every field of two one-angle results.

    The totals in *force_totals* agree within the round-off bound of
    :func:`_assert_round_off`; every other field of the integrated result,
    of the spanwise block and the panel circulation is bit-identical.
    """
    for f in dataclasses.fields(IntegratedResult):
        a, b = getattr(r.totals, f.name), getattr(s.totals, f.name)
        if f.name == "trust":
            _assert_same_trust(a, b)
        elif f.name in force_totals:
            _assert_round_off(a, b, f"totals.{f.name}")
        else:
            _assert_same_value(a, b, f"totals.{f.name}")
    _assert_bits_equal(r.details["gamma"], s.details["gamma"], "details gamma")
    assert len(r.spanwise) == len(s.spanwise)
    for i, (a, b) in enumerate(zip(r.spanwise, s.spanwise, strict=True)):
        for f in dataclasses.fields(SpanwiseResult):
            x, y = getattr(a, f.name), getattr(b, f.name)
            if isinstance(x, str) or isinstance(y, str):
                assert x == y, (i, f.name, x, y)
            elif x is None or y is None:
                assert x is None and y is None, (i, f.name)
            else:
                _assert_bits_equal(x, y, f"spanwise[{i}].{f.name}")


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


def _assert_roundoff_change(with_t, without_t):
    """The mesh shows the round-off change that the parity check allows.

    The last bits depend on the CPU, and the change can be zero. So this holds
    only on the machine of the bit pins (VENTORUM_BIT_PINS=1).
    """
    if os.environ.get("VENTORUM_BIT_PINS") == "1":
        assert with_t.totals.CDi_nearfield != without_t.totals.CDi_nearfield, "the mesh does not show the round-off change"


def test_one_angle_tensor_cache_keeps_the_bits_except_the_force_totals(compiled_backend, monkeypatch):
    """Every field of a one-angle sweep with and without the tensor cache: the force totals to round-off.

    The mesh is the tapered wing of the independent review, with 80 spanwise
    strips (n_panels=40 per semi-span).
    """
    # Free air, symmetric wing: Cl, Cn and CY are zero by symmetry and change
    # at machine zero, so they are compared with the absolute floor too.
    with_t, without_t = _one_angle_pair(monkeypatch)
    _assert_roundoff_change(with_t, without_t)
    _assert_parity(with_t, without_t)
    # Sideslip with dihedral: CY and Cn are physical, and Cl is a real value.
    with_t, without_t = _one_angle_pair(monkeypatch, dihedral=np.radians(4.0), beta=np.radians(3.0))
    _assert_roundoff_change(with_t, without_t)
    _assert_parity(with_t, without_t)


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


