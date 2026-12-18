# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Shared kernel cache of the parallel angle sweep.

The parallel angle sweep (:func:`ventorum.visualization.drag_polar.alpha_sweep`)
fills its kernel cache (the fixed influence matrix and the fixed load
velocity tensor) once, before the other angles start. Its results have
the bits of the serial sweep and the dispatch record of the pool.
"""

from __future__ import annotations

import collections
import importlib.util
import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum.aero import vortex as V
from ventorum.solvers.factory import make_solver

HAVE_CYTHON = importlib.util.find_spec("ventorum.aero.vortex_cython") is not None
COMPILED = ["numba"] + (["cython"] if HAVE_CYTHON else [])

ALPHAS = np.radians([-2.0, 0.0, 3.0, 6.0, 10.0])
SCALARS = ("CL", "CDi", "CDp", "CD_total", "e", "Cl", "Cm", "Cn", "CY", "CDi_nearfield")
# The Trefftz-plane side force and yaw moment of a batch differ from those of
# a single solve in the last bits at sideslip (the existing batch loads): the
# checks compare them to round-off only.
DIAGNOSTICS = ("CY_farfield", "Cn_trefftz")
STRIP_ARRAYS = ("gamma", "Cl", "Cd_i", "Cd_profile", "alpha_eff", "alpha_i", "local_lift", "Cm_section", "Cl_freestream")
RTOL = 1e-12


@pytest.fixture(autouse=True)
def _cpu_and_kernel_backend(monkeypatch):
    """Solve on the CPU and restore the forced kernel backend after each test."""
    from ventorum import gpu

    monkeypatch.setattr(gpu, "_device", "cpu")
    old = V._kernel_backend
    yield
    V._kernel_backend = old


def _surface(name="wing", position=(0.0, 0.0, 0.0), semi_span=4.0, tip_chord=0.6, dihedral=0.0, n_panels=8):
    af = vt.LinearAirfoil(Cd0=0.008, Cm0=-0.03)
    return vt.LiftingSurface(name=name, semi_span=semi_span, n_panels=n_panels, position=np.array(position),
                             dihedral=np.radians(dihedral), sections=[
                                 vt.WingSection(y_frac=0.0, chord=1.2, airfoil=af),
                                 vt.WingSection(y_frac=1.0, chord=tip_chord, airfoil=af, twist=np.radians(-2.0))])


def _wing_and_tail() -> vt.Aircraft:
    return vt.Aircraft(surfaces=[_surface(dihedral=5.0),
                                 _surface(name="tail", position=(3.5, 0.0, 0.2), semi_span=1.2, tip_chord=0.4,
                                          n_panels=4)])


def _kernel_spy(monkeypatch) -> collections.Counter:
    """Count the compiled kernel calls by (kernel name, part selector)."""
    calls: collections.Counter = collections.Counter()
    real = V._kernel_call

    def spy(name, backend, args, parts, kin):
        calls[(name, int(parts))] += 1
        return real(name, backend, args, parts, kin)

    monkeypatch.setattr(V, "_kernel_call", spy)
    return calls


def _check(a, b, scale: float, rtol: float, label: str) -> None:
    """Check two optional numbers or arrays: same bits when *rtol* is 0, else |a - b| <= rtol * scale."""
    if a is None or b is None:
        assert a is None and b is None, label
        return
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape, label
    if rtol == 0.0:
        assert np.array_equal(a, b, equal_nan=True), label
        return
    assert np.array_equal(np.isnan(a), np.isnan(b)), label
    ok = ~np.isnan(b)
    diff = np.max(np.abs(a[ok] - b[ok]), initial=0.0)
    assert diff <= rtol * scale, f"{label}: largest difference {diff:.3e} > {rtol:.0e} * {scale:.3e}"


def _scale(x) -> float:
    """Return the scale of a quantity: its largest magnitude (at least the smallest normal number)."""
    if x is None:
        return 0.0
    return max(float(np.max(np.abs(np.asarray(x, dtype=float)), initial=0.0)), np.finfo(float).tiny)


def assert_same_result(r, s, rtol: float = 0.0, diagnostic_rtol: float = RTOL) -> None:
    """Check two solver results: the same bits (*rtol* 0) or agreement to *rtol* of the scale of each quantity.

    The scale of a total coefficient is the largest force or moment
    coefficient of the case (a coefficient that is zero by symmetry has
    round-off of that size). The scale of an array is its largest magnitude.
    The Trefftz-plane diagnostics use *diagnostic_rtol*.
    """
    t_r, t_s = r.totals, s.totals
    coeff_scale = max(_scale(getattr(t_s, n)) for n in ("CL", "CDi", "Cl", "Cm", "Cn", "CY"))
    for name in SCALARS:
        b = getattr(t_s, name)
        _check(getattr(t_r, name), b, max(_scale(b), coeff_scale), rtol, name)
    for name in DIAGNOSTICS:
        b = getattr(t_s, name)
        _check(getattr(t_r, name), b, max(_scale(b), coeff_scale), diagnostic_rtol, name)
    _check(r.totals.trust.score, s.totals.trust.score, 1.0, rtol, "trust score")
    assert r.totals.trust.rating == s.totals.trust.rating
    assert r.totals.trust.warnings == s.totals.trust.warnings
    assert r.converged == s.converged and r.iterations == s.iterations
    assert r.symmetry_used == s.symmetry_used
    g = s.details["gamma"]
    _check(r.details["gamma"], g, _scale(g), rtol, "gamma")
    assert len(r.spanwise) == len(s.spanwise)
    for sw_r, sw_s in zip(r.spanwise, s.spanwise):
        for name in STRIP_ARRAYS:
            b = getattr(sw_s, name)
            _check(getattr(sw_r, name), b, _scale(b), rtol, f"{sw_s.surface_name}.{name}")


def _setup(aircraft: vt.Aircraft, settings: vt.SolverSettings, condition: vt.FlightCondition):
    """Return the solver, a lattice without a kernel cache, the reference values and the moment reference point."""
    solver = make_solver(settings.solver_type)
    aircraft.compute_reference_values()
    rp = aircraft.moment_reference()
    lattice = solver.build(aircraft, settings, condition, None, rp)
    assert lattice.kernel_cache is None
    refs = (aircraft.S_ref, aircraft.b_ref, aircraft.c_ref)
    return solver, lattice, refs, rp


def _batch(solver, lattice, conds, settings, refs, rp, main):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return solver.solve_batch(lattice, conds, settings, *refs, ref_point=rp, main_surface=main,
                                  continuation=False)


def _singles(solver, lattice, conds, settings, refs, rp, main):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return [solver.solve_lattice(lattice, c, settings, *refs, ref_point=rp, main_surface=main) for c in conds]


# ---------------------------------------------------------------------------
# Parallel angle sweep: the fixed part is computed once, by the first angle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", COMPILED)
@pytest.mark.parametrize("n_jobs", [2, 3])
def test_parallel_alpha_sweep_has_the_bits_of_the_serial_sweep(backend, n_jobs):
    """Each angle of the parallel sweep has the bits of the serial sweep (one batch)."""
    from ventorum.visualization.drag_polar import alpha_sweep

    V.set_kernel_backend(backend)
    st = vt.SolverSettings(solver_type="vlm", n_chord=4)
    cond = vt.FlightCondition(V_inf=30.0, beta=np.radians(1.5))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        serial = alpha_sweep(_wing_and_tail(), cond, st, ALPHAS, backend="serial")
        parallel = alpha_sweep(_wing_and_tail(), cond, st, ALPHAS, n_jobs=n_jobs)
    assert len(parallel) == len(serial) == ALPHAS.size
    for a, r, s in zip(ALPHAS, parallel, serial):
        assert r.condition.alpha == float(a)
        assert_same_result(r, s)
    # The same single solves, one after the other, with one kernel cache: every field has the same bits.
    ac = _wing_and_tail()
    solver, lattice, refs, rp = _setup(ac, st, cond)
    conds = [vt.FlightCondition(V_inf=30.0, alpha=float(a), beta=cond.beta) for a in ALPHAS]
    with V.kernel_cache_scope(lattice):
        loop = _singles(solver, lattice, conds, st, refs, rp, ac.main_surface_index())
    for r, s in zip(parallel, loop):
        assert_same_result(r, s, diagnostic_rtol=0.0)


@pytest.mark.parametrize("backend", COMPILED)
def test_parallel_alpha_sweep_fills_the_fixed_part_once(backend, monkeypatch):
    """The fixed influence matrix and the fixed load tensor are computed once, not once per worker.

    Regression: every worker that started before the first case ended found
    an empty kernel cache and computed the same fixed part again.
    """
    from ventorum.utils.parallel import plan_parallel
    from ventorum.visualization.drag_polar import alpha_sweep

    V.set_kernel_backend(backend)
    calls = _kernel_spy(monkeypatch)
    st = vt.SolverSettings(solver_type="vlm", n_chord=4)
    alphas = np.radians(np.linspace(-4.0, 12.0, 12))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = alpha_sweep(_wing_and_tail(), vt.FlightCondition(V_inf=30.0), st, alphas, n_jobs=4)
    assert calls[("normal_influence_kernel", 1)] == 1
    assert calls[("velocity_tensor_kernel", 1)] == 1
    assert calls[("normal_influence_kernel", 2)] == alphas.size   # the wake part of each angle
    # Every result comes from a worker of the pool: the dispatch record names the pool.
    plan = plan_parallel(alphas.size, res[0].details["lattice"].n_panels, 4)
    assert plan.workers == 4
    for r in res:
        assert r.details["dispatch"]["workers"] == plan.workers
        assert r.details["dispatch"]["threads"] == plan.threads_per_worker
        assert r.details["lattice"].kernel_cache is None
