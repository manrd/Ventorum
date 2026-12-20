# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Shared kernel caches and shared factorisations of sweeps and batches.

* The parallel angle sweep (:func:`ventorum.visualization.drag_polar.alpha_sweep`)
  fills its kernel cache (the fixed influence matrix and the fixed load
  velocity tensor) once, before the other angles start. Its results have
  the bits of the serial sweep and the dispatch record of the pool.
* :meth:`ventorum.solvers.lattice_base.LatticeSolver.solve_batch` of the
  vortex lattice gives the free-air cases a kernel cache when the lattice has
  none. The results equal the single solves to round-off. Without the cache
  (cache limit 0) they have the bits of the single solves.
* :func:`ventorum.solvers.core.solve_vlm_batch` solves the cases of each
  unknown map together, also when the maps of the batch are different. A case
  with its own matrix keeps the bits of :func:`ventorum.solvers.core.solve_vlm`.
  Cases with the same matrix share one factorisation and agree to round-off.

The tolerance of the round-off checks is 1e-12 relative to the scale of each
quantity. The measured differences are about 1e-15 relative (the cached sum
"fixed part plus wake part" and the solve with several right-hand sides add
the same terms in a different order).
"""

from __future__ import annotations

import collections
import gc
import importlib.util
import warnings
import weakref

import numpy as np
import pytest

import ventorum as vt
from ventorum.aero import vortex as V
from ventorum.aero.system import ground_plane_from_condition, wake_direction
from ventorum.solvers import core
from ventorum.solvers.factory import make_solver
from ventorum.solvers.lattice_base import LatticeSolver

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
# The cases of the static derivatives: the symmetric map (alpha steps) and the full map (beta steps).
STATIC_STEPS = [{"alpha": np.radians(4.0)}, {"alpha": np.radians(4.5)}, {"alpha": np.radians(3.5)},
                {"alpha": np.radians(4.0), "beta": np.radians(1.0)}, {"alpha": np.radians(4.0), "beta": np.radians(-1.0)}]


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


# ---------------------------------------------------------------------------
# solve_batch of the vortex lattice: kernel cache for the free-air cases
# ---------------------------------------------------------------------------

BATCH_CASES = {
    # One unknown map, a wake direction per case.
    "alpha": ({}, [{"alpha": np.radians(a)} for a in (-2.0, 3.0, 8.0)]),
    # Sideslip: the map without symmetry.
    "sideslip": ({}, [{"alpha": np.radians(4.0), "beta": np.radians(b)} for b in (1.0, 3.0, 6.0)]),
    # The cases of the static derivatives: two maps.
    "alpha and beta steps": ({}, STATIC_STEPS),
    # Compressible: the stretched lattice has no kernel cache.
    "mach": ({"mach": 0.3}, [{"alpha": np.radians(a)} for a in (0.0, 4.0)]),
}


@pytest.mark.parametrize("backend", COMPILED)
@pytest.mark.parametrize("case", list(BATCH_CASES))
def test_vlm_batch_equals_single_solves(backend, case):
    """A vortex-lattice batch equals the single solves to round-off; the kernel cache is the only difference."""
    V.set_kernel_backend(backend)
    base_kw, items = BATCH_CASES[case]
    ac = _wing_and_tail()
    st = vt.SolverSettings(solver_type="vlm", n_chord=4)
    conds = [vt.FlightCondition(V_inf=30.0, **base_kw, **kw) for kw in items]
    solver, lattice, refs, rp = _setup(ac, st, conds[0])
    main = ac.main_surface_index()
    singles = _singles(solver, lattice, conds, st, refs, rp, main)
    batch = _batch(solver, lattice, conds, st, refs, rp, main)
    assert lattice.kernel_cache is None
    for r, s in zip(batch, singles):
        assert_same_result(r, s, RTOL)
    # Without the cache (limit 0 bytes) the batch has the bits of the single solves.
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(V, "_CACHE_LIMIT_BYTES", 0)
        plain = _batch(solver, lattice, conds, st, refs, rp, main)
    for r, s in zip(plain, singles):
        assert_same_result(r, s)


def test_vlm_batch_computes_the_fixed_part_once_per_unknown_map(monkeypatch):
    """The batch computes the fixed matrix and the fixed load tensor once for each unknown map."""
    V.set_kernel_backend("numba")
    calls = _kernel_spy(monkeypatch)
    _, items = BATCH_CASES["alpha and beta steps"]
    ac = _wing_and_tail()
    st = vt.SolverSettings(solver_type="vlm", n_chord=4)
    conds = [vt.FlightCondition(V_inf=30.0, **kw) for kw in items]
    solver, lattice, refs, rp = _setup(ac, st, conds[0])
    _batch(solver, lattice, conds, st, refs, rp, ac.main_surface_index())
    assert calls[("normal_influence_kernel", 1)] == 2      # symmetric map and full map
    assert calls[("normal_influence_kernel", 0)] == 0      # no full matrix without the cache
    assert calls[("normal_influence_kernel", 2)] == len(conds)
    # The loads use the full map for all cases (with or without the symmetric fold).
    assert calls[("velocity_tensor_kernel", 1)] == 2


def test_vlm_batch_does_not_keep_its_kernel_cache(monkeypatch):
    """The batch frees its kernel cache; a later single solve gives the bits of a solve on a new lattice."""
    made = []

    class Tracked(V.KernelCache):
        __slots__ = ()

        def __init__(self):
            super().__init__()
            made.append(weakref.ref(self))

    monkeypatch.setattr(V, "KernelCache", Tracked)
    V.set_kernel_backend("numba")
    _, items = BATCH_CASES["alpha and beta steps"]
    ac = _wing_and_tail()
    st = vt.SolverSettings(solver_type="vlm", n_chord=4)
    conds = [vt.FlightCondition(V_inf=30.0, **kw) for kw in items]
    solver, lattice, refs, rp = _setup(ac, st, conds[0])
    main = ac.main_surface_index()
    res = _batch(solver, lattice, conds, st, refs, rp, main)
    gc.collect()
    assert len(made) == 1
    assert made[0]() is None, "the results keep the kernel cache of the batch alive"
    assert lattice.kernel_cache is None
    assert all(r.details["lattice"].kernel_cache is None for r in res)
    # A single solve after the batch uses no cache: the bits of a new lattice.
    _, fresh, _, _ = _setup(_wing_and_tail(), st, conds[0])
    assert_same_result(_singles(solver, lattice, conds[3:4], st, refs, rp, main)[0],
                       _singles(solver, fresh, conds[3:4], st, refs, rp, main)[0])


def test_vlm_batch_uses_the_kernel_cache_of_the_caller(monkeypatch):
    """A lattice that has a kernel cache (a sweep) keeps it: the batch fills it and opens no other cache."""
    made = []

    class Tracked(V.KernelCache):
        __slots__ = ()

        def __init__(self):
            super().__init__()
            made.append(1)

    V.set_kernel_backend("numba")
    _, items = BATCH_CASES["alpha"]
    ac = _wing_and_tail()
    st = vt.SolverSettings(solver_type="vlm", n_chord=4)
    conds = [vt.FlightCondition(V_inf=30.0, **kw) for kw in items]
    solver, lattice, refs, rp = _setup(ac, st, conds[0])
    with V.kernel_cache_scope(lattice) as cache:
        monkeypatch.setattr(V, "KernelCache", Tracked)
        _batch(solver, lattice, conds, st, refs, rp, ac.main_surface_index())
        assert lattice.kernel_cache is cache
        assert len(cache) > 0
    assert made == []
    assert lattice.kernel_cache is None


def test_vlm_batch_follows_a_lattice_edited_between_two_batches():
    """A change of the lattice between two batches reaches the second batch (no stale cache)."""
    V.set_kernel_backend("numba")
    _, items = BATCH_CASES["alpha and beta steps"]
    st = vt.SolverSettings(solver_type="vlm", n_chord=4)
    conds = [vt.FlightCondition(V_inf=30.0, **kw) for kw in items]
    solver, lattice, refs, rp = _setup(_wing_and_tail(), st, conds[0])
    main = 0
    first = _batch(solver, lattice, conds, st, refs, rp, main)
    _, reference, _, _ = _setup(_wing_and_tail(), st, conds[0])

    def edit(lat):
        # Tilt the boundary-condition normals: a different system matrix and right-hand side.
        normal = np.array(lat.normal_bc)
        normal[:, 0] += 0.05
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        lat.normal_bc = normal

    edit(lattice)
    edit(reference)
    second = _batch(solver, lattice, conds, st, refs, rp, main)
    expected = _batch(solver, reference, conds, st, refs, rp, main)
    for r1, r2, e in zip(first, second, expected):
        assert r2.totals.CL != r1.totals.CL
        assert_same_result(r2, e)


def test_vlm_batches_in_threads_on_one_lattice():
    """Batches on one lattice in several threads give the bits of one batch; the lattice gets no cache.

    The kernel cache of a batch is on a shallow copy of the lattice, so a
    batch does not change the lattice that another thread solves.
    """
    from concurrent.futures import ThreadPoolExecutor

    V.set_kernel_backend("numba")
    _, items = BATCH_CASES["alpha and beta steps"]
    ac = _wing_and_tail()
    st = vt.SolverSettings(solver_type="vlm", n_chord=4)
    conds = [vt.FlightCondition(V_inf=30.0, **kw) for kw in items]
    solver, lattice, refs, rp = _setup(ac, st, conds[0])
    reference = _batch(solver, lattice, conds, st, refs, rp, 0)

    def run(_):
        return solver.solve_batch(lattice, conds, st, *refs, ref_point=rp, main_surface=0, continuation=False)

    with ThreadPoolExecutor(max_workers=3) as ex:
        outs = list(ex.map(run, range(6)))
    assert lattice.kernel_cache is None
    for out in outs:
        for r, s in zip(out, reference):
            assert_same_result(r, s, diagnostic_rtol=0.0)
            assert r.details["lattice"] is lattice


def test_ground_and_lifting_line_batches_kernel_cache(monkeypatch):
    """The vortex-lattice ground batch opens its kernel caches and frees them.

    It caches the real fixed part of its matrices and of its load velocity
    tensors (see ``tests/test_ground_fixed_cache.py``): one cache for the
    solve and one for the loads. The caches are on shallow copies of the
    lattice, so the lattice of the caller does not change. The lifting-line
    batches keep the bits of their single solves (see
    ``tests/test_sweep_batch.py``) and open no cache.
    """
    made = []

    class Tracked(V.KernelCache):
        __slots__ = ()

        def __init__(self):
            super().__init__()
            made.append(weakref.ref(self))

    monkeypatch.setattr(V, "KernelCache", Tracked)
    V.set_kernel_backend("numba")
    for solver_type, base_kw in (("vlm", {"h": 2.0}), ("linear", {}), ("nonlinear", {})):
        st = vt.SolverSettings(solver_type=solver_type, n_chord=4 if solver_type == "vlm" else None)
        conds = [vt.FlightCondition(V_inf=30.0, alpha=np.radians(a), **base_kw) for a in (2.0, 5.0)]
        ac = vt.Aircraft(surfaces=[_surface(dihedral=3.0)])
        solver, lattice, refs, rp = _setup(ac, st, conds[0])
        _batch(solver, lattice, conds, st, refs, rp, 0)
        assert lattice.kernel_cache is None
    # The ground solve and the ground loads; nothing for the lifting line.
    assert len(made) == 2
    gc.collect()
    assert all(ref() is None for ref in made), "a batch keeps its kernel cache alive"


def test_static_derivatives_agree_with_single_solves():
    """The static derivatives (one batch) agree with central differences of single solves to round-off."""
    V.set_kernel_backend("numba")
    wing = _surface(dihedral=4.0)
    st = vt.SolverSettings(solver_type="vlm", n_chord=4)
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = vt.static_derivatives(wing, cond, st, axes="body")
    ac = vt.Aircraft(surfaces=[_surface(dihedral=4.0)])
    da, db = np.radians(0.5), np.radians(1.0)
    conds = [vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0) + da), vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0) - da),
             vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0), beta=db),
             vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0), beta=-db)]
    solver, lattice, refs, rp = _setup(ac, st, cond)
    s = _singles(solver, lattice, conds, st, refs, rp, 0)
    CL_a = (s[0].totals.CL - s[1].totals.CL) / (2 * da)
    Cl_b = (s[2].totals.Cl - s[3].totals.Cl) / (2 * db)
    Cn_b = (s[2].totals.Cn - s[3].totals.Cn) / (2 * db)
    # The differences divide round-off of size 1e-15 by the steps (about 1e-2 rad).
    assert out.derivatives["CL_alpha"] == pytest.approx(CL_a, rel=1e-10)
    assert out.derivatives["Cl_beta"] == pytest.approx(Cl_b, rel=1e-10)
    assert out.derivatives["Cn_beta"] == pytest.approx(Cn_b, rel=1e-9, abs=1e-12)


# ---------------------------------------------------------------------------
# solve_vlm_batch: one group per unknown map, one factorisation per matrix
# ---------------------------------------------------------------------------


def _vlm_inputs(kw_list, base_kw=None, aircraft=None):
    """Return a lattice, conditions, grounds, wake directions and the moment reference point."""
    ac = aircraft if aircraft is not None else _wing_and_tail()
    ac.compute_reference_values()
    rp = ac.moment_reference()
    st = vt.SolverSettings(solver_type="vlm", n_chord=4)
    conds = [vt.FlightCondition(**{"V_inf": 30.0, "alpha": np.radians(4.0), **(base_kw or {}), **kw}) for kw in kw_list]
    lattice = make_solver("vlm").build(ac, st, conds[0], None, rp)
    grounds = [ground_plane_from_condition(lattice, c, rp) if c.h is not None else None for c in conds]
    wds = np.array([wake_direction(c, g, "freestream") for c, g in zip(conds, grounds)])
    return lattice, conds, grounds, wds, rp


def _count_solves(monkeypatch) -> tuple[list, list]:
    """Count the assemblies and the calls of the dense solver of solve_vlm_batch."""
    assembled, solved = [], []
    real_assemble, real_solve = core.assemble_vlm, np.linalg.solve

    def assemble(*args, **kwargs):
        assembled.append(1)
        return real_assemble(*args, **kwargs)

    def solve(a, b):
        solved.append(np.shape(a))
        return real_solve(a, b)

    monkeypatch.setattr(core, "assemble_vlm", assemble)
    monkeypatch.setattr(np.linalg, "solve", solve)
    return assembled, solved


MIXED_OWN_MATRIX = {
    # Alternating maps (symmetric, full, symmetric, full, ...), each case with its own wake direction.
    "free air": (None, [{}, {"beta": np.radians(2.0)}, {"alpha": np.radians(6.0)}, {"beta": np.radians(-3.0)},
                        {"alpha": np.radians(1.0)}]),
    "ground": ({"h": 1.5}, [{}, {"phi": np.radians(2.0)}, {"alpha": np.radians(6.0)}, {"phi": np.radians(-1.0)}]),
}


@pytest.mark.parametrize("case", list(MIXED_OWN_MATRIX))
def test_solve_vlm_batch_groups_mixed_unknown_maps(case, monkeypatch):
    """A batch of two unknown maps is solved as one stack per map; each case keeps the bits of solve_vlm.

    Regression: the batch returned None for mixed maps, and the caller
    solved every case alone.

    In ground effect the batch caches the real fixed part of the matrix (one
    per unknown map), so its cases agree with the single solves to round-off,
    not bit for bit (see ``tests/test_ground_fixed_cache.py``).
    """
    base_kw, kw_list = MIXED_OWN_MATRIX[case]
    lattice, conds, grounds, wds, rp = _vlm_inputs(kw_list, base_kw)
    singles = [core.solve_vlm(lattice, c, g, True, wd, rp) for c, g, wd in zip(conds, grounds, wds)]
    assembled, solved = _count_solves(monkeypatch)
    batch = core.solve_vlm_batch(lattice, conds, grounds, True, wds, rp)
    monkeypatch.undo()
    assert batch is not None
    assert len(assembled) == len(conds)
    assert [s[0] for s in solved] == [len(conds[0::2]), len(conds[1::2])]   # one stack per map, in map order
    for (g_b, info_b), (g_1, info_1) in zip(batch, singles):
        if case == "ground":
            _check(g_b, g_1, _scale(g_1), RTOL, "gamma")
        else:
            assert np.array_equal(g_b, g_1)
        assert info_b.symmetric == info_1.symmetric


RATE_CASES = [{}, {"p": 0.3}, {"p": -0.3}, {"q": 0.4}, {"q": -0.4}, {"r": 0.2}, {"r": -0.2}]


@pytest.mark.parametrize("report_condition", [False, True])
def test_solve_vlm_batch_shares_one_factorisation_per_matrix(report_condition, monkeypatch):
    """The rate cases have two matrices (two maps): two assemblies and two factorisations, not seven.

    The cases that share a matrix agree with solve_vlm to round-off (one
    factorisation for several right-hand sides).
    """
    lattice, conds, grounds, wds, rp = _vlm_inputs(RATE_CASES)
    singles = [core.solve_vlm(lattice, c, g, True, wd, rp, report_condition=report_condition)
               for c, g, wd in zip(conds, grounds, wds)]
    assembled, solved = _count_solves(monkeypatch)
    batch = core.solve_vlm_batch(lattice, conds, grounds, True, wds, rp, report_condition=report_condition)
    monkeypatch.undo()
    assert batch is not None
    assert len(assembled) == 2
    if not report_condition:
        assert len(solved) == 2
    for (g_b, info_b), (g_1, info_1) in zip(batch, singles):
        _check(g_b, g_1, _scale(g_1), RTOL, "gamma")
        assert info_b.symmetric == info_1.symmetric
        if report_condition:
            assert info_b.condition_number == pytest.approx(info_1.condition_number, rel=1e-12)


def test_vlm_mixed_batch_does_not_fall_back_to_single_solves(monkeypatch):
    """solve_batch of the vortex lattice with mixed maps solves the circulation as one batch."""
    fallback = []
    real = LatticeSolver.solve_circulation_batch

    def spy(self, *args, **kwargs):
        fallback.append(1)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(LatticeSolver, "solve_circulation_batch", spy)
    items = STATIC_STEPS
    ac = _wing_and_tail()
    st = vt.SolverSettings(solver_type="vlm", n_chord=4)
    conds = [vt.FlightCondition(V_inf=30.0, **kw) for kw in items]
    solver, lattice, refs, rp = _setup(ac, st, conds[0])
    res = _batch(solver, lattice, conds, st, refs, rp, ac.main_surface_index())
    assert fallback == []
    assert [r.symmetry_used for r in res] == [True, True, True, False, False]


def test_rate_derivatives_agree_with_single_solves():
    """The rate derivatives (one batch, two shared factorisations) agree with single solves to round-off."""
    V.set_kernel_backend("numba")
    wing = _surface(dihedral=4.0)
    st = vt.SolverSettings(solver_type="vlm", n_chord=4)
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = vt.rate_derivatives(wing, cond, st, axes="body", step=0.01)
    ac = vt.Aircraft(surfaces=[_surface(dihedral=4.0)])
    solver, lattice, refs, rp = _setup(ac, st, cond)
    b, c, V_inf = refs[1], refs[2], 30.0
    dp = 0.01 * 2.0 * V_inf / b
    dq = 0.01 * 2.0 * V_inf / c
    conds = [vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0), p=dp), vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0), p=-dp),
             vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0), q=dq), vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0), q=-dq)]
    s = _singles(solver, lattice, conds, st, refs, rp, 0)
    Cl_p = (s[0].totals.Cl - s[1].totals.Cl) / 0.02
    CL_q = (s[2].totals.CL - s[3].totals.CL) / 0.02
    assert out.derivatives["Cl_p"] == pytest.approx(Cl_p, rel=1e-10)
    assert out.derivatives["CL_q"] == pytest.approx(CL_q, rel=1e-10)
