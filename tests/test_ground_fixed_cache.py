# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Parity and cache tests of the real fixed part of the ground-effect kernels.

In ground effect the source set holds the real horseshoes and their ground
images. The real bound vortices and chordwise legs do not depend on the ground
plane, the angle of attack or the height, so a batch of ground cases computes
them once and keeps them in the kernel cache. The image part and the wake legs
are computed for each case.

The checks compare the cached path with the uncached path (the cache limit set
to 0 bytes), which is the path of the base version. The differences come only
from the order of the sums (real fixed part, then image part and wake parts):
they must stay at round-off. The tolerance is 1e-12 relative to the scale of
each quantity (the measured differences are about 1e-16).
"""

from __future__ import annotations

import collections
import dataclasses
import importlib.util
import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero import vortex as V
from ventorum.aero.system import GroundPlane, ground_plane_from_condition, wake_direction
from ventorum.bodies import SlenderBody
from ventorum.solvers.factory import make_solver

HAVE_CYTHON = importlib.util.find_spec("ventorum.aero.vortex_cython") is not None
HAVE_TORCH = importlib.util.find_spec("torch") is not None
BACKENDS = ["numba"] + (["cython"] if HAVE_CYTHON else []) + (["torch"] if HAVE_TORCH else [])
RTOL = 1e-12
TOTALS = ("CL", "CDi", "CDp", "CD_total", "e", "Cl", "Cm", "Cn", "CY")
STRIP_ARRAYS = ("Cl", "Cd_i", "alpha_i", "local_lift", "Cm_section")


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    """Solve on the CPU and restore the forced kernel backend after each test."""
    monkeypatch.setattr(gpu, "_device", "cpu")
    monkeypatch.setenv("VENTORUM_TORCH_DEVICE", "cpu")
    old = V._kernel_backend
    yield
    V._kernel_backend = old


def _wing(n_panels: int = 12, controls=None) -> vt.LiftingSurface:
    """A tapered, twisted wing (a control surface makes chordwise leg nodes)."""
    kwargs = {} if controls is None else {"controls": controls}
    return vt.LiftingSurface(
        name="wing", semi_span=3.0, n_panels=n_panels, dihedral=np.radians(3.0),
        sections=[vt.WingSection(y_frac=0.0, chord=1.2),
                  vt.WingSection(y_frac=1.0, chord=0.6, twist=np.radians(-2.0))],
        **kwargs,
    )


def _tail() -> vt.LiftingSurface:
    return vt.LiftingSurface(name="tail", semi_span=1.0, position=np.array([3.0, 0.0, 0.3]),
                             sections=[vt.WingSection(y_frac=0.0, chord=0.5),
                                       vt.WingSection(y_frac=1.0, chord=0.3)])


def _body() -> SlenderBody:
    return SlenderBody(x=[-2.0, 0.0, 4.0], width=[0.0, 0.5, 0.0], height=[0.0, 0.5, 0.0], name="Hull")


def _flap() -> vt.ControlSurface:
    return vt.ControlSurface(name="flap", eta_start=0.0, eta_end=0.6, hinge_x_c=0.7,
                             deflection=np.radians(10.0), symmetric=True)


def _aircraft(surfaces, bodies=()) -> vt.Aircraft:
    ac = vt.Aircraft(name="ground_cases", surfaces=surfaces, bodies=list(bodies))
    ac.compute_reference_values()
    return ac


def _scale(x) -> float:
    if x is None:
        return 0.0
    return max(float(np.max(np.abs(np.asarray(x, dtype=float)), initial=0.0)), np.finfo(float).tiny)


def _check(a, b, label: str, rtol: float = RTOL, scale: float | None = None) -> None:
    """Check two numbers or arrays: |a - b| <= rtol * scale, with equal NaN patterns."""
    if a is None or b is None:
        assert a is None and b is None, label
        return
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape, label
    assert np.array_equal(np.isnan(a), np.isnan(b)), label
    ok = ~np.isnan(b)
    diff = float(np.max(np.abs(a[ok] - b[ok]), initial=0.0))
    ref = _scale(b[ok]) if scale is None else scale
    assert diff <= rtol * ref, f"{label}: largest difference {diff:.3e} > {rtol:.0e} * {ref:.3e}"


def _check_results(cached, plain, rtol: float = RTOL) -> None:
    """Check two lists of solver results case by case."""
    assert len(cached) == len(plain)
    for k, (r, s) in enumerate(zip(cached, plain)):
        # A coefficient that is zero by symmetry carries round-off of the size
        # of the other coefficients: compare totals with the largest scale.
        coeff_scale = max(_scale(getattr(s.totals, name)) for name in TOTALS)
        for name in TOTALS:
            _check(getattr(r.totals, name), getattr(s.totals, name), f"case {k} {name}",
                   rtol, scale=max(_scale(getattr(s.totals, name)), coeff_scale))
        _check(r.details["gamma"], s.details["gamma"], f"case {k} gamma", rtol)
        assert len(r.spanwise) == len(s.spanwise)
        for sw_r, sw_s in zip(r.spanwise, s.spanwise):
            for name in STRIP_ARRAYS:
                b = getattr(sw_s, name)
                _check(getattr(sw_r, name), b, f"case {k} {sw_s.surface_name}.{name}", rtol)


def _inputs(ac: vt.Aircraft, items, base_kw, n_chord: int = 3):
    """Build a lattice and the conditions, ground planes and wake directions of the items."""
    settings = vt.SolverSettings(solver_type="vlm", n_chord=n_chord)
    conds = [vt.FlightCondition(**{"V_inf": 30.0, "alpha": np.radians(4.0), **(base_kw or {}), **kw})
             for kw in items]
    rp = ac.moment_reference()
    lattice = make_solver("vlm").build(ac, settings, conds[0], None, rp)
    planes = [ground_plane_from_condition(lattice, c, rp) if c.h is not None else None for c in conds]
    return lattice, conds, planes, settings, rp


def _solve_on(lattice, conds, planes, settings, ac, rp, cached: bool):
    """Solve one batch of cases on *lattice*; *cached* False sets the kernel cache limit to 0 bytes."""
    solver = make_solver("vlm")
    args = (lattice, conds, settings, ac.S_ref, ac.b_ref, ac.c_ref)
    kwargs = {"ref_point": rp, "main_surface": ac.main_surface_index(), "continuation": False,
              "grounds": planes}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if cached:
            return solver.solve_batch(*args, **kwargs)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(V, "_CACHE_LIMIT_BYTES", 0)
            return solver.solve_batch(*args, **kwargs)


def _solve(ac, items, base_kw, cached: bool, planes_of=None, n_chord: int = 3):
    lattice, conds, planes, settings, rp = _inputs(ac, items, base_kw, n_chord)
    if planes_of is not None:
        planes = planes_of(planes)
    return _solve_on(lattice, conds, planes, settings, ac, rp, cached)


CASES = {
    # A height sweep at one attitude (the ground plane moves).
    "heights": (None, [{}, {"h": 1.0}, {"h": 2.0}, {"h": 4.0}]),
    # An angle sweep at one height (the ground plane turns).
    "alphas": ({"h": 1.5}, [{"alpha": np.radians(a)} for a in (0.0, 4.0, 8.0)]),
    # Sideslip: the unknown map is full (no symmetry).
    "sideslip": ({"h": 1.5}, [{"beta": np.radians(b)} for b in (1.0, 3.0, -2.0)]),
}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("case", list(CASES))
def test_ground_batch_matches_the_uncached_path(backend, case):
    """A ground batch agrees with the uncached path to round-off (one wing)."""
    V.set_kernel_backend(backend)
    base_kw, items = CASES[case]
    ac = _aircraft([_wing()])
    _check_results(_solve(ac, items, base_kw, True), _solve(ac, items, base_kw, False))


@pytest.mark.parametrize("backend", BACKENDS)
def test_ground_batch_matches_the_uncached_path_with_flap_tail_and_body(backend):
    """A flapped wing with a tail and a slender body in ground effect agrees to round-off."""
    V.set_kernel_backend(backend)
    ac = _aircraft([_wing(controls=[_flap()]), _tail()], bodies=[_body()])
    items = [{}, {"alpha": np.radians(6.0)}, {"beta": np.radians(2.0)}, {"h": 2.0}]
    _check_results(_solve(ac, items, {"h": 1.5}, True), _solve(ac, items, {"h": 1.5}, False))


@pytest.mark.parametrize("backend", BACKENDS)
def test_ground_sweep_matches_the_uncached_path(backend):
    """A ground sweep (heights x alphas) agrees with the uncached path to round-off."""
    V.set_kernel_backend(backend)
    wing = _wing()

    def run():
        sweep = vt.GroundEffectSweep(wing, solver="vlm", settings=vt.SolverSettings(n_chord=3), n_jobs=1)
        return sweep.run_sweep([0.5, 1.25, 2.5], [0.0, 4.0, 8.0], compute_strike_limit=False)

    cached = run()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(V, "_CACHE_LIMIT_BYTES", 0)
        plain = run()
    # A coefficient that is zero by symmetry (Cl, Cn at zero bank) carries
    # round-off of the size of the other coefficients: use that scale.
    coeff = max(max(_scale(getattr(plain, name)) for name in ("CL", "CDi", "Cm", "CY")), np.finfo(float).tiny)
    for name in ("CL", "CDi", "CD", "Cl", "Cm", "Cn", "CY"):
        _check(getattr(cached, name), getattr(plain, name), name,
               scale=max(_scale(getattr(plain, name)), coeff))
    assert all(r is not None for r in cached.results)
    assert all(r is not None for r in plain.results)


def test_ground_sweep_one_case_chunk_agrees_with_a_larger_chunk(monkeypatch):
    """A one-case ground chunk (no shared fixed-part cache) agrees with a larger chunk to round-off.

    The sweep groups its cases into chunks bounded by the free memory. A
    chunk of one case opens no shared kernel cache: its matrix adds the real
    fixed part, the wake and the image part in the order of the full
    influence kernel. A larger chunk shares the real fixed part and adds the
    parts in another order. The grid totals and the per-case results must
    stay at round-off.
    """
    from ventorum.ground_effect import sweep as ge_sweep

    V.set_kernel_backend("numba")
    wing = _wing()

    def run():
        sweep = vt.GroundEffectSweep(wing, solver="vlm", settings=vt.SolverSettings(n_chord=3), n_jobs=1)
        return sweep.run_sweep([0.5, 1.25, 2.5], [0.0, 4.0, 8.0], compute_strike_limit=False)

    larger = run()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ge_sweep, "_chunk_cap_bytes", lambda: 1)
        one_case = run()
    coeff = max(max(_scale(getattr(larger, name)) for name in ("CL", "CDi", "Cm", "CY")),
                np.finfo(float).tiny)
    for name in ("CL", "CDi", "CD", "Cl", "Cm", "Cn", "CY", "L_over_D", "e", "h_min", "h_ref_grid"):
        _check(getattr(one_case, name), getattr(larger, name), name,
               scale=max(_scale(getattr(larger, name)), coeff))
    _check_results([r.solver_result for r in one_case.results], [r.solver_result for r in larger.results])


@pytest.mark.slow
def test_height_derivatives_match_the_uncached_path():
    """The 24 height derivatives agree with the uncached path to round-off."""
    V.set_kernel_backend("numba")
    ac = _aircraft([_wing(), _tail()])
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0), h=1.5)
    settings = vt.SolverSettings(solver_type="vlm", n_chord=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cached = vt.height_derivatives(ac, cond, settings)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(V, "_CACHE_LIMIT_BYTES", 0)
            plain = vt.height_derivatives(ac, cond, settings)
    assert cached.derivatives.keys() == plain.derivatives.keys()
    # A derivative that is zero by symmetry (for example CL_phi at zero bank)
    # carries round-off of the size of the other derivatives of its coefficient.
    all_scale = max([_scale(v) for v in plain.derivatives.values()] + [np.finfo(float).tiny])
    for name, value in plain.derivatives.items():
        coeff = name.split("_")[0]
        same = max([_scale(v) for k, v in plain.derivatives.items() if k.split("_")[0] == coeff] + [all_scale])
        _check(cached.derivatives[name], value, name, scale=max(_scale(value), same))
    _check(cached.matrix, plain.matrix, "matrix")
    for name in ("x_alpha_m", "x_h_m", "margin"):
        _check(cached.irodov[name], plain.irodov[name], name)
    assert cached.irodov["verdict"] == plain.irodov["verdict"]


def _kernel_calls(monkeypatch) -> collections.Counter:
    """Count the compiled kernel calls by (kernel name, part selector)."""
    calls: collections.Counter = collections.Counter()
    real = V._kernel_call

    def spy(name, backend, args, parts, kin):
        calls[(name, int(parts))] += 1
        return real(name, backend, args, parts, kin)

    monkeypatch.setattr(V, "_kernel_call", spy)
    return calls


def test_ground_sweep_builds_the_real_fixed_part_once(monkeypatch):
    """The real fixed matrix and the real fixed load tensor are computed once for a ground sweep."""
    V.set_kernel_backend("numba")
    calls = _kernel_calls(monkeypatch)
    wing = _wing()
    sweep = vt.GroundEffectSweep(wing, solver="vlm", settings=vt.SolverSettings(n_chord=3), n_jobs=1)
    n_cases = 3 * 3
    sweep.run_sweep([0.5, 1.25, 2.5], [0.0, 4.0, 8.0], compute_strike_limit=False)
    # The real fixed part of the matrix (one unknown map: the symmetric case)
    # and of the load velocity tensor: one call each, not one per case.
    assert calls[("normal_influence_kernel", 1)] == 1
    assert calls[("velocity_tensor_kernel", 1)] == 1
    # The image part is computed for each case (no cache for it).
    assert calls[("normal_influence_kernel", 0)] >= n_cases


ITEMS = [{}, {"alpha": np.radians(6.0)}, {"alpha": np.radians(2.0)}]


def test_halves_of_a_ground_source_set():
    """The split gives the real sources and their images, and refuses a set it cannot split."""
    from ventorum.aero.system import build_sources
    from ventorum.solvers.core import _unknown_map

    ac = _aircraft([_wing()])
    lattice, conds, planes, _, rp = _inputs(ac, ITEMS, {"h": 1.5})
    umap = _unknown_map(lattice, conds[0], planes[0], True)
    src = build_sources(lattice, wake_direction(conds[0], planes[0], "freestream"), umap, planes[0])
    halves = V._halves(src)
    assert halves is not None
    real, image = halves
    half = src.n // 2
    assert real.n == image.n == half
    np.testing.assert_array_equal(real.a, src.a[:half])
    np.testing.assert_array_equal(image.b_te, src.b_te[half:])
    np.testing.assert_array_equal(image.column, src.column[half:])
    assert np.all(real.sign == 1.0) and np.all(image.sign == -1.0)
    # An odd number of sources is not split (the uncached path stays).
    odd = dataclasses.replace(src, a=src.a[:-1], b=src.b[:-1], a_te=src.a_te[:-1], b_te=src.b_te[:-1],
                              wake_dir=src.wake_dir[:-1], rc=src.rc[:-1], sign=src.sign[:-1],
                              column=src.column[:-1], group=src.group[:-1], a_kink=None, b_kink=None,
                              leg_next=None)
    assert V._halves(odd) is None
    # A leg chain that crosses from the first half into the second is not split.
    n = 4
    crossing = V.HorseshoeSet(
        a=np.zeros((n, 3)), b=np.ones((n, 3)), a_te=np.zeros((n, 3)), b_te=np.ones((n, 3)),
        wake_dir=np.tile([1.0, 0.0, 0.0], (n, 1)), rc=np.full(n, 0.1), sign=np.ones(n),
        column=np.arange(n), a_kink=np.zeros((n, 3)), b_kink=np.ones((n, 3)),
        leg_next=np.array([False, True, False, False]))
    assert V._halves(crossing) is None
    crossing.leg_next = np.zeros(n, dtype=bool)
    assert V._halves(crossing) is not None


def _edited_normals(lattice) -> np.ndarray:
    """Tilt the boundary-condition normals (a different system matrix and right-hand side)."""
    normal = np.array(lattice.normal_bc)
    normal[:, 0] += 0.05
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    lattice.normal_bc = normal
    return normal


def test_ground_batch_follows_an_in_place_edit_of_the_lattice():
    """An in-place edit of the lattice between two batches reaches the second batch."""
    V.set_kernel_backend("numba")
    ac = _aircraft([_wing()])
    first = _solve(ac, ITEMS, {"h": 1.5}, True)
    lattice, conds, planes, settings, rp = _inputs(ac, ITEMS, {"h": 1.5})
    _edited_normals(lattice)
    second = _solve_on(lattice, conds, planes, settings, ac, rp, True)
    reference, rconds, rplanes, rsettings, rrp = _inputs(ac, ITEMS, {"h": 1.5})
    _edited_normals(reference)
    expected = _solve_on(reference, rconds, rplanes, rsettings, ac, rrp, False)
    assert second[0].totals.CL != first[0].totals.CL
    _check_results(second, expected)


def test_ground_batch_follows_a_replaced_lattice():
    """A lattice made with dataclasses.replace reaches the next batch."""
    V.set_kernel_backend("numba")
    ac = _aircraft([_wing()])
    lattice, conds, planes, settings, rp = _inputs(ac, ITEMS, {"h": 1.5})
    first = _solve_on(lattice, conds, planes, settings, ac, rp, True)
    normal = np.array(lattice.normal_bc)
    normal[:, 0] += 0.05
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    second = _solve_on(dataclasses.replace(lattice, normal_bc=normal), conds, planes, settings, ac, rp, True)
    reference = dataclasses.replace(lattice)
    _edited_normals(reference)
    expected = _solve_on(reference, conds, planes, settings, ac, rp, False)
    assert second[0].totals.CL != first[0].totals.CL
    _check_results(second, expected)


def test_ground_batch_follows_a_new_ground_plane():
    """A new ground plane object with other values changes the image part, not the real fixed part."""
    V.set_kernel_backend("numba")
    ac = _aircraft([_wing()])

    def moved(planes):
        return [GroundPlane(normal=p.normal, offset=p.offset - 0.2) for p in planes]

    first = _solve(ac, ITEMS, {"h": 1.5}, True)
    second = _solve(ac, ITEMS, {"h": 1.5}, True, planes_of=moved)
    expected = _solve(ac, ITEMS, {"h": 1.5}, False, planes_of=moved)
    assert second[0].totals.CL != first[0].totals.CL
    _check_results(second, expected)
