"""The nonlinear lifting line keeps the host arrays bounded, block by block.

The velocity tensor of a lifting-line case has shape (n, n, 3). The blockwise
solve evaluates a block of target rows at a time and keeps only the Jacobian
and its LU copy as number-by-number arrays. Every result field must stay
bit-identical to the full-tensor path.
"""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import ventorum as vt
from ventorum.aero.system import freestream_direction, ground_plane_from_condition
from ventorum.core.errors import InputError
from ventorum.solvers import core
from ventorum.solvers.factory import make_solver
from ventorum.utils.validation import validate_solver_settings

FOLD_DEG = np.array([-30., -20., -14., -10., -6., -2., 2., 6., 10., 12., 13., 14., 16., 18., 20., 22., 25., 30.])
FOLD_CL = np.array([-1.0, -0.9, -0.7, -0.5, -0.3, -0.05, 0.25, 0.6, 1.0, 1.2, 1.25, 0.6, 0.55, 0.55, 0.6, 0.7, 0.9, 1.1])


def _linear_airfoil():
    return vt.LinearAirfoil(a0=2.0 * np.pi, alpha_L0=0.0)


def _wing(n_panels: int, airfoil=None, twist: float = 0.0, sweep_deg: float = 0.0):
    af = _linear_airfoil() if airfoil is None else airfoil
    return vt.LiftingSurface(
        name="Wing",
        semi_span=4.0,
        sweep_le=np.radians(sweep_deg),
        sections=[vt.WingSection(0.0, 1.5, airfoil=af), vt.WingSection(1.0, 0.8, twist=twist, airfoil=af)],
        n_panels=n_panels,
    )


def _stall_polar():
    a_deg = np.linspace(-12.0, 30.0, 85)
    a_rad = np.radians(a_deg)
    a_s = np.radians(12.0)
    slope = 2.0 * np.pi
    cl = np.where(a_rad <= a_s, slope * a_rad, slope * a_s - 1.5 * (a_rad - a_s))
    cd = np.where(a_rad <= a_s, 0.01 + 0.005 * a_rad**2, 0.01 + 0.005 * a_s**2 + 0.4 * (a_rad - a_s))
    return vt.TabulatedAirfoil(name="StallPolar12", alpha=a_rad, Cl_data=cl, Cd_data=cd, Re=1e6)


def _fold_airfoil():
    return vt.TabulatedAirfoil(name="fold", alpha=np.radians(FOLD_DEG), Cl_data=FOLD_CL,
                               Cd_data=0.01 + 0.02 * FOLD_CL**2)


def _assert_same(a, b, path: str = "root", seen: set | None = None) -> None:
    """Assert that *a* and *b* have the same fields and the same bits."""
    if seen is None:
        seen = set()
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        assert isinstance(a, np.ndarray) and isinstance(b, np.ndarray), path
        assert a.dtype == b.dtype and a.shape == b.shape, path
        assert np.array_equal(a, b, equal_nan=True), path
        return
    if isinstance(a, (float, np.floating)) or isinstance(b, (float, np.floating)):
        assert isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)), path
        assert (a == b) or (np.isnan(a) and np.isnan(b)), path
        return
    if a is None or b is None or isinstance(a, (bool, int, str, np.integer, np.bool_)) or isinstance(
            b, (bool, int, str, np.integer, np.bool_)):
        assert type(a) is type(b) and a == b, path
        return
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), path
        for key in a:
            if key in ("lattice", "loads", "ground"):
                continue
            _assert_same(a[key], b[key], f"{path}[{key!r}]", seen)
        return
    if isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b), path
        for j, (x, y) in enumerate(zip(a, b)):
            _assert_same(x, y, f"{path}[{j}]", seen)
        return
    if dataclasses.is_dataclass(a):
        assert type(a) is type(b), path
        key = (id(a), id(b))
        if key in seen:
            return
        seen.add(key)
        for field in dataclasses.fields(a):
            if field.name in ("execution_time", "lattice", "loads", "ground"):
                continue
            _assert_same(getattr(a, field.name), getattr(b, field.name), f"{path}.{field.name}", seen)
        return
    if hasattr(a, "__dict__"):
        assert type(a) is type(b), path
        _assert_same(vars(a), vars(b), path, seen)
        return
    raise AssertionError(f"Unsupported comparison at {path}: {type(a).__name__}")


@pytest.mark.parametrize("case", ["plain", "swept", "ground", "beta", "rates", "stall"])
def test_blockwise_nonlinear_solve_matches_full_tensor_bits(case, monkeypatch):
    """The blockwise solve gives the same bits as the explicit full-tensor solve.

    A block size smaller than the unknown count makes the solve use several
    blocks, so a wrong block boundary or a wrong diagonal column fails here.
    """
    p = 20
    monkeypatch.setattr(core, "_LLT_BLOCK_ROWS", 3)
    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=p, use_symmetry=True, max_iterations=60,
                                 nonlinear_low_memory=True)
    airfoil = _stall_polar() if case == "stall" else None
    wing = _wing(p, airfoil=airfoil, twist=-0.04, sweep_deg=12.0 if case == "swept" else 0.0)
    alpha = np.radians(17.0) if case == "stall" else np.radians(2.5)
    beta = 0.12 if case == "beta" else 0.0
    rates = dict(p=0.05, q=-0.02, r=0.03) if case == "rates" else {}
    h = 1.5 if case == "ground" else None
    condition = vt.FlightCondition(V_inf=40.0, alpha=alpha, beta=beta, h=h, **rates)
    use_sym = case not in ("beta", "rates")
    ac = vt.Aircraft(surfaces=[wing])
    ac.compute_reference_values()
    solver = make_solver("nonlinear")
    rp = ac.moment_reference()
    lattice = solver.build(ac, settings, condition, None, rp)
    ground = ground_plane_from_condition(lattice, condition, rp) if h is not None else None
    umap = core._unknown_map(lattice, condition, ground, use_sym)
    wd = freestream_direction(condition.alpha, condition.beta)
    Vt = core.llt_velocity_tensors(lattice, umap, wd[None, :], [ground])[0]
    ref = core.solve_llt_nonlinear(lattice, condition, ground, use_symmetry=use_sym, Vt=Vt)
    out = core.solve_llt_nonlinear(lattice, condition, ground, use_symmetry=use_sym, low_memory=True)
    for x, y in zip(ref[:2], out[:2]):
        np.testing.assert_array_equal(x, y)
    info_ref, info_out = ref[2], out[2]
    assert info_ref.converged == info_out.converged
    assert info_ref.iterations == info_out.iterations
    assert info_ref.symmetric == info_out.symmetric
    assert info_ref.residual_history == info_out.residual_history
    np.testing.assert_array_equal(info_ref.v_control, info_out.v_control)


@pytest.mark.parametrize("block", [1, 3, 17])
def test_small_block_size_keeps_every_field_bit_identical(monkeypatch, block):
    """A small block size changes the block boundaries only, not the output."""
    p = 20
    wing = _wing(p, airfoil=_stall_polar(), twist=-0.04, sweep_deg=8.0)
    condition = vt.FlightCondition(V_inf=40.0, alpha=np.radians(17.0), beta=0.05)
    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=p, use_symmetry=False, max_iterations=60,
                                 nonlinear_low_memory=True)
    ac = vt.Aircraft(surfaces=[wing])
    ac.compute_reference_values()
    solver = make_solver("nonlinear")
    rp = ac.moment_reference()
    lattice = solver.build(ac, settings, condition, None, rp)
    umap = core._unknown_map(lattice, condition, None, False)
    wd = freestream_direction(condition.alpha, condition.beta)
    Vt = core.llt_velocity_tensors(lattice, umap, wd[None, :], [None])[0]
    ref = core.solve_llt_nonlinear(lattice, condition, None, use_symmetry=False, Vt=Vt)
    monkeypatch.setattr(core, "_LLT_BLOCK_ROWS", block)
    out = core.solve_llt_nonlinear(lattice, condition, None, use_symmetry=False, low_memory=True)
    for x, y in zip(ref[:2], out[:2]):
        np.testing.assert_array_equal(x, y)
    assert ref[2].converged == out[2].converged
    assert ref[2].iterations == out[2].iterations
    assert ref[2].residual_history == out[2].residual_history
    np.testing.assert_array_equal(ref[2].v_control, out[2].v_control)


def test_nonlinear_solve_does_not_build_the_full_velocity_tensor(monkeypatch):
    """The blockwise solve does not call the full-tensor builder."""
    import ventorum.solvers.nonlinear as nonlinear

    wing = _wing(20, airfoil=_stall_polar(), twist=-0.03)
    condition = vt.FlightCondition(V_inf=35.0, alpha=np.radians(10.0))
    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=20, max_iterations=40,
                                 nonlinear_low_memory=True)
    ac = vt.Aircraft(surfaces=[wing])
    ac.compute_reference_values()
    solver = make_solver("nonlinear")
    rp = ac.moment_reference()
    lattice = solver.build(ac, settings, condition, None, rp)
    assert hasattr(core, "_LLT_BLOCK_ROWS") and int(core._LLT_BLOCK_ROWS) > 0

    def forbidden(*args, **kwargs):
        raise AssertionError("llt_velocity_tensors must not be called")

    monkeypatch.setattr(core, "llt_velocity_tensors", forbidden)
    if hasattr(nonlinear, "llt_velocity_tensors"):
        monkeypatch.setattr(nonlinear, "llt_velocity_tensors", forbidden)
    g, alpha, info = solver.solve_circulation(lattice, condition, settings, None, None)
    assert g.shape == (lattice.n_panels,) and alpha.shape == (lattice.n_strips,) and info.converged


def test_default_nonlinear_solve_uses_the_full_velocity_tensor(monkeypatch):
    """The default single solve calls the full-tensor builder and no blockwise one."""
    import ventorum.solvers.nonlinear as nonlinear

    wing = _wing(20, airfoil=_stall_polar(), twist=-0.03)
    condition = vt.FlightCondition(V_inf=35.0, alpha=np.radians(10.0))
    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=20, max_iterations=40)
    assert settings.nonlinear_low_memory is False
    ac = vt.Aircraft(surfaces=[wing])
    ac.compute_reference_values()
    solver = make_solver("nonlinear")
    rp = ac.moment_reference()
    lattice = solver.build(ac, settings, condition, None, rp)
    calls = []
    real = nonlinear.llt_velocity_tensors

    def recording(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError("the blockwise influence must not be built on the default path")

    monkeypatch.setattr(nonlinear, "llt_velocity_tensors", recording)
    monkeypatch.setattr(nonlinear, "_llt_velocity_blocks", forbidden)
    g, alpha, info = solver.solve_circulation(lattice, condition, settings, None, None)
    assert calls == [1]
    assert g.shape == (lattice.n_panels,) and alpha.shape == (lattice.n_strips,) and info.converged


def _forbid_blocks_and_record_tensors(monkeypatch) -> list:
    """Forbid the blockwise influence; record the full-tensor calls of the nonlinear solver."""
    import ventorum.solvers.nonlinear as nonlinear

    calls = []
    real = nonlinear.llt_velocity_tensors

    def recording(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError("the default path must not build the blockwise influence")

    monkeypatch.setattr(nonlinear, "llt_velocity_tensors", recording)
    for module in (core, nonlinear):
        monkeypatch.setattr(module, "_llt_velocity_blocks", forbidden)
        monkeypatch.setattr(module, "_linear_llt_from_blocks", forbidden)
    return calls


def test_default_seeded_and_hysteresis_paths_use_the_full_velocity_tensor(monkeypatch):
    """The default seeded start and the seeded hysteresis passes keep the full-tensor path.

    The blockwise path is an explicit opt-in: with the default option the
    linear start (``_linear_start_full``) of the seeded solve and of the
    seeded hysteresis passes must not build the blockwise influence.
    """
    import ventorum.solvers.nonlinear as nonlinear

    fold = vt.Aircraft(surfaces=[vt.LiftingSurface(semi_span=4.0, sections=[
        vt.WingSection(0.0, 1.0, airfoil=_fold_airfoil()),
        vt.WingSection(1.0, 1.0, airfoil=_fold_airfoil())])])
    fold.compute_reference_values()
    solver = make_solver("nonlinear")
    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=12, max_iterations=80, tolerance=1e-8)
    assert settings.nonlinear_low_memory is False
    seeded = settings.clone()
    seeded.asymmetric_seed = 0.1
    starts = []
    real_start = nonlinear.NonlinearLLTSolver._linear_start_full

    def recording_start(self, *args, **kwargs):
        starts.append(1)
        return real_start(self, *args, **kwargs)

    monkeypatch.setattr(nonlinear.NonlinearLLTSolver, "_linear_start_full", recording_start)
    calls = _forbid_blocks_and_record_tensors(monkeypatch)
    alphas = np.radians(np.array([6.0, 10.0, 14.0, 18.0]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        seeded_result = solver.solve(fold, vt.FlightCondition(V_inf=30.0, alpha=np.radians(14.0)), seeded)
        assert starts, "the seeded solve must use the linear start"
        n_seeded = len(calls)
        assert n_seeded > 0
        starts.clear()
        sweep = solver.solve_sweep(fold, vt.FlightCondition(V_inf=30.0), seeded, alphas, hysteresis=True)
    assert starts, "the hysteresis passes must use the linear start"
    assert len(calls) > n_seeded
    assert np.all(np.isfinite(seeded_result.details["gamma"]))
    assert len(sweep) == alphas.size


def test_low_memory_seeded_and_hysteresis_paths_do_not_build_the_full_velocity_tensor(monkeypatch):
    """With the option on, the seeded start and the hysteresis passes stay blockwise.

    The bits are equal on both paths, so only a forbidden full tensor shows a
    seeded path that ignores the option and its memory promise.
    """
    import ventorum.solvers.nonlinear as nonlinear

    fold = vt.Aircraft(surfaces=[vt.LiftingSurface(semi_span=4.0, sections=[
        vt.WingSection(0.0, 1.0, airfoil=_fold_airfoil()),
        vt.WingSection(1.0, 1.0, airfoil=_fold_airfoil())])])
    fold.compute_reference_values()
    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=12, max_iterations=80, tolerance=1e-8,
                                 nonlinear_low_memory=True, asymmetric_seed=0.1)

    def forbidden(*args, **kwargs):
        raise AssertionError("llt_velocity_tensors must not be called")

    for module in (core, nonlinear):
        monkeypatch.setattr(module, "llt_velocity_tensors", forbidden)
    solver = make_solver("nonlinear")
    alphas = np.radians(np.array([6.0, 10.0, 14.0, 18.0]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        seeded = solver.solve(fold, vt.FlightCondition(V_inf=30.0, alpha=np.radians(14.0)), settings)
        sweep = solver.solve_sweep(fold, vt.FlightCondition(V_inf=30.0), settings, alphas, hysteresis=True)
    assert np.all(np.isfinite(seeded.details["gamma"]))
    assert len(sweep) == alphas.size


def test_default_restart_uses_the_full_velocity_tensor(monkeypatch):
    """The default restart from the linear solution uses the full tensor.

    A post-stall case that Newton's method does not settle in a few
    iterations starts again from scaled linear solutions. With the default
    option the restart takes the linear solution from the full tensor
    (:func:`ventorum.solvers.core.linear_llt_from_tensor`), not from blocks.
    """
    import ventorum.solvers.nonlinear as nonlinear

    wing = _wing(20, airfoil=_stall_polar(), twist=-0.03)
    condition = vt.FlightCondition(V_inf=35.0, alpha=np.radians(22.0))
    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=20, max_iterations=3)
    ac = vt.Aircraft(surfaces=[wing])
    ac.compute_reference_values()
    solver = make_solver("nonlinear")
    rp = ac.moment_reference()
    lattice = solver.build(ac, settings, condition, None, rp)
    restarts = []
    real_linear = nonlinear.linear_llt_from_tensor

    def recording_linear(*args, **kwargs):
        restarts.append(1)
        return real_linear(*args, **kwargs)

    monkeypatch.setattr(nonlinear, "linear_llt_from_tensor", recording_linear)
    calls = _forbid_blocks_and_record_tensors(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g, alpha, info = solver.solve_circulation(lattice, condition, settings, None, None)
    assert restarts, "the case must restart from the linear solution"
    assert calls == [1]
    assert g.shape == (lattice.n_panels,) and alpha.shape == (lattice.n_strips,)


def test_single_ground_sideslip_and_rates_paths_match_between_block_sizes(monkeypatch):
    """The single solve paths give the same bits with two block sizes."""
    p = 16
    wing = _wing(p, airfoil=_stall_polar(), twist=-0.02)
    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=p, max_iterations=50,
                                 nonlinear_low_memory=True)
    ac = vt.Aircraft(surfaces=[wing])
    ac.compute_reference_values()
    solver = make_solver("nonlinear")
    conditions = [
        vt.FlightCondition(V_inf=35.0, alpha=np.radians(6.0)),
        vt.FlightCondition(V_inf=35.0, alpha=np.radians(6.0), h=3.0),
        vt.FlightCondition(V_inf=35.0, alpha=np.radians(6.0), beta=0.08),
        vt.FlightCondition(V_inf=35.0, alpha=np.radians(6.0), p=0.02, r=-0.01),
    ]
    for condition in conditions:
        monkeypatch.setattr(core, "_LLT_BLOCK_ROWS", 64)
        default = solver.solve(ac, condition, settings)
        monkeypatch.setattr(core, "_LLT_BLOCK_ROWS", 2)
        small = solver.solve(ac, condition, settings)
        _assert_same(default, small)


def test_sweep_and_batch_match_between_block_sizes(monkeypatch):
    """The sweep and the batch paths give the same bits with two block sizes."""
    p = 16
    wing = _wing(p, airfoil=_stall_polar())
    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=p, max_iterations=60,
                                 nonlinear_low_memory=True)
    ac = vt.Aircraft(surfaces=[wing])
    ac.compute_reference_values()
    solver = make_solver("nonlinear")
    alphas = np.radians(np.array([0.0, 4.0, 8.0, 12.0]))
    cond = vt.FlightCondition(V_inf=30.0)
    rp = ac.moment_reference()
    lattice = solver.build(ac, settings, cond, None, rp)
    conditions = [vt.FlightCondition(V_inf=30.0, alpha=float(a)) for a in alphas]
    monkeypatch.setattr(core, "_LLT_BLOCK_ROWS", 64)
    sweep_ref = solver.solve_sweep(ac, cond, settings, alphas)
    batch_ref = solver.solve_batch(lattice, conditions, settings, ac.S_ref, ac.b_ref, ac.c_ref)
    monkeypatch.setattr(core, "_LLT_BLOCK_ROWS", 2)
    sweep_small = solver.solve_sweep(ac, cond, settings, alphas)
    batch_small = solver.solve_batch(lattice, conditions, settings, ac.S_ref, ac.b_ref, ac.c_ref)
    for a, b, c, d in zip(sweep_ref, sweep_small, batch_ref, batch_small):
        _assert_same(a, b)
        _assert_same(c, d)


def test_seeded_and_hysteresis_paths_match_between_block_sizes(monkeypatch):
    """The seeded and hysteresis passes give the same bits with two block sizes."""
    fold = vt.Aircraft(surfaces=[vt.LiftingSurface(semi_span=4.0, sections=[
        vt.WingSection(0.0, 1.0, airfoil=_fold_airfoil()),
        vt.WingSection(1.0, 1.0, airfoil=_fold_airfoil())])])
    fold.compute_reference_values()
    solver = make_solver("nonlinear")
    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=12, max_iterations=80, tolerance=1e-8,
                                 nonlinear_low_memory=True)
    seeded_settings = settings.clone()
    seeded_settings.asymmetric_seed = 0.1
    alphas = np.radians(np.array([6.0, 10.0, 14.0, 18.0]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        monkeypatch.setattr(core, "_LLT_BLOCK_ROWS", 64)
        seeded_ref = solver.solve(fold, vt.FlightCondition(V_inf=30.0, alpha=np.radians(14.0)), seeded_settings)
        hyst_ref = solver.solve_sweep(fold, vt.FlightCondition(V_inf=30.0), settings, alphas, hysteresis=True)
        monkeypatch.setattr(core, "_LLT_BLOCK_ROWS", 3)
        seeded_small = solver.solve(fold, vt.FlightCondition(V_inf=30.0, alpha=np.radians(14.0)), seeded_settings)
        hyst_small = solver.solve_sweep(fold, vt.FlightCondition(V_inf=30.0), settings, alphas, hysteresis=True)
    _assert_same(seeded_ref, seeded_small)
    _assert_same(hyst_ref, hyst_small)


def test_nonlinear_low_memory_option_is_a_boolean_setting():
    """The option is False by default, clones, and refuses a non-boolean value."""
    settings = vt.SolverSettings()
    assert settings.nonlinear_low_memory is False
    on = vt.SolverSettings(solver_type="nonlinear", nonlinear_low_memory=True)
    assert on.clone().nonlinear_low_memory is True
    validate_solver_settings(settings)
    validate_solver_settings(on)
    for bad in (1, 0, "true", None):
        broken = vt.SolverSettings()
        broken.nonlinear_low_memory = bad
        with pytest.raises(InputError, match="nonlinear_low_memory"):
            validate_solver_settings(broken)


def test_low_memory_option_matches_default_bits_on_every_path():
    """The option on gives the same bits as the default on single, sweep, batch and seeded paths."""
    p = 12
    wing = _wing(p, airfoil=_stall_polar(), twist=-0.02)
    ac = vt.Aircraft(surfaces=[wing])
    ac.compute_reference_values()
    solver = make_solver("nonlinear")
    plain = vt.SolverSettings(solver_type="nonlinear", n_panels=p, max_iterations=50)
    low = plain.clone()
    low.nonlinear_low_memory = True
    condition = vt.FlightCondition(V_inf=35.0, alpha=np.radians(6.0))
    rp = ac.moment_reference()
    lattice = solver.build(ac, plain, condition, None, rp)
    _assert_same(solver.solve(ac, condition, plain), solver.solve(ac, condition, low))
    alphas = np.radians(np.array([0.0, 4.0, 8.0]))
    cond = vt.FlightCondition(V_inf=30.0)
    batch_conditions = [vt.FlightCondition(V_inf=30.0, alpha=float(a)) for a in alphas]
    for a, b in zip(solver.solve_sweep(ac, cond, plain, alphas),
                    solver.solve_sweep(ac, cond, low, alphas)):
        _assert_same(a, b)
    for a, b in zip(solver.solve_batch(lattice, batch_conditions, plain, ac.S_ref, ac.b_ref, ac.c_ref),
                    solver.solve_batch(lattice, batch_conditions, low, ac.S_ref, ac.b_ref, ac.c_ref)):
        _assert_same(a, b)
    fold = vt.Aircraft(surfaces=[vt.LiftingSurface(semi_span=4.0, sections=[
        vt.WingSection(0.0, 1.0, airfoil=_fold_airfoil()),
        vt.WingSection(1.0, 1.0, airfoil=_fold_airfoil())])])
    fold.compute_reference_values()
    fold_alphas = np.radians(np.array([6.0, 10.0, 14.0, 18.0]))
    seeded_plain = vt.SolverSettings(solver_type="nonlinear", n_panels=12, max_iterations=80, tolerance=1e-8)
    seeded_low = seeded_plain.clone()
    seeded_low.nonlinear_low_memory = True
    seeded_plain.asymmetric_seed = 0.1
    seeded_low.asymmetric_seed = 0.1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = solver.solve(fold, vt.FlightCondition(V_inf=30.0, alpha=np.radians(14.0)), seeded_plain)
        b = solver.solve(fold, vt.FlightCondition(V_inf=30.0, alpha=np.radians(14.0)), seeded_low)
        _assert_same(a, b)
        ha = solver.solve_sweep(fold, vt.FlightCondition(V_inf=30.0), seeded_plain, fold_alphas, hysteresis=True)
        hb = solver.solve_sweep(fold, vt.FlightCondition(V_inf=30.0), seeded_low, fold_alphas, hysteresis=True)
    for x, y in zip(ha, hb):
        _assert_same(x, y)


def _body_tail_aircraft(n_wing: int, tail: bool = True):
    """Return the review case: a wing, a tail aft of a hull and the hull (stall polar).

    With *tail* True the hull washes the tail, so a solve in ground effect
    goes through :func:`ventorum.bodies.coupling.ground_circulation` with
    the full velocity tensor.
    """
    from ventorum.bodies import SlenderBody

    polar = _stall_polar()
    surfaces = [vt.LiftingSurface(name="wing", semi_span=5.0, position=np.array([0.0, 0.0, 0.5]), n_panels=n_wing,
                                  sections=[vt.WingSection(y_frac=y, chord=1.0, airfoil=polar) for y in (0, 1)])]
    if tail:
        surfaces.append(vt.LiftingSurface(
            name="tail", semi_span=1.7, position=np.array([4.0, 0.0, 0.9]), n_panels=max(4, n_wing // 3),
            sections=[vt.WingSection(y_frac=y, chord=0.7, airfoil=polar) for y in (0, 1)]))
    body = SlenderBody(name="hull", x=[-2.5, 0.0, 3.0, 5.8], width=[0.0, 0.8, 0.8, 0.0],
                       height=[0.0, 1.0, 1.0, 0.0], centerline_z=[0.0, 0.0, 0.05, 0.1], separation_x=4.5)
    aircraft = vt.Aircraft(surfaces=surfaces, bodies=[body], ref_point=[0.5, 0.0, 0.0])
    aircraft.compute_reference_values()
    return aircraft


def _memory_messages(caught) -> list[str]:
    return [str(w.message) for w in caught if "needs about" in str(w.message)]


@pytest.mark.parametrize("low_memory", [False, True])
def test_body_tail_in_ground_effect_counts_the_full_tensor_whatever_the_option(monkeypatch, low_memory):
    """A body with a washed tail in ground effect builds the full tensor, so the check counts it.

    This is the review case with 320 unknowns. The ground solve of a washed
    tail assembles the surface influence with the image system as one full
    velocity tensor, also with ``nonlinear_low_memory=True``. The memory
    check must then use the default estimate: the warning appears one byte
    below it with either option, and it does not name the option (the
    option does not lower this solve).
    """
    import ventorum.solvers.lattice_base as lattice_base
    from ventorum.utils import validation

    aircraft = _body_tail_aircraft(240)
    condition = vt.FlightCondition(V_inf=30.0, alpha=np.radians(6.0), h=2.5)
    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=240, max_iterations=40,
                                 nonlinear_low_memory=low_memory)
    solver = make_solver("nonlinear")
    rp = aircraft.moment_reference()
    lattice = solver.build(aircraft, settings, condition, None, rp)
    assert lattice.geom_cache["body_model"].tail.any()
    ground = ground_plane_from_condition(lattice, condition, rp)
    n = lattice_base._unknown_count(lattice, condition, ground, settings)
    assert n == 320
    default = validation.dense_work_bytes(n, "nonlinear")
    assert default > validation.dense_work_bytes(n, "nonlinear", low_memory=True)
    calls = []
    real = core.llt_velocity_tensors

    def recording(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(core, "llt_velocity_tensors", recording)
    for limit, expected in ((default, 0), (default - 1, 2)):
        monkeypatch.setattr(validation, "_dense_matrix_limit", lambda value=limit: value)
        calls.clear()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = solver.solve(aircraft, condition, settings)
        assert result.converged
        assert calls, "the body ground solve must build the full velocity tensor"
        messages = _memory_messages(caught)
        # One warning of the build check and one of the solve check.
        assert len(messages) == expected, messages
        for message in messages:
            assert f"needs about {default} bytes" in message, message
            assert "(6 dense float64 arrays in host memory)" in message, message
            assert "nonlinear_low_memory" not in message, message


@pytest.mark.parametrize("heights", [(2.5, 2.5), (None, 2.5)])
def test_body_tail_in_ground_effect_batch_counts_the_full_tensor(monkeypatch, heights):
    """The batch check of a body with a washed tail in ground effect uses the default estimate.

    One case in ground effect is sufficient: the batch then builds the full
    tensor for it.
    """
    import ventorum.solvers.lattice_base as lattice_base
    from ventorum.utils import validation

    aircraft = _body_tail_aircraft(120)
    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=120, max_iterations=40,
                                 nonlinear_low_memory=True)
    conditions = [vt.FlightCondition(V_inf=30.0, alpha=np.radians(a), h=h) for a, h in zip((2.0, 4.0), heights)]
    solver = make_solver("nonlinear")
    rp = aircraft.moment_reference()
    lattice = solver.build(aircraft, settings, conditions[1], None, rp)
    ground = ground_plane_from_condition(lattice, conditions[1], rp)
    n = lattice_base._unknown_count(lattice, conditions[1], ground, settings)
    default = validation.dense_work_bytes(n, "nonlinear", batch=True)
    # At this size the low-memory estimate is below the default one, so a
    # check that ignored the full tensor would stay silent at this limit.
    assert validation.dense_work_bytes(n, "nonlinear", batch=True, low_memory=True) < default - 1
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: default - 1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        results = solver.solve_batch(lattice, conditions, settings, aircraft.S_ref, aircraft.b_ref, aircraft.c_ref,
                                     ref_point=rp)
    assert all(r.converged for r in results)
    messages = _memory_messages(caught)
    assert messages and all(f"needs about {default} bytes" in m for m in messages), messages
    assert all("nonlinear_low_memory" not in m for m in messages), messages


@pytest.mark.parametrize("tail, h", [(False, 2.5), (True, None)])
def test_body_without_a_washed_tail_in_ground_effect_keeps_the_low_memory_path(monkeypatch, tail, h):
    """A body solves blockwise with the low estimate, except a washed tail in ground effect."""
    import ventorum.solvers.lattice_base as lattice_base
    import ventorum.solvers.nonlinear as nonlinear
    from ventorum.utils import validation

    aircraft = _body_tail_aircraft(48, tail=tail)
    condition = vt.FlightCondition(V_inf=30.0, alpha=np.radians(6.0), h=h)
    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=48, max_iterations=40,
                                 nonlinear_low_memory=True)
    solver = make_solver("nonlinear")
    rp = aircraft.moment_reference()
    lattice = solver.build(aircraft, settings, condition, None, rp)
    assert lattice.geom_cache["body_model"].tail.any() == tail
    ground = None if h is None else ground_plane_from_condition(lattice, condition, rp)
    n = lattice_base._unknown_count(lattice, condition, ground, settings)
    low = validation.dense_work_bytes(n, "nonlinear", low_memory=True)

    def forbidden(*args, **kwargs):
        raise AssertionError("llt_velocity_tensors must not be called")

    monkeypatch.setattr(core, "llt_velocity_tensors", forbidden)
    monkeypatch.setattr(nonlinear, "llt_velocity_tensors", forbidden)
    for limit, expected in ((low, 0), (low - 1, 2)):
        monkeypatch.setattr(validation, "_dense_matrix_limit", lambda value=limit: value)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = solver.solve(aircraft, condition, settings)
        assert result.converged
        messages = _memory_messages(caught)
        assert len(messages) == expected, messages
        assert all(f"needs about {low} bytes" in m for m in messages), messages


_MEASURE_CHILD = """
import gc
import os
import tracemalloc
import warnings

os.environ["VENTORUM_DEVICE"] = "cpu"
warnings.filterwarnings("ignore")

import numpy as np
import ventorum as vt
from ventorum.aero.system import freestream_direction
from ventorum.solvers import core
from ventorum.solvers.factory import make_solver

target = {target!r}
mode = {mode!r}
af = vt.LinearAirfoil(a0=2.0 * np.pi, alpha_L0=0.0)
condition = vt.FlightCondition(V_inf=50.0, alpha=np.radians(2.0))


def wing(count):
    return vt.LiftingSurface(
        semi_span=5.0,
        sections=[vt.WingSection(0.0, 2.0, airfoil=af), vt.WingSection(1.0, 1.0, airfoil=af)],
        n_panels=count,
    )


vt.analyze(wing(8), condition=condition, settings=vt.SolverSettings(solver_type="nonlinear", n_panels=8))
settings = vt.SolverSettings(solver_type="nonlinear", n_panels=target, max_iterations=10,
                             nonlinear_low_memory=True)
ac = vt.Aircraft(surfaces=[wing(target)])
ac.compute_reference_values()
solver = make_solver("nonlinear")
ref_point = ac.moment_reference()
lattice = solver.build(ac, settings, condition, None, ref_point)
umap = core._unknown_map(lattice, condition, None, True)
wake_dir = freestream_direction(condition.alpha, condition.beta)
gc.collect()
tracemalloc.start()
if mode == "old":
    Vt = core.llt_velocity_tensors(lattice, umap, wake_dir[None, :], [None])[0]
    core.solve_llt_nonlinear(lattice, condition, None, use_symmetry=True, Vt=Vt)
else:
    core.solve_llt_nonlinear(lattice, condition, None, use_symmetry=True, low_memory=True)
peak = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
print("RESULT", umap.n, peak)
"""


def _measure_host_peak(target: int, mode: str) -> tuple[int, int]:
    code = _MEASURE_CHILD.format(target=target, mode=mode)
    env = dict(os.environ, VENTORUM_DEVICE="cpu")
    tree = str(Path(vt.__file__).resolve().parents[1])
    env["PYTHONPATH"] = tree + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=600)
    line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")), None)
    assert line is not None, proc.stderr[-2000:]
    _, n, peak = line.split()
    return int(n), int(peak)


@pytest.mark.slow
def test_blockwise_solve_host_memory_is_bounded():
    """The full-tensor path needs at least twice the host memory of the blockwise path.

    The blockwise path keeps two dense matrices (16 bytes per unknown squared:
    J and its LU copy). The full-tensor path also keeps the velocity tensor
    (24 bytes per unknown squared). Its Jacobian is one contraction of the
    tensor, so it needs no more matrices. The low-memory estimate is an upper
    bound of the peak of the blockwise path.
    """
    target = 1000
    n_old, old_peak = _measure_host_peak(target, "old")
    n_new, new_peak = _measure_host_peak(target, "new")
    assert n_old == n_new == target
    assert old_peak >= 2 * new_peak, (old_peak, new_peak, old_peak / new_peak)
    assert 32 * n_new**2 <= old_peak <= 48 * n_new**2, (old_peak, 48 * n_new**2)
    assert new_peak <= 24 * n_new**2, new_peak
    # The low-memory estimate (the n-squared term plus the block and state
    # terms of the code) is an upper bound of the measured peak.
    from ventorum.utils import validation

    assert new_peak <= validation.dense_work_bytes(n_new, "nonlinear", low_memory=True), new_peak


#: Child of :func:`test_low_memory_estimate_is_an_upper_bound_of_the_measured_peak`:
#: one end-to-end ``solver.solve`` with the option on in a fresh process, after
#: a small warm-up case and the full-size lattice build; then the unknown count
#: and the tracemalloc peak of the solve.
_SOLVE_PEAK_CHILD = """
import gc
import os
import tracemalloc
import warnings

os.environ["VENTORUM_DEVICE"] = "cpu"
warnings.filterwarnings("ignore")

import numpy as np
import ventorum as vt
from ventorum.aero.system import ground_plane_from_condition
from ventorum.solvers import core
from ventorum.solvers.factory import make_solver

case = {case!r}
target = {target!r}
if case == "stall":
    a = np.radians(np.linspace(-12.0, 30.0, 85))
    s = np.radians(12.0)
    cl = np.where(a <= s, 2 * np.pi * a, 2 * np.pi * s - 1.5 * (a - s))
    cd = np.where(a <= s, 0.01 + 0.005 * a**2, 0.01 + 0.005 * s**2 + 0.4 * (a - s))
    af = vt.TabulatedAirfoil(name="Stall12", alpha=a, Cl_data=cl, Cd_data=cd, Re=1e6)
else:
    af = vt.LinearAirfoil(a0=2.0 * np.pi, alpha_L0=0.0)


def wing(count):
    return vt.LiftingSurface(semi_span=5.0, sections=[vt.WingSection(0.0, 2.0, airfoil=af),
                                                      vt.WingSection(1.0, 1.0, twist=-0.03, airfoil=af)],
                             n_panels=count)


def settings(count):
    return vt.SolverSettings(solver_type="nonlinear", n_panels=count, max_iterations=30,
                             nonlinear_low_memory=True)


extra = {{"h": 3.0}} if case == "ground" else ({{"beta": 0.08}} if case == "beta" else {{}})
condition = vt.FlightCondition(V_inf=50.0, alpha=np.radians(17.0 if case == "stall" else 3.0), **extra)
vt.analyze(wing(8), condition=condition, settings=settings(8))
solver = make_solver("nonlinear")
aircraft = vt.Aircraft(surfaces=[wing(target)])
aircraft.compute_reference_values()
st = settings(target)
ref_point = aircraft.moment_reference()
lattice = solver.build(aircraft, st, condition, None, ref_point)
ground = ground_plane_from_condition(lattice, condition, ref_point) if case == "ground" else None
n = core._unknown_map(lattice, condition, ground, case != "beta").n
gc.collect()
tracemalloc.start()
solver.solve(aircraft, condition, st)
peak = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
print("RESULT", n, peak)
"""


@pytest.mark.slow
@pytest.mark.parametrize("case", ["plain", "stall", "ground", "beta"])
def test_low_memory_estimate_is_an_upper_bound_of_the_measured_peak(case):
    """The low-memory estimate is at least the measured host peak at several sizes.

    Each solve runs end to end (``solver.solve`` with the option on) in a
    fresh process, and tracemalloc gives the peak of the solve. The cases
    are an attached flow, a post-stall case with line searches, a case in
    ground effect (image sources) and a case with sideslip (no symmetry
    fold). The sizes go from a single block to many blocks, so the block
    term and the state term of the estimate are both checked. The estimate
    must be at least the peak: a smaller block or state count fails.
    """
    from ventorum.utils import validation

    for target in (64, 250, 1000):
        code = _SOLVE_PEAK_CHILD.format(case=case, target=target)
        env = dict(os.environ, VENTORUM_DEVICE="cpu")
        tree = str(Path(vt.__file__).resolve().parents[1])
        env["PYTHONPATH"] = tree + os.pathsep + env.get("PYTHONPATH", "")
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=1200)
        line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")), None)
        assert line is not None, proc.stderr[-2000:]
        _, n, peak = line.split()
        n, peak = int(n), int(peak)
        estimate = validation.dense_work_bytes(n, "nonlinear", low_memory=True)
        assert peak <= estimate, (case, n, peak, estimate, peak / n**2)
