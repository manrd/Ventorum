"""The memory warning of each solver uses its real dense work space.

The estimate counts the dense float64 arrays that the solver holds at its
peak, on the unknown count after symmetry (see
:data:`ventorum.utils.validation.DENSE_WORK_MATRICES`). The tests patch the
memory limit (small cases only; no large array is allocated) and check that
the warning appears when the work space passes the limit and not when it
fits, for each solver and with and without symmetry.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum.solvers import core
from ventorum.solvers.factory import make_solver
from ventorum.solvers.panel3d import PanelMethodSolver
from ventorum.utils import validation


def _wing(n_panels: int = 6):
    return vt.LiftingSurface(
        semi_span=3.0,
        sections=[vt.WingSection(0.0, 1.0, shape="0012"), vt.WingSection(1.0, 1.0, shape="0012")],
        n_panels=n_panels,
    )


def _memory_warnings(caught) -> list:
    """Return the warnings of the memory estimate."""
    return [w for w in caught if "needs about" in str(w.message)]


def _run_patched(monkeypatch, limit: int, call):
    """Run *call* with the memory limit *limit*; return its value and the memory warnings."""
    monkeypatch.setattr(validation, "_dense_matrix_limit", lambda: limit)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = call()
    return value, _memory_warnings(caught)


def _lattice_solve(solver_name: str, symmetry: bool, condition=None):
    """Solve one small lattice case; return (solve callable, unknown count, lattice)."""
    wing = _wing()
    condition = vt.FlightCondition(alpha=0.02) if condition is None else condition
    settings = vt.SolverSettings(n_panels=6, use_symmetry=symmetry, max_iterations=10)
    aircraft = vt.Aircraft(surfaces=[wing])
    aircraft.compute_reference_values()
    solver = make_solver(solver_name)
    rp = aircraft.moment_reference()
    lattice = solver.build(aircraft, settings, condition, None, rp)
    n_unknowns = core._unknown_map(lattice, condition, None, symmetry).n
    S, b, c = aircraft.S_ref, aircraft.b_ref, aircraft.c_ref

    def solve():
        return solver.solve_lattice(lattice, condition, settings, S, b, c, ref_point=rp)

    return solve, n_unknowns, lattice


@pytest.mark.parametrize("solver", ["vlm", "linear", "nonlinear"])
@pytest.mark.parametrize("symmetry", [True, False])
def test_lattice_warning_at_the_real_work_space(monkeypatch, solver, symmetry):
    """Warn exactly when the dense work space of the solve passes the limit."""
    solve, n_unknowns, _ = _lattice_solve(solver, symmetry)
    work = validation.dense_work_bytes(n_unknowns, solver)
    assert work == 8 * n_unknowns**2 * validation.DENSE_WORK_MATRICES[solver]
    # The work space fits: no warning.
    result, warned = _run_patched(monkeypatch, work, solve)
    assert result.converged
    assert not warned
    # One byte less: the warning gives the estimate of the real work space.
    result, warned = _run_patched(monkeypatch, work - 1, solve)
    assert result.converged
    assert warned and f"{work} bytes" in str(warned[0].message)


@pytest.mark.parametrize("solver", ["vlm", "linear", "nonlinear"])
def test_lattice_estimate_uses_the_folded_unknowns(monkeypatch, solver):
    """With symmetry the estimate uses the unknowns after folding, not the panels.

    The limit fits the folded work space but not one dense matrix of the full
    panel count: the old estimate warned here.
    """
    solve, n_unknowns, lattice = _lattice_solve(solver, True)
    n_panels = n_unknowns * 2
    limit = validation.dense_work_bytes(n_unknowns, solver)
    assert limit == validation.dense_work_bytes(n_panels // 2, solver)
    assert limit < validation.dense_work_bytes(n_panels, solver)
    result, warned = _run_patched(monkeypatch, limit, solve)
    assert result.converged
    assert not warned


@pytest.mark.parametrize("solver", ["vlm", "linear"])
def test_lattice_estimate_does_not_fold_an_asymmetric_flow(monkeypatch, solver):
    """Sideslip has no symmetry plane: the estimate uses every panel."""
    condition = vt.FlightCondition(alpha=0.02, beta=0.1)
    solve, n_unknowns, lattice = _lattice_solve(solver, True, condition)
    assert n_unknowns == lattice.n_panels
    work = validation.dense_work_bytes(n_unknowns, solver)
    result, warned = _run_patched(monkeypatch, work - 1, solve)
    assert result.converged
    assert warned and f"{work} bytes" in str(warned[0].message)


@pytest.mark.parametrize("solver", ["vlm", "linear"])
def test_lattice_check_does_not_fold_a_banked_ground(monkeypatch, solver):
    """A banked ground plane (phi) does not fold the check, as the solve does not fold it.

    ``condition.h`` builds the ground plane with the bank angle, so the flow has
    no symmetry plane. The check must count every panel: a limit between the
    folded and the full work space warns with the full count. Before the fix the
    check used the plane of the caller (None), folded, and gave no warning.
    """
    from ventorum.aero.system import ground_plane_from_condition

    wing = _wing()
    condition = vt.FlightCondition(alpha=0.02, h=3.0, phi=0.1)
    settings = vt.SolverSettings(n_panels=6, use_symmetry=True, max_iterations=10)
    aircraft = vt.Aircraft(surfaces=[wing])
    aircraft.compute_reference_values()
    solver_obj = make_solver(solver)
    rp = aircraft.moment_reference()
    lattice = solver_obj.build(aircraft, settings, condition, None, rp)
    plane = ground_plane_from_condition(lattice, condition, rp)
    assert abs(plane.normal[1]) > 1e-12
    folded = core._unknown_map(lattice, condition, None, True).n
    full = core._unknown_map(lattice, condition, plane, True).n
    assert full == lattice.n_panels and full == 2 * folded
    S, b, c = aircraft.S_ref, aircraft.b_ref, aircraft.c_ref

    def solve():
        return solver_obj.solve_lattice(lattice, condition, settings, S, b, c, ref_point=rp)

    limit = validation.dense_work_bytes(folded, solver)
    assert limit < validation.dense_work_bytes(full, solver)
    result, warned = _run_patched(monkeypatch, limit, solve)
    assert result.converged
    assert warned and f"{full} unknowns" in str(warned[0].message)


def test_nonlinear_estimate_is_above_one_matrix():
    """The nonlinear Newton work space is more than one dense matrix.

    Regression: the old check used one dense matrix of the panel count, so a
    nonlinear case that needs several matrices passed the guard.
    """
    n = 100
    assert validation.DENSE_WORK_MATRICES["nonlinear"] > 1
    assert validation.dense_work_bytes(n, "nonlinear") > 8 * n**2


@pytest.mark.parametrize("symmetry", [True, False])
def test_panel_warning_at_the_real_work_space(monkeypatch, symmetry):
    """Warn exactly when the dense work space of the panel solve passes the limit."""
    wing = _wing()

    def solve():
        settings = vt.SolverSettings(n_panels=6, n_chord=2, use_symmetry=symmetry, panel_backend="numpy")
        return PanelMethodSolver().solve(wing, vt.FlightCondition(alpha=0.02), settings)

    result = solve()
    n_panels = len(result.details["mesh"].panels)
    work = validation.dense_work_bytes(n_panels, "panel3d")
    result, warned = _run_patched(monkeypatch, work, solve)
    assert result.converged
    assert not warned
    result, warned = _run_patched(monkeypatch, work - 1, solve)
    assert result.converged
    assert warned and f"{work} bytes" in str(warned[0].message)


@pytest.mark.parametrize("solver", ["vlm", "linear", "nonlinear"])
def test_warning_does_not_change_the_result(monkeypatch, solver):
    """A case over the limit warns and gives the same result as one that fits."""
    solve, n_unknowns, _ = _lattice_solve(solver, True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = solve()
    work = validation.dense_work_bytes(n_unknowns, solver)
    patched, warned = _run_patched(monkeypatch, work - 1, solve)
    assert warned
    for name in ("CL", "CDi", "Cm"):
        assert getattr(patched.totals, name) == getattr(plain.totals, name)
    assert np.array_equal(patched.details["gamma"], plain.details["gamma"])


def test_dense_work_bytes_refuses_an_unknown_solver():
    with pytest.raises(ValueError, match="Unknown solver"):
        validation.dense_work_bytes(10, "no-such-solver")


@pytest.mark.parametrize("yawed", [False, True])
def test_unknown_count_uses_the_body_branch_in_ground_effect(yawed):
    """A body in ground effect: the count is the one of the solve.

    The solve binds the body image per case and maps the lifting surfaces
    alone, with the symmetry of the body. A yawed body has no symmetry plane,
    so the count is the full panel count.
    """
    from ventorum.aero.system import ground_plane_from_condition
    from ventorum.bodies import SlenderBody
    from ventorum.bodies.coupling import surface_lattice
    from ventorum.solvers.lattice_base import _unknown_count

    body = SlenderBody(x=[-2.0, 0.0, 2.0], width=[0.0, 0.4, 0.0], height=[0.0, 0.4, 0.0],
                       yaw=0.1 if yawed else 0.0, name="Hull")
    tail = vt.LiftingSurface("Tail", semi_span=1.5, position=np.array([4.0, 0.0, 0.005]),
                             sections=[vt.WingSection(0.0, 0.6), vt.WingSection(1.0, 0.6)])
    condition = vt.FlightCondition(alpha=0.02, h=0.8)
    settings = vt.SolverSettings(n_panels=6, n_chord=3)
    aircraft = vt.Aircraft(surfaces=[_wing(), tail], bodies=[body])
    aircraft.compute_reference_values()
    solver = make_solver("vlm")
    rp = aircraft.moment_reference()
    lattice = solver.build(aircraft, settings, condition, None, rp)
    ground = ground_plane_from_condition(lattice, condition, rp)
    model = lattice.geom_cache["body_model"]
    assert model.symmetric is (not yawed)
    expected = core._unknown_map(surface_lattice(lattice), condition, ground,
                                 settings.use_symmetry and model.symmetric).n
    assert _unknown_count(lattice, condition, ground, settings) == expected
    assert expected == (lattice.n_panels if yawed else lattice.n_panels // 2)
