"""Check panel accounting, derivative work reuse and viscous work counters."""

from collections import Counter
from types import SimpleNamespace
import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum.airfoil import airfoil
from ventorum.aero.system import ground_plane_from_condition, wake_direction
from ventorum.core.errors import ValidityError
from ventorum.geometry import mesh_convergence
from ventorum.geometry.lattice import build_lattice
from ventorum.panel2d import viscous
from ventorum.solvers.core import assemble_llt_linear, assemble_vlm
from ventorum.solvers.horseshoe import VortexLatticeSolver
from ventorum.solvers.lattice_base import LatticeSolver


def _aircraft(*, controls=False, thick=False):
    """Return a rectangular wing with a unit chord [m]."""
    section = airfoil("0012") if thick else None
    wing = vt.LiftingSurface(
        semi_span=3.0,
        sections=[vt.WingSection(0.0, 1.0, shape=section),
                  vt.WingSection(1.0, 1.0, shape=section)],
        controls=[vt.ControlSurface("flap", 0.0, 0.5, 0.7, 0.0)] if controls else [],
    )
    return vt.Aircraft(surfaces=[wing], ref_point=np.array([0.25, 0.0, 0.0]))


@pytest.mark.parametrize("supplied_reference", [False, True])
@pytest.mark.parametrize("use_symmetry", [False, True])
def test_panel_mesh_study_counts_pressure_panels(monkeypatch, supplied_reference, use_symmetry):
    """Every mesh level reports the pressure panel count, with no clock measurement."""
    monkeypatch.setattr(mesh_convergence, "time", SimpleNamespace(perf_counter=lambda: 0.0))
    case = SimpleNamespace(
        aircraft=_aircraft(thick=True), condition=vt.FlightCondition(alpha=np.radians(3.0)),
        settings=vt.SolverSettings(solver_type="panel3d", n_panels=4, n_chord=4),
        name="Panel accounting", alpha_sweep_deg=None,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ref_settings = case.settings.clone()
        ref_settings.n_panels = 8
        ref_settings.spacing = "cosine"
        ref_settings.use_symmetry = use_symmetry
        reference = vt.analyze(case.aircraft, case.condition, ref_settings) if supplied_reference else None
        study = vt.run_mesh_convergence_study(
            case, panel_counts=(4, 6), ref_n_panels=8, spacing_schemes=("cosine",),
            ref_spacing="cosine", proportional_panels=False, use_symmetry=use_symmetry, evaluate_sweep=False,
            reference_result=reference,
        )
    for point in [study.reference_point, *study.points]:
        count = len(point.result.details["cp"])
        assert count > point.total_panels
        assert point.panels_solved == count
        assert count == len(point.result.details["mesh"].panels)
        assert np.isnan(point.cond_num)


def test_panel_system_matrix_is_available_or_explicitly_refused():
    """The panel method must never return the lifting-line diagnostic matrix."""
    ac = _aircraft(thick=True)
    cond = vt.FlightCondition(alpha=np.radians(3.0))
    settings = vt.SolverSettings(solver_type="panel3d", n_panels=4, n_chord=4, use_symmetry=False)
    result = vt.analyze(ac, cond, settings)
    try:
        matrix = vt.assemble_system_matrix(ac, cond, settings)
    except ValidityError as exc:
        assert "panel3d" in str(exc)
        with pytest.warns(RuntimeWarning, match="condition number.*unknown"):
            cond_num = mesh_convergence._condition_number(ac, cond, settings, "panel")
        assert np.isnan(cond_num)
    else:
        count = len(result.details["cp"])
        assert matrix.shape == (count, count)


@pytest.mark.parametrize("solver_type", ["vlm", "linear"])
@pytest.mark.parametrize("height", [None, 3.0])
def test_lattice_system_matrix_is_unchanged(solver_type, height):
    """Lattice diagnostics keep the original assembly, including ground images."""
    ac = _aircraft()
    cond = vt.FlightCondition(alpha=np.radians(3.0), h=height)
    settings = vt.SolverSettings(solver_type=solver_type, n_panels=4, n_chord=4)
    ac.compute_reference_values()
    lattice = (VortexLatticeSolver().build(ac, settings, cond) if solver_type == "vlm"
               else build_lattice(ac, settings, collocation="llt"))
    ground = ground_plane_from_condition(lattice, cond, ac.moment_reference()) if height is not None else None
    wd = wake_direction(cond, ground, settings.wake_alignment)
    assemble = assemble_vlm if solver_type == "vlm" else assemble_llt_linear
    expected = assemble(lattice, cond, ground, settings.use_symmetry, wd)[0]
    np.testing.assert_array_equal(vt.assemble_system_matrix(ac, cond, settings), expected)
    result = vt.analyze(ac, cond, settings)
    counted = lattice.strip_is_right | (lattice.strip_mirror < 0)
    stats = mesh_convergence._mesh_stats(result, ac, settings, True)
    assert stats == (int(np.sum(counted)), float(np.min(lattice.width / np.maximum(lattice.chord, 1e-12))),
                     lattice.n_panels)


@pytest.mark.parametrize("solver_type", ["vlm", "linear", "nonlinear"])
@pytest.mark.parametrize("deflection", [0.0, 30.0])
@pytest.mark.parametrize("wake_alignment", ["freestream", "body"])
@pytest.mark.parametrize("groups,height", [
    (("static", "control", "rate"), None),
    (("control", "rate"), None),
    (("static", "control", "rate"), 3.0),
])
def test_derivative_matrix_solves_each_base_once(monkeypatch, solver_type, deflection, wake_alignment, groups, height):
    """Count root cases and compare the matrix to the separate public calls to the bit."""
    ac = _aircraft(controls=True)
    ac.set_deflection("flap", np.radians(deflection))
    cond = vt.FlightCondition(alpha=np.radians(3.0), beta=np.radians(1.0), h=height)
    settings = vt.SolverSettings(solver_type=solver_type, n_panels=4, n_chord=4, wake_alignment=wake_alignment)
    cases = Counter()
    original = LatticeSolver._case_setup

    def record(self, lattice, condition, *args, **kwargs):
        key = (condition.alpha, condition.beta, condition.p, condition.q, condition.r,
               condition.phi, condition.h, tuple(c["deflection_rad"] for c in lattice.control_info))
        cases[key] += 1
        return original(self, lattice, condition, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(LatticeSolver, "_case_setup", record)
        result = vt.derivative_matrix(ac, cond, settings, groups=groups)
    base_key = (cond.alpha, cond.beta, cond.p, cond.q, cond.r, cond.phi, cond.h, (np.radians(deflection),))
    columns = []
    if height is not None:
        columns.extend(vt.height_derivatives(ac, cond, settings).matrix.T)
    elif "static" in groups:
        columns.extend(vt.static_derivatives(ac, cond, settings).matrix.T)
    control = vt.control_derivatives(ac, cond, settings, hinge_alpha=False).derivatives["flap"]
    columns.append(np.array([getattr(control, name) for name in result.rows]))
    columns.extend(vt.rate_derivatives(ac, cond, settings).matrix.T)
    np.testing.assert_array_equal(result.matrix, np.column_stack(columns))
    if solver_type == "vlm":
        # The vortex lattice keeps the base case of each group batch: reusing
        # one base changes the batch of the rate group and the matrix is then
        # not bit-identical to the separate public calls.
        return
    assert cases[base_key] == 1, dict(cases)
    assert sum(cases.values()) == len(cases), dict(cases)


@pytest.mark.slow
@pytest.mark.parametrize("deflection", [10.0, 20.0])
def test_flapped_counters_equal_executed_newton_work(monkeypatch, deflection):
    """Include failed angle attempts and every retry in the flap work counters."""
    executed = Counter()
    original = viscous.vii.newton_solve

    def record(*args, **kwargs):
        results = original(*args, **kwargs)
        for result in results:
            executed["newton_solves"] += 1 + bool(result._first_stop) + result._station_solves
            executed["newton_iterations"] += result.iterations
            executed["linear_solves"] += result.linear_solves
        return results

    monkeypatch.setattr(viscous.vii, "newton_solve", record)
    result = viscous.solve_viscous_flapped(
        airfoil("2412").repanel(n_panels=160), [0.0, 4.0, 8.0, 12.0], 3.68e6,
        x_hinge=0.7, deflection_deg=deflection,
    )
    assert executed["newton_solves"] > len(result.alpha)
    for name in ("newton_solves", "newton_iterations", "linear_solves"):
        assert int(np.sum(getattr(result, name))) == executed[name], (name, executed)


def test_flapped_cold_step_counts_all_newton_attempts(monkeypatch):
    """A changed mesh forces a cold step whose first Newton attempt fails."""
    shape = airfoil("2412").repanel(n_panels=40)
    system = SimpleNamespace(alpha=0.0, nodes=shape.coords, wake_nodes=None)
    setup = SimpleNamespace(n_st=2, sys=system)
    executed = Counter()

    def newton(*args, **kwargs):
        executed["solves"] += 1
        converged = executed["solves"] == 2
        iterations = 2 if converged else 3
        linear_solves = 2 if converged else 4
        executed["iterations"] += iterations
        executed["linear_solves"] += linear_solves
        return [viscous.vii.NewtonResult(
            object(), None, converged, iterations, 0.0 if converged else 1.0,
            "test attempt", linear_solves, "converged" if converged else "max_iter",
        )]

    def row_from_result(setup, result, alpha):
        row = viscous._failed_row(alpha, shape.coords, "test result")
        row.update(converged=True, Cl=0.5, Cd=0.01, Cm=-0.1)
        return row

    def finish(*args, **kwargs):
        row = viscous._failed_row(0.0, shape.coords, "test zero step")
        row["converged"] = True
        return row, (SimpleNamespace(n_st=1, sys=system), object())

    monkeypatch.setattr(viscous, "finish_angle", finish)
    monkeypatch.setattr(viscous, "prepare_case", lambda *args, **kwargs: setup)
    monkeypatch.setattr(viscous, "row_from_result", row_from_result)
    monkeypatch.setattr(viscous.vii, "initial_state", lambda *args, **kwargs: SimpleNamespace(copy=lambda: object()))
    monkeypatch.setattr(viscous.vii, "newton_solve", newton)
    monkeypatch.setattr(viscous, "restart_false_branches", lambda *args, **kwargs: None)
    result = viscous.solve_viscous_flapped(shape, 0.0, 1e6, x_hinge=0.7, deflection_deg=2.5)
    assert executed["solves"] == 2
    assert result.newton_solves == executed["solves"]
    assert result.newton_iterations == executed["iterations"]
    assert result.linear_solves == executed["linear_solves"]
    assert (result.Cl, result.Cd, result.Cm) == (0.5, 0.01, -0.1)


def test_flapped_failed_angle_work_stays_in_both_sweep_directions(monkeypatch):
    """Both sweep directions retain work when deflection continuation replaces a row."""
    shape = airfoil("2412").repanel(n_panels=40)
    executed = Counter()

    def prepare(body, alpha, *args, **kwargs):
        return SimpleNamespace(n_st=1, sys=SimpleNamespace(alpha=alpha, nodes=shape.coords, wake_nodes=None))

    def newton(*args, **kwargs):
        executed["solves"] += 1
        return [viscous.vii.NewtonResult(object(), None, True, 2, 0.0, "test solve", 3, "converged")]

    def row_from_result(setup, result, alpha):
        row = viscous._failed_row(alpha, shape.coords, "test result")
        row.update(converged=True, Cl=0.5, Cd=0.01, Cm=-0.1, iterations=result.iterations)
        return row

    def finish(body, alpha, re, prev, tol, max_iter, kw, *, rules, cache=None):
        setup = prepare(body, alpha)
        ctl = viscous._AngleWork(alpha, rules)
        result = viscous._solve_one(setup, object(), tol, max_iter, 1.0, ctl=ctl)
        row = row_from_result(setup, result, alpha)
        row.update(ctl.counters())
        row["converged"] = prev is None
        return row, (setup, result.state)

    monkeypatch.setattr(viscous, "prepare_case", prepare)
    monkeypatch.setattr(viscous, "warm_state", lambda *args, **kwargs: object())
    monkeypatch.setattr(viscous, "finish_angle", finish)
    monkeypatch.setattr(viscous, "row_from_result", row_from_result)
    monkeypatch.setattr(viscous.vii, "newton_solve", newton)
    monkeypatch.setattr(viscous, "restart_false_branches", lambda *args, **kwargs: None)
    result = viscous.solve_viscous_flapped(shape, [0.0, 4.0, -4.0], 1e6, x_hinge=0.7, deflection_deg=2.5)
    np.testing.assert_array_equal(result.newton_solves, [2, 3, 3])
    assert int(np.sum(result.newton_solves)) == executed["solves"]
    np.testing.assert_array_equal(result.newton_iterations, 2 * result.newton_solves)
    np.testing.assert_array_equal(result.linear_solves, 3 * result.newton_solves)
    np.testing.assert_array_equal(result.Cl, [0.5, 0.5, 0.5])


def test_flapped_array_result_keeps_the_row_details(monkeypatch):
    """The array branch of solve_viscous_flapped keeps the details of each row."""
    shape = airfoil("2412").repanel(n_panels=40)

    def prepare(body, alpha, *args, **kwargs):
        return SimpleNamespace(n_st=1, sys=SimpleNamespace(alpha=alpha, nodes=shape.coords, wake_nodes=None))

    def newton(*args, **kwargs):
        return [viscous.vii.NewtonResult(object(), None, True, 2, 0.0, "test solve", 3, "converged")]

    def row_from_result(setup, result, alpha):
        row = viscous._failed_row(alpha, shape.coords, "test result")
        row.update(converged=True, Cl=0.5, Cd=0.01, Cm=-0.1, iterations=result.iterations)
        return row

    def finish(body, alpha, re, prev, tol, max_iter, kw, *, rules, cache=None):
        setup = prepare(body, alpha)
        ctl = viscous._AngleWork(alpha, rules)
        result = viscous._solve_one(setup, object(), tol, max_iter, 1.0, ctl=ctl)
        row = row_from_result(setup, result, alpha)
        row.update(ctl.counters())
        row["converged"] = prev is None
        row["details"] = {"marker": alpha}
        return row, (setup, result.state)

    monkeypatch.setattr(viscous, "prepare_case", prepare)
    monkeypatch.setattr(viscous, "warm_state", lambda *args, **kwargs: object())
    monkeypatch.setattr(viscous, "finish_angle", finish)
    monkeypatch.setattr(viscous, "row_from_result", row_from_result)
    monkeypatch.setattr(viscous.vii, "newton_solve", newton)
    monkeypatch.setattr(viscous, "restart_false_branches", lambda *args, **kwargs: None)
    result = viscous.solve_viscous_flapped(shape, [0.0, 4.0, -4.0], 1e6, x_hinge=0.7, deflection_deg=0.0)
    assert [d["marker"] for d in result.details] == [0.0, 4.0, -4.0]
