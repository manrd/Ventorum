"""The check work is bounded by the allowance the agent work estimate reserves."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from ventorum.agent import tools
from ventorum.core.errors import InputError
from ventorum.panel2d import vii
from ventorum.panel2d import viscous
from ventorum.panel2d.viscous import WORK_BUDGET, StopRules


def test_check_work_is_bounded_by_the_reserved_allowance(monkeypatch):
    assert viscous.two_solution_work_limit(50, StopRules()) == 4 * WORK_BUDGET
    assert viscous.two_solution_work_limit(10, StopRules()) == 2 * (WORK_BUDGET + 150)
    setup = SimpleNamespace(sys=SimpleNamespace(
        alpha=4.0, nodes_ref=np.zeros((3, 2)), layout=SimpleNamespace(sharp=[True])))
    row = {"alpha": 4.0, "converged": True, "Cl": 0.5, "Cd": 0.01, "Cm": 0.0, "reason": "converged"}
    seen = {}

    def cold(body, alpha, re, tol, max_iter, kw, bk=None, ctl=None, cache=None):
        seen["budget"] = ctl.rules.work_budget
        seen["long_path"] = ctl.long_path
        return None, SimpleNamespace(converged=False, reason="stopped")

    monkeypatch.setattr(viscous, "_angle_probe", lambda *a, **k: None)
    monkeypatch.setattr(viscous, "_cold_path", cold)
    monkeypatch.setattr(viscous, "TWO_SOLUTION_SEED_STEPS", ())
    # warm_from equal to the angle: the cold route runs and no seed is added.
    viscous._two_solution_check(setup, row, 4.0, np.zeros((3, 2)), 1e6, 1e-6, 50, {}, None,
                                StopRules(), {})
    assert seen["budget"] == 4 * WORK_BUDGET
    assert seen["long_path"] is True


def _stub_counted_routes(monkeypatch, seed_cost, trial_cost):
    """Replace the solves of the check by stubs that only count work; the second seed finds another solution.

    Return the setup, the row and the settings of a check of a cold row at 8 deg.
    """
    layout = SimpleNamespace(sharp=[True])
    setup = SimpleNamespace(sys=SimpleNamespace(alpha=8.0, nodes_ref=np.zeros((3, 2)), layout=layout))
    row = {"alpha": 8.0, "converged": True, "Cl": 1.0, "Cd": 0.01, "Cm": -0.1, "reason": "converged"}

    def prepare(body, angle, re, **kw):
        return SimpleNamespace(sys=SimpleNamespace(alpha=angle, nodes_ref=np.zeros((3, 2)), layout=layout))

    def cold(setup, tol, max_iter, bk=None, ctl=None, **kwargs):
        ctl.iterations += seed_cost
        return SimpleNamespace(converged=True, state=setup.sys.alpha)

    def solve(setup, start, tol, max_iter, omega0, bk=None, ctl=None, **kwargs):
        ctl.iterations += trial_cost
        return SimpleNamespace(converged=True, state=1.0 if start == 7.0 else 1.1)

    monkeypatch.setattr(viscous, "prepare_case", prepare)
    monkeypatch.setattr(viscous, "_cold_solve", cold)
    monkeypatch.setattr(viscous, "warm_state", lambda setup, seed_setup, state: state)
    monkeypatch.setattr(viscous, "_solve_one", solve)
    monkeypatch.setattr(viscous, "row_from_result", lambda setup, res, alpha: {
        "alpha": alpha, "converged": True, "Cl": res.state, "Cd": 0.01, "Cm": -0.1, "reason": "converged"})
    return setup, row


@pytest.mark.parametrize("seed_cost,budget,left", [(120, WORK_BUDGET, 700), (480, WORK_BUDGET, 0), (120, 0, None)])
def test_the_opened_solve_gets_the_work_that_the_check_left(monkeypatch, seed_cost, budget, left):
    """The check and the opened section share one limit of 1000 Newton iterations at the default settings.

    Two seeds use 2 * (seed cost + 30) iterations. The opened solve gets the rest of the limit, never less
    than zero. A zero work budget removes the limit of both.
    """
    rules = StopRules(work_budget=budget)
    assert viscous.two_solution_work_limit(50, rules) == (1000 if budget else 0)
    setup, row = _stub_counted_routes(monkeypatch, seed_cost, 30)
    seen = []
    monkeypatch.setattr(viscous, "_opened_edge_solve", lambda *args, **kwargs: seen.append(kwargs["work_limit"]))
    viscous._two_solution_check(setup, row, None, np.zeros((3, 2)), 1e6, 1e-6, 50, {}, None, rules, {})
    assert row["details"]["two_solutions"]["check_work"]["newton_iterations"] == 2 * (seed_cost + 30)
    assert seen == [left]


def test_the_opened_solve_does_not_run_without_work_left(monkeypatch):
    """When the check used the whole limit, the opened section is recorded as not solved, with the reason."""
    from ventorum.airfoil import airfoil

    setup, row = _stub_counted_routes(monkeypatch, 480, 30)
    setup.sys.nodes_ref = airfoil("0012", n_points=41, closed_te=True).coords
    monkeypatch.setattr(viscous, "_cold_path", lambda *args, **kwargs: pytest.fail("no work is left"))
    viscous._two_solution_check(setup, row, None, np.zeros((3, 2)), 1e6, 1e-6, 50, {}, None, StopRules(), {})
    two = row["details"]["two_solutions"]
    assert two["opened_edge"]["converged"] is False
    assert "allowance was used up" in two["opened_edge"]["reason"]
    assert two["check_work"]["newton_iterations"] == 1020
    assert "did not converge" in two["note"]


@pytest.mark.parametrize("error,text", [
    (viscous._BudgetUsedUp(), "its work limit of 1000 Newton iterations was used up"),
    (np.linalg.LinAlgError("Singular matrix"), "a linear system of this route is singular (Singular matrix)"),
    (viscous.cp.WakeGroundError("The wake touches the ground."), "The wake touches the ground."),
])
def test_a_stopped_check_leaves_a_record_and_a_note(monkeypatch, error, text):
    """A check that stops at its second seed says so: the reason of the stop, the route and the work."""
    setup, row = _stub_counted_routes(monkeypatch, 0, 30)
    cold = viscous._cold_solve

    def stop(seed_setup, *args, **kwargs):
        if seed_setup.sys.alpha == 6.0:
            raise error
        return cold(seed_setup, *args, **kwargs)

    monkeypatch.setattr(viscous, "_cold_solve", stop)
    viscous._two_solution_check(setup, row, None, np.zeros((3, 2)), 1e6, 1e-6, 50, {}, None, StopRules(), {})
    assert row["details"] == {"two_solution_check": {
        "stopped": text, "route": "warm start from 6 deg", "newton_iterations": 30, "linear_solves": 0,
        "newton_solves": 0}}
    assert row["reason"] == (f"converged; not fully checked for a second converged solution: the check stopped at the "
                             f"warm start from 6 deg: {text}")


@pytest.mark.parametrize("budget,cut", [(10, True), (WORK_BUDGET, False)])
def test_a_limit_that_cuts_the_last_route_is_recorded(monkeypatch, budget, cut):
    """The work limit can cut the last solve of the check without a further attempt. The check is not complete.

    At 1 deg the only seed is 0 deg. With a work budget of 10 the limit of the check is 40 iterations,
    below the 50 iterations of one solve. A solve that fails at its own limit leaves no record.
    """
    setup, row = _stub_counted_routes(monkeypatch, 0, 0)
    monkeypatch.undo()
    layout = setup.sys.layout
    setup.sys.alpha = row["alpha"] = 1.0
    monkeypatch.setattr(viscous, "prepare_case", lambda body, angle, re, **kw: SimpleNamespace(
        sys=SimpleNamespace(alpha=angle, nodes_ref=np.zeros((3, 2)), layout=layout)))
    monkeypatch.setattr(viscous, "_cold_solve", lambda *args, **kwargs: SimpleNamespace(converged=True, state=None))
    monkeypatch.setattr(viscous, "warm_state", lambda *args: None)
    monkeypatch.setattr(vii, "newton_solve", lambda setups, states, *, max_iter, **kwargs: [
        vii.NewtonResult(None, None, False, max_iter, 1.0, "no convergence", max_iter, "max_iter")])
    viscous._two_solution_check(setup, row, None, np.zeros((3, 2)), 1e6, 1e-6, 50, {}, None,
                                StopRules(work_budget=budget), {})
    if cut:
        check = row["details"]["two_solution_check"]
        assert check["stopped"] == "its work limit of 40 Newton iterations was used up"
        assert check["route"] == "warm start from 0 deg" and check["newton_iterations"] == 40
        assert "not fully checked for a second converged solution" in row["reason"]
    else:
        assert "details" not in row and row["reason"] == "converged"


def test_agent_work_estimate_reserves_the_restart_check(monkeypatch):
    """A restarted row is checked again, so the estimate reserves two check limits per angle."""
    max_iter = 50
    n_panels = 160
    warm = ((1 << (viscous.SUBSTEP_DEPTH + 1)) - 1) * max_iter
    check_limit = viscous.two_solution_work_limit(
        max_iter, StopRules(work_budget=WORK_BUDGET))
    iterations = (WORK_BUDGET + min(warm, WORK_BUDGET)) + 2 * check_limit
    size = 3 * (n_panels + 1 + tools._AIRFOIL_WAKE_PANELS + 1)
    per_angle = iterations * (1 + vii.LM_TRIALS) * tools._lu_work(size)
    estimate = math.ceil(per_angle)
    monkeypatch.setattr(tools, "MAX_AIRFOIL_CALL_WORK", estimate)
    tools._check_airfoil_work(1, max_iter, n_panels, sharp=True)
    monkeypatch.setattr(tools, "MAX_AIRFOIL_CALL_WORK", estimate - 1)
    with pytest.raises(InputError, match=str(estimate)):
        tools._check_airfoil_work(1, max_iter, n_panels, sharp=True)
