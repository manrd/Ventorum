"""F6 regression: the check work is bounded by the allowance the agent estimate reserves."""

from types import SimpleNamespace

import numpy as np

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
