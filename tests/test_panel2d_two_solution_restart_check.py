"""F10 regression: a row replaced by restart_false_branches is checked again."""

import numpy as np

from ventorum.panel2d import viscous


def test_restart_false_branches_checks_the_replacement_row(monkeypatch):
    saw = 5e-3 * (1.0 + 0.25 * (-1.0) ** np.arange(30))
    smooth = np.linspace(5e-3, 4e-3, 30)
    old_row = {"alpha": 2.0, "converged": True, "wake": {"theta": saw}, "reason": "converged",
               "Cl": 0.2, "Cd": 0.01, "Cm": 0.0, "load_suitability": {}, "newton_iterations": 1,
               "linear_solves": 1, "newton_solves": 1, "_warm_from": None,
               "details": {"two_solutions": {"trust_rating": "UNRELIABLE"}}}
    new_row = {"alpha": 2.0, "converged": True, "wake": {"theta": smooth}, "reason": "converged",
               "Cl": 0.19, "Cd": 0.01, "Cm": 0.0, "load_suitability": {}, "newton_iterations": 1,
               "linear_solves": 1, "newton_solves": 1, "_warm_from": None}
    rows = {0.0: {"alpha": 0.0, "converged": True, "wake": {"theta": smooth}, "reason": "converged",
                  "Cl": 0.0, "Cd": 0.01, "Cm": 0.0, "load_suitability": {},
                  "newton_iterations": 1, "linear_solves": 1, "newton_solves": 1, "_warm_from": None},
            2.0: old_row}
    new_setup = object()
    calls = []

    class Res:
        converged = True
        state = object()

    monkeypatch.setattr(viscous, "_warm_path", lambda *a, **k: (new_setup, Res()))
    monkeypatch.setattr(viscous, "row_from_result", lambda setup, res, alpha: {
        **new_row, "details": {"near_wake": {}}})
    monkeypatch.setattr(viscous, "_two_solution_check",
                        lambda *args, **kwargs: calls.append((args, kwargs)))
    states = {0.0: (object(), object())}
    viscous.restart_false_branches(rows, states, np.zeros((3, 2)), 1e6, 1e-6, 50, {})
    assert len(calls) == 1
    args = calls[0][0]
    assert args[0] is new_setup
    assert args[1] is rows[2.0]
    assert args[2] == 0.0
    assert "two_solutions" not in rows[2.0]["details"]
