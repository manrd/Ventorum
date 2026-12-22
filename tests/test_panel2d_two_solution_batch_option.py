"""The batch solver keeps the two-solution check option on restarted rows."""

from types import SimpleNamespace

import numpy as np

from ventorum.airfoil import airfoil
from ventorum.panel2d import viscous
from ventorum.panel2d import viscous_batch
from ventorum.panel2d.viscous import StopRules
from ventorum.panel2d.viscous_batch import ViscousCase, solve_viscous_batch


def _row(alpha, coords, wake_theta, cl):
    row = viscous._failed_row(alpha, coords, "converged")
    row.update(
        Cl=cl, Cl_circulation=cl, Cl_pressure=cl, Cd=0.01, Cd_friction=0.004, Cd_pressure=0.006,
        Cm=-0.01, converged=True, iterations=1, residual=0.0, newton_iterations=1,
        linear_solves=1, newton_solves=1, load_suitability={},
        wake={"x": np.zeros((len(wake_theta), 2)), "theta": wake_theta,
              "H": np.full(len(wake_theta), 2.0), "ue": np.ones(len(wake_theta))},
    )
    return row


def _sawtooth_rows(coords):
    saw = 5e-3 * (1.0 + 0.25 * (-1.0) ** np.arange(30))
    smooth = np.linspace(5e-3, 4e-3, 30)
    old = _row(2.0, coords, saw, 0.2)
    new = _row(2.0, coords, smooth, 0.19)
    new["details"] = {"near_wake": {}}
    smooth_row = _row(0.0, coords, smooth, 0.0)
    return {0.0: smooth_row, 2.0: old}, new


class _Res:
    converged = True
    state = object()


def _record_check_calls(monkeypatch):
    calls = []
    original = viscous._two_solution_check

    def spy(setup, row, warm_from, body, re, tol, max_iter, kw, bk, rules, cache):
        calls.append(dict(cache))
        if not cache.get("detect_two_solutions", True):
            return original(setup, row, warm_from, body, re, tol, max_iter, kw, bk, rules, cache)

    monkeypatch.setattr(viscous, "_two_solution_check", spy)
    return calls


def test_cpu_sequence_restart_keeps_the_check_option_off(monkeypatch):
    coords = airfoil("0012", n_points=41).coords
    rows, new_row = _sawtooth_rows(coords)
    calls = _record_check_calls(monkeypatch)
    monkeypatch.setattr(viscous, "_solve_angle", lambda body, a, *args, **kwargs: (rows[a], object()))
    monkeypatch.setattr(viscous, "_warm_path", lambda *args, **kwargs: (object(), _Res()))
    monkeypatch.setattr(viscous, "row_from_result", lambda setup, res, alpha: new_row)
    plan = {
        "case": SimpleNamespace(Re=1e6, tol=1e-6, max_iter=50),
        "body": coords, "kw": {}, "rules": StopRules(), "up": [0.0, 2.0], "dn": [],
        "cache": {"detect_two_solutions": False},
    }
    result = viscous_batch._cpu_sequence(plan)
    assert result[2.0]["Cl"] == new_row["Cl"]
    assert calls == [{"detect_two_solutions": False}]


def test_batch_restart_keeps_the_check_option_off(monkeypatch):
    coords = airfoil("0012", n_points=41).coords
    rows, new_row = _sawtooth_rows(coords)
    calls = _record_check_calls(monkeypatch)
    filled = []

    def fake_pass(items, bk, upward):
        if not filled:
            for plan, _alpha in items:
                plan["rows"].update(rows)
                plan["states"][0.0] = object()
                filled.append(True)
                break

    monkeypatch.setattr(viscous_batch, "_pass", fake_pass)
    monkeypatch.setattr(viscous, "_warm_path", lambda *args, **kwargs: (object(), _Res()))
    monkeypatch.setattr(viscous, "row_from_result", lambda setup, res, alpha: new_row)
    cases = [ViscousCase(coords, alpha, 2e6, check_two_solutions=False) for alpha in (0.0, 2.0)]
    out = solve_viscous_batch(cases, device="cpu", dtype="float64")
    assert out[1].Cl == new_row["Cl"]
    assert len(calls) == 1 and calls[0]["detect_two_solutions"] is False
    assert "two_solutions" not in out[1].details
