"""The two-solution check refuses a Newton tolerance that is too large for its fixed limit."""

import warnings

import numpy as np
import pytest

from ventorum.airfoil import airfoil
from ventorum.panel2d import coupling as cp
from ventorum.panel2d import viscous
from ventorum.panel2d.viscous import TransitionResolutionWarning, solve_viscous


@pytest.fixture(autouse=True)
def _empty_free_air_cache():
    with cp._free_air_lock:
        cp._free_air.clear()
    yield


def _sharp(code, panels):
    return airfoil(code, n_points=panels + 1, closed_te=True).repanel(n_panels=panels)


def _solve(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"solve_viscous: alpha = .* deg: two converged solutions",
            category=UserWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message=r"solve_viscous: transition resolution: ",
            category=TransitionResolutionWarning,
        )
        return solve_viscous(*args, **kwargs)


def test_two_solution_tolerance_does_not_scale_with_the_newton_tolerance():
    assert viscous.two_solution_tolerance(1e-6) == viscous.TWO_SOLUTION_TOL
    assert viscous.two_solution_tolerance(1e-8) == viscous.TWO_SOLUTION_TOL
    assert viscous.two_solution_tolerance(1e-4) == viscous.TWO_SOLUTION_TOL
    assert viscous.two_solution_check_allowed(1e-6)
    assert viscous.two_solution_check_allowed(1e-8)
    assert not viscous.two_solution_check_allowed(1e-4)


def test_loose_newton_tolerance_skips_the_check_routes(monkeypatch):
    from types import SimpleNamespace

    setup = SimpleNamespace(sys=SimpleNamespace(
        alpha=4.0, nodes_ref=np.zeros((3, 2)), layout=SimpleNamespace(sharp=[True])))
    row = {"alpha": 4.0, "converged": True, "Cl": 0.5, "Cd": 0.01, "Cm": 0.0, "reason": "converged"}
    calls = []
    failed = SimpleNamespace(converged=False, reason="stopped")
    monkeypatch.setattr(viscous, "_angle_probe", lambda *a, **k: (calls.append("probe"), None)[1])
    monkeypatch.setattr(viscous, "_cold_path", lambda *a, **k: (calls.append("cold"), (setup, failed))[1])
    monkeypatch.setattr(viscous, "prepare_case", lambda *a, **k: calls.append("prepare"))
    viscous._two_solution_check(setup, row, 4.0, np.zeros((3, 2)), 1e6, 1e-4, 50, {}, None,
                                viscous.StopRules(), {})
    assert calls == []


@pytest.mark.slow
def test_loose_newton_tolerance_notes_that_the_check_was_not_run():
    """Closed NACA 2412, 160 panels, Re 5e5, 6 deg at tol 1e-4: the check is refused with a note."""
    r = _solve(_sharp("2412", 160), 6.0, 5e5, tol=1e-4)
    assert r.converged
    assert "two_solutions" not in r.details
    assert "two converged solutions" not in r.reason
    assert "not checked for a second converged solution" in r.reason
    assert "Newton tolerance is too large" in r.reason


@pytest.mark.slow
def test_loose_newton_tolerance_does_not_flag_a_wide_pair():
    """Closed NACA 4412, 160 panels, Re 1e6, 8 deg at tol 1e-4: no flag, a refusal note."""
    r = _solve(_sharp("4412", 160), 8.0, 1e6, tol=1e-4)
    assert r.converged
    assert "two_solutions" not in r.details
    assert "two converged solutions" not in r.reason
    assert "not checked for a second converged solution" in r.reason
    assert "Newton tolerance is too large" in r.reason


@pytest.mark.slow
def test_agent_airfoil_tool_runs_the_check_at_a_closed_sharp_edge():
    """The agent tool solves a closed sharp edge at tol 1e-6, so the check runs and reports its flag.

    With the check off the tool keeps tol 1e-4 and says that the angle was not checked. The two calls
    keep the same solution.
    """
    from ventorum.agent import call_tool

    coords = "\n".join(f"{x:.10f} {y:.10f}" for x, y in _sharp("4412", 160).coords)
    args = {"section": coords, "Re": 1e6, "alphas_deg": [8.0], "n_panels": 160}
    res = call_tool("ventorum_airfoil_polar", args)
    assert res["status"] == "success", res
    assert res["converged"] == [True] and res["options"]["tol"] == 1e-6
    text = " ".join(res["warnings"])
    assert "two converged solutions" in text and "Trust rating UNRELIABLE" in text
    assert "not checked for a second converged solution" not in text
    off = call_tool("ventorum_airfoil_polar", {**args, "check_two_solutions": False})
    assert off["converged"] == [True] and off["options"]["tol"] == 1e-4
    text = " ".join(off["warnings"])
    assert "two converged solutions" not in text
    assert "not checked for a second converged solution" in text
    assert off["Cl"][0] == pytest.approx(res["Cl"][0], abs=2e-5)
