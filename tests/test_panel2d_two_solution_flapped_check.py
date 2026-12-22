"""solve_viscous_flapped checks the final row of the deflection continuation on the target section."""

import warnings

import numpy as np
import pytest

from ventorum.airfoil import airfoil
from ventorum.panel2d import coupling as cp
from ventorum.panel2d import viscous
from ventorum.panel2d.viscous import TransitionResolutionWarning, solve_viscous_flapped


@pytest.fixture(autouse=True)
def _empty_free_air_cache():
    with cp._free_air_lock:
        cp._free_air.clear()
    yield


def _sharp(code, panels):
    return airfoil(code, n_points=panels + 1, closed_te=True).repanel(n_panels=panels)


@pytest.mark.slow
def test_flapped_continuation_final_row_is_checked(monkeypatch):
    """Closed NACA 4412, 60 panels, deflection 5 deg, sweep [0, 4]: the 0 deg row is checked.

    The row at 0 deg comes from _continue_deflection on the target
    (deflected) section, not from the zero-deflection finish_angle. The check
    must run on the target section for it, and it names the start route of
    this row. The row at 0 deg deflection only starts the continuation: its
    result is not used, so it is not checked. The row at 4 deg is a warm
    start from 0 deg.
    """
    shape = _sharp("4412", 60)
    target = shape.with_flap(x_hinge=0.75, deflection=5.0)
    target_coords = np.asarray(target.coords)
    calls = []
    original = viscous._two_solution_check

    def spy(setup, row, warm_from, body, re, tol, max_iter, kw, bk, rules, cache, start_route=None):
        coords = np.asarray(getattr(body, "coords", body), dtype=float)
        calls.append((float(row["alpha"]), np.allclose(coords, target_coords), kw.get("reference")))
        checked.append((float(row["alpha"]), calls[-1][1], cache["detect_two_solutions"], warm_from, start_route))
        return original(setup, row, warm_from, body, re, tol, max_iter, kw, bk, rules, cache, start_route)

    checked = []
    monkeypatch.setattr(viscous, "_two_solution_check", spy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", TransitionResolutionWarning)
        warnings.simplefilter("ignore", UserWarning)
        res = solve_viscous_flapped(shape, [0.0, 4.0], 1e6, x_hinge=0.75, deflection_deg=5.0)
    assert res.converged[0] and res.converged[1]
    assert res.details[0]["reached_deflection"] == pytest.approx(5.0)
    assert any(alpha == 0.0 and on_target for alpha, on_target, _ in calls), calls
    # Every check of the flapped solve keeps the reference geometry of the
    # undeflected target section in its case settings.
    assert all(reference == target.reference for _, _, reference in calls), calls
    assert checked == [(0.0, False, False, None, None),
                       (0.0, True, True, None, "flap deflection continuation from 0 to 5 deg"),
                       (4.0, True, True, 0.0, None)]


def test_flapped_solve_at_zero_deflection_checks_its_only_row(monkeypatch):
    """At a zero deflection the first row is the result: it is checked once, as a cold start."""
    checked = []
    monkeypatch.setattr(viscous, "_two_solution_check", lambda *args, start_route=None: checked.append(
        (float(args[1]["alpha"]), args[2], args[10]["detect_two_solutions"], start_route)))
    res = solve_viscous_flapped(_sharp("0012", 60), 0.0, 1e6, x_hinge=0.75, deflection_deg=0.0)
    assert res.converged
    assert checked == [(0.0, None, True, None)]


@pytest.mark.slow
def test_flagged_continuation_row_does_not_claim_a_cold_start():
    """Closed NACA 2412, 100 panels, flap 5 deg, Re 1e6, 4 deg: the flag names the deflection continuation.

    The continuation gives Cl = 0.7878. A cold start at the angle gives the other solution, Cl = 0.9359.
    The flag said that the result keeps the solution of the cold start at the angle.
    """
    shape = _sharp("2412", 100)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", TransitionResolutionWarning)
        warnings.simplefilter("ignore", UserWarning)
        res = solve_viscous_flapped(shape, 4.0, 1e6, x_hinge=0.75, deflection_deg=5.0)
        cold = viscous.solve_viscous(shape.with_flap(x_hinge=0.75, deflection=5.0), 4.0, 1e6,
                                     check_two_solutions=False)
    assert res.converged and cold.converged
    assert res.Cl == pytest.approx(0.787828, abs=1e-5)
    two = res.details["two_solutions"]
    assert two["selected_route"] == "flap deflection continuation from 0 to 5 deg"
    assert two["other"]["Cl"] == pytest.approx(cold.Cl, abs=1e-6)
    assert abs(cold.Cl - res.Cl) > 0.1
    assert "The result keeps the solution of the flap deflection continuation from 0 to 5 deg." in res.reason


def test_flag_of_a_continuation_row_names_its_start_route(monkeypatch):
    """The flag names the deflection continuation, and the opened section names its own cold start.

    The row came from neither a cold start nor a warm start in the angle, but the flag said "cold start
    at the angle". The opened section does start cold: it does not repeat the deflection path.
    """
    from types import SimpleNamespace

    shape = _sharp("0012", 40)
    setup = SimpleNamespace(sys=SimpleNamespace(alpha=8.0, nodes_ref=shape.coords,
                                                layout=SimpleNamespace(sharp=[True])))
    row = {"alpha": 8.0, "converged": True, "Cl": 1.0, "Cd": 0.01, "Cm": -0.1, "reason": "converged"}
    monkeypatch.setattr(viscous, "prepare_case", lambda *args, **kwargs: setup)
    monkeypatch.setattr(viscous, "_cold_solve", lambda *args, **kwargs: SimpleNamespace(converged=True, state=None))
    monkeypatch.setattr(viscous, "warm_state", lambda *args: None)
    monkeypatch.setattr(viscous, "_solve_one", lambda *args, **kwargs: SimpleNamespace(converged=True, state=1.1))
    monkeypatch.setattr(viscous, "row_from_result", lambda setup, res, alpha: {**row, "Cl": res.state})
    monkeypatch.setattr(viscous, "_cold_path", lambda *args, **kwargs: (setup, SimpleNamespace(
        converged=True, state=1.02)))
    route = "flap deflection continuation from 0 to 5 deg"
    viscous._two_solution_check(setup, row, None, shape.coords, 1e6, 1e-6, 50, {}, None, viscous.StopRules(), {},
                                start_route=route)
    two = row["details"]["two_solutions"]
    assert two["selected_route"] == route
    assert f"{route}: Cl = 1," in two["note"] and f"The result keeps the solution of the {route}." in two["note"]
    assert "cold start at the angle: Cl" not in two["note"]
    assert two["opened_edge"]["route"] == "cold start at the angle"
