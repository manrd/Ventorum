"""The comparison limit of the two-solution check: the Newton tolerance and the precision."""

import warnings

import numpy as np
import pytest
from parity_platform import on_recording_platform
from test_panel2d_two_solutions import _RECORDED_PLATFORM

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


def test_two_solution_limit_follows_the_precision_and_not_the_newton_tolerance():
    """The limit is 1e-4 in float64 and 100 times the float32 tolerance floor (2e-4) in float32.

    A looser Newton tolerance does not raise it: the check is refused.
    """
    import torch

    from ventorum.panel2d import vii

    for dtype in (None, np.float64, torch.float64):
        assert viscous.two_solution_tolerance(dtype) == viscous.TWO_SOLUTION_TOL == 1e-4
    for dtype in (np.float32, torch.float32):
        assert viscous.two_solution_tolerance(dtype) == 100.0 * vii.FLOAT32_TOL_FLOOR == pytest.approx(2e-4)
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


class _State:
    """State of a stub solve: only its lift coefficient [-]."""

    def __init__(self, cl):
        self.cl = cl

    def copy(self):
        return _State(self.cl)


def _stub_routes(monkeypatch, cl_of_seed, stalls=None, seed_stalls=None, primary=0.9026):
    """Replace the solves of the check: the warm start from each seed angle [deg] gives the Cl of *cl_of_seed*.

    *stalls* gives the largest residual [-] of the seeds whose solve at the angle stops above the tolerance;
    a second solve from that state converges. *seed_stalls* gives the same for the solve at the seed angle
    itself. Return the arguments of a check of a cold row at 8 deg with the Cl *primary*, the list of the
    seed angles that the check solves, and the tolerances of the solves at the angle.
    """
    from types import SimpleNamespace

    stalls, seed_stalls = stalls or {}, seed_stalls or {}
    layout = SimpleNamespace(sharp=[True])
    setup = SimpleNamespace(sys=SimpleNamespace(alpha=8.0, nodes_ref=np.zeros((3, 2)), layout=layout))
    row = {"alpha": 8.0, "converged": True, "Cl": primary, "Cd": 0.015, "Cm": -0.003, "reason": "converged"}
    solved, tolerances = [], []

    def prepare(body, angle, re, **kw):
        solved.append(angle)
        return SimpleNamespace(sys=SimpleNamespace(alpha=angle, nodes_ref=np.zeros((3, 2)), layout=layout))

    def solve(setup, start, tol, *args, **kwargs):
        tolerances.append(tol)
        if isinstance(start, _State):
            return SimpleNamespace(converged=True, state=start, residual=0.5 * tol, reason="converged")
        residual = stalls.get(start)
        return SimpleNamespace(converged=residual is None, state=_State(cl_of_seed[start]), reason="stub",
                               residual=0.5 * tol if residual is None else residual)

    def loads(setup, res, alpha):
        return {"alpha": alpha, "converged": True, "Cl": res.state.cl, "Cd": 0.015, "Cm": -0.003,
                "reason": res.reason}

    monkeypatch.setattr(viscous, "prepare_case", prepare)
    monkeypatch.setattr(viscous, "_cold_solve", lambda setup, *a, **k: SimpleNamespace(
        converged=setup.sys.alpha not in seed_stalls, state=setup.sys.alpha,
        residual=seed_stalls.get(setup.sys.alpha, 5e-7)))
    monkeypatch.setattr(viscous, "warm_state", lambda setup, seed_setup, state: state)
    monkeypatch.setattr(viscous, "_solve_one", solve)
    monkeypatch.setattr(viscous, "row_from_result", loads)
    monkeypatch.setattr(viscous, "_opened_edge_solve", lambda *a, **k: None)
    return setup, row, solved, tolerances


def _torch_backend(precision):
    import torch

    return {"xp": torch, "device": torch.device("cpu"), "dtype": getattr(torch, precision)}


@pytest.mark.parametrize("precision,seeds,rating", [("float64", [7.0], "MODERATE"),
                                                    ("float32", [7.0, 6.0, 5.0], "UNRELIABLE")])
def test_a_float32_round_off_split_does_not_end_the_search(monkeypatch, precision, seeds, rating):
    """In float32 a seed that differs by 1.2e-4 gives the same solution: the check tries the next seeds.

    The values are those of closed NACA 0012, 160 panels, Re 5e5, 8 deg: the 7 deg seed differs by
    1.2e-4 in Cl at the float32 tolerance floor, and the 5 deg seed reaches the second solution.
    In float64 a difference of 1.2e-4 is above the limit.
    """
    setup, row, solved, _ = _stub_routes(monkeypatch, {7.0: 0.90272, 6.0: 0.9026, 5.0: 0.94435, 4.0: 0.94435})
    bk = _torch_backend(precision)
    viscous._two_solution_check(setup, row, None, np.zeros((3, 2)), 5e5, 1e-6, 50, {}, bk,
                                viscous.StopRules(), {})
    two = row["details"]["two_solutions"]
    assert solved == seeds
    assert two["check_work"]["route"] == f"warm start from {seeds[-1]:g} deg"
    assert two["trust_rating"] == rating
    assert two["tolerance"] == viscous.two_solution_tolerance(bk["dtype"])


def test_a_stalled_float32_route_is_solved_on_with_a_larger_tolerance(monkeypatch):
    """A float32 route that stalls near the tolerance floor still shows its solution.

    The 7 deg route stalls at 2.7e-6 and is the primary solution to 5e-4, inside the larger limit of
    such a route. The 6 deg route stops at 2e-5: it is no solution and is not solved on. The 5 deg
    route stalls at 2.7e-6 at the second solution. Its seed stalled too: it is a start value only. The
    second solve of a stalled route uses three times the floor, and its limit stays 100 times its
    tolerance.
    """
    from ventorum.panel2d import vii

    cl = {7.0: 0.9031, 6.0: 0.7, 5.0: 0.94435, 4.0: 0.94435}
    stalls = {7.0: 2.7e-6, 6.0: 2e-5, 5.0: 2.7e-6}
    setup, row, solved, tolerances = _stub_routes(monkeypatch, cl, stalls, {5.0: 3.1e-6})
    viscous._two_solution_check(setup, row, None, np.zeros((3, 2)), 5e5, 1e-6, 50, {}, _torch_backend("float32"),
                                viscous.StopRules(), {})
    larger = 3.0 * vii.FLOAT32_TOL_FLOOR
    assert solved == [7.0, 6.0, 5.0]
    assert tolerances == [1e-6, larger, 1e-6, 1e-6, larger]
    two = row["details"]["two_solutions"]
    assert two["trust_rating"] == "UNRELIABLE"
    assert two["check_work"]["route"] == "warm start from 5 deg"
    assert two["tolerance"] == pytest.approx(100.0 * larger) == pytest.approx(6e-4)
    assert "stalled at a largest residual of 2.7e-06" in two["other"]["reason"]
    # In float64 a solve that stops above its tolerance is no solution and no start value, however
    # small its residual is.
    setup, row, solved, tolerances = _stub_routes(monkeypatch, cl, {k: 2.7e-6 for k in cl}, {5.0: 3.1e-6})
    viscous._two_solution_check(setup, row, None, np.zeros((3, 2)), 5e5, 1e-6, 50, {}, _torch_backend("float64"),
                                viscous.StopRules(), {})
    assert solved == [7.0, 6.0, 5.0, 4.0] and tolerances == [1e-6] * 3
    assert "details" not in row


@pytest.mark.slow
@pytest.mark.parametrize("device,code,re,alpha,pair", [
    ("cpu", "4412", 1e6, 2.0, (0.6817673, 0.6926787)),
    pytest.param("cuda", "0012", 5e5, 8.0, (0.9026965, 0.9443516), marks=pytest.mark.gpu),
])
def test_float32_batch_finds_the_pair_of_solutions_of_float64(device, code, re, alpha, pair):
    """A float32 batch solve (closed section, 160 panels) finds the *pair* of Cl [-] that float64 gives.

    CPU, NACA 4412: on the recording platform the 1 deg seed fails, and the solve from the 0 deg seed
    stalls at the second solution with a residual of 2.0e-6, just above the tolerance floor of 2e-6.
    On a second platform the 1 deg seed reaches the second solution.

    CUDA, NACA 0012: the 7 deg seed agrees with the primary solution to 1.2e-4 in Cl (the float32
    round-off at the tolerance floor). It counted as a second solution, the check stopped there and
    gave MODERATE with a spread of 1.2e-4. The solve from the 5 deg seed stalls at the second solution
    with a residual of about 2.7e-6.

    A float32 solve ends just below the floor, or it stalls above it. So another platform can give no
    result or no pair for a case, and the test is then skipped. A pair must be the one of float64 on
    each platform.
    """
    import torch

    from ventorum.panel2d.viscous_batch import ViscousCase, solve_viscous_batch

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = solve_viscous_batch([ViscousCase(_sharp(code, 160), alpha, re)], device=device, dtype="float32")[0]
    if not (r.converged and "two_solutions" in r.details) and not on_recording_platform(_RECORDED_PLATFORM):
        pytest.skip("the float32 round-off of this platform gives no converged pair at this angle")
    assert r.converged and "Float32 tolerance floor" in r.reason
    two = r.details["two_solutions"]
    # 100 times the tolerance of the route: the floor, or the larger tolerance of a stalled route.
    assert round(two["tolerance"], 6) in (2e-4, 6e-4)
    assert two["trust_rating"] == "UNRELIABLE"
    # The first solution of NACA 0012 is ill-conditioned: float32 moves it by 1e-4 to 2e-4.
    assert sorted((r.Cl, two["other"]["Cl"])) == pytest.approx(pair, abs=5e-4)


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
