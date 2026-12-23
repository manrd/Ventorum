"""The two-solution check compares solutions on one mesh."""

import warnings
from types import SimpleNamespace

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


@pytest.mark.slow
@pytest.mark.parametrize("panels", [160, 240])
def test_edge_retry_mesh_pair_is_not_flagged_as_two_solutions(panels):
    """Closed NACA 0012, Re 1e6, 6 deg sweep: a bisection of the other route is not a second solution.

    The cold other route can bisect the last upper panel (161 to 162 or 241
    to 242 nodes), while the primary row stays on the input mesh. The two
    loads differ only by the mesh change (dCl 1.64e-4 and 9.74e-4). The
    check does not bisect, so all its routes stay on the primary mesh: no
    comparison is skipped.
    """
    r = _solve(_sharp("0012", panels), [0.0, 2.0, 4.0, 6.0], 1e6)
    assert r.converged[-1]
    assert set(r.details[-1]) == {"near_wake"}
    assert "two converged solutions" not in r.reason[-1]


def test_a_route_on_another_mesh_is_not_compared(monkeypatch):
    """The mesh guard: when a route returns another mesh, the check records the skip and gives no flag."""
    layout = SimpleNamespace(sharp=[True])
    setup = SimpleNamespace(sys=SimpleNamespace(alpha=8.0, nodes_ref=np.zeros((3, 2)), layout=layout))
    refined = SimpleNamespace(sys=SimpleNamespace(alpha=8.0, nodes_ref=np.zeros((4, 2)), layout=layout))
    row = {"alpha": 8.0, "converged": True, "Cl": 1.0, "Cd": 0.01, "Cm": -0.1, "reason": "converged"}
    monkeypatch.setattr(viscous, "_angle_probe", lambda *args, **kwargs: (
        refined, SimpleNamespace(converged=True, state=1.1)))
    monkeypatch.setattr(viscous, "row_from_result", lambda setup, res, alpha: {**row, "Cl": res.state})
    viscous._two_solution_check(setup, row, 6.0, np.zeros((3, 2)), 1e6, 1e-6, 50, {}, None,
                                viscous.StopRules(), {})
    assert row["details"] == {"two_solution_check": {"skipped": "the other solution is on another mesh",
                                                     "route": "cold start at the angle"}}
    assert row["reason"] == "converged"
