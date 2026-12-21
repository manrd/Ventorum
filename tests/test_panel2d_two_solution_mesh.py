"""F2 regression: the two-solution check compares solutions on one mesh."""

import warnings

import pytest

from ventorum.airfoil import airfoil
from ventorum.panel2d import coupling as cp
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
    loads differ only by the mesh change (dCl 1.64e-4 and 9.74e-4).
    """
    r = _solve(_sharp("0012", panels), [0.0, 2.0, 4.0, 6.0], 1e6)
    assert r.converged[-1]
    det = r.details[-1]
    assert "two_solutions" not in det
    assert "two converged solutions" not in r.reason[-1]
