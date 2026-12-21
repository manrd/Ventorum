"""F8 regression: the two-solution comparison limit scales with the Newton tolerance."""

import warnings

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


def test_two_solution_tolerance_scales_with_the_newton_tolerance():
    assert viscous.two_solution_tolerance(1e-6) == viscous.TWO_SOLUTION_TOL
    assert viscous.two_solution_tolerance(1e-8) == viscous.TWO_SOLUTION_TOL
    assert viscous.two_solution_tolerance(1e-4) == pytest.approx(0.01, rel=0.0)


@pytest.mark.slow
def test_loose_newton_tolerance_scales_the_comparison_limit():
    """Closed NACA 2412, 160 panels, Re 5e5, 6 deg: dCl = 8.8e-4 is one solution at tol 1e-4."""
    r = _solve(_sharp("2412", 160), 6.0, 5e5, tol=1e-4)
    assert r.converged
    assert "two_solutions" not in r.details
    assert "two converged solutions" not in r.reason


@pytest.mark.slow
def test_loose_newton_tolerance_records_the_scaled_tolerance():
    """Closed NACA 4412, 160 panels, Re 1e6, 8 deg at tol 1e-4 keeps the UNRELIABLE flag."""
    r = _solve(_sharp("4412", 160), 8.0, 1e6, tol=1e-4)
    assert r.converged
    two = r.details["two_solutions"]
    assert two["trust_rating"] == "UNRELIABLE"
    assert two["tolerance"] == pytest.approx(0.01, rel=0.0)
