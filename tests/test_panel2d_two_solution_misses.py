"""Tests of missed second solutions at closed sharp trailing edges of the 2D viscous solve."""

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


@pytest.mark.parametrize("alpha,warm_from,seeds", [
    (8.0, None, [7.0, 6.0, 5.0, 4.0]),
    # The previous angle of a sweep is a seed too, once.
    (8.0, 2.0, [7.0, 6.0, 5.0, 4.0, 2.0]),
    (8.0, 6.0, [7.0, 6.0, 5.0, 4.0]),
    # A step to 0 deg or below gives the 0 deg seed, once.
    (4.0, None, [3.0, 2.0, 1.0, 0.0]),
    (2.0, None, [1.0, 0.0]),
    (2.5, 0.0, [1.5, 0.5, 0.0]),
    (0.5, None, [0.0]),
])
def test_seed_window_ends_at_0_deg(alpha, warm_from, seeds):
    """The seeds lie 1 to 4 deg below a positive angle, nearest first, and not below 0 deg."""
    assert viscous._two_solution_seed_angles(alpha, warm_from) == seeds


@pytest.mark.slow
def test_missed_0012_160_re5e5_8deg_single_is_flagged():
    """The 3 deg seed (5 deg) reaches the second solution (Cl = 0.944352)."""
    r = _solve(_sharp("0012", 160), 8.0, 5e5)
    assert r.converged
    assert r.Cl == pytest.approx(0.9026965197289827, rel=1e-9)
    two = r.details["two_solutions"]
    assert two["trust_rating"] == "UNRELIABLE"
    assert two["selected_route"] == "cold start at the angle"
    assert two["check_work"]["route"] == "warm start from 5 deg"
    assert two["other"]["Cl"] == pytest.approx(0.9443515633177179, rel=1e-8)


@pytest.mark.slow
def test_missed_4412_160_re3e6_10deg_single_is_flagged():
    """The 3 deg seed (7 deg) reaches the second solution (Cl = 1.330688)."""
    r = _solve(_sharp("4412", 160), 10.0, 3e6)
    assert r.converged
    assert r.Cl == pytest.approx(1.4293150856642292, rel=1e-9)
    two = r.details["two_solutions"]
    assert two["trust_rating"] == "UNRELIABLE"
    assert two["selected_route"] == "cold start at the angle"
    assert two["check_work"]["route"] == "warm start from 7 deg"
    assert two["other"]["Cl"] == pytest.approx(1.3306877389648624, rel=1e-8)


@pytest.mark.slow
def test_missed_4412_160_re1e6_10deg_sweep_is_flagged_by_a_warm_seed():
    """The sweep also tries the warm seeds below the angle (8 deg seed, Cl = 1.359419)."""
    r = _solve(_sharp("4412", 160), [0.0, 2.0, 4.0, 6.0, 8.0, 10.0], 1e6)
    assert r.converged[-1]
    assert r.Cl[-1] == pytest.approx(1.2443677943445046, rel=1e-9)
    two = r.details[-1]["two_solutions"]
    assert two["trust_rating"] == "UNRELIABLE"
    assert two["selected_route"] == "warm start from 8 deg"
    assert two["check_work"]["route"] == "warm start from 8 deg"
    assert two["other"]["Cl"] == pytest.approx(1.359419113542123, rel=1e-8)


@pytest.mark.slow
def test_missed_2412_160_re5e5_4deg_single_is_flagged_by_the_zero_deg_seed():
    """The 4 deg window includes the 0 deg seed (Cl = 0.765986)."""
    r = _solve(_sharp("2412", 160), 4.0, 5e5)
    assert r.converged
    assert r.Cl == pytest.approx(0.7181745423638192, rel=1e-9)
    two = r.details["two_solutions"]
    assert two["trust_rating"] == "UNRELIABLE"
    assert two["selected_route"] == "cold start at the angle"
    assert two["check_work"]["route"] == "warm start from 0 deg"
    assert two["other"]["Cl"] == pytest.approx(0.7659862694710339, rel=1e-8)
