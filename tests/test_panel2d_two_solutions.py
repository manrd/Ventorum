"""Two converged solutions at a closed sharp trailing edge.

The parity tests pin the results and the work counters of the paths that the
two-solution check reads. The check adds diagnostic work only: it does not
change the returned solution, and its work is not part of the public counters.
"""

import warnings

import numpy as np
import pytest

from ventorum.airfoil import airfoil
from ventorum.panel2d import coupling as cp
from ventorum.panel2d.viscous import solve_viscous


@pytest.fixture(autouse=True)
def _empty_free_air_cache():
    """Start each solve with an empty free-air matrix cache (see test_panel2d_speed_parity)."""
    with cp._free_air_lock:
        cp._free_air.clear()
    yield


def _sharp(code, panels):
    """Return a closed sharp section with exactly *panels* panels."""
    return airfoil(code, n_points=panels + 1, closed_te=True).repanel(n_panels=panels)


def _solve(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return solve_viscous(*args, **kwargs)


def test_parity_single_sharp_angle():
    """Pin the loads and the work of one closed sharp solve (the high-lift branch)."""
    r = _solve(_sharp("4412", 160), 8.0, 1e6)
    assert r.converged
    assert r.Cl == 1.2382901469243826
    assert r.Cd == 0.013672135710005202
    assert r.Cm == -0.07818102724042776
    assert r.iterations == 19
    assert r.newton_iterations == 19
    assert r.linear_solves == 19
    assert r.newton_solves == 1


def test_parity_sweep_over_a_sharp_angle():
    """Pin every angle of a sweep that crosses a two-solution angle (the low-lift branch)."""
    r = _solve(_sharp("4412", 160), [0.0, 2.0, 4.0, 6.0, 8.0], 1e6)
    assert np.all(r.converged)
    np.testing.assert_array_equal(
        r.Cl, [0.46314057882320947, 0.6817672871010463, 0.8868492882398936, 1.046514036474691,
               1.146169032830874])
    np.testing.assert_array_equal(
        r.Cd, [0.007539691998892223, 0.0066243166483338665, 0.007576055437926896, 0.009149970481471214,
               0.012772085664397158])
    np.testing.assert_array_equal(
        r.Cm, [-0.09839816801732758, -0.09729329409750599, -0.09352280372667786, -0.08051230775948973,
               -0.05782101350472236])
    np.testing.assert_array_equal(r.iterations, [15, 33, 21, 16, 24])
    np.testing.assert_array_equal(r.newton_iterations, [15, 33, 21, 16, 24])
    np.testing.assert_array_equal(r.linear_solves, [15, 41, 21, 16, 24])
    np.testing.assert_array_equal(r.newton_solves, [1, 2, 2, 1, 1])


def test_parity_blunt_trailing_edge():
    """Pin the loads, the work and the reason of an open trailing edge (its path must not change)."""
    r = _solve(airfoil("0012", n_points=161), 4.0, 1e6)
    assert r.converged
    assert r.Cl == 0.41293573294387065
    assert r.Cd == 0.007694938973062478
    assert r.Cm == 0.008703548454803967
    assert r.iterations == 15
    assert r.newton_iterations == 15
    assert r.linear_solves == 15
    assert r.newton_solves == 1
    assert r.reason == "converged"


def test_parity_single_solution_sharp_angle():
    """Pin a closed sharp angle whose result is one solution (it must not be flagged)."""
    r = _solve(_sharp("0012", 160), 2.0, 1e6)
    assert r.converged
    assert r.Cl == 0.2026488131715414
    assert r.Cd == 0.006415494246297473
    assert r.Cm == 0.005105764842624615
    assert r.iterations == 20
    assert r.newton_iterations == 20
    assert r.linear_solves == 20
    assert r.newton_solves == 2
