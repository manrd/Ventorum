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
    must run on the target section for it.
    """
    shape = _sharp("4412", 60)
    target = shape.with_flap(x_hinge=0.75, deflection=5.0)
    target_coords = np.asarray(target.coords)
    calls = []
    original = viscous._two_solution_check

    def spy(setup, row, warm_from, body, re, tol, max_iter, kw, bk, rules, cache):
        coords = np.asarray(getattr(body, "coords", body), dtype=float)
        calls.append((float(row["alpha"]), np.allclose(coords, target_coords), kw.get("reference")))
        return original(setup, row, warm_from, body, re, tol, max_iter, kw, bk, rules, cache)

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
