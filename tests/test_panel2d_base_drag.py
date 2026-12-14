"""Check the pressure loss at a blunt trailing edge."""

import numpy as np
import pytest

from ventorum.airfoil import airfoil
from ventorum.panel2d import coupling, vii


@pytest.mark.slow
@pytest.mark.parametrize("closed, height", [(True, None), (False, None), (False, 1.0)])
def test_base_drag_in_both_drag_estimates(closed, height):
    """Add Hoerner's loss once to each estimate. Keep the wake join unchanged."""
    chord = 2.0  # m
    points = chord * airfoil("0012", closed_te=closed).repanel(n_panels=160).coords
    angle = 2.0  # deg
    system = coupling.build_coupling_system(points, angle, height=height, chord_ref=chord)
    setup = vii.CaseSetup(system, 1e6, 9.0, (1.0, 1.0))
    result = vii.newton_solve([setup], [vii.initial_state(setup)])[0]
    assert result.converged, result.reason
    out = vii.case_outputs(setup, result.state, result.ue)
    sy = 2 * out["wake_theta"][-1] / chord * out["wake_ue"][-1] ** ((out["wake_H"][-1] + 5) / 2)
    gap = (points[0, 1] - points[-1, 1]) / chord
    base = 0.0 if closed else 0.135 * gap ** (4 / 3) / sy ** (1 / 3)
    assert out["Cd"] == pytest.approx(sy + base, rel=1e-12)

    # Integrate the square of the linear velocity on each wall panel.
    gamma = out["gamma"]
    left, right = gamma[:-1], gamma[1:]
    cp = 1.0 - (left**2 + left * right + right**2) / 3.0
    dx, dy = np.diff(points, axis=0).T
    a = np.radians(angle)
    pressure = cp @ (dx * np.sin(a) - dy * np.cos(a)) / chord
    assert out["Cd_pressure"] == pytest.approx(pressure + base, abs=1e-13)
    assert out["wake_theta"][0] == pytest.approx(out["theta"][[0, -1]].sum(), rel=1e-6)

    # The polar increment gives no pitching moment at the quarter chord.
    x, y = 0.5 * (points[:-1] + points[1:]).T
    moment = -cp @ ((x - 0.25 * chord) * dx + y * dy) / chord**2
    assert out["Cm"] == pytest.approx(moment, abs=1e-13)
    moved = vii.case_outputs(setup, result.state, result.ue, x_ref=(0.5 * chord, 0.1 * chord))
    normal = out["Cl"] * np.cos(a) + out["Cd_pressure"] * np.sin(a)
    axial = out["Cd_pressure"] * np.cos(a) - out["Cl"] * np.sin(a)
    assert moved["Cm"] == pytest.approx(moment + 0.25 * normal - 0.1 * axial, abs=1e-13)
