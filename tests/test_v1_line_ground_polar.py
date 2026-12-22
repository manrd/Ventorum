# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Checks of the inviscid polar of a thin flat plate near the ground.

The polar is the input of the measurement of the viscous coupling near the
ground (see ``validation/v1_line_ground_polar.py``).
"""

from __future__ import annotations

import math

import pytest

from test_v1_ground_lift_definition import _thin_joukowski
from validation import v1_line_ground_polar as measurement
from ventorum.panel2d.solver import solve_inviscid


def test_plate_polar_agrees_with_the_panel_code():
    """The ratio of the lift near the ground to the free-air lift agrees with a thin section in Ventorum-2D."""
    alpha_deg, height = 4.0, 1.05
    alpha = math.radians(alpha_deg)
    assert measurement.plate_lift(alpha) == pytest.approx(2.0 * math.pi * math.sin(alpha), rel=1e-12)
    section = _thin_joukowski()
    near, free = (solve_inviscid(section, alpha_deg, height=h).Cl_circulation for h in (height, None))
    ratio = measurement.plate_lift(alpha, height) / measurement.plate_lift(alpha)
    assert ratio > 1.03
    assert ratio == pytest.approx(near / free, abs=5e-4)
    # The extrapolated value does not depend on the panel count.
    assert measurement.plate_lift(alpha, height, 100) == pytest.approx(measurement.plate_lift(alpha, height), rel=1e-6)
