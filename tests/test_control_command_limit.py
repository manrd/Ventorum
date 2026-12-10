# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Commanded control deflections of the time marches and their geometric limit.

A commanded deflection must meet the same limit as a built deflection
(``ventorum.geometry.controls.validate_controls``). Regression: the time
marches checked only the shape and the finiteness of a commanded history, so
a 31 deg or a 180 deg command gave loads with a HIGH trust rating.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum.core.errors import InputError
from ventorum.geometry.controls import MAX_CONTROL_DEFLECTION_DEG

_SETTINGS = vt.SolverSettings(n_panels=4, n_chord=8, spacing="uniform", chord_spacing="uniform")
_CONDITION = vt.FlightCondition(V_inf=20.0, alpha=0.0)
_MATCH = rf"control 'flap': commanded deflection magnitude must be <= {MAX_CONTROL_DEFLECTION_DEG:g} deg"


def _wing(built_deg: float = 0.0) -> vt.LiftingSurface:
    return vt.LiftingSurface(
        semi_span=3.0,
        sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)],
        controls=[vt.ControlSurface("flap", 0.0, 1.0, 0.75, math.radians(built_deg))],
    )


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


@pytest.mark.parametrize("angle_deg", [31.0, -45.0, 180.0])
def test_time_response_refuses_a_command_above_the_limit(angle_deg):
    """An absolute command above the limit is refused as a built deflection is."""
    history = np.zeros(3)
    history[2] = math.radians(angle_deg)
    with pytest.raises(InputError, match=_MATCH) as info:
        vt.time_response(_wing(), _CONDITION, _SETTINGS, n_steps=2, dt=0.01, controls={"flap": history})
    assert f"got {angle_deg:.2f} deg at t = 0.02 s" in str(info.value)


def test_time_response_accepts_a_command_at_the_limit():
    """A command of exactly the limit is accepted."""
    limit = math.radians(MAX_CONTROL_DEFLECTION_DEG)
    out = vt.time_response(_wing(), _CONDITION, _SETTINGS, n_steps=1, dt=0.01,
                           controls={"flap": np.full(2, -limit)})
    assert np.all(np.isfinite(out.CL))


def test_indicial_control_step_checks_the_built_deflection_plus_the_increment():
    """An increment input is checked after its addition to the built deflection."""
    with pytest.raises(InputError, match=_MATCH):
        vt.indicial_response(_wing(29.0), _CONDITION, _SETTINGS, kind="control", control="flap",
                             s_end=0.5, amplitude=math.radians(2.0))


def test_free_flight_refuses_commands_above_the_limit():
    """Free flight checks time histories and state-dependent commands."""
    kwargs = dict(mass=100.0, inertia=np.diag([20.0, 30.0, 40.0]), gravity=0.0, n_steps=2, dt=0.01)
    over = math.radians(35.0)
    with pytest.raises(InputError, match=_MATCH):
        vt.free_flight(_wing(), _CONDITION, _SETTINGS, dofs=(), controls={"flap": np.full(3, over)}, **kwargs)
    with pytest.raises(InputError, match=_MATCH):
        vt.free_flight(_wing(), _CONDITION, _SETTINGS, dofs=("pitch",), controls={"flap": np.full(3, over)},
                       **kwargs)
    with pytest.raises(InputError, match=_MATCH):
        vt.free_flight(_wing(), _CONDITION, _SETTINGS, dofs=("pitch",),
                       controls={"flap": lambda t, state: over * t / 0.01}, **kwargs)
