"""Tests of slender bodies in the 3D panel method (Ventorum-3DP).

The tests cover the release rule (bodies alone and bodies clear of every
lifting surface), the per-component loads and the Trefftz drag note, the
half-mesh selection, the body trust and budget rules, the body clearance
above the ground, the GPU parity of the body cases, and the agent tools.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import ventorum as vt
from ventorum.bodies import SlenderBody
from ventorum.core.datatypes import (
    Aircraft,
    FlightCondition,
    LiftingSurface,
    SolverSettings,
    WingSection,
)
from ventorum.core.errors import ValidityError

_ALPHA = math.radians(4.0)
_V_INF = 30.0
_RHO = 1.225


def _settings(**changes) -> SolverSettings:
    """Return small 3D panel settings for the body tests."""
    values = dict(solver_type="panel3d", n_panels=4, n_chord=4)
    values.update(changes)
    return SolverSettings(**values)


def _condition(**changes) -> FlightCondition:
    """Return the test flight condition [rad, m/s, kg/m^3]."""
    values = dict(V_inf=_V_INF, alpha=_ALPHA, rho=_RHO)
    values.update(changes)
    return FlightCondition(**values)


def _body(name: str = "Fuselage", **changes) -> SlenderBody:
    """Return a spheroid body of length 6 m and diameter 1 m on the x axis."""
    values = dict(
        name=name,
        x=[0.0, 3.0, 6.0],
        width=[0.0, 1.0, 0.0],
        height=[0.0, 1.0, 0.0],
        profile="spheroid",
    )
    values.update(changes)
    return SlenderBody(**values)


def _wing(name: str = "Wing", z: float = 2.0, x: float = 0.0, y: float = 0.0) -> LiftingSurface:
    """Return a rectangular symmetric wing of semi-span 2 m and chord 1 m."""
    return LiftingSurface(
        name=name,
        semi_span=2.0,
        sections=[WingSection(y_frac=0.0, chord=1.0), WingSection(y_frac=1.0, chord=1.0)],
        is_symmetric=True,
        position=np.array([x, y, z]),
    )


def _aircraft(surfaces, bodies, **changes) -> Aircraft:
    """Return an aircraft with the given surfaces and bodies."""
    return Aircraft(name="A", surfaces=list(surfaces), bodies=list(bodies), **changes)


def _body_references() -> dict:
    """Return the reference values of the spheroid body mesh tests."""
    return dict(S_ref=math.pi / 4.0, b_ref=1.0, c_ref=6.0, ref_point=np.array([3.0, 0.0, 0.0]))


# --------------------------------------------------------------------------
# Item 1: release rule
# --------------------------------------------------------------------------

def test_analyze_body_alone():
    """A body alone is solved by vt.analyze with the 3D panel method."""
    ac = _aircraft([], [_body()], **_body_references())
    result = vt.analyze(ac, condition=_condition(), settings=_settings())
    assert result.converged
    assert abs(result.totals.CL) < 1e-9
    assert math.isfinite(result.totals.Cm)
    mesh = result.details["mesh"]
    assert result.details["cp"].shape[0] == mesh.panels.shape[0]
    assert np.unique(mesh.component).size == 1


def test_analyze_wing_with_clear_body():
    """A body clear of the wing is solved and merged after the wing mesh."""
    ac = _aircraft([_wing(z=2.0)], [_body()])
    result = vt.analyze(ac, condition=_condition(), settings=_settings())
    assert result.converged
    assert math.isfinite(result.totals.CL)
    assert math.isfinite(result.totals.Cm)
    mesh = result.details["mesh"]
    assert np.unique(mesh.component).size == 2
    assert result.details["cp"].shape[0] == mesh.panels.shape[0]
    assert result.totals.trust is not None


def test_analyze_wing_body_junction_is_refused():
    """A wing that touches or enters a body is refused as a junction."""
    ac = _aircraft([_wing(z=0.0)], [_body()])
    with pytest.raises(ValidityError, match="junction") as exc:
        vt.analyze(ac, condition=_condition(), settings=_settings())
    assert "Fuselage" in str(exc.value)
    assert "Wing" in str(exc.value)
