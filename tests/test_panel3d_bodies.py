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


# --------------------------------------------------------------------------
# Item 2: loads, component loads and Trefftz note
# --------------------------------------------------------------------------

def test_component_loads_include_every_surface_and_body():
    """Check the per-component forces, moments and coefficients of a wing and a body."""
    ac = _aircraft([_wing(z=1.5)], [_body()])
    result = vt.analyze(ac, condition=_condition(), settings=_settings())
    loads = result.details["component_loads"]
    assert len(loads) == 2
    assert [load.name for load in loads] == ["Wing", "Fuselage"]
    assert [load.kind for load in loads] == ["surface", "body"]
    for load in loads:
        assert np.asarray(load.force).shape == (3,)
        assert np.asarray(load.moment).shape == (3,)
        assert math.isfinite(load.CL) and math.isfinite(load.Cm)
    body = loads[1]
    assert np.linalg.norm(body.moment) > 0.0
    assert abs(body.Cm) > 1e-4
    # The component loads add up to the totals: forces [N], moments [N m] and coefficients.
    force = sum(np.asarray(load.force) for load in loads)
    moment = sum(np.asarray(load.moment) for load in loads)
    q_inf = 0.5 * _RHO * _V_INF**2
    alpha = _ALPHA
    u_hat = np.array([math.cos(alpha), 0.0, math.sin(alpha)])
    l_hat = np.array([-math.sin(alpha), 0.0, math.cos(alpha)])
    y_hat = np.cross(l_hat, u_hat)
    s_ref, b_ref, c_ref = ac.S_ref, ac.b_ref, ac.c_ref
    assert float(force @ l_hat) / (q_inf * s_ref) == pytest.approx(result.totals.CL, abs=1e-10)
    assert float(force @ u_hat) / (q_inf * s_ref) == pytest.approx(result.totals.CDi_nearfield, abs=1e-10)
    assert float(force @ y_hat) / (q_inf * s_ref) == pytest.approx(result.totals.CY, abs=1e-10)
    assert -moment[0] / (q_inf * s_ref * b_ref) == pytest.approx(result.totals.Cl, abs=1e-10)
    assert moment[1] / (q_inf * s_ref * c_ref) == pytest.approx(result.totals.Cm, abs=1e-10)
    assert -moment[2] / (q_inf * s_ref * b_ref) == pytest.approx(result.totals.Cn, abs=1e-10)
    for load_name, total_name in (("CL", "CL"), ("CD_pressure", "CDi_nearfield"), ("CY", "CY"),
                                  ("Cl", "Cl"), ("Cm", "Cm"), ("Cn", "Cn")):
        assert sum(getattr(load, load_name) for load in loads) == pytest.approx(
            getattr(result.totals, total_name), abs=1e-10
        )


def test_component_loads_of_a_body_alone_and_no_wake():
    """A body alone has one component load and no Trefftz induced drag (it has no wake)."""
    ac = _aircraft([], [_body()], **_body_references())
    result = vt.analyze(ac, condition=_condition(), settings=_settings())
    loads = result.details["component_loads"]
    assert len(loads) == 1
    assert loads[0].name == "Fuselage" and loads[0].kind == "body"
    assert result.totals.CDi == 0.0
    assert loads[0].CL == pytest.approx(result.totals.CL, abs=1e-14)
    notes = list(result.details["notes"]) + list(result.totals.trust.warnings)
    assert any("no wake" in msg for msg in notes)
    assert any("carry-over" in msg and "junction" in msg for msg in notes)


def test_wing_only_result_has_no_component_loads():
    """A case without a body keeps the base result fields (no component_loads key)."""
    ac = _aircraft([_wing(z=1.5)], [])
    result = vt.analyze(ac, condition=_condition(), settings=_settings())
    assert "component_loads" not in result.details
