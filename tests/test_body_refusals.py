"""Check that unsupported analyses reject an aircraft with slender bodies."""

import numpy as np
import pytest

import ventorum as vt
from ventorum.agent import tools
from ventorum.bodies import SlenderBody
from ventorum.core.errors import ValidityError
from ventorum.solvers.factory import make_solver
from ventorum.viscous.alpha_correction import solve_viscous


@pytest.fixture
def aircraft():
    """Return a wing and a closed body with dimensions in m."""
    return vt.Aircraft(bodies=[SlenderBody([-2., 1., 4.], [0., 0.4, 0.], [0., 0.4, 0.])])


@pytest.mark.parametrize(("method", "pattern"), [("fourier", "bodies"), ("panel3d", "junction")])
def test_unsupported_steady_entries(aircraft, method, pattern):
    settings = vt.SolverSettings(solver_type=method, n_panels=8, n_chord=4)
    condition = vt.FlightCondition(alpha=0.04)
    solver = make_solver(method)
    case = vt.Ventorum(geometry=aircraft, settings=settings)
    with pytest.raises(ValidityError, match=pattern):
        vt.analyze(aircraft, condition, settings)
    with pytest.raises(ValidityError, match=pattern):
        vt.analyze_sweep(aircraft, [1., 2.], settings=settings)
    with pytest.raises(ValidityError, match=pattern):
        solver.solve(aircraft, condition, settings)
    with pytest.raises(ValidityError, match=pattern):
        solver.solve_sweep(aircraft, condition, settings, np.radians([1., 2.]))
    with pytest.raises(ValidityError, match=pattern):
        case.analyze()
    with pytest.raises(ValidityError, match=pattern):
        case.analyze_sweep([1., 2.])


def test_panel_batch(aircraft):
    conditions = [vt.FlightCondition(alpha=a) for a in (0., 0.05)]
    settings = vt.SolverSettings(solver_type="panel3d", n_panels=6, n_chord=4)
    with pytest.raises(ValidityError, match="junction"):
        make_solver("panel3d").solve(aircraft, conditions, settings)


@pytest.mark.parametrize("model", ["vlm", "llt", "panel3d"])
@pytest.mark.parametrize("coupling", ["v1", "v2_strip_ibl"])
def test_viscous(aircraft, model, coupling):
    settings = vt.SolverSettings(n_panels=6, n_chord=4)
    with pytest.raises(ValidityError, match="viscous.*bodies"):
        solve_viscous(aircraft, vt.FlightCondition(), settings, None, model=model, coupling=coupling)


def test_dynamic_derivatives(aircraft):
    with pytest.raises(ValidityError, match="unsteady.*bodies"):
        vt.dynamic_derivatives(aircraft, vt.FlightCondition(), vt.SolverSettings(n_panels=6), estimate_only=True)


_FLIGHT = dict(mass=250., inertia=np.diag([50., 75., 100.]), n_steps=3)


@pytest.mark.parametrize("method", ["vlm", "panel3d"])
@pytest.mark.parametrize("entry, options", [
    (vt.time_response, dict(n_steps=3)),
    (vt.time_response_batch, dict(n_steps=3, cases=[{}], n_jobs=1)),
    (vt.indicial_response, dict(kind="alpha", s_end=1.)),
    (vt.free_flight, _FLIGHT),
    (vt.free_flight_batch, dict(**_FLIGHT, cases=[{}], n_jobs=1)),
])
def test_unsteady(aircraft, method, entry, options):
    settings = vt.SolverSettings(solver_type=method, n_panels=4, n_chord=4)
    with pytest.raises(ValidityError, match="unsteady.*bodies"):
        entry(aircraft, vt.FlightCondition(), settings, **options)


_AGENT_FLIGHT = dict(mass_kg=250., inertia_kg_m2=dict(xx=50., yy=75., zz=100.), n_steps=3)


@pytest.mark.parametrize("entry, options", [
    (tools.dynamic_derivatives, {}),
    (tools.time_response, dict(n_steps=3)),
    (tools.time_response_batch, dict(n_steps=3, cases=[{}], n_jobs=1)),
    (tools.indicial_response, dict(kind="alpha", s_end=1.)),
    (tools.free_flight, _AGENT_FLIGHT),
    (tools.free_flight_batch, dict(**_AGENT_FLIGHT, cases=[{}], n_jobs=1)),
    (tools.wing_analysis, dict(settings=dict(solver="fourier", n_panels=8))),
])
def test_agent_refusal(aircraft, entry, options):
    settings = dict(n_panels=4, n_chord=4)
    payload = entry(aircraft=aircraft, **({"settings": settings} | options))
    assert payload["status"] == "error"
    assert payload["error"]["type"] == "invalid_method"
    assert "bodies" in payload["error"]["message"]


def test_agent_panel_analysis_refuses_junction(aircraft):
    payload = tools.panel_analysis(aircraft=aircraft, flight_condition={"alpha_deg": 2.0},
                                   n_span=4, n_chord=4)
    assert payload["status"] == "error"
    assert payload["error"]["type"] == "invalid_method"
    assert "junction" in payload["error"]["message"]


def test_agent_fourier_batch(aircraft):
    payload = tools.batch_evaluate([aircraft], settings=dict(solver="fourier", n_panels=8), n_jobs=1)
    assert payload["status"] == "error"
    assert payload["error"]["type"] == "invalid_method"
    assert "bodies" in payload["failed"][0]["error"]["message"]
