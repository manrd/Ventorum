"""Check slender-body geometry, loads and work limits at the tool boundary."""

import json

import numpy as np
import pytest

import ventorum as vt
from ventorum.agent import call_tool, tools
from ventorum.agent.schemas import AIRCRAFT_PROPS, build_aircraft_from_spec
from ventorum.bodies import SlenderBody, isolated_loads

_WING = {"span_m": 10., "chord_m": 1.}
_TAIL = {"name": "Tail", "span_m": 3., "chord_m": 0.6, "position_m": [4., 0., 0.55]}
_BODY = {"name": "Hull", "x_m": [-2., 1., 6.], "width_m": [0., 0.6, 0.3],
         "height_m": [0., 0.5, 0.2], "z_center_m": [0., 0.01, 0.03]}
_AC = {"surfaces": [_WING, _TAIL], "bodies": [_BODY]}
_SETTINGS = {"solver": "vlm", "n_panels": 6, "n_chord": 2}
_ARGS = {"aircraft": _AC, "settings": _SETTINGS}


def test_body_schema_and_loads():
    schema = AIRCRAFT_PROPS["bodies"]["items"]
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"x_m", "width_m", "height_m"}
    body = dict(_BODY, position_m=[0., 0.2, 0.], roll_deg=1., pitch_deg=-2., yaw_deg=3.,
                mirror_y=True, separation_x_m=5.)
    pod = dict(name="Pod", x_m=[-2., 0., 2.], width_m=[0., 0.2, 0.], height_m=[0., 0.2, 0.],
               profile="spheroid")
    ac = dict(_AC, bodies=[body, pod], ref_point_m=[0.2, 0., 0.])
    parsed = build_aircraft_from_spec(aircraft=ac)
    assert parsed.bodies[1].profile == "spheroid"
    args = dict(_ARGS, aircraft=ac, flight_condition={"alpha_deg": 4., "beta_deg": 2.})
    out = call_tool("wing_analysis", json.dumps(args))
    assert out["status"] == "success", out
    json.dumps(out, allow_nan=False)
    assert [row["name"] for row in out["body_loads"]] == ["Hull", "Pod"]
    expected = SlenderBody(_BODY["x_m"], _BODY["width_m"], _BODY["height_m"],
                           centerline_z=_BODY["z_center_m"], position=[0., 0.2, 0.],
                           roll=np.radians(1.), pitch=np.radians(-2.), yaw=np.radians(3.),
                           separation_x=5., mirror_y=True)
    fc = vt.FlightCondition(alpha=np.radians(4.), beta=np.radians(2.))
    load = isolated_loads(expected, fc, 10., 10., 1., ac["ref_point_m"])
    row = out["body_loads"][0]
    np.testing.assert_allclose(row["force_N"], load.force, rtol=1e-12)
    np.testing.assert_allclose(row["moment_N_m"], load.moment, rtol=1e-12)
    for key in ("CL", "CY", "Cl", "Cm", "Cn"):
        assert row[key] == pytest.approx(getattr(load, key), rel=1e-12, abs=1e-14)
    assert out["body_wash"] == "Body wash on Tail."


@pytest.mark.parametrize("bodies", [
    None, {}, [None], [{}], [dict(_BODY, width=[1, 1, 1])], [dict(_BODY, x_m=[0.])],
    [dict(_BODY, height_m=[0., 1.])], [dict(_BODY, width_m=[0., -1., 0.])],
    [dict(_BODY, width_m=[0., True, 0.])], [dict(_BODY, x_m=[0., 0., 1.])],
    [dict(_BODY, z_center_m=[0., 0.])], [dict(_BODY, height_m=[0., 0., 0.])],
    [dict(_BODY, profile="spheroid")], [dict(_BODY, mirror_y=1)], [dict(_BODY, pitch_deg="1")],
    [dict(_BODY, position_m=[0., 1.])], [dict(_BODY, separation_x_m=8.)],
    [_BODY] * (AIRCRAFT_PROPS["surfaces"]["maxItems"] + 1),
])
def test_strict_body_input(bodies):
    result = tools.wing_analysis(aircraft=dict(_AC, bodies=bodies), settings=_SETTINGS)
    assert result["status"] == "error"
    assert result["error"]["type"] == "invalid_input", result


def test_empty_body_list():
    args = {"aircraft": {"surfaces": [_WING]}, "settings": _SETTINGS, "detail_level": "full"}
    clean = tools.wing_analysis(**args)
    assert clean["status"] == "success" and "body_loads" not in clean
    assert clean == tools.wing_analysis(**dict(args, aircraft={"surfaces": [_WING], "bodies": []}))


def test_body_rows_and_unsupported_methods():
    polar = tools.polar_sweep(**_ARGS, alpha_start_deg=1., alpha_end_deg=3., alpha_step_deg=2.)
    assert polar["status"] == "success", polar
    first, second = polar["polar_table"]
    assert first["body_loads"][0]["Cm"] != second["body_loads"][0]["Cm"]
    batch = tools.batch_evaluate([{"aircraft": _AC}, {"wing": _WING}], settings=_SETTINGS, n_jobs=1)
    a, b = sorted(batch["rankings"], key=lambda row: row["index"])
    assert a["body_loads"][0]["name"] == "Hull" and "body_loads" not in b
    for out in (tools.wing_analysis(**_ARGS, flight_condition={"h_m": 4.}),
                tools.wing_analysis(aircraft=_AC, settings={"solver": "fourier", "n_panels": 6})):
        assert out["error"]["type"] == "invalid_method" and "bodies" in out["error"]["message"]


def test_body_work_budget(monkeypatch):
    estimates = []
    original = tools._check_call_work

    def record(estimate, hint):
        estimates.append(estimate)
        original(estimate, hint)

    monkeypatch.setattr(tools, "_check_call_work", record)
    assert tools.wing_analysis(**_ARGS)["status"] == "success"
    one = estimates[-1]
    assert tools.wing_analysis(aircraft=dict(_AC, bodies=[]), settings=_SETTINGS)["status"] == "success"
    assert one > estimates[-1]
    monkeypatch.setattr(tools, "MAX_CALL_WORK", one)
    for result in (tools.wing_analysis(aircraft=dict(_AC, bodies=[_BODY, _BODY]), settings=_SETTINGS),
                   tools.polar_sweep(**_ARGS, alpha_start_deg=1., alpha_end_deg=2., alpha_step_deg=1.),
                   tools.batch_evaluate([{"aircraft": _AC}] * 2, settings=_SETTINGS, n_jobs=1),
                   tools.stability_derivatives(**_ARGS), tools.derivative_matrix(**_ARGS, groups=["static"])):
        assert result["error"]["type"] == "invalid_input", result
        assert "budget" in result["error"]["message"], result


@pytest.mark.slow
def test_body_summaries_for_steady_tools():
    tail = dict(_TAIL, controls=[{"name": "elevator", "hinge_x_c": 0.7}])
    trim_ac = dict(_AC, surfaces=[_WING, tail], ref_point_m=[0.25, 0., 0.])
    for payload in (
        tools.stability_derivatives(**_ARGS),
        tools.derivative_matrix(**_ARGS, groups=["static"]),
        tools.mesh_convergence(aircraft=_AC, solver="linear", panel_counts=[6, 8],
                               spacing_schemes=["uniform"], ref_n_panels=20),
        tools.error_bars(aircraft=_AC, settings={"solver": "linear", "n_panels": 16}),
        tools.trim(aircraft=trim_ac, settings={"solver": "linear", "n_panels": 6},
                   CL_target=0.35, pitch_control="elevator"),
    ):
        assert payload["status"] == "success", payload
        assert payload["body_loads"][0]["name"] == "Hull"
        assert payload["body_wash"] == "Body wash on Tail."


def test_body_station_budget_and_automatic_span(monkeypatch):
    spec = dict(_AC, bodies=[dict(_BODY, x_m=list(range(51)))])
    assert tools.wing_analysis(aircraft=spec, settings=_SETTINGS)["error"]["type"] == "invalid_input"
    ac = build_aircraft_from_spec(aircraft=_AC)
    monkeypatch.setattr(tools, "MAX_CALL_WORK", tools._lattice_work(ac, 200))
    out = tools.wing_analysis(aircraft=_AC, settings={"n_chord": 2})
    assert out["status"] == "success", out
    assert "mesh_note" in out["settings_used"]
