"""Check slender-body geometry, loads and work limits at the tool boundary."""

import json

import numpy as np
import pytest

import ventorum as vt
from ventorum.agent import call_tool, tools
from ventorum.agent.schemas import AIRCRAFT_PROPS, BODY_PROPS, build_aircraft_from_spec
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
    # The wing crosses both bodies, and the tail clears them.
    assert [row["name"] for row in out["body_induced_loads"]] == ["Hull", "Pod"]
    direct = vt.analyze(parsed, fc, tools.parse_settings(_SETTINGS))
    for row, load in zip(out["body_induced_loads"], direct.details["body_induced_loads"], strict=True):
        assert row["force_N"] == load.force.tolist() and row["moment_N_m"] == load.moment.tolist()
        assert row["CL"] == load.CL != 0.0 and row["Cm"] == load.Cm != 0.0
        assert row["CY"] == row["Cl"] == row["Cn"] == 0.0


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
    assert first["body_induced_loads"][0]["Cm"] != second["body_induced_loads"][0]["Cm"]
    batch = tools.batch_evaluate([{"aircraft": _AC}, {"wing": _WING}], settings=_SETTINGS, n_jobs=1)
    a, b = sorted(batch["rankings"], key=lambda row: row["index"])
    assert a["body_loads"][0]["name"] == "Hull" and "body_loads" not in b
    out = tools.wing_analysis(aircraft=_AC, settings={"solver": "fourier", "n_panels": 6})
    assert out["error"]["type"] == "invalid_method" and "bodies" in out["error"]["message"]


def test_body_in_ground_effect_matches_the_python_api():
    """A body case above flat ground succeeds and gives the Python API result bit for bit."""
    out = tools.wing_analysis(**_ARGS, flight_condition={"h_m": 4.})
    assert out["status"] == "success", out
    ac = build_aircraft_from_spec(aircraft=_AC)
    sett = tools.parse_settings(_SETTINGS)
    fc = tools.make_flight_condition(tools.parse_condition({"h_m": 4.}))
    direct = vt.analyze(ac, fc, sett)
    for key in ("CL", "Cm", "CY", "Cl", "Cn"):
        assert out["metrics"][key] == round(getattr(direct.totals, key), 6), key
    body = direct.details["body_loads"][0]
    assert out["body_loads"][0]["force_N"] == body.force.tolist()
    assert out["body_loads"][0]["moment_N_m"] == body.moment.tolist()
    assert out["body_wash"] == "Body wash on Tail."


@pytest.mark.parametrize("height", [0.02, 0.2])
def test_body_that_crosses_the_ground_gives_an_error(height):
    # The centre line of the hull is below the ground, or only its skin.
    ac = dict(_AC, bodies=[dict(_BODY, position_m=[0., 0., -0.1])])
    condition = {"alpha_deg": 0., "h_m": height}
    out = call_tool("wing_analysis", json.dumps(dict(_ARGS, aircraft=ac, flight_condition=condition)))
    assert out["status"] == "error", out
    assert "touches or crosses the ground" in json.dumps(out)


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
def test_refined_body_wash_sweep_budget(monkeypatch):
    """Count the line pairs at one angle and refuse the projected sweep before solving."""
    from ventorum.bodies import lattice

    body = dict(x_m=[-2., 6.], width_m=[0.06, 0.06], height_m=[0.06, 0.06])
    aircraft = dict(surfaces=[_WING, dict(_TAIL, chord_m=0.8, position_m=[4., 0., 0.07])],
                    bodies=[dict(body, position_m=[0., 0.08 * (i - 9.5), 0.]) for i in range(20)])
    args = dict(aircraft=aircraft, settings=dict(solver="vlm", n_panels=30, n_chord=4),
                flight_condition={"beta_deg": 1.})
    pairs = []
    field = lattice.line_velocity

    def count(targets, points, *sources):
        pairs.append(len(targets) * len(points))
        return field(targets, points, *sources)

    monkeypatch.setattr(lattice, "line_velocity", count)
    single = tools.wing_analysis(**args)
    assert single["status"] == "success", single
    projected = 61 * sum(pairs)
    assert projected > tools.MAX_CALL_WORK
    estimates = []
    budget = tools._check_call_work

    def record(work, hint):
        estimates.append(work)
        budget(work, hint)

    def unexpected(*args, **kwargs):
        pytest.fail("The sweep started before the tool refused the refined wash work.")

    monkeypatch.setattr(tools, "_check_call_work", record)
    monkeypatch.setattr(vt, "analyze", unexpected)
    monkeypatch.setattr(vt, "analyze_sweep", unexpected)
    monkeypatch.setattr(tools, "_batched_polar", unexpected)
    monkeypatch.setattr(tools, "run_cases", unexpected)
    monkeypatch.setattr(lattice, "line_velocity", unexpected)
    result = tools.polar_sweep(**args, alpha_start_deg=0., alpha_end_deg=6., alpha_step_deg=0.1)
    assert result["error"]["type"] == "invalid_input", result
    assert "budget" in result["error"]["message"]
    assert estimates[-1] >= projected


@pytest.mark.slow
@pytest.mark.parametrize("solver", ["vlm", "linear", "nonlinear"])
def test_body_wash_budget_covers_batch_pairs(monkeypatch, solver):
    """The charge covers every actual line evaluation in a small sweep."""
    from ventorum.bodies import lattice

    body = dict(x_m=[-2., 6.], width_m=[0.06, 0.06], height_m=[0.06, 0.06])
    tail = dict(_TAIL, position_m=[4., 0., 0.07], controls=[dict(name="flap", hinge_x_c=0.7)])
    aircraft = dict(surfaces=[_WING, tail], bodies=[body])
    pairs = []
    estimates = []
    field, budget = lattice.line_velocity, tools._check_call_work

    def count(targets, points, *sources):
        pairs.append(len(targets) * len(points))
        return field(targets, points, *sources)

    def record(work, hint):
        estimates.append(work)
        budget(work, hint)

    monkeypatch.setattr(lattice, "line_velocity", count)
    monkeypatch.setattr(tools, "_check_call_work", record)
    result = tools.polar_sweep(aircraft=aircraft, settings=dict(_SETTINGS, solver=solver),
                               flight_condition={"beta_deg": 1.}, alpha_start_deg=1.,
                               alpha_end_deg=3., alpha_step_deg=1.)
    assert result["status"] == "success", result
    assert 0 < sum(pairs) <= estimates[-1]


def test_body_work_without_exposed_tail():
    """Only the direct body loads add work when no strip receives wash."""
    ac = build_aircraft_from_spec(aircraft=dict(surfaces=[_WING], bodies=[_BODY]))
    st = tools.parse_settings(_SETTINGS)
    panels = tools._planned_panels(ac, st)
    assert tools._lattice_work(ac, panels, st) == panels**2 + 3 * (len(_BODY["x_m"]) - 1)
    ground = tools.make_flight_condition(tools.parse_condition({"h_m": 0.8}))
    assert tools._lattice_work(ac, panels, st, condition=ground) > panels**2 + 3 * (len(_BODY["x_m"]) - 1)


def test_body_wash_budget_covers_ground_pairs(monkeypatch):
    """The ground estimate covers the real and the image line evaluations."""
    from ventorum.bodies import lattice

    pairs = []
    estimates = []
    field, budget = lattice.line_velocity, tools._check_call_work

    def count(targets, points, *sources):
        pairs.append(len(targets) * len(points))
        return field(targets, points, *sources)

    def record(work, hint):
        estimates.append(work)
        budget(work, hint)

    monkeypatch.setattr(lattice, "line_velocity", count)
    monkeypatch.setattr(tools, "_check_call_work", record)
    result = tools.polar_sweep(aircraft=_AC, settings=_SETTINGS, flight_condition={"h_m": 4.},
                               alpha_start_deg=1., alpha_end_deg=3., alpha_step_deg=1.)
    assert result["status"] == "success", result
    assert 0 < sum(pairs) <= estimates[-1]


def test_body_work_at_control_steps(monkeypatch):
    """Plan both deflected tail meshes before the derivative solves."""
    tail = dict(_TAIL, controls=[{"name": "elevator", "hinge_x_c": 0.7}])
    deflections = []
    work = tools._lattice_work

    def record(ac, *args, **kwargs):
        deflections.append(ac.surfaces[1].controls[0].deflection)
        return work(ac, *args, **kwargs)

    monkeypatch.setattr(tools, "_lattice_work", record)
    monkeypatch.setattr(tools, "MAX_CALL_WORK", 1)
    out = tools.derivative_matrix(aircraft=dict(_AC, surfaces=[_WING, tail]), settings=_SETTINGS,
                                  groups=["control"])
    assert "budget" in out["error"]["message"]
    assert min(deflections) < 0 < max(deflections)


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
        assert payload["body_loads"][0]["name"] == payload["body_induced_loads"][0]["name"] == "Hull"
        assert payload["body_wash"] == "Body wash on Tail."


def test_body_station_budget_and_automatic_span(monkeypatch):
    limit = BODY_PROPS["x_m"]["maxItems"]
    stations = list(range(limit + 1))
    widths = np.linspace(0.0, 0.6, limit + 1).tolist()
    heights = np.linspace(0.0, 0.5, limit + 1).tolist()
    centres = np.linspace(0.0, 0.03, limit + 1).tolist()
    over = dict(_BODY, x_m=stations, width_m=widths, height_m=heights, z_center_m=centres)
    result = tools.wing_analysis(aircraft=dict(_AC, bodies=[over]), settings=_SETTINGS)
    assert result["error"]["type"] == "invalid_input"
    assert f"must have 2 to {limit} items, got {limit + 1}" in result["error"]["message"]
    assert "x_m" in result["error"]["message"]
    accepted = build_aircraft_from_spec(aircraft=dict(_AC, bodies=[
        dict(over, x_m=stations[:-1], width_m=widths[:-1], height_m=heights[:-1],
             z_center_m=centres[:-1])]))
    assert len(accepted.bodies[0].x) == limit
    mismatch = tools.wing_analysis(aircraft=dict(_AC, bodies=[dict(_BODY, height_m=[0., 1.])]),
                                   settings=_SETTINGS)
    assert mismatch["error"]["type"] == "invalid_input"
    assert "height [m] must have shape (3,); got (2,)" in mismatch["error"]["message"]
    ac = build_aircraft_from_spec(aircraft=_AC)
    mesh = vt.SolverSettings(n_panels=25, n_chord=2)
    monkeypatch.setattr(tools, "MAX_CALL_WORK", tools._lattice_work(ac, 200, mesh))
    out = tools.wing_analysis(aircraft=_AC, settings={"n_chord": 2})
    assert out["status"] == "success", out
    assert "mesh_note" in out["settings_used"]
