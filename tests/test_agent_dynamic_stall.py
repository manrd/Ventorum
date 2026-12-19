"""Check the section polar and dynamic stall inputs of the five lattice tools."""

import json
import math

import numpy as np
import pytest

import ventorum as vt
from ventorum.agent import call_tool, get_tool_schemas, handle_message, tools
from ventorum.agent.schemas import (
    build_aircraft_from_spec,
    build_flight_condition_from_spec,
    parse_march_polars,
    parse_march_settings,
)
from ventorum.unsteady import dynamic_stall
from ventorum.unsteady.dynamic_stall import GomanKhrabrov, ShengGalbraithCoton


ARGS = {
    "wing": {"span_m": 6.0, "chord_m": 1.0},
    "flight_condition": {"V_inf_m_s": 20.0, "alpha_deg": 8.0},
    "settings": {"solver": "vlm", "n_panels": 4, "n_chord": 4},
}
POLAR = {
    "alpha_deg": [-20, -10, 0, 10, 20],
    "Cl": [-0.8, -0.9, 0.0, 0.9, 0.8],
    "Cl_circulation": [-0.8, -0.95, 0.0, 0.95, 0.8],
    "Cd": [0.18, 0.03, 0.01, 0.03, 0.18],
    "Cm": [-0.02] * 5,
}
SHENG = {
    "model": "sheng_galbraith_coton", "alpha_ss_deg": 10, "alpha_ds0_deg": 12, "r0": 0.015,
    "t_alpha": 2.5, "t_f": 2.0, "t_v": 4.0, "t_vl": 5.0, "t_r": 4.5, "b1": 0.55, "b2": -0.3,
}
TOOLS = ("time_response", "time_response_batch", "indicial_response", "free_flight", "free_flight_batch")
FLAP = {"name": "flap", "eta_start": 0, "eta_end": 1, "hinge_x_c": 0.75, "deflection_deg": 0}
MASS = {"mass_kg": 250, "inertia_kg_m2": {"xx": 50, "yy": 75, "zz": 100}}
STEADY = {"initial_wake": "steady", "initial_wake_length_m": 1}
LATER = {"kind": "ramp", "amplitude": 1, "duration_s": 0.1, "t_start_s": 0.2}


@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize("sheng", [False, True])
def test_lattice_tools_match_python(tool, sheng):
    """The tools convert angles from deg and forward both inputs to the march."""
    schemas = {t["name"]: t["inputSchema"]["properties"] for t in get_tool_schemas("mcp")}
    props = schemas["ventorum_" + tool]
    assert set(props["polars"]["required"]) == {"alpha_deg", "Cl", "Cd"}
    assert set(props["dynamic_stall"]["properties"]) == {"tau1", "tau2", *SHENG}
    assert props["dynamic_stall"]["additionalProperties"] is False
    fields = props["dynamic_stall"]["properties"]
    assert fields["model"]["enum"] == ["goman_khrabrov", "sheng_galbraith_coton"]
    for key in ("alpha_ss_deg", "alpha_ds0_deg"):
        assert "[deg]" in fields[key]["description"]
    for key in ("tau1", "tau2", "t_alpha", "t_f", "t_v", "t_vl", "t_r"):
        assert "c/(2 V)" in fields[key]["description"]
    assert "rad" in fields["r0"]["description"]

    args = {**ARGS, "polars": POLAR, "dynamic_stall": {"tau1": 5.0, "tau2": 2.0}}
    polar = vt.TabulatedAirfoil(
        alpha=np.radians(POLAR["alpha_deg"]), Cl_data=np.array(POLAR["Cl"]),
        Cd_data=np.array(POLAR["Cd"]), Cm_data=np.array(POLAR["Cm"]),
        Cl_circulation_data=np.array(POLAR["Cl_circulation"]),
    )
    inputs = {"polars": polar, "dynamic_stall": GomanKhrabrov(tau1=5.0, tau2=2.0)}
    if sheng:
        args["dynamic_stall"] = SHENG
        inputs["dynamic_stall"] = ShengGalbraithCoton(
            alpha_ss=np.radians(10), alpha_ds0=np.radians(12), r0=0.015, t_alpha=2.5,
            t_f=2.0, t_v=4.0, t_vl=5.0, t_r=4.5, b1=0.55, b2=-0.3,
        )
        assert parse_march_polars(POLAR, SHENG)["dynamic_stall"] == inputs["dynamic_stall"]
    if tool == "indicial_response":
        args.update(kind="alpha", s_end=1.0)
        inputs.update(kind="alpha", s_end=1.0)
    else:
        args.update(n_steps=2)
        inputs.update(n_steps=2)
        case = {"motion": {"pitch_deg": [0.0, 0.2, 0.5]}}
        ref = {"motion": {"pitch": np.radians(case["motion"]["pitch_deg"])}}
        if tool.startswith("free_flight"):
            args.update(mass_kg=250.0, inertia_kg_m2={"xx": 50, "yy": 75, "zz": 100})
            inputs.update(mass=250.0, inertia=np.diag([50.0, 75.0, 100.0]))
            case.update(dofs=[])
            ref.update(dofs=())
        if tool.endswith("_batch"):
            args.update(cases=[case], n_jobs=1)
            inputs.update(cases=[ref], n_jobs=1)
        else:
            args.update(case)
            inputs.update(ref)
    expected = getattr(vt, tool)(
        build_aircraft_from_spec(wing=args["wing"]),
        build_flight_condition_from_spec(args["flight_condition"]),
        parse_march_settings(args["settings"]),
        **inputs,
    )
    data = call_tool(tool, args)
    json.dumps(data, allow_nan=False)
    assert data["status"] == "success", data
    if tool.endswith("_batch"):
        data = data["results"][0]
        expected = expected[0]
    for field in ("CL", "CD", "Cm"):
        np.testing.assert_allclose(data[field], getattr(expected, field), atol=1e-14, rtol=1e-12)
    if sheng:
        assert any("Sheng-Galbraith-Coton" in s for s in data["trust"]["warnings"])


@pytest.mark.slow
def test_mcp_vortex_and_defaults():
    """Run a pitch ramp through onset with the MCP server."""
    for name, default in (("goman_khrabrov", GomanKhrabrov()), ("sheng_galbraith_coton", ShengGalbraithCoton())):
        assert parse_march_polars(POLAR, {"model": name})["dynamic_stall"] == default
    args = {**ARGS, "polars": POLAR, "dynamic_stall": SHENG, "n_steps": 24, "dt_s": 0.025,
            "initial_wake": "steady", "motion": {"pitch_deg": np.linspace(0, 11, 25).tolist()}}
    request = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
               "params": {"name": "ventorum_time_response", "arguments": args}}
    reply = json.loads(handle_message(json.dumps(request)))["result"]
    assert not reply["isError"], reply
    result = json.loads(reply["content"][0]["text"])
    off = call_tool("time_response", {**args, "dynamic_stall": {**SHENG, "b1": 0}})
    assert off["status"] == "success", off
    assert np.max(np.subtract(result["CL"], off["CL"])) > 1e-3
    assert np.min(np.subtract(result["Cm"], off["Cm"])) < -1e-3


@pytest.mark.parametrize("bad", [
    {"model": "other"}, {"model": True}, {"model": None}, {"t_v": 1},
    {"model": "goman_khrabrov", "b1": 1}, {**SHENG, "tau2": 0},
    {**SHENG, "alpha_ss": 0.2}, {**SHENG, "alpha_ds0_deg": 9}, {**SHENG, "alpha_ss_deg": 0},
    {**SHENG, "t_f": 0}, {**SHENG, "t_v": -1}, {**SHENG, "t_r": None}, {**SHENG, "t_vl": "3"},
    {**SHENG, "t_alpha": np.nan}, {**SHENG, "b1": -1}, {**SHENG, "b2": np.inf}, {**SHENG, "r0": False},
])
def test_strict_stall_parameters(bad):
    """Reject mixed models, incorrect units and invalid numbers."""
    data = call_tool("time_response", {**ARGS, "n_steps": 1, "polars": POLAR, "dynamic_stall": bad})
    assert data["status"] == "error" and data["error"]["type"] == "invalid_input", data


def _accepts_stall_keys(schema, params):
    """Apply the exported selector and key rules to parameters with valid numeric values."""
    if not set(schema.get("required", ())) <= params.keys():
        return False
    fields = schema.get("properties", {})
    for key, value in params.items():
        field = fields.get(key, schema.get("additionalProperties", True))
        if field is False:
            return False
        if isinstance(field, dict):
            if "const" in field and value != field["const"]:
                return False
            if "enum" in field and value not in field["enum"]:
                return False
    if "if" in schema:
        branch = "then" if _accepts_stall_keys(schema["if"], params) else "else"
        return _accepts_stall_keys(schema[branch], params)
    return True


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize(("fmt", "key"), [
    ("openai", "parameters"), ("anthropic", "input_schema"), ("mcp", "inputSchema"), ("gemini", "parameters"),
])
def test_stall_schema_selects_one_model(fmt, key, compact):
    """A missing selector must take the same branch as explicit Goman-Khrabrov."""
    declarations = [item.get("function", item) for item in get_tool_schemas(fmt, compact=compact)]
    by_name = {item["name"]: item for item in declarations}
    for tool in TOOLS:
        schema = by_name["ventorum_" + tool][key]["properties"]["dynamic_stall"]
        for params in ({}, {"tau1": 0, "tau2": 2}, {"model": "goman_khrabrov"}, SHENG):
            assert _accepts_stall_keys(schema, params), (tool, params)
            model = parse_march_polars(POLAR, params)["dynamic_stall"]
            assert isinstance(model, ShengGalbraithCoton if params == SHENG else GomanKhrabrov)
        if fmt == "gemini":
            # This client accepts only a subset of OpenAPI. Keep the selector hint.
            assert "sheng_galbraith_coton" in schema["description"]
            assert "tau1" in schema["description"] and "tau2" in schema["description"]
            continue
        for params in ({"t_f": 3}, {"model": "goman_khrabrov", "b1": 1}, {**SHENG, "tau2": 0}, {"model": "other"}):
            assert not _accepts_stall_keys(schema, params), (tool, params)
            with pytest.raises(vt.InputError):
                parse_march_polars(POLAR, params)
        assert schema["properties"]["model"]["default"] == "goman_khrabrov"
        assert schema["if"] == {"required": ["model"], "properties": {"model": {"const": SHENG["model"]}}}
        assert schema["then"] == {"properties": {"tau1": False, "tau2": False}}
        assert schema["else"] == {"properties": dict.fromkeys(SHENG.keys() - {"model"}, False)}


@pytest.mark.parametrize(("params", "key", "required_model"), [
    ({"model": SHENG["model"], "tau1": 1}, "tau1", "goman_khrabrov"),
    ({"t_f": 3}, "t_f", SHENG["model"]),
    ({"model": "goman_khrabrov", "b2": -1}, "b2", SHENG["model"]),
])
def test_mixed_stall_guidance(params, key, required_model):
    """Name the selector that accepts the key, including when the caller omitted model."""
    data = call_tool("time_response", {**ARGS, "n_steps": 1, "polars": POLAR, "dynamic_stall": params})
    assert data["error"]["type"] == "invalid_input"
    message = data["error"]["message"]
    assert key in message and required_model in message and "dynamic_stall.model" in message
    assert "belongs in 'dynamic_stall'" not in message


@pytest.mark.parametrize("angles", [{"alpha_ss_deg": 19}, {"alpha_ds0_deg": 12},
                                    {"alpha_ss_deg": 12, "alpha_ds0_deg": 11}])
def test_stall_angle_guidance(angles):
    """Use the public angle names and units even when one angle takes its default."""
    params = {"model": SHENG["model"], **angles}
    data = call_tool("time_response", {**ARGS, "n_steps": 1, "polars": POLAR, "dynamic_stall": params})
    assert data["error"]["type"] == "invalid_input"
    message = data["error"]["message"]
    assert "alpha_ds0_deg" in message and "alpha_ss_deg" in message and "[deg]" in message
    assert "[rad]" not in message


@pytest.mark.slow
@pytest.mark.parametrize("options", [{}, {"dynamic_stall": {}}], ids=["static", "goman"])
@pytest.mark.parametrize("span", [{}, {"n_panels": 80}], ids=["automatic", "fixed"])
def test_prescribed_free_flight_keeps_span_and_loads(options, span):
    """A fixed aircraft has the same strip solves and loads as prescribed motion."""
    settings = {"solver": "vlm", "n_chord": 2}
    args = {**ARGS, "polars": POLAR, "n_steps": 1, "initial_wake": "impulsive", **options}
    result = call_tool("free_flight", {
        **args, "settings": {**settings, **span}, "dofs": [], "max_subiterations": 20,
        "mass_kg": 250, "inertia_kg_m2": {"xx": 50, "yy": 75, "zz": 100},
    })
    assert result["status"] == "success", result
    assert result["settings_used"]["n_panels"] == 80
    reference = call_tool("time_response", {**args, "settings": {**settings, "n_panels": 80}})
    assert reference["status"] == "success", reference
    for field in ("CL", "CD", "Cm"):
        np.testing.assert_allclose(result[field], reference[field], rtol=1e-12, atol=1e-14)


def _planned_span(settings, cases, polar, model, *, steps=18, limit=1, wing=None, condition=None):
    """Run the automatic fit and the fixed mesh guard at the work limit."""
    ac = build_aircraft_from_spec(wing=wing or ARGS["wing"])
    fc = build_flight_condition_from_spec(condition or ARGS["flight_condition"])
    _, planned, _ = tools._march_plan(
        ac, fc, parse_march_settings(settings), settings, cases, viscous=parse_march_polars(polar, model),
        n_steps=steps, dt_s=None, t_end_s=None, resolution=1.0, iterations=limit,
    )
    return planned.n_panels


@pytest.mark.parametrize("model", [None, {}], ids=["static", "goman"])
@pytest.mark.parametrize("span", [{}, {"n_panels": 80}], ids=["automatic", "fixed"])
def test_stationary_basis_keeps_span(model, span):
    """An idle flap and a fixed pose in ground effect each use one strip basis."""
    settings = {"solver": "vlm", "n_chord": 2, **span}
    ground = {**ARGS["flight_condition"], "h_m": 1}
    wing = {**ARGS["wing"], "controls": [FLAP]}
    assert _planned_span(settings, [{}], POLAR, model, steps=15, condition=ground) == 80
    assert _planned_span(settings, [{}], POLAR, model, steps=17, wing=wing) == 80


@pytest.mark.slow
@pytest.mark.parametrize("model", [None, {}], ids=["static", "goman"])
@pytest.mark.parametrize("span", [{}, {"n_panels": 80}], ids=["automatic", "fixed"])
def test_frozen_lattice_keeps_span_and_loads(model, span):
    """Changing the trial cap cannot affect a frozen case at the budget boundary."""
    args = {**ARGS, **MASS, "dofs": [], "n_steps": 8, "polars": POLAR,
            "settings": {"solver": "vlm", "n_chord": 2, **span}}
    if model is not None:
        args["dynamic_stall"] = model
    once, many = [call_tool("free_flight", {**args, "max_subiterations": cap}) for cap in (1, 20)]
    for result in (once, many):
        assert result["status"] == "success", result
        assert result["settings_used"]["n_panels"] == 80
    for field in ("CL", "CD", "Cm"):
        assert np.asarray(once[field]).tobytes() == np.asarray(many[field]).tobytes()


@pytest.mark.parametrize("model", [None, {}], ids=["static", "goman"])
def test_mixed_flight_budget(model):
    """Apply the full trial limit only to free axes in a batch."""
    settings = {"solver": "vlm", "n_chord": 2, "n_panels": 80}
    frozen, free = {"dofs": ()}, {"dofs": ("pitch",)}
    assert _planned_span(settings, [frozen, free], POLAR, model, steps=1, limit=20) == 80
    with pytest.raises(vt.InputError, match="budget"):
        _planned_span(settings, [free], POLAR, model, steps=2, limit=20)


def test_unresolved_motion_and_large_grid():
    """Do not sample arbitrary callables or allocate an excessive grid before refusal."""
    def opaque(t):
        pytest.fail("The work estimate called an unknown function.")

    settings = {"solver": "vlm", "n_chord": 2, "n_panels": 80}
    case = {"dofs": (), "initial_wake": "steady", "initial_wake_length": 1, "motion": {"pitch": opaque}}
    with pytest.raises(vt.InputError, match="budget"):
        _planned_span(settings, [case], POLAR, {})
    with pytest.raises(vt.InputError, match="budget"):
        _planned_span(settings, [case], POLAR, {}, steps=10**9)
    wing = {**ARGS["wing"], "controls": [FLAP]}
    with pytest.raises(vt.InputError, match="budget"):
        _planned_span(settings, [{"controls": {"flap": opaque}}], POLAR, {}, steps=17, wing=wing)


def test_strip_step_uses_factor_and_modes():
    """A mode change also invalidates the basis when the LU stays the same."""
    plan = dynamic_stall._strip_step
    for has_cm in (False, True):
        initial = plan(0, GomanKhrabrov(), 2, has_cm, same_lu=False, previous_two=None)
        assert initial.initial and initial.rebuild and initial.reads == 1
        for same in (False, True):
            for previous in (False, True):
                trial = plan(1, GomanKhrabrov(), 2, has_cm, same_lu=same, previous_two=previous)
                assert trial.two == has_cm
                assert trial.rebuild == (not same or previous != has_cm)
                assert not trial.initial and trial.reads == 5


@pytest.mark.parametrize("wave", [{"kind": "step", "amplitude": 0}, LATER], ids=["zero", "later"])
@pytest.mark.parametrize("model", [None, {}], ids=["static", "goman"])
@pytest.mark.parametrize("span", [{}, {"n_panels": 80}], ids=["automatic", "fixed"])
def test_named_motion_keeps_span(wave, model, span):
    """The named motion and its samples both start at rest."""
    ac = build_aircraft_from_spec(wing=ARGS["wing"])
    settings = {"solver": "vlm", "n_chord": 2, **span}
    values = wave["amplitude"] * np.clip((np.arange(19) * 0.025 - 0.2) / 0.1, 0, 1)
    for history in (values.tolist(), wave):
        case = tools._parse_free_flight_case(ac, dofs=[], motion={"pitch_deg": history}, **STEADY)
        assert _planned_span(settings, [case], POLAR, model) == 80


@pytest.mark.parametrize("model", [None, {}], ids=["static", "goman"])
@pytest.mark.parametrize("span", [{}, {"n_panels": 80}], ids=["automatic", "fixed"])
def test_steady_zero_motion_keeps_span(model, span):
    """Only a real initial offset needs a separate steady probe in these cases."""
    ac = build_aircraft_from_spec(wing=ARGS["wing"])
    settings = {"solver": "vlm", "n_chord": 2, **span}

    def plan(motion):
        case = tools._parse_free_flight_case(ac, dofs=[], initial_wake="steady", initial_wake_length_m=1, motion=motion)
        return _planned_span(settings, [case], POLAR, model)

    assert plan(None) == 80
    assert plan({"pitch_deg": [0.0] * 19}) == 80
    offset = {"pitch_deg": [1.0] * 19}
    if span:
        with pytest.raises(vt.InputError, match="budget"):
            plan(offset)
    else:
        assert plan(offset) == 78


@pytest.mark.parametrize(("model", "knots"), [({}, 35), ({"tau1": 0, "tau2": 0}, 85)])
@pytest.mark.parametrize("span", [{}, {"n_panels": 80}], ids=["automatic", "fixed"])
def test_polar_reads_keep_span(model, knots, span):
    """The default and zero lag cases fit when only reachable reads count."""
    alpha = np.linspace(-20, 20, knots)
    polar = {"alpha_deg": alpha.tolist(), "Cl": (0.095 * alpha).tolist(), "Cd": [0.01] * knots, "Cm": [-0.02] * knots}
    settings = {"solver": "vlm", "n_chord": 3, **span}
    assert _planned_span(settings, [{}], polar, model) == 80


def test_steady_trim_rates(monkeypatch):
    """Check the first grid rate of each motion and control. Keep unresolved waveforms conservative."""
    ac = build_aircraft_from_spec(wing={**ARGS["wing"], "controls": [FLAP]})
    fc = build_flight_condition_from_spec(ARGS["flight_condition"])
    # Use an integer cost per LU and basis so case rounding cancels exactly.
    settings = {**ARGS["settings"], "n_chord": 3, "n_panels": 10}
    estimates = []
    monkeypatch.setattr(tools, "_check_call_work", lambda work, hint: estimates.append(work))

    def work(steps, *others, changes=0, **kwargs):
        cases = [tools._parse_free_flight_case(ac, initial_wake="steady", dofs=["z"], **case)
                 for case in (kwargs, *others)]
        tools._march_plan(ac, fc, parse_march_settings(settings), settings, cases, viscous=parse_march_polars(POLAR, {}),
                          n_steps=steps, t_end_s=None, dt_s=None, resolution=1.0)
        # Isolate the probe cost. Each flap movement replaces the LU
        # and the two-mode basis once, including in a coupled step.
        replacement = tools._lu_work(60) + 4 * 40 * 60**2 / 200
        return estimates[-1] - changes * replacement

    for steps in (1, 3):
        base = work(steps)
        probe = work(steps, initial_state={"z_dot_m_s": 1})
        assert probe > base
        assert work(steps, gust={"kind": "sharp_edged", "amplitude_m_s": 1}) == probe
        assert work(steps, motion={"pitch_deg": {"kind": "step", "amplitude": 1}}) == probe
        ramp = {"kind": "ramp", "amplitude": 1, "duration_s": 1}
        assert work(steps, controls={"flap": ramp}, changes=steps) == probe
        assert work(steps, controls={"flap": LATER}) == base
        assert work(steps, motion={"pitch_deg": {"kind": "step", "amplitude": 1, "t_start_s": 0.005}}) == probe
        assert work(steps, motion={"pitch_deg": {"kind": "harmonic", "frequency_hz": 1, "amplitude": 1}}) == probe
        rest = [0, 0] if steps == 1 else [0, 1, 4, 6]
        moving = [0, 1] if steps == 1 else [0, 0, 1, 1]
        assert work(steps, motion={"pitch_deg": {"kind": "samples", "values": rest}}) == base
        assert work(steps, motion={"pitch_deg": moving}) == probe
        assert work(steps, controls={"flap": rest}, changes=0 if steps == 1 else 3) == base
        assert work(steps, controls={"flap": moving}, changes=1) == probe
        zero = {"pitch_deg": [0] * (steps + 1)}
        assert work(steps, {"motion": zero, "controls": {"flap": moving}}, motion=zero,
                    changes=1) == base + probe
    assert work(1, controls={"flap": [2, 2]}) == work(1)


@pytest.mark.parametrize("ground", [False, True])
@pytest.mark.parametrize("limit", [1, 4])
def test_free_flight_strip_counts(monkeypatch, ground, limit):
    """Only coupled steps repeat. A steady trim probe can also occur with prescribed motion."""
    ac = build_aircraft_from_spec(wing=ARGS["wing"])
    fc = build_flight_condition_from_spec({**ARGS["flight_condition"], **({"h_m": 1.0} if ground else {})})
    sett = parse_march_settings(ARGS["settings"])
    cases = [
        tools._parse_free_flight_case(ac, dofs=[]),
        tools._parse_free_flight_case(ac, dofs=[], initial_wake="steady", motion={"pitch_deg": [1, 1, 1]}),
        tools._parse_free_flight_case(ac, initial_wake="steady"),
        tools._parse_free_flight_case(ac, initial_wake="steady", initial_state={"pitch_deg": 1}),
    ]
    viscous = parse_march_polars(POLAR, SHENG)
    estimates = []
    monkeypatch.setattr(tools, "_check_call_work", lambda work, hint: estimates.append(work))
    for inputs in ({}, viscous):
        tools._march_plan(ac, fc, sett, ARGS["settings"], cases, viscous=inputs, n_steps=2,
                          t_end_s=None, dt_s=None, resolution=1.0, iterations=limit)

    # The two frozen cases keep the LU, even with a fixed pitch offset.
    # Only the free axes can change the ground images on each trial.
    changes = 2 * limit if ground else 0
    counts = [(1, 2, 0), (4, 2, 0), (2, 2 * limit, changes), (4, 2 * limit, changes)]
    expected = sum(
        tools._strip_march_work(32, 8, start, start, viscous["polars"], None)
        + tools._strip_march_work(32, 8, steps, builds, viscous["polars"], viscous["dynamic_stall"])
        for start, steps, builds in counts
    )
    # Each case estimate rounds up to a whole work unit.
    assert abs(estimates[1] - estimates[0] - expected) < len(cases)


def _observe_march(monkeypatch):
    """Record real basis changes, Newton evaluations and polar reads at each strip solve."""
    events = []
    coupling = dynamic_stall._StripCoupling
    response = coupling._response

    def record(self, march, lu, store, *args, **kwargs):
        old = store.get("strip_basis")
        new_lu = store.get("strip_lu") is not lu[0]
        basis = response(self, march, lu, store, *args, **kwargs)
        events.append(dict(step=march.step, rows=march.n_initial_wake, bound=march.n_panels,
                           strips=march.n_strips, modes=basis.shape[1] // 2, build=basis is not old,
                           new_lu=new_lu, device=march.device, evaluations=0, reads=0))
        return basis

    def count(fn, field):
        def counted(*args, **kwargs):
            events[-1][field] += 1
            return fn(*args, **kwargs)
        return counted

    monkeypatch.setattr(coupling, "_response", record)
    monkeypatch.setattr(dynamic_stall, "read_strips", count(dynamic_stall.read_strips, "reads"))
    for name in ("_dynamic_target", "_sheng_target"):
        monkeypatch.setattr(dynamic_stall, name, count(getattr(dynamic_stall, name), "evaluations"))
    return events


def _counted_work(events, ground, flap, knots):
    """Price the executed steps with the full Newton limit, even on early convergence."""
    first = events[0]
    n, s, rows = first["bound"], first["strips"], first["rows"]
    later = [e for e in events if e["step"]]
    wake = rows + sum(rows + e["step"] for e in later)
    # Bound velocities can still need kernels on a step that reuses the LU.
    bound = 1 + (len(later) if ground or flap else 0)
    pairs = (5 if flap else 3.5) * n * s * wake + 4 * n**2 * bound
    if rows:
        pairs += (22 if flap else 4) * n**2
    work = (2.3 if ground else 1) * pairs + (1 + sum(e["new_lu"] for e in later)) * n**3 / 600
    operations = 0
    for event in events:
        m = event["modes"]
        reads, remainder = divmod(event["reads"], event["evaluations"])
        assert remainder == 0 and reads >= 1
        if event["build"]:
            operations += 4 * m * n**2
        # Count both attempts and all eleven trials, regardless of the residual.
        operations += 100 * (m**3 / 3 + 2 * m**2) + 2 * n * m
        operations += 1102 * (4 * s * m + 2 * m**2 + reads * s * knots)
    return math.ceil(work + operations / 200)


@pytest.mark.slow
@pytest.mark.parametrize(("ground", "flap", "model", "case"), [
    (True, False, None, {}),
    (True, False, {}, {"motion": {"pitch_deg": [0, 1, 1, 2]}}),
    (False, True, {"tau1": 0}, {}),
    (False, True, SHENG, {"controls": {"flap": [0, 1, 1, 0]}}),
    (True, True, {}, {"controls": {"flap": [0, 1, 1, 0]}, "motion": {"z_m": [0, 0.1, 0.1, 0.1]}}),
    (True, False, {"tau1": 0, "tau2": 0}, {"dofs": (), **STEADY, "motion": {"pitch_deg": [1] * 4}}),
    (False, False, {}, {"dofs": (), **STEADY, "motion": {"pitch_deg": LATER}}),
    (False, True, {}, {"dofs": (), **STEADY, "controls": {"flap": {"kind": "step", "amplitude": 0}}}),
    (False, True, {}, {"dofs": (), **STEADY, "controls": {"flap": {"kind": "step", "amplitude": 1,
                                                                  "t_start_s": 0.005}}}),
    (False, True, SHENG, {"dofs": ("pitch",), "controls": {"flap": [0, 1, 1, 2]}}),
    (True, False, None, {"dofs": ("pitch",)}),
])
def test_budget_equals_counted_march(monkeypatch, ground, flap, model, case):
    """Count work independently of the planner on prescribed, frozen and coupled histories."""
    events = _observe_march(monkeypatch)
    estimates = []
    check = tools._check_call_work

    def capture(work, hint):
        estimates.append(work)
        check(work, hint)

    monkeypatch.setattr(tools, "_check_call_work", capture)
    args = {**ARGS, **case, "polars": POLAR, "n_steps": 3}
    if model is not None:
        args["dynamic_stall"] = model
    if ground:
        args["flight_condition"] = {**ARGS["flight_condition"], "h_m": 1}
    if flap:
        args["wing"] = {**ARGS["wing"], "controls": [FLAP]}
    if "dofs" in case:
        args.update(**MASS, max_subiterations=2, coupling_tol=1e-14)
    result = call_tool("free_flight" if "dofs" in case else "time_response", args)
    assert result["status"] == "success", result
    assert sum(e["step"] > 0 for e in events) == (6 if case.get("dofs") else 3)
    assert estimates == [_counted_work(events, ground, flap, len(POLAR["alpha_deg"]))]


@pytest.mark.slow
@pytest.mark.gpu
def test_gpu_reuses_stationary_basis(monkeypatch):
    """The GPU reuses the same basis for a fixed ground pose with an idle flap."""
    if not vt.gpu.available() or not vt.gpu.has_kernels("ring"):
        pytest.skip("The GPU ring kernels are unavailable.")
    events = _observe_march(monkeypatch)
    old = vt.gpu.get_device()
    try:
        vt.gpu.set_device("gpu")
        result = call_tool("free_flight", {
            **ARGS, **MASS, "polars": POLAR, "dofs": [], "n_steps": 3,
            "flight_condition": {**ARGS["flight_condition"], "h_m": 1},
            "wing": {**ARGS["wing"], "controls": [FLAP]},
        })
        assert result["status"] == "success", result
        assert [e["device"] for e in events] == ["gpu"] * 4
        assert [e["build"] for e in events] == [True, False, False, False]
    finally:
        vt.gpu.set_device(old)


def test_strip_newton_budget(monkeypatch):
    """Count the basis, both attempts and every line search trial separately."""
    inputs = parse_march_polars(POLAR, SHENG)
    n, strips, size = 32, 8, 16
    basis = 2 * size * (2 * n**2)
    solve = size**3 / 3 + 2 * size**2
    evaluation = 4 * strips * size + 2 * size**2 + 2 * strips * len(POLAR["alpha_deg"])
    correction = 2 * n * size

    def work(samples, factors):
        return tools._strip_march_work(n, strips, samples, factors, inputs["polars"], inputs["dynamic_stall"])

    def sample(iterations, halvings):
        attempt = evaluation + iterations * (solve + (1 + halvings) * evaluation)
        return 2 * attempt + correction

    full = (basis + 3 * sample(dynamic_stall._NEWTON_ITERATIONS, dynamic_stall._MAX_HALVINGS)) / tools._RING_PAIR_FLOPS
    # Put the limit just below the full budget on the fixed mesh. Either
    # a missing restart or a missing line search would admit this call.
    ac = build_aircraft_from_spec(wing=ARGS["wing"])
    fc = build_flight_condition_from_spec(ARGS["flight_condition"])
    lattice = tools._time_march_work(ac, parse_march_settings(ARGS["settings"]), fc, n_steps=2, t_end_s=None, dt_s=None)
    trials = 2 + 2 * dynamic_stall._NEWTON_ITERATIONS * (1 + dynamic_stall._MAX_HALVINGS)
    initial_delay = trials * strips * len(POLAR["alpha_deg"]) / tools._RING_PAIR_FLOPS
    monkeypatch.setattr(tools, "MAX_CALL_WORK", lattice + math.floor(full - initial_delay) - 1)
    data = call_tool("time_response", {**ARGS, "n_steps": 2, "polars": POLAR, "dynamic_stall": SHENG})
    assert data["status"] == "error" and "budget" in data["error"]["message"], data
    assert work(3, 1) == pytest.approx(full, rel=1e-12)
    march = tools._strip_march_work(n, strips, 3, 1, inputs["polars"], inputs["dynamic_stall"], start=1)
    assert march == pytest.approx(full - initial_delay, rel=1e-12)

    for iterations, halvings in ((1, 0), (2, 0), (2, 3)):
        monkeypatch.setattr(dynamic_stall, "_NEWTON_ITERATIONS", iterations)
        monkeypatch.setattr(dynamic_stall, "_MAX_HALVINGS", halvings)
        assert work(0, 1) * tools._RING_PAIR_FLOPS == pytest.approx(basis, rel=1e-12)
        assert work(1, 0) * tools._RING_PAIR_FLOPS == pytest.approx(sample(iterations, halvings), rel=1e-12)


@pytest.mark.parametrize("tool", TOOLS)
def test_strip_budget_before_solve(monkeypatch, tool):
    """The bare lattice fits. The strip equations take the call above the budget."""
    args = {**ARGS, "n_steps": 2}
    if tool == "indicial_response":
        args = {**ARGS, "kind": "alpha", "s_end": 1.0}
    if tool.startswith("free_flight"):
        args.update(mass_kg=250, inertia_kg_m2={"xx": 50, "yy": 75, "zz": 100}, max_subiterations=3)
    if tool.endswith("_batch"):
        args.update(cases=[{}, {}], n_jobs=1)

    def unexpected(*args, **kwargs):
        pytest.fail("The tool called the solver above the strip budget.")

    estimates = []
    check = tools._check_call_work

    def record(work, hint):
        estimates.append(work)
        check(work, hint)

    monkeypatch.setattr(tools, "_check_call_work", record)
    assert call_tool(tool, args)["status"] == "success"
    monkeypatch.setattr(tools, "MAX_CALL_WORK", estimates[-1])
    monkeypatch.setattr(vt, tool, unexpected)
    for options in ({}, {"dynamic_stall": {}}, {"dynamic_stall": SHENG}):
        data = call_tool(tool, {**args, "polars": POLAR, **options})
        assert data["status"] == "error" and "budget" in data["error"]["message"], data


def test_strip_work_counts_modes_and_histories():
    """Include time zero, steady wake, trim, two indicial marches and the full Newton limit."""
    ac = build_aircraft_from_spec(wing=ARGS["wing"])
    fc = build_flight_condition_from_spec(ARGS["flight_condition"])
    sett = parse_march_settings(ARGS["settings"])

    def extra(polar=POLAR, model=SHENG, **kw):
        grid = dict(n_steps=2, dt_s=None, t_end_s=None, **kw)
        base = tools._time_march_work(ac, sett, fc, **grid)
        return tools._time_march_work(ac, sett, fc, **grid, **parse_march_polars(polar, model)) - base

    work = extra()
    # The two modes give 16 unknowns. Allow one restart of 50 iterations.
    assert work >= 3 * 2 * 50 * tools._lu_work(16)
    assert work > extra({k: v for k, v in POLAR.items() if k != "Cm"}) > 0
    assert extra(model={}) > work > extra(model=None)
    assert extra(model={"tau1": 0}) == work
    assert extra(model={"tau1": 0, "tau2": 0}) == extra(model=None)
    # Only the two steps after startup have a previous state. A steady
    # sheet and a trim probe each start without a delayed polar read.
    evaluations = 2 + 2 * dynamic_stall._NEWTON_ITERATIONS * (1 + dynamic_stall._MAX_HALVINGS)
    delayed = 2 * evaluations * 8 * len(POLAR["alpha_deg"]) / tools._RING_PAIR_FLOPS
    for start in ({}, {"initial_wake": "steady"}, {"initial_wake": "steady", "coupled": True}):
        static = extra(model=None, **start)
        assert extra(model={"tau1": 0, "tau2": 0}, **start) == static
        for params, reads in ((SHENG, 1), ({"tau1": 0}, 1), ({}, 4), ({"tau2": 0}, 4)):
            assert abs(extra(model=params, **start) - static - reads * delayed) < 1
    assert abs(extra(n_marches=2) - 2 * work) <= 1
    steady = extra(initial_wake="steady")
    assert extra(initial_wake="steady", coupled=True) > steady > work


def test_dynamic_stall_is_optional():
    """An empty object selects the published defaults. Omission uses the static polar."""
    polar = {key: POLAR[key] for key in ("alpha_deg", "Cl", "Cd")}
    args = {**ARGS, "n_steps": 1, "polars": polar}
    for extra in ({}, {"dynamic_stall": {}}):
        data = call_tool("time_response", {**args, **extra})
        assert data["status"] == "success", data
        assert any("uncalibrated" in s for s in data["trust"]["warnings"]) == bool(extra)


@pytest.mark.parametrize("extra", [
    {"dynamic_stall": {}},
    {"polars": POLAR, "dynamic_stall": {"tau1": -1.0}},
    {"polars": POLAR, "dynamic_stall": {"tau2": True}},
    {"polars": POLAR, "dynamic_stall": {"tau3": 0.0}},
    {"polars": {"alpha_deg": [0, 1], "Cl": [0, 0.1]}},
    {"polars": {**POLAR, "Cd": [0.1, 0.2]}},
    {"polars": {**POLAR, "Cd": [-0.1] * 5}},
    {"polars": {**POLAR, "Cl": [False] * 5}},
    {"polars": {**POLAR, "alpha_deg": [0] * 5}},
    {"polars": POLAR, "settings": {**ARGS["settings"], "solver": "panel3d"}},
])
def test_bad_march_inputs(extra):
    """Refuse malformed polars, invalid lags and panel runs with a polar."""
    data = call_tool("time_response", {**ARGS, "n_steps": 1, **extra})
    assert data["status"] == "error", data
    assert data["error"]["type"] in ("invalid_input", "invalid_method"), data
