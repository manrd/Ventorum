"""Check the section polar and Goman-Khrabrov inputs of the five lattice tools."""

import json

import numpy as np
import pytest

import ventorum as vt
from ventorum.agent import call_tool, get_tool_schemas
from ventorum.agent.schemas import build_aircraft_from_spec, build_flight_condition_from_spec, parse_march_settings
from ventorum.unsteady.dynamic_stall import GomanKhrabrov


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


@pytest.mark.parametrize("tool", [
    "time_response", "time_response_batch", "indicial_response", "free_flight", "free_flight_batch",
])
def test_lattice_tools_match_python(tool):
    """The tools convert angles from deg and forward both inputs to the march."""
    schemas = {t["name"]: t["inputSchema"]["properties"] for t in get_tool_schemas("mcp")}
    props = schemas["ventorum_" + tool]
    assert set(props["polars"]["required"]) == {"alpha_deg", "Cl", "Cd"}
    assert set(props["dynamic_stall"]["properties"]) == {"tau1", "tau2"}

    args = {**ARGS, "polars": POLAR, "dynamic_stall": {"tau1": 5.0, "tau2": 2.0}}
    polar = vt.TabulatedAirfoil(
        alpha=np.radians(POLAR["alpha_deg"]), Cl_data=np.array(POLAR["Cl"]),
        Cd_data=np.array(POLAR["Cd"]), Cm_data=np.array(POLAR["Cm"]),
        Cl_circulation_data=np.array(POLAR["Cl_circulation"]),
    )
    inputs = {"polars": polar, "dynamic_stall": GomanKhrabrov(tau1=5.0, tau2=2.0)}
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
