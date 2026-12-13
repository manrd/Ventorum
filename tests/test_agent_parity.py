"""Check that the agent accepts the geometry and settings of the Python API."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from ventorum import gpu
from ventorum.agent import get_tool_schemas, tools
from ventorum.agent.schemas import (
    MAX_AIRFOIL_TEXT_CHARS,
    InputError,
    build_aircraft_from_spec,
    parse_settings,
)
from ventorum.airfoil import airfoil, write_lednicer, write_selig
from ventorum.core.datatypes import SolverSettings
from ventorum.geometry.deformation import undeformed_nodes

WING = {"span_m": 8.0, "chord_m": 1.0}
SMALL = {"n_panels": 6, "n_chord": 4}


def _properties():
    return {tool["name"]: tool["inputSchema"]["properties"] for tool in get_tool_schemas("mcp")}


def test_geometry_and_solver_descriptions():
    props = _properties()
    wing = props["ventorum_wing_analysis"]
    surface = wing["wing"]["properties"]
    hinge = surface["controls"]["items"]["properties"]["hinge_x_c"]
    assert hinge["exclusiveMinimum"] == 0 and hinge["exclusiveMaximum"] == 1
    assert "maximum" not in hinge
    gemini = get_tool_schemas("gemini")[0]["parameters"]["properties"]["wing"]["properties"]
    bound = gemini["controls"]["items"]["properties"]["hinge_x_c"]
    assert bound["maximum"] == 1 and "smaller than 1" in bound["description"]
    for placement in (surface, surface["sections"]["items"]["properties"]):
        desc = placement["shape"]["description"]
        assert all(word in desc for word in ("NACA", "Selig", "Lednicer", "path", "extension"))
    solver = wing["settings"]["properties"]["solver"]
    assert "ventorum_panel_analysis" in solver["description"]
    assert "3D panel" in solver["description"]
    panel = props["ventorum_panel_analysis"]
    assert panel["return_mesh"]["type"] == "boolean" and not panel["return_mesh"]["default"]
    kutta = panel["settings"]["properties"]["panel_kutta"]
    assert "pressure" in kutta["enum"] and "not exposed" not in kutta["description"]
    assert props["ventorum_error_bars"]["panel_settings"]["properties"]["panel_kutta"]["enum"] == ["morino"]


@pytest.mark.parametrize("writer", [write_selig, write_lednicer])
def test_coordinate_text_matches_the_file_for_both_solvers(tmp_path, writer):
    path = tmp_path / "wing.dat"
    writer(airfoil("2412"), path, precision=10)
    text = path.read_text(encoding="utf-8")
    wing = {**WING, "shape": text}
    reference = {**WING, "shape": str(path)}
    lattice = tools.wing_analysis(wing=wing, settings=SMALL)
    assert lattice["status"] == "success", lattice
    assert lattice["metrics"] == tools.wing_analysis(wing=reference, settings=SMALL)["metrics"]

    # The root inherits the surface shape. The tip overrides it.
    sections = [{"y_frac": 0, "chord_m": 1.0}, {"y_frac": 1, "chord_m": 1.0, "shape": text}]
    plane = {"surfaces": [{"span_m": 8.0, "shape": "0012", "sections": sections}]}
    panel = tools.panel_analysis(aircraft=plane, settings=SMALL, cp=True)
    assert panel["status"] == "success", panel
    assert sections[1]["shape"] == text
    sections[1]["shape"] = str(path)
    assert panel["cp"] == tools.panel_analysis(aircraft=plane, settings=SMALL, cp=True)["cp"]


@pytest.mark.parametrize("bad", ["Section\n1.0 0\nbroken", "Section\n" + "0" * MAX_AIRFOIL_TEXT_CHARS],
                         ids=["malformed", "too-long"])
def test_bad_shape_text_is_a_geometry_input_error(bad):
    with pytest.raises(InputError, match="wing.shape"):
        build_aircraft_from_spec(wing={**WING, "shape": bad})


def test_spanwise_spacing_reaches_the_lattice():
    props = _properties()
    choices = props["ventorum_wing_analysis"]["settings"]["properties"]["spacing"]["enum"]
    assert props["ventorum_panel_analysis"]["settings"]["properties"]["spacing"]["enum"] == choices
    assert {"auto", "cosine", "half-cosine", "root", "uniform", "power"} <= set(choices)
    assert parse_settings(None).spacing == "auto"
    aircraft = build_aircraft_from_spec(wing=WING)
    for scheme in choices:
        assert parse_settings({"spacing": scheme}).spacing == scheme
        result = tools.undeformed_nodes(wing=WING, settings={**SMALL, "spacing": scheme})
        assert result["status"] == "success", result
        edges = undeformed_nodes(aircraft, SolverSettings(**SMALL, spacing=scheme))["Wing"]["eta"]
        np.testing.assert_array_equal(result["surfaces"]["Wing"]["eta"], edges)
    assert parse_settings({"spacing": "HALF_COSINE"}).spacing == "half_cosine"
    with pytest.raises(InputError, match="settings: 'spacing' is null"):
        parse_settings({"spacing": None})
    for invalid in (1, "uneven"):
        with pytest.raises(InputError, match=r"settings\.spacing"):
            parse_settings({"spacing": invalid})


@pytest.mark.parametrize("tool", ["wing_analysis", "panel_analysis"])
def test_outline_defects_are_refused_at_parse_time_with_the_field(tool):
    """Both solvers refuse a parsed outline with a defect with the same message."""
    text = "Three points\n1.0 0.0\n0.0 0.0\n1.0 -0.01"
    with pytest.raises(InputError, match=r"'wing\.shape': Bad airfoil shape: only 3 points"):
        build_aircraft_from_spec(wing={**WING, "shape": text})
    result = getattr(tools, tool)(wing={**WING, "shape": text}, settings=SMALL)
    assert result["error"]["type"] == "invalid_input", result
    assert result["error"]["message"].startswith("'wing.shape': Bad airfoil shape")


def test_shape_parse_message_has_one_period():
    with pytest.raises(InputError) as info:
        build_aircraft_from_spec(wing={**WING, "shape": "Section\n1.0 0\nbroken"})
    assert ".." not in str(info.value)


def test_settings_used_repeat_the_spacing_and_note_fourier():
    lattice = tools.wing_analysis(wing=WING, settings={**SMALL, "spacing": "uniform"})
    assert lattice["settings_used"]["spacing"] == "uniform"
    assert "spacing_note" not in lattice["settings_used"]
    assert tools.wing_analysis(wing=WING, settings=SMALL)["settings_used"]["spacing"] == "auto"
    for spacing, noted in (("auto", False), ("uniform", True)):
        used = tools.wing_analysis(wing=WING, settings={"n_panels": 8, "solver": "fourier",
                                                         "spacing": spacing})["settings_used"]
        assert used["spacing"] == spacing
        assert ("spacing_note" in used) == noted
        if noted:
            assert "Fourier" in used["spacing_note"] and "'uniform'" in used["spacing_note"]
    spacing = _properties()["ventorum_wing_analysis"]["settings"]["properties"]["spacing"]
    assert "fourier" in spacing["description"] and "ignores" in spacing["description"]


def test_waveform_description_includes_bare_samples():
    props = _properties()
    for name in ("ventorum_time_response", "ventorum_free_flight"):
        for case in (props[name], props[name + "_batch"]["cases"]["items"]["properties"]):
            for wave in [*case["motion"]["properties"].values(), case["controls"]["additionalProperties"]]:
                assert wave["type"] == "object" and "anyOf" not in wave
                assert "bare array" in wave["description"] and "n_steps + 1" in wave["description"]
    values = [1.0, 0.0, 2.0]
    np.testing.assert_array_equal(
        tools._parse_waveform(values, "motion.z_m", scale=1.0),
        tools._parse_waveform({"kind": "samples", "values": values}, "motion.z_m", scale=1.0),
    )


def test_null_condition_explains_the_solver_and_reaches_summaries():
    settings = {"n_panels": 8, "report_condition": True, "solver": "fourier"}
    wing = tools.wing_analysis(wing=WING, settings=settings)
    assert wing["status"] == "success", wing
    metrics = wing["metrics"]
    assert metrics["condition_number"] is None
    assert "fourier" in metrics["condition_number_reason"].lower()
    polar = tools.polar_sweep(wing=WING, settings=settings, alpha_start_deg=1, alpha_end_deg=2, alpha_step_deg=1)
    assert polar["status"] == "success", polar
    for row in polar["polar_table"]:
        assert row["condition_number"] is None
        assert row["condition_number_reason"] == metrics["condition_number_reason"]
    assert polar["polar_summary"]["condition_number_max"] is None
    assert polar["polar_summary"]["condition_number_reason"] == metrics["condition_number_reason"]
    ground = tools.ground_effect(wing=WING, heights_m=[2], settings={**settings, "solver": "nonlinear"})
    assert ground["status"] == "success", ground
    for entry in (ground["rows"][0], ground["free_air"], ground["summary"]):
        assert "nonlinear" in entry["condition_number_reason"].lower()


def test_trim_explains_a_null_condition_at_the_reported_point():
    result = tools.trim(wing={**WING, "controls": [{"name": "flap"}]}, CL_target=0.4,
                        pitch_control="flap", max_iterations=1,
                        settings={"n_panels": 6, "solver": "nonlinear", "report_condition": True})
    assert result["status"] == "success", result
    assert result["condition_number"] is None
    assert "nonlinear" in result["condition_number_reason"].lower()


def test_no_reason_for_a_finite_or_unrequested_estimate():
    for report in (True, False):
        metrics = tools.wing_analysis(wing=WING, settings={**SMALL, "report_condition": report})["metrics"]
        assert ("condition_number" in metrics) == report
        assert "condition_number_reason" not in metrics


def test_no_result_and_nonfinite_condition_are_distinct():
    missing = tools._condition_fields(None)
    singular = tools._condition_fields(SimpleNamespace(details={"condition_number": np.inf}))
    assert missing["condition_number"] is singular["condition_number"] is None
    assert "no" in missing["condition_number_reason"].lower()
    assert "finite" in singular["condition_number_reason"]


@pytest.mark.gpu
def test_gpu_condition_reason_names_device_and_precision(monkeypatch):
    if not gpu.available():
        pytest.skip("No CUDA GPU.")
    monkeypatch.setattr(gpu, "_precision", "float32")
    old = gpu.get_device()
    try:
        gpu.set_device("gpu")
        result = tools.wing_analysis(wing=WING, settings={**SMALL, "report_condition": True})
    finally:
        gpu.set_device(old)
    assert result["status"] == "success", result
    metrics = result["metrics"]
    assert metrics["condition_number"] is None
    assert "GPU" in metrics["condition_number_reason"] and "float32" in metrics["condition_number_reason"]


def _expand(node, definitions):
    """Resolve local references and omit descriptions for a constraint comparison."""
    if isinstance(node, list):
        return [_expand(item, definitions) for item in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        assert set(node) == {"$ref"} and node["$ref"].startswith("#/$defs/")
        return _expand(definitions[node["$ref"].split("/")[-1]], definitions)
    return {k: _expand(v, definitions) for k, v in node.items() if k not in ("description", "$defs")}


def test_compact_flag_is_a_boolean():
    with pytest.raises(InputError, match="compact"):
        get_tool_schemas(compact="false")


@pytest.mark.parametrize(("fmt", "key"), [
    ("openai", "parameters"), ("anthropic", "input_schema"), ("mcp", "inputSchema"), ("gemini", "parameters"),
])
def test_compact_schemas_preserve_the_input_rules(fmt, key):
    def encoded(value):
        return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")

    full = get_tool_schemas(fmt)
    before = encoded(full)
    small = get_tool_schemas(fmt, compact=True)
    assert len(encoded(small)) < len(before)
    assert encoded(get_tool_schemas(fmt)) == before
    assert encoded(get_tool_schemas(fmt, compact=True)) == encoded(small)
    for original, compact in zip(full, small, strict=True):
        original = original.get("function", original)
        compact = compact.get("function", compact)
        assert compact["name"] == original["name"] and compact["description"]
        assert (key in original) == (key in compact)
        params = compact.get(key, {})
        assert _expand(params, params.get("$defs", {})) == _expand(original.get(key, {}), {})
        if fmt == "gemini":
            assert b'"$ref"' not in encoded(params) and "$defs" not in params
        elif "wing" in params["properties"]:
            props = params["properties"]
            assert props["wing"]["$ref"] == props["aircraft"]["properties"]["surfaces"]["items"]["$ref"]
    small[0].get("function", small[0])[key].clear()
    assert encoded(get_tool_schemas(fmt)) == before
