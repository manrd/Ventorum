# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Mach input parity between the agent tools and the Python interface."""

from __future__ import annotations

import numpy as np
import pytest

import ventorum as vt
from ventorum.agent import call_tool, get_tool_schemas
from ventorum.agent.response import rnd, trust_payload
from ventorum.agent.schemas import build_aircraft_from_spec, make_flight_condition, parse_condition
from ventorum.core.constants import A_SL, MACH_LIMIT_REFUSED
from ventorum.core.errors import ValidityError
from ventorum.core.trust import mach_speed_mismatch


WING = {"span_m": 6.0, "chord_m": 1.0}
SETTINGS = {"solver": "vlm", "n_panels": 4, "n_chord": 2}


def _condition(mach):
    return vt.FlightCondition(V_inf=A_SL * mach, alpha=np.radians(4.0), mach=mach)


def _python_result(fc, solver="vlm"):
    return vt.analyze(build_aircraft_from_spec(wing=WING), fc,
                      vt.SolverSettings(solver_type=solver, n_panels=4, n_chord=2))


def _tool_result(fc):
    return call_tool("ventorum_wing_analysis", {
        "wing": WING, "flight_condition": fc, "settings": SETTINGS, "detail_level": "full",
    })


@pytest.mark.parametrize("mach", [0.25, 0.3, 0.35])
def test_steady_mach_coefficients_and_trust_match_python(mach):
    """Use the Python correction and trust, including the lower trust boundary."""
    fc = _condition(mach)
    ref = _python_result(fc)
    got = _tool_result({"V_inf_m_s": fc.V_inf, "alpha_deg": 4.0, "mach": mach})
    assert got["status"] == "success", got
    for key in ("CL", "CY", "Cl", "Cm", "Cn"):
        assert got["metrics"][key] == rnd(getattr(ref.totals, key))
    assert got["metrics"]["CDi"] == rnd(ref.totals.CDi, 7)
    assert got["trust"] == trust_payload(ref.totals.trust)
    # Python rates Mach above (not at) MACH_LIMIT_INCOMPRESSIBLE as UNRELIABLE.
    if mach > 0.3:
        assert got["trust"]["rating"] == "UNRELIABLE"
    uncorrected = fc.clone()
    uncorrected.mach = None
    assert ref.totals.CL != _python_result(uncorrected).totals.CL


def test_refused_limit_uses_python_message():
    """Return the same scope refusal as the Python solve."""
    fc = _condition(MACH_LIMIT_REFUSED)
    with pytest.raises(ValidityError) as exc:
        _python_result(fc)
    got = _tool_result({"V_inf_m_s": fc.V_inf, "mach": MACH_LIMIT_REFUSED})
    assert got["status"] == "error", got
    assert got["error"]["message"] == str(exc.value)


def test_mach_speed_mismatch_uses_python_note():
    """Keep the Python mismatch note without an agent copy of the rule."""
    fc = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0), mach=0.25)
    ref = _python_result(fc)
    note = mach_speed_mismatch(fc)
    assert note is not None
    assert note in ref.totals.trust.warnings
    got = _tool_result({"V_inf_m_s": fc.V_inf, "alpha_deg": 4.0, "mach": fc.mach})
    assert got["status"] == "success", got
    assert note in got["trust"]["warnings"]
    assert got["trust"] == trust_payload(ref.totals.trust)


def test_omitted_mach_keeps_incompressible_bits():
    """The omitted key and zero Mach retain all existing result fields."""
    spec = {"V_inf_m_s": 50.0, "alpha_deg": 4.0}
    omitted = _tool_result(spec)
    zero = _tool_result({**spec, "mach": 0.0})
    assert omitted["status"] == zero["status"] == "success", (omitted, zero)
    for payload in (omitted, zero):
        payload.pop("execution_time_ms")
        assert payload["condition_used"]["compressibility_correction_active"] is False
    assert omitted["condition_used"].pop("mach") is None
    assert zero["condition_used"].pop("mach") == 0.0
    assert omitted == zero
    fc = make_flight_condition(parse_condition(spec))
    assert fc.mach is None
    assert omitted["trust"] == trust_payload(_python_result(fc).totals.trust)


@pytest.mark.parametrize("solver", ["linear", "nonlinear", "fourier"])
def test_unsupported_solver_keeps_python_refusal(solver):
    """A common schema must not bypass a lifting-line solver refusal."""
    with pytest.raises(ValidityError) as exc:
        _python_result(_condition(0.25), solver=solver)
    got = call_tool("ventorum_wing_analysis", {
        "wing": WING, "flight_condition": {"mach": 0.25}, "settings": {**SETTINGS, "solver": solver},
    })
    assert got["status"] == "error", got
    assert got["error"]["message"] == str(exc.value)


@pytest.mark.parametrize("tool,extra", [
    ("ventorum_panel_analysis", {}),
    ("ventorum_error_bars", {"method": "panel3d"}),
])
def test_panel_tools_refuse_mach_with_reason(tool, extra):
    """Prove that Python refuses the correction before refusing the agent key."""
    with pytest.raises(ValidityError, match="no Prandtl-Glauert correction"):
        vt.analyze(build_aircraft_from_spec(wing=WING), _condition(0.25),
                   vt.SolverSettings(solver_type="panel3d", n_panels=4, n_chord=4))
    got = call_tool(tool, {"wing": WING, "flight_condition": {"mach": 0.25}, **extra})
    assert got["status"] == "error", got
    assert "mach" in got["error"]["message"]
    assert "3D panel" in got["error"]["message"]
    assert "no Prandtl-Glauert correction" in got["error"]["message"]


def test_ground_sweep_refuses_mach_with_reason():
    """The dedicated Python ground sweep has no Mach input."""
    from ventorum.ground_effect import analyze_ground_effect

    with pytest.raises(TypeError, match="mach"):
        analyze_ground_effect(build_aircraft_from_spec(wing=WING), 2.0, mach=0.25)
    got = call_tool("ventorum_ground_effect", {"wing": WING, "heights_m": [2.0], "mach": 0.25})
    assert got["status"] == "error", got
    assert "analyze_ground_effect" in got["error"]["message"]
    assert "no Mach input" in got["error"]["message"]


@pytest.mark.parametrize("value", [True, "0.25", None, -0.1, 1.0, float("nan"), float("inf")])
def test_mach_is_a_strict_dimensionless_number(value):
    """Refuse invalid values after the schema admits the key."""
    got = _tool_result({"mach": value})
    assert got["status"] == "error", got
    assert "unknown key" not in got["error"]["message"]
    assert "mach" in got["error"]["message"]


def test_mcp_schema_matches_mach_parser():
    """Expose Mach for FlightCondition paths, with a separate panel schema."""
    tools = {t["name"]: t["inputSchema"] for t in get_tool_schemas("mcp")}
    for name, schema in tools.items():
        props = schema["properties"]
        if "flight_condition" not in props:
            continue
        condition_props = props["flight_condition"]["properties"]
        if name == "ventorum_panel_analysis":
            assert "mach" not in condition_props
        else:
            assert condition_props["mach"]["type"] == "number"
    assert "mach" not in tools["ventorum_ground_effect"]["properties"]
    parsed = parse_condition({"mach": 0.23456789, "altitude_m": 2000.0})
    assert make_flight_condition(parsed).mach == 0.23456789


def test_polar_mach_matches_single_python_solves():
    """The sweep allow-list and batch path keep Mach on every angle."""
    got = call_tool("ventorum_polar_sweep", {
        "wing": WING, "flight_condition": {"mach": 0.25, "V_inf_m_s": A_SL * 0.25},
        "alpha_start_deg": 2.0, "alpha_end_deg": 4.0, "alpha_step_deg": 2.0, "settings": SETTINGS,
    })
    assert got["status"] == "success", got
    assert got["condition_used"]["mach"] == 0.25
    assert got["condition_used"]["compressibility_correction_active"] is True
    for row in got["polar_table"]:
        fc = _condition(0.25)
        fc.alpha = np.radians(row["alpha_deg"])
        ref = _python_result(fc)
        assert row["CL"] == rnd(ref.totals.CL)
        assert row["trust_rating"] == ref.totals.trust.rating


@pytest.mark.parametrize("tool,extra", [
    ("dynamic_derivatives", {"k": [0.0], "wake_chords": 1.0}),
    ("time_response", {"n_steps": 1}),
    ("time_response_batch", {"n_steps": 1, "cases": [{}], "n_jobs": 1}),
    ("indicial_response", {"kind": "alpha", "s_end": 0.5}),
    ("free_flight", {"n_steps": 1, "mass_kg": 250.0, "inertia_kg_m2": {"xx": 50, "yy": 75, "zz": 100}}),
    ("free_flight_batch", {"n_steps": 1, "mass_kg": 250.0,
                           "inertia_kg_m2": {"xx": 50, "yy": 75, "zz": 100}, "cases": [{}], "n_jobs": 1}),
])
def test_unsteady_mach_keeps_python_limits(tool, extra):
    """These Python paths accept a low Mach but refuse Mach above 0.3."""
    ac = build_aircraft_from_spec(wing=WING)
    st = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=4)
    python_extra = dict(extra)
    python_extra.pop("inertia_kg_m2", None)
    if "inertia_kg_m2" in extra:
        python_extra["inertia"] = np.diag([50.0, 75.0, 100.0])
        python_extra["mass"] = python_extra.pop("mass_kg")
    fn = getattr(vt, tool)
    with pytest.raises(ValueError, match="incompressible limit") as exc:
        fn(ac, _condition(0.35), st, **python_extra)
    got = call_tool("ventorum_" + tool, {
        "wing": WING, "settings": {**SETTINGS, "n_chord": 4},
        "flight_condition": {"mach": 0.35, "V_inf_m_s": 30.0}, **extra,
    })
    assert got["status"] == "error", got
    assert got["error"]["message"] == str(exc.value)
    accepted = call_tool("ventorum_" + tool, {
        "wing": WING, "settings": {**SETTINGS, "n_chord": 4},
        "flight_condition": {"mach": 0.25, "V_inf_m_s": A_SL * 0.25}, **extra,
    })
    assert accepted["status"] == "success", accepted
    assert accepted["condition_used"]["mach"] == 0.25
    assert accepted["condition_used"]["compressibility_correction_active"] is False


def test_condition_records_the_stated_mach_without_rounding():
    got = _tool_result({"mach": 0.23456789, "V_inf_m_s": 80.0})
    assert got["condition_used"]["mach"] == 0.23456789
    assert got["condition_used"]["compressibility_correction_active"] is True
