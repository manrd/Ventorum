# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests for time_response_batch, free_flight_batch and their agent tools.

Covers:
* Bit-for-bit parity of 3-case batches against single calls for
  :func:`ventorum.time_response_batch` (with ``n_jobs=1`` and ``n_jobs=2``,
  including unpicklable callables, moving controls, gusts and steady initial
  wake) and :func:`ventorum.free_flight_batch` (different ``initial_state``,
  ``dofs``, ``thrust``, ``thrust_point``, state-dependent controls and gusts).
* Input validation: empty case list, non-mapping case, unknown key, shared
  key inside a case, invalid case values (error names the case index and
  returns no partial list), and invalid shared inputs.
* Agent tools ``ventorum_time_response_batch`` and
  ``ventorum_free_flight_batch``: per-case parity with the single tools, MCP
  integration, Gemini JSON-text controls, summed work budget and refusal
  above the budget, and schema export in all formats.
* GPU execution: sequential GPU dispatch and bit-for-bit parity with single
  GPU calls (marked ``gpu``).
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.agent import call_tool, get_tool_schemas
from ventorum.agent.mcp_server import handle_message
from ventorum.core.errors import InputError


def _strict_json(payload):
    """Verify *payload* serialises as strict JSON (no NaN, no Infinity)."""
    return json.loads(json.dumps(payload, allow_nan=False))


def _rpc(msg: dict) -> dict:
    """Send one JSON-RPC request to the MCP handler and decode the reply."""
    reply = handle_message(json.dumps(msg))
    assert reply is not None
    return json.loads(reply)


def _flapped_wing(n_panels: int = 4) -> vt.Aircraft:
    """Build a rectangular wing with a full-span trailing-edge flap."""
    flap = vt.ControlSurface(
        name="flap", eta_start=0.0, eta_end=1.0, hinge_x_c=0.75, deflection=0.0,
    )
    wing = vt.LiftingSurface(
        name="wing",
        semi_span=3.0,
        n_panels=n_panels,
        controls=[flap],
        sections=[
            vt.WingSection(y_frac=0.0, chord=1.0),
            vt.WingSection(y_frac=1.0, chord=1.0),
        ],
    )
    ac = vt.Aircraft(name="Wing", surfaces=[wing], ref_point=np.array([0.25, 0.0, 0.0]))
    ac.compute_reference_values()
    return ac


def _wing_tail() -> vt.Aircraft:
    """Build a wing-tail aircraft with a tail elevator for free-flight tests."""
    wing = vt.LiftingSurface(
        name="wing",
        semi_span=3.0,
        n_panels=4,
        sections=[
            vt.WingSection(y_frac=0.0, chord=1.0),
            vt.WingSection(y_frac=1.0, chord=1.0),
        ],
    )
    tail = vt.LiftingSurface(
        name="tail",
        semi_span=1.0,
        n_panels=4,
        position=np.array([1.8, 0.0, 0.0]),
        controls=[
            vt.ControlSurface(
                name="elevator", eta_start=0.0, eta_end=1.0, hinge_x_c=0.5, deflection=0.0,
            ),
        ],
        sections=[
            vt.WingSection(y_frac=0.0, chord=0.5),
            vt.WingSection(y_frac=1.0, chord=0.5),
        ],
    )
    ac = vt.Aircraft(name="WingTail", surfaces=[wing, tail], ref_point=np.array([-0.15, 0.0, 0.0]))
    ac.compute_reference_values()
    return ac


def _assert_time_response_bit_identical(got: vt.TimeResponseResult, ref: vt.TimeResponseResult) -> None:
    """Assert that two :class:`TimeResponseResult` objects agree bit for bit."""
    for attr in (
        "time", "s", "x", "y", "z", "roll", "pitch", "yaw",
        "x_dot", "y_dot", "z_dot", "roll_dot", "pitch_dot", "yaw_dot",
        "gust_velocity", "CL", "CD", "CY", "Cl", "Cm", "Cn", "strip_cl",
        "ref_point",
    ):
        np.testing.assert_array_equal(getattr(got, attr), getattr(ref, attr), err_msg=attr)
    assert set(got.controls) == set(ref.controls)
    for cname in ref.controls:
        np.testing.assert_array_equal(got.controls[cname], ref.controls[cname])
        np.testing.assert_array_equal(got.controls_dot[cname], ref.controls_dot[cname])
    if ref.store == "strengths":
        np.testing.assert_array_equal(got.gamma_bound, ref.gamma_bound)
        np.testing.assert_array_equal(got.gamma_wake, ref.gamma_wake)
        np.testing.assert_array_equal(got.wake_corners, ref.wake_corners)
    else:
        assert got.gamma_bound is None and got.gamma_wake is None and got.wake_corners is None
    for scalar in (
        "store", "dt", "dt_default", "dx_w", "dx_te_mean", "n_steps",
        "n_panels", "n_strips", "n_chord", "in_ground_effect", "h_m",
        "S_ref", "b_ref", "c_ref", "V_inf", "rho", "device", "precision",
        "initial_wake", "n_initial_wake", "initial_wake_length",
        "trust_notes", "notes",
    ):
        assert getattr(got, scalar) == getattr(ref, scalar), scalar
    if ref.trust is not None:
        assert got.trust is not None
        assert got.trust.score == ref.trust.score
        assert got.trust.rating == ref.trust.rating
        assert got.trust.warnings == ref.trust.warnings


def _assert_free_flight_bit_identical(got: vt.FreeFlightResult, ref: vt.FreeFlightResult) -> None:
    """Assert that two :class:`FreeFlightResult` objects agree bit for bit."""
    for attr in (
        "time", "s", "x", "y", "z", "roll", "pitch", "yaw",
        "x_dot", "y_dot", "z_dot", "roll_dot", "pitch_dot", "yaw_dot",
        "thrust_force", "thrust_moment", "gust_velocity",
        "CL", "CD", "CY", "Cl", "Cm", "Cn", "strip_cl",
        "aero_force_cg", "aero_moment_cg",
        "kinetic_energy", "potential_energy", "energy",
        "aero_work", "thrust_work", "work", "angular_momentum",
        "initial_force_imbalance", "initial_moment_imbalance",
        "initial_force_imbalance_body", "initial_moment_imbalance_body",
        "steady_force_imbalance", "steady_moment_imbalance",
        "steady_force_imbalance_body", "steady_moment_imbalance_body",
        "subiterations", "residuals", "ref_point", "cg", "inertia",
    ):
        np.testing.assert_array_equal(getattr(got, attr), getattr(ref, attr), err_msg=attr)
    assert set(got.controls) == set(ref.controls)
    for cname in ref.controls:
        np.testing.assert_array_equal(got.controls[cname], ref.controls[cname])
        np.testing.assert_array_equal(got.controls_dot[cname], ref.controls_dot[cname])
    for scalar in (
        "dofs", "ground_contact", "ground_contact_step", "store",
        "dt", "dt_default", "dx_w", "dx_te_mean", "n_steps",
        "n_panels", "n_strips", "n_chord", "in_ground_effect", "h_m",
        "S_ref", "b_ref", "c_ref", "mass", "gravity", "V_inf", "rho",
        "device", "precision", "initial_wake", "n_initial_wake",
        "initial_wake_length", "trust_notes", "notes",
    ):
        assert getattr(got, scalar) == getattr(ref, scalar), scalar
    if ref.trust is not None:
        assert got.trust is not None
        assert got.trust.score == ref.trust.score
        assert got.trust.rating == ref.trust.rating
        assert got.trust.warnings == ref.trust.warnings


# ---------------------------------------------------------------------------
# 1. Python time_response_batch bit-for-bit parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_time_response_batch_three_cases_bit_identical(n_jobs):
    """3 cases (motions, moving control, gust + steady wake) equal 3 single calls bit for bit."""
    ac = _flapped_wing()
    cond = vt.FlightCondition(V_inf=25.0, rho=1.225, alpha=math.radians(3.0))
    sett = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=4, chord_spacing="uniform")

    omega = 2.0 * math.pi * 1.5
    cases = [
        {
            "motion": {
                "pitch": lambda t: math.radians(2.0) * math.sin(omega * t),
                "z": lambda t: 0.05 * math.sin(omega * t),
            },
        },
        {
            "motion": {"roll": lambda t: math.radians(1.5) * math.sin(omega * t)},
            "controls": {"flap": lambda t: math.radians(4.0) * math.sin(omega * t)},
        },
        {
            "gust": vt.one_minus_cosine(amplitude=2.0, length=4.0, direction="vertical", x_front=0.0),
            "initial_wake": "steady",
            "initial_wake_length": 6.0,
        },
    ]

    old_dev = gpu.get_device()
    try:
        gpu.set_device("cpu")
        refs = [vt.time_response(ac, cond, sett, n_steps=6, **c) for c in cases]
        got = vt.time_response_batch(ac, cond, sett, cases=cases, n_steps=6, n_jobs=n_jobs)
    finally:
        gpu.set_device(old_dev)

    assert len(got) == 3
    for res, ref in zip(got, refs, strict=True):
        _assert_time_response_bit_identical(res, ref)


def test_time_response_batch_t_end_store_strengths_and_ground():
    """time_response_batch supports t_end, store='strengths' and ground effect."""
    ac = _flapped_wing()
    cond = vt.FlightCondition(V_inf=25.0, rho=1.225, alpha=math.radians(2.0), h=0.8)
    sett = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=4, chord_spacing="uniform")
    cases = [
        {},
        {"controls": {"flap": lambda t: math.radians(2.0) * min(t / 0.02, 1.0)}},
    ]

    old_dev = gpu.get_device()
    try:
        gpu.set_device("cpu")
        refs = [vt.time_response(ac, cond, sett, t_end=0.04, store="strengths", **c) for c in cases]
        got = vt.time_response_batch(ac, cond, sett, cases=cases, t_end=0.04, store="strengths", n_jobs=2)
    finally:
        gpu.set_device(old_dev)

    assert len(got) == 2
    for res, ref in zip(got, refs, strict=True):
        _assert_time_response_bit_identical(res, ref)


# ---------------------------------------------------------------------------
# 2. Python free_flight_batch bit-for-bit parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_free_flight_batch_three_cases_bit_identical(n_jobs):
    """3 cases (different initial_state, dofs, thrust, controls, gust) equal 3 single calls bit for bit."""
    ac = _wing_tail()
    cond = vt.FlightCondition(V_inf=20.0, rho=1.225, alpha=math.radians(2.0))
    sett = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=4, chord_spacing="uniform")
    mass = 250.0
    inertia = np.array([[50.0, 0.0, -2.0], [0.0, 75.0, 0.0], [-2.0, 0.0, 100.0]])

    cases = [
        {
            "dofs": ("z", "pitch"),
            "initial_state": {"pitch_dot": math.radians(3.0)},
            "thrust": lambda t: (np.array([-20.0, 0.0, 0.0]), np.array([0.0, 2.0, 0.0])),
        },
        {
            "dofs": ("z",),
            "initial_state": {"z": 0.05, "z_dot": -0.2},
            "motion": {"pitch": lambda t: math.radians(1.0) * math.sin(10.0 * t)},
            "thrust": lambda t, st: (np.array([-15.0, 0.0, -5.0 * st.z_dot]), np.zeros(3)),
            "thrust_point": np.array([0.3, 0.0, 0.1]),
        },
        {
            "dofs": ("z", "pitch"),
            "controls": {"elevator": lambda t, st: math.radians(1.5) + 0.05 * st.pitch_dot},
            "gust": vt.one_minus_cosine(amplitude=1.5, length=5.0, direction="vertical", x_front=0.0),
            "initial_wake": "steady",
            "initial_wake_length": 6.0,
        },
    ]

    old_dev = gpu.get_device()
    try:
        gpu.set_device("cpu")
        refs = [
            vt.free_flight(ac, cond, sett, mass=mass, inertia=inertia, n_steps=5, **c)
            for c in cases
        ]
        got = vt.free_flight_batch(
            ac, cond, sett, cases=cases, mass=mass, inertia=inertia, n_steps=5, n_jobs=n_jobs,
        )
    finally:
        gpu.set_device(old_dev)

    assert len(got) == 3
    for res, ref in zip(got, refs, strict=True):
        _assert_free_flight_bit_identical(res, ref)


# ---------------------------------------------------------------------------
# 3. Input validation checks (Python batch functions)
# ---------------------------------------------------------------------------


def test_time_response_batch_input_checks():
    """Empty cases, unknown key, shared key in a case, and bad case value raise InputError with index."""
    ac = _flapped_wing()
    cond = vt.FlightCondition(V_inf=25.0, rho=1.225, alpha=math.radians(3.0))
    sett = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=4, chord_spacing="uniform")

    # Empty list
    with pytest.raises(InputError, match="cases"):
        vt.time_response_batch(ac, cond, sett, cases=[], n_steps=3)

    # Non-mapping case item
    with pytest.raises(InputError, match=r"cases\[1\]"):
        vt.time_response_batch(ac, cond, sett, cases=[{}, "bad"], n_steps=3)  # type: ignore[list-item]

    # Unknown key in case
    with pytest.raises(InputError, match=r"cases\[1\].*bogus"):
        vt.time_response_batch(ac, cond, sett, cases=[{}, {"bogus": 1}], n_steps=3)

    # Shared key in case
    for shared_key, shared_val in (("n_steps", 4), ("dt", 0.01), ("store", "loads"), ("n_jobs", 1)):
        with pytest.raises(InputError, match=rf"cases\[0\].*{shared_key}"):
            vt.time_response_batch(ac, cond, sett, cases=[{shared_key: shared_val}], n_steps=3)

    # Bad case value (error names the case index, no partial list)
    with pytest.raises(InputError, match=r"cases\[1\]"):
        vt.time_response_batch(
            ac, cond, sett,
            cases=[{}, {"motion": {"heave": [0.0, 0.0, 0.0, 0.0]}}],
            n_steps=3,
            n_jobs=2,
        )

    with pytest.raises(InputError, match=r"cases\[2\]"):
        vt.time_response_batch(
            ac, cond, sett,
            cases=[{}, {}, {"initial_wake": "impulsive", "initial_wake_length": 5.0}],
            n_steps=3,
        )

    # Invalid n_jobs
    with pytest.raises(InputError, match="n_jobs"):
        vt.time_response_batch(ac, cond, sett, cases=[{}], n_steps=2, n_jobs=0)


def test_free_flight_batch_input_checks():
    """Empty cases, unknown key, shared key in a case, and bad case value raise InputError with index."""
    ac = _wing_tail()
    cond = vt.FlightCondition(V_inf=20.0, rho=1.225, alpha=math.radians(2.0))
    sett = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=4, chord_spacing="uniform")
    mass = 250.0
    inertia = np.diag([50.0, 75.0, 100.0])

    # Empty list
    with pytest.raises(InputError, match="cases"):
        vt.free_flight_batch(ac, cond, sett, cases=[], mass=mass, inertia=inertia, n_steps=3)

    # Unknown key in case
    with pytest.raises(InputError, match=r"cases\[1\].*bogus"):
        vt.free_flight_batch(ac, cond, sett, cases=[{}, {"bogus": 1}], mass=mass, inertia=inertia, n_steps=3)

    # Shared key in case
    for shared_key, shared_val in (
        ("mass", 100.0),
        ("inertia", inertia),
        ("gravity", 9.81),
        ("coupling_tol", 1e-8),
        ("max_subiterations", 10),
        ("n_steps", 4),
    ):
        with pytest.raises(InputError, match=rf"cases\[1\].*{shared_key}"):
            vt.free_flight_batch(
                ac, cond, sett,
                cases=[{}, {shared_key: shared_val}],
                mass=mass, inertia=inertia, n_steps=3,
            )

    # Bad case value (initial_state on frozen DOF) names case index
    with pytest.raises(InputError, match=r"cases\[1\]"):
        vt.free_flight_batch(
            ac, cond, sett,
            cases=[{"dofs": ("z",)}, {"dofs": ("z",), "initial_state": {"pitch": 0.1}}],
            mass=mass, inertia=inertia, n_steps=3, n_jobs=2,
        )

    # Invalid shared mass fails before cases
    with pytest.raises(InputError):
        vt.free_flight_batch(ac, cond, sett, cases=[{}], mass=-10.0, inertia=inertia, n_steps=2)


# ---------------------------------------------------------------------------
# 4. Agent tools: parity, MCP, Gemini decoding, work budget and schemas
# ---------------------------------------------------------------------------

RECT = {"span_m": 6.0, "chord_m": 1.0}
RECT_FLAP = {
    "span_m": 6.0,
    "chord_m": 1.0,
    "controls": [
        {"name": "flap", "eta_start": 0.0, "eta_end": 1.0, "hinge_x_c": 0.75, "deflection_deg": 0.0},
    ],
}
FAST = {"n_panels": 4, "n_chord": 4}
INERTIA = {"xx": 50.0, "yy": 75.0, "zz": 100.0}


def _strip_dispatch_keys(payload: dict) -> dict:
    """Remove top-level dispatcher keys not present inside per-case items."""
    return {k: v for k, v in payload.items() if k not in ("tool", "execution_time_ms")}


@pytest.mark.parametrize("name", ["ventorum_time_response", "ventorum_free_flight"])
def test_tool_history_units(name):
    """The single and batch tools give velocity [m/s] and peak time [s] with units."""
    shared = {"wing": RECT, "settings": FAST, "n_steps": 3}
    if "free_flight" in name:
        shared.update(mass_kg=250.0, inertia_kg_m2=INERTIA)
    case = {"gust": {"kind": "sharp_edged", "amplitude_m_s": 1.25, "x_front_m": 1.0}}
    single = call_tool(name, {**shared, **case})
    batch = call_tool(name + "_batch", {**shared, "cases": [case]})
    assert single["status"] == batch["status"] == "success"
    for data in (single, batch["results"][0]):
        assert "gust_velocity" not in data and "peak_local_mach_time" not in data
        assert len(data["gust_velocity_m_s"]) == data["n_steps"] + 1
        assert data["peak_local_mach_time_s"] in data["time"]
    for schema in get_tool_schemas("mcp"):
        if schema["name"] in (name, name + "_batch"):
            assert "gust_velocity_m_s" in schema["description"]
            assert "peak_local_mach_time_s" in schema["description"]


@pytest.mark.parametrize("name", ["ventorum_time_response", "ventorum_free_flight"])
def test_agent_profile_drag_per_case(name):
    """A flat wing at zero incidence gives the requested drag in each single and batch call."""
    cd = 0.015
    shared = {
        "wing": {**RECT, "airfoil": {"cd0": cd}},
        "flight_condition": {"V_inf_m_s": 20.0, "alpha_deg": 0.0, "rho_kg_m3": 1.225},
        "settings": FAST,
        "n_steps": 2,
    }
    case = {}
    if name == "ventorum_free_flight":
        shared.update(mass_kg=250.0, inertia_kg_m2=INERTIA)
        case["dofs"] = []
    cases = [case, {**case, "profile_drag": True}, {**case, "profile_drag": False}]
    batch = call_tool(name + "_batch", {**shared, "cases": cases, "n_jobs": 1})
    assert batch["status"] == "success", batch
    off, on, explicit_off = batch["results"]
    assert off == explicit_off
    np.testing.assert_allclose(off["CD"], 0.0, atol=1e-14)
    np.testing.assert_allclose(on["CD"], cd, rtol=1e-12)
    if name == "ventorum_free_flight":
        drag = 0.5 * 1.225 * 20.0**2 * RECT["span_m"] * RECT["chord_m"] * cd
        assert on["steady_imbalance"]["force_body_N"][0] == pytest.approx(drag, rel=1e-12)
        assert off["steady_imbalance"]["force_body_N"][0] == pytest.approx(0.0, abs=1e-12)
    for args, result in zip(cases, batch["results"], strict=True):
        assert _strip_dispatch_keys(call_tool(name, {**shared, **args})) == result

    schemas = {s["name"]: s["inputSchema"]["properties"] for s in get_tool_schemas("mcp")}
    for props in (schemas[name], schemas[name + "_batch"]["cases"]["items"]["properties"]):
        assert props["profile_drag"]["type"] == "boolean"
        assert props["profile_drag"]["default"] is False
    bad = {"profile_drag": "false"}
    for tool, args in ((name, bad), (name + "_batch", {"cases": [case, bad]})):
        error = call_tool(tool, {**shared, **args})["error"]
        assert error["type"] == "invalid_input"
        assert "profile_drag" in error["message"]
        if tool.endswith("_batch"):
            assert "cases[1]" in error["message"]


def test_agent_time_response_batch_matches_single_tools():
    """ventorum_time_response_batch matches ventorum_time_response per case in order."""
    shared = {
        "wing": RECT_FLAP,
        "flight_condition": {"V_inf_m_s": 25.0, "alpha_deg": 3.0},
        "x_cg_m": 0.25,
        "n_steps": 5,
        "settings": FAST,
        "detail_level": "standard",
    }
    cases = [
        {"motion": {"pitch_deg": {"kind": "harmonic", "amplitude": 2.0, "frequency_hz": 1.5}}},
        {"controls": {"flap": {"kind": "step", "amplitude": 3.0, "t_start_s": 0.01}}},
        {
            "gust": {"kind": "one_minus_cosine", "amplitude_m_s": 2.0, "length_m": 4.0},
            "initial_wake": "steady",
            "initial_wake_length_m": 6.0,
        },
    ]

    singles = [_strip_dispatch_keys(call_tool("ventorum_time_response", {**shared, **c})) for c in cases]
    batch = call_tool("ventorum_time_response_batch", {**shared, "cases": cases})
    _strict_json(batch)
    assert batch["status"] == "success", batch
    assert batch["executive_summary"].startswith("[Ventorum RESULT]")
    assert batch["n_cases"] == 3
    assert len(batch["results"]) == 3
    for got, ref in zip(batch["results"], singles, strict=True):
        assert got == ref

    # Summary detail drops strip_cl and geometry in every case result.
    batch_sum = call_tool(
        "ventorum_time_response_batch",
        {**shared, "detail_level": "summary", "cases": cases[:2]},
    )
    _strict_json(batch_sum)
    assert batch_sum["status"] == "success", batch_sum
    for item in batch_sum["results"]:
        assert "strip_cl" not in item and "geometry" not in item

    # Gemini JSON-text controls inside cases decode cleanly through the dispatcher.
    gemini_batch = call_tool(
        "ventorum_time_response_batch",
        {
            **shared,
            "cases": [
                {"controls": json.dumps({"flap": {"kind": "step", "amplitude": 3.0, "t_start_s": 0.01}})},
            ],
        },
    )
    _strict_json(gemini_batch)
    assert gemini_batch["status"] == "success", gemini_batch
    assert gemini_batch["results"][0] == singles[1]


def test_agent_free_flight_batch_matches_single_tools():
    """ventorum_free_flight_batch matches ventorum_free_flight per case in order."""
    shared = {
        "wing": RECT_FLAP,
        "flight_condition": {"V_inf_m_s": 20.0, "alpha_deg": 2.0},
        "x_cg_m": 0.2,
        "mass_kg": 250.0,
        "inertia_kg_m2": {**INERTIA, "xz": -2.0},
        "n_steps": 5,
        "settings": FAST,
        "detail_level": "standard",
    }
    cases = [
        {
            "dofs": ["z", "pitch"],
            "initial_state": {"pitch_dot_deg_s": 3.0},
            "thrust": {"force_N": [-30.0, 0.0, 0.0], "moment_Nm": [0.0, 4.0, 0.0]},
        },
        {
            "dofs": ["z"],
            "initial_state": {"z_m": 0.05},
            "motion": {"pitch_deg": {"kind": "step", "amplitude": 1.0, "t_start_s": 0.01}},
        },
        {
            "dofs": ["z", "pitch"],
            "controls": {"flap": {"kind": "step", "amplitude": 2.0, "t_start_s": 0.01}},
            "gust": {"kind": "one_minus_cosine", "amplitude_m_s": 1.5, "length_m": 4.0},
            "initial_wake": "steady",
            "initial_wake_length_m": 6.0,
        },
    ]

    singles = [_strip_dispatch_keys(call_tool("ventorum_free_flight", {**shared, **c})) for c in cases]
    batch = call_tool("ventorum_free_flight_batch", {**shared, "cases": cases})
    _strict_json(batch)
    assert batch["status"] == "success", batch
    assert batch["executive_summary"].startswith("[Ventorum RESULT]")
    assert batch["n_cases"] == 3
    assert len(batch["results"]) == 3
    for got, ref in zip(batch["results"], singles, strict=True):
        assert got == ref


def test_agent_batch_tools_work_budget_sum_and_refusal():
    """Work estimate is the sum of single estimates; refusal triggers when the sum exceeds the budget."""
    # time_response: n_panels=20 -> n_strips=40, n_chord=8 -> n_bound=320.
    # For n_steps=100 (impulsive): single work = 100 * 320 * (100 * 40) = 1.28e8 <= 2e8.
    # Two cases: sum = 2.56e8 > 2e8 -> refused before any solve.
    over_tr = call_tool(
        "ventorum_time_response_batch",
        {
            "wing": RECT,
            "n_steps": 100,
            "settings": {"n_panels": 20, "n_chord": 8},
            "cases": [{}, {}],
        },
    )
    _strict_json(over_tr)
    assert over_tr["status"] == "error"
    assert over_tr["error"]["type"] == "invalid_input"
    assert "budget" in over_tr["error"]["message"].lower()

    # Steady initial wake rows enter the sum per case:
    # n_panels=10 -> n_strips=20, n_chord=4 -> n_bound=80, dx_w=0.25 m.
    # n_steps=20: impulsive single work = 20 * 80 * (20 * 20) = 6.4e5.
    # With initial_wake="steady", initial_wake_length_m=2000 -> n0=8000,
    # single work = 20 * 80 * (8020 * 20) = 2.5664e8 > 2e8 -> refused.
    over_tr_steady = call_tool(
        "ventorum_time_response_batch",
        {
            "wing": RECT,
            "n_steps": 20,
            "settings": {"n_panels": 10, "n_chord": 4},
            "cases": [{}, {"initial_wake": "steady", "initial_wake_length_m": 2000.0}],
        },
    )
    _strict_json(over_tr_steady)
    assert over_tr_steady["status"] == "error"
    assert over_tr_steady["error"]["type"] == "invalid_input"
    assert "budget" in over_tr_steady["error"]["message"].lower()

    # free_flight: max_subiterations=20, n_panels=20 -> n_strips=40, n_chord=8 -> n_bound=320.
    # n_steps=20: single work = 20 * 20 * 320 * (20 * 40) = 1.024e8 <= 2e8.
    # Two cases: sum = 2.048e8 > 2e8 -> refused before any solve.
    over_ff = call_tool(
        "ventorum_free_flight_batch",
        {
            "wing": RECT,
            "mass_kg": 250.0,
            "inertia_kg_m2": INERTIA,
            "n_steps": 20,
            "settings": {"n_panels": 20, "n_chord": 8},
            "cases": [{}, {}],
        },
    )
    _strict_json(over_ff)
    assert over_ff["status"] == "error"
    assert over_ff["error"]["type"] == "invalid_input"
    assert "budget" in over_ff["error"]["message"].lower()


@pytest.mark.parametrize("kind", ["time_response", "free_flight"])
def test_agent_batch_work_is_sum_of_single_estimates(kind, monkeypatch):
    """Include each case's starting wake in the shared work budget."""
    from ventorum.agent import tools

    estimates = []
    check_work = tools._check_call_work

    def record_work(work, *args, **kwargs):
        estimates.append(work)
        return check_work(work, *args, **kwargs)

    monkeypatch.setattr(tools, "_check_call_work", record_work)
    shared = {"wing": RECT, "n_steps": 2, "settings": FAST}
    if kind == "free_flight":
        shared.update(mass_kg=250.0, inertia_kg_m2=INERTIA, max_subiterations=3)
    cases = [{}, {"initial_wake": "steady", "initial_wake_length_m": 6.0}]
    for case in cases:
        result = call_tool(f"ventorum_{kind}", {**shared, **case})
        assert result["status"] == "success", result
    singles = list(estimates)
    estimates.clear()
    result = call_tool(f"ventorum_{kind}_batch", {**shared, "cases": cases, "n_jobs": 1})
    assert result["status"] == "success", result
    assert len(singles) == 2
    assert estimates == [sum(singles)]


@pytest.mark.parametrize("kind", ["time_response", "free_flight"])
def test_batch_prepares_shared_setup_once(kind, monkeypatch):
    """Build the shared lattice and mean-state solution once per batch."""
    from ventorum.unsteady import flight, response

    module = response if kind == "time_response" else flight
    calls = {"setup": 0, "base": 0}
    prepare = module._prepare_setup
    solve_base = module._solve_steady_base

    def prepare_once(*args, **kwargs):
        calls["setup"] += 1
        return prepare(*args, **kwargs)

    def base_once(*args, **kwargs):
        calls["base"] += 1
        return solve_base(*args, **kwargs)

    monkeypatch.setattr(module, "_prepare_setup", prepare_once)
    monkeypatch.setattr(module, "_solve_steady_base", base_once)
    kwargs = {"cases": [{}, {}, {}], "n_steps": 2, "n_jobs": 2}
    if kind == "free_flight":
        kwargs.update(mass=250.0, inertia=np.diag([50.0, 75.0, 100.0]))
    results = getattr(vt, f"{kind}_batch")(
        _flapped_wing(), vt.FlightCondition(V_inf=25.0),
        vt.SolverSettings(n_panels=4, n_chord=4), **kwargs,
    )
    assert len(results) == 3
    assert calls == {"setup": 1, "base": 1}


def test_agent_batch_tools_input_checks_mcp_and_schemas():
    """Invalid inputs, MCP tools/list + tools/call, and all schema export formats."""
    # Empty cases refused
    for tool_name, base in (
        ("ventorum_time_response_batch", {"wing": RECT, "n_steps": 3, "settings": FAST}),
        (
            "ventorum_free_flight_batch",
            {"wing": RECT, "mass_kg": 250.0, "inertia_kg_m2": INERTIA, "n_steps": 3, "settings": FAST},
        ),
    ):
        r_empty = call_tool(tool_name, {**base, "cases": []})
        _strict_json(r_empty)
        assert r_empty["status"] == "error" and r_empty["error"]["type"] == "invalid_input"

        # Unknown key in case 1
        r_unk = call_tool(tool_name, {**base, "cases": [{}, {"bogus": 1}]})
        assert r_unk["status"] == "error" and r_unk["error"]["type"] == "invalid_input"
        assert "cases[1]" in r_unk["error"]["message"] and "bogus" in r_unk["error"]["message"]

        # Shared key inside case 0
        r_shared = call_tool(tool_name, {**base, "cases": [{"n_steps": 2}]})
        assert r_shared["status"] == "error" and r_shared["error"]["type"] == "invalid_input"
        assert "cases[0]" in r_shared["error"]["message"] and "n_steps" in r_shared["error"]["message"]

    # Bad case value in free_flight_batch names cases[1]
    r_bad_ff = call_tool(
        "ventorum_free_flight_batch",
        {
            "wing": RECT,
            "mass_kg": 250.0,
            "inertia_kg_m2": INERTIA,
            "n_steps": 3,
            "settings": FAST,
            "cases": [{"dofs": ["z"]}, {"dofs": ["z"], "initial_state": {"pitch_deg": 2.0}}],
        },
    )
    assert r_bad_ff["status"] == "error" and r_bad_ff["error"]["type"] == "invalid_input"
    assert "cases[1]" in r_bad_ff["error"]["message"]

    # MCP tools/list and tools/call
    listed = _rpc({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    names = {t["name"] for t in listed["result"]["tools"]}
    assert {"ventorum_time_response_batch", "ventorum_free_flight_batch"} <= names

    called = _rpc({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "ventorum_time_response_batch",
            "arguments": {"wing": RECT, "n_steps": 3, "settings": FAST, "cases": [{}, {}]},
        },
    })
    assert called["result"]["isError"] is False
    body = json.loads(called["result"]["content"][0]["text"])
    assert body["status"] == "success" and body["n_cases"] == 2

    # Schema export in all four formats
    new_names = {"ventorum_time_response_batch", "ventorum_free_flight_batch"}
    for fmt in ("openai", "anthropic", "mcp", "gemini"):
        schemas = get_tool_schemas(fmt)
        _strict_json(schemas)
        found = {s["function"]["name"] for s in schemas} if fmt == "openai" else {s["name"] for s in schemas}
        assert new_names <= found
        if fmt == "gemini":
            for s in schemas:
                if s["name"] in new_names:
                    assert "additionalProperties" not in json.dumps(s)
                    assert "anyOf" not in json.dumps(s)


# ---------------------------------------------------------------------------
# 5. GPU sequential dispatch and GPU parity
# ---------------------------------------------------------------------------


def test_batch_runs_sequentially_when_gpu_selected(monkeypatch):
    """When _select_time_device selects 'gpu', batch functions do not spawn CPU worker threads."""
    ac = _flapped_wing()
    cond = vt.FlightCondition(V_inf=25.0, rho=1.225, alpha=math.radians(3.0))
    sett = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=4, chord_spacing="uniform")

    called_run_cases = []

    def _forbid_run_cases(*args, **kwargs):
        called_run_cases.append((args, kwargs))
        raise AssertionError("run_cases must not be called when GPU device is selected")

    monkeypatch.setattr("ventorum.unsteady.response._select_time_device", lambda *a, **kw: ("gpu", "float64", []))
    monkeypatch.setattr("ventorum.unsteady.response.run_cases", _forbid_run_cases)
    # Keep actual _solve_time_rings on CPU so this test runs without a GPU.
    old_dev = gpu.get_device()
    try:
        gpu.set_device("cpu")
        out = vt.time_response_batch(ac, cond, sett, cases=[{}, {}], n_steps=2, n_jobs=2)
    finally:
        gpu.set_device(old_dev)
    assert len(out) == 2
    assert called_run_cases == []


@pytest.mark.gpu
@pytest.mark.slow
def test_time_response_and_free_flight_batch_gpu_parity():
    """GPU batch runs sequentially on the GPU and matches single GPU calls bit for bit."""
    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")

    ac = _flapped_wing()
    wt = _wing_tail()
    cond = vt.FlightCondition(V_inf=25.0, rho=1.225, alpha=math.radians(3.0))
    sett = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=4, chord_spacing="uniform")
    mass = 250.0
    inertia = np.diag([50.0, 75.0, 100.0])

    tr_cases = [
        {"motion": {"pitch": lambda t: math.radians(2.0) * math.sin(6.0 * t)}},
        {"controls": {"flap": lambda t: math.radians(3.0) * math.sin(6.0 * t)}},
        {"gust": vt.one_minus_cosine(amplitude=2.0, length=4.0, direction="vertical", x_front=0.0)},
    ]
    ff_cases = [
        {"dofs": ("z", "pitch"), "initial_state": {"pitch_dot": math.radians(2.0)}},
        {"dofs": ("z",), "thrust": lambda t: (np.array([-20.0, 0.0, 0.0]), np.zeros(3))},
    ]

    old_dev, old_prec = gpu.get_device(), gpu._precision
    try:
        gpu.set_device("gpu")
        gpu.set_precision("float64")

        tr_refs = [vt.time_response(ac, cond, sett, n_steps=5, **c) for c in tr_cases]
        tr_got = vt.time_response_batch(ac, cond, sett, cases=tr_cases, n_steps=5, n_jobs=2)
        assert len(tr_got) == len(tr_refs)
        for got, ref in zip(tr_got, tr_refs, strict=True):
            assert got.device == "gpu"
            _assert_time_response_bit_identical(got, ref)

        ff_refs = [vt.free_flight(wt, cond, sett, mass=mass, inertia=inertia, n_steps=4, **c) for c in ff_cases]
        ff_got = vt.free_flight_batch(wt, cond, sett, cases=ff_cases, mass=mass, inertia=inertia, n_steps=4, n_jobs=2)
        assert len(ff_got) == len(ff_refs)
        for got, ref in zip(ff_got, ff_refs, strict=True):
            assert got.device == "gpu"
            _assert_free_flight_bit_identical(got, ref)
    finally:
        gpu.release()
        gpu.set_device(old_dev)
        gpu.set_precision(old_prec)
