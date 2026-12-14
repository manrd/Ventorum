"""Check the panel time marches through the agent and the MCP server."""

import json

import numpy as np
import pytest

import ventorum as vt
from ventorum.agent import call_tool, get_tool_schemas, handle_message, tools
from ventorum.agent.schemas import build_aircraft_from_spec, build_flight_condition_from_spec
from ventorum.panel3d.solver import PanelSolver
from ventorum.panel3d.unsteady import _PanelStepper


WING = {"span_m": 6.0, "chord_m": 1.0, "shape": "0012"}
FLAPPED = {**WING, "controls": [{"name": "flap", "eta_start": 0.25, "eta_end": 0.75, "hinge_x_c": 0.75}]}
FC = {"V_inf_m_s": 20.0, "alpha_deg": 2.0, "h_m": 0.6}
SETTINGS = {"solver": "panel3d", "n_panels": 4, "n_chord": 4, "panel_backend": "numpy"}
BODY = {"mass_kg": 250.0, "inertia_kg_m2": {"xx": 50.0, "yy": 75.0, "zz": 100.0}}
TOOLS = ("time_response", "free_flight", "time_response_batch", "free_flight_batch", "indicial_response")


def _mcp(tool, args):
    request = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
               "params": {"name": "ventorum_" + tool, "arguments": args}}
    reply = json.loads(handle_message(json.dumps(request, allow_nan=False)))["result"]
    assert reply["isError"] is False, reply
    return json.loads(reply["content"][0]["text"])


@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize("kutta,backend", [
    ("morino", "numpy"),
    ("pressure", "numpy"),
    pytest.param("pressure", "gpu", marks=pytest.mark.gpu),
])
def test_panel_agent_and_mcp_match_python(tool, kutta, backend, monkeypatch):
    """Use the same resolution, moving flap and gust through all three interfaces."""
    if backend == "gpu":
        from ventorum import gpu

        if not gpu.available() or not gpu.warp_available():
            pytest.skip("The panel march needs CUDA and Warp.")
        monkeypatch.setattr(gpu, "_precision", "float64")
    cfg = {**SETTINGS, "panel_backend": backend}
    if kutta == "pressure":
        cfg["panel_kutta"] = kutta
    args = {"wing": FLAPPED, "flight_condition": FC, "settings": cfg, "resolution": 1.5}
    ac = build_aircraft_from_spec(wing=FLAPPED)
    fc = build_flight_condition_from_spec(FC)
    settings = vt.SolverSettings(solver_type="panel3d", n_panels=4, n_chord=4, panel_backend=backend, panel_kutta=kutta)
    py = {"resolution": 1.5}
    if tool == "indicial_response":
        args.update(kind="control", control="flap", s_end=1.0)
        py.update(kind="control", control="flap", s_end=1.0)
    else:
        args.update(n_steps=2, store="strengths")
        py.update(n_steps=2, store="strengths")
        flap = [0.0, 0.1, 0.2]
        case = {
            "controls": {"flap": {"kind": "samples", "values": flap}},
            "gust": {"kind": "one_minus_cosine", "amplitude_m_s": 0.5, "length_m": 2.0},
            "initial_wake": "steady", "initial_wake_length_m": 8.0,
        }
        ref = {
            "controls": {"flap": np.radians(flap)}, "gust": vt.one_minus_cosine(0.5, 2.0, "vertical"),
            "initial_wake": "steady", "initial_wake_length": 8.0,
        }
        if tool.startswith("free_flight"):
            args.update(BODY)
            py.update(mass=250.0, inertia=np.diag([50.0, 75.0, 100.0]))
            dofs = ["z"] if kutta == "pressure" else []
            case.update(dofs=dofs)
            ref.update(dofs=tuple(dofs))
        if tool.endswith("_batch"):
            args.update(cases=[case], n_jobs=1)
            py.update(cases=[ref], n_jobs=1)
        else:
            args.update(case)
            py.update(ref)
    expected = getattr(vt, tool)(ac, fc, settings, **py)
    if tool.endswith("_batch"):
        expected = expected[0]
    for result in (call_tool(tool, args), _mcp(tool, args)):
        json.dumps(result, allow_nan=False)
        assert result["status"] == "success", result
        assert result["settings_used"]["solver_used"] == "panel3d"
        assert result["settings_used"]["n_chord_used"] == 6
        assert result["settings_used"]["panel_kutta"] == kutta
        data = result["results"][0] if tool.endswith("_batch") else result
        assert data["solver_type"] == "panel3d"
        if backend == "numpy":
            assert data["device"] == "cpu"
        else:
            assert data["device"] == "gpu"
        assert data["settings_used"]["panel_kutta"] == kutta
        assert data["device"] == data["settings_used"]["device"] == expected.device
        assert data["precision"] == data["settings_used"]["precision"] == expected.precision
        assert data["trust"] == tools.trust_payload(expected.trust)
        assert data["trust_notes"] == expected.trust_notes
        diagnostics = [note for note in data["trust_notes"] if "Pressure Kutta" in note]
        histories = 2 if tool == "indicial_response" else 1
        assert len(diagnostics) == (histories if kutta == "pressure" else 0)
        for note in diagnostics:
            assert "Maximum Newton iterations" in note and "Largest absolute edge pressure jump" in note
            assert note in data["notes"] and note in data["trust"]["warnings"]
        for field in ("time", "CL", "CD", "CY", "Cl", "Cm", "Cn"):
            np.testing.assert_allclose(data[field], getattr(expected, field), rtol=1e-12, atol=1e-14)
        if tool != "indicial_response":
            np.testing.assert_allclose(data["controls_rad"]["flap"], np.radians(flap), rtol=1e-12, atol=1e-14)
            np.testing.assert_allclose(data["gust_velocity_m_s"], expected.gust_velocity, rtol=1e-12, atol=1e-14)
            for field in ("mu_body", "sigma_body", "cp", "mu_wake", "wake_corners"):
                np.testing.assert_allclose(data[field], getattr(expected, field), rtol=1e-12, atol=1e-14)


def test_pressure_nonconvergence_reaches_agent_and_mcp(monkeypatch):
    """Keep the warning and the trust penalty when the pressure iteration fails."""
    from ventorum.panel3d import kutta

    monkeypatch.setattr(kutta, "MAX_ITERATIONS", 0)
    cfg = {**SETTINGS, "panel_kutta": "pressure"}
    args = dict(wing=WING, flight_condition=FC, settings=cfg, n_steps=2)
    settings = vt.SolverSettings(solver_type="panel3d", panel_kutta="pressure", panel_backend="numpy",
                                 n_panels=4, n_chord=4)
    expected = vt.time_response(build_aircraft_from_spec(wing=WING), build_flight_condition_from_spec(FC),
                                settings, n_steps=2)
    assert any("Pressure Kutta did not converge" in note for note in expected.trust_notes)
    for data in (call_tool("time_response", args), _mcp("time_response", args)):
        assert data["trust_notes"] == expected.trust_notes
        assert data["trust"] == tools.trust_payload(expected.trust)


def test_only_time_march_schemas_add_panel_settings():
    schemas = {t["name"]: t["inputSchema"]["properties"] for t in get_tool_schemas("mcp")}
    for name in (*TOOLS, "wing_analysis", "dynamic_derivatives"):
        props = schemas["ventorum_" + name]
        settings = props["settings"]["properties"]
        assert ("panel3d" in settings["solver"]["enum"]) == (name in TOOLS)
        assert ("resolution" in props) == (name in TOOLS)
        if name in TOOLS:
            assert settings["panel_kutta"]["enum"] == ["morino", "pressure"]
            assert props["resolution"]["exclusiveMinimum"] == 0


@pytest.mark.parametrize("extra", [
    {"resolution": False},
    {"resolution": 0.0},
    {"resolution": 1.0e9},
    {"settings": {**SETTINGS, "panel_kutta": "unknown"}},
    {"settings": {**SETTINGS, "panel_kutta": True}},
    {"settings": {"solver": "vlm", "panel_kutta": "pressure"}},
    {"settings": {**SETTINGS, "fixed_control_points": True}},
    {"settings": {**SETTINGS, "panel_backend": "unavailable"}},
    {"settings": {"solver": "vlm", "panel_backend": "numpy"}},
    {"settings": {"solver": "vlm"}, "resolution": 1.5},
    {"flight_condition": {**FC, "mach": 0.1}},
    {"profile_drag": True},
])
def test_panel_invalid_inputs(extra):
    out = call_tool("time_response", {"wing": WING, "settings": SETTINGS, "n_steps": 1, **extra})
    json.dumps(out, allow_nan=False)
    assert out["status"] == "error" and out["error"]["type"] in ("invalid_input", "invalid_method"), out


def test_auto_fit_keeps_the_panel_count_and_step_tied(monkeypatch):
    """Use the full mesh for a fit. Refuse an explicit count above the same limit."""
    monkeypatch.setattr(tools, "MAX_TOTAL_PANELS", 108)
    cfg = {"solver": "panel3d", "panel_backend": "numpy", "n_chord": 4,
           "panel_chord_spacing": "uniform", "panel_wake_length_m": 20.0}
    args = {"wing": WING, "settings": cfg, "flight_condition": FC, "resolution": 1.5, "n_steps": 1}
    out = call_tool("time_response", args)
    assert out["status"] == "success", out
    used = out["settings_used"]
    assert used["n_panels"] == 4 and used["n_chord_used"] == 6
    assert "n_panels=80 to n_panels=4" in used["mesh_note"]
    assert used["panel_chord_spacing"] == "uniform" and used["panel_wake_length_m"] == 20.0
    assert out["time"][1] == pytest.approx(WING["chord_m"] / (6 * FC["V_inf_m_s"]), rel=1e-12)
    refused = call_tool("time_response", {**args, "settings": {**cfg, "n_panels": 5}})
    assert refused["error"]["type"] == "invalid_input" and "108" in refused["error"]["message"]


@pytest.mark.parametrize("dt", [1.0e-200, 1.0e-320])
def test_panel_extreme_step_is_a_budget_refusal(dt):
    out = call_tool("time_response", {"wing": WING, "settings": SETTINGS, "t_end_s": 1.0, "dt_s": dt})
    assert out["error"]["type"] == "invalid_input"
    assert "budget" in out["error"]["message"]


@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize("kutta", ["morino", "pressure"])
def test_panel_budget_precedes_the_solve(monkeypatch, tool, kutta):
    """Count both indicial marches, every batch item and all coupling iterations."""
    args = {"wing": WING, "settings": SETTINGS, "flight_condition": FC, "resolution": 1.5}
    ac = build_aircraft_from_spec(wing=WING)
    fc = build_flight_condition_from_spec(FC)
    sett = vt.SolverSettings(solver_type="panel3d", n_panels=4, n_chord=4, panel_backend="numpy")
    if kutta == "pressure":
        args["settings"] = {**SETTINGS, "panel_kutta": kutta}
        sett.panel_kutta = kutta
    if tool == "indicial_response":
        args.update(kind="alpha", s_end=1.0)
        limit = vt.indicial_response(ac, fc, sett, kind="alpha", s_end=1.0, resolution=1.5, estimate_only=True)
    else:
        args.update(t_end_s=0.025)
        limit = vt.time_response(ac, fc, sett, t_end=0.025, resolution=1.5, estimate_only=True)
        if tool.startswith("free_flight"):
            args.update(**BODY, max_subiterations=3)
            limit *= 3
        if tool.endswith("_batch"):
            args.update(cases=[{}, {}])
            limit *= 2

    def fail(*args, **kwargs):
        pytest.fail("An over-budget call must stop before assembly.")

    monkeypatch.setattr(PanelSolver, "_pair_system", fail)
    monkeypatch.setattr(PanelSolver, "_matrices", fail)
    monkeypatch.setattr(tools, "MAX_CALL_WORK", limit - 1)
    out = call_tool(tool, args)
    assert out["status"] == "error" and out["error"]["type"] == "invalid_input", out
    assert f"estimated work is {limit} units" in out["error"]["message"]


@pytest.mark.parametrize("height,flap", [(None, False), (0.6, False), (None, True), (0.6, True)])
def test_panel_estimate_covers_counted_work(monkeypatch, height, flap):
    """Count actual body and wake pairs, factorizations and triangular solves."""
    counts = dict(body=0, wake=0, lu=0.0, triangular=0.0, woodbury=0.0)

    def count(name, key, cost):
        original = getattr(PanelSolver, name)

        def wrapped(solver, *args, **kwargs):
            counts[key] += cost(solver, *args)
            return original(solver, *args, **kwargs)

        monkeypatch.setattr(PanelSolver, name, wrapped)

    count("_pair_system", "body", lambda s, a, b, *_: len(s.centroids) * (len(a) + (0 if b is None else len(b))))
    count("_matrices", "body", lambda s, points, panels: len(points) * len(panels))
    count("_doublet", "wake", lambda s, points, panels: len(points) * len(panels))
    count("_factorize", "lu", lambda s, a: tools._lu_work(len(a)))
    count("_lu_solve", "triangular", lambda s, lu, rhs: 2 * len(rhs) * rhs.size / tools._RING_PAIR_FLOPS)
    solve = _PanelStepper._solve

    def counted_solve(stepper, rhs, first):
        if first is not None:
            counts["woodbury"] += tools._lu_work(len(first))
        return solve(stepper, rhs, first)

    monkeypatch.setattr(_PanelStepper, "_solve", counted_solve)
    ac = build_aircraft_from_spec(wing=FLAPPED if flap else WING)
    fc = vt.FlightCondition(V_inf=20.0, alpha=0.02, beta=0.01, h=height)
    sett = vt.SolverSettings(solver_type="panel3d", n_panels=4, n_chord=6, panel_backend="numpy", panel_cache=False)
    options = {"n_steps": 4, "motion": {"pitch": lambda t: 0.1 * t}}
    if flap:
        options["controls"] = {"flap": lambda t: 0.2 * t}
    for wake in ("impulsive", "steady"):
        counts.update(dict.fromkeys(counts, 0))
        estimate = vt.time_response(ac, fc, sett, initial_wake=wake, estimate_only=True, **options)
        assert estimate == tools._time_march_work(
            ac, sett, fc, n_steps=4, dt_s=None, t_end_s=None,
            initial_wake=wake, controls=("flap",) if flap else (),
        )
        assert sum(counts.values()) == 0.0
        vt.time_response(ac, fc, sett, initial_wake=wake, **options)
        print("Panel work", height, flap, wake, counts, "estimate", estimate)
        assert counts["wake"] > 0 and counts["body"] > 0 and counts["lu"] > 0 and counts["triangular"] > 0
        assert counts["woodbury"] > 0
        assert sum(counts.values()) <= estimate <= 3 * sum(counts.values())
