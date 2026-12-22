# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests of the 2D airfoil geometry and polar agent tools."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from ventorum.aero.xfoil_runner import resolve_xfoil_executable, xfoil_version
from ventorum.agent import call_tool
from ventorum.agent.mcp_server import handle_message
from ventorum.agent.schemas import get_tool_schemas
from ventorum.airfoil import airfoil, write_lednicer


def strict_json(payload: dict[str, Any]) -> dict[str, Any]:
    """Ensure the payload is strict JSON (no NaN, no infinity)."""
    return json.loads(json.dumps(payload, allow_nan=False))


def _sample_lednicer_text(tmp_path) -> str:
    """Build a Lednicer-format coordinate text for a symmetric airfoil."""
    shape = airfoil("0012", n_points=41)
    p = tmp_path / "sample.led"
    write_lednicer(shape, p, precision=6)
    return p.read_text()


# ── Airfoil geometry tool ───────────────────────────────────────────────────


def test_airfoil_geometry_naca2412():
    """NACA 2412 geometry: check coordinates, thickness, camber and TE gap."""
    res = call_tool("ventorum_airfoil_geometry", {"section": "NACA 2412"})
    strict_json(res)
    assert res["status"] == "success", res
    assert res["name"] == "NACA 2412"
    assert "coordinates" in res
    # One key per output: the coordinates are the normalized ones.
    assert "normalized_coordinates" not in res
    coords = np.array(res["coordinates"], dtype=float)
    assert coords.ndim == 2 and coords.shape[1] == 2
    assert coords.shape[0] >= 10

    # NACA 2412: 12 % thickness at 30 % chord, 2 % camber at 40 % chord
    assert res["max_thickness"] == pytest.approx(0.12, abs=0.005)
    assert res["max_thickness_x"] == pytest.approx(0.30, abs=0.05)
    assert res["max_camber"] == pytest.approx(0.02, abs=0.003)
    assert res["max_camber_x"] == pytest.approx(0.40, abs=0.05)

    assert "trailing_edge_gap" in res
    assert res["trailing_edge_gap"] >= 0.0
    assert res["problems"] == []
    for repeated in ("te_gap", "thickness", "camber", "normalized_coordinates"):
        assert repeated not in res
    assert coords[0, 0] == pytest.approx(1.0, abs=1e-3)  # trailing edge at unit chord


def test_airfoil_geometry_lednicer(tmp_path):
    """Airfoil geometry tool correctly parses Lednicer format text."""
    text = _sample_lednicer_text(tmp_path)
    res = call_tool("ventorum_airfoil_geometry", {"section": text})
    strict_json(res)
    assert res["status"] == "success", res
    assert "coordinates" in res
    coords = np.array(res["coordinates"], dtype=float)
    assert coords.ndim == 2 and coords.shape[1] == 2
    assert res["max_thickness"] == pytest.approx(0.12, abs=0.005)
    assert res["problems"] == []


def test_airfoil_geometry_flap_and_repanel():
    """Airfoil geometry tool repanels nodes and deflects plain flap."""
    res = call_tool(
        "ventorum_airfoil_geometry",
        {
            "section": "NACA 0012",
            "n_panels": 80,
            "flap": {"x_hinge": 0.75, "deflection_deg": 10.0},
        },
    )
    strict_json(res)
    assert res["status"] == "success", res
    assert len(res["coordinates"]) >= 81
    assert all("monotonic" in p for p in res["problems"])


def test_airfoil_geometry_invalid_input():
    """Invalid section specification returns invalid_input error."""
    res = call_tool("ventorum_airfoil_geometry", {"section": "NOT_AN_AIRFOIL_12345"})
    strict_json(res)
    assert res["status"] == "error", res
    assert res["error"]["type"] == "invalid_input", res


def test_airfoil_geometry_panel_limit():
    """Repanel count above the limit is refused."""
    res = call_tool(
        "ventorum_airfoil_geometry",
        {"section": "NACA 0012", "n_panels": 5000},
    )
    strict_json(res)
    assert res["status"] == "error", res
    assert res["error"]["type"] == "invalid_input", res
    assert "limit" in res["error"]["message"].lower()


# ── Airfoil polar tool ──────────────────────────────────────────────────────


def test_airfoil_polar_ventorum2d_naca0012():
    """Ventorum-2D on NACA 0012 (Re 1e6, alpha 0 to 4) returns converged points."""
    res = call_tool(
        "ventorum_airfoil_polar",
        {
            "section": "NACA 0012",
            "Re": 1.0e6,
            "alphas_deg": [0.0, 1.0, 2.0, 3.0, 4.0],
            "source": "ventorum2d",
        },
    )
    strict_json(res)
    assert res["status"] == "success", res
    assert res["source"] == "ventorum2d"
    assert "options" in res
    assert res["options"]["base_drag"] is False
    assert "warnings" in res
    assert "alpha" not in res  # one key per output
    assert len(res["alpha_deg"]) == 5
    assert len(res["Cl"]) == 5
    assert len(res["Cd"]) == 5
    assert len(res["Cm"]) == 5
    assert len(res["converged"]) == 5
    assert all(res["converged"]), res["converged"]
    assert res["Cl"][0] == pytest.approx(0.0, abs=0.02)
    assert res["Cl"][4] > res["Cl"][0]
    assert res["transition_positions"] is not None
    assert len(res["transition_positions"]) == 5


@pytest.mark.slow
@pytest.mark.parametrize("base_drag", [False, True])
def test_airfoil_polar_base_drag_matches_python_and_mcp(base_drag):
    """Use an open edge and a moment reference away from the quarter chord."""
    from ventorum.panel2d.viscous import solve_viscous

    args = {"section": "0012", "Re": 1e6, "alphas_deg": [2.0], "n_panels": 120,
            "moment_ref": [0.5, 0.1], "base_drag": base_drag}
    shape = airfoil("0012").normalized().repanel(n_panels=120)
    expected = solve_viscous(shape, [2.0], 1e6, chord_ref=1.0, moment_ref=(0.5, 0.1),
                             tol=1e-4, base_drag=base_drag)
    assert np.all(expected.converged)
    name = "ventorum_airfoil_polar"
    msg = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}}
    reply = json.loads(handle_message(json.dumps(msg)))["result"]
    assert reply["isError"] is False, reply
    for result in (call_tool(name, args), json.loads(reply["content"][0]["text"])):
        strict_json(result)
        assert result["status"] == "success", result
        assert result["options"]["base_drag"] is base_drag
        assert result["converged"] == [True]
        for key, digits in (("Cl", 6), ("Cd", 7), ("Cm", 6)):
            assert result[key] == [round(float(x), digits) for x in np.atleast_1d(getattr(expected, key))]


def test_airfoil_base_drag_schema_and_validation(no_subprocess):
    """Only Ventorum-2D can add base drag. Reject invalid requests before a solve."""
    schemas = {s["name"]: s["inputSchema"]["properties"] for s in get_tool_schemas("mcp")}
    name = "ventorum_airfoil_polar"
    prop = schemas[name]["base_drag"]
    assert prop["type"] == "boolean" and prop["default"] is False
    assert "base_drag" not in schemas["ventorum_airfoil_geometry"]
    args = {"section": "0012", "Re": 1e6, "alphas_deg": [2.0]}
    for value in (1, "true", None):
        result = call_tool(name, {**args, "base_drag": value})
        assert result["error"]["type"] == "invalid_input"
        assert "base_drag" in result["error"]["message"]
    result = _mcp_call(name, {**args, "source": "xfoil", "base_drag": True})
    assert result["error"]["type"] == "invalid_method"
    assert "base_drag" in result["error"]["message"]
    assert no_subprocess == []


def test_airfoil_polar_limits_blas_for_probe_and_sweep(monkeypatch):
    """The inviscid budget probe and the viscous sweep share one BLAS limit."""
    from functools import wraps

    from ventorum.panel2d import viscous
    from ventorum.utils import parallel

    controller = parallel._blas_controller()
    if controller is None:
        pytest.skip("No BLAS controller")
    blas = controller.select(user_api="blas")
    before = [lib["num_threads"] for lib in blas.info()]
    calls = []

    def checked(func):
        @wraps(func)
        def run(*args, **kwargs):
            calls.append(func.__name__)
            assert parallel._blas_depth > 0
            assert all(lib["num_threads"] == 1 for lib in blas.info())
            return func(*args, **kwargs)

        return run

    monkeypatch.setattr(viscous, "zero_lift_angle", checked(viscous.zero_lift_angle))
    monkeypatch.setattr(viscous, "solve_viscous", checked(viscous.solve_viscous))
    result = call_tool("ventorum_airfoil_polar", {
        "section": "0012", "Re": 1e6, "alphas_deg": [0.0], "n_panels": 80,
    })
    assert result["status"] == "success", result
    assert calls[:2] == ["zero_lift_angle", "solve_viscous"]
    assert [lib["num_threads"] for lib in blas.info()] == before


def test_airfoil_polar_range_input():
    """Polar tool accepts alpha range parameters."""
    res = call_tool(
        "ventorum_airfoil_polar",
        {
            "section": "NACA 0012",
            "Re": 1.0e6,
            "alpha_start_deg": 0.0,
            "alpha_end_deg": 2.0,
            "alpha_step_deg": 1.0,
            "source": "ventorum2d",
        },
    )
    strict_json(res)
    assert res["status"] == "success", res
    assert res["alpha_deg"] == [0.0, 1.0, 2.0]
    assert all(res["converged"])


def test_airfoil_polar_with_flap_and_ground():
    """Polar tool with plain flap and ground effect runs correctly."""
    res = call_tool(
        "ventorum_airfoil_polar",
        {
            "section": "NACA 0012",
            "Re": 1.0e6,
            "alphas_deg": [0.0, 2.0],
            "flap": {"x_hinge": 0.75, "deflection_deg": 5.0},
            "h_c": 1.0,
            "source": "ventorum2d",
        },
    )
    strict_json(res)
    assert res["status"] == "success", res
    assert len(res["Cl"]) == 2
    assert res["converged"] == [True, True], res
    assert res["Cl"][1] > res["Cl"][0] > 0
    assert all(cd > 0 for cd in res["Cd"])
    assert res["h_c"] == 1.0 and res["flap"]["deflection_deg"] == 5.0


@pytest.mark.parametrize("chord", [0.25, 2.0])
def test_airfoil_polar_uses_section_chords_for_wake_and_transition(chord):
    """Hold the physical flow fixed. Even a trip aft of chord_ref must apply."""
    from ventorum.panel2d.viscous import solve_viscous

    shape = airfoil("2412").normalized().repanel(n_panels=120)
    angles = [0.0, 4.0]
    direct = solve_viscous(shape, angles, 1e6, chord_ref=1.0, moment_ref=(0.25, 0.0),
                           xtr=(0.4, 1.0), wake_length=1.0, tol=1e-4)
    assert direct.converged.all()
    result = call_tool("ventorum_airfoil_polar", {
        "section": "2412", "Re": 1e6 * chord, "alphas_deg": angles, "chord_ref": chord,
        "moment_ref": [0.25, 0.0], "xtr_top": 0.4, "n_panels": 120,
    })
    strict_json(result)
    assert result["converged"] == [True, True], result
    assert not any("wake length" in w for w in result["warnings"])
    for key, scale, digits in (("Cl", chord, 6), ("Cd", chord, 7), ("Cm", chord**2, 6)):
        np.testing.assert_allclose(result[key], getattr(direct, key) / scale, rtol=0, atol=0.5 * 10**-digits)
    np.testing.assert_allclose(result["transition_positions"], direct.transition_positions, rtol=0, atol=5e-6)


def test_overlapping_polar_calls_read_their_own_solver_notes(monkeypatch):
    import threading
    import warnings
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from ventorum.panel2d import viscous

    barrier = threading.Barrier(2, timeout=10)
    filters = warnings.filters

    def solve(shape, angles, re, **kwargs):
        barrier.wait()
        assert warnings.filters is filters
        return SimpleNamespace(alpha=angles, Cl=[0.2], Cd=[0.01], Cm=[0.0], converged=[True],
                               transition_positions=[(0.5, 0.5)],
                               reason=[f"converged; near-wake sawtooth: check {re:g}; do not use its loads"])

    monkeypatch.setattr(viscous, "solve_viscous", solve)

    def call(re):
        return call_tool("ventorum_airfoil_polar", {"section": "0012", "Re": re, "alphas_deg": [0.0]})

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(call, [500000, 600000]))
    assert warnings.filters is filters
    for result, re in zip(results, [500000, 600000]):
        assert result["status"] == "success", result
        assert len(result["warnings"]) == 1
        assert f"check {re}; do not use its loads" in result["warnings"][0]


def test_airfoil_polar_reports_the_two_solution_note(monkeypatch):
    """The agent airfoil tool reports the two-solution note of a flagged angle as a warning."""
    from types import SimpleNamespace

    from ventorum.panel2d import viscous

    def solve(shape, angles, re, **kwargs):
        return SimpleNamespace(
            alpha=angles, Cl=[0.2], Cd=[0.01], Cm=[0.0], converged=[True], transition_positions=[(0.5, 0.5)],
            reason=["converged; two converged solutions at this closed sharp trailing edge: cold start at the "
                    "angle: Cl = 0.2, Cd = 0.01, Cm = 0; warm start from 3 deg: Cl = 0.3, Cd = 0.01, "
                    "Cm = 0. Trust rating UNRELIABLE."])

    monkeypatch.setattr(viscous, "solve_viscous", solve)
    result = call_tool("ventorum_airfoil_polar", {"section": "0012", "Re": 1e6, "alphas_deg": [0.0]})
    assert result["status"] == "success", result
    assert any("two converged solutions" in w for w in result["warnings"]), result["warnings"]


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_airfoil_polar_gives_the_higher_lift_solution_of_a_pair(monkeypatch, sign):
    """The tool gives all values of the solution with the higher lift and says so.

    Angle 1 keeps the higher solution already, angle 2 has it as the second
    solution, angle 3 has no pair. With hysteresis the values stay those of
    the first pass.
    """
    from types import SimpleNamespace

    from ventorum.panel2d import viscous

    def row(cl, xtr):
        return {"Cl": sign * cl, "Cd": 0.01 + cl / 100, "Cm": -sign * cl / 10, "transition_positions": (xtr, 1.0)}

    pairs = [(row(1.2, 0.1), row(1.1, 0.2)), (row(1.1, 0.2), row(1.2, 0.1)), (row(0.5, 0.4), None)]

    def solve(shape, angles, re, **kwargs):
        rows = [p for p, _ in pairs]
        details = [{} if o is None else {"two_solutions": {"primary": p, "other": o}} for p, o in pairs]
        return SimpleNamespace(alpha=angles, converged=[True] * 3, reason=["converged"] * 3, details=details,
                               **{key: [r[key] for r in rows] for key in ("Cl", "Cd", "Cm", "transition_positions")})

    monkeypatch.setattr(viscous, "solve_viscous", solve)
    call = {"section": "0012", "Re": 1e6, "alphas_deg": [4.0, 6.0, 8.0]}
    result = call_tool("ventorum_airfoil_polar", call)
    assert result["status"] == "success", result
    assert result["Cl"] == pytest.approx([sign * 1.2, sign * 1.2, sign * 0.5])
    assert result["Cd"] == pytest.approx([0.022, 0.022, 0.015])
    assert result["Cm"] == pytest.approx([-sign * 0.12, -sign * 0.12, -sign * 0.05])
    assert result["transition_positions"] == [[0.1, 1.0], [0.1, 1.0], [0.4, 1.0]]
    named = [w for w in result["warnings"] if "higher lift" in w]
    assert len(named) == 1 and "alpha = 6 deg" in named[0]
    both = call_tool("ventorum_airfoil_polar", {**call, "hysteresis": True})
    assert both["Cl"] == pytest.approx([sign * 1.2, sign * 1.1, sign * 0.5])
    assert not any("higher lift" in w for w in both["warnings"])


def test_airfoil_polar_reports_a_stopped_two_solution_check(monkeypatch):
    """The agent airfoil tool reports an angle whose two-solution check stopped before its last route."""
    from types import SimpleNamespace

    from ventorum.panel2d import viscous

    note = (f"{viscous.TWO_SOLUTION_STOPPED_NOTE}: the check stopped at the warm start from 4 deg: its work limit of "
            "1000 Newton iterations was used up")

    def solve(shape, angles, re, **kwargs):
        return SimpleNamespace(alpha=angles, Cl=[0.2], Cd=[0.01], Cm=[0.0], converged=[True],
                               transition_positions=[(0.5, 0.5)], reason=[f"converged; {note}"])

    monkeypatch.setattr(viscous, "solve_viscous", solve)
    result = call_tool("ventorum_airfoil_polar", {"section": "0012", "Re": 1e6, "alphas_deg": [8.0]})
    assert result["status"] == "success", result
    assert result["warnings"] == [f"solve_viscous: alpha = 8 deg: {note}."]


def test_airfoil_polar_keeps_low_reynolds_warning_for_converged_angles():
    """The payload gives the low chord Reynolds number warning at each angle."""
    with pytest.warns(UserWarning, match="chord Re = 30000"):
        result = call_tool("ventorum_airfoil_polar", {
            "section": "0012", "Re": 3e4, "alphas_deg": [0.0, 2.0], "n_panels": 140,
        })
    assert result["status"] == "success", result
    assert result["converged"] == [True, True]
    for angle in result["alpha_deg"]:
        note = f"alpha = {angle:g} deg: chord Re = 30000 is below 100000"
        assert any(note in message and "Convergence is uncertain" in message for message in result["warnings"])


def test_airfoil_polar_keeps_the_unused_trip_warning():
    """A trip past the deflected section still gives a payload warning."""
    with pytest.warns(UserWarning, match="downstream of the last station"):
        result = call_tool("ventorum_airfoil_polar", {
            "section": "0012", "Re": 1e6, "alphas_deg": [0.0], "n_panels": 120,
            "flap": {"x_hinge": 0.75, "deflection_deg": 10.0}, "xtr_top": 0.9985,
        })
    assert result["status"] == "success", result
    assert any("downstream of the last station" in message for message in result["warnings"])


def test_airfoil_polar_budget_refusal():
    """Polar call above work budget is refused before solving."""
    # Too many angles
    many_alphas = [round(float(a), 4) for a in np.linspace(-15.0, 15.0, 70)]
    res = call_tool(
        "ventorum_airfoil_polar",
        {
            "section": "NACA 0012",
            "Re": 1.0e6,
            "alphas_deg": many_alphas,
            "source": "ventorum2d",
        },
    )
    strict_json(res)
    assert res["status"] == "error", res
    assert res["error"]["type"] == "invalid_input", res
    assert "budget" in res["error"]["message"].lower()
    assert "split" in res["error"]["message"].lower()

    # Panel count too large
    res_panels = call_tool(
        "ventorum_airfoil_polar",
        {
            "section": "NACA 0012",
            "Re": 1.0e6,
            "alphas_deg": [0.0, 2.0],
            "n_panels": 5000,
            "source": "ventorum2d",
        },
    )
    strict_json(res_panels)
    assert res_panels["status"] == "error", res_panels
    assert res_panels["error"]["type"] == "invalid_input", res_panels
    assert "limit" in res_panels["error"]["message"].lower()


@pytest.mark.usefixtures("supported_xfoil")
def test_airfoil_polar_xfoil_skips_when_absent():
    """The agent also needs a version banner from the working XFOIL build."""
    exe = resolve_xfoil_executable()
    ver = xfoil_version(exe)
    if ver == "unknown":
        pytest.skip("XFOIL is absent")

    res = call_tool(
        "ventorum_airfoil_polar",
        {
            "section": "NACA 0012",
            "Re": 1.0e6,
            "alphas_deg": [0.0, 2.0],
            "source": "xfoil",
        },
    )
    strict_json(res)
    assert res["status"] == "success", res
    assert res["source"] == "xfoil"
    assert len(res["Cl"]) == 2


def test_airfoil_polar_xfoil_missing_gives_clear_error(monkeypatch):
    """When XFOIL executable is missing, a clear tool error is returned."""
    import ventorum.agent.tools as agent_tools

    monkeypatch.setattr(
        agent_tools,
        "xfoil_version",
        lambda *args, **kwargs: "unknown",
    )
    res = call_tool(
        "ventorum_airfoil_polar",
        {
            "section": "NACA 0012",
            "Re": 1.0e6,
            "alphas_deg": [0.0, 2.0],
            "source": "xfoil",
        },
    )
    strict_json(res)
    assert res["status"] == "error", res
    assert res["error"]["type"] in ("invalid_input", "invalid_method")
    assert "xfoil" in res["error"]["message"].lower()


def test_mcp_airfoil_tools_registered():
    """MCP tools/list includes the 2D airfoil tools and tools/call works."""
    schemas = get_tool_schemas("mcp")
    names = [s["name"] for s in schemas]
    assert "ventorum_airfoil_geometry" in names
    assert "ventorum_airfoil_polar" in names

    msg = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "ventorum_airfoil_geometry",
            "arguments": {"section": "NACA 0012"},
        },
    }
    raw = handle_message(json.dumps(msg))
    assert raw is not None
    resp = json.loads(raw)
    assert resp["id"] == 1
    assert "result" in resp
    content = json.loads(resp["result"]["content"][0]["text"])
    assert content["status"] == "success"
    assert content["name"] == "NACA 0012"


# ── Security: the caller cannot choose the program or free options ─────────


@pytest.fixture
def no_subprocess(monkeypatch):
    """Fail the test if any process starts."""
    import subprocess

    import ventorum.aero.xfoil_runner as runner

    started: list = []

    def refuse(*args, **kwargs):
        started.append(args)
        raise AssertionError(f"a process was started: {args!r}")

    monkeypatch.setattr(subprocess, "run", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)
    monkeypatch.setattr(runner.subprocess, "run", refuse)
    return started


def _mcp_call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    msg = {"jsonrpc": "2.0", "id": 9, "method": "tools/call",
           "params": {"name": name, "arguments": arguments}}
    resp = json.loads(handle_message(json.dumps(msg)))
    assert resp["result"]["isError"] is True, resp
    return json.loads(resp["result"]["content"][0]["text"])


def test_mcp_executable_in_options_is_refused(no_subprocess):
    """Security regression: options.executable reached the XFOIL launcher."""
    payload = _mcp_call("ventorum_airfoil_polar", {
        "section": "NACA 0012", "Re": 1e6, "alphas_deg": [0.0], "source": "xfoil",
        "options": {"executable": "calc.exe"},
    })
    assert payload["error"]["type"] == "invalid_input"
    assert "options" in payload["error"]["message"]
    payload = _mcp_call("ventorum_airfoil_polar", {
        "section": "NACA 0012", "Re": 1e6, "alphas_deg": [0.0], "source": "xfoil",
        "executable": "calc.exe",
    })
    assert payload["error"]["type"] == "invalid_input"
    assert "executable" in payload["error"]["message"]
    assert no_subprocess == []


def test_free_form_and_unbounded_options_are_refused(no_subprocess):
    base = {"section": "NACA 0012", "Re": 1e6, "alphas_deg": [0.0, 2.0]}
    for extra, fragment in (
        ({"tol": 1e-30}, "tol"),
        ({"timeout": None}, "timeout"),
        ({"max_iter": 10_000_000}, "max_iter"),
        ({"max_iter": 0}, "max_iter"),
        ({"ncrit": 50.0}, "ncrit"),
        ({"xtr_top": 1.5}, "xtr_top"),
        ({"n_panels": 2}, "n_panels"),
    ):
        res = call_tool("ventorum_airfoil_polar", {**base, **extra})
        assert res["status"] == "error", extra
        assert res["error"]["type"] == "invalid_input", extra
        assert fragment in res["error"]["message"], (extra, res["error"]["message"])
    assert no_subprocess == []


@pytest.mark.parametrize("alias", ["re", "height", "h_over_c", "alpha_deg", "options"])
def test_polar_aliases_are_refused(alias):
    args = {"section": "NACA 0012", "Re": 1e6, "alphas_deg": [0.0], alias: 1.0}
    res = call_tool("ventorum_airfoil_polar", args)
    assert res["status"] == "error"
    assert res["error"]["type"] == "invalid_input"
    assert f"unknown key '{alias}'" in res["error"]["message"]


def test_geometry_alias_is_refused():
    res = call_tool("ventorum_airfoil_geometry", {"section": "NACA 0012", "repanel_count": 80})
    assert res["status"] == "error"
    assert "unknown key 'repanel_count'" in res["error"]["message"]


@pytest.mark.parametrize("flap, fragment", [
    ({"hinge_x_c": 0.75, "deflection_deg": 5.0}, "unknown key 'hinge_x_c'"),
    ({"x_hinge_c": 0.75, "deflection_deg": 5.0}, "unknown key 'x_hinge_c'"),
    ({"x_hinge": 0.75, "deflection": 5.0}, "unknown key 'deflection'"),
    ({"x_hinge": 0.75, "deflection_deg": 5.0, "y_hinge": 1.5}, "y_hinge"),
    ({"x_hinge": 0.75, "deflection_deg": 90.0}, "deflection_deg"),
    ({"x_hinge": 0.75, "deflection_deg": None}, "'deflection_deg' is null"),
    ({"x_hinge": 0.75}, "deflection_deg"),
    ([0.75, 5.0], "JSON object"),
])
def test_nested_flap_keys_follow_the_schema(flap, fragment):
    for tool, extra in (("ventorum_airfoil_geometry", {}),
                        ("ventorum_airfoil_polar", {"Re": 1e6, "alphas_deg": [0.0]})):
        res = call_tool(tool, {"section": "NACA 0012", "flap": flap, **extra})
        assert res["status"] == "error", (tool, flap)
        assert res["error"]["type"] == "invalid_input"
        assert fragment in res["error"]["message"], (tool, res["error"]["message"])


def test_flap_y_hinge_is_a_thickness_fraction():
    hi = call_tool("ventorum_airfoil_geometry", {
        "section": "NACA 0012", "flap": {"x_hinge": 0.75, "y_hinge": 1.0, "deflection_deg": 20.0}})
    lo = call_tool("ventorum_airfoil_geometry", {
        "section": "NACA 0012", "flap": {"x_hinge": 0.75, "y_hinge": 0.0, "deflection_deg": 20.0}})
    assert hi["status"] == lo["status"] == "success"
    assert hi["flap"] == {"x_hinge": 0.75, "y_hinge": 1.0, "deflection_deg": 20.0}
    # A different hinge height changes the deflected shape.
    assert hi["coordinates"] != lo["coordinates"]


def test_xfoil_gets_parsed_coordinates_not_text(tmp_path, monkeypatch, no_subprocess):
    """Security regression: coordinate text went to XFOIL as a file name."""
    import ventorum.agent.tools as agent_tools
    from ventorum.aero import polar_source
    from ventorum.core.datatypes import TabulatedAirfoil

    seen: list = []

    def fake_polar(self, section, Re, alphas_deg, *, mach=0.0, flap=None, **options):
        seen.append({"section": section, "flap": flap, "settings": self.effective_options()})
        alphas = np.radians(np.asarray(alphas_deg, dtype=float))
        return TabulatedAirfoil(name="fake", alpha=alphas, Cl_data=2 * np.pi * alphas,
                                Cd_data=np.full(alphas.shape, 0.01),
                                Cm_data=np.zeros(alphas.shape), Re=Re)

    monkeypatch.setattr(agent_tools, "xfoil_version", lambda *a, **k: "XFOIL Version 6.99")
    monkeypatch.setattr(polar_source, "xfoil_version", lambda *a, **k: "XFOIL Version 6.99")
    monkeypatch.setattr(polar_source.XfoilPolarSource, "polar", fake_polar)
    monkeypatch.setenv("VENTORUM_CACHE", str(tmp_path / "cache"))
    text = _sample_lednicer_text(tmp_path)
    res = call_tool("ventorum_airfoil_polar", {
        "section": text, "Re": 1e6, "alphas_deg": [0.0, 2.0], "source": "xfoil",
        "flap": {"x_hinge": 0.7, "deflection_deg": 5.0},
    })
    assert res["status"] == "success", res
    assert len(seen) == 1
    section = seen[0]["section"]
    assert isinstance(section, np.ndarray) and section.ndim == 2 and section.shape[1] == 2
    assert seen[0]["flap"] == (0.7, 0.5, 5.0)
    settings = seen[0]["settings"]
    # Server-side limits: fixed timeout, bounded iterations, no executable from the caller.
    assert settings["timeout"] == agent_tools.AIRFOIL_XFOIL_TIMEOUT_S
    assert settings["max_iter"] == agent_tools.AIRFOIL_DEFAULT_MAX_ITER["xfoil"]
    assert settings["executable"] is None
    assert res["options"]["version"] == "XFOIL Version 6.99"
    assert no_subprocess == []


def test_xfoil_refuses_ground_height(monkeypatch):
    import ventorum.agent.tools as agent_tools

    monkeypatch.setattr(agent_tools, "xfoil_version", lambda *a, **k: "XFOIL Version 6.99")
    res = call_tool("ventorum_airfoil_polar", {
        "section": "NACA 0012", "Re": 1e6, "alphas_deg": [0.0], "source": "xfoil", "h_c": 1.0})
    assert res["status"] == "error"
    assert res["error"]["type"] == "invalid_method"


def test_airfoil_work_allows_default_and_blocks_large_lu_before_solve(monkeypatch):
    """Small Newton limits still allow many solves per angle."""
    from ventorum.panel2d import viscous

    calls = _recording_solver(monkeypatch)
    args = {"section": "0012", "Re": 1e6, "alpha_start_deg": -15.0, "alpha_end_deg": 15.0,
            "alpha_step_deg": 0.5}
    default = call_tool("ventorum_airfoil_polar", args)
    assert default["status"] == "success" and len(default["Cl"]) == 61
    assert len(calls) == 1 and calls[0]["max_iter"] == 50
    monkeypatch.setattr(viscous, "zero_lift_angle", lambda *_: pytest.fail("Unexpected inviscid probe"))
    for limit in (3, 50):
        large = call_tool("ventorum_airfoil_polar", dict(args, n_panels=1000, max_iter=limit))
        assert len(calls) == 1
        assert large["error"]["type"] == "invalid_input"
        assert "LU" in large["error"]["message"] and "budget" in large["error"]["message"]

    # The solver omits continuation if the ground cuts the section at a probe angle.
    grounded = call_tool("ventorum_airfoil_polar", dict(args, h_c=0.05))
    assert grounded["status"] == "success" and len(calls) == 2


def test_airfoil_work_counts_newton_and_damped_solves(monkeypatch):
    """Use the dense system size and the limits of both continuation paths."""
    from ventorum.agent import tools
    from ventorum.panel2d import vii, viscous

    calls = _recording_solver(monkeypatch)
    args = {"section": "0012", "Re": 1e6, "alphas_deg": [0.0, 4.0], "max_iter": 100}
    # At 4 deg the symmetric section can need two continuation steps.
    iters = 2 * viscous.WORK_BUDGET + 2 * (viscous.COLD_START_BUDGET + 2 * viscous.STEP_BUDGET)
    lu = tools._lu_work(3 * (161 + 31))
    work = int(np.ceil(2 * iters * (1 + vii.LM_TRIALS) * lu))
    monkeypatch.setattr(tools, "MAX_AIRFOIL_CALL_WORK", work)
    assert call_tool("ventorum_airfoil_polar", args)["status"] == "success"
    monkeypatch.setattr(tools, "MAX_AIRFOIL_CALL_WORK", work - 1)
    refused = call_tool("ventorum_airfoil_polar", args)
    assert refused["error"]["type"] == "invalid_input"
    assert str(work) in refused["error"]["message"]
    assert len(calls) == 1


def test_airfoil_work_counts_the_two_solution_check(monkeypatch):
    """A closed sharp section reserves two more angle work budgets: the check and the opened section."""
    import math

    from ventorum.agent import tools
    from ventorum.panel2d import vii, viscous

    calls = _recording_solver(monkeypatch)
    size = 3 * (160 + 1 + tools._AIRFOIL_WAKE_PANELS + 1)
    per_angle = (1 + vii.LM_TRIALS) * tools._lu_work(size)
    warm = ((1 << (viscous.SUBSTEP_DEPTH + 1)) - 1) * 50
    blunt = math.ceil((viscous.WORK_BUDGET + min(warm, viscous.WORK_BUDGET)) * per_angle)
    monkeypatch.setattr(tools, "MAX_AIRFOIL_CALL_WORK", blunt)
    open_edge = call_tool("ventorum_airfoil_polar", {"section": "0012", "Re": 1e6, "alphas_deg": [0.0]})
    assert open_edge["status"] == "success", open_edge
    closed = "\n".join(f"{x:.10f} {y:.10f}" for x, y in airfoil("0012", n_points=161, closed_te=True).coords)
    sharp_edge = call_tool("ventorum_airfoil_polar", {"section": closed, "Re": 1e6, "alphas_deg": [0.0]})
    assert sharp_edge["status"] == "error", sharp_edge
    assert sharp_edge["error"]["type"] == "invalid_input"
    assert "budget" in sharp_edge["error"]["message"]
    # With the option off the same section fits in the budget without the check.
    unchecked = call_tool("ventorum_airfoil_polar", {"section": closed, "Re": 1e6, "alphas_deg": [0.0],
                                                     "check_two_solutions": False})
    assert unchecked["status"] == "success", unchecked
    assert calls[-1]["check_two_solutions"] is False
    assert calls[0]["check_two_solutions"] is True
    # The check and the opened section each reserve one angle budget, and each
    # of them can run a continuation path: the estimate grows by two
    # min(warm, WORK_BUDGET) allowances against the earlier count. The product
    # repeats the order of _check_airfoil_work.
    before = math.ceil((3 * viscous.WORK_BUDGET + min(warm, viscous.WORK_BUDGET)) * (1 + vii.LM_TRIALS)
                       * tools._lu_work(size))
    sharp = math.ceil((5 * viscous.WORK_BUDGET + 5 * min(warm, viscous.WORK_BUDGET)) * (1 + vii.LM_TRIALS)
                      * tools._lu_work(size))
    assert sharp > before
    monkeypatch.setattr(tools, "MAX_AIRFOIL_CALL_WORK", before)
    grown = call_tool("ventorum_airfoil_polar", {"section": closed, "Re": 1e6, "alphas_deg": [0.0]})
    assert grown["error"]["type"] == "invalid_input"
    assert str(sharp) in grown["error"]["message"]
    monkeypatch.setattr(tools, "MAX_AIRFOIL_CALL_WORK", sharp)
    assert call_tool("ventorum_airfoil_polar", {"section": closed, "Re": 1e6, "alphas_deg": [0.0]})["status"] == "success"
    monkeypatch.setattr(tools, "MAX_AIRFOIL_CALL_WORK", sharp - 1)
    refused = call_tool("ventorum_airfoil_polar", {"section": closed, "Re": 1e6, "alphas_deg": [0.0]})
    assert refused["error"]["type"] == "invalid_input"
    assert str(sharp) in refused["error"]["message"]


def _closed_section(code="0012", n_points=161):
    """Return the coordinate text of a section with a closed sharp trailing edge."""
    return "\n".join(f"{x:.10f} {y:.10f}" for x, y in airfoil(code, n_points=n_points, closed_te=True).coords)


def test_airfoil_polar_reserves_the_two_solution_check_only_where_it_runs(monkeypatch):
    """The tool gives a checked closed sharp edge the tolerance of the check, and no other call.

    The solver refuses the check at the usual tolerance of the tool. The work estimate reserves the
    check exactly for the calls whose tolerance lets it run, and the result states the tolerance.
    """
    from ventorum.agent import tools
    from ventorum.panel2d import viscous

    calls = _recording_solver(monkeypatch)
    reserved = []
    estimate = tools._check_airfoil_work

    def spy(*args, **kwargs):
        reserved.append(kwargs["sharp"])
        return estimate(*args, **kwargs)

    monkeypatch.setattr(tools, "_check_airfoil_work", spy)
    assert viscous.two_solution_check_allowed(tools.AIRFOIL_V2D_CHECK_TOL)
    assert not viscous.two_solution_check_allowed(tools.AIRFOIL_V2D_TOL)
    closed = _closed_section()
    flap = {"x_hinge": 0.75, "deflection_deg": 5.0}
    for args, checked in (({"section": closed}, True), ({"section": closed, "flap": flap}, True),
                          ({"section": closed, "h_c": 1.0}, True),
                          ({"section": closed, "check_two_solutions": False}, False),
                          ({"section": "0012"}, False), ({"section": "0012", "flap": flap}, False)):
        reserved.clear()
        res = call_tool("ventorum_airfoil_polar", {"Re": 1e6, "alphas_deg": [0.0, 4.0], **args})
        strict_json(res)
        assert res["status"] == "success", res
        tol = calls[-1]["tol"]
        assert tol == (tools.AIRFOIL_V2D_CHECK_TOL if checked else tools.AIRFOIL_V2D_TOL), args
        assert res["options"]["tol"] == tol
        runs = calls[-1]["check_two_solutions"] and viscous.two_solution_check_allowed(tol)
        assert runs is checked
        # Both estimates (before and with the continuation path) reserve the same.
        assert reserved == [checked, checked], args


def test_airfoil_work_counts_the_descending_pass_without_a_second_check(monkeypatch):
    """The hysteresis option solves each angle once more, without a restart or a two-solution check.

    Both estimates count the descending pass: at the requested angles, and with the continuation
    path. They reserve the check and the restart of each angle once.
    """
    import math

    from ventorum.agent import tools
    from ventorum.panel2d import vii, viscous

    calls = _recording_solver(monkeypatch)
    lu = tools._lu_work(3 * (160 + 1 + tools._AIRFOIL_WAKE_PANELS + 1))
    warm = ((1 << (viscous.SUBSTEP_DEPTH + 1)) - 1) * 50
    restart = min(warm, viscous.WORK_BUDGET)
    check = 2 * viscous.two_solution_work_limit(50, viscous.StopRules())
    # At 4 deg the symmetric section can need two continuation steps, at 1 deg none.
    path = 2 * (min(3 * 50, viscous.COLD_START_BUDGET) + 2 * min(warm, viscous.STEP_BUDGET))
    for section, reserved in (("0012", 0), (_closed_section(), check)):
        for top, extra in ((1.0, 0), (4.0, path)):
            args = {"section": section, "Re": 1e6, "alphas_deg": [0.0, top], "hysteresis": True}
            iterations = 2 * (viscous.WORK_BUDGET + extra) + restart + reserved
            work = math.ceil(2 * (iterations * (1 + vii.LM_TRIALS) * lu))
            monkeypatch.setattr(tools, "MAX_AIRFOIL_CALL_WORK", work)
            accepted = call_tool("ventorum_airfoil_polar", args)
            assert accepted["status"] == "success", accepted
            assert calls[-1]["hysteresis"] is True
            monkeypatch.setattr(tools, "MAX_AIRFOIL_CALL_WORK", work - 1)
            refused = call_tool("ventorum_airfoil_polar", args)
            assert refused["error"]["type"] == "invalid_input", refused
            assert str(work) in refused["error"]["message"]
    # One angle has no descending pass.
    single = 2 * viscous.WORK_BUDGET + check
    monkeypatch.setattr(tools, "MAX_AIRFOIL_CALL_WORK", math.ceil(single * (1 + vii.LM_TRIALS) * lu))
    one = call_tool("ventorum_airfoil_polar", {"section": _closed_section(), "Re": 1e6, "alphas_deg": [0.0],
                                               "hysteresis": True})
    assert one["status"] == "success", one


def test_airfoil_check_two_solutions_schema_and_validation(no_subprocess):
    """The option is a boolean with default True, only on the polar tool."""
    schemas = {s["name"]: s["inputSchema"]["properties"] for s in get_tool_schemas("mcp")}
    name = "ventorum_airfoil_polar"
    prop = schemas[name]["check_two_solutions"]
    assert prop["type"] == "boolean" and prop["default"] is True
    assert "check_two_solutions" not in schemas["ventorum_airfoil_geometry"]
    args = {"section": "0012", "Re": 1e6, "alphas_deg": [2.0]}
    for value in (1, "true", None):
        result = call_tool(name, {**args, "check_two_solutions": value})
        assert result["error"]["type"] == "invalid_input"
        assert "check_two_solutions" in result["error"]["message"]
    assert no_subprocess == []


def test_work_budget_counts_iterations_and_panels():
    res = call_tool("ventorum_airfoil_polar", {
        "section": "NACA 0012", "Re": 1e6, "alpha_start_deg": -15.0, "alpha_end_deg": 15.0,
        "alpha_step_deg": 0.5, "n_panels": 400, "max_iter": 200})
    assert res["status"] == "error"
    msg = res["error"]["message"]
    assert "budget" in msg and "split" in msg.lower()
    # The longest path has eight steps from zero lift.
    assert "at most 18 angles" in msg
    too_low = call_tool("ventorum_airfoil_polar", {
        "section": "NACA 0012", "Re": 1e6, "alphas_deg": [0.0], "h_c": 0.01})
    assert too_low["status"] == "error" and "h_c" in too_low["error"]["message"]


def test_section_size_limits():
    many = "\n".join(f"{x:.6f} 0.0" for x in np.linspace(1.0, 0.0, 2500))
    res = call_tool("ventorum_airfoil_geometry", {"section": many})
    assert res["status"] == "error" and "limit" in res["error"]["message"]


def test_agent_guide_agrees_with_the_code():
    """The guide states the same budget, height limit and key names as the schema."""
    from pathlib import Path

    from ventorum.agent import schemas

    guide = (Path(__file__).resolve().parents[1] / "docs" / "agent" / "index.md").read_text(encoding="utf-8")
    start = guide.index("## 2D airfoil tools")
    section = guide[start:guide.index("\n## ", start + 5)]
    assert f"{schemas.MAX_AIRFOIL_SOLVES} angles" in section
    assert f"{schemas.MAX_AIRFOIL_PANELS} panels" in section
    assert f"{schemas.MAX_AIRFOIL_ITER}" in section
    assert f"{schemas.MIN_AIRFOIL_H_C:g}" in section
    assert f"{int(schemas.MAX_CALL_WORK)}" in section
    assert f"{int(schemas.MAX_AIRFOIL_CALL_WORK)}" in section
    assert f"{schemas.AIRFOIL_XFOIL_TIMEOUT_S:g} s" in section
    assert "per Newton solve" in section
    assert "per Newton solve" in schemas.AIRFOIL_POLAR_PROPS["max_iter"]["description"]
    for key in ("xtr_top", "xtr_bottom"):
        assert "section chord" in schemas.AIRFOIL_POLAR_PROPS[key]["description"]
    for key in list(schemas.AIRFOIL_POLAR_PROPS) + list(schemas.AIRFOIL_GEOMETRY_PROPS):
        assert f"`{key}`" in section, key
    for key in schemas.AIRFOIL_FLAP_PROPS:
        assert f"`{key}`" in section, key
    for gone in ("hinge_x_c", "xtr_upper", "repanel_count", "executive_summary"):
        assert gone not in section, gone


def test_airfoil_polar_failed_angles_are_null(monkeypatch):
    """Failed Ventorum-2D angles (NaN loads) are null in strict JSON; a flap uses the undeflected chord."""
    from types import SimpleNamespace

    import ventorum.panel2d.viscous as viscous

    calls: list[dict[str, Any]] = []

    def fake_solve(bodies, alpha_deg, Re, **kwargs):
        calls.append(kwargs)
        nan = float("nan")
        return SimpleNamespace(alpha=np.atleast_1d(alpha_deg), Cl=np.array([0.3, nan]), Cd=np.array([0.01, nan]),
                               Cm=np.array([-0.05, nan]), converged=np.array([True, False]),
                               transition_positions=[(0.5, 0.6), (nan, nan)])

    monkeypatch.setattr(viscous, "solve_viscous", fake_solve)
    res = call_tool(
        "ventorum_airfoil_polar",
        {
            "section": "NACA 0012",
            "Re": 1.0e6,
            "alphas_deg": [0.0, 2.0],
            "flap": {"x_hinge": 0.75, "deflection_deg": 10.0},
            "source": "ventorum2d",
        },
    )
    strict_json(res)
    assert res["status"] == "success", res
    assert res["converged"] == [True, False]
    assert res["Cl"][1] is None and res["Cd"][1] is None and res["Cm"][1] is None
    assert res["transition_positions"][1] is None
    assert res["Cl"][0] == pytest.approx(0.3)
    assert calls[0]["chord_ref"] == pytest.approx(1.0, abs=1e-6)


def test_airfoil_polar_real_failed_angles_are_null():
    """Angles that do not converge in the iteration limit are null (strict JSON), with a warning."""
    res = call_tool(
        "ventorum_airfoil_polar",
        {"section": "NACA 0012", "Re": 1.0e6, "alphas_deg": [0.0, 2.0], "n_panels": 60, "max_iter": 1,
         "source": "ventorum2d"},
    )
    strict_json(res)
    assert res["status"] == "success", res
    assert res["converged"] == [False, False]
    assert res["Cl"] == [None, None] and res["Cd"] == [None, None] and res["Cm"] == [None, None]
    assert any("did not converge" in w for w in res["warnings"])


def _recording_solver(monkeypatch) -> list[dict[str, Any]]:
    """Replace the viscous solver by a recorder that returns converged canned values."""
    from types import SimpleNamespace

    import ventorum.panel2d.viscous as viscous

    calls: list[dict[str, Any]] = []

    def fake_solve(bodies, alpha_deg, Re, **kwargs):
        calls.append({"bodies": bodies, **kwargs})
        a = np.atleast_1d(alpha_deg)
        return SimpleNamespace(alpha=a, Cl=0.1 * a, Cd=0.01 + 0.0 * a, Cm=-0.02 + 0.0 * a,
                               converged=np.ones(a.shape, dtype=bool), transition_positions=[(0.5, 0.6)] * a.size,
                               details=[{} for _ in a])

    monkeypatch.setattr(viscous, "solve_viscous", fake_solve)
    return calls


def test_airfoil_polar_reports_and_forwards_the_reference_values(monkeypatch):
    """The output states the reference chord and moment point used; explicit values win and reach the solver.

    Default: the chord of the normalized section and the quarter-chord point on its chord line (with a
    flap, of the section before the deflection; the solver gets the flapped shape for the pivot too).
    """
    from ventorum.airfoil import AirfoilShape

    calls = _recording_solver(monkeypatch)
    base = {"section": "NACA 2412", "Re": 1.0e6, "alphas_deg": [0.0, 2.0]}
    from ventorum.panel2d.solver import resolve_reference

    res = call_tool("ventorum_airfoil_polar", base)
    assert res["status"] == "success", res
    normalized = airfoil("NACA 2412").normalized()
    chord, point, _ = resolve_reference(normalized)
    assert res["chord_ref"] == 1.0 and res["moment_ref"] == [0.25, 0.0]
    assert res["chord_ref"] == pytest.approx(chord, abs=1e-7) and abs(chord - 1.0) < 1e-3
    assert res["moment_ref"] == pytest.approx(list(point), abs=1e-7)
    assert res["moment_ref"] == pytest.approx([0.25, 0.0], abs=2e-3)
    assert calls[-1]["chord_ref"] == pytest.approx(res["chord_ref"], abs=1e-7)
    assert calls[-1]["moment_ref"] == pytest.approx(tuple(res["moment_ref"]), abs=1e-7)
    flap = {"x_hinge": 0.75, "deflection_deg": 15.0}
    res_flap = call_tool("ventorum_airfoil_polar", {**base, "flap": flap})
    assert res_flap["status"] == "success", res_flap
    assert res_flap["chord_ref"] == res["chord_ref"] and res_flap["moment_ref"] == res["moment_ref"]
    shape = calls[-1]["bodies"]
    assert isinstance(shape, AirfoilShape) and shape.reference is not None
    panel_chord, _, _ = resolve_reference(normalized.repanel(n_panels=160))
    assert shape.reference.chord_ref == pytest.approx(panel_chord, abs=1e-12)
    given = call_tool("ventorum_airfoil_polar", {**base, "flap": flap, "chord_ref": 0.8, "moment_ref": [0.4, 0.02]})
    strict_json(given)
    assert given["status"] == "success", given
    assert given["chord_ref"] == 0.8 and given["moment_ref"] == [0.4, 0.02]
    assert calls[-1]["chord_ref"] == 0.8 and calls[-1]["moment_ref"] == (0.4, 0.02)
    assert calls[-1]["wake_length"] == pytest.approx(1.0 / 0.8, abs=1e-12)


def test_airfoil_polar_refuses_reference_values_out_of_bounds(monkeypatch):
    """chord_ref and moment_ref are checked against their schema bounds; XFOIL refuses them."""
    from ventorum.agent import schemas

    calls = _recording_solver(monkeypatch)
    base = {"section": "NACA 0012", "Re": 1.0e6, "alphas_deg": [0.0]}
    for value in (schemas.MIN_AIRFOIL_CHORD_REF / 2.0, schemas.MAX_AIRFOIL_CHORD_REF * 2.0, 0.0, -1.0, "1.0", True):
        res = call_tool("ventorum_airfoil_polar", {**base, "chord_ref": value})
        assert res["status"] == "error" and res["error"]["type"] == "invalid_input", value
        assert "chord_ref" in res["error"]["message"]
    big = schemas.MAX_AIRFOIL_MOMENT_REF + 1.0
    for value in ([big, 0.0], [0.25, -big], [0.25], [0.25, 0.0, 0.0], [0.25, "0"], 0.25, None):
        res = call_tool("ventorum_airfoil_polar", {**base, "moment_ref": value})
        assert res["status"] == "error" and res["error"]["type"] == "invalid_input", value
        assert "moment_ref" in res["error"]["message"]
    assert calls == []
    xf = call_tool("ventorum_airfoil_polar", {**base, "source": "xfoil", "chord_ref": 1.0})
    assert xf["status"] == "error" and xf["error"]["type"] == "invalid_method"
    assert "chord_ref" in xf["error"]["message"]
    schema = schemas.AIRFOIL_POLAR_PROPS
    assert schema["chord_ref"]["minimum"] == schemas.MIN_AIRFOIL_CHORD_REF
    assert schema["moment_ref"]["minItems"] == schema["moment_ref"]["maxItems"] == 2


def test_ground_polar_rounds_moment_reference_to_positive_zero(monkeypatch):
    _recording_solver(monkeypatch)
    res = call_tool("ventorum_airfoil_polar", {
        "section": "NACA 2412", "Re": 1e6, "alphas_deg": [0.0, 2.0], "h_c": 1.0,
        "moment_ref": [0.25, -1e-10],
    })
    assert res["status"] == "success", res
    assert res["moment_ref"] == [0.25, 0.0]
    assert not np.signbit(res["moment_ref"][1])


def test_airfoil_geometry_reports_the_reference_values():
    """The geometry tool states the default reference chord and moment point (undeflected with a flap)."""
    clean = call_tool("ventorum_airfoil_geometry", {"section": "NACA 2412"})
    flapped = call_tool("ventorum_airfoil_geometry",
                        {"section": "NACA 2412", "flap": {"x_hinge": 0.7, "deflection_deg": 20.0}})
    assert clean["status"] == "success" and flapped["status"] == "success"
    assert clean["chord_ref"] == pytest.approx(1.0, abs=1e-7)
    assert clean["moment_ref"] == pytest.approx([0.25, 0.0], abs=1e-7)
    assert flapped["chord_ref"] == clean["chord_ref"] and flapped["moment_ref"] == clean["moment_ref"]
