"""Check the panel time marches through the agent and the MCP server."""

import json

import numpy as np
import pytest

import ventorum as vt
from ventorum.agent import call_tool, get_tool_schemas, handle_message, tools
from ventorum.agent.schemas import build_aircraft_from_spec, build_flight_condition_from_spec
from ventorum.panel3d import kutta as pressure
from ventorum.panel3d.solver import PanelSolver
from ventorum.panel3d.unsteady import _PanelStepper


WING = {"span_m": 6.0, "chord_m": 1.0, "shape": "0012"}
FLAPPED = {**WING, "controls": [{"name": "flap", "eta_start": 0.25, "eta_end": 0.75, "hinge_x_c": 0.75}]}
FC = {"V_inf_m_s": 20.0, "alpha_deg": 2.0, "h_m": 0.6}
SETTINGS = {"solver": "panel3d", "n_panels": 4, "n_chord": 4, "panel_backend": "numpy"}
BODY = {"mass_kg": 250.0, "inertia_kg_m2": {"xx": 50.0, "yy": 75.0, "zz": 100.0}}
TOOLS = ("time_response", "free_flight", "time_response_batch", "free_flight_batch", "indicial_response")


def _mcp_reply(tool, args):
    request = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
               "params": {"name": "ventorum_" + tool, "arguments": args}}
    return json.loads(handle_message(json.dumps(request, allow_nan=False)))["result"]


def _mcp(tool, args):
    reply = _mcp_reply(tool, args)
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


def test_agent_march_exposes_the_froude_krylov_setting():
    """The opt-in gust term reaches the march through the agent, and its value is checked."""
    from ventorum.agent.schemas import parse_march_settings

    assert parse_march_settings({"solver": "panel3d",
                                 "panel_gust_froude_krylov": True}).panel_gust_froude_krylov is True
    gust = {"kind": "one_minus_cosine", "amplitude_m_s": 0.5, "length_m": 2.0}
    args = {"wing": WING, "flight_condition": FC, "n_steps": 3, "gust": gust,
            "settings": {**SETTINGS, "panel_gust_froude_krylov": True}}
    out = call_tool("time_response", args)
    assert out["status"] == "success", out
    ac, fc = build_aircraft_from_spec(wing=WING), build_flight_condition_from_spec(FC)
    on = vt.SolverSettings(solver_type="panel3d", n_panels=4, n_chord=4, panel_backend="numpy",
                           panel_gust_froude_krylov=True)
    expected = vt.time_response(ac, fc, on, n_steps=3, gust=vt.one_minus_cosine(0.5, 2.0, "vertical"))
    for field in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
        np.testing.assert_allclose(out[field], getattr(expected, field), rtol=1e-12, atol=1e-14)
    assert out["trust_notes"] == expected.trust_notes
    # The setting reaches the march: the non-uniform gust note appears only with it on.
    assert any("Froude-Krylov" in note for note in out["trust_notes"])
    off = call_tool("time_response", {**args, "settings": {**SETTINGS, "panel_gust_froude_krylov": False}})
    assert not any("Froude-Krylov" in note for note in off["trust_notes"])
    # A non-boolean is refused, as in the Python API.
    refused = call_tool("time_response", {**args, "settings": {**SETTINGS, "panel_gust_froude_krylov": "true"}})
    assert refused["status"] == "error" and refused["error"]["type"] == "invalid_input", refused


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


@pytest.mark.parametrize("invoke", [call_tool, _mcp])
def test_panel_auto_fit_ignores_zero_displacements(monkeypatch, invoke):
    """Fit the same mesh and give the same time response through both interfaces."""
    monkeypatch.setattr(tools, "MAX_TOTAL_PANELS", 108)
    settings = {"solver": "panel3d", "panel_backend": "numpy", "n_chord": 4}
    args = dict(wing=WING, settings=settings, flight_condition=FC, n_steps=1)
    ref = invoke("time_response", args)
    assert ref["status"] == "success", ref
    assert ref["settings_used"]["n_panels"] == 6
    zeros = [[0.0, -0.0, 0.0]] * 81
    wing = {**WING, "node_displacements": {"le_m": zeros, "te_m": zeros}}
    result = invoke("time_response", {**args, "wing": wing})
    for payload in (ref, result):
        payload.pop("execution_time_ms")
    assert result == ref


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
        morino = 244276
    else:
        args.update(t_end_s=0.025)
        limit = vt.time_response(ac, fc, sett, t_end=0.025, resolution=1.5, estimate_only=True)
        morino = 108210
        if tool.startswith("free_flight"):
            args.update(**BODY, max_subiterations=3)
            limit *= 3
            morino *= 3
        if tool.endswith("_batch"):
            args.update(cases=[{}, {}])
            limit *= 2
            morino *= 2

    def fail(*args, **kwargs):
        pytest.fail("An over-budget call must stop before assembly.")

    monkeypatch.setattr(PanelSolver, "_pair_system", fail)
    monkeypatch.setattr(PanelSolver, "_matrices", fail)
    monkeypatch.setattr(tools, "MAX_CALL_WORK", limit - 1)
    out = call_tool(tool, args)
    assert out["status"] == "error" and out["error"]["type"] == "invalid_input", out
    assert f"estimated work is {limit} units" in out["error"]["message"]
    if kutta == "pressure":
        assert morino <= tools.MAX_CALL_WORK
        reply = _mcp_reply(tool, args)
        assert reply["isError"] is True
        assert json.loads(reply["content"][0]["text"])["error"] == out["error"]
    else:
        assert limit == morino


@pytest.fixture
def panel_work(monkeypatch):
    """Count actual body and wake pairs, factorizations and triangular solves."""
    counts = dict(body=0, wake=0, lu=0.0, triangular=0.0, woodbury=0.0, sensitivity=0.0)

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
    # The steady solve can use the SciPy factors directly for its strip columns.
    count("_solve_host", "triangular", lambda s, cfg, parity, rhs: (
        2 * len(rhs) * rhs.size / tools._RING_PAIR_FLOPS if isinstance(cfg.systems[parity][0], np.ndarray) else 0
    ))
    solve = _PanelStepper._solve

    def counted_solve(stepper, rhs, first):
        if first is not None:
            counts["woodbury"] += tools._lu_work(len(first))
        mu, sensitivity = solve(stepper, rhs, first)
        if sensitivity is not None:
            n, s = sensitivity.shape
            # Solve for the identity columns. Form the body response and apply it.
            counts["sensitivity"] += 2 * (s**3 + n * s**2 + n * s) / tools._RING_PAIR_FLOPS
        return mu, sensitivity

    monkeypatch.setattr(_PanelStepper, "_solve", counted_solve)
    return counts


@pytest.mark.parametrize("height,flap,baseline", [
    (None, False, (42050, 73186)), (0.6, False, (129937, 201188)),
    (None, True, (457502, 584999)), (0.6, True, (728952, 1009319)),
])
def test_panel_estimate_covers_counted_work(panel_work, height, flap, baseline):
    """Keep the exact Morino estimates for impulsive and steady starts."""
    counts = panel_work
    ac = build_aircraft_from_spec(wing=FLAPPED if flap else WING)
    fc = vt.FlightCondition(V_inf=20.0, alpha=0.02, beta=0.01, h=height)
    sett = vt.SolverSettings(solver_type="panel3d", n_panels=4, n_chord=6, panel_backend="numpy", panel_cache=False)
    options = {"n_steps": 4, "motion": {"pitch": lambda t: 0.1 * t}}
    if flap:
        options["controls"] = {"flap": lambda t: 0.2 * t}
    for wake, expected in zip(("impulsive", "steady"), baseline, strict=True):
        counts.update(dict.fromkeys(counts, 0))
        estimate = vt.time_response(ac, fc, sett, initial_wake=wake, estimate_only=True, **options)
        assert estimate == expected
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


@pytest.fixture
def pressure_work(monkeypatch, panel_work):
    """Count the sensitivity columns, Newton systems, SVDs, gradients and every line-search trial."""
    counts = panel_work
    counts.update(newton=0.0, svd=0.0, edge=0.0, gradient=0.0)
    fits = []
    newton = pressure._newton_pressure
    singular = pressure._numerically_singular
    gradient = pressure.surface_gradient

    def counted_singular(jac):
        # Golub-Reinsch singular values of a square matrix: 8 n^3 / 3 flops.
        counts["svd"] += 8 * len(jac) ** 3 / 3 / tools._RING_PAIR_FLOPS
        return singular(jac)

    def counted_gradient(operator, mu):
        columns = 1 if np.ndim(mu) == 1 else np.shape(mu)[1]
        counts["gradient"] += 2 * operator.nnz * columns / tools._RING_PAIR_FLOPS
        return gradient(operator, mu)

    def counted_newton(mu, z, evaluate, g_z, up, lo, speed, limit, tol, edge, rate_z=None):
        # A trial updates the doublets. A march also updates the three
        # gradient components and the material rate on both edge panels.
        def trial(value, delta):
            entries = z.size
            if rate_z is not None:
                entries += g_z.size + rate_z.size
            counts["edge"] += 2 * entries / tools._RING_PAIR_FLOPS
            return evaluate(value, delta)

        result = newton(mu, z, trial, g_z, up, lo, speed, limit, tol, edge, rate_z)
        s = len(up)
        # Two velocity dot products per entry, plus the unsteady rate difference.
        jac = 2 * s * s * g_z.shape[1] * 2 + (2 * s * s if rate_z is not None else 0)
        counts["newton"] += result.n_iters * (tools._lu_work(s) + (2 * s**2 + jac) / tools._RING_PAIR_FLOPS)
        # A least-squares step costs at most a full SVD: 21 n^3 flops.
        counts["svd"] += result.lstsq_steps * 21 * s**3 / tools._RING_PAIR_FLOPS
        if rate_z is not None:
            fits.append(result.n_iters)
        return result

    monkeypatch.setattr(pressure, "_newton_pressure", counted_newton)
    monkeypatch.setattr(pressure, "_numerically_singular", counted_singular)
    monkeypatch.setattr(pressure, "surface_gradient", counted_gradient)
    return counts, fits


@pytest.mark.parametrize("case", ["free", "ground", "flap", "flight", "trim", "indicial"])
def test_pressure_work_covers_newton_and_edge_updates(monkeypatch, pressure_work, case):
    """Check the budget and each pressure part against real solves on the full mesh."""
    counts, fits = pressure_work
    flap = case in ("flap", "flight", "trim")
    ac = build_aircraft_from_spec(wing=FLAPPED if flap else WING)
    fc = vt.FlightCondition(V_inf=20.0, alpha=0.02, beta=0.01, h=None if case == "free" else 0.6)
    sett = vt.SolverSettings(solver_type="panel3d", n_panels=4, n_chord=6, panel_backend="numpy",
                             panel_cache=False, panel_kutta="pressure")
    if case == "indicial":
        options = dict(kind="alpha", s_end=1.0)
    else:
        options = dict(n_steps=2, initial_wake="impulsive" if case == "free" else "steady")
        if flap:
            options["controls"] = {"flap": lambda t: 0.2 * t}
        if case in ("flight", "trim"):
            iterations = 1 if case == "trim" else 3
            if case == "trim":
                options["gust"] = vt.one_minus_cosine(0.5, 2.0, "vertical")
            size = tools._panel_march_size(ac, sett, fc, ("flap",), 1.0)
        else:
            options["motion"] = {"pitch": lambda t: 0.1 * t}

    def estimate_of(kutta):
        s = sett.clone()
        s.panel_kutta = kutta
        if case == "indicial":
            return vt.indicial_response(ac, fc, s, estimate_only=True, **options)
        if case in ("flight", "trim"):
            return iterations * tools._panel_march_work(
                size, ground=True, moving=True, steady=True, n_steps=2, t_end_s=None, dt_s=None,
                n_marches=1, coupled=True, panel_kutta=kutta,
            )
        return vt.time_response(ac, fc, s, estimate_only=True, **options)

    estimate = estimate_of("pressure")
    if case == "indicial":
        assert estimate > 244276
        result = vt.indicial_response(ac, fc, sett, **options)
        assert len(fits) == 2 * len(result.time)
    elif case in ("flight", "trim"):
        result = vt.free_flight(ac, fc, sett, mass=250.0, inertia=np.diag([50.0, 75.0, 100.0]),
                                dofs=("z",), max_subiterations=iterations, **options)
        assert len(fits) > len(result.time)
        if case == "trim":
            # Both the trim probe and step zero solve an initial sheet.
            assert len(fits) == len(result.time) + 3
    else:
        assert estimate == tools._time_march_work(
            ac, sett, fc, n_steps=2, dt_s=None, t_end_s=None, initial_wake=options["initial_wake"],
            controls=("flap",) if flap else (),
        )
        assert sum(counts.values()) == 0
        result = vt.time_response(ac, fc, sett, **options)
        assert len(fits) == len(result.time) + int(options["initial_wake"] == "steady")
    counted = dict(counts)
    print("Pressure work", case, "iterations", fits, counted, "estimate", estimate)
    assert sum(fits) > 0
    assert all(value > 0 for value in counted.values())
    assert sum(counted.values()) <= estimate

    # The Morino slack is much larger than the pressure work of these
    # cases. Check each pressure part alone against its own count, so
    # that a missing part fails.
    morino = estimate_of("morino")
    parts = tools._panel_pressure_work
    for name in ("newton", "svd", "sensitivity", "edge", "gradient"):
        with monkeypatch.context() as patch:
            patch.setattr(tools, "_panel_pressure_work", lambda n, s, name=name: {name: parts(n, s)[name]})
            reserved = estimate_of("pressure") - morino
        # Each rounded estimate can lose one unit.
        assert counted[name] <= reserved + 1, (name, counted[name], reserved)


def test_newton_limit_applies_to_step_zero_sheet_and_both_histories(monkeypatch):
    """Isolate the work per Newton iteration from the common Morino work."""
    ac = build_aircraft_from_spec(wing=WING)
    fc = build_flight_condition_from_spec(FC)
    sett = vt.SolverSettings(solver_type="panel3d", n_panels=4, n_chord=6, panel_kutta="pressure")

    size = tools._panel_march_size(ac, sett, fc, (), 1.0)

    # A whole multiple of the divisor makes the change exact after rounding.
    limit = pressure.MAX_ITERATIONS

    def increment(steps, steady=False, histories=1, coupled=False):
        def estimate(iterations):
            monkeypatch.setattr(pressure, "MAX_ITERATIONS", iterations)
            return tools._panel_march_work(
                size, ground=True, moving=False, steady=steady, n_steps=steps, t_end_s=None, dt_s=None,
                n_marches=histories, coupled=coupled, panel_kutta=sett.panel_kutta,
            )

        return estimate(limit + 3 * int(tools._RING_PAIR_FLOPS)) - estimate(limit)

    # Remove the steady base. The two histories also have two steady perturbations.
    one = increment(1)
    sample = increment(2) - one
    base = one - 2 * sample
    assert sample > 0 and base > 0
    assert increment(2, steady=True) == 4 * sample + 2 * base
    assert increment(2, steady=True, coupled=True) == 6 * sample + base
    assert increment(2, histories=2) == 6 * sample + 3 * base
