"""Check the drag rating at the local shedding edge and at the lowest surface point."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero.system import GroundPlane
from ventorum.agent import call_tool, get_tool_schemas, handle_message
from ventorum.agent.response import compact_trust, trust_payload
from ventorum.agent.tools import _stability_trust
from ventorum.core.errors import ValidityError
from ventorum.core.trust import (
    _evaluate_aerodynamic_trust_batch,
    cap_nonconvergence_trust,
    cap_refinement_trust,
    evaluate_aerodynamic_trust,
    trailing_edge_clearance,
    uncertainty_bands,
)
from ventorum.solvers.factory import make_solver
from ventorum.unsteady import dynamic_stall
from ventorum.unsteady.derivatives import _build_unsteady_trust
from ventorum.unsteady.response import _add_viscous_notes, _pack_trust
from ventorum.viscous import strip_ibl
from ventorum.viscous.alpha_correction import solve_viscous


_GAPS = (0.20, 0.12, 0.10, 0.08)
_PATHS = ("vlm", "morino", "pressure", "viscous_vlm", "viscous_panel3d",
          "viscous_pressure", "moment_only")
_LOADS = dict(CL=0.5, CDi=0.012, CD_total=0.02)


def _wing(shape=None, tip=1.0, drop=0.0):
    """Return a wing with the given tip chord [m] and tip drop [m]."""
    return vt.LiftingSurface(
        name="Wing", semi_span=4.0, spacing="uniform",
        sections=[vt.WingSection(0, 1.0, shape=shape, z_le=0.0),
                  vt.WingSection(1, tip, shape=shape, z_le=-drop)],
    )


def _batch(path, h=0.21):
    """Solve three angles at a common reference height [m]."""
    model = "vlm" if path.endswith("vlm") else "panel3d"
    wing = _wing(None if model == "vlm" else "0012")
    settings = vt.SolverSettings(
        solver_type=model, n_panels=6, n_chord=10, spacing="uniform",
        panel_kutta="pressure" if path.endswith("pressure") else "morino",
        panel_ground_solver="direct",
    )
    angles = np.arcsin(0.21 - np.array(_GAPS))
    case = vt.FlightCondition(V_inf=30.0, h=h)
    if path.startswith("viscous") or path == "moment_only":
        cases = [replace(case, alpha=float(a)) for a in angles]
        return solve_viscous(wing, cases, settings, vt.LinearAirfoil(Cd0=0.01), model=model,
                             decambering="moment_only" if path == "moment_only" else "one_variable")
    return make_solver(model).solve_sweep(wing, case, settings, angles)


def _drag_notes(trust):
    return [w for w in trust.warnings if "Small trailing-edge clearance" in w or "Drag rating" in w]


def test_strip_chord_without_endpoint_data():
    lattice = SimpleNamespace(n_strips=1, chord=[2.0], te_left=[[2, 0, 0.2]], te_right=[[2, 1, 0.0]])
    ground = GroundPlane(normal=np.array([0.0, 0.0, 1.0]), offset=-0.16)
    assert trailing_edge_clearance(lattice, ground) == 0.08


def test_agent_defaults_to_overall_rating_for_older_trust_records():
    record = vt.TrustScore(score=0.55, rating="LOW").to_dict()
    record.pop("drag_rating", None)
    old = SimpleNamespace(**record)
    for payload in (trust_payload(old), compact_trust(old), compact_trust(record)):
        assert payload["drag_rating"] == record["rating"]


@pytest.mark.parametrize("ratio", ["te_clearance", "h_over_c"])
def test_rating_and_bands_at_each_limit(ratio):
    """Each ratio alone can limit drag. The old ground penalty still applies."""
    values = [None, 0.2, 0.15, 0.12, float(np.nextafter(0.10, 1.0)), 0.10, 0.08]
    cases = [dict(AR=8.0, **_LOADS, **{ratio: value}) for value in values]
    for value, case, batched in zip(values, cases, _evaluate_aerodynamic_trust_batch(cases)):
        trust = evaluate_aerodynamic_trust(**case)
        assert batched == trust
        limited = value is not None and value <= 0.10
        assert trust.rating != "UNRELIABLE"
        assert trust.drag_rating == ("UNRELIABLE" if limited else trust.rating)
        cl, cdi, ld = uncertainty_bands(**_LOADS, score=trust.score)
        if limited:
            _, cdi, ld = uncertainty_bands(**_LOADS, score=0.0)
            note = next(w for w in trust.warnings if "Drag rating" in w)
            assert ("h_te/c" if ratio == "te_clearance" else "h_min/c") in note
            assert "lift" in note and "moment" in note and "UNRELIABLE" in note
            assert "Drag UNRELIABLE" in trust.summary_str()
        assert (trust.uncertainty_CL, trust.uncertainty_CDi, trust.uncertainty_LD) == (cl, cdi, ld)
        assert trust.clone() == trust
        assert trust.to_dict()["drag_rating"] == trust.drag_rating
        if ratio == "te_clearance":
            base = evaluate_aerodynamic_trust(AR=8.0, **_LOADS)
            assert (trust.score, trust.rating, trust.factors) == (base.score, base.rating, base.factors)


@pytest.mark.parametrize("gap", [None, 0.08])
def test_refinement_keeps_the_drag_limit(gap):
    trust = evaluate_aerodynamic_trust(AR=8.0, solver_type="vlm", n_chord=16, te_clearance=gap, **_LOADS)
    capped = cap_refinement_trust(trust, 1e-6, 1e-12, **_LOADS)
    assert capped.rating == "MODERATE"
    assert capped.drag_rating == ("MODERATE" if gap is None else "UNRELIABLE")
    _, cdi, ld = uncertainty_bands(**_LOADS, score=capped.score if gap is None else 0.0)
    assert (capped.uncertainty_CDi, capped.uncertainty_LD) == (cdi, ld)
    for payload in (compact_trust(capped), compact_trust(trust_payload(capped))):
        assert payload["drag_rating"] == capped.drag_rating


def _panel_march_not_converged(trust):
    return cap_nonconvergence_trust(trust, **_LOADS)


def _strip_solve_not_converged(trust):
    trust = trust.clone()
    _add_viscous_notes(trust, [], [dynamic_stall.NOT_CONVERGED_NOTE], SimpleNamespace(**_LOADS))
    return trust


def _strip_separation(trust):
    totals = SimpleNamespace(trust=trust, **_LOADS)
    strip_ibl._separation_trust(totals, np.array([[True, False]]))
    return totals.trust


@pytest.mark.parametrize("gap", [None, 0.08])
@pytest.mark.parametrize("change", [_panel_march_not_converged, _strip_solve_not_converged, _strip_separation])
def test_a_later_penalty_keeps_the_drag_limit(change, gap):
    """A function that lowers a finished score computes the bands again, with the drag limit of the result.

    Regression: these functions took the bands of CDi and L/D from the new score. The penalty
    made the two bands of a result at the clearance limit narrower.
    """
    trust = evaluate_aerodynamic_trust(AR=8.0, solver_type="vlm", n_chord=16, te_clearance=gap, **_LOADS)
    lower = change(trust)
    assert lower.score < trust.score
    assert lower.drag_rating == (lower.rating if gap is None else "UNRELIABLE")
    cl, cdi, ld = uncertainty_bands(**_LOADS, score=lower.score)
    if gap is not None:
        _, cdi, ld = uncertainty_bands(**_LOADS, score=0.0)
    assert (lower.uncertainty_CL, lower.uncertainty_CDi, lower.uncertainty_LD) == (cl, cdi, ld)
    assert lower.uncertainty_CDi >= trust.uncertainty_CDi and lower.uncertainty_LD >= trust.uncertainty_LD


@pytest.mark.parametrize("path", _PATHS)
def test_ground_batch(path):
    for gap, result in zip(_GAPS, _batch(path), strict=True):
        trust = result.totals.trust
        notes = _drag_notes(trust)
        assert any(f"h_te/c={gap:.3f}" in w for w in notes) == (gap <= 0.15)
        assert any("Drag rating" in w for w in notes) == (gap <= 0.10)
        assert trust.drag_rating == ("UNRELIABLE" if gap <= 0.10 else trust.rating)
        assert np.isfinite(result.totals.CDi)
        payload = json.loads(json.dumps(result.to_dict("summary"), allow_nan=False))
        assert payload["totals"]["trust"]["drag_rating"] == trust.drag_rating


@pytest.mark.parametrize("path", ["linear", "nonlinear", "viscous_llt", "fourier"])
def test_existing_lifting_line_limits(path):
    settings = vt.SolverSettings(n_panels=8, solver_type="linear" if path == "viscous_llt" else path)

    def solve(h):
        case = vt.FlightCondition(V_inf=30.0, alpha=0.03, h=None if h is None else h + np.sin(0.03))
        if path == "viscous_llt":
            return solve_viscous(_wing(), case, settings, vt.LinearAirfoil(), model="llt")
        return make_solver(path).solve(_wing(), case, settings)

    for gap in _GAPS:
        with pytest.raises(ValidityError, match="no ground effect" if path == "fourier" else "h_min/c"):
            solve(gap)
    trust = solve(None if path == "fourier" else 1.25).totals.trust
    assert trust.drag_rating == trust.rating
    assert not _drag_notes(trust)


@pytest.mark.parametrize("model", ["vlm", "panel3d"])
@pytest.mark.parametrize("tip, drop, gap", [(0.5, 0.13, 0.14), (1.0, 0.12, 0.08)])
def test_outboard_endpoint(model, tip, drop, gap):
    """The tip sets the local ratio. A strip mean gives the wrong value on a taper."""
    wing = _wing("0012" if model == "panel3d" else None, tip, drop)
    case = vt.FlightCondition(V_inf=30.0, alpha=0.0, h=0.20)
    settings = vt.SolverSettings(solver_type=model, n_panels=6, n_chord=8)
    trust = make_solver(model).solve(wing, case, settings).totals.trust
    assert any(f"h_te/c={gap:.3f}" in w for w in _drag_notes(trust))
    assert trust.drag_rating == "UNRELIABLE"
    assert any("h_min/c" in w and "Drag rating" in w for w in trust.warnings)


def test_panel_control_uses_the_deflected_wake_edge():
    wing = _wing("0012", tip=0.8)
    wing.controls = [vt.ControlSurface("flap", 0.2, 0.8, 0.75, np.radians(15.0))]
    case = vt.FlightCondition(V_inf=30.0, alpha=0.0, h=0.18)
    result = make_solver("panel3d").solve(wing, case, vt.SolverSettings(n_panels=8, n_chord=10))
    mesh = result.details["mesh"]
    te = mesh.nodes[mesh.wake_edges[:, 2:]]
    gap = np.min((case.h + te[..., 2]) / (1.0 - 0.2 * np.abs(te[..., 1]) / wing.semi_span))
    assert gap < 0.15
    assert any(f"h_te/c={gap:.3f}" in w for w in result.totals.trust.warnings)


def test_one_sided_panel_surface_with_explicit_ground():
    wing = _wing("0012", tip=0.5, drop=0.13)
    wing.is_symmetric = False
    ground = GroundPlane(normal=np.array([0.0, 0.0, 1.0]), offset=-0.20)
    case = vt.FlightCondition(V_inf=30.0, alpha=0.0)
    result = make_solver("panel3d").solve(wing, case, vt.SolverSettings(n_panels=6, n_chord=8), ground=ground)
    assert any("h_te/c=0.140" in w for w in result.totals.trust.warnings)
    assert result.totals.trust.drag_rating == "UNRELIABLE"


@pytest.mark.parametrize("viscous", [False, True])
def test_skin_alone_limits_drag(viscous):
    wing = _wing("0020")
    case = vt.FlightCondition(V_inf=30.0, alpha=0.01, h=0.18)
    settings = vt.SolverSettings(solver_type="panel3d", n_panels=6, n_chord=10)
    if viscous:
        result = solve_viscous(wing, case, settings, vt.LinearAirfoil(), model="panel3d")
    else:
        result = make_solver("panel3d").solve(wing, case, settings)
    trust = result.totals.trust
    assert case.h - np.sin(case.alpha) > 0.15
    assert trust.factors["ground_proximity"] == 0.45
    assert trust.drag_rating == "UNRELIABLE"
    assert not any("Small trailing-edge clearance" in w for w in trust.warnings)
    assert any("h_min/c" in w and "Drag rating" in w for w in trust.warnings)


@pytest.mark.slow
@pytest.mark.parametrize("path", _PATHS)
def test_free_air_bits_after_ground(path):
    """A ground solve must not leave a drag limit on the next free-air batch."""
    before = _batch(path, None)
    _batch(path)
    for a, b in zip(before, _batch(path, None), strict=True):
        assert a.totals == b.totals
        assert a.totals.trust.drag_rating == a.totals.trust.rating
        assert not _drag_notes(a.totals.trust)


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("path", _PATHS)
def test_device_parity(path):
    family = "lattice" if path.endswith("vlm") else "panel3d"
    if not gpu.available() or not gpu.has_kernels(family):
        pytest.skip("Needs CUDA and the solver kernels.")
    device, precision = gpu.get_device(), gpu._precision
    try:
        gpu.set_precision("float64")
        gpu.set_device("cpu")
        cpu = _batch(path)
        gpu.set_device("gpu")
        for a, b in zip(cpu, _batch(path), strict=True):
            assert b.details["dispatch"]["device"] == "gpu"
            x, y = a.totals.trust, b.totals.trust
            assert (x.rating, x.drag_rating, _drag_notes(x)) == (y.rating, y.drag_rating, _drag_notes(y))
    finally:
        gpu.set_device(device)
        gpu.set_precision(precision)


def _agent_and_mcp(name, args):
    direct = call_tool(name, args)
    assert direct["status"] == "success", direct
    msg = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}}
    reply = json.loads(handle_message(json.dumps(msg)))
    assert not reply["result"]["isError"]
    return direct, json.loads(reply["result"]["content"][0]["text"])


@pytest.mark.parametrize("name", ["ventorum_wing_analysis", "ventorum_panel_analysis"])
@pytest.mark.parametrize("height", [None, 0.11])
def test_agent_json_and_mcp(name, height):
    flight = {"alpha_deg": 2.0, "V_inf_m_s": 30.0}
    if height is not None:
        flight["h_m"] = height
    args = {"wing": {"span_m": 8.0, "chord_m": 1.0, "shape": "0012"},
            "flight_condition": flight, "settings": {"n_panels": 6, "n_chord": 10}}
    schema = next(s for s in get_tool_schemas("mcp") if s["name"] == name)
    assert "drag_rating" in schema["description"]
    direct, mcp = _agent_and_mcp(name, args)
    trust = direct["trust"]
    assert trust["drag_rating"] == (trust["rating"] if height is None else "UNRELIABLE")
    # The summary names the drag rating only when it is lower than the overall rating.
    assert ("drag UNRELIABLE" in direct["executive_summary"]) == (trust["drag_rating"] != trust["rating"])
    assert mcp["trust"] == trust


def test_agent_drag_rows():
    wing = {"span_m": 8.0, "chord_m": 1.0}
    settings = {"n_panels": 6, "n_chord": 10}
    flight = {"alpha_deg": 2.0, "h_m": 0.11}
    for result in _agent_and_mcp("ventorum_ground_effect", dict(
            wing=wing, settings=settings, heights_m=[0.11, 0.4], alpha_deg=2.0, detail_level="summary")):
        assert result["rows"][0]["drag_rating"] == result["summary"]["drag_rating_lowest"] == "UNRELIABLE"
        assert result["rows"][1]["drag_rating"] == result["rows"][1]["trust_rating"]
    for result in _agent_and_mcp("ventorum_polar_sweep", dict(
            wing=wing, settings=settings, flight_condition={"h_m": flight["h_m"]}, alpha_start_deg=1, alpha_end_deg=2,
            alpha_step_deg=1, detail_level="full")):
        assert result["polar_summary"]["drag_rating_lowest"] == "UNRELIABLE"
        for row, point in zip(result["polar_table"], result["trust_per_point"], strict=True):
            assert row["drag_rating"] == point["drag_rating"] == "UNRELIABLE"
    for result in _agent_and_mcp("ventorum_batch_evaluate", dict(
            candidates=[{"wing": wing}], settings=settings, flight_condition=flight, n_jobs=1)):
        assert result["rankings"][0]["drag_rating"] == "UNRELIABLE"


def test_unsteady_cap_keeps_drag_bands_and_field():
    """A Mach cap on the unsteady trust keeps the zero-score drag bands."""
    base = evaluate_aerodynamic_trust(AR=8.0, te_clearance=0.08, **_LOADS)
    totals = SimpleNamespace(**_LOADS)
    trust, _ = _build_unsteady_trust(
        base, n_chord=16, dx_te_ratio=np.ones(1), k_values=np.zeros(1), wake_chords=50.0,
        base_totals=totals, peak_local_mach=0.5)
    assert trust.score < base.score
    assert trust.drag_rating == "UNRELIABLE"
    cl, _, _ = uncertainty_bands(**_LOADS, score=trust.score)
    _, cdi, ld = uncertainty_bands(**_LOADS, score=0.0)
    assert (trust.uncertainty_CL, trust.uncertainty_CDi, trust.uncertainty_LD) == (cl, cdi, ld)
    assert _pack_trust(trust)["drag_rating"] == "UNRELIABLE"


def test_stability_payload_gives_lowest_drag_rating():
    """A perturbed case with a drag limit sets the drag rating of the payload."""
    free = evaluate_aerodynamic_trust(AR=8.0, **_LOADS)
    near = evaluate_aerodynamic_trust(AR=8.0, te_clearance=0.08, **_LOADS)
    assert near.score == free.score
    totals = {k: SimpleNamespace(trust=near if k == "a-" else free, CY_farfield=None)
              for k in ("base", "a+", "a-", "b+", "b-")}
    cases = {"a+": (0.5, 0.0), "a-": (-0.5, 0.0), "b+": (0.0, 1.0), "b-": (0.0, -1.0)}
    payload = _stability_trust(totals, cases, 0.0, np.radians(1.0))
    assert payload["rating"] == free.rating
    assert payload["drag_rating"] == "UNRELIABLE"
