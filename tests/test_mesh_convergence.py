# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""
Comprehensive tests for automated mesh convergence study, discretization optimization,
and dimensionless generalization guidelines in Ventorum.
"""

from __future__ import annotations

import json
import numpy as np
import pytest
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless test runs
import matplotlib.pyplot as plt

import ventorum as vt
from ventorum.geometry.mesh_convergence import (
    run_mesh_convergence_study,
    MeshConvergenceResult,
    GeneralizationGuideline,
)
from ventorum.agent.dispatcher import call_tool


@pytest.fixture
def planar_rectangular_wing() -> vt.LiftingSurface:
    """Standard planar rectangular benchmark wing (AR=8, span=10m, chord=1.25m)."""
    return vt.LiftingSurface(
        name="PlanarBenchWing",
        semi_span=5.0,
        sections=[
            vt.WingSection(y_frac=0.0, chord=1.25),
            vt.WingSection(y_frac=1.0, chord=1.25),
        ],
        sweep_le=0.0,
        dihedral=0.0,
        is_symmetric=True,
    )


@pytest.fixture
def multi_surface_aircraft() -> vt.Aircraft:
    """Two-surface aircraft: primary wing + smaller inverted V-tail."""
    main_wing = vt.LiftingSurface(
        name="MainWing",
        semi_span=1.5,
        sections=[
            vt.WingSection(y_frac=0.0, chord=0.25),
            vt.WingSection(y_frac=1.0, chord=0.15),
        ],
        sweep_le=np.radians(1.5),
        dihedral=np.radians(2.0),
        is_symmetric=True,
    )
    v_tail = vt.LiftingSurface(
        name="VTail",
        semi_span=0.4,
        sections=[
            vt.WingSection(y_frac=0.0, chord=0.14),
            vt.WingSection(y_frac=1.0, chord=0.09),
        ],
        sweep_le=np.radians(8.0),
        dihedral=np.radians(-38.0),
        position=np.array([0.9, 0.0, 0.05]),
        is_symmetric=True,
    )
    ac = vt.Aircraft(name="BenchUAV", surfaces=[main_wing, v_tail])
    ac.compute_reference_values()
    return ac


def test_planar_wing_mesh_convergence(planar_rectangular_wing):
    """Verify that mesh convergence study correctly identifies minimal and recommended meshes."""
    cond = vt.FlightCondition(V_inf=40.0, alpha=np.radians(5.0))
    study = run_mesh_convergence_study(
        case=planar_rectangular_wing,
        condition=cond,
        tolerance_pct=0.5,
        panel_counts=(10, 15, 20, 30, 40),
        ref_n_panels=80,
        spacing_schemes=("half-cosine", "uniform"),
        progress=False,
    )

    assert isinstance(study, MeshConvergenceResult)
    assert len(study.points) == 10  # 5 panel counts * 2 spacing schemes
    assert study.reference_point.n_panels == 80
    assert study.reference_point.CL > 0.0
    assert study.reference_point.CDi > 0.0

    # Minimal and recommended meshes should be identified
    min_mesh = study.minimal_mesh
    rec_mesh = study.recommended_mesh
    assert min_mesh is not None
    assert rec_mesh is not None

    # Minimal mesh must be accurate within tolerance
    assert min_mesh.is_accurate
    assert min_mesh.error_cl_pct <= study.tolerance_pct
    assert min_mesh.error_cdi_pct <= study.tolerance_pct

    # Recommended mesh panel count >= minimal mesh panel count (or higher safety margin)
    assert rec_mesh.total_panels >= min_mesh.total_panels
    assert rec_mesh.is_accurate

    # Generalization guidelines
    guideline = study.generalization
    assert isinstance(guideline, GeneralizationGuideline)
    assert guideline.panels_per_ar > 0.0
    assert guideline.aspect_ratio == pytest.approx(8.0, rel=1e-3)
    assert "half-cosine" in guideline.spacing_selection_rule.lower()
    assert guideline.recommended_n_panels == rec_mesh.n_panels


def test_spacing_scheme_efficiency_comparison(planar_rectangular_wing):
    """Verify that tip-clustered half-cosine spacing is more efficient than uniform spacing."""
    cond = vt.FlightCondition(V_inf=50.0, alpha=np.radians(4.0))
    study = run_mesh_convergence_study(
        case=planar_rectangular_wing,
        condition=cond,
        tolerance_pct=0.5,
        panel_counts=(15, 30),
        ref_n_panels=80,
        spacing_schemes=("half-cosine", "uniform"),
        progress=False,
    )

    # Find N=15 points for half-cosine and uniform
    hc_15 = next(p for p in study.points if p.n_panels == 15 and p.spacing == "half-cosine")
    u_15 = next(p for p in study.points if p.n_panels == 15 and p.spacing == "uniform")

    # Half-cosine tip clustering accurately captures tip circulation dropoff,
    # giving lower lift error at N=15
    assert hc_15.error_cl_pct < u_15.error_cl_pct
    assert hc_15.is_safe and u_15.is_safe


def test_multi_surface_aircraft_with_proportional_panels(multi_surface_aircraft):
    """Verify convergence study on multi-surface aircraft with proportional panel allocation."""
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    study = run_mesh_convergence_study(
        case=multi_surface_aircraft,
        condition=cond,
        tolerance_pct=0.5,
        panel_counts=(15, 25, 35),
        ref_n_panels=70,
        spacing_schemes="auto",
        proportional_panels=True,
        progress=False,
    )

    assert len(study.points) == 3
    # Check that total panels properly includes both surfaces with proportional scaling
    for pt in study.points:
        # On symmetry half-mesh: Wing (N) + Tail (clamped proportional) > N
        assert pt.total_panels > pt.n_panels
        assert pt.CL > 0
        assert pt.CDi > 0
        assert pt.cond_num < 1e8  # Well conditioned

    # Summary table should format cleanly
    summary_txt = study.summary(as_markdown=False)
    assert "Ventorum MESH CONVERGENCE STUDY" in summary_txt
    assert "[+] MINIMAL MESH:" in summary_txt
    assert "[+] RECOMMENDED MESH:" in summary_txt

    summary_md = study.summary(as_markdown=True)
    assert "| N_ref | Spacing | N_tot |" in summary_md


def test_mesh_convergence_across_alpha_sweep(planar_rectangular_wing):
    """Verify that mesh convergence evaluates accuracy across the entire flight envelope."""
    study = run_mesh_convergence_study(
        case=planar_rectangular_wing,
        tolerance_pct=0.8,
        panel_counts=(12, 20, 30),
        ref_n_panels=60,
        spacing_schemes="auto",
        evaluate_sweep=True,
        alpha_sweep_deg=[-2.0, 2.0, 6.0, 10.0],
        progress=False,
    )

    assert len(study.alpha_tested_deg) == 4
    for pt in study.points:
        # Sweep errors must be computed
        assert pt.max_sweep_error_pct >= 0.0
        assert pt.mean_sweep_error_pct >= 0.0
        assert pt.max_sweep_error_pct >= pt.mean_sweep_error_pct

    # Recommended mesh must pass across the sweep
    assert study.recommended_mesh.max_sweep_error_pct <= study.tolerance_pct


def test_ventorum_instance_integration(planar_rectangular_wing):
    """Verify calling mesh convergence directly on an Ventorum case instance."""
    case = vt.Ventorum(
        name="StudyCase",
        geometry=planar_rectangular_wing,
        alpha_deg=4.0,
        V_inf=45.0,
        n_panels=80,
    )

    study = case.run_mesh_convergence(
        tolerance_pct=0.5,
        panel_counts=(15, 25, 35),
        ref_n_panels=60,
        spacing_schemes="auto",
        apply_to_case=True,
    )

    assert isinstance(study, MeshConvergenceResult)
    # Check that settings were applied to case
    assert case.settings.n_panels == study.recommended_settings.n_panels
    assert case.settings.spacing == study.recommended_settings.spacing

    # Test explicit apply_mesh_recommendation
    case.settings.n_panels = 999
    case.apply_mesh_recommendation(study)
    assert case.settings.n_panels == study.recommended_settings.n_panels


def test_target_metrics_and_circulation_l2_error(planar_rectangular_wing):
    """Verify selective target metrics (CL only, CDi only, circulation L2 norm)."""
    cond = vt.FlightCondition(V_inf=50.0, alpha=np.radians(5.0))

    # 1. Target CL
    study_cl = run_mesh_convergence_study(
        case=planar_rectangular_wing,
        condition=cond,
        tolerance_pct=0.3,
        target_metric="CL",
        panel_counts=(15, 25),
        ref_n_panels=60,
        spacing_schemes="auto",
    )
    assert study_cl.target_metric == "CL"
    assert study_cl.minimal_mesh.error_cl_pct <= 0.3

    # 2. Target circulation L2 error
    study_gamma = run_mesh_convergence_study(
        case=planar_rectangular_wing,
        condition=cond,
        tolerance_pct=1.0,
        target_metric="circulation",
        panel_counts=(15, 25),
        ref_n_panels=60,
        spacing_schemes="auto",
    )
    assert study_gamma.target_metric == "circulation"
    assert study_gamma.minimal_mesh.error_gamma_l2_pct <= 1.0


def test_study_serialization_and_dict(planar_rectangular_wing):
    """Verify that MeshConvergenceResult serializes to valid JSON dictionary."""
    study = run_mesh_convergence_study(
        case=planar_rectangular_wing,
        tolerance_pct=0.5,
        panel_counts=(10, 20),
        ref_n_panels=40,
        spacing_schemes="auto",
    )

    data = study.to_dict()
    assert isinstance(data, dict)
    assert "recommended_mesh" in data
    assert "minimal_mesh" in data
    assert "generalization" in data
    assert "points" in data
    assert len(data["points"]) == 2

    # Verify JSON serializability
    json_str = json.dumps(data)
    assert len(json_str) > 0


def test_mesh_convergence_plot_generation(planar_rectangular_wing, tmp_path):
    """Verify that plot() creates a valid matplotlib figure with 4 subplots and exports to file."""
    study = run_mesh_convergence_study(
        case=planar_rectangular_wing,
        tolerance_pct=0.5,
        panel_counts=(10, 20),
        ref_n_panels=40,
        spacing_schemes="auto",
    )

    fig_path = tmp_path / "test_convergence.png"
    fig = study.plot(save_path=fig_path, show=False)
    assert isinstance(fig, plt.Figure)
    assert len(fig.axes) >= 4  # 4 subplots (plus possible twinx)
    assert fig_path.exists()
    assert fig_path.stat().st_size > 0
    plt.close(fig)


def test_agent_tool_mesh_convergence():
    """Agent tool 'ventorum_mesh_convergence' through the dispatcher, with strict inputs."""
    wing_spec = {
        "span_m": 10.0,
        "root_chord_m": 1.5,
        "tip_chord_m": 1.0,
        "sweep_le_deg": 0.0,
        "dihedral_deg": 0.0,
    }
    flight_cond = {"V_inf_m_s": 45.0, "alpha_deg": 4.0}

    res = call_tool(
        "ventorum_mesh_convergence",
        {
            "wing": wing_spec,
            "flight_condition": flight_cond,
            "tolerance_pct": 0.5,
            "panel_counts": [12, 20, 30],
            "spacing_schemes": ["half-cosine", "uniform"],
            "ref_n_panels": 60,
            "detail_level": "standard",
        },
    )

    assert res["status"] == "success", res
    json.dumps(res, allow_nan=False)
    assert "minimal_mesh" in res
    assert "recommended_mesh" in res
    assert "recommended_settings" in res
    assert "generalization" in res
    assert "summary_markdown" in res
    assert res["recommended_settings"]["n_panels"] in [12, 20, 30]
    assert res["executive_summary"].startswith("[Ventorum RESULT]")

    # Strict inputs: an unknown key and a too-small reference mesh are refused.
    bad = call_tool("ventorum_mesh_convergence", {"wing": wing_spec, "panels": [12, 20]})
    assert bad["status"] == "error" and bad["error"]["type"] == "invalid_input"
    bad = call_tool("ventorum_mesh_convergence",
                    {"wing": wing_spec, "panel_counts": [12, 20], "ref_n_panels": 20})
    assert bad["status"] == "error" and "ref_n_panels" in bad["error"]["message"]


# ── Regression tests: per-surface overrides, settings, span coordinate, reuse ──

def _wing_and_tail(tail_n_panels: int | None = 10, tail_spacing: str | None = None) -> vt.Aircraft:
    wing = vt.LiftingSurface(
        name="Wing", semi_span=3.0,
        sections=[vt.WingSection(y_frac=0.0, chord=1.0), vt.WingSection(y_frac=1.0, chord=0.6)],
    )
    tail = vt.LiftingSurface(
        name="Tail", semi_span=1.0,
        sections=[vt.WingSection(y_frac=0.0, chord=0.5), vt.WingSection(y_frac=1.0, chord=0.4)],
        position=np.array([3.0, 0.0, 0.3]), n_panels=tail_n_panels, spacing=tail_spacing,
    )
    return vt.Aircraft(name="WingTail", surfaces=[wing, tail])


def test_gci_recognises_float32_noise():
    from ventorum.core.datatypes import SolverResult
    from ventorum.geometry.mesh_convergence import MeshConvergencePoint, _compute_gci_triplets

    points = []
    for n in (10, 20, 40):
        result = SolverResult(details={"dispatch": {"precision": "float32"}})
        points.append(MeshConvergencePoint(
            n_panels=n, spacing="auto", total_panels=n, panels_solved=n, result=result,
            CL=0.3 + 1e-6 / n, CDi=0.01 + 0.01 / n,
        ))
    _compute_gci_triplets({"auto": points})
    assert points[-1].gci_cl is None
    assert points[-1].gci_cdi is not None


def test_gci_skips_repeated_surface_counts(planar_rectangular_wing):
    """A nominal refinement cannot supply an order when the surface mesh repeats."""
    planar_rectangular_wing.n_panels = 16
    study = run_mesh_convergence_study(
        planar_rectangular_wing, panel_counts=(10, 20, 40), ref_n_panels=80,
        spacing_schemes="uniform", solver_type="linear",
    )
    assert any("same panel count" in note for note in study.notes)
    assert study.points[-1].gci_cl is None and study.points[-1].gci_cdi is None


def test_surface_n_panels_override_is_refined_with_level():
    """A surface with its own n_panels is refined at each level (no false convergence)."""
    ac = _wing_and_tail(tail_n_panels=40, tail_spacing="uniform")
    study = run_mesh_convergence_study(
        ac, tolerance_pct=1.0, panel_counts=(10, 20), ref_n_panels=40,
        spacing_schemes="auto", proportional_panels=False,
    )
    # Base n_panels is 80, so the tail count is scaled by n / 80 (at least 4).
    tail_strips = [len(p.result.spanwise[1].gamma) for p in study.points]
    ref_tail = len(study.reference_result.spanwise[1].gamma)
    assert tail_strips == [2 * 5, 2 * 10]
    assert ref_tail == 2 * 20
    assert study.recommended_surface_n_panels[0] is None
    assert study.recommended_surface_n_panels[1] in (5, 10)
    # The input aircraft is not changed.
    assert ac.surfaces[1].n_panels == 40 and ac.surfaces[1].spacing == "uniform"


def test_surface_override_counts_in_total_panels():
    ac = _wing_and_tail(tail_n_panels=40)
    study = run_mesh_convergence_study(
        ac, tolerance_pct=1.0, panel_counts=(10, 20), ref_n_panels=40,
        spacing_schemes="auto", proportional_panels=False,
    )
    # Tail: round(40 * n / 80) panels per half; with symmetry one half is counted.
    assert [p.total_panels for p in study.points] == [10 + 5, 20 + 10]
    assert study.reference_point.total_panels == 40 + 20


def test_recommended_settings_keep_base_settings():
    case = vt.Ventorum(
        name="Keep",
        geometry=_wing_and_tail(tail_n_panels=None),
        alpha_deg=4.0,
        settings=vt.SolverSettings(n_panels=40, n_chord=2, chord_spacing="cosine", min_panels=5,
                                    wake_alignment="body"),
    )
    study = case.run_mesh_convergence(
        tolerance_pct=2.0, panel_counts=(10, 20), ref_n_panels=30, spacing_schemes="auto",
        apply_to_case=True,
    )
    rs = study.recommended_settings
    assert rs.n_chord == 2 and rs.chord_spacing == "cosine"
    assert rs.min_panels == 5 and rs.wake_alignment == "body"
    assert rs.n_panels == study.recommended_mesh.n_panels
    assert case.settings.n_chord == 2
    assert study.to_dict()["recommended_settings"]["n_chord"] == 2


def test_circulation_error_uses_span_coordinate_on_fin():
    """The circulation error of a vertical fin is taken along its span, not along y."""
    from ventorum.geometry.mesh_convergence import _gamma_l2_error_pct, _span_coordinate

    wing = vt.LiftingSurface(name="Wing", semi_span=3.0,
                              sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 0.8)])
    fin = vt.LiftingSurface(name="Fin", semi_span=1.0,
                             sections=[vt.WingSection(0.0, 0.8), vt.WingSection(1.0, 0.5)],
                             is_symmetric=False, dihedral=np.radians(90.0), position=np.array([3.0, 0.0, 0.0]))
    ac = vt.Aircraft(surfaces=[wing, fin])
    cond = vt.FlightCondition(alpha=np.radians(4.0), beta=np.radians(5.0))
    coarse = vt.analyze(ac, cond, vt.SolverSettings(n_panels=10))
    fine = vt.analyze(ac, cond, vt.SolverSettings(n_panels=40))
    eta = _span_coordinate(coarse, 1)
    assert np.ptp(coarse.spanwise[1].y) < 1e-9  # y does not change along the fin
    assert np.ptp(eta) > 0.8
    assert _gamma_l2_error_pct(fine, fine) == 0.0
    assert _gamma_l2_error_pct(coarse, fine) < 10.0


def test_levels_with_same_mesh_and_primary_alpha_are_solved_once(planar_rectangular_wing, monkeypatch):
    """'auto' gives 'half-cosine' on a planar wing: that level is solved once, and the
    sweep angle equal to the primary condition is not solved again."""
    calls = {"n": 0}
    real = vt.analyze

    def counting(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(vt, "analyze", counting)
    cond = vt.FlightCondition(alpha=np.radians(5.0))
    study = run_mesh_convergence_study(
        planar_rectangular_wing, condition=cond, tolerance_pct=1.0, panel_counts=(10, 20),
        ref_n_panels=40, spacing_schemes=("auto", "half-cosine"),
        evaluate_sweep=True, alpha_sweep_deg=(0.0, 5.0),
    )
    # Reference: 2 solves (alpha 0 and 5). Two distinct levels: 2 solves each.
    assert calls["n"] == 2 + 2 * 2
    by_n = {}
    for p in study.points:
        by_n.setdefault(p.n_panels, []).append(p)
    for pts in by_n.values():
        assert len(pts) == 2 and pts[0].result is pts[1].result


def test_discarded_spacing_call_is_removed():
    import ventorum.geometry.mesh_convergence as mc

    assert not hasattr(mc, "determine_optimal_spacing")


# ── A single requested angle is solved exactly ───────────────────────────────

def test_single_angle_sweep_solves_requested_angle(planar_rectangular_wing):
    """alpha_sweep_deg=[3.0] solves 3 deg (plus the condition alpha), not the default sweep."""
    cond = vt.FlightCondition(V_inf=40.0, alpha=np.radians(4.0))
    study = run_mesh_convergence_study(
        case=planar_rectangular_wing,
        condition=cond,
        tolerance_pct=5.0,
        panel_counts=(10, 12),
        ref_n_panels=20,
        spacing_schemes=("half-cosine",),
        evaluate_sweep=True,
        alpha_sweep_deg=[3.0],
        progress=False,
    )
    assert sorted(study.alpha_tested_deg) == pytest.approx([3.0, 4.0])
    assert len(study.alpha_tested_deg) == 2


def test_single_angle_matching_condition_needs_no_extra_solve(planar_rectangular_wing):
    """alpha_sweep_deg equal to the condition alpha solves exactly that angle."""
    cond = vt.FlightCondition(V_inf=40.0, alpha=np.radians(4.0))
    study = run_mesh_convergence_study(
        case=planar_rectangular_wing,
        condition=cond,
        tolerance_pct=5.0,
        panel_counts=(10, 12),
        ref_n_panels=20,
        spacing_schemes=("half-cosine",),
        evaluate_sweep=True,
        alpha_sweep_deg=[4.0],
        progress=False,
    )
    assert study.alpha_tested_deg == pytest.approx([4.0])


# ── No recommendation without convergence ────────────────────────────────────

def _swept_wing() -> vt.LiftingSurface:
    """Return a swept tapered wing on which the quarter-chord lifting line is not grid convergent."""
    return vt.LiftingSurface(
        name="SweptBenchWing",
        semi_span=5.0,
        sections=[
            vt.WingSection(y_frac=0.0, chord=1.25),
            vt.WingSection(y_frac=1.0, chord=0.6),
        ],
        sweep_le=np.radians(30.0),
        dihedral=0.0,
        is_symmetric=True,
    )


def test_not_converged_gives_no_recommendation():
    """Without an accurate level there is no recommended level and no scaling guideline."""
    from ventorum.solvers.linear import LLTSettings

    cond = vt.FlightCondition(V_inf=40.0, alpha=np.radians(5.0))
    # Only the quarter-chord line has the sweep diagnosis.
    case = vt.Ventorum(name="SweptBench", geometry=_swept_wing(), condition=cond,
                       settings=LLTSettings(solver_type="linear", section_point="quarter_chord"))
    study = run_mesh_convergence_study(
        case=case,
        condition=cond,
        tolerance_pct=0.1,
        panel_counts=(10, 15, 20),
        ref_n_panels=80,
        spacing_schemes=("half-cosine",),
        solver_type="linear",
        progress=False,
    )
    assert study.converged is False
    assert study.diagnosis is not None
    assert "lifting" in study.diagnosis.lower() and "sweep" in study.diagnosis.lower()
    assert "quarter-chord" in study.diagnosis and "section_point='weissinger'" in study.diagnosis
    text = study.summary(as_markdown=False)
    assert "not converged within tolerance" in text.lower()
    assert "RECOMMENDED" not in text
    assert "Scaling Guideline" not in text
    assert "no mesh" in text.lower() and "no scaling guideline" in text.lower()
    assert "sweep" in text.lower()
    md = study.summary(as_markdown=True)
    assert "RECOMMENDED" not in md
    assert "Scaling Guideline" not in md
    assert "no scaling guideline" in md.lower()
    data = study.to_dict()
    assert data["minimal_mesh"] is None and data["recommended_mesh"] is None
    assert data["generalization"] is None
    assert data["diagnosis"] == study.diagnosis

    res = call_tool(
        "ventorum_mesh_convergence",
        {
            "wing": {"span_m": 10.0, "root_chord_m": 1.25, "tip_chord_m": 0.6,
                     "sweep_le_deg": 30.0, "dihedral_deg": 0.0},
            "flight_condition": {"V_inf_m_s": 40.0, "alpha_deg": 5.0},
            "tolerance_pct": 0.1,
            "panel_counts": [10, 15, 20],
            "spacing_schemes": ["half-cosine"],
            "ref_n_panels": 80,
            "solver": "linear",
            "detail_level": "standard",
        },
    )
    assert res["status"] == "success", res
    assert res["converged"] is False
    assert res["minimal_mesh"] is None and res["recommended_mesh"] is None
    assert res["generalization"] is None
    # The tool uses the default Weissinger points: the coarse levels miss
    # the tolerance, but the method converges with sweep.
    assert res["diagnosis"] and "not grid convergent" not in res["diagnosis"]
    assert "not converged" in res["executive_summary"].lower()
    assert "RECOMMENDED" not in res["summary_markdown"]
    assert "Scaling Guideline" not in res["summary_markdown"]


class _FakeClock:
    """Replace ``time`` in the mesh-convergence module with a controlled clock.

    Each call of ``perf_counter`` advances the clock by the next step [s].
    With ``rising=True`` the steps increase, so a level that is timed later
    seems slower. With ``rising=False`` the steps decrease, so a level that
    is timed later seems faster.
    """

    def __init__(self, rising: bool) -> None:
        self.rising = rising
        self.t = 0.0
        self.calls = 0

    def perf_counter(self) -> float:
        self.calls += 1
        step = self.calls if self.rising else max(1000 - self.calls, 1)
        self.t += 1e-3 * step
        return self.t


def test_recommendation_does_not_depend_on_measured_times(monkeypatch):
    """The recommended and minimal meshes must not change with the solve times.

    Regression test: the selection used the measured solve time to break a
    tie between two levels with the same panel count, so two runs on a
    loaded machine could recommend different meshes. The two runs below use
    clocks that order the solve times of the levels in opposite directions.
    """
    import ventorum.geometry.mesh_convergence as mc

    args = {
        "wing": {"span_m": 10.0, "root_chord_m": 1.25, "tip_chord_m": 1.25,
                 "sweep_le_deg": 0.0, "dihedral_deg": 0.0},
        "flight_condition": {"V_inf_m_s": 40.0, "alpha_deg": 5.0},
        "tolerance_pct": 5.0,
        "panel_counts": [12, 16],
        "spacing_schemes": ["half-cosine", "uniform"],
        "ref_n_panels": 40,
        "solver": "linear",
        "detail_level": "full",
    }
    outputs = []
    for rising in (True, False):
        clock = _FakeClock(rising)
        monkeypatch.setattr(mc, "time", clock)
        res = call_tool("ventorum_mesh_convergence", args)
        assert res["status"] == "success", res
        assert clock.calls > 0
        outputs.append(res)

    a, b = outputs
    # The fake clocks give different times, so the test really changes them.
    times_a = [p["solve_time_ms"] for p in a["all_evaluated_points"]]
    times_b = [p["solve_time_ms"] for p in b["all_evaluated_points"]]
    assert times_a != times_b
    # Both spacings at the selected level have the same panel count, so the
    # old rule broke the tie with the measured time.
    rec = a["recommended_mesh"]
    tied = [p for p in a["all_evaluated_points"]
            if p["total_panels"] == rec["total_panels"] and p["spacing"] != rec["spacing"]]
    assert tied
    for key in ("n_panels", "spacing", "total_panels", "panels_solved"):
        assert a["recommended_mesh"][key] == b["recommended_mesh"][key]
        assert a["minimal_mesh"][key] == b["minimal_mesh"][key]
    assert a["recommended_settings"] == b["recommended_settings"]
    assert ([p["efficiency_score"] for p in a["all_evaluated_points"]]
            == [p["efficiency_score"] for p in b["all_evaluated_points"]])


def test_gci_triplets_non_constant_ratios_and_order_limit():
    """Synthetic f(n) = 1 - 5/n^2 on default counts gives p = 2 and GCI >= true error."""
    import math
    import ventorum.geometry.mesh_convergence as mc
    from ventorum.core.error_bars import ORDER_UPPER, observed_order
    from ventorum.geometry.mesh_convergence import MeshConvergencePoint, _compute_gci_triplets

    counts = (10, 15, 20, 30, 40, 60, 80)
    pts = [
        MeshConvergencePoint(
            n_panels=n,
            spacing="auto",
            total_panels=n,
            panels_solved=n,
            CL=1.0 - 5.0 / (n * n),
            CDi=1.0 - 5.0 / (n * n),
        )
        for n in counts
    ]
    _compute_gci_triplets({"auto": pts})
    by_n = {p.n_panels: p for p in pts}

    for i in range(len(counts) - 2):
        n1, n2, n3 = counts[i], counts[i + 1], counts[i + 2]
        p1, p2, p3 = by_n[n1], by_n[n2], by_n[n3]
        r21 = n3 / n2
        r32 = n2 / n1
        p_obs = observed_order(p3.CL, p2.CL, p1.CL, r21, r32)
        assert p_obs == pytest.approx(2.0, abs=1e-9)
        assert p3.gci_cl is not None and p3.gci_cdi is not None
        e23 = abs(p3.CL - p2.CL) / abs(p3.CL)
        p_implied = math.log(1.0 + 125.0 * e23 / p3.gci_cl) / math.log(r21)
        assert p_implied == pytest.approx(2.0, abs=1e-9)

    for n in (20, 40, 80):
        pt = by_n[n]
        true_err_pct = (5.0 / (n * n)) / abs(pt.CL) * 100.0
        assert pt.gci_cl is not None and pt.gci_cl >= true_err_pct
        assert pt.gci_cdi is not None and pt.gci_cdi >= true_err_pct

    # A high order (p = 8) must cover both differences.
    pts_high = [
        MeshConvergencePoint(
            n_panels=n,
            spacing="auto",
            total_panels=n,
            panels_solved=n,
            CL=1.0 - (10.0 / n) ** 8,
            CDi=1.0 - (10.0 / n) ** 8,
        )
        for n in (10, 20, 40)
    ]
    notes = []
    _compute_gci_triplets({"auto": pts_high}, notes=notes)
    e23_high = abs(pts_high[2].CL - pts_high[1].CL) / abs(pts_high[2].CL)
    gci_unclipped = 125.0 * e23_high / (2.0**8 - 1.0)
    gci_clipped_min = 125.0 * e23_high / (2.0**ORDER_UPPER - 1.0)
    assert pts_high[2].gci_cl is not None
    assert pts_high[2].gci_cl >= gci_clipped_min
    assert pts_high[2].gci_cl > gci_unclipped
    expected = 300.0 * abs(pts_high[1].CL - pts_high[0].CL) / abs(pts_high[2].CL)
    assert pts_high[2].gci_cl == pytest.approx(expected, rel=1e-12)
    assert pts_high[2].gci_cdi == pytest.approx(expected, rel=1e-12)
    assert any("formal order" in note for note in notes)
    assert "Richardson limit" not in (mc.__doc__ or "")


def test_given_panel_counts_at_or_above_reference_warn_or_raise(planar_rectangular_wing):
    """Given levels >= ref_n_panels emit UserWarning and a note; all >= raises ValueError."""
    cond = vt.FlightCondition(V_inf=40.0, alpha=np.radians(4.0))

    with pytest.warns(UserWarning, match="ref_n_panels"):
        study = run_mesh_convergence_study(
            case=planar_rectangular_wing,
            condition=cond,
            tolerance_pct=1.0,
            panel_counts=(10, 20, 40, 50),
            ref_n_panels=40,
            spacing_schemes=("half-cosine",),
            progress=False,
        )
    assert [p.n_panels for p in study.points] == [10, 20]
    assert hasattr(study, "notes") and len(study.notes) == 1
    assert "40" in study.notes[0] and "50" in study.notes[0]
    assert study.to_dict().get("notes") == study.notes
    assert any("40" in line and "50" in line for line in study.summary(as_markdown=False).splitlines())
    assert any("40" in line and "50" in line for line in study.summary(as_markdown=True).splitlines())

    with pytest.raises(ValueError, match="ref_n_panels"):
        run_mesh_convergence_study(
            case=planar_rectangular_wing,
            condition=cond,
            tolerance_pct=1.0,
            panel_counts=(40, 60),
            ref_n_panels=40,
            spacing_schemes=("half-cosine",),
            progress=False,
        )



