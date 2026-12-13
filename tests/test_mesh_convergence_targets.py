"""Check the reference, chordwise scope and optional lateral targets."""

from types import SimpleNamespace

import numpy as np
import pytest

import ventorum as vt
from ventorum.geometry import mesh_convergence as mc


@pytest.fixture
def wing():
    return vt.LiftingSurface(
        name="Wing", semi_span=3.0, dihedral=np.radians(8.0),
        sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 0.7)],
    )


@pytest.fixture
def levels(monkeypatch):
    """Set the totals directly. Keep the public study and its selection logic."""
    calls = []
    values = {}

    def solve(aircraft, condition, settings):
        n = settings.n_panels
        alpha = round(condition.alpha_deg, 8)
        calls.append((n, alpha, condition.beta_deg))
        result = vt.SolverResult(condition=condition)
        result.totals.CL = 0.5
        result.totals.CDi = 0.01
        for name, value in values.get((n, alpha), {}).items():
            setattr(result.totals, name, value)
        return result

    monkeypatch.setattr(vt, "analyze", solve)
    monkeypatch.setattr(mc, "_condition_number", lambda *args: 1.0)
    monkeypatch.setattr(mc, "_mesh_stats", lambda res, ac, st, sym: (st.n_panels, 0.1, 2 * st.n_panels))
    return values, calls


@pytest.mark.parametrize("jump", [-0.002, 0.002])
def test_reference_breaks_finest_trend(wing, levels, jump):
    """Detect a reversal and an overshoot. Ignore the coarsest level and input order."""
    values, _ = levels
    for n in (10, 16, 24, 40):
        values[n, 5.0] = {"CDi": 0.01 - 0.1 / n**2}
    values[6, 5.0] = {"CDi": 0.03}
    values[40, 5.0]["CDi"] += jump
    study = vt.run_mesh_convergence_study(
        wing, panel_counts=(24, 6, 10, 16), ref_n_panels=40, spacing_schemes="auto",
    )
    assert not study.converged
    assert "reference" in study.diagnosis.lower() and "outlier" in study.diagnosis.lower()
    assert "CDi" in study.diagnosis and "40" in study.diagnosis
    assert "Refine with" not in study.diagnosis
    assert study.to_dict()["diagnosis"] == study.diagnosis
    assert study.to_dict()["recommended_mesh"] is None
    assert study.diagnosis in study.summary() and study.diagnosis in study.summary(True)
    assert study.reference_point.CDi == values[40, 5.0]["CDi"]


@pytest.mark.parametrize("case", ["consistent", "oscillating", "other spacing", "other target", "repeated"])
def test_reference_needs_a_comparable_trend(wing, levels, case):
    values, _ = levels
    for n in (10, 16, 24, 40):
        values[n, 5.0] = {"CL": 0.5 - 1 / n, "CDi": 0.01 - 0.1 / n**2}
    if case != "consistent":
        values[40, 5.0]["CDi"] = 0.02
    if case == "oscillating":
        values[16, 5.0]["CDi"] = 0.011
    if case == "repeated":
        wing.n_panels = 16
    study = vt.run_mesh_convergence_study(
        wing, panel_counts=(10, 16, 24), ref_n_panels=40, tolerance_pct=0.001,
        spacing_schemes="uniform", ref_spacing="cosine" if case == "other spacing" else "uniform",
        target_metric="CL" if case == "other target" else "both",
    )
    assert not study.converged
    assert "outlier" not in study.diagnosis.lower()


def test_reference_jump_at_a_sweep_angle(wing, levels):
    values, _ = levels
    values[40, 8.0] = {"CDi": 0.015}
    study = vt.run_mesh_convergence_study(
        wing, panel_counts=(8, 12, 20), ref_n_panels=40, spacing_schemes="auto",
        alpha_sweep_deg=(5.0, 8.0),
    )
    assert not study.converged
    assert "outlier" in study.diagnosis and "8 deg" in study.diagnosis


@pytest.mark.parametrize("solver,n_chord,used,guide", [
    ("vlm", None, 4, None), ("vlm", 2, 2, 4), ("linear", 2, 1, None),
    ("vlm", 4, 4, 16), ("panel3d", 4, 4, 28),
])
def test_spanwise_scope_and_chord_guidance(wing, solver, n_chord, used, guide):
    if guide == 16:
        wing.controls = [vt.ControlSurface("flap", 0.0, 0.5, 0.7, 0.0)]
    if solver == "panel3d":
        from ventorum.airfoil import airfoil

        for section in wing.sections:
            section.shape = airfoil("0012")
    case = vt.Ventorum(
        geometry=wing, alpha_deg=4.0, settings=vt.SolverSettings(solver_type=solver, n_chord=n_chord),
    )
    study = vt.run_mesh_convergence_study(case, panel_counts=(4, 6), ref_n_panels=8, spacing_schemes="auto")
    scope = f"spanwise study only, n_chord = {used}"
    assert scope in study.summary() and scope in study.summary(True)
    assert scope in study.to_dict()["scope"]
    chord_notes = [note for note in study.notes if "n_chord" in note]
    if guide is None:
        assert not chord_notes
    else:
        assert any("below" in note and str(guide) in note for note in chord_notes)
    assert study.recommended_settings.n_chord == case.settings.n_chord == n_chord


@pytest.mark.parametrize("metric", ["CY", "Cl", "Cn", "CY_beta", "Cl_beta", "Cn_beta"])
def test_lateral_targets_match_solver(wing, metric):
    cond = vt.FlightCondition(alpha=np.radians(4.0), beta=np.radians(3.0))
    study = vt.run_mesh_convergence_study(
        wing, cond, panel_counts=(6, 10), ref_n_panels=16, spacing_schemes="auto", target_metric=metric,
    )
    for pt in [study.reference_point, *study.points]:
        if metric.endswith("_beta"):
            settings = vt.SolverSettings(n_panels=pt.n_panels, spacing=pt.spacing, proportional_panels=True)
            static = vt.static_derivatives(wing, cond, settings)
            assert static.base.details["lattice"].n_panels == pt.panels_solved
            expected = static.derivatives[metric]
        else:
            expected = getattr(pt.result.totals, metric)
        assert pt.lateral_value == pytest.approx(expected, rel=1e-12, abs=1e-14)
        ref = study.reference_point.lateral_value
        error = 100 * abs(expected - ref) / max(abs(ref), 1e-4)
        assert pt.error_lateral_pct == pytest.approx(error, rel=1e-10, abs=1e-9)
        assert pt.to_dict()["lateral_value"] == pt.lateral_value
        assert pt.to_dict()["error_lateral_pct"] == pt.error_lateral_pct
    assert f"{metric} Err%" in study.summary() and f"{metric} Err%" in study.summary(True)
    assert study.profiling["total_solves"] == (9 if metric.endswith("_beta") else 3)


def test_roll_drift_changes_only_the_requested_study(wing, levels, monkeypatch):
    values, calls = levels
    for n, cl in [(8, 0.02), (12, 0.01009), (16, 0.01007), (20, 0.01001), (32, 0.01)]:
        values[n, 5.0] = {"Cl": cl}
    options = dict(panel_counts=(8, 12, 16, 20), ref_n_panels=32, spacing_schemes="auto", tolerance_pct=1.0)
    default = vt.run_mesh_convergence_study(wing, **options)
    assert default.target_metric == "both" and default.minimal_mesh.n_panels == 8
    assert len(calls) == 5
    assert "lateral_value" not in default.points[0].to_dict()
    for step in (1, -1):
        ticks = iter(np.cumsum(range(100, 0, -1) if step < 0 else range(100)))
        monkeypatch.setattr(mc, "time", SimpleNamespace(perf_counter=lambda clock=ticks: next(clock)))
        study = vt.run_mesh_convergence_study(wing, target_metric="Cl", **options)
        assert study.converged and not study.points[0].is_accurate
        assert study.minimal_mesh.n_panels == 12
        assert study.recommended_mesh.n_panels == 16
        assert mc.smallest_reached_error_pct(study.points, "Cl", False) == pytest.approx(0.1)


def test_supplied_reference_keeps_sweep_errors(wing, levels):
    """A supplied primary result saves one solve and keeps both sweep errors."""
    values, calls = levels
    values[8, 8.0] = {"CL": 0.51}
    values[12, 8.0] = {"CDi": 0.0101}
    options = dict(alpha_sweep_deg=(2.0, 8.0), spacing_schemes="auto", panel_counts=(8, 12), ref_n_panels=24)
    direct = vt.run_mesh_convergence_study(wing, **options)
    calls.clear()
    supplied = vt.run_mesh_convergence_study(wing, reference_result=direct.reference_result, **options)
    for actual, expected in zip(supplied.points, direct.points):
        assert actual.max_sweep_error_pct == expected.max_sweep_error_pct > 0
        assert actual.mean_sweep_error_pct == expected.mean_sweep_error_pct > 0
        assert not actual.is_accurate
    assert [angle for n, angle, _ in calls if n == 24] == [2.0, 8.0]
    assert supplied.profiling["total_solves"] == len(calls) == 8
    assert direct.profiling["total_solves"] == len(calls) + 1


def test_default_counts_must_be_below_reference(wing, levels):
    with pytest.raises(ValueError, match="ref_n_panels=10"):
        vt.run_mesh_convergence_study(wing, ref_n_panels=10)
    assert not levels[1]


@pytest.mark.parametrize("target, count", [("CL", 8), ("CDi", 12)])
def test_unsafe_fallback_uses_target_and_warns(wing, levels, monkeypatch, target, count):
    """A level can meet the requested tolerance and fail the safety checks."""
    values, _ = levels
    values[8, 5.0] = {"CL": 0.5001, "CDi": 0.012}
    values[12, 5.0] = {"CL": 0.51, "CDi": 0.01001}
    monkeypatch.setattr(mc, "_condition_number", lambda *args: np.nan)
    study = vt.run_mesh_convergence_study(
        wing, target_metric=target, spacing_schemes="auto", panel_counts=(8, 12), ref_n_panels=24,
    )
    assert study.converged
    assert study.minimal_mesh.n_panels == study.recommended_mesh.n_panels == count
    assert study.recommended_mesh.is_accurate and not study.recommended_mesh.is_safe
    for text in (study.summary(), study.summary(True), study.generalization.explanation):
        assert "without numerical ill-conditioning" not in text
        assert "safety checks" in text


def test_lateral_sweep_uses_only_the_selected_coefficient(wing, levels):
    values, _ = levels
    values[8, 8.0] = {"Cn": 0.02}
    values[12, 8.0] = {"CL": 0.8}
    study = vt.run_mesh_convergence_study(
        wing, target_metric="Cn", alpha_sweep_deg=(5.0, 8.0), spacing_schemes="auto",
        panel_counts=(8, 12), ref_n_panels=24, reference_result=vt.SolverResult(),
    )
    coarse, fine = study.points
    assert coarse.max_sweep_error_pct == pytest.approx(100 * 0.02 / 1e-4)
    assert not coarse.is_accurate
    assert fine.is_accurate and fine.max_sweep_error_pct == 0.0
    assert study.recommended_mesh is fine


def test_lateral_outlier_and_sweep_reuse(wing, levels):
    values, calls = levels
    for n in (8, 12, 16, 32):
        values[n, 5.0] = {"CY": 0.01 + 0.01 / n}
    values[32, 5.0]["CY"] = 0.03
    options = dict(panel_counts=(8, 12, 16), ref_n_panels=32, spacing_schemes="auto")
    study = vt.run_mesh_convergence_study(wing, target_metric="CY", **options)
    assert not study.converged and "CY" in study.diagnosis and "outlier" in study.diagnosis
    calls.clear()
    study = vt.run_mesh_convergence_study(
        wing, target_metric="CY_beta", alpha_sweep_deg=(5.0, 8.0), **options,
    )
    assert study.converged
    assert len(calls) == len(set(calls)) == study.profiling["total_solves"] == 4 * 2 * 3


def test_fourier_has_no_sideslip_model(wing):
    wing.dihedral = 0.0
    wing.sections[1].chord = wing.sections[0].chord
    options = dict(panel_counts=(8,), ref_n_panels=16, spacing_schemes="auto", solver_type="fourier")
    study = vt.run_mesh_convergence_study(wing, **options)
    assert "n_chord = not applicable" in study.scope
    with pytest.raises(ValueError, match="sideslip"):
        vt.run_mesh_convergence_study(wing, target_metric="Cl_beta", **options)


def test_ground_gap_and_variable_chord_counts(wing):
    wing.dihedral = 0.0
    cond = vt.FlightCondition(h=0.2, alpha=np.radians(2.0))
    case = vt.Ventorum(geometry=wing, settings=vt.SolverSettings(n_chord=4))
    options = dict(panel_counts=(8,), ref_n_panels=12, spacing_schemes="auto")
    study = vt.run_mesh_convergence_study(case, cond, **options)
    assert any("n_chord = 4 is below" in note for note in study.notes)
    auto = vt.run_mesh_convergence_study(wing, cond, alpha_sweep_deg=(2.0, 6.0), **options)
    assert any("chordwise count varies" in note for note in auto.notes)
    assert str(auto.reference_result.details["lattice"].n_chord) in auto.scope


def test_reference_check_excludes_repeated_proportional_counts(wing, levels):
    values, _ = levels
    values[24, 5.0] = {"CL": 0.7}
    # With proportional allocation, the first two meshes both use the minimum of eight.
    study = vt.run_mesh_convergence_study(
        wing, panel_counts=(4, 6, 12), ref_n_panels=24, spacing_schemes="auto",
    )
    assert not study.converged and "outlier" not in study.diagnosis


def test_reference_check_requires_a_fixed_chordwise_count(wing, monkeypatch):
    """A change of the automatic count can cause a jump."""
    real = vt.analyze

    def solve(aircraft, condition, settings):
        fixed = settings.clone()
        fixed.n_chord = 2 if fixed.n_panels == 24 else 4
        result = real(aircraft, condition, fixed)
        result.totals.CL = 0.7 if fixed.n_panels == 24 else 0.5
        return result

    monkeypatch.setattr(vt, "analyze", solve)
    study = vt.run_mesh_convergence_study(
        wing, panel_counts=(8, 12, 16), ref_n_panels=24, spacing_schemes="auto", target_metric="CL",
    )
    assert not study.converged and "outlier" not in study.diagnosis
    assert "n_chord = 2, 4" in study.scope


def test_lateral_fallback_and_progress(wing, levels, monkeypatch, capsys):
    values, _ = levels
    values[8, 5.0] = {"CY": 0.01}
    values[16, 5.0] = {"CL": 0.8}
    monkeypatch.setattr(mc, "_condition_number", lambda *args: np.nan)
    study = vt.run_mesh_convergence_study(
        wing, panel_counts=(8, 16), ref_n_panels=24, spacing_schemes="auto", target_metric="CY", progress=True,
    )
    assert "CY err" in capsys.readouterr().out
    assert study.recommended_mesh.n_panels == 16
    assert "CY" in study.generalization.explanation


def test_close_finest_counts_give_no_outlier_call(wing, levels):
    """Finest levels closer than the refinement-ratio guard give no outlier diagnosis."""
    values, _ = levels
    for n in (8, 20, 22, 24, 40):
        values[n, 5.0] = {"CDi": 0.01 - 0.1 / n**2}
    values[40, 5.0]["CDi"] += 0.002
    study = vt.run_mesh_convergence_study(
        wing, panel_counts=(8, 20, 22, 24), ref_n_panels=40, spacing_schemes="auto",
    )
    assert not study.converged
    assert "outlier" not in study.diagnosis.lower()


def test_lateral_target_near_zero_is_flagged(wing, levels):
    """A lateral coefficient that is zero in symmetric flow gives a note, not a silent convergence."""
    with pytest.warns(UserWarning, match="sideslip derivative"):
        study = vt.run_mesh_convergence_study(
            wing, panel_counts=(8, 12), ref_n_panels=16, spacing_schemes="auto", target_metric="Cl",
        )
    assert any("sideslip derivative" in note for note in study.notes)


@pytest.mark.parametrize("metric", ["cl", "Cy", "CL_beta", "lift"])
def test_unknown_target_is_refused(wing, metric):
    with pytest.raises(ValueError, match="target_metric"):
        vt.run_mesh_convergence_study(wing, panel_counts=(8,), ref_n_panels=12, target_metric=metric)
