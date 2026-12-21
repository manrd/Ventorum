"""Trust warning and penalty for a strip spike in a viscous lifting-line result.

The lifting-line restart rejects a candidate root with a strip spike. A
converged primary root can still have one. These tests check the warning,
the strip indices, the numerical penalty and its interaction with the
saw-tooth rule.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from test_post_stall_polar import _complete, _lifting_line, _section, _solve
from ventorum.core.trust import (
    _STRIP_SPIKE_PENALTY,
    _evaluate_aerodynamic_trust_batch,
    _evaluate_aerodynamic_trust_case,
    _strip_spike_note,
    evaluate_aerodynamic_trust,
)

# Public module-level names of ventorum.core.trust at parent commit 593a6d64.
_PARENT_TRUST_PUBLIC_NAMES = frozenset({
    # Body constants of the 3D panel solver (public since the slender bodies of the panel solver).
    "PANEL3D_BODY_CARRYOVER_NOTE", "PANEL3D_BODY_MESH_NOTE", "PANEL3D_BODY_NO_WAKE_NOTE", "PANEL3D_BODY_ONLY_MESH_NOTE", "PANEL3D_BODY_PANEL_CAP", "PANEL3D_PENALTY_BODY_RESOLUTION", "PANEL3D_TOTAL_PANEL_CAP", "PANEL3D_TOTAL_PANEL_WARN", "panel3d_body_checks",
    "A_SL", "CONDITION_NUMBER_WARNING", "DEFAULT_LLT_SECTION_POINT", "DIHEDRAL_BREAK_NOTE_DEG",
    "DiscretizedSurface", "ERROR_BAND_HIGH", "ERROR_BAND_LOW", "ERROR_BAND_MODERATE",
    "ERROR_K_LIFTING_LINE", "ERROR_K_PANEL3D", "ERROR_K_VLM", "ERROR_LL_AR_EXP", "ERROR_LL_LOG_C",
    "ERROR_LL_SWEEP_DEG", "ERROR_LL_TAPER", "ERROR_P3D_CHORD", "ERROR_P3D_SPAN", "ERROR_SCORE_ONE",
    "ERROR_VLM_CHORD", "ERROR_VLM_CONTROL_CHORD", "ERROR_VLM_CONTROL_SPAN", "ERROR_VLM_GROUND",
    "ERROR_VLM_SPAN", "FINITE_TIP_CHORD_RATIO", "FLOAT32_RESIDUAL_WARNING", "FOURIER_MIN_TERMS",
    "FOURIER_TERMS_AR", "FlightCondition", "LIFTING_LINE_SOLVERS", "LLT_MESH_SWEEP_DEG",
    "LLT_MESH_SWEEP_NOTE", "LOW_AR_SIDE_EDGE_ALPHA_DEG", "LOW_AR_SIDE_EDGE_AR", "LiftingSurface",
    "MACH_LIMIT_INCOMPRESSIBLE", "MACH_LIMIT_REFUSED", "MACH_SPEED_TOLERANCE", "NEAR_FAR_FLOOR_CN",
    "NEAR_FAR_FLOOR_CY", "NEAR_FAR_RELATIVE", "NEGATIVE_DRAG_TOLERANCE", "NONCONVERGENCE_PENALTY",
    "NONCONVERGENCE_RECOMMENDATION", "NONCONVERGENCE_WARNING", "NOT_CONVERGED_PENALTY",
    "PANEL3D_ADJACENT_CONTROLS_NOTE", "PANEL3D_ASPECT_RATIO_PERCENTILE",
    "PANEL3D_CD_PRESSURE_COARSE_NOTE", "PANEL3D_CD_PRESSURE_MIN_N_CHORD",
    "PANEL3D_CHORD_BIAS_COEFFICIENTS", "PANEL3D_DRAG_ABSOLUTE_FLOOR", "PANEL3D_DRAG_STRONG_REL",
    "PANEL3D_DRAG_WARN_REL", "PANEL3D_FAR_FIELD_FREE_AIR_NOTE", "PANEL3D_FAR_FIELD_GROUND_NOTE",
    "PANEL3D_MAX_ASPECT_RATIO", "PANEL3D_MAX_SKEW", "PANEL3D_MAX_WARP", "PANEL3D_N_CHORD_STRONG",
    "PANEL3D_N_CHORD_WARN", "PANEL3D_OUTER_STRIP_GROUND_NOTE", "PANEL3D_PENALTY_ASPECT_RATIO",
    "PANEL3D_PENALTY_NONCONVEX", "PANEL3D_PENALTY_RESOLUTION_STRONG",
    "PANEL3D_PENALTY_RESOLUTION_WARN", "PANEL3D_PENALTY_SKEW",
    "PANEL3D_PENALTY_STEEP_ROOT_UNSCALED", "PANEL3D_PENALTY_WARP", "PANEL3D_PENALTY_WATERTIGHT",
    "PANEL3D_ROOT_NOSE_OFFSET_RATIO", "PANEL3D_ROOT_SCALE_WARNING", "PANEL3D_SKEW_PERCENTILE",
    "PANEL3D_STEEP_ROOT_CONVERGENCE_NOTE", "PANEL3D_STEEP_ROOT_UNSCALED_WARNING",
    "POST_STALL_BRANCH_PENALTY", "RATING_SCORE_HIGH", "RATING_SCORE_LOW", "RATING_SCORE_MODERATE",
    "REFINEMENT_RESIDUAL_UNRELIABLE", "RHO_SL", "SECTION_FEEDBACK_PENALTY", "Sequence",
    "SpanwiseResult", "TRUST_RATING_ORDER", "TYPE_CHECKING", "TabulatedAirfoil", "TrustScore",
    "WINGLET_KINK_NOTE_DEG", "annotations", "body_rate_note", "cap_nonconvergence_trust",
    "cap_refinement_trust", "check_mach_scope", "control_chord_note", "dataclasses", "error_band",
    "error_score", "evaluate_aerodynamic_trust", "finite_tip_note", "float32_residual_warnings",
    "fourier_convergence_notes", "functools", "isa_speed_of_sound", "lattice_convergence_notes",
    "lattice_error_inputs", "lattice_fold_angles", "lattice_max_quarter_chord_sweep_deg",
    "lattice_spanwise_stats", "lattice_tip_chord_ratio", "lifting_line_error",
    "mach_speed_mismatch", "math", "mean_line_lattice", "mean_line_strip_jump", "morino_kutta_note",
    "near_far_lateral_warnings", "np", "panel3d_convergence_notes", "panel3d_error_terms",
    "panel3d_mesh_checks", "panel3d_root_nose_offset", "panel3d_swept_nose_notes",
    "polar_coverage_note", "polar_gap_note", "polar_limits", "polar_stats", "predicted_error",
    "spanwise_stats_batch", "stepped_trust_minimum", "stepped_trust_note",
    "surface_dihedral_break_deg", "surface_has_adjacent_deflected_controls",
    "surface_max_quarter_chord_sweep_deg", "surface_tip_chord_ratio", "tip_edge_suction_note",
    "trailing_edge_clearance", "uncertainty_bands", "vlm_error_terms",
})


def test_strip_spike_strips_returns_the_centres_of_the_restart_rule():
    """The helper names the centre strip of each spike without a restart."""
    from ventorum.viscous.alpha_correction import _has_strip_spike, _strip_spike_strips

    lattice = SimpleNamespace(width=np.ones(5), chord=np.ones(5), strip_surface=np.zeros(5, int),
                              control_edge_step=None)
    scale = np.full(5, 0.3)
    flat = np.zeros(5, bool)
    zero = np.zeros(5)
    peak = np.array([0., 0., 0.4, 0., 0.])
    np.testing.assert_array_equal(_strip_spike_strips(peak, flat, scale, lattice), [2])
    mask = np.array([False, False, True, False, False])
    np.testing.assert_array_equal(_strip_spike_strips(zero, mask, scale, lattice), [2])
    smooth = np.array([0., 0.1, 0.2, 0.3, 0.4])
    np.testing.assert_array_equal(_strip_spike_strips(smooth, flat, scale, lattice), [])
    assert _has_strip_spike(peak, flat, scale, lattice) == bool(
        _strip_spike_strips(peak, flat, scale, lattice).size)


def test_strip_spike_result_mask_resolves_restart_boundary_ties():
    """The primary spike test resolves a post-stall flag at an interior lift extremum."""
    from ventorum.viscous.alpha_correction import _strip_spike_result_indices

    shift = 4 * np.finfo(float).eps
    table = (np.array([-0.5, 0.0, 0.5]), np.array([0.0, 1.0, 0.0]))
    tables = [None, None, table, None, None]
    angles = np.zeros(5)
    angles[2] = shift
    post_stall = np.zeros(5, bool)
    angle_scale = np.array([np.inf, np.inf, 0.3, np.inf, np.inf])
    lattice = SimpleNamespace(width=np.ones(5), chord=np.ones(5), strip_surface=np.zeros(5, int),
                              control_edge_step=None)

    def full(values, dtype=float):
        return np.asarray(values, dtype=dtype).copy()

    assert _strip_spike_result_indices(
        angles, post_stall, tables, angle_scale, lattice, full) == [2]


def test_strip_spike_penalty_names_strips_and_adds_to_saw_tooth():
    """One call adds the independent numerical penalties once each."""
    kwargs = dict(AR=100.0, CL=0.2, CDi=0.002, solver_type="linear")
    base = evaluate_aerodynamic_trust(**kwargs)
    assert base.score > 0.6
    assert base.factors["numerical"] == 0.0
    spiked = _evaluate_aerodynamic_trust_case(**kwargs, strip_spike_strips=[5, 7])
    assert _STRIP_SPIKE_PENALTY == 0.40
    assert spiked.factors["numerical"] == _STRIP_SPIKE_PENALTY
    assert spiked.score == pytest.approx(1.0 - _STRIP_SPIKE_PENALTY, abs=1e-12)
    note = _strip_spike_note([5, 7])
    assert "strips 5, 7" in note
    assert sum(w == note for w in spiked.warnings) == 1
    # The saw-tooth rule and the strip-spike rule are independent indicators.
    both = _evaluate_aerodynamic_trust_case(
        **kwargs,
        spanwise_stats={"max_local_cl": 0.2, "max_alpha_eff_deg": 0.2, "sign_change_run": 3},
        strip_spike_strips=[5, 7],
    )
    assert both.factors["numerical"] == 2.0 * _STRIP_SPIKE_PENALTY
    assert both.factors["numerical"] == 0.80
    assert sum("Spanwise circulation oscillates" in w for w in both.warnings) == 1
    assert sum(w == note for w in both.warnings) == 1
    assert both.score == pytest.approx(1.0 - 2.0 * _STRIP_SPIKE_PENALTY, abs=1e-12)


def test_strip_spike_trust_batch_matches_scalar():
    """The batch path uses the same strip-spike rule and message."""
    case = dict(AR=100.0, CL=0.2, CDi=0.002, solver_type="linear", strip_spike_strips=[5, 7])
    assert _evaluate_aerodynamic_trust_batch([case])[0].to_dict() == _evaluate_aerodynamic_trust_case(
        **case).to_dict()


def test_spiked_primary_lifting_line_root_gets_warning_and_penalty():
    """A converged primary root with sharp strip-angle turns reports them once."""
    from ventorum.viscous.alpha_correction import _polar_lift_table, _strip_spike_strips

    result, = _lifting_line("weissinger", [26], n=20, max_iter=150)
    assert result.converged and not result.details.get("recovery_runs")
    assert result.details["post_stall"]
    data = result.details
    lattice = data["lattice"]
    tables = [_polar_lift_table(p, bool(c))
              for p, c in zip(lattice.airfoils, data["strip_circulation_lift"])]
    scale = np.array([np.ptp(t[1]) if t is not None else np.inf for t in tables]) / data["lift_slope_section"]
    strips = _strip_spike_strips(data["alpha_eff"], data["post_stall_strips"], scale, lattice)
    assert strips.tolist() == [7, 32]
    assert result.details["strip_spike"] is True
    assert result.details["strip_spike_strips"] == [7, 32]
    trust = result.totals.trust
    assert trust.factors["numerical"] == _STRIP_SPIKE_PENALTY
    assert not any("Spanwise circulation oscillates" in w for w in trust.warnings)
    warnings = [w for w in trust.warnings if "Strip spike" in w]
    assert warnings == [_strip_spike_note([7, 32])]
    assert "strips 7, 32" in warnings[0]
    assert sum(note == warnings[0] for note in result.details["notes"]) == 1
    totals_dict = result.totals.to_dict()
    assert totals_dict["trust"]["factors"]["numerical"] == _STRIP_SPIKE_PENALTY
    assert warnings[0] in totals_dict["trust"]["warnings"]
    if result.details["non_unique"]:
        assert result.details["branches"][0] is result


def test_lifting_line_saw_tooth_and_strip_spike_penalties_add():
    """A root with both defects gets both independent numerical penalties."""
    result, = _lifting_line("weissinger", [22], n=10, max_iter=50)
    assert result.converged and not result.details.get("recovery_runs")
    assert result.details["strip_spike"] is True
    trust = result.totals.trust
    assert trust.factors["numerical"] == pytest.approx(2.0 * _STRIP_SPIKE_PENALTY)
    assert trust.factors["numerical"] == pytest.approx(0.80)
    assert sum("Spanwise circulation oscillates" in w for w in trust.warnings) == 1
    assert sum("Strip spike" in w for w in trust.warnings) == 1


def test_clean_post_stall_lifting_line_root_is_unchanged_bit_for_bit(monkeypatch):
    """A non-spiking post-stall result keeps the trust values of the old path."""
    import ventorum.viscous.alpha_correction as coupling

    result, = _lifting_line("quarter_chord", [26], n=10, max_iter=50)
    assert result.converged and result.details["post_stall"]
    assert not result.details.get("recovery_runs")
    assert result.details["strip_spike"] is False
    assert result.details["strip_spike_strips"] == []
    assert result.totals.trust.factors["numerical"] == 0.0
    assert not any("Strip spike" in w for w in result.totals.trust.warnings)
    with monkeypatch.context() as patch:
        patch.setattr(coupling, "_strip_spike_strips", lambda *args: np.empty(0, dtype=int))
        baseline, = _lifting_line("quarter_chord", [26], n=10, max_iter=50)
    assert baseline.converged
    assert result.totals.trust.score == baseline.totals.trust.score
    assert result.totals.trust.factors == baseline.totals.trust.factors
    assert result.totals.trust.warnings == baseline.totals.trust.warnings
    assert result.totals.to_dict() == baseline.totals.to_dict()
    assert result.totals.trust.to_dict() == baseline.totals.trust.to_dict()
    assert result.residual_history == baseline.residual_history
    for name in ("gamma", "alpha_eff", "delta"):
        np.testing.assert_array_equal(result.details[name], baseline.details[name])


def _forced_spike(monkeypatch):
    """Report a strip spike at strip 3 for every root that the rule checks."""
    import ventorum.viscous.alpha_correction as coupling

    calls = []

    def spike(*args):
        calls.append(1)
        return [3]

    monkeypatch.setattr(coupling, "_strip_spike_result_indices", spike)
    return calls


def test_strip_spike_rule_skips_alternative_branches(monkeypatch):
    """Only the primary post-stall root gets the strip-spike warning and penalty."""
    calls = _forced_spike(monkeypatch)
    result, = _lifting_line("quarter_chord", [20], n=10)
    assert result.converged and result.details["post_stall"]
    assert result.details["non_unique"]
    branches = result.details["branches"]
    assert branches[0] is result and len(branches) >= 2
    assert len(calls) == 1
    assert result.details["strip_spike"] is True
    assert result.details["strip_spike_strips"] == [3]
    assert any("Strip spike at strip 3" in w for w in result.totals.trust.warnings)
    for branch in branches[1:]:
        assert branch.converged and branch.details["post_stall"]
        assert branch.details["strip_spike"] is False
        assert branch.details["strip_spike_strips"] == []
        trust = branch.totals.trust
        assert not any("Strip spike" in w for w in trust.warnings)
        assert not any("Strip spike" in note for note in branch.details["notes"])
        assert trust.factors["post_stall_branch"] > 0


def test_strip_spike_rule_skips_attached_flow(monkeypatch):
    """A converged attached-flow root gets no strip-spike check."""
    calls = _forced_spike(monkeypatch)
    result, = _lifting_line("quarter_chord", [2], n=10)
    assert result.converged and not result.details["post_stall"]
    assert calls == []
    assert result.details["strip_spike"] is False
    assert result.details["strip_spike_strips"] == []
    assert result.totals.trust.factors["numerical"] == 0.0
    assert not any("Strip spike" in w for w in result.totals.trust.warnings)


def test_non_converged_lifting_line_spike_gets_no_strip_spike_trust():
    """The strip-spike trust rule applies to converged lifting-line results only."""
    from ventorum.viscous.alpha_correction import _polar_lift_table, _strip_spike_strips

    with pytest.warns(RuntimeWarning, match="did not converge"):
        result, = _lifting_line("weissinger", [26], n=10, max_iter=12)
    assert not result.converged
    data = result.details
    assert data.get("recovery_runs")
    lattice = data["lattice"]
    tables = [_polar_lift_table(p, bool(c))
              for p, c in zip(lattice.airfoils, data["strip_circulation_lift"])]
    scale = np.array([np.ptp(t[1]) if t is not None else np.inf for t in tables]) / data["lift_slope_section"]
    strips = _strip_spike_strips(data["alpha_eff"], data["post_stall_strips"], scale, lattice)
    assert strips.tolist() == [8, 11]
    assert data["strip_spike"] is False
    assert data["strip_spike_strips"] == []
    trust = result.totals.trust
    assert trust.factors["numerical"] == pytest.approx(0.95)
    assert not any("Strip spike" in w for w in trust.warnings)
    assert not any("Strip spike" in note for note in data["notes"])


def test_vlm_post_stall_result_keeps_its_trust_without_the_strip_spike_rule():
    """The strip-spike warning and details keys belong to the lifting line only."""
    result = _solve(_complete(_section()), "vlm", 26.)
    assert result.converged
    assert "strip_spike" not in result.details
    assert "strip_spike_strips" not in result.details
    assert not any("Strip spike" in w for w in result.totals.trust.warnings)


@pytest.mark.parametrize("solver", ["vlm", "viscous_vlm", "panel3d", "viscous_panel3d",
                                     "linear", "llt", "viscous_llt"])
def test_trust_without_the_strip_spike_condition_adds_no_penalty(solver):
    """The default trust call has no strip-spike penalty for any solver."""
    trust = evaluate_aerodynamic_trust(
        AR=8.0, CL=0.4, CDi=0.007, solver_type=solver, n_chord=8, n_span=12, n_panels=12,
    )
    assert trust.factors["numerical"] == 0.0
    assert not any("Strip spike" in w for w in trust.warnings)


def test_public_trust_signature_matches_parent():
    """The public trust entry keeps the parent signature without a strip-spike parameter."""
    import inspect

    from ventorum.core import trust

    signature = inspect.signature(trust.evaluate_aerodynamic_trust)
    assert tuple(signature.parameters) == (
        "AR", "surfaces", "condition", "spanwise_list", "CL", "CDi", "CD_total",
        "converged", "n_panels", "max_sweep_rad", "solver_type", "h_over_c",
        "n_chord", "notes", "max_chord_over_c", "spanwise_stats", "polar",
        "CY", "CY_farfield", "Cn_stability", "Cn_trefftz", "mesh_stats",
        "CD_nearfield", "post_stall_branch", "te_clearance", "mean_line_jump",
        "taper", "n_span", "controls", "condition_number", "float32_residuals",
        "CDp", "Cl", "Cm", "Cn", "kutta", "kutta_residual", "reverse_flow_strips",
        "local_speed_max", "section_feedback_margin",
    )
    assert "strip_spike_strips" not in signature.parameters
    kinds = [parameter.kind for parameter in signature.parameters.values()]
    assert kinds[:10] == [inspect.Parameter.POSITIONAL_OR_KEYWORD] * 10
    assert kinds[10:] == [inspect.Parameter.KEYWORD_ONLY] * (len(kinds) - 10)
    with pytest.raises(TypeError):
        trust.evaluate_aerodynamic_trust(AR=8.0, strip_spike_strips=[1])


def test_trust_module_adds_no_public_names():
    """The strip-spike constants and helper stay private in ventorum.core.trust."""
    from ventorum.core import trust
    from ventorum.viscous import alpha_correction

    public = {name for name in vars(trust) if not name.startswith("_")}
    assert public == _PARENT_TRUST_PUBLIC_NAMES
    assert not public.intersection({"SAW_TOOTH_PENALTY", "STRIP_SPIKE_PENALTY", "strip_spike_note"})
    assert hasattr(trust, "_SAW_TOOTH_PENALTY")
    assert hasattr(trust, "_STRIP_SPIKE_PENALTY")
    assert hasattr(trust, "_strip_spike_note")
    assert not hasattr(alpha_correction, "strip_spike_note")
