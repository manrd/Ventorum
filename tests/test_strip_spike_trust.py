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
    STRIP_SPIKE_PENALTY,
    _evaluate_aerodynamic_trust_batch,
    evaluate_aerodynamic_trust,
    strip_spike_note,
)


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
    spiked = evaluate_aerodynamic_trust(**kwargs, strip_spike_strips=[5, 7])
    assert STRIP_SPIKE_PENALTY == 0.40
    assert spiked.factors["numerical"] == STRIP_SPIKE_PENALTY
    assert spiked.score == pytest.approx(1.0 - STRIP_SPIKE_PENALTY, abs=1e-12)
    note = strip_spike_note([5, 7])
    assert "strips 5, 7" in note
    assert sum(w == note for w in spiked.warnings) == 1
    # The saw-tooth rule and the strip-spike rule are independent indicators.
    both = evaluate_aerodynamic_trust(
        **kwargs,
        spanwise_stats={"max_local_cl": 0.2, "max_alpha_eff_deg": 0.2, "sign_change_run": 3},
        strip_spike_strips=[5, 7],
    )
    assert both.factors["numerical"] == 2.0 * STRIP_SPIKE_PENALTY
    assert both.factors["numerical"] == 0.80
    assert sum("Spanwise circulation oscillates" in w for w in both.warnings) == 1
    assert sum(w == note for w in both.warnings) == 1
    assert both.score == pytest.approx(1.0 - 2.0 * STRIP_SPIKE_PENALTY, abs=1e-12)


def test_strip_spike_trust_batch_matches_scalar():
    """The batch path uses the same strip-spike rule and message."""
    case = dict(AR=100.0, CL=0.2, CDi=0.002, solver_type="linear", strip_spike_strips=[5, 7])
    assert _evaluate_aerodynamic_trust_batch([case])[0].to_dict() == evaluate_aerodynamic_trust(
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
    assert trust.factors["numerical"] == STRIP_SPIKE_PENALTY
    assert not any("Spanwise circulation oscillates" in w for w in trust.warnings)
    warnings = [w for w in trust.warnings if "Strip spike" in w]
    assert warnings == [strip_spike_note([7, 32])]
    assert "strips 7, 32" in warnings[0]
    assert sum(note == warnings[0] for note in result.details["notes"]) == 1
    totals_dict = result.totals.to_dict()
    assert totals_dict["trust"]["factors"]["numerical"] == STRIP_SPIKE_PENALTY
    assert warnings[0] in totals_dict["trust"]["warnings"]
    if result.details["non_unique"]:
        assert result.details["branches"][0] is result


def test_lifting_line_saw_tooth_and_strip_spike_penalties_add():
    """A root with both defects gets both independent numerical penalties."""
    result, = _lifting_line("weissinger", [22], n=10, max_iter=50)
    assert result.converged and not result.details.get("recovery_runs")
    assert result.details["strip_spike"] is True
    trust = result.totals.trust
    assert trust.factors["numerical"] == pytest.approx(2.0 * STRIP_SPIKE_PENALTY)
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
