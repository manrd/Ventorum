"""Check the stall messages and penalties of the steady viscous coupling."""

import numpy as np
import pytest

from ventorum.core.datatypes import (
    FlightCondition, LiftingSurface, LinearAirfoil, SolverSettings, TabulatedAirfoil, WingSection,
)
from ventorum.core.trust import evaluate_aerodynamic_trust
from ventorum.viscous.alpha_correction import solve_viscous


@pytest.mark.parametrize(("model", "base"), [("vlm", "vlm"), ("llt", "linear"), ("panel3d", "panel3d")])
def test_stall_messages_keep_all_base_penalties(model, base):
    polar = dict(all_with_stall=True, stall_ratio=1.08, n_past_stall=2, n_strips=8,
                 peak_cl=1.08, cl_max_at_peak=1.0, n_out_of_table=0)
    inputs = dict(AR=6.0, n_chord=8, polar=polar, CL=0.8, CDi=0.04, post_stall_branch=True)
    original = evaluate_aerodynamic_trust(solver_type=base, **inputs)
    viscous = evaluate_aerodynamic_trust(solver_type=f"viscous_{model}", **inputs)
    assert original.factors == viscous.factors
    assert original.score == viscous.score
    assert original.rating == viscous.rating
    assert any("linear part" in text for text in original.warnings)
    assert any("viscous coupling" in text for text in viscous.warnings)
    assert not any("solver='nonlinear'" in text for text in viscous.recommendations)


def _wing():
    return LiftingSurface(
        semi_span=4.0, spacing="uniform",
        sections=[WingSection(y, 1.0, shape="0012") for y in (0, 1)],
    )


@pytest.mark.parametrize("model", ["vlm", "llt", "panel3d"])
def test_past_polar_stall_reports_the_coupling_on_each_stalled_branch(model):
    angles = np.radians(np.arange(-20.0, 41.0))
    cl = np.where(angles <= np.radians(12), 6.3 * angles, 0.5)
    polar = TabulatedAirfoil(alpha=angles, Cl_data=cl, Cd_data=np.full_like(cl, 0.01))
    settings = SolverSettings(n_panels=2 if model == "panel3d" else 4, min_panels=1, n_chord=10, spacing="uniform",
                              panel_backend="numpy", panel_cache=False)
    condition = FlightCondition(V_inf=30.0, alpha=np.radians(16 if model == "panel3d" else 20))
    result = solve_viscous(_wing(), condition, settings, polar, model=model)
    assert result.converged and result.details["post_stall"]
    for branch in result.details.get("branches", [result]):
        trust = branch.totals.trust
        if branch.details["post_stall"]:
            assert trust.factors["stall_proximity"] == pytest.approx(0.50)
            assert any("viscous coupling" in w and "past the stall" in w for w in trust.warnings)
        assert not any("linear part" in w for w in trust.warnings)
        assert not any("solver='nonlinear'" in r for r in trust.recommendations)
        if result.details["non_unique"]:
            assert trust.factors["post_stall_branch"] == 0.35


def test_severe_stall_risk_without_a_polar_maximum_keeps_the_base_penalty():
    settings = SolverSettings(n_panels=5, n_chord=4)
    condition = FlightCondition(V_inf=30.0, alpha=np.radians(24))
    result = solve_viscous(_wing(), condition, settings, LinearAirfoil())
    trust = result.totals.trust
    base = evaluate_aerodynamic_trust(AR=8, condition=condition, spanwise_list=result.spanwise, solver_type="vlm")
    assert base.factors["stall_proximity"] >= 0.5
    assert trust.factors["stall_proximity"] == base.factors["stall_proximity"]
    assert any("linear section model" in w for w in base.warnings)
    assert any("viscous coupling" in w for w in trust.warnings)
    assert any("section polar has no stall" in w and "over-predicts lift" in w for w in trust.warnings)
    assert not any("Check the section data" in w for w in trust.warnings)
    assert not any("solver='nonlinear'" in r for r in trust.recommendations)


def test_a_table_that_ends_before_stall_keeps_the_section_data_warning():
    angles = np.radians([-20.0, 0.0, 20.0])
    polar = TabulatedAirfoil(alpha=angles, Cl_data=6.0 * angles, Cd_data=np.full_like(angles, 0.01))
    condition = FlightCondition(V_inf=30.0, alpha=np.radians(24))
    result = solve_viscous(_wing(), condition, SolverSettings(n_panels=5, n_chord=4), polar)
    trust = result.totals.trust
    assert trust.factors["stall_proximity"] >= 0.5
    assert any("Check the section data" in w for w in trust.warnings)
    assert not any("section polar has no stall" in w for w in trust.warnings)
