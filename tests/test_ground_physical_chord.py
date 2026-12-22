"""The moment reference chord must not set the ground validity limits."""

import numpy as np
import pytest

import ventorum as vt
from ventorum.core.errors import ValidityError
from ventorum.core.trust import evaluate_aerodynamic_trust
from ventorum.ground_effect import analyze_ground_effect
from ventorum.viscous.alpha_correction import solve_viscous


@pytest.mark.parametrize("model", ["vlm", "panel3d", "3dp", "viscous_panel3d"])
@pytest.mark.parametrize("gap, penalty, prefix", [(0.08, 0.45, "Extreme ground proximity"),
                                                 (0.2, 0.20, "Strong ground effect")])
def test_thickness_warning_uses_the_ground_model(model, gap, penalty, prefix):
    """Keep the physical gap scale, panel advice and separate drag limitation."""
    trust = evaluate_aerodynamic_trust(AR=8., CL=0.5, CDi=0.012, solver_type=model, h_over_c=gap,
                                       n_chord=4, te_clearance=0.12)
    assert trust.factors["ground_proximity"] == penalty
    note, = [w for w in trust.warnings if w.startswith(prefix)]
    assert f"h_min/c_max={gap:.3f}" in note and "viscous" in note
    if model == "vlm":
        assert "thin-wing" in note and "without thickness" in note
    else:
        assert "includes section thickness" in note and "thin-wing" not in note
        assert "mesh" in note
    assert any("longer than the ground gap" in w for w in trust.warnings)
    assert any("Increase n_chord" in r for r in trust.recommendations)
    assert any("Trefftz CDi" in w and "far wake" in w for w in trust.warnings)
    assert any("Drag rating UNRELIABLE" in w for w in trust.warnings) == (gap <= 0.1)


@pytest.mark.parametrize("model", ["vlm", "panel3d", "3dp"])
def test_extreme_proximity_note_fits_the_ground_model(model):
    """The thickness statement below h/c 0.1 applies only to the thin-wing methods."""
    trust = evaluate_aerodynamic_trust(AR=8., CL=0.5, CDi=0.012, solver_type=model, h_over_c=0.05)
    note, = [w for w in trust.warnings if w.startswith("Extreme ground proximity")]
    if model == "vlm":
        assert note.endswith("At low lift, a real thick section gains less lift here, or loses lift.")
    else:
        assert "loses lift" not in note
        assert note.endswith("Viscous effects in the gap, which this method does not model, "
                             "can change the loads here.")


def test_trust_module_text_names_the_thickness_model():
    """The module text must not say that the 3D panel method uses thin-wing theory."""
    from ventorum.core import trust

    text = " ".join(trust.__doc__.split())
    assert "All methods are inviscid and incompressible and use thin-wing theory" not in text
    assert "The 3D panel method models the section thickness" in text


def _wing(c_ref):
    sections = [vt.WingSection(y, 1.0, shape="0012", airfoil=vt.LinearAirfoil()) for y in (0, 1)]
    return vt.Aircraft(surfaces=[vt.LiftingSurface(semi_span=4.0, sections=sections)],
                       S_ref=8.0, b_ref=8.0, c_ref=c_ref)


@pytest.mark.parametrize("model", ["vlm", "panel3d"])
@pytest.mark.parametrize("viscous", [False, True])
def test_physical_ground_gap(model, viscous):
    settings = vt.SolverSettings(solver_type=model, n_panels=8, n_chord=8, panel_backend="numpy")
    case = vt.FlightCondition(V_inf=30.0, alpha=np.radians(2.0), h=0.15)
    scores = []
    for c_ref in (1.0, 0.1, 10.0):
        aircraft = _wing(c_ref)
        if viscous:
            result = solve_viscous(aircraft, case, settings, vt.LinearAirfoil(), model=model)
        else:
            result = vt.analyze(aircraft, case, settings)
        trust = result.totals.trust
        assert trust.factors["ground_proximity"] == (0.45 if model == "panel3d" else 0.20)
        assert any("longer than the ground gap" in note for note in trust.warnings)
        assert result.c_ref == c_ref
        scores.append(trust.score)
    np.testing.assert_allclose(scores, scores[0], rtol=1e-12, atol=1e-14)


def test_physical_ground_limit_includes_the_root():
    """The longest chord can be at the boundary of the first strip."""
    wing = _wing(0.2)
    wing.surfaces[0].sections[0].chord = 2.0
    settings = vt.SolverSettings(solver_type="linear", n_panels=8)
    result = analyze_ground_effect(wing, 3.0, alpha_deg=0.0, settings=settings, compute_strike_limit=False)
    assert result.h_min_over_c == pytest.approx(1.5)
    assert result.h_over_c == pytest.approx(15.0)


@pytest.mark.parametrize("c_ref", [0.1, 10.0])
@pytest.mark.parametrize("solver", ["linear", "nonlinear"])
def test_physical_lifting_line_limit(c_ref, solver):
    settings = vt.SolverSettings(solver_type=solver, n_panels=8)
    wing = _wing(c_ref)
    case = vt.FlightCondition(V_inf=30.0, alpha=0.0, h=0.9)
    with pytest.raises(ValidityError, match="h_min/c"):
        vt.analyze(wing, case, settings)
    with pytest.raises(ValidityError, match="h_min/c"):
        analyze_ground_effect(wing, 0.9, alpha_deg=0.0, settings=settings)
    result = analyze_ground_effect(wing, 1.5, alpha_deg=0.0, settings=settings, compute_strike_limit=False)
    assert result.h_min_over_c == pytest.approx(1.5)
    assert result.h_over_c == pytest.approx(1.5 / c_ref)
    assert any("h_min/c = 1.50" in msg for msg in result.solver_result.totals.trust.warnings)
