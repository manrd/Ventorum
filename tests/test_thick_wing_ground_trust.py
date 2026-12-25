# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Trust rule of a thick wing near the ground at low lift: limits, texts and solver paths."""

import dataclasses
import math
import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum.aero.polar_table import PolarTable
from ventorum.core import _thick_wing as rule
from ventorum.core import trust as tr
from ventorum.ground_effect import GroundEffectSweep, analyze_ground_effect
from ventorum.solvers.factory import make_solver
from ventorum.viscous.alpha_correction import solve_viscous

#: Start of the note. The union of the warnings of a sweep groups by this text.
LABEL = "Thick wing near the ground at low lift"
LATTICE_TEXT = ("the vortex lattice misses the lift loss from the section thickness, so it gives too much lift here. "
                "The 3D panel method gives too little lift here. Run it too and take the lift between the two results.")
PANEL_TEXT = ("the 3D panel method overstates the lift loss from the section thickness, so it gives too little lift "
              "here. The vortex lattice gives too much lift here. Run it too and take the lift between the two "
              "results.")
FREE_POLAR_TEXT = " The free-air section polars do not correct this error."
#: Two effects of the boundary layer change the panel lift. At a positive lift they compete, so the note gives
#: no direction there.
COUPLED_TEXT = {-1: " The viscous coupling makes this error smaller. It does not remove it.",
                1: " The viscous coupling does not remove this error."}
LATTICE = ("vlm", "viscous_vlm")
PANELS = ("panel3d", "3dp", "viscous_panel3d")
SOLVERS = (*LATTICE, *PANELS)
RATINGS = tr.TRUST_RATING_ORDER


def _notes(trust):
    """Return the notes of the rule."""
    return [text for text in trust.warnings if LABEL in text]


def _rank(trust):
    """Return the position of the rating, the lowest first."""
    return RATINGS.index(trust.rating)


# --- the rule in the trust score ------------------------------------------------------------------

def _thick(lift, limit=0.4, half=0.25, ratio=1.0):
    """Return the trust input of a thick wing. *lift* and *limit* are lift coefficients [-].

    *half* [-] is the half thickness divided by the clearance and *ratio* [-]
    the wing area divided by the reference area.
    """
    return {"t_over_c": 0.12, "CL": lift, "CL_limit": limit, "half_thickness": half, "area_ratio": ratio}


def _trust(solver, h_over_c, lift=0.2, limit=0.4, **extra):
    """Return the trust score of one thick wing: the lift and its limit are lift coefficients [-]."""
    thick = _thick(lift, limit)
    return tr._evaluate_aerodynamic_trust_case(
        AR=8.0, CL=lift, CDi=0.005, solver_type=solver, h_over_c=h_over_c, n_chord=64, n_panels=64,
        thick_wing=thick, **extra)


def _plain(solver, h_over_c, lift=0.2, **extra):
    """Return the trust score of the same case without the rule."""
    return tr.evaluate_aerodynamic_trust(AR=8.0, CL=lift, CDi=0.005, solver_type=solver, h_over_c=h_over_c,
                                         n_chord=64, n_panels=64, **extra)


@pytest.mark.parametrize("solver, h_over_c, rating, score", [
    *[(solver, *case) for solver in LATTICE for case in [
        (0.05, "LOW", 0.55), (0.0999, "LOW", 0.55), (0.1, "LOW", 0.60), (0.2999, "LOW", 0.60),
        (0.3, "MODERATE", 0.80), (0.4499, "MODERATE", 0.80), (0.45, None, None), (0.6, None, None), (None, None, None)]],
    *[(solver, *case) for solver in PANELS for case in [
        (0.05, "UNRELIABLE", 0.35), (0.0999, "UNRELIABLE", 0.35), (0.1, "UNRELIABLE", 0.35),
        (0.2999, "UNRELIABLE", 0.35), (0.3, "MODERATE", 0.80), (0.45, "MODERATE", 0.80), (0.6999, "MODERATE", 0.80),
        (0.7, None, None), (0.9, None, None), (None, None, None)]],
])
def test_rating_just_below_and_above_each_height(solver, h_over_c, rating, score):
    """Lattice: at most LOW below h/c 0.3 and at most MODERATE below 0.45. Panels: UNRELIABLE below 0.3, MODERATE below 0.7."""
    trust, plain = _trust(solver, h_over_c), _plain(solver, h_over_c)
    if rating is None:
        assert trust.to_dict() == plain.to_dict()
        return
    assert trust.rating == rating
    assert trust.score == pytest.approx(score, abs=1e-12)
    assert len(_notes(trust)) == 1
    # The factor is the rest above the ground proximity penalty: the larger of the two counts.
    assert trust.factors["ground_proximity"] == plain.factors["ground_proximity"]
    assert 1.0 - trust.score == pytest.approx(
        trust.factors["ground_proximity"] + trust.factors["thick_wing_ground"], abs=1e-12)


@pytest.mark.parametrize("solver, h_over_c", [
    *[(solver, h) for solver in SOLVERS for h in (0.05, 0.2, 0.35)], *[(solver, 0.6) for solver in PANELS]])
def test_rule_stops_at_the_lift_limit(solver, h_over_c):
    """The rule applies to each lift below the limit, also to zero and negative lift."""
    for lift in (-0.8, 0.0, 0.3999):
        assert len(_notes(_trust(solver, h_over_c, lift))) == 1
    for lift in (0.4, 0.4001, 0.9):
        assert _trust(solver, h_over_c, lift).to_dict() == _plain(solver, h_over_c, lift).to_dict()
    # A limit of zero: the wing is too high for the rule (another part is near the ground).
    assert _trust(solver, h_over_c, -0.1, limit=0.0).to_dict() == _plain(solver, h_over_c, -0.1).to_dict()
    # A lift that is not a number has its own rule.
    assert not _notes(_trust(solver, h_over_c, float("nan")))


@pytest.mark.parametrize("solver", PANELS)
@pytest.mark.parametrize("h_over_c", [0.35, 0.6])
def test_round_off_does_not_lower_the_rating_at_a_score_limit(solver, h_over_c):
    """The penalties of the rules add. With the drag comparison of the panels (0.40) the sum is 0.60.

    The score is 0.40 then, the lowest LOW score. Round-off in the sum must
    not give UNRELIABLE. At low lift the drag comparison often has a penalty.
    """
    drag = dict(CD_nearfield=0.02)
    plain, trust = _plain(solver, h_over_c, **drag), _trust(solver, h_over_c, **drag)
    assert (plain.factors["mesh_resolution"], plain.rating) == (0.40, "LOW")
    assert trust.score == pytest.approx(0.40, abs=1e-12)
    assert trust.rating == "LOW"


@pytest.mark.parametrize("solver", ["vlm", "panel3d"])
def test_score_is_monotone_in_height_and_lift(solver):
    """No jump up when the wing goes down at one lift, and none when the lift falls at one height."""
    wing = rule.main_wing(_wing("0012"))
    heights = np.r_[np.linspace(0.02, 0.8, 157), 0.1, 0.3, 0.45, 0.7, 0.0999999, 0.2999999, 0.4499999, 0.6999999]
    heights = np.sort(heights)
    lifts = np.linspace(-0.6, 1.2, 73)
    scores = np.array([[tr._evaluate_aerodynamic_trust_case(
        AR=6.0, CL=cl, CDi=0.005, solver_type=solver, h_over_c=h, n_chord=64, n_panels=64,
        thick_wing=rule.case(wing, h * wing["chord"], cl, wing["area"])).score
        for cl in lifts] for h in heights])
    assert np.all(np.diff(scores, axis=0) >= 0.0)
    # A higher lift can start the stall rule, so the lift stops below its limit here.
    assert np.all(np.diff(scores[:, lifts < 0.9], axis=1) >= 0.0)
    assert scores.min() < 0.6 and np.unique(scores).size > 3


@pytest.mark.parametrize("solver, text, h_over_c", [(solver, text, h) for solver, text, heights in [
    ("vlm", LATTICE_TEXT, (0.05, 0.2, 0.4)), ("viscous_vlm", LATTICE_TEXT + FREE_POLAR_TEXT, (0.05, 0.2, 0.4)),
    ("panel3d", PANEL_TEXT, (0.05, 0.2, 0.4, 0.6)), ("3dp", PANEL_TEXT, (0.05, 0.2, 0.4, 0.6)),
    ("viscous_panel3d", PANEL_TEXT, (0.05, 0.2, 0.4, 0.6))] for h in heights])
@pytest.mark.parametrize("lift", [-0.2, 0.2])
def test_note_gives_the_direction_and_the_advice(solver, text, lift, h_over_c):
    """The note names the case, the direction of the error and the other solver."""
    if solver == "viscous_panel3d":
        text += COUPLED_TEXT[int(np.sign(lift))]
    note, = _notes(_trust(solver, h_over_c, lift))
    assert note == f"{LABEL} (h_min/c_max={h_over_c:.3f}, t/c=0.120, wing CL={lift:.3f} < 0.400): {text}"


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("h_over_c", [0.05, 0.2])
def test_the_two_ground_texts_do_not_repeat_each_other(solver, h_over_c):
    """The ground proximity text keeps its model statement and leaves the direction to the note."""
    def proximity(trust):
        text, = [w for w in trust.warnings if w.startswith(("Strong ground effect", "Extreme ground proximity"))]
        return text

    near, plain = proximity(_trust(solver, h_over_c)), proximity(_plain(solver, h_over_c))
    assert "gains less lift" not in near and "can change the loads here" not in near
    # Only complete sentences go, from the end of the text.
    assert plain.startswith(near) and near.endswith(".")
    if solver in LATTICE:
        assert near.endswith("without thickness or viscous effects in the gap.")
    else:
        assert near.endswith("Check the loads with a finer mesh near the ground.")


@pytest.mark.parametrize("solver", SOLVERS)
def test_the_rule_adds_no_other_change(solver):
    """Only the score, its bands, the factor and the ground texts change."""
    trust, plain = _trust(solver, 0.35), _plain(solver, 0.35)
    assert [w for w in trust.warnings if LABEL not in w] == plain.warnings
    assert trust.recommendations == plain.recommendations
    factors = dict(trust.factors)
    assert factors.pop("thick_wing_ground") == pytest.approx(0.20)
    assert factors == plain.factors
    assert trust.uncertainty_CL > plain.uncertainty_CL
    # The bands of the drag and of L/D follow the score only.
    bands = tr.uncertainty_bands(0.2, 0.005, None, trust.score)
    assert (trust.uncertainty_CDi, trust.uncertainty_LD) == bands[1:]


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("lift", [-2.0, -0.3, 0.0, 0.2, 0.39])
def test_the_lift_band_is_not_smaller_than_the_thickness_effect(solver, lift):
    """The estimate is a line in the lift, with 5 % of the lift at the limit. The other terms of the band stay.

    Regression: the band went to 0.015 with the lift, and the effect does not.
    """
    trust = _trust(solver, 0.35, lift)
    # The gap below the skin is 0.75 of the clearance of the sheet. The lift of the panels has the effect already.
    slope = 0.25 / 0.75 if solver in LATTICE else 0.25 / 1.25
    effect = 0.05 * 0.4 + slope * (0.4 - lift)
    plain = tr.uncertainty_bands(lift, 0.005, None, trust.score)[0]
    assert trust.uncertainty_CL == pytest.approx(max(effect, plain), rel=1e-12)
    assert effect > plain or lift == 0.39 or lift == -2.0


def test_the_estimate_stays_finite_when_the_skin_reaches_the_ground():
    """The sheet of a thick wing can be lower than its half thickness. The estimate then keeps its largest slope."""
    for half in (0.9, 1.0, 3.0):
        assert rule.thickness_effect("vlm", _thick(0.0, 1.0, half)) == pytest.approx(0.05 + 9.0)
    assert rule.thickness_effect("panel3d", _thick(0.0, 1.0, 1.0)) == pytest.approx(0.05 + 0.5)


@pytest.mark.parametrize("change", [
    lambda trust: tr.cap_nonconvergence_trust(trust, 0.0, 0.005, None),
    lambda trust: tr.cap_refinement_trust(trust, 1.0, 1e-6, 0.0, 0.005, None),
    lambda trust: tr._apply_post_stall_branch_trust(trust, 0.0, 0.005, None),
    lambda trust: tr._apply_two_solution_trust(trust, {"unreliable": True}, 0.0, 0.005, None),
], ids=["not converged", "refinement", "branches", "two solutions"])
def test_a_later_change_of_the_score_keeps_the_thickness_effect(change):
    """The functions that lower a finished score compute the bands again."""
    trust = _trust("viscous_vlm", 0.35, 0.0)
    lower = change(trust)
    assert lower.score < trust.score
    assert lower.uncertainty_CL == trust.uncertainty_CL > 0.1
    assert lower.clone().uncertainty_CL == change(lower.clone()).uncertainty_CL == trust.uncertainty_CL


def test_batch_trust_equals_the_single_trust():
    """The batch evaluation uses the same rule and the same text."""
    cases = [dict(AR=8.0, CL=cl, CDi=0.005, solver_type="vlm", h_over_c=h, n_chord=64, n_panels=64,
                  thick_wing=_thick(cl))
             for h in (0.05, 0.2, 0.4, 0.5) for cl in (0.1, 0.5)]
    batch = tr._evaluate_aerodynamic_trust_batch(cases)
    single = [tr._evaluate_aerodynamic_trust_case(**case) for case in cases]
    assert [t.to_dict() for t in batch] == [t.to_dict() for t in single]
    assert [t.uncertainty_CL for t in batch] == [t.uncertainty_CL for t in single]
    assert [len(_notes(t)) for t in batch] == [1, 0, 1, 0, 1, 0, 0, 0]


# --- the main wing --------------------------------------------------------------------------------

def _surface(shape="0012", semi=3.0, chord=1.0, tip=None, name="Wing", tip_shape=None, **kw):
    """Return a lifting surface with a root and a tip section (lengths in m)."""
    return vt.LiftingSurface(name=name, semi_span=semi, sections=[
        vt.WingSection(0.0, chord, shape=shape),
        vt.WingSection(1.0, chord if tip is None else tip, shape=shape if tip_shape is None else tip_shape)], **kw)


def _wing(shape="0012", **kw):
    """Return an aircraft with one wing of aspect ratio 6 and a chord of 1 m."""
    aircraft = vt.Aircraft(surfaces=[_surface(shape, **kw)])
    aircraft.compute_reference_values()
    return aircraft


@pytest.mark.parametrize("shape, t_over_c", [
    ("0012", 0.12), ("NACA 4418", 0.18), (23015, 0.15), ("0006", 0.06), ("0005", None), (None, None)])
def test_thickness_comes_from_the_designation(shape, t_over_c):
    """The last two digits give t/c. A section without a shape has no known thickness."""
    wing = rule.main_wing(_wing(shape))
    assert (wing is None) if t_over_c is None else (wing["t_over_c"] == t_over_c)


def test_thickness_of_points_a_name_and_the_default_section():
    """Points in any length unit, the name of the polar and the default section of the panel mesh count."""
    points = 250.0 * vt.airfoil.airfoil("0012").coords
    assert rule.main_wing(_wing(points))["t_over_c"] == 0.12
    named = _wing(None)
    for section in named.surfaces[0].sections:
        section.airfoil = vt.LinearAirfoil(name="NACA 2415")
    assert rule.main_wing(named)["t_over_c"] == 0.15
    # The panel solver meshes NACA 0012 for a section without a shape.
    assert rule.main_wing(_wing(None), "0012")["t_over_c"] == 0.12
    assert rule.main_wing(named, "0012")["t_over_c"] == 0.12


def test_thickness_is_the_mean_over_the_wing_area():
    """A thin tip lowers the mean t/c. The chord weights the mean."""
    straight = rule.main_wing(_wing("0018", tip_shape="0006"))
    assert straight["t_over_c"] == pytest.approx(0.12, abs=1e-3)
    tapered = rule.main_wing(_wing("0018", tip_shape="0006", chord=1.5, tip=0.5))
    # Integral of c t over the integral of c with linear c and t: 0.12 + 0.12 (1 / 12).
    assert tapered["t_over_c"] == pytest.approx(0.13, abs=1e-3)


def test_main_wing_data_leave_out_the_tail_and_keep_the_mirror_copy():
    """The rule describes the main wing: a thick tail does not start it, a mirrored half counts."""
    tail = _surface("0015", semi=1.0, chord=0.5, name="Tail", position=np.array([4.0, 0.0, 0.3]))
    thin = vt.Aircraft(surfaces=[tail, _surface("0004")])
    assert rule.main_wing(thin) is None
    half = _surface("0012", is_symmetric=False)
    pair = vt.Aircraft(surfaces=[tail, half, half.mirrored()])
    wing, single = rule.main_wing(pair), rule.main_wing(_wing("0012"))
    assert wing["surfaces"] == (1, 2) and single["surfaces"] == (0,)
    assert (wing["area"], wing["chord"]) == pytest.approx((single["area"], single["chord"]))
    assert wing["lift"] == pytest.approx(single["lift"])


def test_lift_limit_follows_the_fitted_law():
    """The limit is K cos^2(sweep) AR/(AR + 2) sqrt(t/c) ln(c/h) with the mean chord and the mean clearance."""
    swept = _wing("0012", semi=2.0, sweep_le=math.radians(30.0))
    wing = rule.main_wing(swept)
    expected = rule.LIFT_FACTOR * 0.75 * (4.0 / 6.0) * math.sqrt(0.12) * math.log(1.0 / 0.25)
    case = rule.case(wing, 0.25, 0.1, swept.S_ref)
    assert case["CL_limit"] == pytest.approx(expected, rel=1e-9)
    # The mean chord of a tapered wing sets the ratio.
    wing = rule.main_wing(_wing("0012", chord=1.5, tip=0.5))
    assert wing["chord"] == pytest.approx(1.0)
    # The lift coefficient uses the area of the main wing, not the user reference area.
    assert rule.case(wing, 0.25, 0.1, 3.0 * wing["area"])["CL"] == pytest.approx(0.3)
    # At a mean clearance of one chord or more the wing is too high.
    assert rule.case(wing, 1.0, -0.1, wing["area"])["CL_limit"] == 0.0


def test_the_half_thickness_uses_the_mean_chord_and_the_strips_without_a_ground_polar():
    """The estimate of the effect uses the same mean clearance and the same thickness as the limit."""
    wing = rule.main_wing(_wing("0012", chord=3.0, tip=1.0))
    case = rule.case(wing, 0.5, 0.1, 2.0 * wing["area"])
    assert case["half_thickness"] == pytest.approx(0.06 * 2.0 / 0.5)
    assert case["area_ratio"] == pytest.approx(0.5)
    assert rule.case(wing, 0.5, 0.1, wing["area"], 0.75)["half_thickness"] == pytest.approx(0.75 * 0.06 * 2.0 / 0.5)
    assert rule.case(wing, 2.0, 0.1, wing["area"])["half_thickness"] == 0.0


# --- the solver paths -----------------------------------------------------------------------------

def _settings(solver):
    """Return a small mesh of one solver. The panel backend follows the device setting."""
    if solver == "panel3d":
        return vt.SolverSettings(solver_type=solver, n_panels=5, n_chord=16,
                                 panel_backend="gpu" if vt.gpu.get_device() == "gpu" else "numba")
    return vt.SolverSettings(solver_type=solver, n_panels=6, n_chord=8)


def _condition(gap, alpha_deg=2.0, **kw):
    """Return the condition [m, m/s, rad] with the lower end of a 1 m chord line at the height *gap* [m]."""
    alpha = math.radians(alpha_deg)
    return vt.FlightCondition(V_inf=30.0, alpha=alpha, h=gap + max(0.0, math.sin(alpha)), **kw)


def _check(result, on, trust=None):
    """Check the note, the factor and the rating cap of one result."""
    trust = result.totals.trust if trust is None else trust
    assert len(_notes(trust)) == int(on)
    assert ("thick_wing_ground" in trust.factors) == on
    if on:
        near = "UNRELIABLE" if "panel3d" in result.solver_type else "LOW"
        # The largest chord is 1 m.
        assert _rank(trust) <= RATINGS.index(near if result.details["h_min"] < 0.3 else "MODERATE")
    return trust


@pytest.mark.parametrize("solver", ["vlm", "panel3d"])
def test_single_solves_start_and_stop_the_rule(solver):
    """One case below and one above the height limits, the lift limit and the thickness limit."""
    panels = solver == "panel3d"
    for shape, gap, alpha, on in [("0012", 0.2, 2.0, True), ("0012", 0.38, 1.0, True), ("0012", 0.6, 1.0, panels),
                                  ("0012", 0.6, 5.0, False), ("0012", 0.6, -2.0, panels), ("0012", 0.8, 1.0, False),
                                  ("0012", 0.2, 9.0, False), ("0012", 0.2, -3.0, True), ("0012", 0.2, 0.0, True),
                                  ("0005", 0.2, 2.0, False)]:
        result = vt.analyze(_wing(shape), _condition(gap, alpha), _settings(solver))
        trust = _check(result, on)
        if on:
            note, = _notes(trust)
            assert note.endswith(LATTICE_TEXT if solver == "vlm" else PANEL_TEXT)
            assert f"wing CL={result.totals.CL:.3f} < " in note and f"h_min/c_max={result.details['h_min']:.3f}" in note


def _batch(solver, aircraft, conditions):
    """Return the results of a height batch of one solver."""
    settings, engine = _settings(solver), make_solver(solver)
    if solver == "panel3d":
        return engine.solve(aircraft, conditions, settings)
    lattice = engine.build(aircraft, settings, conditions[0])
    return engine.solve_batch(lattice, conditions, settings, aircraft.S_ref, aircraft.b_ref, aircraft.c_ref)


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("solver", ["vlm", "panel3d"])
def test_batches_and_sweeps_give_the_rule_of_the_single_solve(solver, device):
    """A height batch and an angle sweep apply the rule per case, on the CPU and the GPU."""
    if device == "gpu" and not vt.gpu.available():
        pytest.skip(vt.gpu.unavailable_reason())
    aircraft, gaps = _wing("0015"), (0.15, 0.28, 0.4, 0.6, 0.9)
    conditions = [_condition(gap) for gap in gaps]
    previous = vt.gpu.get_device()
    vt.gpu.set_device(device)
    try:
        batch = _batch(solver, aircraft, conditions)
        single = vt.analyze(aircraft, conditions[1], _settings(solver))
        sweep = make_solver(solver).solve_sweep(aircraft, _condition(0.42, 0.0), _settings(solver),
                                                np.radians([-2.0, 1.0, 12.0]))
    finally:
        vt.gpu.set_device(previous)
    for result, on in zip(batch, (True, True, True, solver == "panel3d", False), strict=True):
        assert result.details["dispatch"]["device"] == device
        _check(result, on)
    assert batch[1].totals.trust.rating == _check(single, True).rating
    # The sweep turns the wing about the leading edge at a height of 0.42 m: the last angle has a high lift.
    assert sweep[-1].totals.CL > 0.9
    for result, on in zip(sweep, (True, True, False), strict=True):
        _check(result, on)


def test_ground_effect_tools_carry_the_rule():
    """The single analysis and the height sweep of the ground-effect tools use the same rule."""
    wing, settings = _wing("0012"), _settings("vlm")
    result = analyze_ground_effect(wing, 0.25, alpha_deg=2.0, height_ref="min", settings=settings)
    _check(result.solver_result, True)
    sweep = GroundEffectSweep(wing, settings=settings, n_jobs=1).run_sweep(
        heights=[0.2, 0.35, 0.8], alphas_deg=[2.0], phis_deg=[0.0], height_ref="min")
    results = [sweep.result_at(i, 0, 0).solver_result for i in range(3)]
    for case, on in zip(results, (True, True, False), strict=True):
        _check(case, on)
    # The union of the warnings of a sweep names the note once, with all its heights.
    from ventorum.agent.response import merge_warnings

    items = [(h, r.totals.trust.score, r.totals.trust.warnings) for h, r in zip((0.2, 0.35, 0.8), results)]
    union, _ = merge_warnings(items, "h_m", cap=20)
    merged, = [entry for entry in union if entry["warning"].startswith(LABEL)]
    assert merged["h_m"] == [0.2, 0.35]
    assert "h_min/c_max=0.200" in merged["warning"]


@pytest.mark.parametrize("solver", ["vlm", "panel3d"])
def test_time_response_keeps_the_rule_of_its_mean_state(solver):
    """An unsteady run reports the rule of its steady mean state, once."""
    for gap, on in ((0.25, True), (0.6, solver == "panel3d"), (0.8, False)):
        result = vt.time_response(_wing("0012"), _condition(gap), _settings(solver), n_steps=2)
        _check(result.base, on)
        _check(result.base, on, result.trust)


def test_unsteady_coupling_with_free_air_polars_keeps_the_rule_of_its_mean_state():
    """Free-air polars do not hold the effect. The rating is that of the steady solve without them."""
    result = vt.time_response(_wing("0012"), _condition(0.25), _settings("vlm"), n_steps=2, polars=FREE)
    note, = _notes(_check(result.base, True, result.trust))
    assert note.startswith(f"Uncorrected steady reference. {LABEL}")
    assert result.trust.uncertainty_CL == result.base.totals.trust.uncertainty_CL > 0.1


def _free_flight(aircraft, condition, settings, polars):
    """Return a short flight with the coupling [kg, kg m^2, s]."""
    return vt.free_flight(aircraft, condition, settings, mass=50.0, inertia=np.diag([20.0, 20.0, 40.0]), n_steps=2,
                          polars=polars)


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("run", [
    lambda *args: vt.time_response(*args[:3], n_steps=2, polars=args[3]),
    lambda *args: vt.indicial_response(*args[:3], kind="alpha", s_end=0.5, polars=args[3]),
    _free_flight,
], ids=["time response", "indicial response", "free flight"])
def test_unsteady_coupling_with_ground_polars_has_the_rule_of_its_coupled_steady_state(run, device):
    """Polars at the strip height hold the thickness effect: no rule, and the ground text of the coupling.

    Regression: the run took the rule of the steady solve without the polars, so its rating was LOW.
    """
    if device == "gpu" and not vt.gpu.available():
        pytest.skip(vt.gpu.unavailable_reason())
    condition, settings = _condition(0.25), _settings("vlm")
    steady = _coupled(GROUND, 0.25, "vlm")
    previous = vt.gpu.get_device()
    vt.gpu.set_device(device)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            result = run(_wing("0012"), condition, settings, GROUND)
    finally:
        vt.gpu.set_device(previous)
    # The base result has no polars, so it keeps the rule.
    base = _check(result.base, True)
    trust = _check(result.base, False, result.trust)
    assert trust.factors["ground_proximity"] == steady.totals.trust.factors["ground_proximity"] == 0.20
    text, = [w for w in trust.warnings if "Strong ground effect" in w]
    assert text == _proximity(steady)
    assert _rank(trust) > _rank(base) and trust.score > base.score
    # The other rules are those of the base, and the loads do not change.
    factors = dict(base.factors)
    factors.pop("thick_wing_ground")
    assert {name: trust.factors[name] for name in factors} == factors
    # The band has no thickness effect any more.
    assert trust.uncertainty_CL == tr.uncertainty_bands(result.base.totals.CL, 0.01, 0.01, trust.score)[0]


def test_the_steady_start_of_a_lattice_history_has_no_step_of_one_band(monkeypatch):
    """A two-solution flag of the section polars does not reach the trust that the ground rule builds again.

    The ground rule of a history adds the factors to a new score. That is
    right only when no rule lowered the rating by one band before.
    """
    ground = dataclasses.replace(GROUND, two_solution_rating=np.full(GROUND.Cl.shape, "MODERATE", dtype=object))
    # The sections of the wing have a polar with the flag too.
    alpha = np.radians(np.linspace(-10.0, 20.0, 31))
    airfoil = vt.TabulatedAirfoil(alpha=alpha, Cl_data=5.9 * alpha, Cd_data=np.full(alpha.size, 0.01),
                                  two_solution_rating=np.full(alpha.size, "MODERATE", dtype=object))
    wing = vt.Aircraft(surfaces=[vt.LiftingSurface(name="Wing", semi_span=3.0, sections=[
        vt.WingSection(y, 1.0, shape="0012", airfoil=airfoil) for y in (0.0, 1.0)])])
    wing.compute_reference_values()
    starts = []
    rule_of_the_ground = tr._coupled_ground_trust

    def record(trust, *args):
        starts.append(trust)
        return rule_of_the_ground(trust, *args)

    monkeypatch.setattr(tr, "_coupled_ground_trust", record)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        coupled = _coupled(ground, 0.25, "vlm", wing)
        vt.time_response(wing, _condition(0.25), _settings("vlm"), n_steps=2, polars=ground)
    # The coupled steady state has the step. The start of the history does not have it.
    steps = {"two_solution_rating", "two_solution_pair", "pressure_kutta_reverse_flow", "body_incidence"}
    assert steps & set(coupled.totals.trust.factors) == {"two_solution_rating"}
    assert starts and not any(steps & set(trust.factors) for trust in starts)


def test_unsteady_coupling_with_ground_polars_on_the_tail_only_keeps_the_rule():
    """The polars of the main wing decide, as in the coupled steady state."""
    tail = _surface("0012", semi=1.0, chord=0.5, name="Tail", position=np.array([3.0, 0.0, 0.6]))
    aircraft = vt.Aircraft(surfaces=[_surface("0012"), tail])
    aircraft.compute_reference_values()
    for polars, on in (({"Wing": GROUND, "Tail": FREE}, False), ({"Wing": FREE, "Tail": GROUND}, True)):
        steady = _coupled(polars, 0.25, "vlm", aircraft)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            result = vt.time_response(aircraft, _condition(0.25), _settings("vlm"), n_steps=2, polars=polars)
        _check(steady, on)
        trust = _check(result.base, on, result.trust)
        text, = [w for w in trust.warnings if "Strong ground effect" in w]
        assert text == _proximity(steady)
        assert [n.startswith("Uncorrected steady reference. ") for n in _notes(trust)] == [True] * on


@pytest.mark.parametrize("extra, rating", [
    ({}, "MODERATE"), (dict(condition_number=1e12), "UNRELIABLE"), (dict(te_clearance=0.05), "MODERATE"),
    (dict(converged=False), "UNRELIABLE"), (dict(notes=[tr._INFLOW_EDGE_NOTE]), "LOW"),
    (dict(inflow_wake=dict(surface="Wing", strips=3, span=0.1, ratio=2.0, limit=0.75, lift=0.2, rating="UNRELIABLE")),
     "UNRELIABLE")])
def test_the_ground_rules_of_the_coupling_equal_an_evaluation_with_the_polars(extra, rating):
    """The changed trust is the trust of the same case with the flags of the polars."""
    case = dict(AR=8.0, CL=0.2, CDi=0.005, solver_type="vlm", h_over_c=0.2, n_chord=64, n_panels=64, **extra)
    base = tr._evaluate_aerodynamic_trust_case(**case, thick_wing=_thick(0.2))
    for flags, thick in (([True, True], None), ([True, False], _thick(0.2, 0.3, 0.2)), ([True, False], _thick(0.2, 0.1))):
        expected = tr._evaluate_aerodynamic_trust_case(**case, thick_wing=thick, uses_height=flags)
        got = tr._coupled_ground_trust(base, 0.2, thick, flags, 0.2, 0.005, None)
        # The note of the coupling adds the text on the free-air polars.
        expected.warnings = [w + FREE_POLAR_TEXT if LABEL in w else w for w in expected.warnings]
        # The same order gives the same float sum of the penalties in each Python version.
        assert list(got.factors) == list(expected.factors)
        assert got.to_dict() == expected.to_dict()
        assert got.uncertainty_CL == expected.uncertainty_CL
        assert got.rating == ("LOW" if rating == "MODERATE" and _notes(got) else rating)


def test_dynamic_derivatives_keep_the_rule_of_the_mean_state():
    """The harmonic derivatives report the rule of their steady mean state."""
    result = vt.dynamic_derivatives(_wing("0012"), _condition(0.25), _settings("vlm"))
    _check(result.base, True)
    _check(result.base, True, result.trust)


@pytest.mark.parametrize("solver", ["vlm", "panel3d"])
def test_reference_values_do_not_change_the_rule(solver):
    """A user reference area changes the reported CL, not the lift of the wing in the rule."""
    automatic = vt.analyze(_wing("0012"), _condition(0.25), _settings(solver))
    scaled = _wing("0012")
    scaled.S_ref, scaled.b_ref, scaled.c_ref = 0.6, 2.0, 0.3
    custom = vt.analyze(scaled, _condition(0.25), _settings(solver))
    assert custom.totals.CL == pytest.approx(10.0 * automatic.totals.CL, rel=1e-9)
    assert _notes(custom.totals.trust) == _notes(automatic.totals.trust) != []
    assert custom.totals.trust.score == automatic.totals.trust.score
    # The band is on the reference area of the result.
    assert automatic.totals.trust.uncertainty_CL > 0.05
    assert custom.totals.trust.uncertainty_CL == pytest.approx(10.0 * automatic.totals.trust.uncertainty_CL, rel=1e-9)


@pytest.mark.parametrize("solver", ["vlm", "panel3d"])
def test_a_low_tail_does_not_start_the_rule_for_a_high_wing(solver):
    """The clearance of the main wing sets the lift limit. The tail alone is near the ground here."""
    tail = _surface("0012", semi=1.25, chord=0.5, name="Tail", position=np.array([3.5, 0.0, -0.4]))
    aircraft = vt.Aircraft(surfaces=[_surface("0012"), tail])
    aircraft.compute_reference_values()
    alpha = 4.0
    drop = 0.4 + 4.0 * math.sin(math.radians(alpha))
    condition = vt.FlightCondition(V_inf=30.0, alpha=math.radians(alpha), h=drop + 0.25)
    result = vt.analyze(aircraft, condition, _settings(solver))
    assert result.details["h_min"] < 0.3
    assert result.totals.trust.factors["ground_proximity"] == 0.20
    _check(result, False)
    # The same wing at the height of the tail gets the rule.
    _check(vt.analyze(_wing("0012"), _condition(0.25, alpha), _settings(solver)), True)


@pytest.mark.parametrize("solver", ["vlm", "panel3d"])
def test_a_body_near_the_ground_does_not_start_the_rule_for_a_high_wing(solver):
    """The clearance of a body sets h_min. The wing 0.9 m higher keeps its own rating."""
    from ventorum.bodies import SlenderBody

    body = SlenderBody(name="Hull", x=[-1.0, 0.0, 1.0, 2.5], width=[0.0, 0.4, 0.4, 0.0], height=[0.0, 0.4, 0.4, 0.0])
    wing = _surface("0012", position=np.array([0.0, 0.0, 0.7]))
    aircraft = vt.Aircraft(surfaces=[wing], bodies=[body])
    aircraft.compute_reference_values()
    settings = _settings(solver)
    settings.panel_body_n_rings, settings.panel_body_n_circ = 12, 16
    result = vt.analyze(aircraft, vt.FlightCondition(V_inf=30.0, alpha=0.0, h=0.45), settings)
    assert result.details["h_min"] == pytest.approx(0.25, abs=0.02)
    assert result.totals.CL <= 1e-9
    assert result.totals.trust.factors["ground_proximity"] == 0.20
    _check(result, False)


@pytest.mark.parametrize("solver", ["vlm", "panel3d"])
def test_bank_uses_the_mean_clearance(solver):
    """One low wing tip does not make the whole wing a wing near the ground."""
    bank = math.radians(12.0)
    level = vt.analyze(_wing("0012"), _condition(0.25, 3.0), _settings(solver))
    banked = vt.analyze(_wing("0012"), vt.FlightCondition(
        V_inf=30.0, alpha=math.radians(3.0), h=0.3 + 3.0 * math.sin(bank), phi=bank), _settings(solver))
    assert banked.details["h_min"] < 0.3 and level.details["h_min"] < 0.3
    _check(level, True)
    _check(banked, False)


# --- the viscous coupling -------------------------------------------------------------------------

def _polar_table(heights=None):
    """Return a section polar table [-]; with *heights* [-] it has a ground height axis."""
    alpha_deg = np.linspace(-10.0, 20.0, 31)
    base = 5.9 * np.radians(alpha_deg)
    if heights is None:
        cl = np.stack([base, base])[:, None, :]
    else:
        cl = np.stack([np.stack([base * (1.0 + 0.02 / h) for h in heights])] * 2)[:, None]
    return PolarTable(
        Re=np.array([1e5, 1e8]), flap_deg=np.array([0.0]), alpha_deg=alpha_deg, Cl=cl,
        Cd=np.full(cl.shape, 0.01), Cm=np.zeros(cl.shape), Cl_circulation=cl.copy(),
        h_over_c=None if heights is None else np.asarray(heights), source_info={"section": "synthetic"},
    )


FREE, GROUND = _polar_table(), _polar_table((0.05, 0.1, 0.2, 0.4, 0.8, 2.0))
PANEL_POLAR_TEXT = ("The 3D panel method includes section thickness. The viscous coupling adds 2D viscous effects at "
                    "the strip height. Three-dimensional viscous flow in the gap is not modelled. Check the loads "
                    "with a finer mesh near the ground.")


def _coupled(polars, gap, model, aircraft=None, **options):
    """Solve one condition with the viscous coupling of the lattice or of the 3D panels."""
    settings = _settings(model)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = solve_viscous(_wing("0012") if aircraft is None else aircraft, _condition(gap), settings, polars,
                               model=model, **options)
    assert result.converged
    return result


def _proximity(result):
    """Return the ground proximity warning of one result."""
    text, = [w for w in result.totals.trust.warnings
             if w.startswith(("Strong ground effect", "Extreme ground proximity"))]
    return text


@pytest.mark.parametrize("model, text", [
    ("vlm", LATTICE_TEXT + FREE_POLAR_TEXT), ("panel3d", PANEL_TEXT + COUPLED_TEXT[1])])
def test_coupling_with_free_air_polars_has_the_rule(model, text):
    """Free-air polars have no thickness effect of the ground, so the rule stays, with the heights of the solver."""
    for gap, on in ((0.2, True), (0.4, True), (0.6, model == "panel3d"), (0.8, False)):
        trust = _check(_coupled(FREE, gap, model), on)
        assert all(note.endswith(text) for note in _notes(trust))


@pytest.mark.parametrize("model", ["vlm", "panel3d"])
def test_coupling_with_ground_polars_keeps_its_own_text(model):
    """Polars at the strip height hold the 2D effects of the gap: no rule, and a true text."""
    result = _coupled(GROUND, 0.2, model)
    trust = _check(result, False)
    assert trust.factors["ground_proximity"] == 0.20
    text = _proximity(result)
    assert text.endswith(tr._GROUND_POLAR_LIMIT if model == "vlm" else PANEL_POLAR_TEXT)
    assert "does not model viscous flow in the gap" not in text


@pytest.mark.parametrize("model", ["vlm", "panel3d"])
def test_ground_polars_on_the_wing_or_on_the_tail_only(model):
    """The polars of the main wing decide. The text names both kinds of strips."""
    tail = _surface("0012", semi=1.0, chord=0.5, name="Tail", position=np.array([3.0, 0.0, 0.6]))
    aircraft = vt.Aircraft(surfaces=[_surface("0012"), tail])
    aircraft.compute_reference_values()
    wing_ground = _coupled({"Wing": GROUND, "Tail": FREE}, 0.2, model, aircraft)
    tail_ground = _coupled({"Wing": FREE, "Tail": GROUND}, 0.2, model, aircraft)
    _check(wing_ground, False)
    _check(tail_ground, True)
    for result in (wing_ground, tail_ground):
        text = _proximity(result)
        assert "Some strips read their section polar at the strip height" in text
        assert "The other strips do not include these effects in the gap." in text
        assert text.count("Three-dimensional viscous flow in the gap is not modelled.") == 1


def test_moment_only_coupling_keeps_the_rule_of_the_inviscid_forces():
    """The moment-only option keeps the inviscid lift, so it keeps the note of the inviscid solve."""
    note, = _notes(_check(_coupled(GROUND, 0.2, "panel3d", decambering="moment_only"), True))
    assert note.endswith(PANEL_TEXT)


def test_strip_layer_coupling_has_the_rule():
    """The strip boundary layers on the thick panels keep the rule and get a true ground text."""
    shape = vt.airfoil.airfoil("0012", closed_te=True)
    for gap, on in ((0.25, True), (0.6, True), (0.8, False)):
        result = _coupled(None, gap, "panel3d", _wing(shape, semi=2.0), coupling="v2_strip_ibl")
        trust = _check(result, on)
        if on:
            assert _notes(trust)[0].endswith(PANEL_TEXT + COUPLED_TEXT[int(np.sign(result.totals.CL))])
        if gap < 0.3:
            assert _proximity(result).endswith(PANEL_POLAR_TEXT)


@pytest.mark.parametrize("solver", ["vlm", "panel3d"])
def test_the_rule_leaves_the_loads_unchanged(monkeypatch, solver):
    """The rule reads the result: every coefficient keeps its bits."""
    def values():
        result = vt.analyze(_wing("0012"), _condition(0.2), _settings(solver))
        totals = {k: v for k, v in result.totals.to_dict().items() if k != "trust"}
        strips = [np.asarray(getattr(s, name)).tobytes() for s in result.spanwise for name in ("gamma", "Cl", "alpha_eff")]
        return bool(_notes(result.totals.trust)), totals, strips

    on = values()
    monkeypatch.setattr(rule, "HEIGHTS", dict.fromkeys(rule.HEIGHTS, (0.0, 0.0)))
    off = values()
    assert (on[0], off[0]) == (True, False)
    assert repr(on[1]) == repr(off[1]) and on[2] == off[2]
