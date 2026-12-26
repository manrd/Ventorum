"""The nonlinear lifting line converges on wings with round, elliptic and pointed tips."""

import dataclasses
import math
import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero.system import freestream_direction, ground_plane_from_condition
from ventorum.bodies.geometry import SlenderBody
from ventorum.solvers import core, nonlinear
from ventorum.solvers.factory import make_solver
from ventorum.solvers.linear import LLTSettings

V = 30.0
CAMBERED = vt.LinearAirfoil(alpha_L0=math.radians(-3.0))
SOLVE_NOTE = "Solve of the nonlinear lifting line:"
STEP_NOTE = "The last solve moved single strips. The solution may not be unique."


def _stall_polar():
    """Return a polar with a steep stall near 14 deg (a negative slope after the maximum lift)."""
    alpha = np.radians(np.arange(-60.0, 60.5, 1.0))
    weight = 1.0 / (1.0 + np.exp((np.abs(np.degrees(alpha)) - 14.0) / 0.8))
    lift = weight * 2.0 * math.pi * np.sin(alpha) * np.cos(alpha) + (1.0 - weight) * np.sin(2.0 * alpha)
    return vt.TabulatedAirfoil(name="stall", alpha=alpha, Cl_data=lift, Cd_data=0.01 + 0.0 * alpha)


def _cambered_stall_polar():
    """Return a cambered polar (zero lift at -2 deg) with a steep stall near 12 deg."""
    alpha = np.radians(np.arange(-40.0, 40.25, 0.5))
    angle = np.degrees(alpha) + 2.0
    weight = 1.0 / (1.0 + np.exp((np.abs(angle) - 14.0) / 0.6))
    lift = weight * 0.95 * 2.0 * math.pi * np.radians(angle) + (1.0 - weight) * 0.8 * np.sin(2.0 * alpha)
    return vt.TabulatedAirfoil(name="camber stall", alpha=alpha, Cl_data=lift, Cd_data=0.01 + 0.0 * alpha)


def _peak_polar():
    """Return a polar without camber with a maximum lift of 1.4 and a small drop after it, in steps of 0.5 deg."""
    alpha = np.radians(np.arange(-30.0, 30.25, 0.5))
    peak = 1.4 / (2.0 * math.pi)
    after = 1.4 - 0.2 * (1.0 - np.exp(-(np.abs(alpha) - peak) / math.radians(3.0)))
    lift = np.where(np.abs(alpha) <= peak, 2.0 * math.pi * alpha, np.sign(alpha) * after)
    lift[1:-1] = np.convolve(lift, [0.25, 0.5, 0.25], "valid")
    return vt.TabulatedAirfoil(name="peak", alpha=alpha, Cl_data=lift, Cd_data=0.008 + 0.01 * lift**2)


def _noisy_polar():
    """Return a linear section table with noise on the lift coefficient, in steps of 1 deg."""
    alpha = np.radians(np.arange(-20.0, 20.5, 1.0))
    lift = 2.0 * math.pi * alpha + 0.1 * np.random.default_rng(0).standard_normal(alpha.size)
    return vt.TabulatedAirfoil(name="noisy", alpha=alpha, Cl_data=lift, Cd_data=0.01 + 0.0 * alpha)


def _wing(y, chord, x_le, airfoil, name="Wing"):
    return vt.LiftingSurface(name, semi_span=1.0, sections=[
        vt.WingSection(float(a), float(c), x_le=float(x), airfoil=airfoil) for a, c, x in zip(y, chord, x_le)])


def _ellipse(aspect_ratio, tip=0.02, line=0.5, airfoil=CAMBERED):
    """Return an elliptic wing of semi-span 1 m. The line at the chord fraction *line* is straight.

    *tip* is the tip chord over the root chord.
    """
    y = np.sin(np.linspace(0.0, 0.5 * math.pi, 25))
    root = 8.0 / (math.pi * aspect_ratio)
    chord = root * np.maximum(np.sqrt(np.clip(1.0 - y * y, 0.0, None)), tip)
    return _wing(y, chord, line * (root - chord), airfoil)


def _round_tip(aspect_ratio, tip=0.02, sweep=0.0, airfoil=CAMBERED):
    """Return a wing of constant chord with a semicircular tip edge, semi-span 1 m."""
    root = 2.0 / aspect_ratio
    start = 1.0 - 0.5 * root
    angle = np.linspace(0.0, 0.5 * math.pi, 9)
    y = np.r_[0.0, start + 0.5 * root * np.sin(angle)]
    chord = root * np.maximum(np.r_[1.0, np.cos(angle)], tip)
    return _wing(y, chord, 0.5 * (root - chord) + y * math.tan(math.radians(sweep)), airfoil)


def _pointed(aspect_ratio, line):
    """Return a triangular half wing with almost no tip chord. The line at the chord fraction *line* is straight."""
    root = 4.0 / aspect_ratio
    return _wing([0.0, 1.0], [root, 1e-3 * root], [0.0, line * root * (1.0 - 1e-3)], CAMBERED)


def _superellipse(line, airfoil):
    """Return a wing of aspect ratio 12 with the chord (1 - y^4)^(1/4), semi-span 1 m and a tip chord of 0.01.

    The tip chord is relative to the root chord. The line at the chord fraction *line* is straight.
    """
    y = np.sin(np.linspace(0.0, 0.5 * math.pi, 37))
    shape = np.maximum(np.clip(1.0 - y**4, 0.0, None) ** 0.25, 0.01)
    chord = shape * (2.0 / 12.0 / np.sum(0.5 * (shape[1:] + shape[:-1]) * np.diff(y)))
    return _wing(y, chord, -line * chord, airfoil)


def _condition(alpha, beta=0.0, **more):
    return vt.FlightCondition(V_inf=V, alpha=math.radians(alpha), beta=math.radians(beta), **more)


def _solve(wing, alpha, beta=0.0, *, n_panels=20, solver="nonlinear", settings=None, **more):
    """Return the result of one case. The mesh notes of these coarse wings are not a part of the tests."""
    settings = LLTSettings(solver_type=solver, n_panels=n_panels, **(settings or {}))
    return vt.analyze(wing, _condition(alpha, beta, **more), settings)


def _inflow_strips(result):
    """Return the number of strips whose trailing edge lets the stream in (their wake lies over the wing)."""
    lattice = result.details["lattice"]
    edge = lattice.te_right - lattice.te_left
    return int(np.sum(np.cross(edge, lattice.normal) @ result.details["wake_dir"] <= 0.0))


def _check_against_the_linear_line(wing, alpha, beta=0.0, tolerance=0.006, **more):
    """The nonlinear solver converges, and a linear section gives the loads of the linear solver at small angles."""
    result = _solve(wing, alpha, beta, **more)
    linear = _solve(wing, alpha, beta, solver="linear", **more)
    assert result.converged, result.residual_history[-3:]
    assert result.totals.CL == pytest.approx(linear.totals.CL, rel=tolerance)
    assert result.totals.CDi == pytest.approx(linear.totals.CDi, rel=4.0 * tolerance)
    return result


pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

#: Wings with round tips. The ellipses have a straight line at the half chord, the quarter chord or the trailing edge.
SHAPES = {
    "ellipse 2": lambda airfoil=CAMBERED: _ellipse(2.0, airfoil=airfoil),
    "ellipse 4": lambda airfoil=CAMBERED: _ellipse(4.0, airfoil=airfoil),
    "ellipse 8": lambda airfoil=CAMBERED: _ellipse(8.0, 0.005, airfoil=airfoil),
    "ellipse 20": lambda airfoil=CAMBERED: _ellipse(20.0, 0.005, airfoil=airfoil),
    "ellipse 4, quarter chord": lambda airfoil=CAMBERED: _ellipse(4.0, line=0.25, airfoil=airfoil),
    "ellipse 4, trailing edge": lambda airfoil=CAMBERED: _ellipse(4.0, line=1.0, airfoil=airfoil),
    "round 4": lambda airfoil=CAMBERED: _round_tip(4.0, airfoil=airfoil),
    "round 8": lambda airfoil=CAMBERED: _round_tip(8.0, airfoil=airfoil),
    "round 16": lambda airfoil=CAMBERED: _round_tip(16.0, 0.005, airfoil=airfoil),
    "round 8, swept": lambda airfoil=CAMBERED: _round_tip(8.0, sweep=30.0, airfoil=airfoil),
}


# ------------------------------------------------------------------------------------------------------- cause
def _system(wing, alpha, n_panels=20, beta=0.0, h=None):
    """Return the lattice, the condition, the ground plane, the unknown map and the velocity tensor of one case."""
    aircraft = vt.Aircraft(surfaces=[wing])
    aircraft.compute_reference_values()
    condition = _condition(alpha, beta, h=h)
    ref_point = aircraft.moment_reference()
    lattice = make_solver("nonlinear").build(
        aircraft, LLTSettings(solver_type="nonlinear", n_panels=n_panels), condition, None, ref_point)
    ground = None if h is None else ground_plane_from_condition(lattice, condition, ref_point)
    umap = core._unknown_map(lattice, condition, ground, True)
    wake = freestream_direction(condition.alpha, condition.beta)
    tensor, = core.llt_velocity_tensors(lattice, umap, wake[None, :], [ground])
    return lattice, condition, ground, umap, tensor


def test_the_own_tip_leg_reverses_the_chordwise_speed():
    """The full relation has no solution, because the outer leg of the tip strip passes over its own section point.

    This leg leaves the wing upstream of the section point. The sweep turns its
    spanwise velocity into a chordwise speed below zero, on the tip strip only.
    """
    lattice, condition, _, umap, tensor = _system(_ellipse(4.0), 8.0)
    _, _, info = core.solve_llt_nonlinear(lattice, condition, Vt=tensor)
    assert not info.converged
    tip = umap.n - 1
    strip = umap.unknown_panels[tip]
    data = core._llt_strip_data(lattice, umap)
    assert lattice.b_te[strip, 0] < data["section"][tip, 0]
    g = core.linear_llt_from_tensor(lattice, condition, umap, tensor)
    induced = np.einsum("ijk,j->ik", tensor, g)
    onset = V * freestream_direction(condition.alpha, 0.0)
    speed = np.sum((onset + induced) * data["axis"], axis=1) / V
    assert speed[tip] < -0.5 and speed[:tip].min() > 0.9
    # The leg of the strip itself makes almost all of the spanwise velocity.
    assert tensor[tip, tip, 1] * g[tip] == pytest.approx(induced[tip, 1], rel=0.05)
    np.testing.assert_array_equal(
        core._llt_onset_speed_strips(lattice, condition, umap, tensor, g), np.arange(umap.n) == tip)


# ------------------------------------------------------------------------------------------------- convergence
@pytest.mark.parametrize("alpha", [4.0, 8.0, 12.0])
@pytest.mark.parametrize("shape", SHAPES)
def test_round_tips_converge_without_sideslip(shape, alpha):
    """Attached flow with a linear section: every mesh converges to the loads of the linear lifting line."""
    wing = SHAPES[shape]()
    for n_panels in (10, 20, 40):
        _check_against_the_linear_line(wing, alpha, n_panels=n_panels, tolerance=0.01)


def test_a_state_near_the_wing_tip_keeps_the_linear_lift():
    """The lift of an elliptic wing at 8 deg is that of the linear solver, not 45 % less."""
    result = _solve(_ellipse(4.0, airfoil=vt.LinearAirfoil()), 8.0)
    linear = _solve(_ellipse(4.0, airfoil=vt.LinearAirfoil()), 8.0, solver="linear")
    assert result.converged and result.iterations <= 3
    assert result.totals.CL == pytest.approx(linear.totals.CL, rel=2e-3)
    assert result.totals.trust.rating == linear.totals.trust.rating == "LOW"
    assert np.max(np.abs(result.spanwise[0].alpha_eff - linear.spanwise[0].alpha_eff)) < math.radians(0.6)


@pytest.mark.parametrize("polar", ["linear", "stall"])
@pytest.mark.parametrize("shape", SHAPES)
def test_round_tips_converge_in_sideslip(shape, polar):
    """The same in sideslip up to 20 deg, on the meshes where no wake lies over the wing."""
    wing = SHAPES[shape](CAMBERED if polar == "linear" else _stall_polar())
    checked = 0
    for beta in (3.0, 5.0, 10.0, 20.0):
        for n_panels in (10, 20, 40):
            for alpha in (4.0, 10.0):
                result = _solve(wing, alpha, beta, n_panels=n_panels)
                if not _inflow_strips(result):
                    checked += 1
                    assert result.converged, (beta, n_panels, alpha)
    assert checked >= 4


@pytest.mark.parametrize("line", [0.0, 0.25, 0.5, 1.0])
@pytest.mark.parametrize("aspect_ratio", [2.0, 6.0])
def test_pointed_tips_converge(aspect_ratio, line):
    """A straight taper to a point, with sweep forward or aft."""
    for alpha in (4.0, 12.0):
        _check_against_the_linear_line(_pointed(aspect_ratio, line), alpha, tolerance=0.01)


@pytest.mark.parametrize("shape", SHAPES)
def test_round_tips_converge_with_a_stalling_polar(shape):
    """A tabulated polar with a steep stall: attached flow, and the first tip strips past the maximum lift."""
    wing = SHAPES[shape](_stall_polar())
    for n_panels in (10, 20, 40):
        for alpha in (4.0, 8.0, 12.0):
            result = _solve(wing, alpha, n_panels=n_panels)
            assert result.converged, (n_panels, alpha)


@pytest.mark.parametrize("clearance", [1.2, 2.5])
@pytest.mark.parametrize("shape", ["ellipse 4", "ellipse 8", "round 8"])
def test_round_tips_converge_near_the_ground(shape, clearance):
    """Ground images: the main part of the wing keeps the full section relation, so the lift agrees with the lattice."""
    wing = SHAPES[shape]()
    chord = max(section.chord for section in wing.sections)
    last = 0
    for n_panels in (20, 40):
        for alpha in (4.0, 8.0):
            h = (clearance + 0.75 * math.sin(math.radians(alpha))) * chord
            free, near = (_solve(wing, alpha, n_panels=n_panels, **more) for more in ({}, {"h": h}))
            assert free.converged and near.converged
            last += "onset_speed_strips" in near.details
            lattice = [_solve(wing, alpha, n_panels=20, solver="vlm", settings={}, **more).totals.CL
                       for more in ({}, {"h": h})]
            increment = near.totals.CL - free.totals.CL - (lattice[1] - lattice[0])
            assert abs(increment) < 0.025 * free.totals.CL
    assert last


@pytest.mark.parametrize("rates", [{"p": 3.0}, {"r": 1.5}, {"p": -2.0, "q": 0.5, "r": 1.0}])
def test_round_tips_converge_with_body_rates(rates):
    """The chordwise speed of a strip is that of its own onset, with the rotation."""
    result = _solve(_round_tip(8.0), 8.0, **rates)
    assert result.converged and len(result.details["onset_speed_strips"])


def test_the_strips_of_a_case_with_body_rates_use_the_free_stream_of_each_strip():
    """A yaw and a roll rate change the chordwise speed along the span: the rule takes the speed of each strip.

    With the speed without the rotation, the strip at the other tip (strip 0)
    would take the free-stream speed too.
    """
    result = _solve(SHAPES["round 8"](), 8.0, n_panels=10, p=3.0, r=2.0)
    assert result.converged
    np.testing.assert_array_equal(result.details["onset_speed_strips"], [19])


# ---------------------------------------------------------------------------------------------- the last solve
def test_the_solution_satisfies_the_relation():
    """The marked strips have the chordwise speed ``U . a``. The other strips have the full relation."""
    polar = _stall_polar()
    lattice, condition, _, umap, tensor = _system(_round_tip(8.0, airfoil=polar), 8.0, n_panels=40)
    gamma, alpha, info = make_solver("nonlinear").solve_circulation(
        lattice, condition, LLTSettings(solver_type="nonlinear", tolerance=1e-12), None)
    assert info.converged
    half = umap.unknown_panels
    marked = np.isin(half, info.onset_speed_strips)
    assert 0 < marked.sum() < 5
    onset = np.tile(V * freestream_direction(condition.alpha, 0.0), (umap.n, 1))
    local = onset + np.einsum("ijk,j->ik", tensor, gamma[half])
    data = core._llt_strip_data(lattice, umap)
    normal = np.sum(local * data["normal"], axis=1)
    chordwise = np.where(marked, np.sum(onset * data["chord_dir"], axis=1), np.sum(local * data["axis"], axis=1))
    np.testing.assert_allclose(alpha[half], np.arctan2(normal, chordwise), rtol=1e-12)
    lift = np.asarray(polar.Cl(alpha[half]))
    np.testing.assert_allclose(gamma[half], 0.5 * data["chord"] * np.hypot(normal, chordwise) * lift, rtol=1e-9)
    # The marks are symmetric, and they hold the strips of both halves.
    np.testing.assert_array_equal(np.sort(lattice.strip_mirror[info.onset_speed_strips]), info.onset_speed_strips)


@pytest.mark.parametrize("beta", [0.0, 3.0])
@pytest.mark.parametrize("polar", ["linear", "stall"])
def test_low_memory_solve_has_the_same_bits(polar, beta, monkeypatch):
    """The blockwise solve gives the bits of the full-tensor solve, also with the strip rule and its strip steps."""
    monkeypatch.setattr(core, "_LLT_BLOCK_ROWS", 7)
    wing = SHAPES["round 16"](CAMBERED if polar == "linear" else _stall_polar())
    full, blocks = (_solve(wing, 14.0, beta, settings={"nonlinear_low_memory": low}) for low in (False, True))
    assert full.converged and full.details["onset_speed_strips"].size
    assert full.residual_history == blocks.residual_history
    # A strip step can raise the residual. Newton's method alone never does.
    assert (polar == "stall") == bool(np.any(np.diff(full.residual_history) > 0.0))
    np.testing.assert_array_equal(full.details["gamma"], blocks.details["gamma"])
    np.testing.assert_array_equal(full.details["onset_speed_strips"], blocks.details["onset_speed_strips"])
    assert full.totals.CDi == blocks.totals.CDi


def test_a_strip_at_its_maximum_lift_does_not_stop_the_solve():
    """A tip strip with a low chordwise speed in sideslip is past its maximum lift: only the strip steps find this state."""
    wing = _ellipse(20.0, 0.005, 0.5, _stall_polar())
    lattice, condition, _, umap, tensor = _system(wing, 8.0, n_panels=80, beta=5.0)
    starts = [None] + [f * core.solve_llt_linear(lattice, condition)[0] for f in (0.85, 0.7, 0.55, 1.15)]
    assert not any(core.solve_llt_nonlinear(lattice, condition, Vt=tensor, gamma0=g)[2].converged for g in starts)
    result = _solve(wing, 8.0, 5.0, n_panels=80)
    assert result.converged
    # All strips have the full relation, so the result has an empty record and no note.
    assert result.details["onset_speed_strips"].size == 0
    assert not any("Section relation" in note for note in result.details["notes"])
    assert any(note.endswith(STEP_NOTE) for note in result.details["notes"])
    # The strip is past its maximum lift, and the rating says so.
    assert np.max(result.spanwise[0].alpha_eff) > math.radians(14.0)
    assert result.totals.trust.rating in ("LOW", "UNRELIABLE")
    assert any("1 of 160 strips are past the stall" in text for text in result.totals.trust.warnings)


def test_a_state_can_need_more_than_one_strip_step():
    """Past the maximum lift, the tip strips of this wing need two strip steps, one after the other."""
    lattice, condition, _, _, _ = _system(SHAPES["round 8, swept"](_stall_polar()), 16.0, n_panels=10, beta=5.0)
    info = make_solver("nonlinear").solve_circulation(
        lattice, condition, LLTSettings(solver_type="nonlinear"), None)[2]
    assert info.converged and info.strip_steps >= 2


def test_own_circulation_is_the_nearest_solution_of_one_strip():
    """The strip step solves the equation of one strip and does not take the jump of the angle for a solution."""
    polar = _stall_polar()

    def lift(alpha):
        return np.asarray(polar.Cl(alpha))

    def residual(x, g, flow, own, chord):
        n, s = flow[0] + own[0] * (x - g), flow[1] + own[1] * (x - g)
        return 2.0 * x - chord * math.hypot(n, s) * float(lift(np.array([math.atan2(n, s)]))[0])

    # A strip near its maximum lift, whose self-induced downwash is strong.
    for flow in ((7.0, 30.0), (9.0, 30.0), (2.0, 30.0), (-3.0, 20.0)):
        for own in ((-40.0, 0.0), (-40.0, -5.0), (-3.0, 0.0)):
            x = core._own_circulation(0.4, flow, own, 0.05, lift)
            assert abs(residual(x, 0.4, flow, own, 0.05)) < 1e-6
            nearer = np.linspace(0.4, 0.4 + 0.999 * (x - 0.4), 400)
            values = [residual(y, 0.4, flow, own, 0.05) for y in nearer]
            assert min(values) > 0.0 or max(values) < 0.0
    # This strip has three solutions. The start selects the stalled one or the attached one.
    for start, angle in ((0.4, 19.8), (0.85, 9.7)):
        normal = 13.0 - 20.0 * (start - 0.4)
        x = core._own_circulation(start, (normal, 30.0), (-20.0, 0.0), 0.05, lift)
        assert math.degrees(math.atan2(normal - 20.0 * (x - start), 30.0)) == pytest.approx(angle, abs=0.1)
    # The linear section of a strip with a negative chordwise speed has only the jump over 180 deg.
    slope = 2.0 * math.pi
    assert core._own_circulation(0.24, (0.1, -25.0), (-208.0, -250.0), 0.03, lambda alpha: slope * alpha) is None
    assert core._own_circulation(0.4, (7.0, 30.0), (0.0, 0.0), 0.05, lift) is None


def test_a_failed_last_solve_adds_the_strips_of_its_last_state():
    """The tip strip changes the speed at its neighbour, so the linear solution alone does not show both strips."""
    wing = SHAPES["round 16"]()
    lattice, condition, _, umap, tensor = _system(wing, 4.0, n_panels=40, beta=5.0)
    linear = core.linear_llt_from_tensor(lattice, condition, umap, tensor)
    first = core._llt_onset_speed_strips(lattice, condition, umap, tensor, linear)
    gamma, _, info = core.solve_llt_nonlinear(lattice, condition, Vt=tensor, _onset_strips=first)
    assert not info.converged
    second = core._llt_onset_speed_strips(lattice, condition, umap, tensor, gamma, known=first)
    assert np.all(second[first]) and second.sum() == first.sum() + 1
    # The known strips stay, also when the new state does not show them.
    kept = core._llt_onset_speed_strips(lattice, condition, umap, tensor, np.zeros(umap.n), known=first)
    np.testing.assert_array_equal(kept, first)
    result = _solve(wing, 4.0, 5.0, n_panels=40)
    assert result.converged
    np.testing.assert_array_equal(result.details["onset_speed_strips"], np.flatnonzero(second))


def test_the_converged_state_of_the_last_solve_is_tested_too():
    """The linear solution can miss a strip. The converged state shows it, and the solve runs again with it."""
    lattice, condition, _, umap, tensor = _system(SHAPES["ellipse 2"](), 8.0, beta=3.0)
    gamma, _, info = make_solver("nonlinear").solve_circulation(
        lattice, condition, LLTSettings(solver_type="nonlinear"), None)
    assert info.converged and info.onset_speed_strips is not None
    linear = core.linear_llt_from_tensor(lattice, condition, umap, tensor)
    first = core._llt_onset_speed_strips(lattice, condition, umap, tensor, linear)
    marked = np.isin(umap.unknown_panels, info.onset_speed_strips)
    assert marked.sum() > first.sum()
    # At the final state, no strip with the full relation meets the rule.
    again = core._llt_onset_speed_strips(lattice, condition, umap, tensor, gamma[umap.unknown_panels], known=marked)
    np.testing.assert_array_equal(again, marked)


def test_a_large_part_of_the_wing_does_not_take_the_onset_speed(monkeypatch):
    """Above the area limit there is no last solve: the result stays without convergence."""
    wing = _ellipse(4.0)
    assert _solve(wing, 8.0).converged
    monkeypatch.setattr(core, "_ONSET_SPEED_AREA_LIMIT", 1e-5)
    result = _solve(wing, 8.0)
    assert not result.converged and result.totals.trust.rating == "UNRELIABLE"
    assert "onset_speed_strips" not in result.details


def test_strips_of_a_few_percent_of_the_area_take_the_free_stream_speed():
    """The area limit is 5 % of a surface. A wing of aspect ratio 1 needs strips with more than 1 % of it."""
    result = _solve(_ellipse(1.0), 12.0, n_panels=8)
    assert result.converged
    strips, lattice = result.details["onset_speed_strips"], result.details["lattice"]
    assert 0.01 < np.sum(lattice.area[strips]) / np.sum(lattice.area) < 0.05


def test_the_result_names_the_strips():
    """A note and ``details["onset_speed_strips"]`` give the strips, and a result without such strips has neither."""
    with warnings.catch_warnings(record=True) as issued:
        warnings.simplefilter("always")
        result = _solve(_ellipse(4.0), 8.0)
    # It is a note of the result, not a run-time warning.
    assert not any("Section relation" in str(item.message) for item in issued)
    np.testing.assert_array_equal(result.details["onset_speed_strips"], [0, 39])
    note, = (note for note in result.details["notes"] if note.startswith("Section relation"))
    lattice = result.details["lattice"]
    share = 100.0 * np.sum(lattice.area[[0, 39]]) / np.sum(lattice.area)
    assert "2 of 40 strips" in note and f"({share:.2g} % of the area)" in note
    assert note in result.totals.trust.warnings
    # No strip step: the strips with the onset speed explain the state.
    assert not any(note.startswith(SOLVE_NOTE) for note in result.details["notes"])
    first = _solve(_ellipse(4.0), 2.0)
    assert first.converged and "onset_speed_strips" not in first.details
    assert not any(note.startswith("Section relation") for note in first.details["notes"])


def test_a_state_of_the_strip_steps_has_a_note():
    """A noisy table stops the usual solves. A state that a strip step finds has a note, also without a mark."""
    wing = _wing([0.0, 1.0], [1.0 / 3.0, 1.0 / 3.0], [0.0, 0.0], _noisy_polar())
    with warnings.catch_warnings(record=True) as issued:
        warnings.simplefilter("always")
        result = _solve(wing, 3.0, n_panels=12)
    assert result.converged and result.details["onset_speed_strips"].size == 0
    note, = (note for note in result.details["notes"] if note.startswith(SOLVE_NOTE))
    assert note.endswith(STEP_NOTE) and note in result.totals.trust.warnings
    assert not any(SOLVE_NOTE in str(item.message) for item in issued)


def test_a_state_with_marks_and_strip_steps_has_both_notes():
    """A tip strip past its maximum lift needs a strip step also with the onset speed."""
    result = _solve(SHAPES["round 16"](_stall_polar()), 14.0)
    assert result.converged and result.details["onset_speed_strips"].size
    notes = result.details["notes"]
    assert any(note.startswith("Section relation") for note in notes)
    assert any(note.startswith(SOLVE_NOTE) and note.endswith(STEP_NOTE) for note in notes)



# -------------------------------------------------------------------------------- the rule from the first solve on
#: Wings with round tips whose first solve reached a false state: shape, section, strips per semi-span and angle of
#: attack [deg]. The section angle at a tip strip was up to 180 deg, where the linear solver gives a few degrees.
FALSE_STATES = [("ellipse 8", "linear", 40, 4.0), ("round 16", "linear", 20, 4.0), ("ellipse 8", "stall", 40, 8.0),
                ("round 8", "stall", 20, 4.0), ("ellipse 2", "stall", 40, 12.0)]


@pytest.mark.parametrize("shape, polar, n_panels, alpha", FALSE_STATES)
def test_the_rule_acts_from_the_first_solve(shape, polar, n_panels, alpha):
    """The section angles are those of the linear solver, not a false angle at a tip strip.

    The full relation of all strips converged to the false state, so no last
    solve ran. The lift agrees with the linear solver. It is not farther from
    the lattice than the lift of the linear solver (at aspect ratio 2, the
    lifting lines are more than 3 % below the lattice).
    """
    wing = SHAPES[shape](CAMBERED if polar == "linear" else _stall_polar())
    result = _solve(wing, alpha, n_panels=n_panels)
    linear = _solve(wing, alpha, n_panels=n_panels, solver="linear")
    lattice = _solve(wing, alpha, n_panels=20, solver="vlm", settings={})
    assert result.converged and len(result.details["onset_speed_strips"])
    assert not any(note.startswith(SOLVE_NOTE) for note in result.details["notes"])
    difference = np.abs(result.spanwise[0].alpha_eff - linear.spanwise[0].alpha_eff)
    assert np.max(difference) < math.radians(2.0)
    assert result.totals.trust.rating == linear.totals.trust.rating == "LOW"
    assert result.totals.CL == pytest.approx(linear.totals.CL, rel=0.006)
    error, linear_error = (abs(value.totals.CL / lattice.totals.CL - 1.0) for value in (result, linear))
    assert error <= linear_error + 0.005


@pytest.mark.parametrize("shape", ["ellipse 4", "ellipse 8", "round 8"])
def test_the_lift_curve_has_no_step_where_strips_enter_the_rule(shape):
    """In steps of 0.05 deg, the lift and the induced drag stay smooth where the tip strips take the rule."""
    wing = SHAPES[shape]()
    results = [_solve(wing, float(alpha)) for alpha in np.arange(1.0, 5.001, 0.05)]
    marked = [len(result.details.get("onset_speed_strips", ())) for result in results]
    assert marked[0] == 0 and marked[-1] > 0
    for name, limit in (("CL", 1e-4), ("CDi", 1e-5)):
        values = np.array([getattr(result.totals, name) for result in results])
        assert np.max(np.abs(np.diff(values, 2))) < limit, name


def test_the_start_of_the_rule_solves_its_linear_relation():
    """With camber, the linear start has the chordwise speed of the free stream on the strips of the rule."""
    lattice, condition, _, umap, tensor = _system(_round_tip(8.0), 8.0, n_panels=40)
    linear = core.linear_llt_from_tensor(lattice, condition, umap, tensor)
    strips = core._llt_onset_speed_strips(lattice, condition, umap, tensor, linear)
    assert strips.any()
    g = core._llt_rule_start(lattice, condition, umap, tensor, strips)
    data = core._llt_strip_data(lattice, umap)
    onset = V * freestream_direction(condition.alpha, 0.0)
    local = onset + np.einsum("ijk,j->ik", tensor, g)
    chordwise = np.where(strips, data["chord_dir"] @ onset, np.sum(local * data["axis"], axis=1))
    lift = data["a0"] * (np.sum(local * data["normal"], axis=1) - data["alpha_L0"] * chordwise)
    np.testing.assert_allclose(2.0 * g / data["chord"], lift, rtol=1e-12, atol=1e-10)
    assert np.max(np.abs(g - linear)) > 1e-4 * np.max(np.abs(linear))


def _sweep_of(wing, alphas, beta, n_panels=40, hysteresis=False, **settings):
    """Return the sweep of one wing over the angles *alphas* [deg] with the sideslip *beta* [deg]."""
    aircraft = vt.Aircraft(surfaces=[wing])
    aircraft.compute_reference_values()
    settings = LLTSettings(solver_type="nonlinear", n_panels=n_panels, **settings)
    return make_solver("nonlinear").solve_sweep(aircraft, _condition(0.0, beta), settings, np.radians(alphas),
                                                hysteresis=hysteresis)


@pytest.mark.parametrize("seed", [0.0, 0.02])
@pytest.mark.parametrize("line, polar", [(0.25, _peak_polar), (0.5, _cambered_stall_polar)])
def test_a_sweep_gives_the_states_of_single_solves(line, polar, seed):
    """In attached flow with a stall table, each case of a sweep gives the state of its single solve.

    From the case before, a tip strip can reach a false state. At 2 deg the
    single solve has section angles up to 12 deg; from the case at 1 deg, the
    tip strip reaches 74 deg with the full relation (first wing) and 80 deg with
    the rule (second wing).
    """
    wing = _superellipse(line, polar())
    for alpha, result in zip([0.0, 1.0, 2.0], _sweep_of(wing, [0.0, 1.0, 2.0], 3.0, asymmetric_seed=seed)):
        single = _solve(wing, alpha, 3.0, n_panels=40, settings={"asymmetric_seed": seed})
        assert result.totals.trust.rating == single.totals.trust.rating
        assert result.totals.CL == pytest.approx(single.totals.CL, abs=1e-6)
        assert np.max(np.abs(result.spanwise[0].alpha_eff - single.spanwise[0].alpha_eff)) < math.radians(0.01)


def test_a_stall_of_the_wing_keeps_the_branch_of_the_case_before():
    """On a rectangular wing with a stall table, the down branch of a hysteresis sweep keeps its stall cells.

    Only a stall at the ends of the surfaces is compared with a single solve.
    The stall here reaches the middle of the wing.
    """
    rectangle = _wing([0.0, 1.0], [1.0 / 3.0, 1.0 / 3.0], [0.0, 0.0], _cambered_stall_polar())
    results = _sweep_of(rectangle, [9.0, 13.0, 17.0], 5.0, n_panels=20, hysteresis=True)
    assert [result.details["hysteresis"]["differ"] for result in results] == [True, True, False]
    assert results[0].details["hysteresis"]["other_result"].totals.CL < 0.8 * results[0].totals.CL


def test_a_seeded_start_takes_the_start_of_the_rule():
    """With camber and a small seed, the tip strips keep the section angles of the linear solver.

    From the seeded plain linear start, the solve with the rule reaches a false
    state of the tip strips, about 20 deg from the linear solver.
    """
    wing = SHAPES["round 8"](_cambered_stall_polar())
    result = _solve(wing, 8.0, n_panels=40, settings={"asymmetric_seed": 0.01})
    linear = _solve(wing, 8.0, n_panels=40, solver="linear")
    assert result.converged and result.totals.trust.rating == "LOW"
    assert np.max(np.abs(result.spanwise[0].alpha_eff - linear.spanwise[0].alpha_eff)) < math.radians(2.0)


@pytest.mark.parametrize("alpha", [16.0, -16.0])
def test_past_the_stall_the_full_relation_stays(monkeypatch, alpha):
    """When a strip without the rule is past its stall, the solver gives the solution of the full relation.

    At -16 deg the stall is that of the smallest lift of the table.
    """
    wing = SHAPES["ellipse 8"](_stall_polar())
    lattice, condition, _, umap, tensor = _system(wing, alpha)
    linear = core.linear_llt_from_tensor(lattice, condition, umap, tensor)
    assert core._llt_onset_speed_strips(lattice, condition, umap, tensor, linear).any()
    result = _solve(wing, alpha)
    assert result.converged and "onset_speed_strips" not in result.details
    assert any("past its stall. The solver used the full relation" in note for note in result.details["notes"])
    monkeypatch.setattr(nonlinear, "_rule_solve", lambda *args: None)
    alone = _solve(wing, alpha)
    np.testing.assert_array_equal(result.details["gamma"], alone.details["gamma"])
    assert not any("used the full relation" in note for note in alone.details["notes"])


@pytest.mark.parametrize("alpha", [19.0, 20.0])
def test_a_state_far_from_the_linear_line_is_no_solution(alpha):
    """A swept wing with round tips in sideslip reaches a state with a negative lift: it is not given as a solution.

    The linear solver gives a positive lift. The lift of a strip of this state
    differs from that of the linear solver by many times its largest value.
    """
    wing = _round_tip(12.0, tip=0.01, sweep=35.0, airfoil=vt.LinearAirfoil())
    with warnings.catch_warnings(record=True) as issued:
        warnings.simplefilter("always")
        result = _solve(wing, alpha, 14.0, n_panels=40)
    linear = _solve(wing, alpha, 14.0, n_panels=40, solver="linear")
    assert result.totals.CL < 0.0 < linear.totals.CL
    assert not result.converged and result.totals.trust.rating == "UNRELIABLE"
    note, = (note for note in result.details["notes"] if "no solution" in note)
    assert note.startswith(SOLVE_NOTE) and note in result.totals.trust.warnings
    assert any("NonlinearLLTSolver found no solution" in str(item.message) for item in issued)
    assert not any("did not converge in" in str(item.message) for item in issued)


def test_a_false_state_with_a_plausible_total_lift_is_no_solution():
    """At 18 deg the same wing reaches CL 1.0 (linear solver 1.3) with a strip lift 2.9 times that line: refused."""
    result = _solve(_round_tip(12.0, tip=0.01, sweep=35.0, airfoil=vt.LinearAirfoil()), 18.0, 14.0, n_panels=40)
    assert result.totals.CL > 0.0 and not result.converged
    assert any("no solution" in note for note in result.details["notes"])


def test_the_state_of_the_rule_stays_when_the_full_relation_fails():
    """Past the stall, the state of the rule stays when the solves with the full relation do not converge.

    The first solve with the rule does not converge here; a restart from a
    scaled start does.
    """
    result = _solve(SHAPES["ellipse 4"](_cambered_stall_polar()), 18.0)
    assert result.converged
    np.testing.assert_array_equal(result.details["onset_speed_strips"], [0, 39])


def test_the_solves_with_the_rule_start_from_its_linear_solution():
    """With camber, the start from the linear solution with the rule keeps an attached state (rating LOW).

    From the plain linear solution, the solve reaches a state past the stall.
    """
    result = _solve(SHAPES["ellipse 2"](_cambered_stall_polar()), 9.0, n_panels=10)
    assert result.converged and result.totals.trust.rating == "LOW"


def test_a_converged_state_of_the_full_relation_is_tested_too():
    """When the linear solution gives no strip, a converged state of the full relation is tested against the rule.

    Here the full relation converges to a false state with 22 deg at the tip
    strip; the test of this state takes the strip and gives 5 deg.
    """
    wing = SHAPES["ellipse 4, trailing edge"](_noisy_polar())
    lattice, condition, _, umap, tensor = _system(wing, -8.0, n_panels=10, beta=5.0)
    linear = core.linear_llt_from_tensor(lattice, condition, umap, tensor)
    assert not core._llt_onset_speed_strips(lattice, condition, umap, tensor, linear).any()
    result = _solve(wing, -8.0, 5.0, n_panels=10)
    assert result.converged and result.totals.trust.rating == "LOW"
    np.testing.assert_array_equal(result.details["onset_speed_strips"], [0])


def test_a_single_solve_past_the_stall_does_not_replace_the_case_before():
    """A single solve with a strip past its stall does not replace the state from the case before.

    At 13 deg both states stall near one tip (7 strips up to 28 deg, and 3
    strips up to 22 deg). The sweep keeps its state from 12 deg on.
    """
    wing = SHAPES["ellipse 20"](_stall_polar())
    result = _sweep_of(wing, [4.0, 8.0, 10.0, 12.0, 13.0], 5.0, n_panels=20)[-1]
    single = _solve(wing, 13.0, 5.0)
    assert np.degrees(np.max(np.abs(result.spanwise[0].alpha_eff))) > 25.0
    assert np.degrees(np.max(np.abs(single.spanwise[0].alpha_eff))) < 25.0


def test_a_state_far_past_the_stall_is_a_solution():
    """The lift can be far below that of the linear solver: the state stays a solution."""
    wing = SHAPES["round 8"](_stall_polar())
    result = _solve(wing, 25.0)
    linear = _solve(wing, 25.0, solver="linear")
    assert result.converged and result.totals.CL < 0.6 * linear.totals.CL
    assert len(result.details["onset_speed_strips"])
    assert not any("no solution" in note for note in result.details["notes"])


def test_the_distance_from_the_linear_line():
    """The largest difference of a strip circulation over the largest one of the linear line, with a floor."""
    lattice, condition, _, umap, _ = _system(_ellipse(4.0), 4.0)
    floor = 0.5 * V * np.max(core._llt_strip_data(lattice, umap)["chord"]) * 0.1
    g_linear = np.linspace(0.0, 2.0 * floor, umap.n)
    g = g_linear.copy()
    g[0] += 3.0 * floor
    assert core._llt_distance_from_linear(lattice, condition, umap, g, g_linear) == pytest.approx(1.5)
    zero = np.zeros(umap.n)
    assert core._llt_distance_from_linear(lattice, condition, umap, zero + floor, zero) == pytest.approx(1.0)


def test_a_linear_section_has_no_stall():
    """Only a table has a stall, so a linear section keeps the state of the rule at each angle."""
    lattice, condition, _, umap, tensor = _system(_ellipse(4.0), 8.0)
    strips = np.zeros(lattice.n_strips, dtype=bool)
    assert not core._llt_past_stall(lattice, np.full(lattice.n_strips, 1.5), np.flatnonzero(strips))
    lattice, *_ = _system(_ellipse(4.0, airfoil=_stall_polar()), 8.0)
    alpha = np.full(lattice.n_strips, math.radians(5.0))
    alpha[1] = math.radians(20.0)
    assert core._llt_past_stall(lattice, alpha, np.array([0]))
    assert not core._llt_past_stall(lattice, alpha, np.array([1]))


# ---------------------------------------------------------------------------------------------------------- GPU
@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["warp", "torch"])
@pytest.mark.parametrize("case", ["recheck", "camber", "past stall", "seeded", "continued", "far"])
def test_gpu_solves_the_rule_as_the_cpu(case, backend):
    """The GPU takes the strips of the rule, their recheck and the test past the stall as the CPU does.

    A state far from the linear line goes to the CPU, which refuses it.
    """
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    if backend == "warp" and not gpu.warp_available():
        pytest.skip("NVIDIA Warp is unavailable.")
    wing, alphas, beta, n_panels = {
        "recheck": (SHAPES["ellipse 2"](), [2.0, 8.0, 5.0], 3.0, 20),
        "camber": (SHAPES["round 8"](), [3.0, 6.0, 9.0], 0.0, 40),
        "past stall": (SHAPES["ellipse 2"](_stall_polar()), [16.0], 3.0, 40),
        "seeded": (SHAPES["round 8"](_cambered_stall_polar()), [6.0, 8.0], 0.0, 40),
        "continued": (_superellipse(0.25, _peak_polar()), [0.0, 1.0, 2.0], 3.0, 40),
        "far": (_round_tip(12.0, tip=0.01, sweep=35.0, airfoil=vt.LinearAirfoil()), [4.0, 19.0], 14.0, 40),
    }[case]
    aircraft = vt.Aircraft(surfaces=[wing])
    settings = LLTSettings(solver_type="nonlinear", n_panels=n_panels, tolerance=1e-10,
                           asymmetric_seed=0.01 if case == "seeded" else 0.0)
    old = gpu.get_device(), gpu._precision, gpu.get_kernel_backend()
    try:
        gpu.set_kernel_backend(backend)
        gpu.set_precision("float64")
        runs = []
        for device in ("cpu", "gpu"):
            gpu.set_device(device)
            runs.append(make_solver("nonlinear").solve_sweep(aircraft, _condition(0.0, beta), settings,
                                                             np.radians(alphas)))
    finally:
        gpu.set_device(old[0])
        gpu.set_precision(old[1])
        gpu.set_kernel_backend(old[2])
    devices = [result.details["dispatch"]["device"] for result in runs[1]]
    assert devices[0] == "gpu"
    if case != "far":
        assert devices == ["gpu"] * len(alphas)
    for cpu, cuda in zip(*runs):
        assert cpu.converged == cuda.converged
        np.testing.assert_array_equal(cpu.details.get("onset_speed_strips"), cuda.details.get("onset_speed_strips"))
        assert cpu.totals.trust.rating == cuda.totals.trust.rating
        relation = [[note for note in r.details["notes"] if note.startswith("Section relation")] for r in (cpu, cuda)]
        assert relation[0] == relation[1]
        for name in ("CL", "CDi", "Cm"):
            assert getattr(cuda.totals, name) == pytest.approx(getattr(cpu.totals, name), abs=1e-9)

# ----------------------------------------------------------------------------------------------- sweeps and batches
def _batch(wing, alphas, n_panels=20, continuation=True, h=None):
    """Return the results of one batch of angles [deg] in the given order."""
    aircraft = vt.Aircraft(surfaces=[wing])
    aircraft.compute_reference_values()
    settings = LLTSettings(solver_type="nonlinear", n_panels=n_panels)
    solver = make_solver("nonlinear")
    ref_point = aircraft.moment_reference()
    lattice = solver.build(aircraft, settings, _condition(alphas[0], h=h), None, ref_point)
    return solver.solve_batch(lattice, [_condition(a, h=h) for a in alphas], settings, aircraft.S_ref, aircraft.b_ref,
                              aircraft.c_ref, ref_point=ref_point, continuation=continuation)


def test_a_state_from_the_case_before_has_a_note():
    """Without a mark and a strip step, a sweep can reach a state only from the case before. It has a note."""
    wing = _wing([0.0, 1.0], [1.0 / 3.0, 1.0 / 3.0], [0.0, 0.0], _noisy_polar())
    first, second = _batch(wing, [3.0, 3.25], n_panels=12)
    assert first.converged and second.converged and second.details["onset_speed_strips"].size == 0
    note, = (note for note in second.details["notes"] if note.startswith(SOLVE_NOTE))
    assert note.endswith("found this state from the solution of the case before. The solution may not be unique.")


def test_a_sweep_keeps_the_path_of_the_other_cases():
    """A case without strips of the rule does not start from a state with them: it has the bits of a single solve."""
    wing = _ellipse(4.0)
    results = _batch(wing, [8.0, 2.0, 1.0])
    assert all(result.converged for result in results)
    assert "onset_speed_strips" in results[0].details and "onset_speed_strips" not in results[1].details
    single = _solve(wing, 2.0)
    np.testing.assert_array_equal(results[1].details["gamma"], single.details["gamma"])
    assert results[1].residual_history == single.residual_history
    # The next case continues from the case at 2 deg.
    assert results[2].residual_history[0] != _solve(wing, 1.0).residual_history[0]


@pytest.mark.parametrize("continuation", [False, True])
@pytest.mark.parametrize("polar", ["linear", "stall"])
def test_every_case_of_a_sweep_converges(polar, continuation):
    """A sweep over the limit of the full relation has a smooth lift curve in attached flow."""
    wing = _round_tip(8.0, airfoil=CAMBERED if polar == "linear" else _stall_polar())
    alphas = np.arange(0.0, 12.5, 0.5)
    results = _batch(wing, alphas, n_panels=40, continuation=continuation)
    assert all(result.converged for result in results)
    last = [float(a) for a, result in zip(alphas, results) if "onset_speed_strips" in result.details]
    assert 0 < len(last) < len(alphas)
    slope = np.diff([result.totals.CL for result in results])
    assert np.max(np.abs(np.diff(slope[:18]))) < 2e-3 * slope[0] / 0.5


def test_a_start_of_the_last_solve_is_used_only_there():
    """The start after a last solve has a tag, and the next last solve continues from it."""
    wing = _ellipse(4.0, airfoil=_stall_polar())
    lattice, condition, _, _, _ = _system(wing, 8.0)
    solver, settings = make_solver("nonlinear"), LLTSettings(solver_type="nonlinear")
    gamma, _, info = solver.solve_circulation(lattice, condition, settings, None)
    start = core._next_start(info, gamma)
    assert isinstance(start, core._LastSolveStart)
    again, _, repeat = solver.solve_circulation(lattice, condition, settings, None, gamma0=start)
    assert repeat.iterations == 0
    np.testing.assert_array_equal(again, gamma)
    # A case that the first solve converges ignores the tagged start.
    low = dataclasses.replace(condition, alpha=math.radians(4.0))
    a, b = (solver.solve_circulation(lattice, low, settings, None, gamma0=g) for g in (start, None))
    np.testing.assert_array_equal(a[0], b[0])
    assert a[2].residual_history == b[2].residual_history
    assert core._next_start(a[2], a[0]) is a[0]
    assert core._next_start(core.SolveInfo(converged=False), gamma) is None


def test_the_last_solve_also_starts_from_the_linear_solution():
    """A start that fails does not stop the case: the last solve then starts from the linear solution."""
    lattice, condition, _, _, _ = _system(_ellipse(4.0), 8.0)
    solver, settings = make_solver("nonlinear"), LLTSettings(solver_type="nonlinear")
    bad = np.full(lattice.n_panels, np.nan)
    results = [solver.solve_circulation(lattice, condition, settings, None, gamma0=start) for start in (None, bad)]
    assert all(info.converged and info.onset_speed_strips.size for _, _, info in results)
    np.testing.assert_array_equal(results[0][0], results[1][0])


def test_a_hysteresis_sweep_follows_both_branches():
    """The up branch and the down branch of a wing with round tips are continuations, also in the last solve."""
    settings = LLTSettings(solver_type="nonlinear", n_panels=20)
    aircraft = vt.Aircraft(surfaces=[_ellipse(4.0, airfoil=_stall_polar())])
    alphas = np.radians(np.arange(10.0, 25.0, 1.0))
    up = make_solver("nonlinear").solve_sweep(aircraft, _condition(0.0), settings, alphas, hysteresis=True)
    down = [result.details["hysteresis"]["other_result"] for result in up]
    assert all(result.converged and "onset_speed_strips" in result.details for result in up + down)
    assert up[-1].totals.CL == pytest.approx(down[-1].totals.CL, abs=1e-6)
    record = up[0].details["hysteresis"]
    assert record["start"] == "top" and len(record["differing_deg"]) > 3
    # The down branch is stalled below the maximum lift of the up branch.
    k = 7
    assert up[k].totals.CL > down[k].totals.CL + 0.2


def test_an_asymmetric_seed_reaches_the_last_solve():
    """The last solve starts from the seeded state, so a seed can select an asymmetric solution there too."""
    wing = _ellipse(4.0, airfoil=_stall_polar())
    results = [_solve(wing, 23.0, settings={"asymmetric_seed": seed}) for seed in (0.0, 0.3)]
    assert all(result.converged and "onset_speed_strips" in result.details for result in results)
    assert "asymmetry" in results[1].details and results[1].details["asymmetry"] > 0.05


def test_an_asymmetric_seed_reaches_the_last_solve_of_a_direct_call():
    """A direct solve of the circulation gives its seed also to the last solve."""
    lattice, condition, _, _, _ = _system(_ellipse(4.0, airfoil=_stall_polar()), 23.0)
    gamma, _, info = make_solver("nonlinear").solve_circulation(
        lattice, condition, LLTSettings(solver_type="nonlinear", asymmetric_seed=0.3), None)
    assert info.converged and info.onset_speed_strips is not None
    assert np.max(np.abs(gamma - gamma[lattice.strip_mirror])) > 0.05 * np.max(np.abs(gamma))


@pytest.mark.parametrize("path", ["batch", "sweep"])
def test_a_seeded_pass_keeps_the_path_of_the_other_cases(path):
    """A seeded case without strips after a state with strips starts from the seeded linear solution."""
    aircraft = vt.Aircraft(surfaces=[_ellipse(4.0)])
    aircraft.compute_reference_values()
    settings = LLTSettings(solver_type="nonlinear", n_panels=20, asymmetric_seed=0.1)
    solver, alphas = make_solver("nonlinear"), (8.0, 2.0)
    ref_point = aircraft.moment_reference()
    if path == "batch":
        lattice = solver.build(aircraft, settings, _condition(8.0), None, ref_point)
        results = solver.solve_batch(lattice, [_condition(a) for a in alphas], settings, aircraft.S_ref,
                                     aircraft.b_ref, aircraft.c_ref, ref_point=ref_point)
    else:
        results = solver.solve_sweep(aircraft, _condition(0.0), settings, np.radians(alphas))
    single = _solve(aircraft, 2.0, settings={"asymmetric_seed": 0.1})
    assert "onset_speed_strips" in results[0].details and "onset_speed_strips" not in results[1].details
    np.testing.assert_array_equal(results[1].details["gamma"], single.details["gamma"])
    assert results[1].residual_history == single.residual_history


def test_a_slender_body_in_ground_effect_keeps_the_last_solve():
    """The case-by-case path of bodies near the ground gives the strips and continues in the same way."""
    wing = _ellipse(4.0)
    width = [0.0, 0.10, 0.12, 0.12, 0.06, 0.0]
    body = SlenderBody(x=[-0.4, -0.2, 0.0, 0.4, 0.8, 1.0], width=width, height=width)
    aircraft = vt.Aircraft(surfaces=[wing], bodies=[body])
    aircraft.compute_reference_values()
    settings = LLTSettings(solver_type="nonlinear", n_panels=20)
    solver = make_solver("nonlinear")
    ref_point = aircraft.moment_reference()
    conditions = [_condition(a, h=1.2) for a in (8.0, 2.0)]
    lattice = solver.build(aircraft, settings, conditions[0], None, ref_point)
    results, (second,) = (solver.solve_batch(lattice, cases, settings, aircraft.S_ref, aircraft.b_ref, aircraft.c_ref,
                                             ref_point=ref_point) for cases in (conditions, conditions[1:]))
    assert all(result.converged for result in results)
    assert "onset_speed_strips" in results[0].details and "onset_speed_strips" not in results[1].details
    np.testing.assert_array_equal(results[1].details["gamma"], second.details["gamma"])
    assert results[1].residual_history == second.residual_history


# ---------------------------------------------------------------------------------------------------- gradients
@pytest.mark.parametrize("h", [None, 1.3])
def test_gradients_of_a_last_solve(h):
    """The adjoint uses the relation of the solve: it agrees with central differences of the solver."""
    pytest.importorskip("torch")
    old = gpu._precision
    gpu.set_precision("float64")
    try:
        wing = _round_tip(8.0, airfoil=CAMBERED)
        settings = LLTSettings(solver_type="nonlinear", n_panels=20, tolerance=1e-12)
        condition = _condition(8.0, 3.0, h=h)
        inputs = ("alpha", "beta") + (() if h is None else ("h",))
        gradient = vt.gradients(wing, condition, settings, wrt=inputs, outputs=("CL", "CDi", "Cl", "Cm"))
        result = vt.analyze(wing, condition, settings)
        strips = result.details["onset_speed_strips"]
        assert strips.size and any(str([int(s) for s in strips]) in note for note in gradient.notes)
        for name in inputs:
            step = 1e-5
            ends = [vt.analyze(wing, dataclasses.replace(condition, **{name: getattr(condition, name) + d}), settings)
                    for d in (step, -step)]
            for end in ends:
                np.testing.assert_array_equal(end.details["onset_speed_strips"], strips)
            for output in ("CL", "CDi", "Cl", "Cm"):
                difference = (getattr(ends[0].totals, output) - getattr(ends[1].totals, output)) / (2.0 * step)
                assert gradient.jacobian[output][name] == pytest.approx(difference, rel=2e-6, abs=2e-8), (output, name)
        check = vt.check_gradients(wing, condition, settings, wrt=("nodes",), outputs=("CL", "Cm"))
        assert check["pass"], check["reasons"]
    finally:
        gpu.set_precision(old)


def test_the_scale_of_the_gradient_check_holds_the_onset_speed():
    """The magnitude of the terms of a row includes the chordwise speed of its onset.

    The backward-error check of the gradients divides by this magnitude. The
    normal of a flat wing has one component, so the sum of the terms has a
    closed form there.
    """
    pytest.importorskip("torch")
    from ventorum.sensitivity import adjoint

    condition = _condition(8.0)
    prep = adjoint._prepare_case(_ellipse(4.0), condition, LLTSettings(solver_type="nonlinear", n_panels=20), "body",
                                 ("alpha",), ("CL",))
    matrix, _, g, terms = (x.cpu().numpy() for x in adjoint.float64_check_system(prep, with_terms=True))
    marked = prep["model"].b["onset_strips"].cpu().numpy()
    strip = prep["model"].b["strip_of_unknown"].cpu().numpy()
    result, lattice = prep["result"], prep["lattice"]
    angle = np.concatenate([surface.alpha_eff for surface in result.spanwise])[strip][marked]
    chordwise = V * math.cos(condition.alpha)
    speed, normal = chordwise / np.cos(angle), chordwise * np.abs(np.tan(angle))
    a0, zero_lift = CAMBERED.a0, abs(CAMBERED.alpha_L0)
    expected = (np.abs(matrix) @ np.abs(g) + 2.0 * np.abs(g))[marked] + lattice.chord[strip][marked] * (
        speed * a0 * np.abs(angle + zero_lift) + a0 * (2.0 * chordwise * normal / speed + speed * zero_lift))
    assert marked.sum() == 1
    np.testing.assert_allclose(terms[marked], expected, rtol=1e-6)


# ---------------------------------------------------------------------------------------------------------- GPU
@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["warp", "torch"])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_gpu_batch_gives_the_cases_of_the_last_solve_to_the_cpu(precision, backend):
    """The GPU solves cases with the strips of the rule; the CPU takes the cases that need its last solve.

    Both give the strips, ratings and loads of a CPU sweep.
    """
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    if backend == "warp" and not gpu.warp_available():
        pytest.skip("NVIDIA Warp is unavailable.")
    aircraft = vt.Aircraft(surfaces=[_ellipse(4.0, airfoil=_stall_polar())])
    settings = LLTSettings(solver_type="nonlinear", n_panels=20, tolerance=1e-10)
    alphas = np.radians([2.0, 8.0, 14.0, 16.0, 18.0, 3.0])
    old = gpu.get_device(), gpu._precision, gpu.get_kernel_backend()
    try:
        gpu.set_kernel_backend(backend)
        gpu.set_precision(precision)
        runs = []
        for device in ("cpu", "gpu"):
            gpu.set_device(device)
            runs.append(make_solver("nonlinear").solve_sweep(aircraft, _condition(0.0), settings, alphas))
        single = vt.analyze(aircraft, _condition(8.0), settings)
    finally:
        gpu.set_device(old[0])
        gpu.set_precision(old[1])
        gpu.set_kernel_backend(old[2])
    tolerance = 2e-5 if precision == "float32" else 1e-9
    devices = [result.details["dispatch"]["device"] for result in runs[1]]
    assert devices[:2] == ["gpu", "gpu"] and set(devices[2:]) == {"cpu"}
    assert "onset_speed_strips" in runs[1][1].details
    # The last case follows a case that the CPU solves. The CPU solves it on both paths, from the same start.
    assert runs[0][5].residual_history == runs[1][5].residual_history
    for cpu, cuda in zip(*runs):
        assert cpu.converged and cuda.converged
        np.testing.assert_array_equal(cpu.details.get("onset_speed_strips"), cuda.details.get("onset_speed_strips"))
        assert cpu.totals.trust.rating == cuda.totals.trust.rating
        for name in ("CL", "CDi", "Cm"):
            assert getattr(cuda.totals, name) == pytest.approx(getattr(cpu.totals, name), abs=tolerance * cpu.totals.CL)
    assert single.converged and single.details["dispatch"]["device"] == "gpu"
    np.testing.assert_array_equal(single.details["onset_speed_strips"], runs[0][1].details["onset_speed_strips"])
    assert single.totals.CL == pytest.approx(runs[0][1].totals.CL, rel=tolerance)


@pytest.mark.gpu
def test_the_gpu_does_not_start_from_a_last_solve(monkeypatch):
    """A case without strips of the rule starts from the linear solution after a state with them, on the GPU too.

    The same holds for a single GPU solve and for a part of a divided GPU sweep.
    """
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    from ventorum.gpu import memory, pipeline
    from ventorum.utils import validation

    monkeypatch.setattr(gpu, "_device", "gpu")
    monkeypatch.setattr(gpu, "_precision", "float64")
    aircraft = vt.Aircraft(surfaces=[_ellipse(4.0)])
    aircraft.compute_reference_values()
    settings = LLTSettings(solver_type="nonlinear", n_panels=20)
    solver, ref_point = make_solver("nonlinear"), aircraft.moment_reference()
    lattice = solver.build(aircraft, settings, _condition(4.0), None, ref_point)

    def solve(alpha, start=None):
        return solver.solve_lattice(lattice, _condition(alpha), settings, aircraft.S_ref, aircraft.b_ref,
                                    aircraft.c_ref, ref_point=ref_point, gamma0=start)

    first, plain = solve(8.0), solve(2.0)
    assert "onset_speed_strips" in first.details and plain.details["dispatch"]["device"] == "gpu"
    assert "onset_speed_strips" not in plain.details
    tagged = np.asarray(first.details["gamma"]).view(core._LastSolveStart)
    assert solve(2.0, tagged).residual_history == plain.residual_history
    # The solve with the rule of the same angle takes the start.
    assert solve(8.0, tagged).iterations == 0

    group = pipeline._solve_group

    def small_groups(solver, lattice, conditions, *args, **kwargs):
        if len(conditions) > 2:
            raise memory.DeviceMemoryShort("The test system", 2**20, 2**19, "cuda:0")
        return group(solver, lattice, conditions, *args, **kwargs)

    monkeypatch.setattr(pipeline, "_solve_group", small_groups)
    monkeypatch.setattr(validation, "gpu_part_cases", lambda n, solver, *, cases, **kwargs: 2)
    parts = solver.solve_sweep(aircraft, _condition(0.0), settings, np.radians([3.0, 8.0, 2.0, 1.0]))
    assert all(result.converged for result in parts) and "onset_speed_strips" in parts[1].details
    assert "in 2 parts" in parts[2].details["dispatch"]["reason"]
    assert parts[2].residual_history == plain.residual_history
