"""Check wake outflow at a curved trailing edge and core clearance."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero.system import wake_direction
from ventorum.aero.vortex import _check_wake_outflow
from ventorum.core.errors import ValidityError
from ventorum.geometry.lattice import build_lattice
from ventorum.solvers import lattice_base
from ventorum.solvers.vlm_settings import VLMSettings


def _wing(span=0.6, curved=True):
    """Make a rectangular wing with an optional elliptic end at each tip [m]."""
    stations = [0., 1.]
    if curved:
        stations = np.r_[0., 0.75 + 0.25 * np.sin(np.linspace(0, np.pi / 2, 13))]
    sections = []
    for eta in stations:
        chord = 1.0
        if curved:
            chord = np.sqrt(max(0., 1. - max(0., 4. * eta - 3.) ** 2)) * 0.98 + 0.02
        sections.append(vt.WingSection(eta, chord, x_le=0.4 * (1. - chord), shape="2412",
                                       airfoil=vt.LinearAirfoil(a0=6.5, alpha_L0=-0.035)))
    return vt.Aircraft(surfaces=[vt.LiftingSurface("Wing", semi_span=span, sections=sections)])


def _flow(beta=18., mach=None):
    return vt.FlightCondition(V_inf=32., alpha=np.radians(8.), beta=np.radians(beta), mach=mach)


def _settings(n, fixed=False, wake="freestream"):
    return VLMSettings(solver_type="vlm", n_panels=n, spacing="uniform", n_chord=4,
                       fixed_control_points=fixed, wake_alignment=wake)


def _rounded_wing(kind):
    """Make a quarter-chord ellipse or a circular tip on a rectangular wing [m]."""
    if kind.startswith("ellipse"):
        span, count = (2.5, 41) if kind == "ellipse5" else (3.5, 81)
        theta = np.linspace(0., np.pi / 2, count)
        eta = np.sin(theta)
        chord = np.maximum(0.01, 0.636 * np.cos(theta))
        le = 0.25 * (0.636 - chord)
    else:
        span = 3.
        theta = np.linspace(0., np.pi / 2, 20 if kind == "round20" else 10)
        eta = np.r_[0., 0.9 + 0.1 * np.sin(theta)]
        chord = np.r_[1., 0.4 + 0.6 * np.cos(theta)]
        le = (1. - chord) * (0. if kind == "trailing" else 0.5)
    polar = vt.LinearAirfoil(a0=6.5, alpha_L0=-0.07)
    sections = [vt.WingSection(y, c, x_le=x, shape="4412", airfoil=polar)
                for y, c, x in zip(eta, chord, le, strict=True)]
    return vt.Aircraft(surfaces=[vt.LiftingSurface("Wing", semi_span=span, sections=sections)])


def _solve_and_rate_wake(ac, flow, settings):
    """Rate the same loads and wake again without the sideslip limit."""
    # A wake over the surface that sheds it is an input of the private entry only.
    names = ("evaluate_aerodynamic_trust", "_evaluate_aerodynamic_trust_case")
    entries = {name: getattr(lattice_base, name) for name in names}
    with (patch.object(lattice_base, names[0], wraps=entries[names[0]]) as public,
          patch.object(lattice_base, names[1], wraps=entries[names[1]]) as private):
        result = vt.analyze(ac, flow, settings)
    assert public.call_count + private.call_count == 1
    call, evaluate = (public, entries[names[0]]) if public.call_count else (private, entries[names[1]])
    inputs = call.call_args.kwargs.copy()
    # Clear beta only for the second trust evaluation. Keep the solved wake.
    inputs["condition"] = replace(inputs["condition"], beta=0.0)
    wake = evaluate(**inputs)
    combined = result.totals.trust
    assert {k: v for k, v in combined.factors.items() if k != "sideslip"} == wake.factors
    return result, wake


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["ellipse5", "ellipse7", "round20", "trailing"])
@pytest.mark.parametrize("beta", [5., 10., 20.])
def test_projected_wake_allows_smooth_tips(kind, beta):
    """A change of projected order alone cannot invalidate a mesh."""
    from ventorum.core.trust import mean_line_strip_jump

    ac = _rounded_wing(kind)
    flow = vt.FlightCondition(V_inf=30., alpha=np.radians(4.), beta=np.radians(beta))
    loads, drags = [], {}
    for n in (20, 30, 40, 50, 60, 80):
        settings = VLMSettings(n_panels=n, n_chord=4, spacing="cosine", report_condition=True)
        result, wake = _solve_and_rate_wake(ac, flow, settings)
        assert result.converged
        assert result.details["condition_number"] < 1.e10
        t = result.totals
        assert t.trust.factors["sideslip"] == {5: 0.0, 10: 0.20, 20: 0.40}[beta]
        # Smooth totals can conceal a large local jump on the short tip chord.
        jump = mean_line_strip_jump(result.details["lattice"], result.spanwise)
        for trust in (t.trust, wake):
            assert any("strip lift changes" in w for w in trust.warnings) == (jump > 0.3)
            assert any("strip lift jump" in w for w in trust.warnings) == (jump > 0.6)
        if beta == 20:
            folded = not (kind == "ellipse7" and n == 20)
            for trust in (t.trust, wake):
                assert any("crosses the planform" in w for w in trust.warnings) == folded
            assert (jump > 0.6) == ((kind, n) in {("ellipse5", 30), ("ellipse7", 40)})
        # The smooth totals below also hide an error of the drag. With 80 strips the
        # strips with an inflow edge at the tip have the largest circulation of the wing.
        inflow = "inflow_wake" in t.trust.factors
        assert inflow == ((kind, beta, n) == ("trailing", 20., 80))
        drags[n] = t.CDi, t.trust.uncertainty_CDi
        if inflow:
            assert t.trust.rating == wake.rating == "UNRELIABLE"
        elif jump > 0.6:
            assert t.trust.rating == "UNRELIABLE"
            assert any("strip lift jump" in note for note in t.trust.warnings)
            assert wake.rating == "UNRELIABLE"
        elif beta == 20 and kind == "trailing" and n == 50:
            # The numerical penalty and sideslip together reduce the score below 0.40.
            assert wake.factors["numerical"] == 0.4
            assert wake.rating == "LOW"
            assert t.trust.rating == "UNRELIABLE"
        else:
            assert wake.rating != "UNRELIABLE"
            assert t.trust.rating != "UNRELIABLE"
            if beta == 20:
                assert t.trust.rating == "LOW"
                assert wake.rating == ("MODERATE" if folded else "HIGH")
        loads.append([t.CL, t.Cm, t.Cl, t.Cn])
    assert np.all(np.ptp(loads, axis=0) < 0.02)
    median = np.median([drag for drag, _ in drags.values()])
    if (kind, beta) == ("trailing", 20.):
        assert drags.pop(80)[0] > 1.3 * median
    # The uncertainty band of a result without the message covers the scatter of its drag. Known
    # gap: with 60 strips at 5 deg the inflow strips have 0.35 of the largest circulation. That is
    # within the limits, but the drag is just outside its band.
    outside = {n for n, (drag, band) in drags.items() if abs(drag - median) > band}
    assert outside == ({60} if (kind, beta) == ("trailing", 5.) else set())


def _tip_cap(chord=0.5, shape="9412", start=0.98):
    """Make a tapered cap on a wing of semi-span 2 m."""
    stations = [(0., 1., 0.), (0.6, 0.6, 0.2), (start, chord, 0.4), (1., 0.05, 0.45)]
    if shape == "9412":
        stations = [(0., 1., 0.), (start, chord, 0.25), (1., 0.05, 0.45)]
    polar = vt.LinearAirfoil(a0=6.5, alpha_L0=-0.07)
    sections = [vt.WingSection(y, c, x_le=x, shape=shape, airfoil=polar) for y, c, x in stations]
    return vt.Aircraft(surfaces=[vt.LiftingSurface("Wing", semi_span=2., sections=sections)])


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["round10", "cap"])
@pytest.mark.parametrize("height", [None, 0.1])
def test_cambered_tip_refinement(kind, height):
    """A narrow cambered tip must not lose lift on fine cosine meshes."""
    ac = _tip_cap() if kind == "cap" else _rounded_wing(kind)
    flow = vt.FlightCondition(V_inf=30., alpha=np.radians(4.), h=height)
    loads = []
    for n in (20, 30, 40, 50, 60, 80):
        settings = VLMSettings(n_panels=n, n_chord=6, spacing="cosine")
        t = vt.analyze(ac, flow, settings).totals
        loads.append([t.CL, t.Cm, t.CDi])
    assert np.all(np.ptp(loads, axis=0) < 0.02)


@pytest.mark.parametrize("height", [None, 0.1])
def test_cambered_tip_chord_continuity(height):
    """Vary the cap chord [m] across the former terminal height threshold."""
    flow = vt.FlightCondition(V_inf=30., alpha=np.radians(2.), h=height)
    settings = VLMSettings(n_panels=20, n_chord=6, spacing="uniform")
    loads = []
    for chord in np.linspace(0.32, 0.33, 11):
        t = vt.analyze(_tip_cap(chord, "4412", 0.995), flow, settings).totals
        loads.append([t.CL, t.Cm, t.CDi])
    assert np.max(np.abs(np.diff(loads, axis=0) / loads[:-1])) < 0.01


def test_tip_legs_and_rings_share_the_local_mean_line():
    """Keep the original heights inboard and share the same offset at each edge."""
    from ventorum.unsteady.rings import build_ring_lattice

    lat = build_lattice(_rounded_wing("round20"), _settings(40), n_chord=4)
    assert lat.cp[160:164, 2].max() > 0.03
    for left, right in ((lat.a, lat.b), (lat.a_kink, lat.b_kink)):
        np.testing.assert_array_equal(left[4:], right[:-4])
    rings = build_ring_lattice(lat, te_extension_fraction=0.)
    np.testing.assert_array_equal(rings.cp, lat.cp)
    np.testing.assert_array_equal(rings.normal_bc, lat.normal_bc)
    np.testing.assert_array_equal(rings.corners[:, 0], lat.a)
    np.testing.assert_array_equal(rings.corners[:, 1], lat.b)
    np.testing.assert_array_equal(rings.side_nodes[:, 0, 0], lat.b_kink)
    np.testing.assert_array_equal(rings.side_nodes[:, 1, 0], lat.a_kink)


def test_short_cap_does_not_change_the_wide_inboard_interval():
    """Keep the physical camber even when the cap has only two stations."""
    ac = _tip_cap()
    lat = build_lattice(ac, _settings(40), n_chord=4)
    ac.surfaces[0].sections[-1].x_le = 0.7
    original = build_lattice(ac, _settings(40), n_chord=4)
    np.testing.assert_array_equal(lat.cp[4:-4, 2], original.cp[4:-4, 2])
    assert np.any(lat.cp[:4, 2] != original.cp[:4, 2])


@pytest.mark.parametrize("span", [0.6, 1.7])
@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("beta, mach", [(18., None), (-18., 0.1)])
def test_inward_wake_at_a_rounded_tip(span, fixed, beta, mach):
    """The projected wake runs into the planform before it reaches the next edge."""
    ac, flow, settings = _wing(span), _flow(beta, mach), _settings(40, fixed)
    lat = build_lattice(ac, settings, n_chord=4)
    d = wake_direction(flow)
    delta = lat.te_right - lat.te_left
    outflow = d[0] * delta[:, 1] - d[1] * delta[:, 0]
    assert outflow[len(outflow) // 2] > 0
    assert outflow[-1 if beta > 0. else 0] < 0
    with pytest.raises(ValidityError, match="wake.*trailing edge.*body"):
        _check_wake_outflow(lat.te_left, lat.te_right, d)
    result = vt.analyze(ac, flow, settings)
    assert result.converged
    fold, = [m for m in result.details["notes"] if "projected VLM wake" in m]
    assert fold in result.totals.trust.warnings
    assert "wake_alignment='body' or a relaxed wake" in fold
    assert result.totals.trust.rating != "HIGH"


@pytest.mark.parametrize("cant, alpha, fin", [(60.0, 4.0, False), (90.0, 4.0, False), (90.0, 15.0, True)])
def test_a_winglet_is_not_a_fold_for_either_sign_of_sideslip(cant, alpha, fin):
    """The wake of a winglet leaves its surface. In the plan view, a vertical strip has no width."""
    from ventorum.core.trust import _WAKE_FOLD_NOTE

    span, sweep = 3.0, np.tan(np.radians(30.0))
    winglet = vt.LiftingSurface("Winglet", semi_span=0.6, dihedral=np.radians(cant), is_symmetric=False,
                                position=np.array([span * sweep, span, 0.0]),
                                sections=[vt.WingSection(0.0, 0.5), vt.WingSection(1.0, 0.25, x_le=0.5)])
    wing = vt.LiftingSurface("Wing", semi_span=span, sections=[
        vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 0.5, x_le=span * sweep)])
    surfaces = [wing, winglet, winglet.mirrored()]
    if fin:
        # The stream also leaves the round tip of a fin above the wing.
        angle = np.linspace(0.0, np.pi / 2, 21)
        chord = np.maximum(np.cos(angle), 0.02)
        surfaces.append(vt.LiftingSurface("Fin", semi_span=0.8, dihedral=np.pi / 2, is_symmetric=False,
                                          position=np.array([4.0, 0.0, 0.0]), sections=[
            vt.WingSection(eta, c, x_le=0.5 - 0.5 * c) for eta, c in zip(np.sin(angle), chord, strict=True)]))
    settings = VLMSettings(n_panels=12, n_chord=4)
    results = [vt.analyze(vt.Aircraft(surfaces=surfaces), vt.FlightCondition(
        V_inf=30.0, alpha=np.radians(alpha), beta=np.radians(beta)), settings) for beta in (3.0, -3.0)]
    right, left = (r.totals for r in results)
    assert left.CL == pytest.approx(right.CL, rel=1e-10) and left.Cl == pytest.approx(-right.Cl, rel=1e-8)
    assert all(_WAKE_FOLD_NOTE not in r.details["notes"] for r in results)
    assert right.trust.rating == left.trust.rating and (fin or right.trust.rating == "HIGH")
    assert left.trust.score == pytest.approx(right.trust.score, abs=1e-12)


@pytest.mark.parametrize("alpha", [6.0, 10.0])
def test_the_fold_note_does_not_depend_on_a_zero_sideslip(alpha):
    """The stream enters the rounded tip of a winglet below the wing also without sideslip."""
    from ventorum.core.trust import _WAKE_FOLD_NOTE

    angle = np.linspace(0.0, np.pi / 2, 17)
    chord = np.maximum(np.cos(angle), 0.03)
    winglet = vt.LiftingSurface("Winglet", semi_span=0.6, dihedral=np.radians(-90.0), is_symmetric=False,
                                position=np.array([0.0, 2.0, 0.0]), sections=[
        vt.WingSection(float(eta), float(c), x_le=float(0.5 * (1.0 - c))) for eta, c in zip(np.sin(angle), chord, strict=True)])
    wing = vt.LiftingSurface("Wing", semi_span=2.0, sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)])
    aircraft = vt.Aircraft(surfaces=[wing, winglet, winglet.mirrored()])
    settings = VLMSettings(n_panels=16, n_chord=4)
    results = [vt.analyze(aircraft, vt.FlightCondition(
        V_inf=30.0, alpha=np.radians(alpha), beta=np.radians(beta)), settings) for beta in (0.0, 0.01)]
    assert all(_WAKE_FOLD_NOTE in r.details["notes"] for r in results)
    assert [r.totals.trust.rating for r in results] == ["MODERATE", "MODERATE"]


def test_wake_fold_caps_the_rating_at_moderate():
    """A rigid wake that crosses the planform cannot give a HIGH rating."""
    from ventorum.core.trust import _WAKE_FOLD_NOTE, evaluate_aerodynamic_trust

    case = dict(AR=8., solver_type="vlm", n_panels=32, n_chord=4, CL=0.4, CDi=0.015)
    base = evaluate_aerodynamic_trust(**case)
    folded = evaluate_aerodynamic_trust(**case, notes=[_WAKE_FOLD_NOTE])
    assert base.rating == "HIGH"
    assert folded.rating == "MODERATE"
    assert folded.score == base.score and folded.factors == base.factors
    assert _WAKE_FOLD_NOTE in folded.warnings
    # A lower rating stays, and the lifting line does not use the VLM wake rule.
    low = evaluate_aerodynamic_trust(**case, notes=[_WAKE_FOLD_NOTE], converged=False)
    assert low.rating == evaluate_aerodynamic_trust(**case, converged=False).rating
    linear = dict(case, solver_type="linear")
    assert (evaluate_aerodynamic_trust(**linear, notes=[_WAKE_FOLD_NOTE]).rating
            == evaluate_aerodynamic_trust(**linear).rating)


def test_wake_fold_rating_in_a_solve():
    """Sideslip limits both wakes to LOW. Only the folded wake limits HIGH to MODERATE."""
    ac, flow = _wing(1.7), _flow()
    free_result, folded = _solve_and_rate_wake(ac, flow, _settings(40))
    body_result, body = _solve_and_rate_wake(ac, flow, _settings(40, wake="body"))
    for result, wake, has_fold in ((free_result, folded, True), (body_result, body, False)):
        combined = result.totals.trust
        assert combined.factors["sideslip"] == 0.40
        assert combined.score == 0.60
        assert combined.rating == "LOW"
        for trust in (combined, wake):
            assert any("crosses the planform" in w for w in trust.warnings) == has_fold
            assert any("strip lift changes" in w for w in trust.warnings) == has_fold
            assert not any("strip lift jump" in w for w in trust.warnings)
    assert body.rating == "HIGH"
    assert folded.rating == "MODERATE"
    assert any("crosses the planform" in w for w in folded.warnings)


def test_straight_tangent_edge_has_no_bend():
    """Round-off can give opposite signs to the widths of two tangent strips."""
    points = np.array([[0., 0., 0.], [1., 1., 0.], [2., np.nextafter(2., 3.), 0.]])
    _check_wake_outflow(points[:-1], points[1:], np.array([1., 1., 0.]) / np.sqrt(2.))


@pytest.mark.parametrize("order", [(0, 1, 2), (1, 0, 2), (2, 0, 1)])
def test_the_fold_note_at_a_joint_does_not_depend_on_the_order(order):
    """A pointed winglet as its own surface, with a forward-swept trailing edge, in sideslip to each side."""
    from ventorum.core.trust import _WAKE_FOLD_NOTE

    wing = vt.LiftingSurface("Wing", semi_span=2.0, sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)])
    winglet = vt.LiftingSurface("Winglet", semi_span=0.45, dihedral=np.radians(45.0), is_symmetric=False,
                                position=np.array([0.0, 2.0, 0.0]),
                                sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 0.1)])
    surfaces = [wing, winglet, winglet.mirrored()]
    aircraft = vt.Aircraft(surfaces=[surfaces[index] for index in order])
    for beta in (40.0, -40.0):
        flow = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0), beta=np.radians(beta))
        result = vt.analyze(aircraft, flow, VLMSettings(n_panels=12, n_chord=4))
        assert _WAKE_FOLD_NOTE in result.details["notes"]


def test_a_junction_of_three_trailing_edges_is_no_fold():
    """Where a third trailing edge ends, only two strips of one surface can fold [m]."""
    d = np.array([1.0, 0.0, 0.0])
    # Strips a and b of surface 0 and strip c of surface 1 meet at the origin. The stream enters through c.
    left = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 0.0], [-1.0, 0.1, 0.0]])
    right = np.array([[0.0, 0.0, 0.0], [1.0, 0.1, 0.0], [0.0, 0.0, 0.0]])
    _check_wake_outflow(left, right, d, surface=np.array([0, 0, 1]))
    with pytest.raises(ValidityError):
        _check_wake_outflow(left, right, d)
    with pytest.raises(ValidityError):
        _check_wake_outflow(left[1:], right[1:], d, surface=np.array([0, 1]))


def test_ground_image_is_not_a_second_trailing_edge():
    """Check the physical trailing edge when the second half contains images."""
    flow = _flow()
    flow.h = 2.0
    result = vt.analyze(_wing(), flow, _settings(24))
    lat = result.details["lattice"]
    with pytest.raises(ValidityError, match="wake.*trailing edge"):
        _check_wake_outflow(lat.te_left, lat.te_right, result.details["wake_dir"])
    assert sum("projected VLM wake" in m for m in result.details["notes"]) == 1


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("span", [0.6, 1.7])
def test_body_wake_refinement(span, fixed):
    """Check lift and pitch with a body wake on the same faired geometry."""
    ac, flow = _wing(span), _flow()
    pairs = []
    for n in (40, 48, 49, 60, 80):
        t = vt.analyze(ac, flow, _settings(n, fixed, "body")).totals
        pairs.append([t.CL, t.Cm])
    assert np.all(np.ptp(pairs, axis=0) < 0.02)


def _tapered_tip():
    """Make a cambered wing with a narrow elliptic tip [m]."""
    sections = []
    for eta in np.r_[0., 0.85 + 0.15 * np.sin(np.linspace(0., np.pi / 2, 17))]:
        radius = max(0., (eta - 0.85) / 0.15)
        chord = 0.005 + np.sqrt(max(0., 1. - radius**2))
        sections.append(vt.WingSection(eta, chord, x_le=0.3 * (1. - chord), shape="4412",
                                       airfoil=vt.LinearAirfoil(a0=6.7, alpha_L0=-0.07)))
    return vt.Aircraft(surfaces=[vt.LiftingSurface("Wing", semi_span=0.45, sections=sections)])


@pytest.mark.parametrize("fixed", [False, True])
def test_tapered_mean_line_tip_converges(fixed):
    """Refine a tip where the spanwise camber drop exceeds the strip width."""
    ac = _tapered_tip()
    loads = []
    for n in (40, 60, 78, 80):
        settings = _settings(n, fixed, "body")
        settings.report_condition = True
        r = vt.analyze(ac, _flow(), settings)
        assert r.converged
        assert r.details["condition_number"] < 1e4
        assert r.details["lattice"].n_strips == 2 * n
        assert any("chord plane" in note for note in r.totals.trust.warnings)
        loads.append([r.totals.CL, r.totals.Cm])
    assert np.all(np.ptp(loads, axis=0) < 0.02)


def test_tip_projection_keeps_camber_slope_and_section_moment_rule():
    """Check the reference plane, the spline slope and the moving-point derivatives."""
    ac = _tapered_tip()
    lat = build_lattice(ac, _settings(80), n_chord=4)
    assert lat.geometric_camber.all()
    for points in (lat.a[:4], lat.b[:4], lat.cp[:4]):
        np.testing.assert_array_equal(points[:, 2], 0.)
    assert lat.cp[320:324, 2].max() > 0.03
    xi = np.array([0.25, 0.75])
    line = lat.camber_frames[0]["lines"][-1]
    np.testing.assert_array_equal(line._spline(xi, 1), 0.)
    step = 1.e-6
    slope_change = (line.at(xi + step, derivative=True) - line.at(xi - step, derivative=True)) / (2 * step)
    np.testing.assert_allclose(line._spline(xi, 2), slope_change, rtol=1e-8, atol=1e-10)
    assert lat.normal_bc[0, 0] < 0. < lat.normal_bc[3, 0]
    assert lat.leg_next is not None
    for points in (lat.a_kink[:4], lat.b_kink[:4]):
        np.testing.assert_array_equal(points[:, 2], 0.)
    for section in ac.surfaces[0].sections:
        section.shape = "0012"
        section.airfoil = vt.LinearAirfoil()
    lat = build_lattice(ac, _settings(10), n_chord=4)
    assert lat.leg_next is None


def test_straight_trailing_edge_keeps_mean_surface():
    """Keep geometric camber when the same chords end at a straight trailing edge."""
    ac = _tapered_tip()
    for section in ac.surfaces[0].sections:
        section.x_le = 1. - section.chord
    lat = build_lattice(ac, _settings(10), n_chord=4)
    assert lat.cp[:, 2].max() > 0.
    assert lat.leg_next is not None


def test_tip_model_ignores_a_redundant_station():
    """A point on the last straight segment cannot turn off tip protection."""
    ac = _tapered_tip()
    original = build_lattice(ac, _settings(80), n_chord=4)
    sections = ac.surfaces[0].sections
    a, b = sections[-2:]
    sections.insert(-1, vt.WingSection(0.5 * (a.y_frac + b.y_frac), 0.5 * (a.chord + b.chord),
                                       x_le=0.5 * (a.x_le + b.x_le), shape=a.shape, airfoil=a.airfoil))
    lat = build_lattice(ac, _settings(80), n_chord=4)
    np.testing.assert_array_equal(lat.cp[:4, 2], 0.)
    np.testing.assert_array_equal(lat.cp, original.cp)
    assert any("chord plane" in note for note in lat.join_warnings)


def test_tip_projection_keeps_physical_camber_clearance():
    """An inverted mean line below the ground must still cause a strike."""
    from ventorum.airfoil import airfoil
    from ventorum.airfoil.geometry import AirfoilShape
    from ventorum.core.errors import GroundStrikeError

    ac = _tapered_tip()
    xy = airfoil("4412").coords[::-1].copy()
    xy[:, 1] *= -1.
    shape = AirfoilShape("Inverted", xy)
    for section in ac.surfaces[0].sections:
        section.shape = shape
        section.airfoil = vt.LinearAirfoil(a0=6.7, alpha_L0=0.07)
    lat = build_lattice(ac, _settings(80), n_chord=4)
    np.testing.assert_array_equal(lat.cp[:4, 2], 0.)
    assert lat.all_points()[:, 2].min() < -0.03
    with pytest.raises(GroundStrikeError):
        vt.analyze(ac, vt.FlightCondition(V_inf=30., h=0.02), _settings(10))


@pytest.mark.parametrize("curved, beta, wake", [(True, 0., "freestream"), (False, 18., "freestream"),
                                                (True, 18., "body"), (True, 0.1, "freestream")])
def test_outflow_preserves_the_original_solve(curved, beta, wake, monkeypatch):
    """The guard cannot change any circulation or load on a valid mesh."""
    from ventorum.aero import vortex

    ac, flow, settings = _wing(curved=curved), _flow(beta), _settings(16, wake=wake)
    checked = vt.analyze(ac, flow, settings)
    monkeypatch.setattr(vortex, "_check_wake_outflow", lambda *args: None)
    original = vt.analyze(ac, flow, settings)
    np.testing.assert_array_equal(checked.details["gamma"], original.details["gamma"])
    for name in ("CL", "Cm", "Cl", "Cn", "CDi", "CY"):
        assert getattr(checked.totals, name) == getattr(original.totals, name)


def test_core_clearance_uses_forward_ray_and_source_core():
    """Distinguish an upstream point, a core encounter and a miss [m]."""
    from ventorum.core.trust import _wake_core_warning

    ac = _wing(curved=False)
    lat = build_lattice(ac, _settings(8), n_chord=4)
    d = np.array([1., 0., 0.])
    assert _wake_core_warning(lat, d) is None
    origin, radius = lat.a_te[0], lat.rc[0]
    lat.cp[-1] = origin + [-1., 0., 0.]
    assert _wake_core_warning(lat, d) is None
    lat.cp[-1] = origin + [1., 0., 1.1 * radius]
    assert _wake_core_warning(lat, d) is None
    lat.cp[-1] = origin + [1., 0., 0.9 * radius]
    message = _wake_core_warning(lat, d)
    assert "wake ray" in message and "core radius" in message and "control point" in message
    assert _wake_core_warning(lat, wake_direction(_flow())) is None


def test_other_surface_uses_the_combined_core():
    """Include the target core when a wing wake passes close to a tail."""
    from ventorum.core.trust import _wake_core_warning, evaluate_aerodynamic_trust

    ac = _wing(curved=False)
    ac.surfaces.append(vt.LiftingSurface("Tail", semi_span=0.6, position=np.array([2., 0., 0.02]),
                                         sections=[vt.WingSection(0., 0.4), vt.WingSection(1., 0.4)]))
    lat = build_lattice(ac, _settings(8), n_chord=4)
    lat.cp[-1] = lat.b_te[0] + [1., 0., 0.02]
    assert lat.rc.max() < 0.02
    note = _wake_core_warning(lat, np.array([1., 0., 0.]))
    assert "core radius" in note
    trust = evaluate_aerodynamic_trust(AR=2., solver_type="vlm", n_chord=4, notes=[note],
                                       condition_number=1.e11)
    assert note in trust.warnings


@pytest.mark.gpu
@pytest.mark.parametrize("fixed", [False, True])
def test_gpu_projected_chain_float32(fixed):
    """Keep short leg segments in stretched coordinates on the chord plane."""
    if not gpu.available():
        pytest.skip("No CUDA GPU.")
    old, precision = gpu.get_device(), gpu._precision
    try:
        gpu.set_precision("float32")
        values = []
        for device in ("cpu", "gpu"):
            gpu.set_device(device)
            r = vt.analyze(_tapered_tip(), _flow(mach=0.1), _settings(40, fixed, "body"))
            assert r.details.get("device", "cpu") == device
            values.append([r.totals.CL, r.totals.Cm])
        np.testing.assert_allclose(*values, rtol=1e-5, atol=1e-14)
    finally:
        gpu.set_device(old)
        gpu.set_precision(precision)


@pytest.mark.gpu
@pytest.mark.parametrize("mach", [None, 0.1])
def test_gpu_tip_wake(mach):
    """Check the same fold diagnostic and the body wake on both devices."""
    if not gpu.available():
        pytest.skip("No CUDA GPU.")
    old, precision = gpu.get_device(), gpu._precision
    ac, flow = _wing(), _flow(mach=mach)
    try:
        gpu.set_precision("float64")
        for fixed in (False, True):
            values = []
            for device in ("cpu", "gpu"):
                gpu.set_device(device)
                result = vt.analyze(ac, flow, _settings(40, fixed))
                lat = result.details["lattice"]
                with pytest.raises(ValidityError, match="wake.*trailing edge.*body"):
                    _check_wake_outflow(lat.te_left, lat.te_right, result.details["wake_dir"])
                assert any("projected VLM wake" in m for m in result.totals.trust.warnings)
                assert result.details.get("device", "cpu") == device
                r = vt.analyze(ac, flow, _settings(40, fixed, "body"))
                assert not any("projected VLM wake" in m for m in r.details["notes"])
                if device == "gpu":
                    assert r.details["device"] == "gpu"
                values.append([r.totals.CL, r.totals.Cm])
            np.testing.assert_allclose(*values, rtol=1e-12, atol=1e-14)
    finally:
        gpu.set_device(old)
        gpu.set_precision(precision)


@pytest.mark.slow
@pytest.mark.parametrize("make", [lambda: _tip_cap(0.325, "4412", 0.995), _tapered_tip],
                         ids=["partial", "elliptic"])
def test_tip_factors_follow_the_planform_in_the_adjoint(make):
    """Differentiate the camber height factors with the planform inputs."""
    pytest.importorskip("torch")
    from ventorum.sensitivity import check_gradients
    from ventorum.sensitivity.adjoint import _tip_camber_factors_torch
    from ventorum.sensitivity.planform import _surface_params_torch, build_planform

    ac = make()
    settings = VLMSettings(solver_type="vlm", n_panels=8, n_chord=4, spacing="uniform", wake_alignment="body")
    lat = build_lattice(ac, settings, n_chord=4)
    lines = lat.camber_frames[0]["lines"]
    factors = np.array([getattr(line, "factor", 1.0) for line in lines])
    assert factors.min() < 1.0
    # The torch factors agree with the factors of the lattice.
    import torch

    trace = build_planform(ac, settings, "vlm").surfaces["Wing"]
    params = _surface_params_torch(trace, "cpu", torch.float64, False)
    np.testing.assert_allclose(_tip_camber_factors_torch(trace, params, lines).numpy(), factors,
                               rtol=1e-12, atol=1e-14)
    report = check_gradients(ac, vt.FlightCondition(V_inf=30., alpha=0.04), settings,
                             wrt=("planform",), outputs=("CL", "Cm"))
    assert report["pass"], [k for k, v in report["details"].items() if v["compared"] and not v["passed"]]
