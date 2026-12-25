"""Check the rating of a lattice whose free-stream wake lies over the surface that sheds it.

A trailing edge lets the stream in where a wing in sideslip has a rounded
tip or a strongly swept trailing edge. The flow equations do not determine
the circulation of these strips, so the loads can be wrong by any amount.
"""

import warnings
from copy import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero.system import freestream_direction
from ventorum.aero.vortex import _wake_outflow_width
from ventorum.core.trust import (
    _INFLOW_EDGE_NOTE,
    _INFLOW_WAKE_PENALTY,
    _evaluate_aerodynamic_trust_case,
    _inflow_wake_load,
    _later_score,
    _may_have_inflow_edge,
)
from ventorum.geometry.lattice import build_lattice
from ventorum.reference.analytic import circular_wing_cl_alpha
from ventorum.solvers.horseshoe import VortexLatticeSolver
from ventorum.solvers.vlm_settings import VLMSettings
from ventorum.viscous.alpha_correction import solve_viscous

POLARS = {None: vt.LinearAirfoil(), "0012": vt.LinearAirfoil(), "4412": vt.LinearAirfoil(alpha_L0=np.radians(-4.15))}


def _surface(eta, chord, x_le, span, shape=None, **kwargs):
    sections = [vt.WingSection(float(e), float(c), x_le=float(x), shape=shape, airfoil=POLARS[shape])
                for e, c, x in zip(eta, chord, x_le, strict=True)]
    return vt.LiftingSurface(kwargs.pop("name", "Wing"), semi_span=span, sections=sections, **kwargs)


def _round(ratio, shape=None, **kwargs):
    """Make an elliptic surface with a straight line at half chord [m]. A ratio of 1 is a circle of radius 1 m."""
    angle = np.linspace(0.0, np.pi / 2, 41)
    chord = np.maximum(2.0 * np.cos(angle), 0.02)
    return _surface(np.sin(angle), chord, 1.0 - 0.5 * chord, ratio, shape, **kwargs)


def _ellipse(ratio, shape=None):
    return vt.Aircraft(surfaces=[_round(ratio, shape)])


def _triangle(aspect_ratio, shape=None, tip=0.02):
    """Make a wing with a straight, unswept leading edge and a pointed tip [m]."""
    return vt.Aircraft(surfaces=[_surface([0, 1], [1, tip], [0, 0], 0.25 * aspect_ratio * (1 + tip), shape)])


def _flow(alpha, beta, **kwargs):
    return vt.FlightCondition(V_inf=30.0, alpha=np.radians(alpha), beta=np.radians(beta), **kwargs)


def _solve(aircraft, alpha, beta, n=20, wake="freestream", **kwargs):
    settings = VLMSettings(solver_type="vlm", n_panels=n, n_chord=4, wake_alignment=wake)
    return vt.analyze(aircraft, _flow(alpha, beta, **kwargs), settings)


def _message(trust):
    return [w for w in trust.warnings if w.startswith("Wake over the surface")]


def _fin(sweep=35.0, tip_down=False, x=3.0):
    """Make a vertical fin of 0.8 m height with a swept leading edge [deg]."""
    side = -1.0 if tip_down else 1.0
    return _surface([0, 1], [0.7, 0.4], [0, 0.8 * np.tan(np.radians(sweep))], 0.8, name="Fin",
                    dihedral=side * np.pi / 2, position=np.array([x, 0.0, 0.1 * side]), is_symmetric=False)


def test_width_follows_the_surface_of_the_strip():
    """The stream leaves a normal trailing edge, on a wing, a fin and its mirror copy."""
    settings = VLMSettings(n_panels=6, n_chord=2)
    offset = _fin()
    offset.position = np.array([3.0, 0.5, 0.1])
    aircraft = vt.Aircraft(surfaces=[
        _surface([0, 1], [1, 0.5], [0, 0.6], 2.0, dihedral=0.1), offset, offset.mirrored()])
    lat = build_lattice(aircraft, settings, n_chord=2)
    ends = lat.te_left, lat.te_right
    for alpha, beta in ((0.0, 0.0), (0.1, 0.15), (0.1, -0.15), (-0.1, 0.3)):
        width = _wake_outflow_width(*ends, freestream_direction(alpha, beta), lat.normal)
        assert np.all(width > 0.0)
    # The plan view gives a vertical strip a width with the sign of the sideslip.
    fin = lat.strip_surface == 1
    for beta in (0.15, -0.15):
        plan = _wake_outflow_width(*ends, freestream_direction(0.1, beta))
        assert np.all(plan[fin] * beta > 0.0)
    # A stream from behind enters through every trailing edge.
    assert np.all(_wake_outflow_width(*ends, np.array([-1.0, 0.0, 0.0]), lat.normal) < 0.0)
    # On a flat wing the two forms are the same.
    flat = build_lattice(_ellipse(1.0), settings, n_chord=2)
    d = freestream_direction(0.07, 0.35)
    width = _wake_outflow_width(flat.te_left, flat.te_right, d, flat.normal)
    np.testing.assert_allclose(width, _wake_outflow_width(flat.te_left, flat.te_right, d), rtol=1e-13, atol=1e-16)
    assert (width < 0.0).any() and (width > 0.0).any()


def test_the_manual_names_the_edges_with_an_inflow():
    """The manual agrees with the widths of the wake on a swept-back edge and a winglet below the wing."""
    manual = (Path(__file__).resolve().parents[1] / "docs/theory/vortex_lattice.md").read_text(encoding="utf-8")
    text = " ".join(manual.split("### Strips with an inflow trailing edge", 1)[1].split("\n### ", 1)[0].split())
    # Linear theory sets the circulation at an inflow edge to zero.
    assert "the jump of the potential, and thus the circulation, is zero" in text
    # A swept-back edge gets an inflow edge on its lee half, at the same sideslip as a swept-forward edge.
    assert "on the lee half for a backward sweep" in text
    settings = VLMSettings(n_panels=40, n_chord=2)
    for sweep, windward in ((60.0, False), (-60.0, True)):
        edge = _surface([0, 1], [1, 1], [0, np.tan(np.radians(sweep))], 1.0)
        lat = build_lattice(vt.Aircraft(surfaces=[edge]), settings, n_chord=2)
        # With positive sideslip the stream comes from the right.
        half = (lat.qc_mid[:, 1] > 0.0) == windward
        for beta, count in ((29.0, 0), (31.0, half.sum())):
            d = freestream_direction(np.radians(4.0), np.radians(beta))
            inflow = _wake_outflow_width(lat.te_left, lat.te_right, d, lat.normal) < 0.0
            assert inflow.sum() == count and not inflow[~half].any()
    # A rounded winglet below the wing has an inflow edge also without sideslip.
    assert "below the wing at a positive angle of attack" in text
    winglet = _round(0.6, name="Winglet", dihedral=-np.pi / 2, position=np.array([0.0, 2.0, 0.0]), is_symmetric=False)
    lat = build_lattice(vt.Aircraft(surfaces=[_surface([0, 1], [1, 1], [0, 0], 2.0), winglet]), settings, n_chord=2)
    for alpha in (10.0, -10.0):
        d = freestream_direction(np.radians(alpha), 0.0)
        inflow = _wake_outflow_width(lat.te_left, lat.te_right, d, lat.normal) < 0.0
        assert inflow.any() == (alpha > 0.0) and np.all(lat.strip_surface[inflow] == 1)


def test_fast_bound_never_hides_an_inflow_edge():
    """The bound of a sweep says no only when the wake of each strip leaves its surface."""
    settings = VLMSettings(n_panels=12, n_chord=2)
    swept = _surface([0, 1], [1, 0.4], [0, 1.2], 2.5, dihedral=0.1)
    swept.sections[1].twist = np.radians(-6.0)
    fin = _round(0.8, dihedral=np.pi / 2, is_symmetric=False)
    aircraft = {"wing": vt.Aircraft(surfaces=[swept]), "wing and fin": vt.Aircraft(surfaces=[swept, _fin()]),
                "circle": _ellipse(1.0), "triangle": _triangle(0.5), "round fin": vt.Aircraft(surfaces=[fin])}
    angles = np.radians(np.random.default_rng(5).uniform(-60.0, 60.0, (300, 2)))
    for name, geometry in aircraft.items():
        lat = build_lattice(geometry, settings, n_chord=2)
        answers = []
        for alpha, beta in angles:
            d = freestream_direction(alpha, beta)
            width = _wake_outflow_width(lat.te_left, lat.te_right, d, lat.normal)
            answers.append(_may_have_inflow_edge(lat, d))
            assert answers[-1] or width.min() > 0.0
        assert False in answers
        assert True in answers or name in ("wing", "wing and fin")
    # Usual angles of a usual wing need no measurement. A stream from behind does.
    lat = build_lattice(aircraft["wing"], settings, n_chord=2)
    assert not any(_may_have_inflow_edge(lat, freestream_direction(a, b)) for a in (-0.2, 0.25) for b in (-0.2, 0.0, 0.2))
    assert _may_have_inflow_edge(lat, np.array([-1.0, 0.0, 0.0]))
    # The bound is no item of the cache. A stored history keeps the items.
    d = freestream_direction(0.05, 0.2)
    assert not _may_have_inflow_edge(lat, d) and "te_outflow_slopes" not in lat.geom_cache
    # A copy with other edges keeps the cache of the old lattice, but not its bound.
    turned = copy(lat)
    turned.te_left, turned.te_right = lat.te_right, lat.te_left
    assert turned.geom_cache is lat.geom_cache and _may_have_inflow_edge(turned, d)
    assert not _may_have_inflow_edge(lat, d)
    # A plain dict has no side-car attributes. The bound is then computed in each call.
    plain = copy(lat)
    plain.geom_cache = dict(lat.geom_cache)
    assert not _may_have_inflow_edge(plain, d)


@pytest.mark.parametrize("make, alpha, beta, n", [
    (lambda: _ellipse(1.0), 4.0, 25.0, 20),
    (lambda: _ellipse(1.0), 4.0, -25.0, 20),
    (lambda: _ellipse(0.785), 4.0, 10.0, 20),
    (lambda: _triangle(1.0, "4412"), 4.0, 25.0, 10),
    (lambda: _triangle(1.0), 4.0, 25.0, 20),
])
def test_wrong_loads_are_unreliable(make, alpha, beta, n):
    result = _solve(make(), alpha, beta, n)
    body = _solve(make(), alpha, beta, n, wake="body")
    trust = result.totals.trust
    assert result.converged
    assert trust.rating == "UNRELIABLE" and trust.score <= 0.35
    assert trust.factors["inflow_wake"] == _INFLOW_WAKE_PENALTY
    message, = _message(trust)
    assert "the stream enters 'Wing' through the trailing edge" in message and "UNRELIABLE" in message
    # In free air the 3D panel method sheds the same wake, so it is no second check there.
    advice, = [r for r in trust.recommendations if "wake_alignment='body'" in r]
    assert "3D panel method sheds the same wake in free air" in advice
    # A wake along the body axis leaves the wing. It gets no such message.
    assert "inflow_wake" not in body.totals.trust.factors and not _message(body.totals.trust)
    assert _INFLOW_EDGE_NOTE not in body.details["notes"] and _INFLOW_EDGE_NOTE not in trust.warnings


def test_the_wrong_lift_of_a_circular_wing_is_far_from_the_exact_value():
    """A flat circle has the same shape in each direction, so sideslip only turns its loads."""
    wing = _ellipse(1.0)
    ratings = {}
    for beta in (0.0, 5.0, 15.0, 25.0):
        exact = circular_wing_cl_alpha() * np.arcsin(np.sin(np.radians(4.0)) * np.cos(np.radians(beta)))
        totals = _solve(wing, 4.0, beta).totals
        ratings[beta] = totals.CL / exact - 1.0, totals.trust.rating, "inflow_wake" in totals.trust.factors
    assert all(abs(ratings[beta][0]) < 0.05 for beta in (0.0, 5.0, 15.0))
    # A sound result keeps the rating of the other rules.
    assert [ratings[beta][1:] for beta in (0.0, 5.0, 15.0)] == [("HIGH", False), ("MODERATE", False), ("LOW", False)]
    assert ratings[25.0][0] > 0.3 and ratings[25.0][1:] == ("UNRELIABLE", True)


@pytest.mark.parametrize("ratio, beta, inflow, rating", [
    (6.283, 5.0, 0, "HIGH"), (6.283, 8.0, 0, "MODERATE"), (6.283, 18.0, 1, "LOW"), (3.142, 11.0, 1, "LOW"),
])
def test_sound_round_tips_keep_their_rating(ratio, beta, inflow, rating):
    """Ellipses of aspect ratio 8 and 4. A narrow inflow strip at the tip does not spoil every result."""
    result, body = (_solve(_ellipse(ratio), 4.0, beta, 20, wake) for wake in ("freestream", "body"))
    lat = result.details["lattice"]
    width = _wake_outflow_width(lat.te_left, lat.te_right, result.details["wake_dir"], lat.normal)
    assert np.count_nonzero(width < 0.0) == inflow
    assert result.totals.CL == pytest.approx(body.totals.CL, rel=0.01)
    assert result.totals.trust.rating == body.totals.trust.rating == rating
    assert "inflow_wake" not in result.totals.trust.factors


def test_long_inflow_edge_is_at_most_low():
    """Half of a pointed wing lets the stream in from the sideslip arctan(dy/dx) of its trailing edge."""
    wing = _triangle(0.5)
    onset = np.degrees(np.arctan(0.25 * 0.5 * 1.02 / 0.98))
    before, after = (_solve(wing, 4.0, onset + step).totals.trust for step in (-0.5, 0.5))
    assert before.rating == "MODERATE" and _INFLOW_EDGE_NOTE not in before.warnings
    assert after.rating == "LOW" and _INFLOW_EDGE_NOTE in after.warnings
    # The note changes the rating only. The score and the factors stay.
    assert set(after.factors) == set(before.factors) and after.score == before.score


def test_a_fifth_of_excess_lift_is_unreliable():
    """A circle at 12 deg of sideslip with 36 strips per side has 20 % too much lift."""
    exact = circular_wing_cl_alpha() * np.arcsin(np.sin(np.radians(4.0)) * np.cos(np.radians(12.0)))
    totals = _solve(_ellipse(1.0), 4.0, 12.0, 36).totals
    assert totals.CL / exact > 1.15
    assert totals.trust.rating == "UNRELIABLE" and totals.trust.factors["inflow_wake"] == _INFLOW_WAKE_PENALTY


def test_large_circulation_within_the_limit_is_at_most_low():
    """A circle at 10 deg of sideslip with 48 strips per side has 8 % too much lift."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _solve(_ellipse(1.0), 4.0, 10.0, 48)
    exact = circular_wing_cl_alpha() * np.arcsin(np.sin(np.radians(4.0)) * np.cos(np.radians(10.0)))
    trust = result.totals.trust
    assert 1.05 < result.totals.CL / exact < 1.12
    assert trust.rating == "LOW" and trust.score > 0.65 and _INFLOW_EDGE_NOTE in trust.warnings
    # A note of the rating is not a run-time warning.
    assert all(_INFLOW_EDGE_NOTE not in str(w.message) for w in caught)
    assert "inflow_wake" not in trust.factors


def _spanwise(lattice, gamma):
    return [SimpleNamespace(gamma=np.asarray(gamma, dtype=float)[s.strips]) for s in lattice.surfaces]


def test_measure_uses_each_sheet_and_ignores_a_surface_without_load():
    aircraft = _ellipse(1.0)
    aircraft.surfaces.append(_fin())
    lat = build_lattice(aircraft, VLMSettings(n_panels=20, n_chord=4), n_chord=4)
    d = freestream_direction(np.radians(4.0), np.radians(20.0))
    inflow = _wake_outflow_width(lat.te_left, lat.te_right, d, lat.normal) < 0.0
    wing = lat.strip_surface == 0
    assert inflow.any() and not inflow[~wing].any()
    smooth = np.where(wing, np.sqrt(np.maximum(0.0, 1.0 - lat.qc_mid[:, 1] ** 2)), 0.1)
    assert _inflow_wake_load(lat, _spanwise(lat, smooth), d) is None
    high = np.where(inflow, -0.9, smooth)
    hit = _inflow_wake_load(lat, _spanwise(lat, high), d)
    assert hit["surface"] == "Wing" and hit["strips"] == inflow.sum() and hit["rating"] == "UNRELIABLE"
    assert hit["ratio"] == pytest.approx(0.9 / smooth[~inflow].max())
    assert hit["span"] == pytest.approx(lat.width[inflow].sum() / lat.width[wing].sum())
    # Two thirds of the limit give LOW. The limit follows the elliptic loading on a wider inflow edge.
    assert hit["limit"] == 0.64
    middle = np.where(inflow, 0.5 * smooth[~inflow].max(), smooth)
    assert _inflow_wake_load(lat, _spanwise(lat, middle), d)["rating"] == "LOW"
    wide = freestream_direction(np.radians(4.0), np.radians(35.0))
    edge = _wake_outflow_width(lat.te_left, lat.te_right, wide, lat.normal) < 0.0
    span = lat.width[edge].sum() / lat.width[wing].sum()
    limit = _inflow_wake_load(lat, _spanwise(lat, np.where(edge, 0.9, smooth)), wide)["limit"]
    assert limit == pytest.approx(1.53 * np.sqrt(1.0 - (1.0 - 2.0 * span) ** 2)) and limit > 0.64
    # The limits are relative: the unit of the circulation has no effect.
    assert _inflow_wake_load(lat, _spanwise(lat, 1e-6 * high), d) == pytest.approx(hit)
    # A sheet with a small load gives no message, and a bad value has its own rule.
    assert _inflow_wake_load(lat, _spanwise(lat, np.where(wing, 1e-3 * high, 1.0)), d) is None
    assert _inflow_wake_load(lat, _spanwise(lat, np.where(inflow, np.nan, smooth)), d) is None
    assert _inflow_wake_load(lat, _spanwise(lat, high), np.array([1.0, 0.0, 0.0])) is None


def test_joined_surfaces_are_one_sheet_and_the_worst_sheet_counts():
    """A circle in three parts and a second circle above it, in sideslip."""
    def part(eta, start, **kwargs):
        chord = np.maximum(2.0 * np.sqrt(1.0 - (start + 0.5 * eta) ** 2), 0.02)
        return _surface(eta, chord, 1.0 - 0.5 * chord, 0.5, **kwargs)

    middle = part(np.linspace(0.0, 1.0, 9), 0.0, name="Middle")
    outer = part(np.sin(np.linspace(0.0, np.pi / 2, 31)), 0.5, name="Outer", position=np.array([0.0, 0.5, 0.0]),
                 is_symmetric=False)
    top = _round(1.0, name="Top", position=np.array([0.0, 0.0, 1.5]))
    lat = build_lattice(vt.Aircraft(surfaces=[middle, outer, outer.mirrored(), top]),
                        VLMSettings(n_panels=16, n_chord=2), n_chord=2)
    d = freestream_direction(0.07, 0.35)
    inflow = _wake_outflow_width(lat.te_left, lat.te_right, d, lat.normal) < 0.0
    low = lat.strip_surface < 3
    assert (inflow & low).any() and (inflow & ~low).any()
    for lower, upper, name in ((0.9, 0.6, "Outer"), (0.6, 0.9, "Top")):
        sheet = low if name == "Outer" else ~low
        hit = _inflow_wake_load(lat, _spanwise(lat, np.where(inflow, np.where(low, lower, upper), 1.0)), d)
        assert hit["surface"].startswith(name) and hit["rating"] == "UNRELIABLE" and hit["ratio"] == 0.9
        assert hit["span"] == pytest.approx(lat.width[inflow & sheet].sum() / lat.width[sheet].sum())


@pytest.mark.parametrize("aspect_ratio", [0.5, 0.7, 1.0, 1.3, 1.9])
def test_limits_of_a_long_inflow_edge(aspect_ratio):
    """Half of a pointed wing has an inflow edge past the onset. Near the onset its wake has almost no width."""
    lat = build_lattice(_triangle(aspect_ratio), VLMSettings(n_panels=10, n_chord=2), n_chord=2)
    onset = np.arctan(0.25 * aspect_ratio * 1.02 / 0.98)
    right = lat.qc_mid[:, 1] > 0.0
    # At the onset the edge is parallel to the stream. The round-off of its width is not an inflow.
    assert _inflow_wake_load(lat, _spanwise(lat, np.where(right, 2.0, 1.0)), freestream_direction(0.0, onset)) is None
    d = freestream_direction(0.0, onset + 1e-3)
    np.testing.assert_array_equal(_wake_outflow_width(lat.te_left, lat.te_right, d, lat.normal) < 0.0, right)
    # The length of the edge alone gives LOW. The circulation has its highest limit here.
    for peak, rating in ((0.5, "LOW"), (1.05, "LOW"), (1.15, "UNRELIABLE")):
        hit = _inflow_wake_load(lat, _spanwise(lat, np.where(right, peak, 1.0)), d)
        assert (hit["rating"], hit["limit"]) == (rating, 1.1)
        assert hit["span"] == pytest.approx(0.5) and hit["lift"] < 0.15


def test_penalty_adds_once_and_stays_with_a_later_rule():
    case = dict(AR=8.0, solver_type="vlm", n_panels=32, n_chord=4, CL=0.4, CDi=0.015)
    values = dict(surface="Wing", strips=3, span=0.02, ratio=2.0, limit=0.75, lift=0.01, rating="UNRELIABLE")
    base = _evaluate_aerodynamic_trust_case(**case)
    hit = _evaluate_aerodynamic_trust_case(**case, inflow_wake=values)
    assert base.rating == "HIGH" and hit.rating == "UNRELIABLE"
    assert {k: v for k, v in hit.factors.items() if k != "inflow_wake"} == base.factors
    assert hit.score == pytest.approx(1.0 - _INFLOW_WAKE_PENALTY)
    assert _later_score(hit, hit.factors)[1] == "UNRELIABLE"
    # Within the limits the values alone change nothing. The note lowers the rating.
    values.update(rating="LOW")
    assert _evaluate_aerodynamic_trust_case(**case, inflow_wake=values) == base
    noted = _evaluate_aerodynamic_trust_case(**case, inflow_wake=values, notes=[_INFLOW_EDGE_NOTE])
    assert noted.rating == "LOW" and noted.score == base.score and noted.factors == base.factors


def test_batch_gives_the_rating_of_each_case():
    wing = _ellipse(1.0)
    wing.compute_reference_values()
    settings, solver = VLMSettings(solver_type="vlm", n_panels=20, n_chord=4), VortexLatticeSolver()
    conditions = [_flow(4.0, beta) for beta in (0.0, 5.0, 15.0, 25.0, -25.0)]
    lattice = solver.build(wing, settings, conditions[0])
    args = lattice, conditions, settings, wing.S_ref, wing.b_ref, wing.c_ref
    batch = solver.solve_batch(*args, ref_point=wing.moment_reference())
    for condition, result in zip(conditions, batch, strict=True):
        single = vt.analyze(wing, condition, settings)
        assert result.totals.trust.factors == pytest.approx(single.totals.trust.factors)
        assert result.totals.trust.rating == single.totals.trust.rating
        assert _message(result.totals.trust) == _message(single.totals.trust)
    assert [bool(_message(r.totals.trust)) for r in batch] == [False, False, False, True, True]


def test_free_stream_wake_near_the_ground_has_the_same_rule():
    """Near the ground the wake must follow the free stream."""
    near = _solve(_ellipse(1.0), 4.0, 25.0, h=2.5).totals.trust
    assert near.factors["inflow_wake"] == _INFLOW_WAKE_PENALTY and near.rating == "UNRELIABLE"


@pytest.mark.parametrize("solver", ["linear", "nonlinear"])
def test_lifting_lines_name_the_cause(solver):
    wing = _triangle(1.0)
    settings = vt.SolverSettings(solver_type=solver, n_panels=20)
    wrong, sound = (vt.analyze(wing, _flow(4.0, beta), settings).totals.trust for beta in (28.0, 10.0))
    assert _message(wrong) and wrong.rating == "UNRELIABLE"
    assert not _message(sound) and _INFLOW_EDGE_NOTE not in sound.warnings


@pytest.mark.parametrize("model", ["vlm", "llt"])
def test_viscous_coupling_has_the_same_rule(model):
    angle = np.radians(np.arange(-60.0, 60.1, 1.0))
    polar = vt.TabulatedAirfoil(name="plate", alpha=angle, Cl_data=2 * np.pi * angle, Cd_data=0.01 + 0.0 * angle)
    settings = VLMSettings(n_panels=16, n_chord=4) if model == "vlm" else vt.SolverSettings(solver_type="linear", n_panels=16)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wrong, edge = (solve_viscous(_triangle(ratio), _flow(4.0, beta), settings, polar, model=model).totals.trust
                       for ratio, beta in ((1.0, 27.0), (0.5, 7.9)))
    assert wrong.factors["inflow_wake"] == _INFLOW_WAKE_PENALTY and wrong.rating == "UNRELIABLE"
    assert _message(wrong) and _INFLOW_EDGE_NOTE not in wrong.warnings
    # Just past the onset, the long inflow edge gives the note and no factor.
    assert _INFLOW_EDGE_NOTE in edge.warnings and "inflow_wake" not in edge.factors
    assert edge.rating == ("LOW" if model == "vlm" else "UNRELIABLE")


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_gpu_gives_the_same_rating(precision):
    if not gpu.available():
        pytest.skip("No CUDA GPU.")
    old, kept = gpu.get_device(), gpu._precision
    try:
        gpu.set_precision(precision)
        for beta, hit in ((25.0, True), (15.0, False)):
            trusts = []
            for device in ("cpu", "gpu"):
                gpu.set_device(device)
                result = _solve(_ellipse(1.0), 4.0, beta)
                assert result.details.get("device", "cpu") == device
                trusts.append(result.totals.trust)
            assert trusts[0].rating == trusts[1].rating
            assert ["inflow_wake" in t.factors for t in trusts] == [hit, hit]
    finally:
        gpu.set_device(old)
        gpu.set_precision(kept)
