"""Check section polar completion and its use at the solved strip angles."""

import copy
import pickle
import warnings
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from test_alpha_correction import make_rectangular_wing
from ventorum.aero.polar_table import PolarTable
from ventorum.aero.polars import blend_tabulated, complete_post_stall
from ventorum.aero.polars import CompletedPolar
from ventorum.core.datatypes import (ControlSurface, FlightCondition, LiftingSurface, LinearAirfoil, SolverSettings,
                                     SpanwiseResult, TabulatedAirfoil, WingSection, _LiftLookup)
from ventorum import LLTSettings
from ventorum.core.trust import NONCONVERGENCE_PENALTY, evaluate_aerodynamic_trust, polar_limits, polar_stats
from ventorum.geometry.controls import deflected_airfoil
from ventorum.viscous.alpha_correction import solve_viscous


def _section():
    deg = np.array([-12., -8., -4., 0., 4., 8., 12., 14.])
    cl = np.array([-0.91, -0.72, -0.32, 0.08, 0.48, 0.88, 1.21, 1.26])
    return TabulatedAirfoil(name="section", alpha=np.radians(deg), Cl_data=cl,
                            Cd_data=0.01 + 0.02 * cl**2, Cm_data=-0.04 + 0.005 * cl, Re=7e5)


def _complete(polar, **options):
    return complete_post_stall(polar, aspect_ratio=8., blend_deg=6., **options)


@pytest.mark.parametrize("ar,override,drag", [(8., None, 1.254), (70., None, 2.01), (8., 1.85, 1.85)])
def test_viterna_and_rayleigh_on_both_sides(ar, override, drag):
    base = _section()
    p = complete_post_stall(base, aspect_ratio=ar, blend_deg=6., cd_max=override)
    assert p.Re == base.Re
    assert p.alpha[0] == -np.pi / 2 and p.alpha[-1] == np.pi / 2
    assert np.all(np.diff(p.alpha) > 0)
    assert np.all(p.Cd_data >= 0)
    for s, k in [(-1, 0), (1, -1)]:
        a = s * np.pi / 2
        assert p.Cl(a) == pytest.approx(0., abs=1e-14)
        assert p.Cd(a) == pytest.approx(drag, abs=1e-14)
        assert p.Cm(a) == pytest.approx(-s * drag / 4, abs=1e-14)
        # Evaluate the published equations with signed angles.
        start = base.alpha[k]
        b = (base.Cd_data[k] - drag * np.sin(start)**2) / np.cos(start)
        c = (base.Cl_data[k] - drag / 2 * np.sin(2 * start)) * np.sin(start) / np.cos(start)**2
        a = s * np.radians([30., 45., 75.])
        cl = drag / 2 * np.sin(2 * a) + c * np.cos(a)**2 / np.sin(a)
        cd = drag * np.sin(a)**2 + b * np.cos(a)
        cp = 0.5 - 0.75 * np.cos(a) / (4 + np.pi * np.abs(np.sin(a)))
        cm = (0.25 - cp) * (cl * np.cos(a) + cd * np.sin(a))
        for f, expected in [(p.Cl, cl), (p.Cd, cd), (p.Cm, cm)]:
            np.testing.assert_allclose(f(a), expected, rtol=1e-12, atol=1e-14)


def test_kirchhoff_weight_and_c1_at_each_join():
    def slope(fun, a, h):
        # One-sided differences, exact to round-off on each cubic.
        return (-11 * fun(a) + 18 * fun(a + h) - 9 * fun(a + 2*h) + 2 * fun(a + 3*h)) / (6*h)

    base = _section()
    p = _complete(base)
    deep = complete_post_stall(base, aspect_ratio=8., blend_deg=2.)
    for s, k in [(-1, 0), (1, -1)]:
        start = base.alpha[k]
        middle = start + s * np.radians(3.)
        normal = base.Cl_data[k] * np.cos(start) + base.Cd_data[k] * np.sin(start)
        ratio = normal / (base.a0 * (start - base.alpha_L0))
        root = 2 * np.sqrt(ratio) - 1
        assert 0 < root < 1
        weight = ((1 + root / 2)**2 - 1) / ((1 + root)**2 - 1)
        for field in ("Cl", "Cd", "Cm"):
            fun = getattr(p, field)
            ref = getattr(deep, field)(middle)
            assert fun(middle) == pytest.approx(weight * fun(start) + (1 - weight) * ref, abs=1e-13)
            for a in (start, start + s * np.radians(6.)):
                assert slope(fun, a, 0.001) == pytest.approx(slope(fun, a, -0.001), abs=1e-10)
                if field == "Cl":
                    assert p.Cl_slope(a) == pytest.approx(slope(fun, a, 0.001), abs=1e-10)


def _published(base, k, angle, drag, width, circulation=None):
    """Evaluate the blend and the published deep-stall equations at signed angles [rad]."""
    alpha, cl, cd, cm = base.tables()
    lift_s = cl[k] if circulation is None else circulation[k]
    start = alpha[k]
    a2 = (lift_s - drag / 2 * np.sin(2 * start)) * np.sin(start) / np.cos(start)**2
    b2 = (cd[k] - drag * np.sin(start)**2) / np.cos(start)
    lift = drag / 2 * np.sin(2 * angle) + a2 * np.cos(angle)**2 / np.sin(angle)
    drag_v = drag * np.sin(angle)**2 + b2 * np.cos(angle)
    cp = 0.5 - 0.75 * np.cos(angle) / (4 + np.pi * np.abs(np.sin(angle)))
    moment = (0.25 - cp) * (lift * np.cos(angle) + drag_v * np.sin(angle))
    # Static Kirchhoff inversion at the matching point with the clip to [1/4, 1].
    normal = cl[k] * np.cos(start) + cd[k] * np.sin(start)
    root = 2 * np.sqrt(np.clip(normal / (base.a0 * (start - base.alpha_L0)), 0.25, 1.)) - 1
    t = np.clip((np.abs(angle) - abs(start)) / width, 0., 1.)
    h = (1 - t)**2 * (1 + 2 * t)
    weight = h * (2 + root * h) / (2 + root)
    if circulation is not None:
        return weight * lift_s + (1 - weight) * lift
    return [weight * v + (1 - weight) * deep for v, deep in ((cl[k], lift), (cd[k], drag_v), (cm[k], moment))]


def _ends(deg, cl):
    a = np.radians(deg)
    return TabulatedAirfoil(name="ends", alpha=a, Cl_data=cl, Cd_data=0.01 + 0.02 * cl**2, Cm_data=-0.03 - 0.01 * cl)


@pytest.mark.parametrize("base,clip", [
    (_section(), None),
    # The end lift is far below the attached law: the ratio is below 1/4.
    (_ends([-12., -8., -4., 0., 4., 8., 12., 20.], np.array([-1.1, -0.72, -0.32, 0.08, 0.48, 0.88, 1.21, 0.3])), "low"),
    # The end lift is above the attached law: the ratio is above 1.
    (_ends([-12., -8., -4., 0., 4., 8., 12., 14.], np.array([-1.3, -0.72, -0.32, 0.08, 0.48, 0.88, 1.21, 1.8])), "high"),
])
def test_every_added_knot_follows_the_blend_and_the_published_branch(base, clip):
    width = np.radians(6.)
    p = _complete(base)
    alpha, cl, cd, cm = base.tables()
    for s, k in [(-1, 0), (1, -1)]:
        normal = cl[k] * np.cos(alpha[k]) + cd[k] * np.sin(alpha[k])
        ratio = normal / (base.a0 * (alpha[k] - base.alpha_L0))
        if clip == "low" and s > 0:
            assert ratio < 0.25
        if clip == "high" and s > 0:
            assert ratio > 1.
        side = p.completed & (np.sign(p.alpha) == s)
        # Knots at all transition fractions, also t = 1/4 and 3/4, and in deep stall.
        assert np.isclose(np.abs(p.alpha[side]) - abs(alpha[k]), width / 4).any()
        expected = _published(base, k, p.alpha[side], 1.254, width)
        for data, ref in zip((p.Cl_data, p.Cd_data, p.Cm_data), expected):
            np.testing.assert_allclose(data[side], ref, rtol=1e-12, atol=1e-13)


def test_circulation_lift_uses_its_own_end_value():
    base = _section()
    circulation = 1.05 * base.Cl_data + 0.02
    p = _complete(replace(base, Cl_circulation_data=circulation))
    for s, k in [(-1, 0), (1, -1)]:
        side = p.completed & (np.sign(p.alpha) == s)
        expected = _published(base, k, p.alpha[side], 1.254, np.radians(6.), circulation=circulation)
        np.testing.assert_allclose(p.Cl_circulation_data[side], expected, rtol=1e-12, atol=1e-13)


def test_stall_limits_come_from_input_points_only():
    a = np.radians([-8., -4., 0., 4., 8.])
    cl = 0.1 + 5.7 * a
    base = TabulatedAirfoil(alpha=a, Cl_data=cl, Cd_data=0.01 + 0.01 * cl**2)
    p = complete_post_stall(base, aspect_ratio=50., blend_deg=6.)
    # The deep-stall branch has a lift hump near 42 deg above the input end.
    assert p.Cl(np.radians(42.)) > cl[-1] + 0.15 and p.Cl(np.radians(-43.)) < cl[0] - 0.15
    limits = polar_limits([p])
    assert limits["cl_max"][0] == cl[-1] and limits["alpha_cl_max"][0] == a[-1]
    assert limits["cl_min"][0] == cl[0] and limits["alpha_cl_min"][0] == a[0]
    # Without completion an end maximum is not a stall, and an inner maximum is.
    plain = polar_limits([base, _section(), replace(_section(), Cl_data=_section().Cl_data[[0, 1, 2, 3, 4, 5, 7, 6]])])
    assert np.isnan(plain["cl_max"][0]) and np.isnan(plain["cl_min"][0]) and np.isnan(plain["cl_max"][1])
    assert plain["cl_max"][2] == 1.26 and plain["alpha_cl_max"][2] == np.radians(12.)
    assert "input_lo" not in plain


def test_flap_shift_keeps_the_completion_labels():
    p = _complete(_section())
    shifted = deflected_airfoil(p, np.radians(10.), 0.75)
    assert isinstance(shifted, CompletedPolar)
    np.testing.assert_array_equal(shifted.completion_model, p.completion_model)
    assert not np.shares_memory(shifted.completion_model, p.completion_model)
    assert shifted.completion_source == p.completion_source
    assert np.all(shifted.alpha < p.alpha)
    plain = TabulatedAirfoil(alpha=p.alpha, Cl_data=p.Cl_data, Cd_data=p.Cd_data, Cm_data=p.Cm_data, Re=p.Re)
    reference = deflected_airfoil(plain, np.radians(10.), 0.75)
    assert type(reference) is TabulatedAirfoil
    for x, y in zip(shifted.tables(), reference.tables()):
        np.testing.assert_array_equal(x, y)
    assert (shifted.a0, shifted.alpha_L0) == (reference.a0, reference.alpha_L0) == (p.a0, reference.alpha_L0)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("model", ["vlm", "llt"])
def test_flapped_wing_keeps_the_completion_penalty(model):
    flap = ControlSurface(name="flap", eta_start=0.2, eta_end=0.6, hinge_x_c=0.75, deflection=np.radians(10.))
    wing = LiftingSurface(name="W", semi_span=4., sections=[WingSection(y_frac=0., chord=1.2),
                          WingSection(y_frac=1., chord=1.2)], sweep_le=0., dihedral=0., controls=[flap])
    p = _complete(_section())
    plain = TabulatedAirfoil(name=p.name, alpha=p.alpha, Cl_data=p.Cl_data, Cd_data=p.Cd_data, Cm_data=p.Cm_data, Re=p.Re)
    results = [solve_viscous(wing, FlightCondition(V_inf=30., alpha=np.radians(16.)),
                             SolverSettings(n_panels=12, n_chord=4, spacing="cosine"), polar, model=model, tol=1e-10)
               for polar in (p, plain)]
    assert results[0].totals.CL == results[1].totals.CL
    assert results[0].totals.trust.factors["polar_completion"] > 0.
    assert "polar_completion" not in results[1].totals.trust.factors


def test_source_knots_gaps_and_provenance_survive_copies():
    base = _section()
    cl, cd, cm = (v.copy() for v in base.tables()[1:])
    cl[2] = np.nan
    table = PolarTable([base.Re], [0.], np.degrees(base.alpha[::-1]),
                       *[v[None, None, ::-1] for v in (cl, cd, cm)], source_info={"source": "test"},
                       Cl_circulation=(1.02 * cl)[None, None, ::-1])
    row = table.at(base.Re, 0.)
    p = _complete(row)
    assert table.last_dropped == 1 and row.has_gaps and np.isnan(table.Cl).sum() == 1
    for q in (p, copy.deepcopy(p), pickle.loads(pickle.dumps(p)), replace(p, name="copy")):
        assert q.completed.dtype == bool
        np.testing.assert_array_equal(q.completed, (q.alpha < row.alpha.min()) | (q.alpha > row.alpha.max()))
        assert "Viterna" in q.completion_source and row.name in q.completion_source
        assert "Kirchhoff" in q.completion_model[np.searchsorted(q.alpha, np.radians(16.))]
        assert "Viterna" in q.completion_model[0] and "Kirchhoff" not in q.completion_model[0]
        for before, after in zip(row.tables(), q.tables()):
            np.testing.assert_array_equal(before, after[~q.completed])
        np.testing.assert_array_equal(q.Cl_circulation_data[~q.completed], row._prepared_circulation)
        assert q.in_gap(np.radians(-4.)) and q.gap_mask.sum() == 1
        lookup = _LiftLookup([q, q], [True, False])
        assert lookup.handled.all()
        a = np.radians([16.2, -25.3])
        lift, slope = lookup(a)
        np.testing.assert_array_equal(lift, [q.Cl_circulation(a[0]), q.Cl(a[1])])
        np.testing.assert_array_equal(slope, [q.Cl_circulation_slope(a[0]), q.Cl_slope(a[1])])
        assert q.Cl_circulation(a[0]) != q.Cl(a[0])
        assert abs(q.Cl_circulation(np.pi / 2)) < 1e-14


def test_blend_marks_only_the_contributing_completion():
    p = _complete(_section())
    other = _section()
    other.alpha = other.alpha * 1.5
    q = _complete(other)
    mixed = blend_tabulated(p, q, 0.5)
    np.testing.assert_array_equal(mixed.completed, (mixed.alpha < np.radians(-12.)) | (mixed.alpha > np.radians(14.)))
    right = blend_tabulated(p, q, 1.)
    np.testing.assert_array_equal(right.completed, (right.alpha < other.alpha[0]) | (right.alpha > other.alpha[-1]))
    assert not np.shares_memory(p.clone().completion_model, p.completion_model)
    with pytest.warns(RuntimeWarning, match="different alpha ranges"):
        tail = blend_tabulated(p, replace(other, alpha=other.alpha + 0.8), 0.25)
    assert tail.completed.all()
    assert np.isfinite(tail.a0)
    assert polar_stats(polar_limits([tail]), np.array([0.]), np.array([0.8]))["completion_mask"].all()


def test_missing_and_constant_moment():
    base = _section()
    p = _complete(replace(base, Cm_data=None))
    assert p.Cm_data is None and p.Cm(0.7) == 0.
    q = _complete(replace(base, Cm_data=-0.02))
    np.testing.assert_array_equal(q.Cm_data[~q.completed], -0.02)
    assert q.Cm(0.7) < -0.02


def test_sparse_input_fit_excludes_completed_angles():
    a = np.radians([-10., 0., 11.])
    base = TabulatedAirfoil(alpha=a, Cl_data=0.08 + 5.1 * a, Cd_data=[0.02, 0.01, 0.03])
    for p in (_complete(base), _complete(base).clone()):
        assert p.a0 == base.a0
        assert p.alpha_L0 == base.alpha_L0


@pytest.mark.parametrize("overrides", [{"aspect_ratio": 0.}, {"aspect_ratio": np.inf}, {"blend_deg": -1.},
                                        {"blend_deg": 90.}, {"blend_deg": 1e-20}, {"cd_max": np.nan}, {"cd_max": 0.}])
def test_invalid_completion_inputs(overrides):
    with pytest.raises(ValueError):
        complete_post_stall(_section(), **{"aspect_ratio": 8., "blend_deg": 6., **overrides})


def test_reject_invalid_tables():
    base = _section()
    for bad in (replace(base, alpha=base.alpha + 0.4), replace(base, Cl_data=-base.Cl_data),
                replace(base, Cd_data=-base.Cd_data),
                replace(base, gap_mask=[True]), _complete(base)):
        with pytest.raises(ValueError):
            _complete(bad)


def _solve(polar, model, angle):
    settings = SolverSettings(n_panels=10, n_chord=4, spacing="cosine")
    return solve_viscous(make_rectangular_wing(), FlightCondition(V_inf=30., alpha=np.radians(angle)),
                         settings, polar, model=model, tol=1e-10)


_POINTS = ("weissinger", "quarter_chord")
_ANGLES = (20, 23, 26, 30)


def _lifting_line(point, angles, n=10, max_iter=50, relaxation=1.):
    settings = LLTSettings(n_panels=n, n_chord=4, spacing="cosine", section_point=point)
    conditions = [FlightCondition(V_inf=30., alpha=np.radians(angle)) for angle in angles]
    return solve_viscous(make_rectangular_wing(), conditions, settings, _complete(_section()),
                         model="llt", tol=1e-10, max_iter=max_iter, relaxation=relaxation)


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:The alpha-correction coupling did not converge")
@pytest.mark.parametrize("point", _POINTS)
@pytest.mark.parametrize("n", [10, 20])
def test_lifting_line_sweep_roundoff(monkeypatch, point, n):
    """Perturb the strip lift input to every restart. Hold the primary path fixed."""
    import ventorum.viscous.alpha_correction as coupling

    recover = coupling._recover_llt

    def perturb(primary, newton, limit, polars, use_circ, cl0, *args):
        # Newton and the trajectory search share this array. Change both.
        cl0 *= 1 + k * np.finfo(float).eps
        return recover(primary, newton, limit, polars, use_circ, cl0, *args)

    angles = np.arange(15., 31.)
    reference = _lifting_line(point, angles, n, max_iter=150)
    assert any(r.converged and r.details.get("recovery_runs") for r in reference)
    monkeypatch.setattr(coupling, "_recover_llt", perturb)
    for k in (-4, -1, 1, 4):
        results = _lifting_line(point, angles, n, max_iter=150)
        for angle, before, after in zip(angles, reference, results, strict=True):
            case = f"{angle:g} deg, k={k}"
            assert after.converged == before.converged, case
            if before.converged:
                for name in ("gamma", "alpha_eff", "delta"):
                    expected = before.details[name]
                    np.testing.assert_allclose(after.details[name], expected, rtol=0,
                                               atol=1e-12 * np.max(abs(expected)), err_msg=case)
                np.testing.assert_array_equal(after.details["post_stall_strips"], before.details["post_stall_strips"])
                assert after.details["branch_change"] == before.details["branch_change"], case


def test_restart_uses_only_clean_sweep_starts(monkeypatch):
    """Keep the last clean tagged start. Do not continue an oscillating primary."""
    import ventorum.viscous.alpha_correction as coupling

    recover = coupling._recover_llt
    starts = []

    def observe(*args):
        starts.append(args[9:11])
        return recover(*args)

    monkeypatch.setattr(coupling, "_recover_llt", observe)
    clean, noisy, recovered = _lifting_line("quarter_chord", range(15, 22), max_iter=150)[-3:]
    assert noisy.converged and any("Spanwise circulation oscillates" in w for w in noisy.totals.trust.warnings)
    assert clean.converged and recovered.converged
    assert starts[-1][0] is clean and starts[-1][1] is noisy
    assert recovered.details["continuation_iterations"] == 0
    assert "continuation_CL" not in recovered.details


@pytest.mark.parametrize("k", [-4, 0, 4])
def test_restart_crossing_and_boundary_ties(k):
    """Keep equidistant crossings and simultaneous stall boundaries in a fixed order."""
    from ventorum.viscous.alpha_correction import _crossing_order, _trajectory_start, _trajectory_starts

    shift = k * np.finfo(float).eps
    x = np.array([-0.5, 0., 0.5])
    np.testing.assert_array_equal(_crossing_order(x, shift), [1, 0, 2])
    table = (x, np.array([0., 1., 0.]))
    # The horizontal line crosses at +/-0.25 rad. Prefer the lower angle.
    near = _trajectory_start([table], np.array([shift]), np.array([4.]), np.zeros(1),
                             np.array([0.5]), np.zeros(1))
    assert near[0] == pytest.approx(-0.375 - shift, abs=1e-14)
    # A line that grazes the middle knot has one crossing.
    tangent = _trajectory_start([table], np.zeros(1), np.array([4.]), np.zeros(1),
                                np.array([1. + shift]), np.zeros(1))
    assert tangent[0] == pytest.approx(-0.25, abs=1e-14)
    # Two strips enter stall together. A third is at the stall angle.
    starts = list(_trajectory_starts([table] * 3, np.zeros(3), np.full(3, 4.),
                                     np.array([0.5, 0.5 + shift, shift]), np.eye(3)))
    assert len(starts) == 2
    assert np.all(starts[1][0][:2] != 0.) and starts[1][0][2] == 0.


@pytest.mark.parametrize("k", [-4, 0, 4])
def test_restart_span_thresholds(k):
    """Reject borderline turns and alternating steps on both sides of the cutoffs."""
    from ventorum.viscous.alpha_correction import _has_strip_spike, _restart_oscillates

    shift = k * np.finfo(float).eps
    lattice = SimpleNamespace(width=np.ones(3), chord=np.ones(3), strip_surface=np.zeros(3, int),
                              control_edge_step=None)
    peak = np.array([0., 0.3 + shift, 0.])
    assert _has_strip_spike(peak, np.zeros(3, bool), np.full(3, 0.3), lattice)
    gamma = np.array([0., 1., 1. - 1e-6 + shift, 1., 0.])
    assert _restart_oscillates(None, [SimpleNamespace(gamma=gamma)])
    gamma[2] = 1. - 0.5e-6
    assert not _restart_oscillates(None, [SimpleNamespace(gamma=gamma)])


@pytest.mark.parametrize("k", [-4, 0, 4])
def test_restart_branch_thresholds(k):
    """Resolve round-off ties at stall and at the branch comparison threshold."""
    from ventorum.viscous.alpha_correction import (
        BRANCH_CL_DIFFERENCE, _distinct_restart, _SectionTrajectory, _restart_boundaries,
    )

    shift = k * np.finfo(float).eps
    line = _SectionTrajectory(_complete(_section()), False, 0., 2 * np.pi, 1.)
    assert not line.stalled(line.upper + shift)
    assert not line.stalled(line.lower + shift)
    assert line.stalled(line.lower - 1e-9)
    assert not _distinct_restart(BRANCH_CL_DIFFERENCE + shift)
    assert _distinct_restart(BRANCH_CL_DIFFERENCE + 1e-9)
    table = (np.array([-0.5, 0., 0.5]), np.array([0., 1., 0.]))
    post, edge = _restart_boundaries([table, table, None], np.array([shift, 0.5 + shift, 1.]),
                                     np.array([shift >= 0., True, False]))
    np.testing.assert_array_equal(post, [True, True, False])
    assert edge


@pytest.mark.slow
def test_restart_excludes_held_and_spiked_primary_starts():
    """The circulation check alone cannot qualify a primary start."""
    from ventorum.viscous.alpha_correction import _clean_restart_start

    held = _solve(_section(), "llt", 23.)
    assert held.converged and held.details["outside_table_strips"].any()
    assert not _clean_restart_start(held)
    spiked = _lifting_line("weissinger", range(15, 25), n=20, max_iter=150)[-1]
    assert spiked.converged and not spiked.details.get("recovery_runs")
    assert not any("Spanwise circulation oscillates" in w for w in spiked.totals.trust.warnings)
    assert not _clean_restart_start(spiked)


def _check_strip_lift(result, polar):
    assert result.converged
    assert result.residual_history[-1] < 1e-10
    data = result.details
    if data.get("recovery_runs"):
        # A restart rejects a root with a strip outside the polar table.
        assert not data["outside_table_strips"].any()
    elif data["outside_table_strips"].any():
        # A primary root can reach a held table end after another root
        # earlier in the sweep (seen on the Linux CI). It must carry the
        # polar range penalty.
        assert result.totals.trust.factors.get("polar_range", 0.0) > 0.0
    assert len(result.residual_history) == result.iterations + 1
    assert data["viscous_iterations"] == result.iterations
    if data.get("recovery_runs"):
        assert data["recovery_runs"] == len(data["recovery_residual_histories"])
        assert data["recovery_residual_histories"][-1][-1] == result.residual_history[-1]
        assert any("post-stall restart" in w for w in result.totals.trust.warnings)
        assert sum("trajectory starts" in w or "stall tags" in w for w in data["notes"]) == 1
        assert not any("Spanwise circulation oscillates" in w for w in result.totals.trust.warnings)
        assert result.iterations == data["primary_iterations"] + sum(map(len, data["recovery_residual_histories"]))
        # Check both sides of each turn on the full rectangular wing.
        lattice = data["lattice"]
        stall = data["post_stall_strips"].astype(int)
        assert np.all(abs(np.diff(stall, n=2)) < 2)
        gradient = np.diff(data["alpha_eff"]) * 2 / (lattice.width[1:] + lattice.width[:-1])
        limit = np.ptp(polar.Cl_data) / (lattice.chord * data["lift_slope_section"])
        turn = gradient[1:] * gradient[:-1] < 0
        assert np.all(np.minimum(abs(gradient[:-1]), abs(gradient[1:]))[turn] <= limit[1:-1][turn])
    _check_strip_equations(result, polar)


def _check_strip_equations(result, polar):
    """Check lift and angle closure even for a root rejected for its span load."""
    data = result.details
    cl = 2 * data["gamma"] / (result.condition.V_inf * data["lattice"].chord)
    np.testing.assert_allclose(cl, polar.Cl(data["alpha_eff"]), rtol=0, atol=1e-10)
    np.testing.assert_allclose(data["alpha_eff"], data["alpha0_section"] + cl / data["lift_slope_section"]
                               + data["delta"], rtol=1e-12, atol=1e-14)


def _check_failed_restart(result):
    """An unresolved strip problem cannot supply loads or a branch verdict.

    A sweep can also have a closed state with a correction of 90 deg or more,
    which the coupling refuses without a restart. The last bits of the angle
    decide if the sweep gets there.
    """
    assert not result.converged
    data = result.details
    assert not data["non_unique"] and "branches" not in data
    if "recovery_runs" not in data:
        assert np.max(np.abs(data["delta"])) >= np.pi / 2
        assert any("have a correction of 90 deg or more" in note for note in data["notes"])
        assert result.totals.trust.rating == "UNRELIABLE"
        return
    assert data["recovery_runs"] == len(data["recovery_residual_histories"]) > 0
    history = data.get("primary_residual_history", result.residual_history)
    assert data["primary_iterations"] == len(history) - 1
    assert history[-1] > 1e-10
    if "primary_residual_history" in data:
        assert result.residual_history[-1] < 1e-10
        assert not data["outside_table_strips"].any()
        _check_strip_equations(result, _complete(_section()))
        assert any("Spanwise circulation oscillates" in w for w in result.totals.trust.warnings)
        assert data["rejected_sawtooth"] > 0
        assert any("diagnosis only" in note for note in data["notes"])
    assert data["viscous_iterations"] == result.iterations
    assert result.iterations == data["primary_iterations"] + sum(map(len, data["recovery_residual_histories"]))
    assert result.totals.trust.factors["numerical"] >= NONCONVERGENCE_PENALTY
    assert any("Do not use these loads" in note for note in data["notes"])
    assert any(f"did not converge in {result.iterations} iterations" in note for note in data["notes"])


@pytest.fixture(params=["both", "tagged"])
def restart_passes(request, monkeypatch):
    """Check the full search and the tagged pass when the first pass has no starts."""
    import ventorum.viscous.alpha_correction as coupling

    if request.param == "tagged":
        monkeypatch.setattr(coupling, "_trajectory_starts", lambda *args: iter(()))
    return request.param


def test_restart_spike_uses_both_steps_and_local_mesh():
    """Detect isolated stall, attachment and sharp turns within one surface."""
    from ventorum.viscous.alpha_correction import _has_strip_spike

    lattice = SimpleNamespace(width=np.ones(3), chord=np.ones(3), strip_surface=np.zeros(3, int),
                              control_edge_step=None)
    scale = np.full(3, 0.3)
    flat = np.zeros(3, bool)
    peak = np.array([0., 0.2, 0.])
    assert not _has_strip_spike(peak, flat, scale, lattice)
    for mask in (np.array([False, True, False]), np.array([True, False, True])):
        assert _has_strip_spike(peak, mask, scale, lattice)
    lattice.width[:] = 0.5
    assert _has_strip_spike(peak, flat, scale, lattice)
    assert _has_strip_spike(-peak, flat, scale, lattice)
    assert not _has_strip_spike(np.array([0., 0.2, 0.5]), flat, scale, lattice)
    lattice.width[0] = 1.
    assert not _has_strip_spike(peak, flat, scale, lattice)
    lattice.chord[1] = 2.
    assert _has_strip_spike(peak, flat, scale, lattice)
    lattice.control_edge_step = np.array([True, False, False])
    assert not _has_strip_spike(peak, mask, scale, lattice)
    lattice.control_edge_step = None
    lattice.strip_surface[2] = 1
    assert not _has_strip_spike(peak, mask, scale, lattice)


@pytest.mark.parametrize("point,n,angles", [
    ("weissinger", 20, (23,)),
    ("quarter_chord", 20, (20,)),
    ("weissinger", 40, (23, 30)),
    ("quarter_chord", 40, (20,)),
    ("weissinger", 80, (20, 23)),
])
def test_lifting_line_uses_clean_trajectory_starts_first(point, n, angles):
    """Keep clean roots of ordinary Newton, even if stall tags give a different root."""
    polar = _complete(_section())
    for angle in angles:
        result, = _lifting_line(point, [angle], n, max_iter=150)
        _check_strip_lift(result, polar)
        assert any("trajectory starts" in note for note in result.details["notes"])
        assert result.iterations - result.details["primary_iterations"] <= 150
        if (point, n, angle) == ("weissinger", 20, 23):
            assert result.details["recovery_runs"] == 2
            assert result.details["rejected_sawtooth"] == 0
        if (point, n, angle) == ("weissinger", 80, 20):
            # The first root oscillates. The next start gives a usable root.
            assert result.details["recovery_runs"] == 2
            assert result.details["rejected_sawtooth"] == 1


@pytest.mark.parametrize("point,n,angle", [
    ("weissinger", 20, 20), ("weissinger", 40, 26), ("weissinger", 80, 26), ("weissinger", 80, 30),
    ("quarter_chord", 40, 23), ("quarter_chord", 40, 26), ("quarter_chord", 80, 26),
])
def test_lifting_line_rejects_isolated_spikes(point, n, angle):
    """Check the previously accepted trajectory roots against the new span test."""
    result, = _lifting_line(point, [angle], n, max_iter=150)
    assert result.details["rejected_spikes"] > 0
    assert any("strip spike" in note for note in result.details["notes"])
    assert result.iterations <= 3 * 150
    if point == "weissinger" and (n, angle) in ((20, 20), (80, 30)):
        # A later start in the first pass supplies a resolved root.
        _check_strip_lift(result, _complete(_section()))
        assert any("trajectory starts" in note for note in result.details["notes"])
        assert result.iterations - result.details["primary_iterations"] <= 150
        assert result.details["recovery_runs"] > result.details["rejected_spikes"]
    else:
        _check_failed_restart(result)


@pytest.mark.parametrize("point", _POINTS)
@pytest.mark.parametrize("angle", (15, *_ANGLES))
def test_lifting_line_past_stall_and_mesh_refinement(point, angle, restart_passes):
    """Test closure or rejection on every mesh. Compare CL only for actual roots."""
    polar = _complete(_section())
    lift = []
    # The span tests can reject all roots. Exclude the diagnostic
    # loads of failed solves from the mesh comparison.
    unresolved = {
        "weissinger": {10: (26, 30), 20: (20, 30), 40: (23, 26, 30)},
        "quarter_chord": {10: (), 20: _ANGLES, 40: _ANGLES},
    }
    for n in (10, 20, 40):
        # Each pass has the same limit.
        limit = 50 if n == 10 else 150
        result, = _lifting_line(point, [angle], n, limit)
        primary = result.details.get("primary_iterations", result.iterations)
        if restart_passes == "tagged":
            assert primary <= limit and result.iterations - primary <= limit
        else:
            assert primary <= limit and result.iterations - primary <= 2 * limit
        assert result.details["factorization_count"] == 1
        if restart_passes == "tagged" and n == 20 and (point, angle) == ("weissinger", 23):
            # The tagged root that passed the circulation check has isolated stalled strips.
            assert result.details["rejected_sawtooth"] > 0
            assert result.details["recovery_runs"] > result.details["rejected_sawtooth"]
            assert result.details["rejected_spikes"] > 0
            _check_failed_restart(result)
            continue
        if angle in unresolved[point][n] and not result.converged:
            _check_failed_restart(result)
            continue
        _check_strip_lift(result, polar)
        lift.append(result.totals.CL)
        if n == 10 and (point, angle) == ("quarter_chord", 20):
            assert result.details["non_unique"]
            assert len(result.details["branches"]) >= 2
        for branch in result.details.get("branches", []):
            assert branch.converged
            assert branch.totals.trust.factors["post_stall_branch"] > 0
            assert any("Non-unique post-stall solution" in w for w in branch.totals.trust.warnings)
    if angle == 15:
        assert len(lift) == 3
    if len(lift) >= 2:
        assert np.ptp(lift) < 0.08


@pytest.mark.parametrize("point", _POINTS)
def test_lifting_line_post_stall_sweep(point):
    """Check the branch notes, lift curvature and strip angles from 15 to 30 deg."""
    polar = _complete(_section())
    results = _lifting_line(point, range(15, 31), max_iter=150)
    # On the reference machine, incidence factors 1 + k eps for k = -8
    # to 8 gave at most five Weissinger failures and four quarter-chord
    # failures, with and without the restart round-off margins. The
    # quarter-chord primary at 22 deg can change the sweep start and
    # leave 22 to 25 deg unresolved. The bounds add one failure because
    # the primary path on other platforms (for example the Linux CI)
    # can differ.
    failed = [angle for angle, result in zip(range(15, 31), results, strict=True) if not result.converged]
    assert len(failed) <= (6 if point == "weissinger" else 5), failed
    for result in results:
        if not result.converged:
            _check_failed_restart(result)
        else:
            _check_strip_lift(result, polar)
    assert any(r.converged and r.details.get("recovery_runs") for r in results)
    # The two searches used separately missed different sweep points.
    # A restart that converges at these angles must be clean.
    for angle in ((17, 23, 24) if point == "weissinger" else (21,)):
        recovered = results[angle - 15]
        if recovered.converged and recovered.details.get("recovery_runs"):
            assert not any("Spanwise circulation oscillates" in w for w in recovered.totals.trust.warnings)
    assert sum(results[a - 15].converged for a in ((17, 23, 24) if point == "weissinger" else (21,))) >= 1
    for prev, cur in zip(results, results[1:]):
        if not (prev.converged and cur.converged):
            assert not cur.details["branch_change"]
            continue
        change = not np.array_equal(prev.details["post_stall_strips"], cur.details["post_stall_strips"])
        # A continuation that reaches another root reports a branch change
        # (on the reference machine: Weissinger at 24 deg, same strip pattern).
        continued_other = abs(cur.details.get("continuation_CL", cur.totals.CL) - cur.totals.CL) > 0.02
        if continued_other:
            assert any("branch change" in note and "continuation" in note for note in cur.details["notes"])
            change = True
        assert cur.details["branch_change"] == change
        assert any("branch change" in note for note in cur.details["notes"]) == change
        if cur.details.get("recovery_runs"):
            assert 0 <= cur.details["continuation_iterations"] <= 32
            if "continuation_CL" in cur.details and not change:
                assert cur.details["continuation_CL"] == pytest.approx(cur.totals.CL, abs=1e-3)
        if not change:
            # A primary solve can already carry the oscillation warning.
            jump = np.degrees(cur.details["alpha_eff"] - prev.details["alpha_eff"])
            assert np.average(abs(jump), weights=cur.details["lattice"].width) < 3.
    for left, mid, right in zip(results, results[1:], results[2:]):
        if not (left.converged and mid.converged and right.converged):
            continue
        if not mid.details["branch_change"] and not right.details["branch_change"]:
            assert abs(left.totals.CL - 2 * mid.totals.CL + right.totals.CL) < 0.04


def test_lifting_line_continuation_matches_small_incidence_steps(monkeypatch):
    """Rebuild the system at each small incidence step to check the branch independently."""
    import ventorum.viscous.alpha_correction as coupling

    before, after = _lifting_line("weissinger", range(15, 25), max_iter=150)[-2:]
    assert before.converged and after.converged
    np.testing.assert_array_equal(before.details["post_stall_strips"], after.details["post_stall_strips"])
    solve = coupling._solve_condition

    def start_at_neighbour(*args):
        if args[9] is None:
            return solve(*args[:9], coupling._independent(before), *args[10:])
        return solve(*args)

    monkeypatch.setattr(coupling, "_solve_condition", start_at_neighbour)
    fine = _lifting_line("weissinger", np.linspace(23., 24., 21)[1:], max_iter=8)
    assert all(r.converged and not r.details.get("recovery_runs") for r in fine)
    continued = fine[-1]
    assert after.details["continuation_CL"] == pytest.approx(continued.totals.CL, abs=1e-10)
    assert any("Spanwise circulation oscillates" in w for w in continued.totals.trust.warnings)
    assert after.details["branch_change"]
    assert not any("Spanwise circulation oscillates" in w for w in after.totals.trust.warnings)
    # The largest strip jump goes in opposite directions on the two branches.
    jump = after.details["alpha_eff"] - before.details["alpha_eff"]
    strip = np.argmax(abs(jump))
    assert jump[strip] * (continued.details["alpha_eff"][strip] - before.details["alpha_eff"][strip]) < 0


def test_lifting_line_prefers_clean_continuation():
    """Keep both clean branches and return the one reached from the neighbour."""
    before, result = _lifting_line("weissinger", [16, 19, 20], n=40, max_iter=150)[-2:]
    assert before.converged and before.details["recovery_runs"]
    assert "continuation_CL" not in before.details
    _check_strip_lift(result, _complete(_section()))
    data = result.details
    assert data["branch_change"] and data["non_unique"]
    assert any("selected the continued root" in note for note in data["notes"])
    assert data["continuation_CL"] == result.totals.CL
    assert data["branches"][0] is result
    other = data["branches"][1]
    assert other.converged and abs(other.totals.CL - result.totals.CL) > 1e-3
    assert not any("Spanwise circulation oscillates" in w for w in other.totals.trust.warnings)
    _check_strip_equations(other, _complete(_section()))
    runs = data["recovery_residual_histories"][-4:]
    assert all(len(run) <= 9 and run[-1] < 1e-10 for run in runs)
    assert sum(len(run) - 1 for run in runs) == data["continuation_iterations"] <= 32
    assert result.iterations <= 3 * 150 + 36


def test_restart_root_above_the_correction_limit_is_no_branch(monkeypatch):
    """The 90 deg limit of the correction also applies to the restart root next to a continued root."""
    import ventorum.viscous.alpha_correction as coupling

    def branches():
        return _lifting_line("weissinger", [16, 19, 20], n=40, max_iter=150)[-1].details["branches"]

    continued, restart, *others = [branch.totals.CL for branch in branches()]
    recover = coupling._recover_llt

    def turned(*args, **kwargs):
        out = recover(*args, **kwargs)
        if "alternative" in out:
            root = out["alternative"][0]
            root["delta"] = root["delta"] + np.pi
        return out

    monkeypatch.setattr(coupling, "_recover_llt", turned)
    assert [branch.totals.CL for branch in branches()] == [continued, *others]


def test_lifting_line_restart_continues_the_last_recovered_branch(restart_passes):
    """A repeated incidence needs only one tagged start. Follow each strip on this branch."""
    polar = _complete(_section())
    results = _lifting_line("quarter_chord", [20., 20., 20.01, 20.02])
    for result in results:
        _check_strip_lift(result, polar)
        assert not result.details["branch_change"]
    repeat = results[1]
    if restart_passes == "tagged":
        assert repeat.details["recovery_runs"] == 1
        assert repeat.iterations == repeat.details["primary_iterations"] + 1
    else:
        for result in results[:2]:
            data = result.details
            assert any("stall tags" in note for note in data["notes"])
            assert data["rejected_sawtooth"] > 0
            assert data["recovery_runs"] > data["rejected_sawtooth"]
            assert 50 < result.iterations - data["primary_iterations"] <= 100
        assert len(repeat.details["recovery_residual_histories"][-1]) == 1
    np.testing.assert_array_equal(repeat.details["delta"], results[0].details["delta"])
    angles = np.degrees([r.details["alpha_eff"] for r in results])
    assert np.max(np.abs(np.diff(angles, axis=0))) < 0.1
    steps = np.diff([r.totals.CL for r in results[1:]])
    assert abs(steps[1] - steps[0]) < 0.01 * abs(steps[0])


@pytest.mark.parametrize("point", _POINTS)
def test_lifting_line_sweep_in_both_directions(point):
    """Check the last converged neighbour separately on each side of zero."""
    polar = _complete(_section())
    angles = [0, 17, -17, 18, -18, 19, -19, 20, -20, 21, -21, 22, -22]
    results = _lifting_line(point, angles, max_iter=60)
    assert results[0].converged and not results[0].details["branch_change"]
    for side in (results[1::2], results[2::2]):
        previous = results[0]
        for result in side:
            if result.converged:
                _check_strip_lift(result, polar)
            else:
                _check_failed_restart(result)
            changed = not np.array_equal(previous.details["post_stall_strips"], result.details["post_stall_strips"])
            assert result.details["branch_change"] == (previous.converged and result.converged and changed)
            previous = result


# Generated with the alpha_correction module from 06681c2, before the
# restart. Run _lifting_line(point, [angle]) on the CPU and record the
# four totals and the independent strip circulations [m^2/s] in order.
# CDp and Cm have the profile drag with the local speed |W| of each
# section (a later change of the loads).
@pytest.mark.parametrize("point,angle,totals,gamma", [
    ("weissinger", 4, (0.35540324032945775, 0.005186062259795921, 0.012725104922470615, -0.12716865944048605),
     [6.174352030837, 6.176991340641219, 6.1583449747478385, 6.094772896549224, 5.949492688666333,
      5.665295316262655, 5.148815124829284, 4.263307654058331, 2.8791167778503413, 1.026009732418483]),
    ("weissinger", 20, (1.07995792766192, 0.058764519716281015, 0.07130949811548294, -0.33253151382842416),
     [18.103253494098205, 18.020689077240437, 17.277699097663827, 15.316270772551922, 15.147429545761486,
      18.893744077704874, 18.792674625925592, 16.526563852650792, 11.399119908454482, 4.084368788922514]),
    ("quarter_chord", 26, (0.9391372141562097, 0.05346061112431183, 0.17536000444026906, -0.34494099659580074),
     [14.324093254662351, 14.28468293311398, 14.296187783909144, 14.30720053708039, 14.333655077121684,
      14.391763358155025, 14.506056630522878, 15.358237253455384, 15.138762039692573, 6.390271830320282]),
])
def test_lifting_line_parent_bits(point, angle, totals, gamma):
    result, = _lifting_line(point, [angle])
    assert result.converged and not result.details.get("recovery_runs")
    # The values are bit-identical on the machine that made them. Other BLAS
    # builds differ by round-off (up to 5.5e-15 relative on the Linux CI).
    np.testing.assert_allclose(result.details["gamma"][10:], gamma, rtol=1e-12, atol=0)
    np.testing.assert_allclose([getattr(result.totals, k) for k in ("CL", "CDi", "CDp", "Cm")], totals,
                               rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("point", _POINTS)
@pytest.mark.parametrize("n,k", [
    (10, 0),
    pytest.param(10, -1, marks=pytest.mark.slow),
    pytest.param(10, 4, marks=pytest.mark.slow),
    pytest.param(20, -1, marks=pytest.mark.slow),
    pytest.param(20, 4, marks=pytest.mark.slow),
])
def test_lifting_line_keeps_converged_roots(monkeypatch, point, n, k):
    """A recovery must also keep later successes in the same sweep."""
    import ventorum.viscous.alpha_correction as coupling

    def cases():
        if k:
            angles = np.arange(15., 31.) * (1 + k * np.finfo(float).eps)
            return _lifting_line(point, angles, n, max_iter=150)
        return [_lifting_line(point, [angle], max_iter=60)[0] for angle in (4, *_ANGLES)] + _lifting_line(
            point, range(15, 31), max_iter=150)

    with monkeypatch.context() as patch, warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The alpha-correction coupling did not converge")
        patch.setattr(coupling, "_recover_llt", lambda primary, *args: primary)
        original = cases()
    assert original[0].converged and any(r.converged and r.details["post_stall"] for r in original)
    results = cases()
    if k:
        # The primary solve alone can change the start at a later angle.
        # Compare the two methods at the same perturbed incidence.
        bound = {"weissinger": {10: 5, 20: 6}, "quarter_chord": {10: 4, 20: 4}}
        # Count a state above the limit of the correction (90 deg) apart: its strip equations are solved.
        limited = [any("to a usable state" in note for note in r.details["notes"]) for r in results]
        assert sum(limited) <= (1 if (point, n) == ("quarter_chord", 10) else 0)
        assert sum(not r.converged and not large for r, large in zip(results, limited)) <= bound[point][n]
        assert any(r.converged and r.details.get("recovery_runs") for r in results)
    for before, after in zip(original, results, strict=True):
        if after.details.get("recovery_runs"):
            if after.converged:
                _check_strip_lift(after, _complete(_section()))
            else:
                _check_failed_restart(after)
        if before.converged:
            assert after.converged
            np.testing.assert_array_equal(after.residual_history, before.residual_history)
            for key in ("gamma", "alpha_eff", "delta"):
                np.testing.assert_array_equal(after.details[key], before.details[key])
            for key in ("CL", "CDi", "CDp", "Cm"):
                assert getattr(after.totals, key) == getattr(before.totals, key)
            assert after.details["non_unique"] == before.details["non_unique"]
            for b, a in zip(before.details.get("branches", []), after.details.get("branches", []), strict=True):
                np.testing.assert_array_equal(a.details["gamma"], b.details["gamma"])


@pytest.mark.parametrize("limit", [1, 12])
def test_lifting_line_post_stall_iteration_limit(limit, restart_passes):
    """Each restart method has its own budget. Do not report a branch on failure."""
    with pytest.warns(RuntimeWarning, match="did not converge"):
        result, = _lifting_line("weissinger", [26], max_iter=limit, relaxation=0.1)
    assert not result.converged and result.details["primary_iterations"] == limit
    _check_failed_restart(result)
    if restart_passes == "tagged":
        assert result.iterations == 2 * limit
    else:
        assert list(map(len, result.details["recovery_residual_histories"])) == [limit, limit]
        assert result.iterations == 3 * limit
    assert result.totals.trust.factors["numerical"] >= NONCONVERGENCE_PENALTY
    assert not result.details["non_unique"] and "branches" not in result.details
    if limit == 12:
        if restart_passes == "tagged":
            assert result.details["recovery_runs"] == 1
        else:
            assert result.details["recovery_runs"] == 2
        assert result.residual_history[-1] > 1e-10
    with pytest.warns(RuntimeWarning, match="did not converge"):
        direct, = _lifting_line("weissinger", [26], max_iter=limit)
    _check_failed_restart(direct)
    if restart_passes == "tagged":
        assert direct.iterations - direct.details["primary_iterations"] == limit
    else:
        assert direct.iterations - direct.details["primary_iterations"] == 2 * limit


@pytest.mark.parametrize("angle", [26, 30])
def test_lifting_line_rejects_all_oscillating_roots(angle):
    """Reject converged candidates when every root trips the circulation check."""
    with pytest.warns(RuntimeWarning, match="did not converge"):
        result, = _lifting_line("weissinger", [angle])
    assert not result.converged
    assert result.details["rejected_sawtooth"] >= 1
    assert result.details["recovery_runs"] > 1
    assert min(h[-1] for h in result.details["recovery_residual_histories"]) < 1e-10
    assert any("saw-tooth" in s for s in result.details["notes"])
    assert result.details["primary_residual_history"][-1] > 1e-10
    assert result.residual_history[-1] < 1e-10
    assert not result.details["outside_table_strips"].any()
    cl = 2 * result.details["gamma"] / (result.condition.V_inf * result.details["lattice"].chord)
    np.testing.assert_allclose(cl, _complete(_section()).Cl(result.details["alpha_eff"]), rtol=0, atol=1e-10)
    assert result.totals.trust.factors["numerical"] >= NONCONVERGENCE_PENALTY
    assert "branches" not in result.details


def test_lifting_line_checks_circulation_without_lattice_statistics(monkeypatch):
    """The trust check can use individual surface circulations instead of batch statistics."""
    import ventorum.viscous.alpha_correction as coupling

    monkeypatch.setattr(coupling, "lattice_spanwise_stats", lambda *_: None)
    with pytest.warns(RuntimeWarning, match="did not converge"):
        failed, = _lifting_line("weissinger", [26])
    _check_failed_restart(failed)
    assert failed.details["rejected_sawtooth"] > 0


def test_stall_tags_fill_only_ambiguous_runs_on_one_surface():
    """Single crossings reset a tag. Unambiguous strips and wing ends break runs."""
    from ventorum.viscous.alpha_correction import _stall_tags

    previous = np.array([0, 0, 0, 1, 0, 1, 0, 1, 0, 0], bool)
    multiple = np.array([0, 1, 1, 1, 1, 0, 1, 1, 1, 0], bool)
    single = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1], bool)
    surfaces = np.array([0] * 9 + [1])
    tags = _stall_tags(previous, multiple, single, surfaces)
    np.testing.assert_array_equal(tags, [1, 1, 1, 1, 0, 0, 0, 1, 0, 1])
    np.testing.assert_array_equal(previous, [0, 0, 0, 1, 0, 1, 0, 1, 0, 0])


def test_trajectory_start_at_a_knot_and_on_a_negative_branch():
    """A tangent at a knot counts. Reverse the order of the crossings at negative stall."""
    from ventorum.viscous.alpha_correction import _trajectory_start

    angles = np.array([-0.5, -0.25, 0.])
    tangent = (angles, np.array([-1., -0.5, -1.]))
    double = (angles, np.array([0., -1., 0.]))
    # With no change of lift the line is horizontal at Cl = -0.5.
    # At the double intersection, choose -0.125 rad over -0.375 rad.
    tables = [tangent, double, None, double]
    start = _trajectory_start(tables, np.zeros(4), np.full(4, 4.), np.full(4, 0.1),
                              np.array([-0.5, -0.5, -0.5, 1.]), np.zeros(4))
    np.testing.assert_array_equal(start, [-0.125, 0., 0.1, 0.1])
    stalled = _trajectory_start(tables, np.zeros(4), np.full(4, 4.), np.full(4, 0.1),
                                np.array([-0.5, -0.5, -0.5, 1.]), np.zeros(4), np.ones(4, bool))
    np.testing.assert_array_equal(stalled, [-0.125, -0.25, 0.1, 0.1])


def test_trajectory_target_uses_the_cubic_and_updates_tags():
    """Intersect the interpolated lift law at each new operating point."""
    from ventorum.viscous.alpha_correction import _SectionTrajectory

    polar = _complete(_section())
    # With this response the inclined line crosses all three branches.
    d = 1.
    slope = 2 * np.pi
    line = _SectionTrajectory(polar, False, 0., slope, d)
    for angle in (13., 26., 5., 30.):
        a = np.radians(angle)
        c = polar.Cl(a)
        turn = a - c / slope
        roots = line.crossings(c + d * turn)
        np.testing.assert_allclose(polar.Cl(roots) * (1 - d / slope) + d * roots, c + d * turn,
                                   rtol=0, atol=1e-13)
        assert np.min(abs(roots - a)) < 1e-13
        if angle == 13.:
            assert len(roots) == 3


def test_negative_stall_restart_uses_the_circulation_curve():
    """Mirror the positive case at negative incidence and give pressure a different law."""
    p = _complete(_section())
    polar = TabulatedAirfoil(alpha=-p.alpha[::-1], Cl_data=-p.alpha[::-1] * 5.,
                             Cl_circulation_data=-p.Cl_data[::-1], Cd_data=p.Cd_data[::-1])
    with pytest.warns(RuntimeWarning, match="did not converge"):
        failed = _solve(polar, "llt", -26.)
    assert not failed.converged and failed.details["strip_circulation_lift"].all()
    assert failed.details["rejected_sawtooth"] > 0
    cl = 2 * failed.details["gamma"] / (failed.condition.V_inf * failed.details["lattice"].chord)
    np.testing.assert_allclose(cl, polar.Cl_circulation(failed.details["alpha_eff"]), rtol=0, atol=1e-10)
    result = _solve(polar, "llt", -17.)
    assert result.converged and result.details["strip_circulation_lift"].all()
    assert result.details["recovery_runs"] >= 1
    cl = 2 * result.details["gamma"] / (result.condition.V_inf * result.details["lattice"].chord)
    np.testing.assert_allclose(cl, polar.Cl_circulation(result.details["alpha_eff"]), rtol=0, atol=1e-10)


@pytest.mark.parametrize("model", ["vlm", "llt"])
def test_off_keeps_the_fixed_table_and_the_wing_bits(model):
    raw = _section()
    before = _solve(raw, model, 23.)
    completed = _complete(raw)
    after = _solve(raw, model, 23.)
    assert before.converged and after.converged and before.details["outside_table_strips"].any()
    assert "polar_completion" not in after.totals.trust.factors
    assert before.totals.to_dict() == after.totals.to_dict()
    np.testing.assert_array_equal(before.residual_history, after.residual_history)
    for name in ("alpha_eff", "gamma", "delta", "outside_table_strips"):
        np.testing.assert_array_equal(before.details[name], after.details[name])
    for x, y in zip(raw.tables(), _section().tables()):
        np.testing.assert_array_equal(x, y)
    inside = _solve(completed, model, 4.)
    assert inside.converged and "polar_completion" not in inside.totals.trust.factors


@pytest.mark.parametrize("model,angle", [("vlm", 26.), ("llt", 26.), ("llt", 17.)])
def test_v1_past_stall_uses_final_span_and_absolute_lift(model, angle):
    raw = _section()
    p = _complete(raw)
    if model == "llt" and angle == 26.:
        with pytest.warns(RuntimeWarning, match="did not converge"):
            result = _solve(p, model, angle)
        assert not result.converged and not result.details["outside_table_strips"].any()
        assert result.details["rejected_sawtooth"] > 0
    else:
        result = _solve(p, model, angle)
        assert result.converged and not result.details["outside_table_strips"].any()
    angles = result.details["alpha_eff"]
    flags = (angles > raw.alpha[-1]) | (angles < raw.alpha[0])
    assert flags.any() and not flags.all()
    width = result.details["lattice"].width
    lift = width * np.abs(result.spanwise[0].local_lift)
    span_part = width[flags].sum() / width.sum()
    lift_part = lift[flags].sum() / lift.sum()
    trust = result.totals.trust
    assert trust.factors["polar_completion"] == pytest.approx(0.30 * max(span_part, lift_part))
    assert trust.factors["polar_range"] == 0.
    assert any("Viterna" in w and f"{span_part:.3%}" in w and f"{lift_part:.3%}" in w for w in trust.warnings)
    np.testing.assert_allclose(result.spanwise[0].Cd_profile, p.Cd(angles), atol=1e-13, rtol=1e-12)


def test_first_interval_endpoints_mixed_strips_and_hold():
    p = _complete(_section())
    limits = polar_limits([p, LinearAirfoil(), p, p])

    def trust(angles):
        stats = polar_stats(limits, np.zeros(4), np.radians(angles))
        return evaluate_aerodynamic_trust(8., polar=stats, solver_type="viscous_vlm")

    assert "polar_completion" not in trust([-12, 20, 14, 0]).factors
    assert trust([-12.01, 20, 14, 0]).factors["polar_completion"] == pytest.approx(0.075)
    both = trust([-12.01, 20, 14.01, 91])
    assert both.factors["polar_completion"] == pytest.approx(0.225)
    assert both.factors["polar_range"] == 0.30


def test_trust_with_centres_only_and_zero_load():
    p = _complete(_section())
    stats = polar_stats(polar_limits([p] * 4), np.zeros(4), np.radians([15., 0., 0., 0.]))
    sections = [SpanwiseResult(y=np.array(y), Cl=np.zeros(2), local_lift=np.zeros(2))
                for y in ([0., 2.], [1., 1.])]
    result = evaluate_aerodynamic_trust(8., polar=stats, spanwise_list=sections, solver_type="viscous_panel3d")
    assert result.factors["polar_completion"] == pytest.approx(0.30 * 2 / 6)
    assert any("0.000% of absolute lift" in msg for msg in result.warnings)
    assert any("estimated" in msg for msg in result.warnings)
    # Fourier uses its linear fit. The drag and moment reads stay at zero lift.
    assert "polar_completion" not in evaluate_aerodynamic_trust(8., polar=stats, solver_type="fourier").factors


@pytest.mark.gpu
@pytest.mark.parametrize("model,angle", [("vlm", 26.), ("llt", 26.), ("llt", 17.)])
def test_gpu_completed_polar(monkeypatch, model, angle):
    from ventorum.aero import vortex

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available.")
    monkeypatch.setenv("VENTORUM_TORCH_DEVICE", "cuda")
    saved = vortex._kernel_backend
    p = _complete(_section())
    try:
        vortex.set_kernel_backend("numpy")
        cpu = _solve(p, model, angle)
        vortex.set_kernel_backend("torch")
        gpu = _solve(p, model, angle)
        if model == "llt" and angle == 26.:
            assert not cpu.converged and not gpu.converged
            assert cpu.details["rejected_sawtooth"] and gpu.details["rejected_sawtooth"]
        else:
            assert cpu.converged and gpu.converged
        assert gpu.totals.trust.factors["polar_completion"] == pytest.approx(
            cpu.totals.trust.factors["polar_completion"], rel=1e-12, abs=1e-14)
        for name in ("CL", "CDi", "CDp", "Cm"):
            assert getattr(gpu.totals, name) == pytest.approx(getattr(cpu.totals, name), rel=1e-12, abs=1e-14)
    finally:
        vortex.set_kernel_backend(saved)
