"""Section data coverage at the solved strip angles of the viscous coupling."""

import copy
import math
import pickle
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from test_alpha_correction import make_flapped_wing, make_rectangular_wing, plateau_polar
from ventorum.aero import polar_source_v2d as v2d
from ventorum.aero.polar_cache import PolarCache
from ventorum.aero.polar_table import build_polar_table
from ventorum.aero.polar_table import _SourcePolar
from ventorum.core.datatypes import FlightCondition, LinearAirfoil, SolverSettings, TabulatedAirfoil, _LiftLookup
from ventorum.core.trust import evaluate_aerodynamic_trust
from ventorum.utils import parallel
from ventorum.viscous import coverage as cov
from ventorum.viscous.alpha_correction import solve_viscous


def _data(deg):
    """Return smooth section coefficients [-] at angles in deg."""
    a = np.radians(np.asarray(deg) + 3.0)
    cl = 2 * np.pi * a - 3 * a**3
    return cl, 0.01 + 0.025 * cl**2, -0.04 + 0.02 * a


def _fixed(deg, gap=None):
    cl, cd, cm = _data(deg)
    return TabulatedAirfoil(alpha=np.radians(deg), Cl_data=cl, Cd_data=cd, Cm_data=cm,
                            Cl_circulation_data=cl, gap_mask=gap)


@pytest.fixture
def requests(monkeypatch):
    """Record the calls to the section solver. Keep the source checks active."""
    calls = []

    def solve(shape, alpha_deg, Re, **options):
        deg = np.asarray(alpha_deg)
        calls.append((deg, Re, options, shape.coords.copy()))
        cl, cd, cm = _data(deg)
        return SimpleNamespace(alpha=deg, Cl=cl, Cl_circulation=cl, Cd=cd, Cm=cm,
                               converged=np.ones(len(deg), bool), reason=[""] * len(deg))

    monkeypatch.setattr(v2d, "solve_viscous", solve)
    return calls


def _solve(polar, model="vlm", alpha=4.0, **kwargs):
    wing = make_rectangular_wing(aspect_ratio=4.0, shape="0012")
    panel = model == "panel3d"
    settings = SolverSettings(n_panels=4 if panel else 12, n_chord=10 if panel else 4,
                              spacing="cosine", panel_backend="numpy", panel_cache=False)
    case = FlightCondition(V_inf=30.0, alpha=np.radians(alpha))
    return solve_viscous(wing, case, settings, polar, model=model, tol=1e-10, **kwargs)


@pytest.mark.parametrize("model", ["vlm", "llt", "panel3d"])
def test_tip_hold_and_gap_shares_use_width_and_lift(model):
    deg = np.arange(0.0, 11.0)
    polar = _fixed(deg, gap=deg[:-1] == 1)
    with pytest.warns(RuntimeWarning, match="bridges"):
        result = _solve(polar, model)
    d = result.details
    angle = d["alpha_eff"]
    held = angle < 0
    gap = (angle > np.radians(1.0)) & (angle < np.radians(2.0))
    # In the lattice models the held tip strips need a correction above 90 deg:
    # the state is refused, but the strip equations are solved.
    refused = model != "panel3d"
    assert result.converged != refused and result.residual_history[-1] < 1e-10
    assert (np.abs(d["delta"]).max() >= np.pi / 2) == refused
    assert held.any() and not held.all() and gap.any()
    np.testing.assert_array_equal(d["outside_table_strips"], held)
    np.testing.assert_array_equal(d["polar_gap_strips"], gap)
    half = np.diff(-np.cos(np.linspace(0, np.pi, len(angle) // 2 + 1)))
    width = np.r_[half[::-1], half]
    lift = np.abs(result.spanwise[0].local_lift) * width
    coverage = d["polar_coverage"]
    for label, mask in (("held", held), ("gap", gap)):
        assert coverage[label + "_span"] == pytest.approx(width[mask].sum() / width.sum())
        assert coverage[label + "_lift"] == pytest.approx(lift[mask].sum() / lift.sum())
    # A held end value keeps the full penalty, whatever its share.
    assert result.totals.trust.factors["polar_range"] == 0.30
    assert any("span" in n and "lift" in n and "held" in n and "gap" in n
               for n in result.totals.trust.warnings)
    assert any("held" in n and "gap" in n for n in d["notes"])
    np.testing.assert_array_equal(result.spanwise[0].Cd_profile[held], polar.Cd_data[0])


@pytest.mark.parametrize("model,mode", [("vlm", "one_variable"), ("llt", "one_variable"),
                                         ("vlm", "two_variable"), ("panel3d", "one_variable")])
def test_live_section_extends_past_zero_lift(requests, tmp_path, model, mode):
    source = v2d.Ventorum2DPolarSource(cache=PolarCache(tmp_path), n_panels=80)
    args = dict(section="0012", Re=4e5, alphas_deg=np.arange(0., 11.),
                ncrit=6.0, xtr=(0.6, 0.8), height=1.2, wake_length=1.25)
    source.polar(**args)
    polar = source.polar(**args).clone()
    assert len(requests) == 1
    result = _solve(polar, model, decambering=mode)
    assert result.converged
    assert len(requests) == 2 and min(requests[-1][0]) < -3
    assert requests[1][1:3] == requests[0][1:3]
    np.testing.assert_array_equal(requests[0][3], requests[1][3])
    assert min(polar.alpha) == 0
    assert min(result.details["alpha_eff"]) < 0
    assert not result.details["outside_table_strips"].any()
    assert not result.details["polar_gap_strips"].any()
    assert not any(result.details["polar_coverage"].values())
    assert result.totals.trust.factors["polar_range"] == 0
    extended = result.details["polar_extended"]
    assert len(extended) >= 1 and all(e["Re"] == pytest.approx(4e5) for e in extended)
    assert all(min(e["new_alpha_deg"]) < 0 and not set(e["new_alpha_deg"]) & set(np.arange(0., 11.))
               for e in extended)
    assert any("extended from their live source" in n for n in result.details["notes"])


def test_built_table_preserves_grid_and_loads_converge(requests):
    reference = _solve(_fixed(np.arange(-10., 11., 0.0625)))
    errors = []
    for step in (1., 0.5, 0.25):
        source = v2d.Ventorum2DPolarSource(cache=False, ncrit=7., xtr=(0.7, 0.8))
        grid = np.arange(0., 11., step)
        table = build_polar_table(source, "0012", [1e6, 3e6], grid, workers=1)
        solved = _solve(table)
        assert solved.converged and not solved.details["outside_table_strips"].any()
        assert [r[1] for r in requests[-2:]] == [1e6, 3e6]
        assert all(min(r[0]) < -3 and r[2]["ncrit"] == 7. for r in requests[-2:])
        np.testing.assert_array_equal(table.alpha_deg, grid)
        errors.append(np.abs([getattr(solved.totals, k) - getattr(reference.totals, k)
                              for k in ("CL", "CDi", "CDp")]))
    assert np.all(errors[-1] < errors[0]), errors
    assert np.all(errors[-1] < errors[1]), errors


@pytest.mark.parametrize("model", ["vlm", "llt", "panel3d"])
def test_interior_is_bit_identical(requests, model):
    deg = np.arange(-4., 10., 2.)
    p = v2d.Ventorum2DPolarSource(cache=False).polar("0012", 1e6, deg)
    original, live = (_solve(polar, model) for polar in (_fixed(deg), p))
    assert original.converged and live.converged and len(requests) == 1
    assert not any(live.details["polar_coverage"].values())
    assert live.details["polar_extended"] == []
    assert not any("extended" in n for n in live.details["notes"])
    for k in ("CL", "CDi", "CDp", "Cm"):
        assert getattr(original.totals, k) == getattr(live.totals, k)
    for key in ("delta", "alpha_eff", "cp" if model == "panel3d" else "gamma"):
        np.testing.assert_array_equal(original.details[key], live.details[key])
    np.testing.assert_array_equal(original.residual_history, live.residual_history)


def test_failed_extension_keeps_the_gap_and_holds(monkeypatch, requests):
    original = v2d.solve_viscous

    def fail(shape, alpha_deg, Re, **options):
        r = original(shape, alpha_deg, Re, **options)
        r.converged[r.alpha < -2] = False
        r.reason = ["near-wake sawtooth" if -2 < a < -1 else
                    "transition rule: invalid" if -1 <= a < 0 else "" for a in r.alpha]
        return r

    monkeypatch.setattr(v2d, "solve_viscous", fail)
    p = v2d.Ventorum2DPolarSource(cache=False).polar("0012", 1e6, np.arange(0., 11.))
    with pytest.warns(RuntimeWarning, match="bridges"):
        result = _solve(p)
    assert result.converged
    d = result.details
    used = d["lattice"].airfoils[0]
    assert np.degrees(used.tables()[0][0]) == pytest.approx(-2.)
    assert used.tables()[0][1] == 0 and used.gap_mask[0]
    assert d["polar_gap_strips"].any() and d["outside_table_strips"].any()
    assert 0 < result.totals.trust.factors["polar_range"] <= 0.30


def test_no_table_and_zero_lift():
    r = _solve(LinearAirfoil(), alpha=0)
    assert r.details["polar_coverage"] == dict(held_span=0., held_lift=0., gap_span=0., gap_lift=0.)
    assert not r.details["polar_gap_strips"].any()


def test_upper_limit_and_source_grid_retry(requests, monkeypatch):
    source = v2d.Ventorum2DPolarSource(cache=False)
    p = source.polar("0012", 1e6, np.arange(-6., 2.))
    r = _solve(p)
    assert max(r.details["alpha_eff"]) > max(p.alpha)
    assert r.converged and not r.details["outside_table_strips"].any()
    original = v2d.solve_viscous

    def first_sweep(shape, alpha_deg, Re, **options):
        data = original(shape, alpha_deg, Re, **options)
        if len(requests) == 3:
            data.converged[data.alpha < 0] = False
        return data

    monkeypatch.setattr(v2d, "solve_viscous", first_sweep)
    result = _solve(source)
    assert len(requests) == 4
    assert requests[-1][1:3] == requests[-2][1:3]
    assert result.converged and min(result.details["alpha_eff"]) < 0
    assert not result.details["outside_table_strips"].any()


def test_gap_alone_reduces_trust_and_keeps_endpoints():
    deg = np.arange(-5., 11.)
    polar = _fixed(deg, gap=deg[:-1] == 1)
    with pytest.warns(RuntimeWarning, match="bridges"):
        result = _solve(polar)
    assert result.converged and not result.details["outside_table_strips"].any()
    c = result.details["polar_coverage"]
    assert 0 < c["gap_lift"] < 1 and c["held_span"] == c["held_lift"] == 0
    assert result.totals.trust.factors["polar_range"] == pytest.approx(0.30 * max(c["gap_span"], c["gap_lift"]))


def test_branch_notes_and_masks_are_independent():
    polar = plateau_polar()
    polar.gap_mask = polar.alpha[:-1] < np.radians(13.)
    with pytest.warns(RuntimeWarning, match="bridges"):
        r = solve_viscous(make_rectangular_wing(), FlightCondition(V_inf=40., alpha=np.radians(16.75)),
                          SolverSettings(n_panels=4, min_panels=1, spacing="uniform"), polar)
    shares = []
    for b in r.details["branches"]:
        flags = polar.in_gap(b.details["alpha_eff"])
        np.testing.assert_array_equal(b.details["polar_gap_strips"], flags)
        notes = [s for s in b.details["notes"] if "strips read their section polar inside" in s]
        assert len(notes) == 1
        assert int(notes[0].split()[0]) * 2 == sum(flags)
        shares.append(b.details["polar_coverage"]["gap_span"])
    assert min(shares) == 0 < max(shares)


def test_shifted_live_polar_uses_original_section(requests):
    p = v2d.Ventorum2DPolarSource(cache=False).polar("0012", 1e6, np.arange(0., 16.))
    wing = make_flapped_wing()
    case = FlightCondition(V_inf=30., alpha=np.radians(1.))
    settings = SolverSettings(n_panels=12, n_chord=4, spacing="cosine")
    solved = solve_viscous(wing, case, settings, p)
    assert solved.converged and not solved.details["outside_table_strips"].any()
    assert len(requests) == 2
    np.testing.assert_array_equal(requests[0][3], requests[1][3])
    assert np.degrees(min(solved.details["lattice"].airfoils[0].alpha)) < min(requests[-1][0])


def test_source_extends_beyond_usual_grid_and_preserves_blend():
    class Source:
        def __init__(self):
            self.calls = []

        def polar(self, section, Re, alphas_deg, **options):
            self.calls.append((section, Re, options, max(alphas_deg)))
            a = np.radians(alphas_deg)
            return TabulatedAirfoil(alpha=a, Cl_data=4 * a, Cd_data=np.full_like(a, 0.01))

    source = Source()
    wing = make_rectangular_wing(shape="0012")
    wing.sections[-1].shape = "0010"
    result = solve_viscous(wing, FlightCondition(V_inf=30., alpha=np.radians(30.)),
                           SolverSettings(n_panels=6), source, model="llt")
    assert result.converged and not result.details["outside_table_strips"].any()
    assert len(source.calls) == 4
    assert {s for s, _, _, hi in source.calls if hi > 25} == {"naca 0012", "naca 0010"}


def test_fractional_grid_has_no_near_duplicates(requests):
    p = build_polar_table(v2d.Ventorum2DPolarSource(cache=False), "0012", [1e6],
                          np.arange(-0.3, 8., 0.1), workers=1).at(1e6, 0.)
    result = _solve(p)
    a = result.details["lattice"].airfoils[0].tables()[0]
    assert len(requests) == 2 and np.min(np.diff(requests[1][0])) > 1e-6
    assert result.converged and np.min(np.diff(np.degrees(a))) > 1e-6


def test_unavailable_source_keeps_hold_and_rejects_other_errors():
    class Fails:
        failure = "no convergence"

        def polar(self, section, Re, alphas_deg, **options):
            if min(alphas_deg) < 0:
                raise RuntimeError(self.failure)
            return _fixed(alphas_deg)

    src = Fails()
    table = build_polar_table(src, "0012", [1e6, 3e6], np.arange(0., 11.), workers=1)
    result = _solve(table)
    # The held tip strips need a correction above 90 deg: the state is refused,
    # but the strip equations are solved.
    assert not result.converged and result.residual_history[-1] < 1e-10
    assert np.abs(result.details["delta"]).max() >= np.pi / 2
    assert result.details["polar_coverage"]["held_span"] > 0
    src.failure = "missing file"
    with pytest.raises(RuntimeError, match="missing file"):
        _solve(table)


def test_saved_table_slice_has_no_live_builder(requests):
    source = v2d.Ventorum2DPolarSource(cache=False)
    table = build_polar_table(source, "0012", [1e6], np.arange(0., 11.), workers=1)
    fixed = pickle.loads(pickle.dumps(table.at(1e6, 0.))).clone()
    assert _solve(fixed).details["outside_table_strips"].any()
    assert len(requests) == 1


def test_replaced_data_are_a_user_table(requests):
    p = v2d.Ventorum2DPolarSource(cache=False).polar("0012", 1e6, np.arange(0., 11.))
    fixed = replace(p, Cd_data=p.Cd_data + 0.01).clone()
    assert _solve(fixed).details["outside_table_strips"].any()
    assert len(requests) == 1


def test_changed_coordinates_do_not_mix_two_sections(tmp_path, monkeypatch):
    from ventorum.aero import polar_source

    calls = []

    def fake_run(*args, requested, **options):
        calls.append((requested, options))
        return _fixed(requested)

    monkeypatch.setattr(polar_source, "run_xfoil", fake_run)
    source = polar_source.XfoilPolarSource(cache=False, ncrit=6.0, xtr_top=0.8)
    section = tmp_path / "shape.dat"
    section.write_text("first")
    p = source.polar(section, 1e6, np.arange(0., 11.))
    assert not _solve(p).details["outside_table_strips"].any()
    assert calls[0][1] == calls[1][1]
    section.write_text("second")
    assert _solve(p).details["outside_table_strips"].any()
    assert len(calls) == 2


def test_convergence_failure_in_live_source(requests, monkeypatch):
    p = v2d.Ventorum2DPolarSource(cache=False).polar("0012", 1e6, np.arange(0., 11.))

    def fail(*args, **kwargs):
        raise RuntimeError("no convergence")

    monkeypatch.setattr(v2d, "solve_viscous", fail)
    assert _solve(p).details["outside_table_strips"].any()


def test_ground_table_reuses_extension_for_a_sweep(requests):
    source = v2d.Ventorum2DPolarSource(cache=False)
    table = build_polar_table(source, "0012", [1e6, 3e6], np.arange(0., 11.),
                              h_over_c=[0.5, 2.0], workers=1)
    cases = [FlightCondition(V_inf=30., alpha=np.radians(a), h=1.0) for a in (3., 4.)]
    results = solve_viscous(make_rectangular_wing(aspect_ratio=4.), cases,
                            SolverSettings(n_panels=10, n_chord=4, spacing="cosine"), table)
    assert all(r.converged and not r.details["outside_table_strips"].any() for r in results)
    assert len(requests) == 8
    assert [r[1:3] for r in requests[:4]] == [r[1:3] for r in requests[4:]]


@pytest.mark.gpu
@pytest.mark.parametrize("model", ["vlm", "llt"])
def test_cuda_polar_coverage(monkeypatch, requests, model):
    # This test selects the vortex kernels. The V1 device tests also
    # exercise live polar extension on the panel mesh.
    from ventorum.aero import vortex

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available.")
    monkeypatch.setenv("VENTORUM_TORCH_DEVICE", "cuda")
    saved = vortex._kernel_backend
    try:
        deg = np.arange(0., 11.)
        for p in (_fixed(deg), v2d.Ventorum2DPolarSource(cache=False).polar("0012", 1e6, deg)):
            vortex.set_kernel_backend("numpy")
            cpu = _solve(p, model)
            vortex.set_kernel_backend("torch")
            gpu = _solve(p, model)
            assert cpu.converged and gpu.converged
            assert gpu.details["polar_coverage"] == pytest.approx(cpu.details["polar_coverage"],
                                                                 rel=1e-12, abs=1e-14)
            for k in ("outside_table_strips", "polar_gap_strips"):
                np.testing.assert_array_equal(cpu.details[k], gpu.details[k])
            for k in ("CL", "CDi", "CDp", "Cm"):
                assert getattr(cpu.totals, k) == pytest.approx(getattr(gpu.totals, k), rel=1e-12, abs=1e-14)
    finally:
        vortex.set_kernel_backend(saved)


def _trust(polar):
    case = FlightCondition(V_inf=30.0, alpha=math.radians(4.0))
    return evaluate_aerodynamic_trust(AR=8.0, CL=0.4, CDi=0.0065, solver_type="vlm", n_panels=24, n_chord=8,
                                      condition=case, polar=polar,
                                      spanwise_stats={"max_local_cl": 0.5, "max_alpha_eff_deg": 4.0,
                                                      "sign_change_run": 0})


def test_held_coverage_gives_full_penalty_and_a_warning():
    """A hold in the coverage alone gives the full penalty and its warning."""
    stats = {"n_strips": 24, "n_tabulated": 24, "n_out_of_table": 0, "max_excess_deg": 0.0, "n_past_stall": 0,
             "stall_ratio": 0.5, "peak_cl": 0.5, "cl_max_at_peak": 1.0, "all_with_stall": True}
    zero = dict(held_span=0., held_lift=0., gap_span=0., gap_lift=0.)
    assert _trust({**stats, "coverage": zero}).factors["polar_range"] == 0
    held = _trust({**stats, "coverage": {**zero, "held_span": 0.01}})
    assert held.factors["polar_range"] == 0.30
    assert any("held end value" in w for w in held.warnings)
    gap = _trust({**stats, "coverage": {**zero, "gap_span": 0.1, "gap_lift": 0.2}})
    assert gap.factors["polar_range"] == pytest.approx(0.06)
    # Outside strips keep the full penalty, also with a zero coverage.
    out = _trust({**stats, "n_out_of_table": 2, "max_excess_deg": 3.0, "coverage": zero})
    assert out.factors["polar_range"] == 0.30


def test_copies_keep_the_builder_and_pickle_is_fixed(requests):
    source = v2d.Ventorum2DPolarSource(cache=False)
    table = build_polar_table(source, "0012", [1e6, 3e6], np.arange(0., 11.), workers=1)
    live = _solve(table)
    assert not live.details["outside_table_strips"].any() and live.details["polar_extended"]
    for other in (copy.copy(table), copy.deepcopy(table)):
        result = _solve(other)
        assert result.totals.CDi == live.totals.CDi
        assert not result.details["outside_table_strips"].any()
    fixed = _solve(pickle.loads(pickle.dumps(table)))
    assert fixed.details["outside_table_strips"].any() and fixed.details["polar_extended"] == []
    np.testing.assert_array_equal(copy.deepcopy(table).Cl, table.Cl)


def test_far_read_fills_the_source_grid():
    deg = np.arange(-15., 21.)
    polar = _SourcePolar.wrap(TabulatedAirfoil(alpha=np.radians(deg), Cl_data=0.1 * deg,
                                               Cd_data=np.full(deg.size, 0.01)), object(), deg)
    grid = np.arange(-15.0, 25.0 + 1e-9, 0.5)
    below = cov._request_angles(polar, np.radians([-40., 5.]), grid, False)
    far = below[below < -15]
    assert far[0] == pytest.approx(-40.) and np.allclose(np.diff(far), 0.5) and far[-1] == pytest.approx(-15.5)
    above = cov._request_angles(polar, np.radians([5., 31.2]), grid, False)
    far = above[above > 25]
    assert far[-1] == pytest.approx(31.5) and np.allclose(np.diff(above[above >= 25]), 0.5)


def test_live_polar_uses_the_vector_lookup(requests):
    p = v2d.Ventorum2DPolarSource(cache=False).polar("0012", 1e6, np.arange(0., 11.))
    assert type(p) is _SourcePolar
    lookup = _LiftLookup([p, p.clone()], [False, True])
    assert lookup.handled.all()
    cl, slope = lookup(np.radians([3.3, 4.4]))
    assert cl[0] == p.Cl(np.radians(3.3)) and cl[1] == p.Cl_circulation(np.radians(4.4))


def test_source_jobs_use_a_thread_pool_without_a_profile(monkeypatch):
    calls = []
    monkeypatch.setattr(parallel, "_run_panel2d_cases", lambda f, items, plan: calls.append(plan) or
                        [f(i) for i in items])
    monkeypatch.setattr(parallel, "_panel2d_plan", lambda n: parallel.ParallelPlan(1, 4, "default"))
    assert cov.run_source_jobs(lambda x: 2 * x, [1, 2, 3], True) == [2, 4, 6] and not calls
    monkeypatch.setattr(parallel, "_panel2d_plan", lambda n: parallel.ParallelPlan(2, 2, "profile"))
    assert cov.run_source_jobs(lambda x: 2 * x, [1, 2, 3], False) == [2, 4, 6] and not calls
    assert cov.run_source_jobs(lambda x: 2 * x, [1, 2, 3], True) == [2, 4, 6] and len(calls) == 1


@pytest.mark.parametrize("model", ["vlm", "llt", "panel3d"])
def test_retry_equals_a_solve_with_the_extended_polar(requests, monkeypatch, model):
    from ventorum.viscous import alpha_correction

    made = []

    def record(*args, **kwargs):
        out = cov.extend_sources(*args, **kwargs)
        made.extend(polar for polar, _ in out.values())
        return out

    monkeypatch.setattr(alpha_correction, "extend_sources", record)
    p = v2d.Ventorum2DPolarSource(cache=False).polar("0012", 1e6, np.arange(0., 11.))
    live = _solve(p, model)
    extended = live.details["polar_extended"]
    assert live.converged and len(extended) == 1 and len({id(m) for m in made}) == 1
    added = np.degrees(made[0].tables()[0])
    np.testing.assert_allclose(np.setdiff1d(np.round(added, 9), np.arange(0., 11.)), extended[0]["new_alpha_deg"])
    fresh = _solve(made[0].clone(), model)
    assert fresh.details["polar_extended"] == []
    for k in ("CL", "CDi", "CDp", "Cm"):
        assert getattr(live.totals, k) == getattr(fresh.totals, k)
    for key in ("delta", "alpha_eff", "cp" if model == "panel3d" else "gamma"):
        np.testing.assert_array_equal(live.details[key], fresh.details[key])
    np.testing.assert_array_equal(live.residual_history, fresh.residual_history)
