# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests of the steady hysteresis and asymmetric-seed options.

The options are off by default: the default results must stay
bit-identical. The tests pin that (the default call equals the option-off
call, and the up branch of a hysteresis sweep equals the plain sweep), and
they check the option paths on a stalling section.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum.airfoil import AirfoilShape, airfoil
from ventorum.panel2d import viscous as vs
from ventorum.panel2d.viscous import TWO_SOLUTION_TOL, solve_viscous as solve_viscous_2d
from ventorum.solvers.core import check_asymmetric_seed, solve_llt_nonlinear
from ventorum.solvers.nonlinear import _ASYMMETRIC_ROOT_LIMIT, HYSTERESIS_CL_DIFFERENCE, NonlinearLLTSolver
from ventorum.viscous.alpha_correction import BRANCH_CL_DIFFERENCE, solve_viscous as solve_viscous_v1

# A section polar with a lift fold: the lift drops after 13 deg and rises
# again slowly. The steady lifting line has two solutions in the fold.
_FOLD_DEG = np.array([-30., -20., -14., -10., -6., -2., 2., 6., 10., 12., 13., 14., 16., 18., 20., 22., 25., 30.])
_FOLD_CL = np.array([-1.0, -0.9, -0.7, -0.5, -0.3, -0.05, 0.25, 0.6, 1.0, 1.2, 1.25, 0.6, 0.55, 0.55, 0.6, 0.7, 0.9, 1.1])


def _fold_airfoil() -> vt.TabulatedAirfoil:
    """Return a tabulated section with a lift fold after the maximum."""
    return vt.TabulatedAirfoil(name="fold", alpha=np.radians(_FOLD_DEG), Cl_data=_FOLD_CL,
                               Cd_data=0.01 + 0.02 * _FOLD_CL**2)


def _wing() -> vt.Aircraft:
    """Return a rectangular wing with the folding section."""
    af = _fold_airfoil()
    wing = vt.LiftingSurface(semi_span=4.0, sections=[
        vt.WingSection(y_frac=0.0, chord=1.0, airfoil=af),
        vt.WingSection(y_frac=1.0, chord=1.0, airfoil=af),
    ])
    return vt.Aircraft(surfaces=[wing])


def _stall_polar() -> vt.TabulatedAirfoil:
    """Return a section polar with a sharp stall at 12 deg (V1 tests)."""
    angles = np.radians(np.arange(-20.0, 41.0))
    cl = np.where(angles <= np.radians(12.0), 6.3 * angles, 0.5)
    return vt.TabulatedAirfoil(alpha=angles, Cl_data=cl, Cd_data=np.full_like(cl, 0.01))


_SETTINGS = vt.SolverSettings(solver_type="nonlinear", n_panels=16, max_iterations=80, tolerance=1e-8)

_HYST_KEYS = {"branch", "other", "difference", "differ", "tolerance", "range_deg",
              "differing_deg", "start", "other_result"}
_OTHER_KEYS = {"CL", "CDi", "Cm", "converged", "alpha_deg"}
_OTHER_KEYS_2D = {"Cl", "Cd", "Cm", "converged", "alpha_deg"}


def _with_seed(settings, seed):
    """Return a clone of *settings* with the asymmetric seed *seed*."""
    out = settings.clone()
    out.asymmetric_seed = float(seed)
    return out


def _down(result):
    """Return the other-branch result of a return of a hysteresis sweep."""
    return result.details["hysteresis"]["other_result"]


def _quiet(call, *args, **kwargs):
    """Call without the non-convergence warnings of a stalling solve."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call(*args, **kwargs)


# ---------------------------------------------------------------------------
# Nonlinear lifting line
# ---------------------------------------------------------------------------

def test_hysteresis_up_branch_equals_the_plain_sweep():
    """The up branch is the plain sweep, bit for bit; the seed 0 is the default."""
    ac = _wing()
    cond = vt.FlightCondition(V_inf=30.0)
    alphas = np.radians(np.array([2., 4., 6.]))
    solver = NonlinearLLTSolver()
    plain = _quiet(solver.solve_sweep, ac, cond, _SETTINGS, alphas)
    res = _quiet(solver.solve_sweep, ac, cond, _SETTINGS, alphas, hysteresis=True)
    assert isinstance(res, list) and len(res) == len(alphas)
    for p, u in zip(plain, res):
        assert p.totals.CL == u.totals.CL
        assert p.totals.CDi == u.totals.CDi
        np.testing.assert_array_equal(p.details["gamma"], u.details["gamma"])
        entry = u.details["hysteresis"]
        assert entry["branch"] == "up"
        assert entry["tolerance"] == HYSTERESIS_CL_DIFFERENCE
        assert entry["range_deg"] is None
        assert entry["differing_deg"] == []
        assert entry["start"] == "top"


def test_hysteresis_needs_a_non_empty_angle_range():
    """A wrong angle list is refused."""
    solver = NonlinearLLTSolver()
    with pytest.raises(ValueError, match="alpha_range"):
        solver.solve_sweep(_wing(), vt.FlightCondition(V_inf=30.0), _SETTINGS, np.array([]), hysteresis=True)


def test_stalling_wing_gives_two_branches():
    """The up and the down sweep of a stalling wing reach different solutions."""
    ac = _wing()
    cond = vt.FlightCondition(V_inf=30.0)
    alphas = np.radians(np.arange(6.0, 20.01, 1.0))
    res = _quiet(NonlinearLLTSolver().solve_sweep, ac, cond, _SETTINGS, alphas, hysteresis=True)
    downs = [_down(r) for r in res]
    ranges = {tuple(r.details["hysteresis"]["range_deg"]) for r in res}
    assert len(ranges) == 1
    lo, hi = next(iter(ranges))
    assert lo < hi
    assert any(r.details["hysteresis"]["differ"] for r in res)
    max_diff = max(abs(u.totals.CL - d.totals.CL) for u, d in zip(res, downs))
    assert max_diff > HYSTERESIS_CL_DIFFERENCE
    # Every angle has both branches, one entry per branch.
    assert len(res) == len(downs) == alphas.size
    for u, d in zip(res, downs):
        eu = u.details["hysteresis"]
        ed = d.details["hysteresis"]
        assert set(eu) == _HYST_KEYS and set(ed) == _HYST_KEYS
        assert eu["branch"] == "up" and ed["branch"] == "down"
        assert set(eu["other"]) == _OTHER_KEYS
        assert set(eu["difference"]) == {"CL", "CDi", "Cm"}
        assert eu["other"]["converged"] == d.converged
        assert ed["other"]["converged"] == u.converged
        assert eu["other_result"] is d and ed["other_result"] is u
        assert eu["differ"] == ed["differ"]
        assert eu["start"] == "top"
        assert eu["range_deg"] == list(eu["range_deg"])
        assert eu["differing_deg"] == sorted(eu["differing_deg"])
        assert np.isfinite(eu["difference"]["CL"])
    # A differing angle has the note in both branches and in the trust warnings.
    k = int(np.argmax([abs(u.totals.CL - d.totals.CL) for u, d in zip(res, downs)]))
    for branch in (res[k], downs[k]):
        assert any("Hysteresis" in note for note in branch.details["notes"])
        assert any("Hysteresis" in w for w in branch.totals.trust.warnings)


def test_hysteresis_down_branch_starts_from_the_top_of_the_up_branch(monkeypatch):
    """The descending pass starts from the converged state at the highest angle."""
    ac = _wing()
    cond = vt.FlightCondition(V_inf=30.0)
    alphas = np.radians(np.arange(6.0, 20.01, 1.0))
    solver = NonlinearLLTSolver()
    starts = []
    ordered = NonlinearLLTSolver._ordered_pass

    def spy(self, aircraft, condition, settings, angles, ref_point, start=None, asymmetric_seed=0.0,
            seed_exempt_first=False):
        starts.append(start)
        return ordered(self, aircraft, condition, settings, angles, ref_point, start=start,
                      asymmetric_seed=asymmetric_seed, seed_exempt_first=seed_exempt_first)

    monkeypatch.setattr(NonlinearLLTSolver, "_ordered_pass", spy)
    res = _quiet(solver.solve_sweep, ac, cond, _SETTINGS, alphas, hysteresis=True)
    # The up branch is the plain sweep; the one case-by-case pass is the down branch.
    assert len(starts) == 1
    assert starts[0] is not None
    np.testing.assert_array_equal(starts[0], res[-1].details["gamma"])


def test_each_hysteresis_branch_is_a_converged_root():
    """A second solve from a branch circulation stays on that branch."""
    ac = _wing()
    base = vt.FlightCondition(V_inf=30.0)
    solver = NonlinearLLTSolver()
    alphas = np.radians(np.array([10., 12., 14., 16., 18.]))
    res = _quiet(solver.solve_sweep, ac, base, _SETTINGS, alphas, hysteresis=True)
    downs = [_down(r) for r in res]
    k = int(np.argmax([abs(u.totals.CL - d.totals.CL) for u, d in zip(res, downs)]))
    u, d = res[k], downs[k]
    assert abs(u.totals.CL - d.totals.CL) > HYSTERESIS_CL_DIFFERENCE
    cond = vt.FlightCondition(V_inf=30.0, alpha=float(alphas[k]))
    lattice = solver.build(ac, _SETTINGS, cond)
    for branch in (u, d):
        gamma = branch.details["gamma"]
        again, _, info = _quiet(solver.solve_circulation, lattice, cond, _SETTINGS, None, gamma0=gamma)
        assert info.converged
        np.testing.assert_allclose(again, gamma, rtol=1e-6, atol=1e-9)


def test_asymmetric_seed_selects_an_asymmetric_state():
    """The default solve is symmetric; a seeded solve can reach an asymmetric state."""
    ac = _wing()
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(14.0))
    solver = NonlinearLLTSolver()
    lattice = solver.build(ac, _SETTINGS, cond)
    mirror = lattice.panel_mirror
    ok = mirror >= 0

    def asymmetry(gamma):
        return np.max(np.abs(gamma[ok] - gamma[mirror[ok]])) / np.max(np.abs(gamma))

    g0, _, info0 = _quiet(solver.solve_circulation, lattice, cond, _SETTINGS, None)
    assert info0.symmetric
    assert asymmetry(g0) == 0.0
    # The seed 0 gives the same bits as the call without it.
    g_zero, _, info_zero = _quiet(solver.solve_circulation, lattice, cond, _with_seed(_SETTINGS, 0.0), None)
    np.testing.assert_array_equal(g_zero, g0)
    assert info_zero.symmetric

    g1, _, info1 = _quiet(solver.solve_circulation, lattice, cond, _with_seed(_SETTINGS, 0.1), None)
    assert not info1.symmetric and info1.converged
    assert asymmetry(g1) > 1e-2
    # The asymmetric state is a root: a solve from it with a tiny seed stays there.
    g2, _, info2 = _quiet(solver.solve_circulation, lattice, cond, _with_seed(_SETTINGS, 1e-9), None,
                          gamma0=g1)
    assert info2.converged and not info2.symmetric
    np.testing.assert_allclose(g2, g1, rtol=1e-4, atol=1e-6)


def test_asymmetric_seed_of_a_symmetric_start_can_decay():
    """A small seed can still return the symmetric solution: the seed selects, it does not force."""
    ac = _wing()
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(6.0))
    solver = NonlinearLLTSolver()
    lattice = solver.build(ac, _SETTINGS, cond)
    mirror = lattice.panel_mirror
    ok = mirror >= 0
    g, _, info = _quiet(solver.solve_circulation, lattice, cond, _with_seed(_SETTINGS, 0.02), None)
    assert info.converged
    assert np.max(np.abs(g[ok] - g[mirror[ok]])) < 1e-6


@pytest.mark.parametrize("bad", [-0.1, 1.0, 2.0, 10.0, np.nan, np.inf, "x", None])
def test_asymmetric_seed_validation(bad):
    """A seed that is not finite and in [0, 1) is refused."""
    with pytest.raises(ValueError, match="asymmetric_seed"):
        check_asymmetric_seed(bad)


def test_asymmetric_seed_reaches_solve_llt_nonlinear():
    """The low-level solve takes the seed too and turns the fold off."""
    ac = _wing()
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(14.0))
    solver = NonlinearLLTSolver()
    lattice = solver.build(ac, _SETTINGS, cond)
    _, _, folded = _quiet(solve_llt_nonlinear, lattice, cond, use_symmetry=True)
    _, _, seeded = _quiet(solve_llt_nonlinear, lattice, cond, use_symmetry=True, asymmetric_seed=0.1)
    assert folded.symmetric and not seeded.symmetric


def test_seeded_pass_keeps_the_fold_off_for_every_case(monkeypatch):
    """Every case of a seeded pass solves on the full map, so a seeded branch stays asymmetric."""
    ac = _wing()
    cond = vt.FlightCondition(V_inf=30.0)
    alphas = np.radians(np.array([6., 8., 10., 12.]))
    solver = NonlinearLLTSolver()
    seen = []
    solve_lattice = NonlinearLLTSolver.solve_lattice

    def spy(self, lattice, condition, settings, *args, **kwargs):
        seen.append(bool(settings.use_symmetry))
        return solve_lattice(self, lattice, condition, settings, *args, **kwargs)

    monkeypatch.setattr(NonlinearLLTSolver, "solve_lattice", spy)
    _quiet(solver.solve_sweep, ac, cond, _with_seed(_SETTINGS, 0.1), alphas, hysteresis=True)
    # The seeded up pass and the down pass, every case on the full map.
    assert len(seen) == 2 * alphas.size
    assert not any(seen)


# ---------------------------------------------------------------------------
# V1 coupling
# ---------------------------------------------------------------------------

def _v1_inputs():
    wing = vt.LiftingSurface(semi_span=4.0, spacing="uniform",
                             sections=[vt.WingSection(y, 1.0, shape="0012") for y in (0, 1)])
    ac = vt.Aircraft(surfaces=[wing])
    conds = [vt.FlightCondition(V_inf=30.0, alpha=np.radians(a)) for a in (10., 12., 14., 16., 18., 20.)]
    return ac, conds, vt.SolverSettings(n_panels=8, n_chord=4, spacing="uniform"), _stall_polar()


def test_v1_hysteresis_records_the_down_branch():
    """V1 with hysteresis keeps the first pass and reports the descending pass."""
    ac, conds, settings, polar = _v1_inputs()
    plain = _quiet(solve_viscous_v1, ac, conds, settings, polar, model="llt")
    res = _quiet(solve_viscous_v1, ac, conds, settings, polar, model="llt", hysteresis=True)
    assert len(res) == len(conds)
    assert any(r.details["hysteresis"]["differ"] for r in res)
    assert res[0].details["hysteresis"]["range_deg"] is not None
    for p, r in zip(plain, res):
        # The returned loads are those of the first pass, bit for bit.
        assert p.totals.CL == r.totals.CL
        entry = r.details["hysteresis"]
        assert set(entry) == _HYST_KEYS
        assert entry["branch"] == "up"
        assert set(entry["other"]) == _OTHER_KEYS
        assert set(entry["difference"]) == {"CL", "CDi", "Cm"}
        assert entry["tolerance"] == BRANCH_CL_DIFFERENCE
        assert entry["differ"] == (abs(entry["difference"]["CL"]) > BRANCH_CL_DIFFERENCE
                                   and entry["other"]["converged"] and r.converged)
        down = entry["other_result"]
        assert isinstance(down, vt.SolverResult)
        assert down.details["hysteresis"]["branch"] == "down"
        assert down.details["hysteresis"]["other_result"] is r
        assert entry["differing_deg"] == sorted(entry["differing_deg"])
        assert entry["start"] == "top"
    # The default call adds no entry.
    assert all("hysteresis" not in p.details for p in plain)


def test_v1_hysteresis_is_refused_outside_the_v1_lattice_coupling():
    """The panel method and V2 refuse the option."""
    ac, conds, settings, polar = _v1_inputs()
    with pytest.raises(ValueError, match="hysteresis"):
        solve_viscous_v1(ac, conds, settings, polar, model="panel3d", hysteresis=True)
    with pytest.raises(TypeError, match="hysteresis"):
        solve_viscous_v1(ac, conds, settings, polar, model="llt", hysteresis="yes")


def test_v1_hysteresis_with_one_condition_reports_no_branch():
    """One condition cannot have two branches; the result says so in a note."""
    ac, conds, settings, polar = _v1_inputs()
    res = _quiet(solve_viscous_v1, ac, conds[:1], settings, polar, model="llt", hysteresis=True)
    assert len(res) == 1
    assert "hysteresis" not in res[0].details
    assert any("two" in n.lower() and "hysteresis" in n.lower() for n in res[0].details["notes"])
    assert any("hysteresis" in w.lower() for w in res[0].totals.trust.warnings)


# ---------------------------------------------------------------------------
# 2D coupled solve
# ---------------------------------------------------------------------------

def test_2d_hysteresis_records_the_down_branch(monkeypatch):
    """The 2D solve with hysteresis keeps the first pass and reports the descending pass."""
    body = airfoil("0012").repanel(n_panels=80)
    alphas = np.arange(10.0, 22.01, 2.0)
    calls = []
    solve_angle = vs._solve_angle

    def spy(nodes, a, Re, prev, tol, max_iter, kw, rules, cache):
        calls.append((float(a), prev is not None))
        return solve_angle(nodes, a, Re, prev, tol, max_iter, kw, rules, cache)

    monkeypatch.setattr(vs, "_solve_angle", spy)
    plain = _quiet(solve_viscous_2d, body, alphas, 1e6)
    calls.clear()
    res = _quiet(solve_viscous_2d, body, alphas, 1e6, hysteresis=True)
    np.testing.assert_array_equal(res.Cl, plain.Cl)
    np.testing.assert_array_equal(res.Cd, plain.Cd)
    for i, entry in enumerate(res.details):
        h = entry["hysteresis"]
        assert set(h) == _HYST_KEYS
        assert h["branch"] == "up"
        assert set(h["other"]) == _OTHER_KEYS_2D
        assert set(h["difference"]) == {"Cl", "Cd", "Cm"}
        assert h["tolerance"] == TWO_SOLUTION_TOL
        assert h["differ"] == (h["other"]["converged"] and any(
            abs(v) > TWO_SOLUTION_TOL for v in h["difference"].values()))
        down = h["other_result"]
        assert isinstance(down, dict)
        assert down["details"]["hysteresis"]["branch"] == "down"
        assert h["difference"]["Cl"] == pytest.approx(h["other"]["Cl"] - res.Cl[i], abs=1e-12)
        assert h["start"] == "top"
    assert all("hysteresis" not in entry for entry in plain.details)
    # The first descending solve (the top angle) starts from the top state,
    # not from a cold start.
    assert len(calls) == 2 * alphas.size
    assert calls[alphas.size][0] == pytest.approx(22.0)
    assert calls[alphas.size][1] is True


def test_2d_hysteresis_down_branch_starts_from_the_top():
    """The descending pass starts from the ascending solution at the highest angle."""
    body = airfoil("0012").repanel(n_panels=80)
    alphas = np.arange(15.0, 19.01, 1.0)
    res = _quiet(solve_viscous_2d, body, alphas, 1e6, hysteresis=True)
    # At the top angle the two branches meet: the descending solve starts
    # from the ascending state of that angle, so it gives the same value.
    top = res.details[-1]["hysteresis"]
    assert top["start"] == "top"
    assert top["other"]["converged"]
    assert top["other_result"]["Cl"] == pytest.approx(res.Cl[-1], abs=1e-6)


def test_2d_hysteresis_of_one_angle_adds_no_entry():
    """One angle has no direction: no second pass and no entry."""
    body = airfoil("0012").repanel(n_panels=80)
    res = _quiet(solve_viscous_2d, body, 8.0, 1e6, hysteresis=True)
    assert "hysteresis" not in res.details


def test_2d_hysteresis_type_check():
    body = airfoil("0012").repanel(n_panels=80)
    with pytest.raises(TypeError, match="hysteresis"):
        solve_viscous_2d(body, 8.0, 1e6, hysteresis=1)


def _sparse_section() -> np.ndarray:
    """Return a section with one station missing (the mesh check is then used)."""
    points = AirfoilShape.naca("2412", n_points=61).coords
    return np.delete(points, 61 // 2 - 1, axis=0)


def test_sparse_section_runs_the_hysteresis_pass_once(monkeypatch):
    """The internal mesh check does not repeat the descending pass."""
    calls = []
    attach = vs._attach_hysteresis

    def spy(up_rows, down_rows, *args, **kwargs):
        calls.append(len(up_rows))
        return attach(up_rows, down_rows, *args, **kwargs)

    monkeypatch.setattr(vs, "_attach_hysteresis", spy)
    with pytest.warns(UserWarning, match="sparse"):
        row = vs.solve_viscous(_sparse_section(), [0., 2.], 1e6, hysteresis=True)
    # One descending pass on the solve mesh, none on the check mesh.
    assert calls == [2]
    assert row.details[1]["internal_mesh"]["check_converged"]


def test_hysteresis_runs_without_the_two_solution_check(monkeypatch):
    """The descending pass is not a side effect of the two-solution check."""
    calls = []
    attach = vs._attach_hysteresis

    def spy(up_rows, down_rows, *args, **kwargs):
        calls.append(len(up_rows))
        return attach(up_rows, down_rows, *args, **kwargs)

    monkeypatch.setattr(vs, "_attach_hysteresis", spy)
    _quiet(vs.solve_viscous, airfoil("0012").repanel(n_panels=40), [8., 10.], 1e6,
           hysteresis=True, check_two_solutions=False)
    assert calls == [2]


# ---------------------------------------------------------------------------
# Device path of the down branch and of a seeded pass
# ---------------------------------------------------------------------------

class _GpuState:
    """Save and restore the device and precision settings of the tests."""

    def __enter__(self):
        from ventorum import gpu

        self.device = gpu.get_device()
        self.precision = gpu.get_precision()
        return gpu

    def __exit__(self, *exc):
        from ventorum import gpu

        gpu.set_device(self.device)
        gpu.set_precision(self.precision)
        return False


def _body_in_ground_aircraft():
    """Return the slender body and tail aircraft of the review, with no stall loop."""
    from ventorum.bodies import SlenderBody

    tail = vt.LiftingSurface(name="Tail", position=[4., 0., 0.45], semi_span=1.5,
                             sections=[vt.WingSection(y_frac=y, chord=0.6) for y in (0., 1.)])
    body = SlenderBody(x=[-3., 1., 6.], width=[0., 0.4, 0.], height=[0., 0.4, 0.], name="Hull")
    return vt.Aircraft(surfaces=[vt.LiftingSurface(), tail], bodies=[body])


def _require_gpu():
    """Skip a GPU test when no GPU is available in this test session."""
    from ventorum import gpu

    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())


@pytest.mark.gpu
def test_down_branch_gpu_matches_cpu():
    """The down branch runs on the selected device and matches the CPU branch."""
    _require_gpu()
    ac = _wing()
    cond = vt.FlightCondition(V_inf=30.0)
    alphas = np.radians(np.arange(6.0, 20.01, 1.0))
    solver = NonlinearLLTSolver()
    with _GpuState() as gpu:
        gpu.set_device("cpu")
        gpu.set_precision("float64")
        cpu = _quiet(solver.solve_sweep, ac, cond, _SETTINGS, alphas, hysteresis=True)
        gpu.set_device("gpu")
        gpu.set_precision("float64")
        g64 = _quiet(solver.solve_sweep, ac, cond, _SETTINGS, alphas, hysteresis=True)
        gpu.set_precision("float32")
        g32 = _quiet(solver.solve_sweep, ac, cond, _SETTINGS, alphas, hysteresis=True)
    cpu_down = [_down(r) for r in cpu]
    g64_down = [_down(r) for r in g64]
    g32_down = [_down(r) for r in g32]
    # The down branch used the GPU; the CPU path is not silently always selected.
    assert any(r.details["dispatch"]["device"] == "gpu" for r in g64_down)
    # Float64 agrees to round-off on both branches.
    for c, g in zip(cpu, g64):
        assert abs(c.totals.CL - g.totals.CL) <= 1e-12
    for c, g in zip(cpu_down, g64_down):
        assert abs(c.totals.CL - g.totals.CL) <= 1e-12
    # Float32 agrees to the stated bound of 1e-6 in CL on the down branch.
    for c, g in zip(cpu_down, g32_down):
        assert abs(c.totals.CL - g.totals.CL) <= 1e-6


@pytest.mark.gpu
def test_down_branch_start_reaches_the_first_down_solve_and_a_gpu_case(monkeypatch):
    """The top circulation reaches the first down solve and the GPU Newton solve."""
    _require_gpu()
    ac = _wing()
    cond = vt.FlightCondition(V_inf=30.0)
    alphas = np.radians(np.arange(6.0, 20.01, 1.0))
    solver = NonlinearLLTSolver()
    calls = []
    orig = NonlinearLLTSolver.solve_lattice

    def spy(self, lattice, condition, settings, *args, **kwargs):
        res = orig(self, lattice, condition, settings, *args, **kwargs)
        calls.append((float(condition.alpha), kwargs.get("gamma0"), res))
        return res

    monkeypatch.setattr(NonlinearLLTSolver, "solve_lattice", spy)
    sweep = _quiet(solver.solve_sweep, ac, cond, _SETTINGS, alphas, hysteresis=True)
    assert len(calls) == alphas.size
    assert calls[0][1] is not None
    np.testing.assert_array_equal(calls[0][1], sweep[-1].details["gamma"])

    from ventorum.gpu import engine

    calls.clear()
    starts = []
    orig_engine = engine.llt_nonlinear

    def engine_spy(prep, tol, max_iter, g_start=None, **kwargs):
        if g_start is not None:
            starts.append(g_start.detach().cpu().numpy().copy())
        return orig_engine(prep, tol, max_iter, g_start, **kwargs)

    monkeypatch.setattr(engine, "llt_nonlinear", engine_spy)
    with _GpuState() as gpu:
        gpu.set_device("gpu")
        gpu.set_precision("float64")
        gsweep = _quiet(solver.solve_sweep, ac, cond, _SETTINGS, alphas, hysteresis=True)
    top = gsweep[-1].details["gamma"]
    assert len(calls) == alphas.size
    first_down = calls[0][2]
    assert first_down.details["dispatch"]["device"] == "gpu" or (
        first_down.details["dispatch"]["reason"].startswith("gpu:"))
    np.testing.assert_array_equal(calls[0][1], top)
    from ventorum.solvers.core import _unknown_map

    umap = _unknown_map(first_down.details["lattice"], first_down.condition, first_down.details["ground"],
                        first_down.symmetry_used)
    single = [s for s in starts if s.ndim == 2 and s.shape[0] == 1]
    assert single
    np.testing.assert_array_equal(single[0].ravel(), top[umap.unknown_panels])


@pytest.mark.gpu
def test_down_branch_dispatch_record_has_no_silent_cpu_path():
    """With the GPU selected, no down case reports the silent CPU path reason."""
    _require_gpu()
    ac = _wing()
    cond = vt.FlightCondition(V_inf=30.0)
    alphas = np.radians(np.arange(6.0, 20.01, 1.0))
    with _GpuState() as gpu:
        gpu.set_device("gpu")
        gpu.set_precision("float64")
        sweep = _quiet(NonlinearLLTSolver().solve_sweep, ac, cond, _SETTINGS, alphas, hysteresis=True)
    downs = [_down(r) for r in sweep]
    assert any(r.details["dispatch"]["device"] == "gpu" for r in downs)
    for r in downs:
        d = r.details["dispatch"]
        assert d["reason"] != "CPU path selected"
        assert d["reason"] != "device setting is cpu"
        if d["device"] == "cpu":
            assert d["reason"].startswith("gpu:")


def test_hysteresis_runs_for_a_body_in_ground_effect():
    """The body and tail in ground effect use the same coupling on both branches."""
    ac = _body_in_ground_aircraft()
    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=6, n_chord=1, tolerance=1e-10)
    solver = NonlinearLLTSolver()
    alphas = np.radians(np.array([0.0, 2.0, 4.0]))
    with _GpuState() as gpu:
        gpu.set_device("cpu")
        gpu.set_precision("float64")
        for h in (None, 3.0):
            cond = vt.FlightCondition(V_inf=30.0, h=h)
            ups = _quiet(solver.solve_sweep, ac, cond, settings, alphas, hysteresis=True)
            downs = [_down(r) for r in ups]
            assert len(ups) == len(downs) == alphas.size
            assert not any(r.details["hysteresis"]["differ"] for r in ups)
            for u, d in zip(ups, downs):
                assert u.details["hysteresis"]["range_deg"] is None
                assert abs(u.totals.CL - d.totals.CL) < 1e-12
                assert "body_loads" in u.details and "body_loads" in d.details


def test_ground_effect_up_branch_is_a_continuation_pass():
    """In ground effect the up branch continues from the angle before it, not from cold starts."""
    ac = _wing()
    cond = vt.FlightCondition(V_inf=30.0, h=1.5)
    alphas = np.radians(np.arange(6.0, 20.01, 1.0))
    solver = NonlinearLLTSolver()
    with _GpuState() as gpu:
        gpu.set_device("cpu")
        gpu.set_precision("float64")
        res = _quiet(solver.solve_sweep, ac, cond, _SETTINGS, alphas, hysteresis=True)
        singles = [_quiet(solver.solve, ac, vt.FlightCondition(V_inf=30.0, h=1.5, alpha=a), _SETTINGS)
                   for a in alphas]
    cl = np.array([r.totals.CL for r in res])
    # The ascending continuation states at 15, 17 and 20 deg, past the maximum
    # lift. Cold single solves give 0.7413, 0.6598 and 0.6067 there.
    for deg, value in ((15.0, 0.7331), (17.0, 0.7478), (20.0, 0.9194)):
        k = int(np.flatnonzero(np.isclose(np.degrees(alphas), deg))[0])
        assert cl[k] == pytest.approx(value, abs=2e-4)
        assert abs(cl[k] - singles[k].totals.CL) > 1e-3


def test_limits_of_the_two_solution_rules_sit_in_gaps():
    """The states of one branch agree much closer than the limits, and different states differ much more.

    The theory page gives the limit of the asymmetry measure and this gap.
    """
    ac = _wing()
    solver = NonlinearLLTSolver()
    alphas = np.radians(np.arange(6.0, 20.01, 1.0))
    for h in (None, 1.5):
        res = _quiet(solver.solve_sweep, ac, vt.FlightCondition(V_inf=30.0, h=h), _SETTINGS, alphas, hysteresis=True)
        gaps = np.array([abs(r.details["hysteresis"]["difference"]["CL"]) for r in res])
        differ = gaps > HYSTERESIS_CL_DIFFERENCE
        assert differ.any() and gaps[differ].min() > 0.03
        assert gaps[~differ].max() < 1e-6
    decayed, roots = [], []
    for seed, angles in ((0.02, (6.0,)), (0.1, np.arange(10.0, 20.0)), (0.5, np.arange(10.0, 20.0))):
        for angle in angles:
            r = _quiet(solver.solve, ac, vt.FlightCondition(V_inf=30.0, alpha=np.radians(angle)),
                       _with_seed(_SETTINGS, seed))
            assert r.converged
            measure = r.details["asymmetry"]
            (roots if measure > _ASYMMETRIC_ROOT_LIMIT else decayed).append(measure)
    assert len(decayed) > 5 and max(decayed) < 1e-6
    assert len(roots) > 5 and min(roots) > 0.2


def test_seeded_pass_seeds_every_case_except_the_exact_top_start(monkeypatch):
    """Every seeded case gets the offset; the top down case starts from the exact top state."""
    ac = _wing()
    cond = vt.FlightCondition(V_inf=30.0)
    alphas = np.radians(np.arange(6.0, 20.01, 1.0))
    seed = 0.1
    solver = NonlinearLLTSolver()
    calls = []
    orig = NonlinearLLTSolver.solve_lattice

    def spy(self, lattice, condition, settings, *args, **kwargs):
        res = orig(self, lattice, condition, settings, *args, **kwargs)
        calls.append((condition, settings, kwargs.get("gamma0"), res))
        return res

    monkeypatch.setattr(NonlinearLLTSolver, "solve_lattice", spy)
    ups = _quiet(solver.solve_sweep, ac, cond, _with_seed(_SETTINGS, seed), alphas, hysteresis=True)
    downs_desc = [_down(r) for r in ups[::-1]]
    n = alphas.size
    assert len(calls) == 2 * n
    lattice = ups[0].details["lattice"]
    sign = np.where(lattice.qc_mid[:, 1] >= 0.0, 1.0, -1.0)
    for k in range(1, n):
        if ups[k - 1].converged:
            expected = ups[k - 1].details["gamma"] * (1.0 + seed * sign)
            np.testing.assert_allclose(calls[k][2], expected, rtol=1e-13, atol=1e-14)
    down_calls = calls[n:]
    np.testing.assert_array_equal(down_calls[0][2], ups[-1].details["gamma"])
    assert not any(c[1].use_symmetry for c in calls)
    for k in range(1, n):
        if downs_desc[k - 1].converged:
            expected = downs_desc[k - 1].details["gamma"] * (1.0 + seed * sign)
            np.testing.assert_allclose(down_calls[k][2], expected, rtol=1e-13, atol=1e-14)
    # At the top the two branches meet: the down case starts from the exact top state.
    np.testing.assert_array_equal(downs_desc[0].details["gamma"], ups[-1].details["gamma"])
    assert downs_desc[0].totals.CL == ups[-1].totals.CL


def test_seeded_results_report_asymmetry_and_a_note():
    """Each result of a seeded pass gives an asymmetry measure and a note."""
    ac = _wing()
    cond = vt.FlightCondition(V_inf=30.0)
    alphas = np.radians(np.arange(6.0, 20.01, 1.0))
    ups = _quiet(NonlinearLLTSolver().solve_sweep, ac, cond, _with_seed(_SETTINGS, 0.1), alphas,
                 hysteresis=True)
    downs = [_down(r) for r in ups]
    assert max(r.details["asymmetry"] for r in ups) > 1e-2
    for r in [*ups, *downs]:
        assert "asymmetry" in r.details
        gamma = np.asarray(r.details["gamma"], dtype=float)
        mirror = np.asarray(r.details["lattice"].panel_mirror, dtype=int)
        ok = mirror >= 0
        expected = float(np.max(np.abs(gamma[ok] - gamma[mirror[ok]])) / np.max(np.abs(gamma)))
        assert r.details["asymmetry"] == pytest.approx(expected, rel=1e-12, abs=1e-15)
        notes = [n for n in r.details["notes"] if "cannot prove" in n]
        assert notes and "seed" in notes[0].lower()
        assert any("cannot prove" in w for w in r.totals.trust.warnings)


# ---------------------------------------------------------------------------
# Trust rule for a second root (graded two-solution rule and V1 branches)
# ---------------------------------------------------------------------------

def test_graded_two_solution_rule_limits():
    """The graded rule uses max(1 % of the value, the absolute floor)."""
    from ventorum.core.trust import _TWO_SOLUTION_ABSOLUTE_LIMIT, _grade_two_solutions

    small = _grade_two_solutions({"Cl": 0.5, "Cd": 0.02, "Cm": -0.1},
                                {"Cl": 0.505, "Cd": 0.02001, "Cm": -0.0995},
                                ("Cl", "Cd", "Cm"), _TWO_SOLUTION_ABSOLUTE_LIMIT)
    assert small["rating"] == "MODERATE"
    assert small["spread"]["Cl"] == pytest.approx(0.005)
    assert small["limits"]["Cl"] == pytest.approx(0.01)
    assert small["unreliable"] is False
    large = _grade_two_solutions({"Cl": 2.0, "Cd": 0.02, "Cm": -0.1},
                                {"Cl": 2.025, "Cd": 0.02, "Cm": -0.1},
                                ("Cl", "Cd", "Cm"), _TWO_SOLUTION_ABSOLUTE_LIMIT)
    assert large["rating"] == "UNRELIABLE"
    assert large["limits"]["Cl"] == pytest.approx(0.02)
    assert large["unreliable"] is True


def test_lifting_line_hysteresis_applies_the_graded_trust_rule():
    """A differing lifting-line pair lowers both branches and warns in trust.warnings."""
    ac = _wing()
    cond = vt.FlightCondition(V_inf=30.0)
    alphas = np.radians(np.arange(6.0, 20.01, 1.0))
    res = _quiet(NonlinearLLTSolver().solve_sweep, ac, cond, _SETTINGS, alphas, hysteresis=True)
    downs = [_down(r) for r in res]
    k = int(np.flatnonzero(np.isclose(np.degrees(alphas), 16.0))[0])
    up, down = res[k], downs[k]
    for r in (up, down):
        assert r.totals.trust.rating == "UNRELIABLE"
        assert r.totals.trust.score == 0.0
        assert any("Hysteresis" in w for w in r.totals.trust.warnings)
    assert up.details.get("two_solutions", {}).get("trust_rating") == "UNRELIABLE"
    assert down.details.get("two_solutions", {}).get("trust_rating") == "UNRELIABLE"


def test_v1_hysteresis_sets_post_stall_branch_trust_on_both_branches(monkeypatch):
    """V1 sets the post-stall branch penalty on the up and the down branch."""
    ac, conds, settings, polar = _v1_inputs()
    import ventorum.viscous.alpha_correction as ac_mod

    captured = []
    attach = ac_mod._attach_hysteresis

    def spy(up_results, down_results, *args, **kwargs):
        captured.append((list(up_results), list(down_results)))
        out = attach(up_results, down_results, *args, **kwargs)
        return out

    monkeypatch.setattr(ac_mod, "_attach_hysteresis", spy)
    res = _quiet(solve_viscous_v1, ac, conds, settings, polar, model="llt", hysteresis=True)
    up_list, down_list = captured[0]
    k = 0
    up, down = up_list[k], down_list[k]
    assert res[k].totals.CL == up.totals.CL
    assert up.details["hysteresis"]["differ"]
    assert up.totals.trust.factors.get("post_stall_branch") == pytest.approx(0.35)
    assert down.totals.trust.factors.get("post_stall_branch") == pytest.approx(0.35)
    assert any("Hysteresis" in w for w in up.totals.trust.warnings)
    assert any("Hysteresis" in w for w in down.totals.trust.warnings)


def test_lifting_line_seeded_asymmetric_root_gets_the_graded_trust_rule():
    """A seeded asymmetric root with the symmetric root converged is graded as a second root."""
    ac = _wing()
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(10.0))
    solver = NonlinearLLTSolver()
    base = _quiet(solver.solve, ac, cond, _SETTINGS)
    seeded = _quiet(solver.solve, ac, cond, _with_seed(_SETTINGS, 0.3))
    assert seeded.converged and seeded.details["asymmetry"] > 1e-3
    assert seeded.totals.trust.rating == "UNRELIABLE"
    assert seeded.totals.trust.score == 0.0
    assert "two_solution_pair" in seeded.totals.trust.factors
    record = seeded.details["two_solutions"]
    assert record["trust_rating"] == "UNRELIABLE"
    assert record["spread"]["CL"] == pytest.approx(abs(base.totals.CL - seeded.totals.CL), rel=1e-9)
    assert record["limits"]["CL"] == pytest.approx(max(0.01 * abs(base.totals.CL), 0.01), rel=1e-9)
    notes = [n for n in seeded.details["notes"] if "asymmetric-seed root" in n]
    assert len(notes) == 1
    assert notes[0].count("Trust rating") == 1
    warnings_ = [w for w in seeded.totals.trust.warnings if "asymmetric-seed root" in w]
    assert len(warnings_) == 1
    assert "UNRELIABLE" in warnings_[0]
    assert record["note"] == notes[0]


def test_seeded_hysteresis_sweep_up_and_down_agreeing_on_asymmetric_root_gets_the_rule():
    """When up and down agree on the asymmetric root, the symmetric root gives the pair evidence."""
    ac = _wing()
    cond = vt.FlightCondition(V_inf=30.0)
    alphas = np.radians(np.arange(6.0, 20.01, 1.0))
    res = _quiet(NonlinearLLTSolver().solve_sweep, ac, cond, _with_seed(_SETTINGS, 0.3), alphas,
                 hysteresis=True)
    k = int(np.flatnonzero(np.isclose(np.degrees(alphas), 10.0))[0])
    up = res[k]
    down = _down(up)
    assert up.details["hysteresis"]["differ"] is False
    assert down.details["hysteresis"]["differ"] is False
    assert up.converged and down.converged
    assert up.details["asymmetry"] > 1e-3 and down.details["asymmetry"] > 1e-3
    for root in (up, down):
        assert root.totals.trust.rating == "UNRELIABLE"
        assert root.totals.trust.score == 0.0
        record = root.details["two_solutions"]
        assert record["trust_rating"] == "UNRELIABLE"
        notes = [n for n in root.details["notes"] if "asymmetric-seed root" in n]
        assert len(notes) == 1
        warnings_ = [w for w in root.totals.trust.warnings if "asymmetric-seed root" in w]
        assert len(warnings_) == 1 and "UNRELIABLE" in warnings_[0]


def test_v1_seeded_asymmetric_root_sets_post_stall_branch_rule():
    """A V1 seeded asymmetric root adds the symmetric root to branches and applies the cap."""
    ac, conds, settings, polar = _v1_inputs()
    res = _quiet(solve_viscous_v1, ac, conds[4], _with_seed(settings, 0.5), polar, model="llt")
    assert res.converged and res.details["asymmetry"] > 1e-3
    assert res.totals.CL == pytest.approx(0.6115, abs=2e-3)
    assert res.totals.trust.factors.get("post_stall_branch") == pytest.approx(0.35)
    assert res.totals.trust.rating == "UNRELIABLE"
    roots = res.details["branches"]
    assert len(roots) == 2
    assert any(r is res for r in roots)
    sym = next(r for r in roots if r is not res)
    assert sym.converged and sym.totals.CL == pytest.approx(0.5701, abs=2e-3)
    assert sym.totals.trust.factors.get("post_stall_branch") == pytest.approx(0.35)
    notes = [n for n in res.details["notes"]
             if n.startswith(("Non-unique post-stall solution:", "Hysteresis:"))]
    assert len(notes) == 1
    assert "2 converged branches" in notes[0]
    warnings_ = [w for w in res.totals.trust.warnings
                 if w.startswith(("Non-unique post-stall solution:", "Hysteresis:"))]
    assert len(warnings_) == 1 and "2 converged branches" in warnings_[0]
    assert notes[0] in sym.details["notes"]


def test_lifting_line_seeded_hysteresis_keeps_one_record_and_one_note_per_root():
    """A seeded hysteresis pair with the symmetric root converged keeps one merged record and note."""
    ac = _wing()
    cond = vt.FlightCondition(V_inf=30.0)
    alphas = np.radians(np.arange(6.0, 20.01, 1.0))
    res = _quiet(NonlinearLLTSolver().solve_sweep, ac, cond, _with_seed(_SETTINGS, 0.3), alphas,
                 hysteresis=True)
    k = int(np.flatnonzero(np.isclose(np.degrees(alphas), 12.0))[0])
    up = res[k]
    down = _down(up)
    assert up.details["hysteresis"]["differ"] is True
    for root in (up, down):
        records = [root.details["two_solutions"]]
        assert len(records) == 1
        record = records[0]
        assert record["trust_rating"] == "UNRELIABLE"
        notes = [n for n in root.details["notes"]
                 if n.startswith(("Hysteresis:", "Two converged solutions:"))]
        assert len(notes) == 1
        assert "asymmetric-seed root" in notes[0] and "Hysteresis:" in notes[0]
        warnings_ = [w for w in root.totals.trust.warnings
                     if w.startswith(("Hysteresis:", "Two converged solutions:"))]
        assert warnings_ == notes
        assert record["note"] == notes[0]


def test_v1_seeded_hysteresis_keeps_one_record_and_one_note_per_root():
    """With a hysteresis pair, the V1 branch record holds every root once and one consolidated note."""
    ac, conds, settings, polar = _v1_inputs()
    res = _quiet(solve_viscous_v1, ac, conds, _with_seed(settings, 0.5), polar, model="llt",
                 hysteresis=True)
    r14 = res[2]
    assert r14.details["hysteresis"]["differ"] is True
    roots = r14.details["branches"]
    assert len(roots) >= 3
    cls = [float(root.totals.CL) for root in roots]
    assert len(cls) == len(set(round(v, 6) for v in cls))
    assert any(root is r14 for root in roots)
    note_texts = []
    for root in roots:
        assert root.details["branches"] == roots
        assert root.totals.trust.factors.get("post_stall_branch") == pytest.approx(0.35)
        notes = [n for n in root.details["notes"]
                 if n.startswith(("Non-unique post-stall solution:", "Hysteresis:"))]
        assert len(notes) == 1
        assert f"{len(roots)} converged branches" in notes[0]
        warnings_ = [w for w in root.totals.trust.warnings
                     if w.startswith(("Non-unique post-stall solution:", "Hysteresis:"))]
        assert warnings_ == notes
        note_texts.append(notes[0])
    assert len(set(note_texts)) == 1


def test_v1_hysteresis_adds_the_down_root_to_the_branches_record():
    """The V1 lifting-line down root is a third converged branch at 16 deg."""
    ac, conds, settings, polar = _v1_inputs()
    res = _quiet(solve_viscous_v1, ac, conds, settings, polar, model="llt", hysteresis=True)
    r16 = res[3]
    branches = r16.details.get("branches", [])
    assert len(branches) == 3
    cls = sorted(float(b.totals.CL) for b in branches)
    assert cls[0] == pytest.approx(0.6650, abs=2e-3)
    assert cls[1] == pytest.approx(0.7872, abs=2e-3)
    assert cls[2] == pytest.approx(0.8103, abs=2e-3)


def test_2d_hysteresis_applies_the_graded_two_solution_rule():
    """A differing 2D hysteresis pair gets the graded two-solution rating."""
    body = airfoil("0012").repanel(n_panels=80)
    alphas = np.arange(10.0, 22.01, 2.0)
    res = _quiet(solve_viscous_2d, body, alphas, 1e6, hysteresis=True)
    k = int(np.flatnonzero(alphas == 20.0)[0])
    assert res.details[k]["hysteresis"]["differ"]
    two = res.details[k].get("two_solutions")
    assert two is not None
    assert two["trust_rating"] == "UNRELIABLE"
    assert two["spread"]["Cl"] > 0.0
    assert "UNRELIABLE" in res.reason[k]


def test_v1_hysteresis_lists_the_differing_angles_not_only_the_span():
    """The V1 llt sweep lists 10, 14 and 16 deg; 12 deg agrees in both passes."""
    ac, conds, settings, polar = _v1_inputs()
    res = _quiet(solve_viscous_v1, ac, conds, settings, polar, model="llt", hysteresis=True)
    entry = res[0].details["hysteresis"]
    assert entry["range_deg"] == [10.0, 16.0]
    assert entry["differing_deg"] == [10.0, 14.0, 16.0]
    flags = [r.details["hysteresis"]["differ"] for r in res]
    assert flags == [True, False, True, True, False, False]


def test_v1_hysteresis_has_one_branch_note_with_the_correct_count():
    """At 16 deg the V1 lifting-line record has three roots and one note with the count."""
    ac, conds, settings, polar = _v1_inputs()
    res = _quiet(solve_viscous_v1, ac, conds, settings, polar, model="llt", hysteresis=True)
    r16 = res[3]
    assert len(r16.details["branches"]) == 3
    notes = [n for n in r16.details["notes"]
             if "Non-unique post-stall solution" in n or "Hysteresis:" in n]
    assert len(notes) == 1
    assert "3 converged branches" in notes[0]
    warnings = [w for w in r16.totals.trust.warnings
                if "converged branches differ" in w or "Hysteresis:" in w]
    assert len(warnings) == 1
    assert "3 converged branches" in warnings[0]


def test_2d_hysteresis_merges_an_existing_two_solution_pair():
    """The closed 4412 at 4 deg keeps one two-solution record and one note for the same root."""
    sharp = airfoil("4412", n_points=161, closed_te=True).repanel(n_panels=160)
    alphas = [0.0, 2.0, 4.0, 6.0, 8.0]
    res = _quiet(solve_viscous_2d, sharp, alphas, 1e6, hysteresis=True)
    k = 2
    d = res.details[k]
    assert d["hysteresis"]["differ"]
    two = d["two_solutions"]
    assert two["trust_rating"] == "MODERATE"
    assert two["other"]["Cl"] == pytest.approx(0.8927761060095654, rel=1e-9)
    assert d["hysteresis"]["other_result"]["Cl"] == pytest.approx(
        two["other"]["Cl"], abs=2.0 * TWO_SOLUTION_TOL)
    reason = res.reason[k]
    assert reason.count("two converged solutions") == 1
    assert reason.count("Trust rating") == 1
    assert "hysteresis:" not in reason.lower()
    down_reason = d["hysteresis"]["other_result"]["reason"]
    assert down_reason.count("two converged solutions") == 1
    assert two["note"] in down_reason


@pytest.mark.slow
@pytest.mark.parametrize("options", [{"tol": 1e-4}, {"check_two_solutions": False}])
def test_2d_hysteresis_pair_has_one_record_without_the_two_solution_check(options):
    """A pair of the descending pass is a second solution: its row does not say that it was not checked.

    Closed NACA 4412, 160 panels, 0 to 8 deg. The two-solution check does not run: the Newton tolerance
    is too large, or the option is off. The descending pass finds the second solution at 4 deg. The row
    had the MODERATE record of the pair and also the note that the angle was not checked for a second
    solution. The other angles have no pair and keep that note.
    """
    sharp = airfoil("4412", n_points=161, closed_te=True).repanel(n_panels=160)
    res = _quiet(solve_viscous_2d, sharp, [0.0, 2.0, 4.0, 6.0, 8.0], 1e6, hysteresis=True, **options)
    unchecked = "not checked for a second converged solution"
    for alpha, details, reason in zip(res.alpha, res.details, res.reason):
        pair = details.get("two_solutions")
        assert details["hysteresis"]["differ"] is (pair is not None)
        assert (unchecked in reason) is (pair is None), (alpha, reason)
        assert ("hysteresis: the descending pass found a different solution" in reason) is (pair is not None)
    two = res.details[2]["two_solutions"]
    assert two["trust_rating"] == "MODERATE"
    assert two["other"]["Cl"] == pytest.approx(0.8927761060095654, abs=1e-6)
    assert two["selected_route"] == "hysteresis ascending pass"
    assert res.details[2]["hysteresis"]["other_result"]["details"]["two_solutions"]["trust_rating"] == "MODERATE"


def _synthetic_2d_row(alpha, cl, reason="converged", details=None):
    """Return a minimal result row for the 2D hysteresis merge tests."""
    row = {"alpha": alpha, "Cl": cl, "Cd": 0.02, "Cm": -0.1, "converged": True,
           "reason": reason}
    if details is not None:
        row["details"] = details
    return row


def test_2d_hysteresis_merge_appends_the_pair_note_to_the_down_row():
    """A descending root already in the record adds the pair note to the down-row reason once."""
    spread = {"Cl": 1.5e-4, "Cd": 0.0, "Cm": 0.0}
    limits = {"Cl": 0.01, "Cd": 1e-4, "Cm": 2e-3}
    existing = {
        "trust_rating": "MODERATE", "tolerance": TWO_SOLUTION_TOL, "limits": limits,
        "spread": spread, "selected_route": "cold start at the angle", "note": "two converged solutions old note",
        "primary": {"Cl": 1.0, "Cd": 0.02, "Cm": -0.1},
        "other": {"Cl": 1.00015, "Cd": 0.02, "Cm": -0.1}, "uncertainty": dict(spread),
    }
    up = _synthetic_2d_row(4.0, 1.0, details={"two_solutions": existing})
    down = _synthetic_2d_row(4.0, 1.00015)
    vs._attach_hysteresis({4.0: up}, {4.0: down}, "top")
    assert down["details"]["two_solutions"] is existing
    assert down["reason"] == f"converged; {existing['note']}"
    assert up["reason"] == "converged"


def test_2d_hysteresis_merge_keeps_the_worst_moderate_spread():
    """A new MODERATE descending root with a worse spread updates the merged record and both reasons."""
    spread = {"Cl": 1.5e-4, "Cd": 0.0, "Cm": 0.0}
    limits = {"Cl": 0.01, "Cd": 1e-4, "Cm": 2e-3}
    existing = {
        "trust_rating": "MODERATE", "tolerance": TWO_SOLUTION_TOL, "limits": limits,
        "spread": spread, "selected_route": "cold start at the angle", "note": "two converged solutions old note",
        "primary": {"Cl": 1.0, "Cd": 0.02, "Cm": -0.1},
        "other": {"Cl": 1.00015, "Cd": 0.02, "Cm": -0.1}, "uncertainty": dict(spread),
    }
    up = _synthetic_2d_row(4.0, 1.0, details={"two_solutions": existing})
    down = _synthetic_2d_row(4.0, 1.0008)
    vs._attach_hysteresis({4.0: up}, {4.0: down}, "top")
    assert down["details"]["two_solutions"] is existing
    assert existing["trust_rating"] == "MODERATE"
    assert existing["spread"]["Cl"] == pytest.approx(0.0008, abs=1e-12)
    assert existing["limits"]["Cl"] == pytest.approx(0.01, abs=1e-12)
    assert existing["uncertainty"]["Cl"] == pytest.approx(0.0008, abs=1e-12)
    assert len(existing["others"]) == 1
    assert "another descending root" in up["reason"]
    assert down["reason"].count("another descending root") == 1


# ---------------------------------------------------------------------------
# Public interface: settings field, keywords and common schema
# ---------------------------------------------------------------------------

def test_asymmetric_seed_settings_validation_and_single_analyze():
    """The seed is a SolverSettings field in [0, 1); a bad solver is refused."""
    from ventorum.utils.validation import validate_solver_settings

    for bad in (-0.1, 1.0, 1.5, float("nan")):
        s = vt.SolverSettings(solver_type="nonlinear", asymmetric_seed=bad)
        with pytest.raises(ValueError, match="asymmetric_seed"):
            validate_solver_settings(s)
    for solver in ("vlm", "linear", "fourier"):
        s = vt.SolverSettings(solver_type=solver, asymmetric_seed=0.1)
        with pytest.raises(ValueError, match="nonlinear"):
            validate_solver_settings(s)
    assert vt.SolverSettings().asymmetric_seed == 0.0
    s = _with_seed(_SETTINGS, 0.1)
    assert s.clone().asymmetric_seed == 0.1
    ac = _wing()
    base = _quiet(vt.analyze, ac, alpha_deg=14.0, V_inf=30.0, settings=_SETTINGS)
    assert base.symmetry_used and "asymmetry" not in base.details
    res = _quiet(vt.analyze, ac, alpha_deg=14.0, V_inf=30.0, settings=s)
    assert not res.symmetry_used
    assert res.details["asymmetry"] > 1e-2
    assert any("cannot prove" in w for w in res.totals.trust.warnings)


def test_asymmetric_seed_validation_and_agent_parser_name_the_v1_coupling():
    """The refusal names both supported users; the agent settings parser accepts V1 seeds."""
    from ventorum.agent.schemas import parse_settings
    from ventorum.utils.validation import validate_solver_settings

    for solver in ("vlm", "linear", "fourier"):
        s = vt.SolverSettings(solver_type=solver, asymmetric_seed=0.1)
        with pytest.raises(ValueError) as info:
            validate_solver_settings(s)
        message = str(info.value)
        assert "nonlinear lifting line" in message
        assert "V1 lattice coupling" in message
        assert "vlm" in message and "llt" in message
    for solver in (None, "auto", "vlm", "linear", "nonlinear"):
        spec = {"asymmetric_seed": 0.1} if solver is None else {"solver": solver, "asymmetric_seed": 0.1}
        assert parse_settings(spec).asymmetric_seed == pytest.approx(0.1)
    with pytest.raises(ValueError) as info:
        parse_settings({"solver": "fourier", "asymmetric_seed": 0.1})
    message = str(info.value)
    assert "nonlinear lifting line" in message
    assert "V1 lattice coupling" in message and "vlm" in message and "llt" in message


def test_hysteresis_interface_and_common_schema():
    """The nonlinear hysteresis is a solve_sweep keyword and returns input order."""
    import ventorum.solvers.nonlinear as nl

    solver = NonlinearLLTSolver()
    assert not hasattr(solver, "solve_hysteresis")
    assert not hasattr(nl, "HysteresisSweep")
    assert "HysteresisSweep" not in dir(vt)
    ac = _wing()
    cond = vt.FlightCondition(V_inf=30.0)
    alphas = np.radians(np.array([16., 10., 14., 12.]))
    res = _quiet(solver.solve_sweep, ac, cond, _SETTINGS, alphas, hysteresis=True)
    assert [round(float(np.degrees(r.condition.alpha)), 6) for r in res] == [16.0, 10.0, 14.0, 12.0]
    for r in res:
        e = r.details["hysteresis"]
        assert set(e) == _HYST_KEYS
        assert e["branch"] == "up"
        assert set(e["other"]) == _OTHER_KEYS
        assert set(e["difference"]) == {"CL", "CDi", "Cm"}
        assert e["start"] in ("top", "cold")
        assert isinstance(e["other_result"], vt.SolverResult)
        assert e["other_result"].details["hysteresis"]["branch"] == "down"
        assert e["other_result"].details["hysteresis"]["other_result"] is r
        assert e["other"]["alpha_deg"] == round(float(np.degrees(r.condition.alpha)), 12) or (
            e["other"]["alpha_deg"] == round(float(np.degrees(r.condition.alpha)), 6))
        assert e["start"] == "top"
        if e["differ"]:
            assert e["range_deg"] is not None and len(e["range_deg"]) == 2
            assert e["differing_deg"]
            assert e["range_deg"] == [min(e["differing_deg"]), max(e["differing_deg"])]


def test_analyze_sweep_hysteresis_keyword():
    """The top-level analyze_sweep takes hysteresis for the nonlinear lifting line."""
    alphas = np.arange(6.0, 20.01, 1.0)
    res = _quiet(vt.analyze_sweep, _wing(), alphas, V_inf=30.0, settings=_SETTINGS, hysteresis=True)
    assert len(res) == len(alphas)
    assert all("hysteresis" in r.details for r in res)
    assert any(r.details["hysteresis"]["differ"] for r in res)
    assert any(r.totals.trust.rating == "UNRELIABLE" for r in res)
    with pytest.raises(ValueError, match="nonlinear"):
        vt.analyze_sweep(_wing(), [2.0, 4.0], V_inf=30.0, solver="linear", hysteresis=True)
    with pytest.raises((TypeError, ValueError), match="hysteresis"):
        vt.analyze_sweep(_wing(), [2.0], V_inf=30.0, settings=_SETTINGS, hysteresis="yes")


def test_agent_airfoil_polar_tool_hysteresis_call_and_xfoil_refusal():
    """The airfoil polar tool runs the 2D hysteresis pass, reports its entries and refuses XFOIL."""
    from ventorum.agent import call_tool

    got = call_tool("ventorum_airfoil_polar", {
        "section": "0012", "Re": 1e6, "alphas_deg": [0.0, 2.0], "n_panels": 80,
        "check_two_solutions": False, "hysteresis": True,
    })
    assert got["status"] == "success", got
    assert got["options"]["hysteresis"] is True
    assert got["converged"] == [True, True]
    entries = got["hysteresis"]
    assert isinstance(entries, list) and len(entries) == 2
    for entry in entries:
        assert set(entry) == {"other_Cl", "other_Cd", "other_Cm", "differ", "differing_deg", "start"}
        assert entry["start"] == "top"
        assert isinstance(entry["differ"], bool)
        assert isinstance(entry["differing_deg"], list)
        assert entry["other_Cl"] is not None
    refused = call_tool("ventorum_airfoil_polar", {
        "section": "0012", "Re": 1e6, "alphas_deg": [0.0, 2.0], "source": "xfoil", "hysteresis": True,
    })
    assert refused["status"] == "error", refused
    assert refused["error"]["type"] == "invalid_method"
    assert "hysteresis" in refused["error"]["message"]


def test_agent_polar_tool_hysteresis_schema_and_call():
    """The agent polar tools expose hysteresis and the settings expose the seed."""
    from ventorum.agent import call_tool, get_tool_schemas

    schemas = {t["name"]: t["inputSchema"]["properties"] for t in get_tool_schemas("mcp")}
    props = schemas["ventorum_polar_sweep"]
    assert props["hysteresis"]["type"] == "boolean"
    assert "asymmetric_seed" in props["settings"]["properties"]
    assert schemas["ventorum_airfoil_polar"]["hysteresis"]["type"] == "boolean"
    got = call_tool("ventorum_polar_sweep", {
        "wing": {"span_m": 6.0, "chord_m": 1.0},
        "flight_condition": {"V_inf_m_s": 30.0},
        "alpha_start_deg": 0.0, "alpha_end_deg": 4.0, "alpha_step_deg": 2.0,
        "settings": {"solver": "nonlinear", "n_panels": 8},
        "hysteresis": True,
    })
    assert got["status"] == "success", got
    assert len(got["polar_table"]) == 3


def test_agent_polar_sweep_hysteresis_row_field_and_warning_label():
    """The polar sweep rows give the short hysteresis field and keep the Hysteresis warning label."""
    from ventorum.agent.tools import polar_sweep

    args = {
        "wing": _wing(),
        "flight_condition": {"V_inf_m_s": 30.0},
        "alpha_start_deg": 6.0, "alpha_end_deg": 20.0, "alpha_step_deg": 2.0,
        "settings": {"solver": "nonlinear", "n_panels": 16},
        "hysteresis": True, "detail_level": "full",
    }
    got = _quiet(polar_sweep, **args)
    assert got["status"] == "success", got
    rows = {round(float(r["alpha_deg"]), 6): r for r in got["polar_table"]}
    assert len(rows) == 8
    for row in rows.values():
        field = row["hysteresis"]
        assert set(field) == {"other_CL", "differ", "differing_deg"}
        assert isinstance(field["other_CL"], float)
        assert isinstance(field["differ"], bool)
        assert field["differing_deg"] == [16.0, 18.0]
    for angle in (16.0, 18.0):
        row = rows[angle]
        assert row["hysteresis"]["differ"] is True
        assert "Hysteresis" in row["warnings"]
        assert row["warnings"].count("Hysteresis") == 1
    # The default call has no such field.
    plain = _quiet(polar_sweep, **{**args, "hysteresis": False})
    assert all("hysteresis" not in row for row in plain["polar_table"])


# ---------------------------------------------------------------------------
# Missing behaviour tests of the review
# ---------------------------------------------------------------------------

def test_first_down_solve_receives_the_top_gamma0(monkeypatch):
    """A spy sees the top circulation as gamma0 of the first down solve."""
    ac = _wing()
    cond = vt.FlightCondition(V_inf=30.0)
    alphas = np.radians(np.arange(6.0, 20.01, 1.0))
    solver = NonlinearLLTSolver()
    calls = []
    orig = NonlinearLLTSolver.solve_lattice

    def spy(self, lattice, condition, settings, *args, **kwargs):
        calls.append(kwargs.get("gamma0"))
        return orig(self, lattice, condition, settings, *args, **kwargs)

    monkeypatch.setattr(NonlinearLLTSolver, "solve_lattice", spy)
    ups = _quiet(solver.solve_sweep, ac, cond, _SETTINGS, alphas, hysteresis=True)
    assert len(calls) == alphas.size
    assert calls[0] is not None
    np.testing.assert_array_equal(calls[0], ups[-1].details["gamma"])


def test_v1_first_down_condition_receives_the_top_delta0(monkeypatch):
    """A spy sees the top corrections as delta0 of the first V1 down condition."""
    ac, conds, settings, polar = _v1_inputs()
    import ventorum.viscous.alpha_correction as ac_mod

    calls = []
    orig = ac_mod._solve_condition

    def spy(*args, **kwargs):
        # Positional order: solver, model, aircraft, condition, ..., delta0 is index 9.
        condition = args[3]
        delta0 = kwargs.get("delta0", args[9] if len(args) > 9 else None)
        calls.append((float(np.degrees(condition.alpha)), None if delta0 is None else np.array(delta0)))
        return orig(*args, **kwargs)

    monkeypatch.setattr(ac_mod, "_solve_condition", spy)
    res = _quiet(solve_viscous_v1, ac, conds, settings, polar, model="llt", hysteresis=True)
    n = len(conds)
    assert len(calls) == 2 * n
    # The first pass visits 10, 12, 14, 16, 18, 20 deg; the down pass starts at 20 deg.
    assert calls[n][0] == pytest.approx(20.0)
    assert calls[n][1] is not None
    expected = ac_mod._independent(res[-1])
    np.testing.assert_allclose(calls[n][1], expected, rtol=0, atol=1e-15)


def test_top_not_converged_records_a_cold_down_start():
    """A top angle that does not converge still gives both branches and records the start."""
    ac = _wing()
    cond = vt.FlightCondition(V_inf=30.0)
    alphas = np.radians(np.arange(6.0, 20.01, 1.0))
    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=16, max_iterations=2, tolerance=1e-8)
    ups = _quiet(NonlinearLLTSolver().solve_sweep, ac, cond, settings, alphas, hysteresis=True)
    assert not ups[-1].converged
    assert len(ups) == alphas.size
    for r in ups:
        entry = r.details["hysteresis"]
        assert entry["start"] in ("top", "cold")
        assert entry["other_result"].details["hysteresis"]["start"] == entry["start"]
    assert ups[-1].details["hysteresis"]["start"] == "cold"


def test_v1_hysteresis_vlm_reports_two_branches_and_both_ratings():
    """The V1 vortex-lattice model has a differing pair and rates both branches."""
    ac, conds, settings, polar = _v1_inputs()
    res = _quiet(solve_viscous_v1, ac, conds, settings, polar, model="vlm", hysteresis=True)
    assert len(res) == len(conds)
    differing = [r for r in res if r.details["hysteresis"]["differ"]]
    assert differing
    assert any(r.details["hysteresis"]["range_deg"] is not None for r in res)
    up = res[0]
    down = up.details["hysteresis"]["other_result"]
    assert up.totals.trust.factors.get("post_stall_branch") == pytest.approx(0.35)
    assert down.totals.trust.factors.get("post_stall_branch") == pytest.approx(0.35)
    assert up.totals.trust.rating != "HIGH"
    assert down.totals.trust.rating != "HIGH"


def test_seed_inside_a_sweep_reaches_an_asymmetric_branch_only_when_asked():
    """A seeded sweep reaches an asymmetric state; the default sweep stays symmetric."""
    ac = _wing()
    cond = vt.FlightCondition(V_inf=30.0)
    alphas = np.radians(np.arange(6.0, 20.01, 1.0))
    solver = NonlinearLLTSolver()
    plain = _quiet(solver.solve_sweep, ac, cond, _SETTINGS, alphas)
    assert all("asymmetry" not in r.details and r.symmetry_used for r in plain)
    seeded = _quiet(solver.solve_sweep, ac, cond, _with_seed(_SETTINGS, 0.1), alphas)
    assert any(r.details["asymmetry"] > 1e-2 for r in seeded)
    assert any("cannot prove" in note for r in seeded for note in r.details["notes"])
    assert all(not r.symmetry_used for r in seeded)


# ---------------------------------------------------------------------------
# V1 asymmetric seed and low findings L1 and later
# ---------------------------------------------------------------------------

def test_v1_asymmetric_seed_reaches_asymmetric_root_only_when_asked():
    """A symmetric V1 case reaches an asymmetric root with a degree offset seed only."""
    ac, conds, settings, polar = _v1_inputs()
    base = _quiet(solve_viscous_v1, ac, conds[3], settings, polar, model="llt")
    assert base.symmetry_used and "asymmetry" not in base.details
    zero = _quiet(solve_viscous_v1, ac, conds[3], _with_seed(settings, 0.0), polar, model="llt")
    assert zero.totals.CL == base.totals.CL
    np.testing.assert_array_equal(zero.details["delta"], base.details["delta"])
    seeded = _quiet(solve_viscous_v1, ac, conds[3], _with_seed(settings, 0.1), polar, model="llt")
    assert not seeded.symmetry_used
    assert seeded.details["asymmetry"] > 1e-2
    assert any("cannot prove" in n for n in seeded.details["notes"])
    assert any("cannot prove" in w for w in seeded.totals.trust.warnings)


def test_v1_seeded_hysteresis_applies_offset_except_exact_top_start(monkeypatch):
    """Every seeded V1 case gets the offset; the top down case starts from the exact top."""
    ac, conds, settings, polar = _v1_inputs()
    import ventorum.viscous.alpha_correction as ac_mod

    calls = []
    orig = ac_mod._solve_condition

    def spy(*args, **kwargs):
        condition = args[3]
        delta0 = kwargs.get("delta0", args[9] if len(args) > 9 else None)
        calls.append((float(np.degrees(condition.alpha)), bool(args[4].use_symmetry),
                      None if delta0 is None else np.array(delta0, dtype=float)))
        return orig(*args, **kwargs)

    monkeypatch.setattr(ac_mod, "_solve_condition", spy)
    seeded_settings = _with_seed(settings, 0.1)
    res = _quiet(solve_viscous_v1, ac, conds, seeded_settings, polar, model="llt", hysteresis=True)
    n = len(conds)
    # The seeded pass uses the full map (use_symmetry=False). The unseeded
    # symmetric-root probes of the graded rule use the fold and a cold start.
    pass_calls = [c for c in calls if not c[1]]
    probe_calls = [c for c in calls if c[1]]
    assert len(pass_calls) == 2 * n
    assert probe_calls
    assert all(c[2] is None for c in probe_calls)
    assert all(any(abs(c[0] - s[0]) < 1e-9 for s in pass_calls) for c in probe_calls)
    lattice = res[0].details["lattice"]
    sign = np.where(lattice.qc_mid[:, 1] >= 0.0, 1.0, -1.0)
    offset = np.radians(0.1) * sign
    # Up pass: every case starts from the previous result plus the offset.
    np.testing.assert_allclose(pass_calls[0][2], offset, rtol=0, atol=1e-15)
    for k in range(1, n):
        if res[k - 1].converged:
            expected = ac_mod._independent(res[k - 1]) + offset
            np.testing.assert_allclose(pass_calls[k][2], expected, rtol=0, atol=1e-15)
    # Down pass: the top case starts exactly from the top result without offset.
    np.testing.assert_array_equal(pass_calls[n][2], ac_mod._independent(res[-1]))
    delta_state = ac_mod._independent(res[-1])
    prev_down = res[-1].details["hysteresis"]["other_result"]
    if prev_down.converged and not prev_down.details.get("recovery_runs"):
        delta_state = ac_mod._independent(prev_down)
    for k in range(1, n):
        expected = delta_state + offset
        np.testing.assert_allclose(pass_calls[n + k][2], expected, rtol=0, atol=1e-15)
        cur_down = res[n - 1 - k].details["hysteresis"]["other_result"]
        if cur_down.converged and not cur_down.details.get("recovery_runs"):
            delta_state = ac_mod._independent(cur_down)
    # Each result of the seeded pass reports its asymmetry.
    for r in res:
        assert "asymmetry" in r.details


def test_v1_seed_is_refused_outside_the_v1_lattice_and_out_of_range():
    """The V1 seed rejects the panel model and a value of 1 or more."""
    ac, conds, settings, polar = _v1_inputs()
    with pytest.raises(ValueError, match="asymmetric_seed"):
        solve_viscous_v1(ac, conds[:1], _with_seed(settings, 0.1), polar, model="panel3d")
    with pytest.raises(ValueError, match="asymmetric_seed"):
        solve_viscous_v1(ac, conds[:1], _with_seed(settings, 1.0), polar, model="llt")


# ---------------------------------------------------------------------------
# Low findings L1 and later
# ---------------------------------------------------------------------------

def test_top_not_converged_down_pass_starts_from_highest_converged_angle(monkeypatch):
    """When the top fails, the first down solve starts from the highest converged result."""
    ac = _wing()
    cond = vt.FlightCondition(V_inf=30.0)
    alphas = np.radians(np.arange(6.0, 20.01, 1.0))
    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=16, max_iterations=2, tolerance=1e-8)
    solver = NonlinearLLTSolver()
    calls = []
    orig = NonlinearLLTSolver.solve_lattice

    def spy(self, lattice, condition, settings_, *args, **kwargs):
        res = orig(self, lattice, condition, settings_, *args, **kwargs)
        calls.append(kwargs.get("gamma0"))
        return res

    monkeypatch.setattr(NonlinearLLTSolver, "solve_lattice", spy)
    ups = _quiet(solver.solve_sweep, ac, cond, settings, alphas, hysteresis=True)
    assert any(r.converged for r in ups) and not ups[-1].converged
    highest = max(i for i, r in enumerate(ups) if r.converged)
    assert ups[-1].details["hysteresis"]["start"] == "cold"
    assert calls and calls[0] is not None
    np.testing.assert_array_equal(calls[0], ups[highest].details["gamma"])


def test_v1_top_not_converged_down_pass_starts_from_highest_converged(monkeypatch):
    """The first V1 down condition receives the corrections of the highest converged condition."""
    ac, conds, settings, polar = _v1_inputs()
    import ventorum.viscous.alpha_correction as ac_mod

    calls = []
    marked = {"done": False}
    orig = ac_mod._solve_condition

    def spy(*args, **kwargs):
        condition = args[3]
        delta0 = kwargs.get("delta0", args[9] if len(args) > 9 else None)
        calls.append((float(np.degrees(condition.alpha)), None if delta0 is None else np.array(delta0)))
        res = orig(*args, **kwargs)
        if not marked["done"] and abs(float(np.degrees(condition.alpha)) - 20.0) < 1e-9:
            res.converged = False
            marked["done"] = True
        return res

    monkeypatch.setattr(ac_mod, "_solve_condition", spy)
    res = _quiet(solve_viscous_v1, ac, conds, settings, polar, model="llt", hysteresis=True)
    assert not res[5].converged
    assert res[4].converged
    assert res[0].details["hysteresis"]["start"] == "cold"
    n = len(conds)
    assert calls[n][0] == pytest.approx(20.0)
    assert calls[n][1] is not None
    np.testing.assert_allclose(calls[n][1], ac_mod._independent(res[4]), rtol=0, atol=1e-15)


def test_lifting_line_hysteresis_tolerance_follows_settings_tolerance():
    """The branch limit is max(1e-3, 1000 * tolerance) and the entry reports it."""
    ac = _wing()
    cond = vt.FlightCondition(V_inf=30.0)
    alphas = np.radians(np.array([2.0, 4.0, 6.0]))
    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=16, max_iterations=80, tolerance=0.01)
    res = _quiet(NonlinearLLTSolver().solve_sweep, ac, cond, settings, alphas, hysteresis=True)
    for r in res:
        assert r.details["hysteresis"]["tolerance"] == pytest.approx(10.0)


def test_2d_top_not_converged_down_pass_starts_from_highest_converged(monkeypatch):
    """The first 2D down solve starts from the state of the highest converged angle."""
    body = airfoil("0012").repanel(n_panels=80)
    alphas = np.array([0.0, 2.0])
    calls = []
    marked = {"done": False}
    orig = vs._solve_angle

    def spy(nodes, a, Re, prev, tol, max_iter, kw, rules, cache):
        calls.append((float(a), prev is not None))
        row, state = orig(nodes, a, Re, prev, tol, max_iter, kw, rules, cache)
        if not marked["done"] and abs(float(a) - 2.0) < 1e-9:
            row["converged"] = False
            marked["done"] = True
        return row, state

    monkeypatch.setattr(vs, "_solve_angle", spy)
    res = _quiet(solve_viscous_2d, body, alphas, 1e6, hysteresis=True)
    assert not res.converged[1]
    assert res.details[0]["hysteresis"]["start"] == "cold"
    # First pass: 0 then 2 deg; the first down solve is at 2 deg from the 0 deg state.
    assert calls[2][0] == pytest.approx(2.0)
    assert calls[2][1] is True


def test_hysteresis_theory_page_states_the_non_physical_roots():
    """The lifting-line chapter says that a loop or asymmetric root is not physical hysteresis.

    The cited ICAS paper (Avoni et al. 2026, section 3.2) describes the
    multiple roots and the non-physical asymmetric spanwise distributions of
    lifting-line methods coupled directly to a non-monotonic section curve.
    """
    from pathlib import Path

    page = Path(__file__).resolve().parents[1] / "docs" / "theory" / "numerical_lifting_line.md"
    text = " ".join(page.read_text(encoding="utf-8").split())
    assert "A loop shows that the model equations have more than one root" in text
    assert "it is not a prediction of physical hysteresis" in text
    assert "non-physical asymmetric spanwise distributions" in text
    assert "not a prediction of one-sided physical stall" in text
