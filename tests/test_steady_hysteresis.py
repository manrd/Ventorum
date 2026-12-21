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
from ventorum.solvers.nonlinear import HYSTERESIS_CL_DIFFERENCE, HysteresisSweep, NonlinearLLTSolver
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
    sweep = _quiet(solver.solve_hysteresis, ac, cond, _SETTINGS, alphas)
    assert isinstance(sweep, HysteresisSweep)
    assert sweep.differing_deg is None
    for p, u in zip(plain, sweep.up):
        assert p.totals.CL == u.totals.CL
        assert p.totals.CDi == u.totals.CDi
        np.testing.assert_array_equal(p.details["gamma"], u.details["gamma"])


def test_hysteresis_needs_a_non_empty_angle_range():
    """A wrong angle list is refused."""
    solver = NonlinearLLTSolver()
    with pytest.raises(ValueError, match="alpha_range"):
        solver.solve_hysteresis(_wing(), vt.FlightCondition(V_inf=30.0), _SETTINGS, np.array([]))


def test_stalling_wing_gives_two_branches():
    """The up and the down sweep of a stalling wing reach different solutions."""
    ac = _wing()
    cond = vt.FlightCondition(V_inf=30.0)
    alphas = np.radians(np.arange(6.0, 20.01, 1.0))
    sweep = _quiet(NonlinearLLTSolver().solve_hysteresis, ac, cond, _SETTINGS, alphas)
    assert sweep.differing_deg is not None
    lo, hi = sweep.differing_deg
    assert lo < hi
    assert sweep.max_delta_cl > HYSTERESIS_CL_DIFFERENCE
    # Every angle has both branches, one entry per branch.
    assert len(sweep.up) == len(sweep.down) == alphas.size
    for u, d in zip(sweep.up, sweep.down[::-1]):
        assert u.details["hysteresis"]["branch"] == "up"
        assert d.details["hysteresis"]["branch"] == "down"
        assert u.details["hysteresis"]["other"]["converged"] == d.converged
        assert np.isfinite(u.details["hysteresis"]["delta_cl"])
    # A differing angle has the note in both branches.
    k = int(np.argmax([abs(u.totals.CL - d.totals.CL) for u, d in zip(sweep.up, sweep.down[::-1])]))
    for res in (sweep.up[k], sweep.down[::-1][k]):
        assert any("Hysteresis" in note for note in res.details["notes"])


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
    sweep = _quiet(solver.solve_hysteresis, ac, cond, _SETTINGS, alphas)
    # The up branch is the plain sweep; the one case-by-case pass is the down branch.
    assert len(starts) == 1
    assert starts[0] is not None
    np.testing.assert_array_equal(starts[0], sweep.up[-1].details["gamma"])


def test_each_hysteresis_branch_is_a_converged_root():
    """A second solve from a branch circulation stays on that branch."""
    ac = _wing()
    base = vt.FlightCondition(V_inf=30.0)
    solver = NonlinearLLTSolver()
    alphas = np.radians(np.array([10., 12., 14., 16., 18.]))
    sweep = _quiet(solver.solve_hysteresis, ac, base, _SETTINGS, alphas)
    # The angle with the largest branch difference.
    k = int(np.argmax([abs(u.totals.CL - d.totals.CL) for u, d in zip(sweep.up, sweep.down[::-1])]))
    u, d = sweep.up[k], sweep.down[::-1][k]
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
    g_zero, _, info_zero = _quiet(solver.solve_circulation, lattice, cond, _SETTINGS, None, asymmetric_seed=0.0)
    np.testing.assert_array_equal(g_zero, g0)
    assert info_zero.symmetric

    g1, _, info1 = _quiet(solver.solve_circulation, lattice, cond, _SETTINGS, None, asymmetric_seed=0.1)
    assert not info1.symmetric and info1.converged
    assert asymmetry(g1) > 1e-2
    # The asymmetric state is a root: a solve from it with a tiny seed stays there.
    g2, _, info2 = _quiet(solver.solve_circulation, lattice, cond, _SETTINGS, None, gamma0=g1,
                          asymmetric_seed=1e-9)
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
    g, _, info = _quiet(solver.solve_circulation, lattice, cond, _SETTINGS, None, asymmetric_seed=0.02)
    assert info.converged
    assert np.max(np.abs(g[ok] - g[mirror[ok]])) < 1e-6


@pytest.mark.parametrize("bad", [-0.1, np.nan, np.inf, "x", None])
def test_asymmetric_seed_validation(bad):
    """A seed that is not finite and >= 0 is refused."""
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
    _quiet(solver.solve_hysteresis, ac, cond, _SETTINGS, alphas, asymmetric_seed=0.1)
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
    for p, r in zip(plain, res):
        # The returned loads are those of the first pass, bit for bit.
        assert p.totals.CL == r.totals.CL
        entry = r.details["hysteresis"]
        assert entry["branch"] == "up"
        assert set(entry["down"]) == {"CL", "CDi", "Cm", "converged"}
        assert entry["tolerance"] == BRANCH_CL_DIFFERENCE
        assert entry["differ"] == (abs(entry["difference"]["CL"]) > BRANCH_CL_DIFFERENCE
                                   and entry["down"]["converged"] and r.converged)
    # The default call adds no entry.
    assert all("hysteresis" not in p.details for p in plain)


def test_v1_hysteresis_is_refused_outside_the_v1_lattice_coupling():
    """The panel method and V2 refuse the option."""
    ac, conds, settings, polar = _v1_inputs()
    with pytest.raises(ValueError, match="hysteresis"):
        solve_viscous_v1(ac, conds, settings, polar, model="panel3d", hysteresis=True)
    with pytest.raises(TypeError, match="hysteresis"):
        solve_viscous_v1(ac, conds, settings, polar, model="llt", hysteresis="yes")


# ---------------------------------------------------------------------------
# 2D coupled solve
# ---------------------------------------------------------------------------

def test_2d_hysteresis_records_the_down_branch():
    """The 2D solve with hysteresis keeps the first pass and reports the descending pass."""
    body = airfoil("0012").repanel(n_panels=80)
    alphas = np.arange(10.0, 22.01, 2.0)
    plain = _quiet(solve_viscous_2d, body, alphas, 1e6)
    res = _quiet(solve_viscous_2d, body, alphas, 1e6, hysteresis=True)
    np.testing.assert_array_equal(res.Cl, plain.Cl)
    np.testing.assert_array_equal(res.Cd, plain.Cd)
    for entry in res.details:
        h = entry["hysteresis"]
        assert h["branch"] == "up"
        assert h["tolerance"] == TWO_SOLUTION_TOL
        assert set(h["down"]) == {"Cl", "Cd", "Cm"}
        assert h["differ"] == (h["down_converged"] and any(
            abs(v) > TWO_SOLUTION_TOL for v in h["difference"].values()))
    assert all("hysteresis" not in entry for entry in plain.details)
    # The branch difference at 20 deg is an independent measurement (this
    # worktree and the review): 7.48e-3 in Cl. It is read from the values,
    # not re-derived from the recorded entry.
    k = int(np.flatnonzero(alphas == 20.0)[0])
    h20 = res.details[k]["hysteresis"]
    assert h20["down_converged"]
    assert h20["down"]["Cl"] - res.Cl[k] == pytest.approx(7.48e-3, abs=5e-5)


def test_2d_hysteresis_down_branch_starts_from_the_top():
    """The descending pass starts from the ascending solution at the highest angle."""
    body = airfoil("0012").repanel(n_panels=80)
    alphas = np.arange(15.0, 19.01, 1.0)
    res = _quiet(solve_viscous_2d, body, alphas, 1e6, hysteresis=True)
    # At the top angle the two branches meet: the descending solve starts
    # from the ascending state of that angle, so it gives the same value.
    top = res.details[-1]["hysteresis"]
    assert top["down_converged"]
    assert top["down"]["Cl"] == pytest.approx(res.Cl[-1], abs=1e-6)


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

    def spy(up_rows, down_rows):
        calls.append(len(up_rows))
        return attach(up_rows, down_rows)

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

    def spy(up_rows, down_rows):
        calls.append(len(up_rows))
        return attach(up_rows, down_rows)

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
        cpu = _quiet(solver.solve_hysteresis, ac, cond, _SETTINGS, alphas)
        gpu.set_device("gpu")
        gpu.set_precision("float64")
        g64 = _quiet(solver.solve_hysteresis, ac, cond, _SETTINGS, alphas)
        gpu.set_precision("float32")
        g32 = _quiet(solver.solve_hysteresis, ac, cond, _SETTINGS, alphas)
    # The down branch used the GPU; the CPU path is not silently always selected.
    assert any(r.details["dispatch"]["device"] == "gpu" for r in g64.down)
    # Float64 agrees to round-off on both branches.
    for c, g in zip(cpu.up, g64.up):
        assert abs(c.totals.CL - g.totals.CL) <= 1e-12
    for c, g in zip(cpu.down, g64.down):
        assert abs(c.totals.CL - g.totals.CL) <= 1e-12
    # Float32 agrees to the stated bound of 1e-6 in CL on the down branch.
    for c, g in zip(cpu.down, g32.down):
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
    sweep = _quiet(solver.solve_hysteresis, ac, cond, _SETTINGS, alphas)
    assert len(calls) == alphas.size
    assert calls[0][1] is not None
    np.testing.assert_array_equal(calls[0][1], sweep.up[-1].details["gamma"])

    from ventorum.gpu import engine  # noqa: PLC0415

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
        gsweep = _quiet(solver.solve_hysteresis, ac, cond, _SETTINGS, alphas)
    top = gsweep.up[-1].details["gamma"]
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
        sweep = _quiet(NonlinearLLTSolver().solve_hysteresis, ac, cond, _SETTINGS, alphas)
    assert any(r.details["dispatch"]["device"] == "gpu" for r in sweep.down)
    for r in sweep.down:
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
            sweep = _quiet(solver.solve_hysteresis, ac, cond, settings, alphas)
            assert sweep.differing_deg is None
            assert len(sweep.up) == len(sweep.down) == alphas.size
            for u, d in zip(sweep.up, sweep.down[::-1]):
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
        sweep = _quiet(solver.solve_hysteresis, ac, cond, _SETTINGS, alphas)
        singles = [_quiet(solver.solve, ac, vt.FlightCondition(V_inf=30.0, h=1.5, alpha=a), _SETTINGS)
                   for a in alphas]
    cl = np.array([r.totals.CL for r in sweep.up])
    # The ascending continuation states at 15, 17 and 20 deg (measured on the
    # continuation pass of the review probe; cold single solves give 0.8978,
    # 0.6529 and 0.6191 there).
    for deg, value in ((15.0, 0.7461), (17.0, 0.8633), (20.0, 0.6856)):
        k = int(np.flatnonzero(np.isclose(np.degrees(alphas), deg))[0])
        assert cl[k] == pytest.approx(value, abs=2e-4)
        assert abs(cl[k] - singles[k].totals.CL) > 1e-3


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
    sweep = _quiet(solver.solve_hysteresis, ac, cond, _SETTINGS, alphas, asymmetric_seed=seed)
    n = alphas.size
    assert len(calls) == 2 * n
    lattice = sweep.up[0].details["lattice"]
    sign = np.where(lattice.qc_mid[:, 1] >= 0.0, 1.0, -1.0)
    for k in range(1, n):
        if sweep.up[k - 1].converged:
            expected = sweep.up[k - 1].details["gamma"] * (1.0 + seed * sign)
            np.testing.assert_allclose(calls[k][2], expected, rtol=1e-13, atol=1e-14)
    down_calls = calls[n:]
    np.testing.assert_array_equal(down_calls[0][2], sweep.up[-1].details["gamma"])
    assert not any(c[1].use_symmetry for c in calls)
    for k in range(1, n):
        if sweep.down[k - 1].converged:
            expected = sweep.down[k - 1].details["gamma"] * (1.0 + seed * sign)
            np.testing.assert_allclose(down_calls[k][2], expected, rtol=1e-13, atol=1e-14)
    # At the top the two branches meet: the down case starts from the exact top state.
    np.testing.assert_array_equal(sweep.down[0].details["gamma"], sweep.up[-1].details["gamma"])
    assert sweep.down[0].totals.CL == sweep.up[-1].totals.CL


def test_seeded_results_report_asymmetry_and_a_note():
    """Each result of a seeded pass gives an asymmetry measure and a note."""
    ac = _wing()
    cond = vt.FlightCondition(V_inf=30.0)
    alphas = np.radians(np.arange(6.0, 20.01, 1.0))
    sweep = _quiet(NonlinearLLTSolver().solve_hysteresis, ac, cond, _SETTINGS, alphas, asymmetric_seed=0.1)
    assert max(r.details["asymmetry"] for r in sweep.up) > 1e-2
    for r in [*sweep.up, *sweep.down]:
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
    from ventorum.core.trust import TWO_SOLUTION_ABSOLUTE_LIMIT, grade_two_solutions

    small = grade_two_solutions({"Cl": 0.5, "Cd": 0.02, "Cm": -0.1},
                                {"Cl": 0.505, "Cd": 0.02001, "Cm": -0.0995},
                                ("Cl", "Cd", "Cm"), TWO_SOLUTION_ABSOLUTE_LIMIT)
    assert small["rating"] == "MODERATE"
    assert small["spread"]["Cl"] == pytest.approx(0.005)
    assert small["limits"]["Cl"] == pytest.approx(0.01)
    assert small["unreliable"] is False
    large = grade_two_solutions({"Cl": 2.0, "Cd": 0.02, "Cm": -0.1},
                                {"Cl": 2.025, "Cd": 0.02, "Cm": -0.1},
                                ("Cl", "Cd", "Cm"), TWO_SOLUTION_ABSOLUTE_LIMIT)
    assert large["rating"] == "UNRELIABLE"
    assert large["limits"]["Cl"] == pytest.approx(0.02)
    assert large["unreliable"] is True


def test_lifting_line_hysteresis_applies_the_graded_trust_rule():
    """A differing lifting-line pair lowers both branches and warns in trust.warnings."""
    ac = _wing()
    cond = vt.FlightCondition(V_inf=30.0)
    alphas = np.radians(np.arange(6.0, 20.01, 1.0))
    sweep = _quiet(NonlinearLLTSolver().solve_hysteresis, ac, cond, _SETTINGS, alphas)
    k = int(np.flatnonzero(np.isclose(np.degrees(alphas), 16.0))[0])
    up, down = sweep.up[k], sweep.down[::-1][k]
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
    assert d["hysteresis"]["down"]["Cl"] == pytest.approx(two["other"]["Cl"], abs=2.0 * TWO_SOLUTION_TOL)
    reason = res.reason[k]
    assert reason.count("two converged solutions") == 1
    assert reason.count("Trust rating") == 1
    assert "hysteresis:" not in reason.lower()
