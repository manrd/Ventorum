"""Check the viscous station set at a moving stagnation point."""

import numpy as np
import pytest
import torch

from ventorum.airfoil import airfoil
from ventorum.panel2d import vii
from ventorum.panel2d import viscous as vs
from ventorum.panel2d.viscous_batch import ViscousCase, solve_viscous_batch
from ventorum.utils.parallel import blas_single_thread


def _setup(alpha):
    return vs.prepare_case(airfoil("0012", n_points=81).coords, alpha, 1e6, ncrit=9.0, xtr=(1.0, 1.0),
                           height=None, height_reference="pivot", wake_length=1.0, n_wake=30)


def _near_cutoff():
    return vs.prepare_case(airfoil("0021", n_points=121).coords, 2.0, 6e6, ncrit=9.0, xtr=(1.0, 1.0),
                           height=None, height_reference="pivot", wake_length=1.0, n_wake=30)


@pytest.mark.parametrize("side", [0, 1])
def test_restore_station_on_same_panel(side):
    """Move the zero of gamma away from a dropped node on either side of the panel."""
    setup = _setup(0.0)
    st = vii.initial_state(setup)
    d = st.drop
    assert d == 40
    st.panel = d - side
    before = [nodes[j] for nodes, j in zip(vii._sides(setup, st), st.itr)]
    ue, ds, _ = vii.host_edge(setup, st)
    gam = vii._gamma_total(setup, st)
    gam[d] = 0.5 * (-1) ** side
    assert vii._find_stagnation(gam, st.panel) == st.panel
    assert vii._update_structure(setup, st, transition=False, pre=(ue, ds, gam))
    assert st.i_s == st.panel and st.drop == -1
    assert vii._sides(setup, st)[side][0] == d
    assert st.x[d, 0] > 0.0 and st.x[d, 1] > 0.0 and st.x[d, 2] == 0.0
    assert [nodes[j] for nodes, j in zip(vii._sides(setup, st), st.itr)] == before


@pytest.mark.parametrize("side", [0, 1])
def test_station_tie_uses_local_spacing(side):
    """At a tie, omit the node on both sides of the panel, also on a nonuniform mesh."""
    s = np.array([0.0, 2.0, 3.0, 3.5])
    for offset, dropped in ((-0.5, True), (0.0, True), (0.5, True), (2.0, False)):
        ratio = vii.STAGNATION_DROP + offset * vii.STAGNATION_TIE
        w = 2.0 * ratio if side == 0 else 1.0 - 0.5 * ratio
        gamma = np.array([1.0, w, w - 1.0, -1.0])
        assert vii._drop_node(gamma, 1, s) == (1 + side if dropped else -1)


@pytest.mark.slow
def test_restart_with_transient_drop():
    """Reproduce the two roots of the 80-panel problem without a device-specific rounding path."""
    with blas_single_thread():
        setup = _setup(2.0)
        ref = vs._cold_solve(setup, 1e-10, 50)
        assert ref.converged and ref.state.drop < 0
        st = ref.state.copy()
        ue, ds, _ = vii.host_edge(setup, st)
        gam = vii._gamma_total(setup, st)
        assert st.panel == 40
        gam[40] = 1e-8
        assert vii._update_structure(setup, st, transition=False, pre=(ue, ds, gam))
        assert st.drop == 40 and st.panel == 40
        # A previously converged state on the obsolete set can have an
        # almost zero residual. A restored station needs a new residual.
        old = _solve_fixed(setup, st.copy(), 40)
        assert old.converged and old.state.drop == 40
        restarted = vs._solve_one(setup, old.state.copy(), 1e-10, 50, 1.0)
        assert restarted.converged, restarted.reason
        assert restarted.state.drop == -1
        np.testing.assert_allclose(restarted.state.x, ref.state.x, rtol=0.0, atol=1e-10)
        restored = vs._solve_one(setup, st, 1e-10, 50, 1.0)
        assert restored.converged, restored.reason
        assert restored.state.drop == -1 and restored.state.panel == 40
        np.testing.assert_allclose(restored.state.x, ref.state.x, rtol=0.0, atol=1e-10)
        np.testing.assert_allclose(restored.ue, ref.ue, rtol=0.0, atol=1e-10)


def _solve_fixed(setup, st, drop):
    vii._update_structure(setup, st, fixed_drop=drop)
    return vii._newton_iterations([setup], [st], tol=1e-10, max_iter=50, omega0=[1.0], fixed_drop=drop,
                                  xp=np, device=None, dtype=None, verbose=False, retry_window=False,
                                  stall_window=vii.STALL_WINDOW, stall_factor=vii.STALL_FACTOR,
                                  divergence_factor=vii.DIVERGENCE_FACTOR, lm_trials=vii.LM_RETRY_TRIALS)[0]


@pytest.mark.slow
def test_two_admissible_sets_have_one_choice_and_a_measured_gap():
    """The distance moves across the cutoff when the node returns. Neither history wins a tie."""
    setup = vs.prepare_case(airfoil("0021", n_points=121).coords, 2.004, 6e6, ncrit=9.0, xtr=(1.0, 1.0),
                            height=None, height_reference="pivot", wake_length=1.0, n_wake=30)
    with blas_single_thread():
        seed = vs._cold_solve(setup, 1e-10, 50)
        assert seed.converged, seed.reason
        roots = [_solve_fixed(setup, seed.state.copy(), d) for d in (-1, 61)]
        outputs = []
        for root, d in zip(roots, (-1, 61)):
            assert root.converged and root.state.drop == d
            assert not vii._update_structure(setup, root.state.copy())
            outputs.append(vii.case_outputs(setup, root.state, root.ue))
        for root in roots:
            result = vs._solve_one(setup, root.state.copy(), 1e-10, 50, 1.0)
            assert result.converged and result.state.drop == 61
            assert "both sets pass" in result.reason
            loads = vs.row_from_result(setup, result, 2.004)["load_suitability"]
            for name in ("Cl", "Cd", "Cm"):
                gap = abs(outputs[0][name] - outputs[1][name])
                assert loads["station_gap"][name] == pytest.approx(gap, rel=1e-5, abs=1e-14)
                measured = float(result.reason.split(f"|d{name}| = ")[1].split(",")[0].split(")")[0])
                assert measured == pytest.approx(gap, rel=1e-5, abs=1e-14)
            np.testing.assert_allclose(result.ue, roots[1].ue, rtol=0.0, atol=1e-10)
        # A retained set that passes its own distance test stays valid when the
        # comparison has too few iterations. The reason states the missing gap.
        unresolved = vs._solve_one(setup, roots[0].state.copy(), 1e-10, 2, 1.0)
        assert unresolved.converged and unresolved.iterations <= 2
        assert unresolved.state.drop == -1
        assert "gap unavailable" in unresolved.reason
        np.testing.assert_allclose(unresolved.ue, roots[0].ue, rtol=0.0, atol=1e-10)
        assert vs.row_from_result(setup, unresolved, 2.004)["Cd"] == pytest.approx(outputs[0]["Cd"], abs=1e-12)


@pytest.mark.slow
def test_conflicting_distance_tests_cannot_return_an_invalid_set(monkeypatch):
    """Refuse a pair if each station set calls for the opposite choice."""
    with blas_single_thread():
        setup = _setup(2.0)
        res = vs._cold_solve(setup, 1e-10, 50)
        assert res.converged
        old = _solve_fixed(setup, res.state.copy(), 40)
        assert old.converged
        # Give the first check the omitted solution. At the retained
        # solution force the distance test to ask for omission instead.
        drop = vii._drop_node
        gamma = vii._gamma_total(setup, old.state)

        def opposite(gam, panel, s):
            return drop(gam, panel, s) if np.array_equal(gam, gamma) else 40

        monkeypatch.setattr(vii, "_drop_node", opposite)
        monkeypatch.setattr(vii, "_newton_iterations", lambda *args, **kwargs: [res])
        vii._check_stations(setup, old, 50, {})
        assert not old.converged and "no fixed point" in old.reason


@pytest.mark.slow
def test_station_uncertainty_and_budget():
    """Compare two converged discretizations near the cutoff. Count all the work."""
    setup = _near_cutoff()
    with blas_single_thread():
        work = vs._AngleWork(2.0, vs.StopRules())
        # The direct march uses almost the full stage limit before the comparison.
        # Use the quasi-simultaneous start to test the complete comparison.
        start = vii.initial_state(setup, sweeps=vii.QS_SWEEPS)
        result = vs._solve_one(setup, start.copy(), 1e-10, 50, 1.0, ctl=work)
        assert result.converged, result.reason
        assert result.state.drop == 61
        assert not vii._update_structure(setup, result.state.copy())
        row = vs.row_from_result(setup, result, 2.0)
        assert "station discretization uncertainty" in row["reason"]
        assert all(f"|d{k}| =" in row["reason"] for k in ("Cl", "Cd", "Cm"))
        assert work.solves == 2
        assert 0 < work.iterations == result.iterations <= 50
        assert work.linear_solves == result.linear_solves >= work.iterations
        tight = vs._solve_one(setup, result.state.copy(), 1e-10, 1, 1.0)
        assert tight.iterations <= 1
        assert "gap unavailable" in tight.reason
        assert "|dCd|" not in tight.reason


@pytest.mark.slow
def test_start_keeps_its_station_set_and_the_next_angle_starts_from_the_first_pass():
    """Only the final check changes the set. The next angle starts from the first-pass state."""
    kw = dict(ncrit=9.0, xtr=(1.0, 1.0), height=None, height_reference="pivot", wake_length=1.0, n_wake=30)
    with blas_single_thread():
        setup = _setup(2.0)
        ref = vs._cold_solve(setup, 1e-10, 50)
        assert ref.converged and ref.state.drop == -1
        old = _solve_fixed(setup, ref.state.copy(), 40)
        assert old.converged and old.state.drop == 40
        # No station change before the first iteration of an ordinary solve.
        start = old.state.copy()
        vii.newton_solve([setup], [start], tol=1e-10, max_iter=0, omega0=[1.0])
        assert start.drop == 40
        # The final check restores the node and keeps the first pass as a start value.
        result = vs._solve_one(setup, old.state.copy(), 1e-10, 50, 1.0)
        assert result.converged and result.state.drop == -1
        assert result._seed is not None and result._seed.drop == 40
        np.testing.assert_allclose(result.ue, ref.ue, rtol=0.0, atol=1e-10)
        row, (_, state) = vs.finish_angle(airfoil("0012", n_points=81).coords, 2.0, 1e6, (setup, ref.state), 1e-10,
                                          50, kw, first=(setup, result))
    assert row["converged"]
    assert state is result._seed
    assert row["Cd"] == pytest.approx(vii.case_outputs(setup, result.state, result.ue)["Cd"], abs=1e-15)


@pytest.mark.slow
def test_singular_comparison_is_local_to_one_case(monkeypatch):
    """A failed diagnostic cannot invalidate a valid omission or affect another case."""
    a, b = _near_cutoff(), _near_cutoff()
    update = vii._update_structure

    def singular(setup, *args, **kwargs):
        if setup is a and kwargs.get("fixed_drop") == -1:
            raise np.linalg.LinAlgError("singular companion")
        return update(setup, *args, **kwargs)

    monkeypatch.setattr(vii, "_update_structure", singular)
    with blas_single_thread():
        starts = [vii.initial_state(s, sweeps=vii.QS_SWEEPS) for s in (a, b)]
        first, second = vii.newton_solve([a, b], starts, omega0=[1.0, 1.0])
    assert first.converged and second.converged
    assert "gap unavailable" in first.reason and "singular" in first.reason
    assert "|dCd|" in second.reason
    assert first.state.drop == second.state.drop == 61
    np.testing.assert_array_equal(first.ue, second.ue)


@pytest.mark.slow
def test_converged_stations_from_both_directions():
    """A cold start and warm starts from both sides must give the same stations and loads."""
    with blas_single_thread():
        target = _setup(2.0)
        cold = vs._cold_solve(target, 1e-10, 50)
        assert cold.converged, cold.reason
        reference = vii.case_outputs(target, cold.state, cold.ue)
        for alpha in (0.0, 3.0):
            other = _setup(alpha)
            start = vs._cold_solve(other, 1e-10, 50)
            assert start.converged, start.reason
            warm = vs.warm_state(target, other, start.state)
            result = vs._solve_one(target, warm, 1e-10, 50, 1.0)
            assert result.converged, result.reason
            st = result.state
            gam = vii._gamma_total(target, st)
            panel = vii._find_stagnation(gam, st.panel)
            assert st.drop == vii._drop_node(gam, panel, target.sys.s) == cold.state.drop
            assert st.i_s == cold.state.i_s
            assert not vii._update_structure(target, st.copy())
            output = vii.case_outputs(target, st, result.ue)
            for key in ("Cl", "Cd", "Cm", "xtr"):
                np.testing.assert_allclose(output[key], reference[key], rtol=0.0, atol=1e-10)


@pytest.mark.gpu
@pytest.mark.slow
def test_cuda_stations_match_cpu():
    """Check the coarse NACA 0012 case that lost a station in float32."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    shape = airfoil("0012", n_points=81)
    cpu = vs.solve_viscous(shape, 2.0, 1e6, tol=1e-10)
    assert cpu.converged and np.isfinite(cpu.theta[40])
    case = ViscousCase(shape, 2.0, 1e6, tol=1e-10)
    batch = solve_viscous_batch([case], device="cpu")[0]
    gpu = solve_viscous_batch([case], device="cuda")[0]
    case32 = ViscousCase(shape, 2.0, 1e6)
    single = solve_viscous_batch([case32], device="cuda", dtype=torch.float32)[0]
    for row in (batch, gpu, single):
        assert row.converged, row.reason
        np.testing.assert_array_equal(np.isnan(row.theta), np.isnan(cpu.theta))
    for name in ("Cl", "Cd", "Cm", "theta", "ue", "transition_positions"):
        ref = np.asarray(getattr(cpu, name))
        np.testing.assert_array_equal(getattr(batch, name), ref)
        bound = max(1e-14, 1e-12 * np.nanmax(np.abs(ref)))
        np.testing.assert_allclose(getattr(gpu, name), ref, rtol=0.0, atol=bound)
    assert abs(single.Cl - cpu.Cl) < 1e-4
    assert abs(single.Cd / cpu.Cd - 1.0) < 1e-3
    assert abs(single.Cm - cpu.Cm) < 1e-4
    sweep = solve_viscous_batch([ViscousCase(shape, a, 1e6) for a in (0.0, 2.0)], device="cuda", dtype=torch.float32)
    assert np.all(sweep.converged), sweep.reason
    np.testing.assert_array_equal(np.isnan(sweep[1].theta), np.isnan(cpu.theta))
    assert abs(sweep[1].Cl - cpu.Cl) < 1e-4
    assert abs(sweep[1].Cd / cpu.Cd - 1.0) < 1e-3
    assert abs(sweep[1].Cm - cpu.Cm) < 1e-4
