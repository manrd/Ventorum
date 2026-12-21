# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests of the batched viscous solver (numpy and torch, CPU and CUDA).

The batch runs the same algorithm and the same residual and Jacobian code
as the sequential solver. These tests use the tolerance 1e-10 on the
residual so that both solvers stop at the same discrete solution to
round-off level.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

from ventorum.airfoil import airfoil
from ventorum.panel2d.viscous import solve_viscous
from ventorum.panel2d.viscous_batch import ViscousCase, solve_viscous_batch

TOL = 1e-10


def test_float32_singular_trial_does_not_stop_the_batch(monkeypatch):
    """A rounded shape factor of one must fail only the trial that uses it."""
    from ventorum.panel2d import vii

    evaluate = vii._evaluate_device
    injected = False

    def singular_trial(be, lists, xd, ue, re_b, need_jac):
        nonlocal injected
        if not need_jac and not injected:
            # Force the float32 rounding case on all BLAS builds.
            injected = True
            xd = xd.clone()
            xd[0, :, 1] = xd[0, :, 0]
            result = evaluate(be, lists, xd, ue, re_b, need_jac)
            assert not torch.isfinite(result[0][0]).all()
            return result
        return evaluate(be, lists, xd, ue, re_b, need_jac)

    monkeypatch.setattr(vii, "_evaluate_device", singular_trial)
    coords = airfoil("4412").repanel(n_panels=80).coords
    cases = [ViscousCase(coords, 0.0, 1e6, tol=TOL, work_budget=5),
             ViscousCase(coords, 2.0, 1e6, tol=1e-4)]
    with pytest.warns(UserWarning, match="did not converge"):
        result = solve_viscous_batch(cases, device="cpu", dtype=torch.float32)
    assert injected
    assert result.converged.tolist() == [False, True]
    assert np.isfinite(result.residual[0]) and result.residual[0] > TOL
    assert np.isnan(result.Cl[0]) and np.isfinite(result.Cl[1])


def _cases():
    """Return the batch cases and the sequential sweeps they correspond to."""
    sweeps = []
    for code in ("0012", "2412"):
        coords = airfoil(code).repanel(n_panels=120).coords
        for re in (5e5, 2e6):
            sweeps.append((coords, re, None, [-2.0, 0.0, 2.0, 4.0]))
    coords = airfoil("0012").repanel(n_panels=120).coords
    sweeps.append((coords, 1e6, 0.5, [0.0, 2.0]))
    cases = [ViscousCase(coordinates=c, alpha=a, Re=re, height=h, tol=TOL)
             for c, re, h, alphas in sweeps for a in alphas]
    return cases, sweeps


@pytest.mark.parametrize("batch", [False, True])
def test_long_wake_warning_uses_the_section_chord(batch):
    coords = airfoil("0012", n_points=81).coords
    settings = dict(chord_ref=2.0, wake_length=1.0, max_iter=1, work_budget=1)
    with pytest.warns(UserWarning) as notes:
        if batch:
            result = solve_viscous_batch([ViscousCase(coords, 0.0, 1e6, **settings)], device="cpu")[0]
        else:
            result = solve_viscous(coords, 0.0, 1e6, **settings)
    assert any("wake length 2 chords" in str(w.message) for w in notes)
    assert "wake length 2 chords" in result.reason


def test_stored_coefficient_chord_does_not_set_the_wake_limit():
    from ventorum.airfoil.geometry import AirfoilShape, SectionReference
    from ventorum.panel2d.viscous import solve_viscous_flapped

    shape = AirfoilShape(coords=airfoil("0012", n_points=81).coords,
                         reference=SectionReference((0, 0), (1, 0), chord_ref=2.0))
    with pytest.warns(UserWarning) as notes:
        result = solve_viscous_flapped(shape, 0.0, 1e6, x_hinge=0.75, deflection_deg=0.0, max_iter=1, work_budget=1)
    assert any("wake length 2 chords" in str(w.message) for w in notes)
    assert "wake length 2 chords" in result.reason


def _sequential(sweeps):
    """Return the sequential results per case, in the case order of :func:`_cases`."""
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for c, re, h, alphas in sweeps:
            r = solve_viscous(c, alphas, re, height=h, tol=TOL)
            for i in range(len(alphas)):
                out.append({"Cl": r.Cl[i], "Cd": r.Cd[i], "Cm": r.Cm[i], "xtr": r.transition_positions[i],
                            "converged": r.converged[i]})
    return out


@pytest.mark.slow
def test_batch_cpu_float64_equals_sequential():
    """The float64 CPU batch uses numpy on the fast path and agrees with each sequential case to 1e-8."""
    cases, sweeps = _cases()
    seq = _sequential(sweeps)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bat = solve_viscous_batch(cases, device="cpu", dtype=torch.float64)
    assert len(bat) == len(cases)
    for s, b in zip(seq, bat):
        assert b.converged == s["converged"]
        assert abs(b.Cl - s["Cl"]) < 1e-8
        assert abs(b.Cd - s["Cd"]) < 1e-8
        assert abs(b.Cm - s["Cm"]) < 1e-8
        assert np.allclose(b.transition_positions, s["xtr"], atol=1e-8, rtol=0.0)
    assert np.all(bat.converged)


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_batch_mixed_trailing_edges(device):
    """Keep the source matrices of sharp and blunt sections separate on a warm start."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    shapes = [airfoil("2412", closed_te=closed) for closed in (False, True)]
    angles = [0.0, 2.0]
    cases = [ViscousCase(shape, a, 1e6, tol=TOL) for a in angles for shape in shapes]
    batch = solve_viscous_batch(cases, device=device, dtype=torch.float64)
    assert np.all(batch.converged), batch.reason
    for i, shape in enumerate(shapes):
        sweep = solve_viscous(shape, angles, 1e6, tol=TOL)
        assert np.all(sweep.converged), sweep.reason
        for j, a in enumerate(angles):
            row = batch[j * len(shapes) + i]
            assert row.alpha == a
            np.testing.assert_array_equal(row.coordinates, shape.coords)
            for name in ("Cl", "Cd", "Cm", "transition_positions", "Cp", "ue"):
                np.testing.assert_allclose(getattr(row, name), getattr(sweep, name)[j], rtol=0.0, atol=1e-8)
            np.testing.assert_allclose(row.wake["ue"], sweep.wake[j]["ue"], rtol=0.0, atol=1e-8)


@pytest.mark.slow
def test_batch_reports_failures():
    """A case that cannot converge is reported per case (converged False, reason, residual)."""
    coords = airfoil("0012").repanel(n_panels=80).coords
    cases = [ViscousCase(coordinates=coords, alpha=2.0, Re=1e6, max_iter=2)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = solve_viscous_batch(cases, device="cpu", dtype=torch.float64)
    assert not r.converged[0]
    assert "no convergence" in r.reason[0]
    assert r.residual[0] > 1e-6
    # The loads and distributions of a failed case are NaN (not the last iterate).
    assert np.isnan(r.Cl[0]) and np.isnan(r.Cd[0]) and np.isnan(r.Cm[0])
    assert np.isnan(r.Cd_friction[0]) and np.isnan(r.Cd_pressure[0])
    assert np.all(np.isnan(r[0].Cp)) and np.all(np.isnan(r[0].theta))
    with pytest.raises(ValueError):
        solve_viscous_batch(cases, backend="numpy")


@pytest.mark.slow
def test_batch_warns_per_failed_angle_as_the_sequential_solver():
    """A failed angle gives the same warning in the batch as in the sequential solver.

    Regression: the batch gave NaN rows with converged False and no warning.
    """
    coords = airfoil("0012").repanel(n_panels=80).coords
    cases = [ViscousCase(coordinates=coords, alpha=2.0, Re=1e6, max_iter=2, work_budget=4)]
    with pytest.warns(UserWarning, match=r"^solve_viscous_batch: alpha = 2 deg did not converge: ") as batch:
        r = solve_viscous_batch(cases, device="cpu", dtype=torch.float64)
    with pytest.warns(UserWarning, match=r"^solve_viscous: alpha = 2 deg did not converge: ") as seq:
        s = solve_viscous(coords, 2.0, 1e6, max_iter=2, work_budget=4)
    assert not r.converged[0] and not s.converged
    texts_b = [str(w.message) for w in batch if "did not converge" in str(w.message)]
    texts_s = [str(w.message) for w in seq if "did not converge" in str(w.message)]
    assert len(texts_b) == len(texts_s) == 1
    assert texts_b[0].removeprefix("solve_viscous_batch") == texts_s[0].removeprefix("solve_viscous")


@pytest.mark.slow
def test_batch_same_cases_do_not_share_arrays():
    """Two equal cases give results with their own arrays.

    Regression: the two results shared one row, so an in-place change of
    one result changed the other.
    """
    coords = airfoil("0012").repanel(n_panels=80).coords
    cases = [ViscousCase(coordinates=coords, alpha=2.0, Re=1e6, max_iter=2) for _ in range(2)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = solve_viscous_batch(cases, device="cpu", dtype=torch.float64)
    a, b = r[0], r[1]
    for name in ("Cp", "H", "theta", "Cf", "delta_star", "ue", "coordinates"):
        assert getattr(a, name) is not getattr(b, name), name
        assert np.array_equal(getattr(a, name), getattr(b, name), equal_nan=True), name
    for key in a.wake:
        assert a.wake[key] is not b.wake[key], key
    a.Cp[0] = 123.0
    assert b.Cp[0] != 123.0


@pytest.mark.slow
def test_batch_low_ground_height_does_not_raise():
    """A pivot height below the reach of the 4 deg zero-lift probe gives batch rows, not a geometry error."""
    coords = airfoil("0006", n_points=81)
    cases = [ViscousCase(coordinates=coords, alpha=a, Re=1e6, height=0.04) for a in (0.0, 4.0)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = solve_viscous_batch(cases, device="cpu", dtype=torch.float64)
        seq = solve_viscous(coords, [0.0, 4.0], 1e6, height=0.04)
    assert r.converged[0], r.reason[0]
    assert r.Cl[0] == pytest.approx(seq.Cl[0], rel=1e-8)
    assert not r.converged[1] and np.isnan(r.Cl[1])
    assert "touches the ground at alpha = 4 deg" in r.reason[1]


@pytest.mark.slow
def test_batch_work_counters_and_budget():
    """The batch reports the work per case (batched first attempt included) and applies the work budget."""
    coords = airfoil("0012").repanel(n_panels=80).coords
    cases = [ViscousCase(coordinates=coords, alpha=a, Re=1e6) for a in (0.0, 1.0)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = solve_viscous_batch(cases, device="cpu", dtype=torch.float64)
        seq = solve_viscous(coords, [0.0, 1.0], 1e6)
        cut = solve_viscous_batch([ViscousCase(coordinates=coords, alpha=1.0, Re=1e6, work_budget=3)],
                                  device="cpu", dtype=torch.float64)
    assert np.all(r.converged)
    assert np.array_equal(r.newton_iterations, seq.newton_iterations)
    assert np.all(r.linear_solves >= r.newton_iterations)
    assert not cut.converged[0] and "work budget" in cut.reason[0]
    assert cut.newton_iterations[0] <= 3
    with pytest.raises(ValueError):
        solve_viscous_batch([ViscousCase(coordinates=coords, alpha=1.0, Re=1e6, stall_factor=2.0)])


@pytest.mark.gpu
@pytest.mark.slow
def test_batch_cuda():
    """CUDA float64 equals the sequential solver to 1e-8; float32 stays within a measured floor."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    cases, sweeps = _cases()
    seq = _sequential(sweeps)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b64 = solve_viscous_batch(cases, device="cuda", dtype=torch.float64)
    for s, b in zip(seq, b64):
        assert abs(b.Cl - s["Cl"]) < 1e-8
        assert abs(b.Cd - s["Cd"]) < 1e-8
    cases32 = [ViscousCase(coordinates=c.coordinates, alpha=c.alpha, Re=c.Re, height=c.height, tol=1e-6)
               for c in cases]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b32 = solve_viscous_batch(cases32, device="cuda", dtype=torch.float32)
    ok = b32.converged
    d_cl = np.abs(b32.Cl[ok] - np.array([s["Cl"] for s in seq])[ok])
    d_cd = np.abs(b32.Cd[ok] / np.array([s["Cd"] for s in seq])[ok] - 1.0)
    print(f"\n[batch] float32 CUDA: {int(ok.sum())} of {len(ok)} converged; largest |dCl| {d_cl.max():.2e}, "
          f"largest relative dCd {d_cd.max():.2e}; residuals of the others {b32.residual[~ok]}")
    assert ok.sum() >= 0.8 * len(ok)
    assert d_cl.max() < 1e-4
    assert d_cd.max() < 1e-3


@pytest.mark.gpu
@pytest.mark.slow
def test_cuda_float32_batch_converges_after_one_ulp_input_changes():
    """The marginal CUDA float32 case still converges when one input moves by one ULP.

    NACA 0012, forced transition at 0.1, 5 deg, Re 1e6 sits at the float32
    round-off floor: its largest residual is about 1e-6 and it converges near
    the iteration limit. A change of the host arithmetic at round-off can
    decide whether it reaches the tolerance. This test pins that one ULP of
    the angle or of the Reynolds number still converges on this host.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    shape = airfoil("0012", n_points=161)
    for name, value in (("alpha", float(np.nextafter(5.0, 6.0))), ("Re", float(np.nextafter(1e6, 2e6)))):
        settings = dict(coordinates=shape, alpha=5.0, Re=1e6, xtr=(0.1, 0.1))
        settings[name] = value
        case = ViscousCase(**settings)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = solve_viscous_batch([case], device="cuda", dtype=torch.float32)[0]
        assert r.converged, (name, r.residual, r.reason)


@pytest.mark.slow
def test_batch_reference_chord_is_checked():
    """ViscousCase takes the reference chord of solve_viscous; a value that is not positive raises ValueError."""
    coords = airfoil("0012").repanel(n_panels=80).coords
    with pytest.raises(ValueError, match="chord_ref"):
        solve_viscous_batch([ViscousCase(coordinates=coords, alpha=0.0, Re=1e6, chord_ref=-1.0)])
    case = ViscousCase(coordinates=coords, alpha=2.0, Re=1e6, max_iter=1, chord_ref=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = solve_viscous_batch([case], device="cpu", dtype=torch.float64)
    assert not r.converged[0] and np.isnan(r.Cl[0])


@pytest.mark.slow
def test_batch_takes_shapes_and_reference_values():
    """ViscousCase takes a flapped shape (undeflected reference) and explicit chord_ref and moment_ref.

    The shape cases, the point-array cases with the undeflected chord and quarter-chord point given, and
    the shape cases with another moment point form separate sequences; each equals the sequential solver
    to 1e-8 (float64 on the CPU, numpy arrays on the fast path).
    """
    flapped = airfoil("0012", n_points=121).with_flap(x_hinge=0.75, deflection=3.0)
    alphas = [0.0, 2.0]
    cases = [ViscousCase(coordinates=flapped, alpha=a, Re=1e6, tol=TOL) for a in alphas]
    ref = flapped.reference_geometry()
    cases += [ViscousCase(coordinates=flapped.coords, alpha=a, Re=1e6, tol=TOL, chord_ref=ref.chord_ref,
                          moment_ref=ref.quarter_chord) for a in alphas]
    cases += [ViscousCase(coordinates=flapped, alpha=a, Re=1e6, tol=TOL, moment_ref=(0.5, 0.1)) for a in alphas]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bat = solve_viscous_batch(cases, device="cpu", dtype=torch.float64)
        seq = solve_viscous(flapped, alphas, 1e6, tol=TOL)
        moved = solve_viscous(flapped, alphas, 1e6, tol=TOL, moment_ref=(0.5, 0.1))
    assert np.all(bat.converged) and np.all(seq.converged)
    for k, ref in ((0, seq), (2, seq), (4, moved)):
        for i in range(2):
            b = bat[k + i]
            assert abs(b.Cl - ref.Cl[i]) < 1e-8 and abs(b.Cd - ref.Cd[i]) < 1e-8
            assert abs(b.Cm - ref.Cm[i]) < 1e-8
    assert np.max(np.abs(moved.Cm - seq.Cm)) > 1e-3


def test_batch_moment_point_is_checked():
    """A ViscousCase moment point that is not two finite numbers raises ValueError."""
    coords = airfoil("0012").repanel(n_panels=80).coords
    with pytest.raises(ValueError, match="moment_ref"):
        solve_viscous_batch([ViscousCase(coordinates=coords, alpha=0.0, Re=1e6, moment_ref=(0.25,))])


@pytest.mark.slow
def test_batch_takes_the_height_reference(monkeypatch):
    """ViscousCase.height_reference (default "pivot") reaches the coupling system; a bad value raises."""
    from ventorum.panel2d import coupling as cp

    seen = []
    build = cp.build_coupling_system

    def spy(*args, **kwargs):
        seen.append(kwargs.get("height_reference"))
        return build(*args, **kwargs)

    monkeypatch.setattr(cp, "build_coupling_system", spy)
    coords = airfoil("0012").repanel(n_panels=80).coords
    assert ViscousCase(coordinates=coords, alpha=0.0, Re=1e6).height_reference == "pivot"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solve_viscous_batch([ViscousCase(coordinates=coords, alpha=2.0, Re=1e6, height=0.2, max_iter=1,
                                         height_reference="trailing_edge", work_budget=1)],
                            device="cpu", dtype=torch.float64)
    assert seen and set(seen) == {"trailing_edge"}
    with pytest.raises(ValueError, match="height_reference"):
        solve_viscous_batch([ViscousCase(coordinates=coords, alpha=0.0, Re=1e6, height_reference="nose")])


def test_float32_tolerance_gets_the_measured_floor():
    """A float32 tolerance below the measured residual floor is raised to it; float64 keeps its value."""
    from ventorum.panel2d import vii

    floor = vii.FLOAT32_TOL_FLOOR
    assert floor > 1e-6
    assert vii._tol_with_floor(1e-9, torch.float32) == (floor, True)
    assert vii._tol_with_floor(1e-9, np.float32) == (floor, True)
    assert vii._tol_with_floor(1e-6, torch.float32) == (max(1e-6, floor), 1e-6 < floor)
    assert vii._tol_with_floor(1e-3, torch.float32) == (1e-3, False)
    assert vii._tol_with_floor(1e-9, torch.float64) == (1e-9, False)
    assert vii._tol_with_floor(1e-9, None) == (1e-9, False)


@pytest.mark.slow
def test_float32_batch_reports_the_tolerance_floor():
    """A float32 batch with a tolerance below the floor converges at the floor and says so."""
    from ventorum.panel2d import vii

    coords = airfoil("0012").repanel(n_panels=80).coords
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = solve_viscous_batch([ViscousCase(coordinates=coords, alpha=2.0, Re=1e6, tol=1e-9)],
                                device="cpu", dtype=torch.float32)[0]
    assert r.converged, r.reason
    assert "Float32 tolerance floor" in r.reason and f"{vii.FLOAT32_TOL_FLOOR:g}" in r.reason


@pytest.mark.slow
def test_float64_batch_is_bit_identical_when_the_float32_floor_changes(monkeypatch):
    """The float32 floor is not read by a float64 solve: results stay bit for bit under a changed floor."""
    from ventorum.panel2d import vii

    coords = airfoil("0012").repanel(n_panels=80).coords
    cases = [ViscousCase(coordinates=coords, alpha=a, Re=1e6) for a in (0.0, 2.0)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        one = solve_viscous_batch(cases, device="cpu", dtype=torch.float64)
        monkeypatch.setattr(vii, "FLOAT32_TOL_FLOOR", 1e3)
        two = solve_viscous_batch(cases, device="cpu", dtype=torch.float64)
    for a, b in zip(one, two):
        assert (a.Cl, a.Cd, a.Cm, a.residual, a.iterations, a.reason) == \
               (b.Cl, b.Cd, b.Cm, b.residual, b.iterations, b.reason)
        np.testing.assert_array_equal(a.transition_positions, b.transition_positions)


@pytest.mark.slow
def test_float32_batch_above_the_floor_is_bit_identical(monkeypatch):
    """A float32 tolerance above the floor keeps the bits of the same solve without a floor."""
    from ventorum.panel2d import vii

    coords = airfoil("0012").repanel(n_panels=80).coords
    cases = [ViscousCase(coordinates=coords, alpha=2.0, Re=1e6, tol=1e-3)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        one = solve_viscous_batch(cases, device="cpu", dtype=torch.float32)
        monkeypatch.setattr(vii, "FLOAT32_TOL_FLOOR", 0.0)
        two = solve_viscous_batch(cases, device="cpu", dtype=torch.float32)
    for a, b in zip(one, two):
        assert (a.Cl, a.Cd, a.Cm, a.residual, a.iterations, a.reason) == \
               (b.Cl, b.Cd, b.Cm, b.residual, b.iterations, b.reason)
        assert "Float32 tolerance floor" not in a.reason
        np.testing.assert_array_equal(a.transition_positions, b.transition_positions)


def _numpy_backend_setup():
    """Return a small 2D coupled setup for a direct numpy Newton solve."""
    from ventorum.panel2d import coupling, vii

    coords = airfoil("0012").repanel(n_panels=80).coords
    return vii, vii.CaseSetup(coupling.build_coupling_system(coords, 2.0), 1e6, 9.0, (1.0, 1.0))


@pytest.mark.slow
def test_numpy_backend_float32_gets_the_tolerance_floor():
    """The floor follows the dtype on the numpy backend: a numpy float32 caller gets the floor and the note."""
    vii, setup = _numpy_backend_setup()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = vii.newton_solve([setup], [vii.initial_state(setup)], tol=1e-6, xp=np, dtype=np.float32)[0]
    assert res.converged, res.reason
    assert "Float32 tolerance floor" in res.reason


@pytest.mark.slow
def test_numpy_backend_float64_does_not_get_the_float32_floor(monkeypatch):
    """The numpy float64 backend keeps the requested tolerance: no floor note and the bits stay under a changed floor."""
    vii, setup = _numpy_backend_setup()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        one = vii.newton_solve([setup], [vii.initial_state(setup)], tol=1e-6, xp=np, dtype=np.float64)[0]
        monkeypatch.setattr(vii, "FLOAT32_TOL_FLOOR", 1e3)
        two = vii.newton_solve([setup], [vii.initial_state(setup)], tol=1e-6, xp=np, dtype=np.float64)[0]
    assert one.converged and two.converged, (one.reason, two.reason)
    assert "Float32 tolerance floor" not in one.reason and "Float32 tolerance floor" not in two.reason
    assert (one.residual, one.iterations, one.linear_solves, one.reason, one.status) == \
           (two.residual, two.iterations, two.linear_solves, two.reason, two.status)
    out1 = vii.case_outputs(setup, one.state, one.ue)
    out2 = vii.case_outputs(setup, two.state, two.ue)
    assert (out1["Cl"], out1["Cd"], out1["Cm"]) == (out2["Cl"], out2["Cd"], out2["Cm"])
    np.testing.assert_array_equal(one.ue, two.ue)
    np.testing.assert_array_equal(one.state.x, two.state.x)
    assert (one.state.i_s, one.state.drop, tuple(one.state.itr), one.state.panel) == \
           (two.state.i_s, two.state.drop, tuple(two.state.itr), two.state.panel)
