"""Check the unsteady pressure condition and the wake it sheds."""

import numpy as np
import pytest
from test_panel3d_unsteady import _coeffs, _roundoff, _wing
from test_panel3d_unsteady_api import _BODY
from test_panel3d_unsteady_controls import _flapped
from test_panel3d_unsteady_ground import _ground

import ventorum as vt
from ventorum.panel3d import kutta
from ventorum.panel3d.post import compute_surface_velocity_and_cp, surface_gradient
from ventorum.panel3d.solver import PanelSolver
from ventorum.panel3d.unsteady import _PanelStepper


def _settings(backend="numpy"):
    return vt.SolverSettings(solver_type="panel3d", panel_backend=backend, panel_kutta="pressure",
                             wake_alignment="body", n_chord=8)


def _jump(cp, wake):
    return np.max(abs(cp[wake.wake_up] - cp[wake.wake_lo]))


@pytest.mark.parametrize("order", [1, 2])
def test_unsteady_pressure_jacobian(monkeypatch, order):
    """Difference the full Bernoulli jump with fixed history and a sliding grid."""
    ac = _wing(section="0018")
    cond = vt.FlightCondition(V_inf=20, alpha=0.05)
    core = _PanelStepper.from_aircraft(ac, cond, _settings(), backend="numpy")
    solver = core.solver
    solver.solve(cond)
    cfg = next(iter(solver._configs.values()))
    _, z, up, lo, _ = cfg.pressure_wake["sym"]
    mu = cfg.unit_mu @ solver._condition_coeffs(cond)
    onset = solver._condition_velocity(cond, solver.centroids)
    grad = surface_gradient(solver._grad_op, mu)
    g_z = surface_gradient(solver._grad_op, z)
    ids = np.r_[up, lo]
    rng = np.random.default_rng(144)
    slide = rng.normal(scale=0.03, size=onset.shape)
    slide -= solver.normals * np.sum(slide * solver.normals, axis=1, keepdims=True)
    prev = mu + rng.normal(scale=0.02, size=mu.shape)
    older = mu + rng.normal(scale=0.03, size=mu.shape)

    def rate(value):
        if order == 1:
            return (value - prev) / core.dt
        return (3 * value - 4 * prev + older) / (2 * core.dt)

    captured = []
    outflow = kutta._EdgeGradient.outflow_step

    def record(edge, velocity, dv, speed, residual, jac):
        captured.append((edge, residual, jac))
        return outflow(edge, velocity, dv, speed, residual, jac)

    monkeypatch.setattr(kutta._EdgeGradient, "outflow_step", record)
    kutta._unsteady_pressure(
        solver, mu[ids], z[ids], grad[ids], g_z[ids], onset[ids], cond.V_inf,
        rate(mu)[ids], (1 if order == 1 else 1.5) / core.dt, slide[ids],
    )
    edge, residual, jac = captured[0]
    # At Morino, hold the velocity along the edge fixed. The largest
    # pressure occurs where the transverse speed equals the grid slip.
    v, _ = compute_surface_velocity_and_cp(onset, solver.normals, grad, cond.V_inf, True)
    unit = edge.transverse / np.linalg.norm(edge.transverse, axis=2, keepdims=True)
    change = np.sum((slide[ids] - v[ids])[edge.pair] * unit, axis=2, keepdims=True) * unit
    best = v[ids][edge.pair] + change
    limit = -np.sum(best**2, axis=2) + 2 * (
        rate(mu)[ids][edge.pair] - np.sum(slide[ids][edge.pair] * (grad[ids][edge.pair] - change), axis=2)
    )
    np.testing.assert_array_equal(edge.target, np.where(limit[:, 0] >= limit[:, 1], edge.pair[:, 0], edge.pair[:, 1]))

    def jump(delta):
        value = mu + z @ delta
        gradient = surface_gradient(solver._grad_op, value)[ids]
        edge.apply(gradient, delta)
        _, cp = compute_surface_velocity_and_cp(onset[ids], solver.normals[ids], gradient, cond.V_inf, True)
        cp += 2 * (rate(value)[ids] - (slide[ids] * gradient).sum(axis=1)) / cond.V_inf**2
        return np.subtract(*np.split(cp, 2))

    _roundoff(residual, jump(np.zeros(len(up))), scale_floor=1)
    h = 0.01  # m^2/s
    fd = np.column_stack([(jump(d) - jump(-d)) / (2 * h) for d in h * np.eye(len(up))])
    assert np.max(abs(fd - jac)) < 1e-7


@pytest.mark.parametrize("half, h", [(False, None), (True, 0.5)])
def test_pressure_steady_limit(half, h):
    """Compare the complete fields and the corrected wake at a held pose."""
    ac = _wing(section="0012")
    cond = vt.FlightCondition(V_inf=20, alpha=0.06, h=h)
    core = _PanelStepper.from_aircraft(
        ac, cond, _settings(), backend="numpy", longitudinal=half, initial_wake="steady",
        ground=None if h is None else _ground(ac, cond),
    )
    solver = core.solver
    assert solver.kutta == "pressure"
    ref = PanelSolver(solver.mesh, S_ref=ac.S_ref, b_ref=ac.b_ref, c_ref=ac.c_ref, ref_point=ac.ref_point,
                      kutta="pressure", backend="numpy").solve(cond)
    for _ in range(4):
        loads = core.advance()
        for key in ("mu", "sigma", "velocity", "cp", "mu_w"):
            _roundoff(getattr(loads, key), getattr(ref, key))
        _roundoff(_coeffs(loads), [ref.CL, ref.CD_pressure, ref.CY, ref.Cl, ref.Cm, ref.Cn])
        assert loads.kutta_converged and loads.kutta_residual < 1e-6
        assert np.all(loads.mu_dot == 0)
    assert solver.factorization_count == 1
    # A march cannot alter the steady operator, fit or pressure solution.
    before = solver.solve(cond)
    core.advance(pitch=0.01)
    after = solver.solve(cond)
    for key in ("mu", "sigma", "velocity", "cp", "mu_w", "CL", "Cm", "CD_pressure", "kutta_residual"):
        np.testing.assert_array_equal(getattr(before, key), getattr(after, key))


@pytest.mark.parametrize("section", ["0012", "0018"])
@pytest.mark.parametrize("axis, start", [("pitch", "steady"), ("z", "impulsive")])
@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_pressure_at_every_sample(section, axis, start, backend):
    """Check the returned pressures, derivative, shed strengths and one body LU."""
    ac = _wing(section=section, n_span=4)
    cond = vt.FlightCondition(V_inf=20, alpha=0.04)
    core = _PanelStepper.from_aircraft(ac, cond, _settings(backend), backend=backend,
                                      longitudinal=backend == "numba", initial_wake=start)
    wake = core.solver.wake
    history = []
    previous = None
    for i in range(17):
        phase = i * np.pi / 8
        pose = {axis: 0.005 * (1 - np.cos(phase)), axis + "_dot": 0.005 * np.pi / (8 * core.dt) * np.sin(phase)}
        sample = core.advance(**pose)
        assert sample.kutta_converged and sample.kutta_iters <= 20
        assert sample.kutta_residual == pytest.approx(_jump(sample.cp, wake), abs=1e-12)
        assert _jump(sample.cp, wake) < 1e-6
        history.append(sample.mu)
        if i >= 2:
            _roundoff(sample.mu_dot, (3 * sample.mu - 4 * history[-2] + history[-3]) / (2 * core.dt), scale_floor=1)
        if core.n_rows and i:
            _roundoff(core._strengths[-1], previous)
        previous = sample.mu_w
    assert core.solver.factorization_count == 1
    assert np.max(abs(previous - (sample.mu[wake.wake_up] - sample.mu[wake.wake_lo]))) > 1e-8


def test_pressure_restores_corrected_sheet_and_history():
    """Discard a changed flap, its wake and its previous pressure correction."""
    ac = _flapped(section="0018", n_span=4, part=True)
    cond = vt.FlightCondition(V_inf=20, alpha=0.04, h=0.5)
    core = _PanelStepper.from_aircraft(ac, cond, _settings(), backend="numpy", initial_wake="steady",
                                      moving_controls=["flap"], ground=_ground(ac, cond))
    core.advance(pitch=0.01)
    wake = core.wake_strengths()
    saved = core.save_state()
    pose = dict(controls={"flap": 0.015}, controls_dot={"flap": 0.2}, z=0.001)
    expected = core.advance(**pose)
    core.restore_state(saved)
    core.advance(controls={"flap": -0.04})
    core.restore_state(saved)
    np.testing.assert_array_equal(core.wake_strengths(), wake)
    actual = core.advance(**pose)
    _roundoff(actual.cp, expected.cp)
    _roundoff(actual.mu_w, expected.mu_w)
    _roundoff(core.wake_strengths()[1:], wake)
    assert _jump(actual.cp, core.solver.wake) < 1e-6


def test_public_pressure_and_nonconvergence(monkeypatch):
    ac = _wing(section="0012", n_span=4)
    cond = vt.FlightCondition(V_inf=20, alpha=0.05)
    args = ac, cond, _settings()
    kwargs = dict(n_steps=3, initial_wake="steady", store="strengths", motion={"pitch": lambda t: t})
    prescribed = vt.time_response(*args, **kwargs)
    frozen = vt.free_flight(*args, dofs=(), **_BODY, **kwargs)
    for key in ("CL", "Cm", "cp", "mu_body", "mu_wake"):
        _roundoff(getattr(frozen, key), getattr(prescribed, key))
    for run, extra in [(vt.time_response_batch, {}), (vt.free_flight_batch, _BODY)]:
        case = dict(motion=kwargs["motion"], initial_wake="steady")
        if extra:
            case["dofs"] = ()
        batch = run(*args, cases=[case], n_steps=3, n_jobs=1, **extra)
        _roundoff(batch[0].CL, prescribed.CL)
    indicial = vt.indicial_response(*args, kind="alpha", s_end=0.5)
    for result in (prescribed, frozen, indicial):
        assert any("Pressure Kutta" in note and "iterations" in note for note in result.notes)
        assert not any("did not converge" in note for note in result.trust_notes)
    monkeypatch.setattr(kutta, "MAX_ITERATIONS", 0)
    failed = vt.time_response(*args, **kwargs)
    for notes in (failed.trust_notes, failed.trust.warnings):
        assert any("Pressure Kutta" in note and "did not converge" in note for note in notes)
    assert any(f"of {len(failed.time)} samples (first sample 0)" in note for note in failed.trust_notes)
    assert not any("did not converge" in note for note in failed.base.totals.trust.warnings)
    # A failed step gets the same penalty as a steady solve that did not converge.
    _assert_nonconvergence_penalty(failed.trust, prescribed.trust)
    failed_indicial = vt.indicial_response(*args, kind="alpha", s_end=0.5)
    assert any("did not converge" in note and "mean history" in note for note in failed_indicial.trust_notes)
    _assert_nonconvergence_penalty(failed_indicial.trust, indicial.trust)


def _assert_nonconvergence_penalty(failed, converged):
    from ventorum.core.trust import NONCONVERGENCE_PENALTY, NONCONVERGENCE_WARNING

    assert failed.score < converged.score
    assert NONCONVERGENCE_WARNING in failed.warnings and NONCONVERGENCE_WARNING not in converged.warnings
    assert failed.warnings.count(NONCONVERGENCE_WARNING) == 1
    expected = converged.factors.get("numerical", 0.0) + NONCONVERGENCE_PENALTY
    assert failed.factors["numerical"] == pytest.approx(expected)


def test_disturbed_start_reports_failed_initial_sheet(monkeypatch):
    """A successful disturbed step must not mask a failed trim sheet."""
    from ventorum.panel3d import unsteady

    original = unsteady._unsteady_pressure
    calls = []

    def fail_first(*args):
        with monkeypatch.context() as patch:
            if not calls:
                patch.setattr(kutta, "MAX_ITERATIONS", 0)
            result, gradient = original(*args)
            calls.append(result.converged)
            return result, gradient

    monkeypatch.setattr(unsteady, "_unsteady_pressure", fail_first)
    r = vt.time_response(_wing(section="0012", n_span=4), vt.FlightCondition(V_inf=20, alpha=0.05),
                         _settings(), n_steps=2, initial_wake="steady", motion={"pitch": lambda t: t})
    assert calls == [False, True, True, True]
    assert any("initial sheet" in note and "did not converge" in note for note in r.trust_notes)
