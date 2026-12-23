"""Check the CUDA source-doublet march against the CPU march."""

import numpy as np
import pytest
from test_agent_panel3d_unsteady import BODY, FC, SETTINGS, TOOLS, WING, _mcp
from test_panel3d_unsteady import _march, _roundoff, _wing
from test_panel3d_unsteady_api import _BODY, _COEFFS
from test_panel3d_unsteady_controls import _flapped

import ventorum as vt
from ventorum import gpu
from ventorum.panel3d import gpu as panel_gpu
from ventorum.unsteady.gusts import one_minus_cosine

pytestmark = pytest.mark.gpu


@pytest.fixture
def cuda(monkeypatch):
    if not gpu.available() or not gpu.warp_available():
        pytest.skip("The panel march needs CUDA and Warp.")
    import torch

    monkeypatch.setattr(gpu, "_device", "gpu")
    monkeypatch.setattr(gpu, "_precision", "float64")
    return torch


def _settings(backend="auto"):
    return vt.SolverSettings(solver_type="panel3d", n_chord=6, panel_backend=backend, panel_cache=False)


def test_cuda_hidden_fallback():
    if gpu.available() and gpu.warp_available():
        pytest.skip("Run with CUDA_VISIBLE_DEVICES=-1 to check the fallback.")
    r = vt.time_response(_wing(n_span=4), vt.FlightCondition(V_inf=20, alpha=0.04), _settings("gpu"), n_steps=2)
    assert (r.device, r.precision) == ("cpu", "float64")
    assert any("GPU" in note and "CPU" in note for note in r.notes)


@pytest.mark.parametrize("half, ground, ratio", [(False, False, np.inf), (True, True, 5.0)])
def test_matrix_free_wake(cuda, half, ground, ratio, monkeypatch):
    """Cross a reduction block with warped near and far wake panels [m]."""
    from ventorum.gpu import panel_march_wake
    from ventorum.gpu.panel_march_wake import doublet_matrix_warp, doublet_rhs_warp

    core = _march(_wing(), vt.FlightCondition(V_inf=20, alpha=0.03), 6, backend="numpy", longitudinal=half)
    core.solver.far_ratio = ratio
    if ground:
        monkeypatch.setattr(panel_march_wake, "_CHUNKS_PER_BLOCK", 1)
        core._plane = (np.array([0.6, 0.0, 0.8]), -0.5)
    rng = np.random.default_rng(7712)
    panels = np.tile(core._sheet[0], (137, 1, 1))
    panels[:, 1:3, 0] = panels[:, :1, 0] + 0.15
    panels[:, :, 0] += np.arange(len(panels))[:, None] * 0.15
    panels += rng.normal(scale=0.004, size=panels.shape)
    strength = rng.normal(size=len(panels))
    matrix = core._wake_matrix(panels)
    p, w, mu = [cuda.as_tensor(a, device="cuda") for a in (core.solver.centroids, panels, strength)]
    kw = dict(half=half, plane=core._plane, far_ratio=ratio)
    _roundoff(doublet_matrix_warp(p, w, **kw).cpu().numpy(), matrix)
    _roundoff(doublet_rhs_warp(p, w, mu, **kw).cpu().numpy(), matrix @ strength)
    assert not doublet_rhs_warp(p, w[:0], mu[:0], **kw).any()
    assert doublet_matrix_warp(p, w[:0], **kw).shape == (len(p), 0)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_anchor_and_woodbury(cuda, monkeypatch, precision):
    """Reuse a factor, change the ground matrix, then force an anchor refresh."""
    from ventorum.gpu import panel_march_solve as solve
    from ventorum.gpu.panel_march import REFINEMENT_FLOOR

    rng = np.random.default_rng(4)
    a, b, d = [cuda.as_tensor(rng.normal(size=s), device="cuda") for s in ((32, 32), (32,), (32, 3))]
    a += 32 * cuda.eye(32, device="cuda")
    up = cuda.arange(3, device="cuda")
    lo = up + 3
    solver = solve.PanelMarchSolve(getattr(cuda, precision), up, lo)

    def check(changed, initial=None):
        result, residual = solver.solve(a, b, d, initial, changed=changed)
        full = a.clone()
        full[:, up] += d
        full[:, lo] -= d
        _roundoff(result.cpu().numpy(), np.linalg.solve(full.cpu().numpy(), b.cpu().numpy()))
        assert residual.item() < REFINEMENT_FLOOR
        return result

    check(False)
    anchor = solver.lu
    assert anchor[0].dtype == getattr(cuda, precision) and anchor[0].is_cuda
    d *= 0.7
    check(False)
    a.diagonal().add_(0.01)
    guess = check(True)
    check(False, guess)
    check(False)
    assert solver.lu is anchor
    monkeypatch.setattr(solve, "_GMRES_MAXITER", 0)
    a.diagonal().add_(0.02)
    check(True)
    assert solver.lu is not anchor

    def rank_loss(*args):
        raise cuda.linalg.LinAlgError("Singular projection")

    monkeypatch.setattr(solve, "_GMRES_MAXITER", 1)
    monkeypatch.setattr(cuda.linalg, "lstsq", rank_loss)
    a.diagonal().add_(0.03)
    check(True)


@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("case", [
    "free", "ground", "flap", "gust", "flight", pytest.param("pressure_flight", marks=pytest.mark.slow),
])
def test_march_parity(cuda, precision, case, monkeypatch):
    """Check the histories, final surface and every shed jump and corner."""
    from ventorum.gpu.panel_march import REFINEMENT_FLOOR, GPUPanelStepper

    residuals = []
    advance = GPUPanelStepper.advance

    def record(self, **kwargs):
        sample = advance(self, **kwargs)
        assert self._state.tensors["lu"][0].dtype == getattr(cuda, precision)
        residuals.append(self.max_residual)
        return sample

    monkeypatch.setattr(GPUPanelStepper, "advance", record)
    gpu.set_precision(precision)
    cpu_settings, device_settings = _settings("numpy"), _settings()
    if case == "pressure_flight":
        cpu_settings.panel_kutta = device_settings.panel_kutta = "pressure"
        case = "flight"
    flight = case == "flight"
    ac = _flapped(n_span=4, part=True, section="0012") if case in ("flap", "flight") else _wing(n_span=4)
    cond = vt.FlightCondition(V_inf=20, alpha=0.03, h=None if case in ("free", "gust") else 0.55)
    kw = dict(n_steps=5, store="strengths", motion={"pitch": lambda t: t**2})
    if case in ("flap", "flight"):
        kw.update(controls={"flap": np.linspace(0, 0.03, 6)}, initial_wake="steady")
    if case in ("gust", "flight"):
        kw.update(gust=one_minus_cosine(0.7, 1.2), initial_wake="steady")
    if flight:
        kw.update(_BODY, dofs=("z",), initial_state={"z_dot": 0.1})
    run = vt.free_flight if flight else vt.time_response
    cpu = run(ac, cond, cpu_settings, **kw)
    result = run(ac, cond, device_settings, **kw)
    if device_settings.panel_kutta == "pressure":
        assert any("Pressure Kutta converged" in note for note in result.trust_notes)
    assert (cpu.device, cpu.precision) == ("cpu", "float64")
    assert (result.device, result.precision) == ("gpu", precision)
    assert len(residuals) >= len(result.time)
    assert np.max(residuals) < REFINEMENT_FLOOR
    assert not any("float32 LU refinement" in s for s in result.trust_notes)
    # A thin section and the time difference amplify errors in the doublets.
    # Bound the absolute error of near-zero coefficients on a unit scale.
    # The float64 residual refinement keeps float32 factors at the same level.
    tol = 1e-12 if precision == "float64" else 1e-11
    errors = []
    for key in (*_COEFFS, "strip_cl", "mu_body", "sigma_body", "mu_wake", "cp", "wake_corners", "z", "z_dot"):
        expected = getattr(cpu, key)
        bound = tol * max(1.0, np.max(np.abs(expected)))
        errors.append(np.max(np.abs(getattr(result, key) - expected)) / max(1.0, np.max(np.abs(expected))))
        np.testing.assert_allclose(getattr(result, key), expected, atol=bound, rtol=0, err_msg=key)
    print(f"Panel march {case} {precision} residual {max(residuals):.3e} scaled error {max(errors):.3e}")
    if flight:
        assert np.any(result.subiterations > 1)


def test_froude_krylov_parity(cuda):
    """The Froude-Krylov load of a uniform gust agrees on the CPU and the GPU."""
    gpu.set_precision("float64")
    ac, cond = _wing(n_span=4), vt.FlightCondition(V_inf=20, alpha=0.03)

    def gust(points, t):
        return np.broadcast_to(np.array([0.0, 0.0, 0.3 * t]), points.shape)

    def run(backend):
        settings = _settings(backend)
        settings.panel_gust_froude_krylov = True
        return vt.time_response(ac, cond, settings, n_steps=6, gust=gust, store="strengths")

    cpu = run("numpy")
    result = run("auto")
    assert (result.device, result.precision) == ("gpu", "float64")
    for note in result.trust_notes:
        assert "float32 LU refinement" not in note
    for key in (*_COEFFS, "strip_cl", "cp"):
        _roundoff(getattr(result, key), getattr(cpu, key), scale_floor=1.0)


def test_froude_krylov_float32_parity(cuda):
    """The Froude-Krylov increment agrees with the CPU march in float32."""
    gpu.set_precision("float32")
    ac, cond = _wing(n_span=4), vt.FlightCondition(V_inf=20, alpha=0.03)

    def gust(points, t):
        return np.broadcast_to(np.array([0.0, 0.0, 0.3 * t]), points.shape)

    def run(backend, fk):
        settings = _settings(backend)
        settings.panel_gust_froude_krylov = fk
        return vt.time_response(ac, cond, settings, n_steps=6, gust=gust, store="strengths")

    cpu = {fk: run("numpy", fk) for fk in (False, True)}
    result = {fk: run("auto", fk) for fk in (False, True)}
    assert (result[True].device, result[True].precision) == ("gpu", "float32")
    assert not any("float32 LU refinement" in s for s in result[True].trust_notes)
    for key in (*_COEFFS, "strip_cl"):
        expected = getattr(cpu[True], key) - getattr(cpu[False], key)
        actual = getattr(result[True], key) - getattr(result[False], key)
        scale = max(1.0, np.max(np.abs(expected)))
        # The documented float32 parity tolerance is about 2e-5.
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5 * scale, err_msg=key)


def test_froude_krylov_trial_restore(cuda):
    """A rejected trial must not advance the gust acceleration history on the GPU."""
    from ventorum.gpu.panel_march import GPUPanelStepper

    ac, cond = _wing(n_span=4), vt.FlightCondition(V_inf=20, alpha=0.04)
    kw = dict(backend="gpu", precision="float64", n_steps=5,
              uniform_gust=lambda t: np.array([0.0, 0.0, 0.2 + 0.5 * t]))

    def make():
        settings = _settings("auto")
        settings.panel_gust_froude_krylov = True
        return GPUPanelStepper.from_aircraft(ac, cond, settings, **kw)

    march, reference = make(), make()
    for _ in range(4):
        target = reference.advance()
        saved = march.save_state()
        march.advance(z=0.02, pitch=0.01)
        march.restore_state(saved)
        actual = march.advance()
        for key in _COEFFS:
            _roundoff(getattr(actual, key), getattr(target, key), scale_floor=1.0)
    for stepper in (march, reference):
        stepper.release_gpu(force=True)


def _convected_case(ref_x):
    """Return the wing, condition and sharp-edged gust of the convected Froude-Krylov tests."""
    ac = _wing(section="0012", n_span=4)
    ac.ref_point = np.array([ref_x, 0.0, 0.0])
    ac.compute_reference_values()
    cond = vt.FlightCondition(V_inf=20.0, alpha=np.radians(2.0))
    return ac, cond, vt.sharp_edged(amplitude=1.0, direction="vertical", x_front=-0.5)


@pytest.mark.parametrize("ref_x, dt, n_steps", [(3.0, None, 24), (0.25, 0.1, 4)])
def test_froude_krylov_convected_gust_parity(cuda, ref_x, dt, n_steps):
    """The CUDA march shifts the uniformity flags of a convected gust as the CPU march does.

    A sharp-edged front passes the samples (with dt = 0.1 s inside one
    step). The term is skipped at the same samples on both devices, so the
    loads equal the march without the term. If the flags do not shift, the
    term is applied after the front (+103 N at the pivot x = 3 m).
    """
    gpu.set_precision("float64")
    ac, cond, gust = _convected_case(ref_x)
    kw = {} if dt is None else {"dt": dt}

    def run(backend, fk):
        settings = _settings(backend)
        settings.panel_gust_froude_krylov = fk
        return vt.time_response(ac, cond, settings, n_steps=n_steps, gust=gust, **kw)

    cpu = run("numpy", True)
    result = run("auto", True)
    off = run("auto", False)
    assert (result.device, result.precision) == ("gpu", "float64")
    assert any("Froude-Krylov" in note and "non-uniform" in note for note in result.trust_notes)
    for key in (*_COEFFS, "strip_cl"):
        _roundoff(getattr(result, key), getattr(cpu, key), scale_floor=1.0)
        _roundoff(getattr(result, key), getattr(off, key), scale_floor=1.0)


@pytest.mark.parametrize("ref_x, dt", [(3.0, None), (0.25, 0.1)])
def test_froude_krylov_convected_trial_restore(cuda, ref_x, dt):
    """A rejected trial must not shift the uniformity flags of a convected gust on the GPU."""
    from ventorum.gpu.panel_march import GPUPanelStepper

    ac, cond, gust = _convected_case(ref_x)
    n = 26 if dt is None else 5
    kw = dict(backend="gpu", precision="float64", n_steps=n + 1, gust=gust)
    if dt is not None:
        kw["dt"] = dt

    def make():
        settings = _settings("auto")
        settings.panel_gust_froude_krylov = True
        return GPUPanelStepper.from_aircraft(ac, cond, settings, **kw)

    march, reference = make(), make()
    for _ in range(n):
        target = reference.advance()
        saved = march.save_state()
        march.advance(z=0.02, pitch=0.01)
        march.restore_state(saved)
        actual = march.advance()
        for key in _COEFFS:
            _roundoff(getattr(actual, key), getattr(target, key), scale_floor=1.0)
    assert march.fk_skipped and reference.fk_skipped
    for stepper in (march, reference):
        stepper.release_gpu(force=True)


@pytest.mark.parametrize("kutta", ["morino", "pressure"])
def test_device_trials_and_release(cuda, kutta):
    """A rejected trial and a device release must leave the accepted wake intact."""
    from ventorum.gpu.panel_march import REFINEMENT_FLOOR, GPUPanelStepper

    ac = _flapped(n_span=4, part=True)
    cond = vt.FlightCondition(V_inf=20, alpha=0.04)
    settings = _settings()
    settings.panel_kutta = kutta
    core = GPUPanelStepper.from_aircraft(
        ac, cond, settings, backend="gpu", precision="float32", n_steps=6,
        initial_wake="steady", moving_controls=("flap",), gust=one_minus_cosine(0.5, 2.0),
    )
    before_trim = core.save_state()
    core.advance(controls={"flap": -0.02})
    core.restore_state(before_trim)
    assert core.step == 0 and core.n_rows == 0 and core.max_residual == 0
    core.advance()
    core.advance(controls={"flap": 0.01})
    corners, jumps = core.wake_corners(), core.wake_strengths()
    saved = core.save_state()
    assert core._state.device_bytes() > 0
    assert core._state.tensors["rows"].is_cuda and core._state.tensors["mu"].is_cuda
    assert saved.device.tensors["rows"].is_cuda and saved.device.tensors["mu"].is_cuda
    sample = core.advance(z=0.01, controls={"flap": 0.02})
    expected = core.surface_fields(sample)
    core.restore_state(saved)
    core.advance(z=0.09, controls={"flap": -0.03})
    assert gpu.release() > 0
    assert core._state.device_bytes() == 0
    assert saved.device.device_bytes() == 0
    core.restore_state(saved)
    np.testing.assert_array_equal(core.wake_corners(), corners)
    np.testing.assert_array_equal(core.wake_strengths(), jumps)
    again = core.advance(z=0.01, controls={"flap": 0.02})
    for a, b in zip(core.surface_fields(again), expected, strict=True):
        _roundoff(a, b)
    assert 0 < core.max_residual < REFINEMENT_FLOOR
    assert REFINEMENT_FLOOR <= 1e-12
    assert core.release_gpu(force=True) > 0
    assert core._state.device_bytes() == 0


@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("section, start", [("0012", "impulsive"), ("0018", "steady")])
def test_pressure_march(cuda, precision, section, start, monkeypatch):
    """Verify the actual device pressures, sensitivity solve and corrected wake."""
    from ventorum.gpu.panel_march import GPUPanelStepper
    from ventorum.gpu.panel_march_solve import PanelMarchSolve

    gpu.set_precision(precision)
    ac = _wing(section=section, n_span=4)
    cond = vt.FlightCondition(V_inf=20, alpha=0.04, h=0.6 if start == "steady" else None)
    kw = dict(n_steps=5, initial_wake=start, store="strengths",
              motion={"pitch": lambda t: t**2, "z": lambda t: 0.1 * t})
    cpu, device = _settings("numpy"), _settings("gpu")
    cpu.panel_kutta = device.panel_kutta = "pressure"
    changes, samples = [], []
    solve = PanelMarchSolve.solve
    advance = GPUPanelStepper.advance

    def record(self, body, rhs, *args, **kwargs):
        assert rhs.is_cuda
        changes.append(kwargs["changed"])
        return solve(self, body, rhs, *args, **kwargs)

    def check(self, **kwargs):
        sample = advance(self, **kwargs)
        t = self._state.tensors
        jump = abs(t["cp"][t["up"]] - t["cp"][t["lo"]]).max().item()
        assert sample.kutta_converged and jump < 1e-6
        assert sample.kutta_residual == pytest.approx(jump, abs=1e-12)
        samples.append(jump)
        return sample

    monkeypatch.setattr(PanelMarchSolve, "solve", record)
    monkeypatch.setattr(GPUPanelStepper, "advance", check)
    result = vt.time_response(ac, cond, device, **kw)
    expected = vt.time_response(ac, cond, cpu, **kw)
    assert len(samples) == len(result.time)
    assert any(changes) == (cond.h is not None)
    for key in (*_COEFFS, "mu_body", "mu_wake", "cp", "strip_cl"):
        _roundoff(getattr(result, key), getattr(expected, key), scale_floor=1.0)


def _memory_notes(result):
    """Return the number of device-memory notes; check that the notes, trust notes and trust warnings agree."""
    from ventorum.gpu import memory

    notes = [n for n in result.notes if n.startswith(memory.NOTE_DEVICE_MEMORY)]
    assert [n for n in result.trust_notes if n.startswith(memory.NOTE_DEVICE_MEMORY)] == notes
    assert [w for w in result.trust.warnings if w.startswith(memory.NOTE_DEVICE_MEMORY)] == notes
    for note in notes:
        assert "gpu: device memory short (The CUDA panel march for the system and wake" in note
    return len(notes)


def test_device_memory_fallback(cuda, monkeypatch):
    """A short device memory falls back to the CPU with a warning (owner decision)."""
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda *args: 1)
    with pytest.warns(RuntimeWarning, match="device memory"):
        result = vt.time_response(_wing(n_span=4), vt.FlightCondition(V_inf=20, alpha=0.03),
                                  _settings(), n_steps=3)
    assert (result.device, result.precision) == ("cpu", "float64")
    assert _memory_notes(result) == 1


def test_body_without_wake(cuda):
    """Recover the accelerating sphere pressure without a strip solve."""
    from ventorum.gpu.panel_march import GPUPanelStepper
    from ventorum.panel3d.mesh import PanelMesh
    from ventorum.panel3d.solver import PanelSolver
    from ventorum.panel3d.unsteady import _PanelStepper
    from ventorum.reference.analytic3d import sphere_quad_mesh

    nodes, panels = sphere_quad_mesh(1, 6, 12)
    mesh = PanelMesh(nodes, panels, np.zeros(len(panels), int), np.full(len(panels), "surface"), np.empty((0, 4), int))
    cond = vt.FlightCondition(V_inf=2.0, alpha=0.0)
    cpu = _PanelStepper(PanelSolver(mesh), cond, dt=0.1)
    device = GPUPanelStepper(PanelSolver(mesh, backend="gpu"), cond, dt=0.1, n_steps=2, precision="float64")
    for speed in (0.0, 0.1, 0.3):
        sample = device.advance(x_dot=speed)
        reference = cpu.advance(x_dot=speed)
        _roundoff(sample.F_tot, reference.F_tot, scale_floor=1)
        _roundoff(device.surface_fields(sample)[2], reference.cp)
    assert not device.wake_corners().size and not device.wake_strengths().size


def test_release_in_python_gust(cuda):
    """Keep NumPy callback order and accept a reversed view of the field."""
    ac, cond = _wing(n_span=4), vt.FlightCondition(V_inf=20, alpha=0.03)

    def gust(points, t):
        if t > 0 and len(points) > 0 and not released:
            released.append(gpu.release())
        return np.broadcast_to(np.array([0.3 * t, 0.0, 0.0])[::-1], points.shape)

    released = []
    options = dict(gust=gust, n_steps=3, store="strengths")
    result = vt.time_response(ac, cond, _settings("gpu"), **options)
    assert released and result.device == "gpu"
    cpu = vt.time_response(ac, cond, _settings("numpy"), **options)
    _roundoff(result.wake_corners, cpu.wake_corners)
    _roundoff(result.CL, cpu.CL)


def _high_base(monkeypatch):
    """Give the steady reference a HIGH rating so that a cap can act."""
    from ventorum.unsteady._panel import _Plan

    steady = _Plan.steady

    def high(self, *args, **kwargs):
        base = steady(self, *args, **kwargs)
        trust = base.totals.trust
        trust.score, trust.rating = 0.95, "HIGH"
        return base

    monkeypatch.setattr(_Plan, "steady", high)


@pytest.mark.parametrize("residual, rating", [(1e-6, "MODERATE"), (1.1e-3, "UNRELIABLE"), (np.nan, "UNRELIABLE")])
def test_refinement_cap(cuda, monkeypatch, residual, rating):
    from ventorum.gpu.panel_march_solve import PanelMarchSolve

    gpu.set_precision("float32")
    _high_base(monkeypatch)
    args = (_wing(n_span=4), vt.FlightCondition(V_inf=20, alpha=0.03), _settings())
    clean = vt.time_response(*args, n_steps=2)
    assert clean.trust.rating == "HIGH"
    assert "float32_refinement" not in clean.trust.factors
    original = PanelMarchSolve.solve

    def miss(*args, **kwargs):
        mu, r = original(*args, **kwargs)
        return mu, r.new_tensor(residual)

    monkeypatch.setattr(PanelMarchSolve, "solve", miss)
    r = vt.time_response(*args, n_steps=2)
    assert r.trust.rating == rating
    assert r.trust.factors["float32_refinement"] > 0
    assert any("float32 LU refinement" in note for note in r.trust_notes)
    assert not any("float32 LU refinement" in note for note in r.base.totals.trust.warnings)


def test_indicial_trust_includes_mean(cuda, monkeypatch):
    """The second history can miss the floor independently of the first."""
    from ventorum.gpu.panel_march import GPUPanelStepper

    gpu.set_precision("float32")
    _high_base(monkeypatch)
    advance = GPUPanelStepper.advance

    def miss_mean(self, **kwargs):
        sample = advance(self, **kwargs)
        if self._field is None:
            self.max_residual = 0.01
        return sample

    monkeypatch.setattr(GPUPanelStepper, "advance", miss_mean)
    result = vt.indicial_response(_wing(n_span=4), vt.FlightCondition(V_inf=20, alpha=0.03), _settings(), kind="alpha", s_end=1)
    assert result.trust.rating == "UNRELIABLE"
    assert result.trust.factors["float32_refinement"] > 0
    assert any("float32 LU refinement" in s for s in result.trust_notes)


def test_control_batch_crosses_auto_threshold(cuda, monkeypatch):
    """The sealed flap adds stations to the nominal mesh in a CPU batch."""
    from ventorum.unsteady._panel import prepare_panel

    gpu.set_device("auto")
    ac, cond = _flapped(n_span=4, part=True), vt.FlightCondition(V_inf=20, alpha=0.01, h=0.55)
    settings = _settings()
    settings.use_symmetry = False
    plain = prepare_panel(ac, cond, settings)
    monkeypatch.setattr(gpu, "DEFAULT_PANEL3D_CROSSOVER", plain.n_panels + 1)
    cases = [{}, {"controls": {"flap": [0.0, 0.01, 0.02]}}]
    batch = vt.time_response_batch(ac, cond, settings, cases=cases, n_steps=2, n_jobs=2)
    assert [item.device for item in batch] == ["cpu", "gpu"]
    settings.panel_backend = "numpy"
    cpu = vt.time_response(ac, cond, settings, n_steps=2, **cases[1])
    _roundoff(batch[1].CL, cpu.CL, scale_floor=1.0)


@pytest.mark.parametrize("tool", TOOLS)
def test_auto_agent_dispatch(cuda, monkeypatch, tool):
    """Exercise the automatic crossover on a small mesh through the MCP tools."""
    gpu.set_device("auto")
    monkeypatch.setattr(gpu, "DEFAULT_PANEL3D_CROSSOVER", 1)
    args = dict(wing=WING, flight_condition=FC, settings={**SETTINGS, "panel_backend": "auto"})
    if tool == "indicial_response":
        args.update(kind="gust", s_end=1.0)
    else:
        args.update(n_steps=2)
        case = {}
        if tool.startswith("free_flight"):
            args.update(BODY)
            case.update(dofs=[])
        if tool.endswith("_batch"):
            args.update(cases=[case, case], n_jobs=1)
        else:
            args.update(case)
    result = _mcp(tool, args)
    assert result["status"] == "success", result
    for data in result.get("results", [result]):
        assert data["device"] == "gpu" and data["precision"] == "float64"


@pytest.mark.parametrize("case", ["prescribed", "flight", "indicial"])
def test_auto_device_memory_fallback(cuda, monkeypatch, case):
    """An automatic march can use the CPU when the CUDA buffers do not fit."""
    gpu.set_device("auto")
    gpu.set_precision("float32")
    monkeypatch.setattr(gpu, "DEFAULT_PANEL3D_CROSSOVER", 1)
    monkeypatch.setattr(gpu, "cost_model", lambda *args: None)
    monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda *args: 1)
    ac, cond = _wing(n_span=4), vt.FlightCondition(V_inf=20, alpha=0.03)
    run, kw = vt.time_response, dict(n_steps=3)
    if case == "flight":
        run = vt.free_flight
        kw.update(_BODY, dofs=())
    elif case == "indicial":
        run, kw = vt.indicial_response, dict(kind="alpha", s_end=1.0)
    result = run(ac, cond, _settings(), **kw)
    assert (result.device, result.precision) == ("cpu", "float64")
    assert any("CPU" in note and "MiB" in note for note in result.notes)
    assert not any("ran on the GPU" in note for note in result.notes)
    reference = run(ac, cond, _settings("numba"), **kw)
    _roundoff(result.CL, reference.CL)
    with pytest.warns(RuntimeWarning, match="device memory"):
        forced = run(ac, cond, _settings("gpu"), **kw)
    assert (forced.device, forced.precision) == ("cpu", "float64")
    np.testing.assert_array_equal(forced.CL, reference.CL)
    # The fallback note is there once, also for the two histories of an indicial pair.
    assert [_memory_notes(r) for r in (result, forced, reference)] == [1, 1, 0]


def test_indicial_mean_memory_fallback(cuda, monkeypatch):
    """If only the second history is too large, keep both histories on the CPU."""
    from ventorum.gpu import panel_march

    gpu.set_device("auto")
    monkeypatch.setattr(gpu, "DEFAULT_PANEL3D_CROSSOVER", 1)
    monkeypatch.setattr(gpu, "cost_model", lambda *args: None)
    check = panel_march._check_memory
    checks = []

    def fail_second(*args, **kwargs):
        checks.append(True)
        if len(checks) == 2:
            monkeypatch.setattr(panel_gpu, "free_device_bytes", lambda *args: 1)
        check(*args, **kwargs)

    monkeypatch.setattr(panel_march, "_check_memory", fail_second)
    ac, cond = _flapped(n_span=4), vt.FlightCondition(V_inf=20, alpha=0.03)
    kw = dict(kind="control", control="flap", s_end=1.0)
    done = []
    r = vt.indicial_response(ac, cond, _settings(), progress=lambda i, n: done.append(i), **kw)
    assert len(checks) == 2 and done == list(range(1, 2 * r.n_steps + 1))
    assert r.device == "cpu" and any("MiB" in s for s in r.notes)
    ref = vt.indicial_response(ac, cond, _settings("numba"), **kw)
    np.testing.assert_array_equal(r.CL, ref.CL)
    # The first history runs again on the CPU because of the second one: one note.
    assert [_memory_notes(r), _memory_notes(ref)] == [1, 0]


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_wake_sensitivity_columns(cuda, monkeypatch, precision):
    """Check all wake columns against a direct solve of the folded system."""
    from ventorum.gpu import panel_march_solve as solve
    from ventorum.gpu.panel_march import REFINEMENT_FLOOR

    rng = np.random.default_rng(624)
    body, b, d = [cuda.as_tensor(rng.normal(size=shape), device="cuda") for shape in ((32, 32), (32,), (32, 3))]
    body.diagonal().add_(32.0)
    up = cuda.arange(3, device="cuda")
    lo = up + 3
    solver = solve.PanelMarchSolve(getattr(cuda, precision), up, lo)

    def check(initial=None):
        # A large source column must not hide a poor sensitivity solve.
        rhs = cuda.column_stack((1e4 * b, -d))
        result, residual = solver.solve(body, rhs, d, initial, changed=True)
        full = body.clone()
        full[:, up] += d
        full[:, lo] -= d
        reference = np.linalg.solve(full.cpu().numpy(), rhs.cpu().numpy())
        for actual, expected in zip(result.T, reference.T, strict=True):
            _roundoff(actual.cpu().numpy(), expected)
        assert result.is_cuda and result.dtype == cuda.float64
        assert residual.ndim == 0 and residual.item() < REFINEMENT_FLOOR
        if solver._current:
            error = rhs - (body @ result + d @ (result[up] - result[lo]))
            norms = cuda.linalg.vector_norm(error, dim=0) / cuda.linalg.vector_norm(rhs, dim=0).clamp_min(1e-300)
            assert residual.item() == norms.max().item()
        return result[:, 0]

    initial = check()
    anchor = solver.lu
    body.diagonal().add_(0.01)
    check(initial)
    assert solver.lu is anchor
    # The first column already solves the system. Force a miss on the next one.
    monkeypatch.setattr(solve, "_GMRES_MAXITER", 0)
    b.zero_()
    body.diagonal().add_(0.01)
    check()
    assert solver.lu is not anchor
