"""Regressions for control mesh probes and bounded trim differences."""

import math

import numpy as np
import pytest

import ventorum as vt
import ventorum.agent.tools as agent_tools
from ventorum.aero import vortex
from ventorum.aero.vortex import set_kernel_backend
from ventorum.core.errors import GroundStrikeError
from ventorum.solvers.trimming import _automatic_ground_n_chord


@pytest.fixture(autouse=True)
def numpy_backend():
    """Use the reference kernels for exact comparisons."""
    # Save the raw setting ("auto" when not forced): get_kernel_backend() gives the
    # resolved backend, and restoring that would force it for every later test.
    old = vortex._kernel_backend
    set_kernel_backend("numpy")
    yield
    set_kernel_backend(old)


def _aircraft(semi_span=3.0, hinge_x_c=0.75):
    """Return a rectangular wing with a full-span flap (lengths in m)."""
    wing = vt.LiftingSurface(
        name="wing", semi_span=semi_span, n_panels=6,
        sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)],
        controls=[vt.ControlSurface("flap", 0.0, 1.0, hinge_x_c)],
    )
    return vt.Aircraft(surfaces=[wing], ref_point=np.array([0.25, 0.0, 0.0]))


def _agent_call():
    return agent_tools.derivative_matrix(
        aircraft={"ref_point_m": [0.25, 0.0, 0.0], "surfaces": [{
            "name": "wing", "span_m": 6.0, "chord_m": 1.0,
            "controls": [{"name": "flap", "eta_start": 0.0,
                          "eta_end": 1.0, "hinge_x_c": 0.75}],
        }]},
        flight_condition={"V_inf_m_s": 30.0, "alpha_deg": 0.0, "h_m": 0.045},
        settings={"solver": "vlm", "n_panels": 6}, groups=["control"],
    )


@pytest.mark.parametrize("agent", [False, True])
def test_automatic_matrix_control_equals_standalone(agent, monkeypatch):
    """The control step, rather than the base, sets the common mesh."""
    ac = _aircraft()
    fc = vt.FlightCondition(V_inf=30.0, alpha=0.0, h=0.045)
    settings = vt.SolverSettings(solver_type="vlm", n_panels=6)
    reference = vt.control_derivatives(ac, fc, settings, hinge_alpha=False)
    assert reference.base.details["lattice"].n_chord > _automatic_ground_n_chord(ac, fc, settings, fc.alpha)
    if agent:
        monkeypatch.setattr(agent_tools, "rnd", lambda value, *args: value)
        result = _agent_call()
        assert result["status"] == "success", result
        actual = result["matrix"]["CL"]["delta:flap_per_rad"]
    else:
        result = vt.derivative_matrix(ac, fc, settings, groups=("control",))
        actual = result.matrix[0, 0]
    assert actual == reference.derivatives["flap"].CL


def test_agent_control_mesh_work_limit(monkeypatch):
    """Refuse a budget between the base-mesh and control-mesh work."""
    ac = _aircraft()
    fc = vt.FlightCondition(V_inf=30.0, alpha=0.0, h=0.045)
    settings = vt.SolverSettings(solver_type="vlm", n_panels=6)
    base = _automatic_ground_n_chord(ac, fc, settings, fc.alpha)
    ac.set_deflection("flap", math.radians(1.0))
    stepped = _automatic_ground_n_chord(ac, fc, settings, fc.alpha)
    strips = agent_tools._strip_count(ac, settings)
    monkeypatch.setattr(agent_tools, "MAX_CALL_WORK", 3 * (strips * base) ** 2)
    assert stepped > base
    result = _agent_call()
    assert result["status"] == "error", result
    assert "budget" in result["error"]["message"]


def test_agent_span_fit_probes_control_mesh(monkeypatch):
    """Both span-fit estimates include the control-step geometry."""
    def check_fit(ac, settings, raw, panels, work):
        step = ac.clone()
        step.set_deflection("flap", math.radians(1.0))
        fc = vt.FlightCondition(V_inf=30.0, alpha=0.0, h=0.045)
        expected = agent_tools._planned_panels(step, settings, fc, cap=False)
        assert panels(settings) == expected
        assert work(settings) == 3 * expected ** 2
        return settings, None

    monkeypatch.setattr(agent_tools, "_fit_span", check_fit)
    result = _agent_call()
    assert result["status"] == "success", result


def _record_solves(monkeypatch):
    actual = vt.analyze
    samples = []

    def record(ac, fc, *args, **kwargs):
        result = actual(ac, fc, *args, **kwargs)
        samples.append((fc.alpha, ac.surfaces[0].controls[0].deflection,
                        np.array([result.totals.CL, result.totals.Cm])))
        return result

    monkeypatch.setattr(vt, "analyze", record)
    return samples


@pytest.mark.parametrize("end", [0, 1])
def test_narrow_alpha_stencil_stays_inside_both_bounds(end, monkeypatch):
    """Both interval ends use a bounded secant with its actual separation."""
    bounds = (1.0, 1.001)
    lower, upper = map(math.radians, bounds)
    samples = _record_solves(monkeypatch)
    result = vt.trim(
        _aircraft(), vt.FlightCondition(V_inf=30.0, alpha=math.radians(bounds[end])),
        vt.SolverSettings(solver_type="vlm", n_panels=6, n_chord=2),
        CL_target=0.1, pitch_control="flap", alpha_bounds_deg=bounds, max_iterations=1,
    )
    assert samples and all(lower <= alpha <= upper for alpha, _, _ in samples)
    plus, minus = samples[-4:-2]
    expected = (plus[2] - minus[2]) / (plus[0] - minus[0])
    np.testing.assert_allclose(np.asarray(result.jacobian)[:, 0], expected, rtol=1e-12, atol=0.0)


def test_narrow_ground_interval_does_not_stop_on_false_strike(monkeypatch):
    """Valid endpoints must not lead to an alpha sample below the ground."""
    # Keep the original two-row grid. Its mid-chord hinge gives an upward
    # flap step, so only an alpha sample outside the bounds can cause a strike.
    ac = _aircraft(semi_span=2.0, hinge_x_c=0.5)
    settings = vt.SolverSettings(solver_type="vlm", n_panels=6, n_chord=2)
    bounds = (-1.001, -1.0)
    fc = vt.FlightCondition(V_inf=30.0, alpha=math.radians(bounds[1]), h=0.00438)
    for alpha in bounds:
        endpoint = fc.clone()
        endpoint.alpha = math.radians(alpha)
        result = vt.analyze(ac, endpoint, settings)
        assert result.converged and result.details["h_min"] > 0.0
    # The full stencil from the upper bound puts the leading edge below ground.
    outside = fc.clone()
    outside.alpha -= 2.0e-4
    with pytest.raises(GroundStrikeError):
        vt.analyze(ac, outside, settings)
    samples = _record_solves(monkeypatch)
    result = vt.trim(ac, fc, settings, CL_target=0.1, pitch_control="flap", alpha_bounds_deg=bounds)
    assert not any("ground" in note.lower() for note in result.notes), result.notes
    assert set(map(math.radians, bounds)) <= {alpha for alpha, _, _ in samples}
    assert all(math.radians(bounds[0]) <= alpha <= math.radians(bounds[1]) for alpha, _, _ in samples)
    assert np.all(np.isfinite(result.jacobian))


def test_fitted_flap_strikes_ground_on_first_newton_step(monkeypatch):
    """The Jacobian samples clear the ground. The first Newton step lowers the flap too far."""
    ac = _aircraft(semi_span=2.0, hinge_x_c=0.75)
    settings = vt.SolverSettings(solver_type="vlm", n_panels=6, n_chord=2)
    bounds = (-1.001, -1.0)
    fc = vt.FlightCondition(V_inf=30.0, alpha=math.radians(bounds[1]), h=0.00438)
    analyze = vt.analyze
    strikes = []

    def record(aircraft, condition, *args, **kwargs):
        try:
            return analyze(aircraft, condition, *args, **kwargs)
        except GroundStrikeError:
            strikes.append((condition.alpha, aircraft.surfaces[0].controls[0].deflection))
            raise

    monkeypatch.setattr(vt, "analyze", record)
    result = vt.trim(ac, fc, settings, CL_target=0.1, pitch_control="flap", alpha_bounds_deg=bounds)
    assert result.status == "not_converged" and result.iterations == 1
    assert any("ground" in note.lower() for note in result.notes)
    assert np.all(np.isfinite(result.jacobian))
    assert result.alpha_deg == pytest.approx(bounds[1])
    assert result.deflections_deg["flap"] == 0.0

    (alpha, delta), = strikes
    assert alpha == math.radians(bounds[0])
    assert delta == pytest.approx(math.radians(5.0), abs=1e-14)
    # The hinge is 0.5 m aft of the reference point. The flap chord is 0.25 m.
    h_hinge = fc.h - 0.5 * math.sin(alpha)
    assert h_hinge > 0.0
    assert h_hinge - 0.25 * math.sin(alpha + delta) < 0.0


def test_ordinary_matrix_keeps_fixed_mesh_bits():
    """A base mesh that is already largest gives the same matrix bits."""
    ac = _aircraft()
    fc = vt.FlightCondition(V_inf=30.0, alpha=0.0, h=2.0)
    settings = vt.SolverSettings(solver_type="vlm", n_panels=6)
    count = _automatic_ground_n_chord(ac, fc, settings, fc.alpha)
    for delta in (-1.0, 1.0):
        shifted = ac.clone()
        shifted.set_deflection("flap", math.radians(delta))
        assert _automatic_ground_n_chord(shifted, fc, settings, fc.alpha) <= count
    fixed = settings.clone()
    fixed.n_chord = count
    reference = vt.derivative_matrix(ac, fc, fixed)
    result = vt.derivative_matrix(ac, fc, settings)
    assert result.matrix.tobytes() == reference.matrix.tobytes()


@pytest.mark.parametrize("alpha", [-10.0, 2.0, 20.0])
def test_ordinary_trim_keeps_stencil_and_jacobian_bits(alpha, monkeypatch):
    """Full-width interior and shifted stencils retain the original arithmetic."""
    samples = _record_solves(monkeypatch)
    target = 0.1
    result = vt.trim(
        _aircraft(), vt.FlightCondition(V_inf=30.0, alpha=math.radians(alpha)),
        vt.SolverSettings(solver_type="vlm", n_panels=6, n_chord=2),
        CL_target=target, pitch_control="flap", max_iterations=1,
    )
    center = samples[-5]
    lower = np.radians([-10.0, -30.0])
    upper = np.radians([20.0, 30.0])
    expected = np.empty((2, 2))
    for col in range(2):
        plus, minus = samples[-4 + 2 * col], samples[-3 + 2 * col]
        x = center[col]
        if x + 1e-4 > upper[col]:
            p, m = upper[col], upper[col] - 2e-4
        elif x - 1e-4 < lower[col]:
            p, m = lower[col] + 2e-4, lower[col]
        else:
            p, m = x + 1e-4, x - 1e-4
        assert plus[col] == p and minus[col] == m
        rp, rm = plus[2] - [target, 0.0], minus[2] - [target, 0.0]
        expected[:, col] = (rp - rm) / 2e-4
    assert np.asarray(result.jacobian).tobytes() == expected.tobytes()
