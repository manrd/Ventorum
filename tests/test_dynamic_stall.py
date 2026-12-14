"""Analytic checks and closed-loop tests for unsteady strip coupling."""

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.geometry.lattice import build_lattice
from ventorum.unsteady import dynamic_stall
from ventorum.unsteady.dynamic_stall import GomanKhrabrov, _integrate, _kirchhoff
from ventorum.unsteady.timedomain import _TimeDomainStepper
from ventorum.viscous.alpha_correction import solve_viscous


def _case(alpha=12.0, *, chordwise=2, height=None, pivot=0.25):
    wing = vt.LiftingSurface(
        name="wing", semi_span=4.0, n_panels=4, spacing="uniform",
        sections=[vt.WingSection(y_frac=f, chord=1.0) for f in (0.0, 1.0)],
    )
    ac = vt.Aircraft(surfaces=[wing], ref_point=np.array([pivot, 0.0, 0.0]))
    ac.compute_reference_values()
    condition = vt.FlightCondition(V_inf=20.0, alpha=np.radians(alpha), h=height)
    settings = vt.SolverSettings(solver_type="vlm", n_chord=chordwise, chord_spacing="uniform")
    return ac, condition, settings


def _stall_polar(moment=None):
    # A rounded static peak at 12 deg with mild trailing-edge separation.
    a = np.radians(np.linspace(-40, 40, 161))
    d = np.maximum(np.abs(a) - np.radians(8), 0.0)
    width = np.radians(4)
    drop = np.minimum(d, width)
    cl = np.sign(a) * (2 * np.pi * (np.abs(a) - d + drop - 0.5 * drop**2 / width) - (d - drop))
    return vt.TabulatedAirfoil(
        name="Smooth stall", alpha=a, Cl_data=cl, Cd_data=0.01 + 0.03 * cl**2,
        Cm_data=None if moment is None else np.full_like(a, moment),
    )


def test_goman_khrabrov_step_and_sinusoid():
    """Compare with the continuous solutions including the initial transient."""
    tau = np.array([0.07, 0.18])
    dt = 0.002
    w = 13.0
    step = np.ones(2)
    sine = np.full(2, 0.5)
    for i in range(200):
        step = _integrate(step, dt / tau, lambda f: np.full_like(f, 0.2), np)
        sine = _integrate(sine, dt / tau, lambda f, i=i: 0.5 + 0.3 * np.sin(w * dt * (i + f)), np)
        t = (i + 1) * dt
        decay = np.exp(-t / tau)
        expected = 0.5 + 0.3 * (np.sin(w * t) - w * tau * (np.cos(w * t) - decay)) / (1 + (w * tau)**2)
        np.testing.assert_allclose(step, 0.2 + 0.8 * decay, rtol=0, atol=1e-13)
        np.testing.assert_allclose(sine, expected, rtol=0, atol=1e-13)


def test_kirchhoff_inversion_and_derivative():
    """Recover known attachment on both sides of zero lift and enforce its bounds."""
    linear = np.array([-1.0, 1.0, 1.0, 1.0, 0.0])
    ratio = np.array([0.64, 0.81, 0.05, 1.25, 1.0])
    cl = ratio * linear
    state, slope = _kirchhoff(cl, np.zeros(5), linear, np.ones(5), np)
    np.testing.assert_allclose(state, [0.36, 0.64, 0, 1, 1], atol=1e-14)
    np.testing.assert_allclose(slope, [0.96, -1.44, 0, 0, 0], atol=1e-14)


def test_delay_sign_raises_attachment_on_the_upstroke(monkeypatch):
    """Delay separation when the angle increases and reattachment when it decreases."""
    a = np.radians(np.linspace(-40, 40, 161))
    polar = _stall_polar()
    data = {"polar_slope": 2 * np.pi, "polar_zero": 0.0, "lo": a[0], "hi": a[-1]}

    def read(_, angle, xp):
        lift = np.interp(angle, a, polar.Cl_data)
        slope = np.interp(angle, a, np.gradient(polar.Cl_data, a))
        return lift, slope

    alpha = np.radians([14.0])
    static_lift, static_slope = read(None, alpha, np)
    static_state = _kirchhoff(static_lift, static_slope, 2 * np.pi * alpha, 2 * np.pi, np)[0]
    model = GomanKhrabrov(tau1=0.0, tau2=9.0)
    ds = np.array([0.1])
    states = {}
    monkeypatch.setattr(dynamic_stall, "read_strips", read)
    for sign in (1.0, -1.0):
        previous = (None, static_state, alpha, alpha, alpha)
        rate = sign * np.radians([0.05])
        lift, _, state, delayed = dynamic_stall._dynamic_target(
            data, alpha, static_lift, static_slope, previous, model, ds, rate, np,
        )
        assert sign * (alpha - delayed)[0] > 0
        states[sign] = (state[0], lift[0])
    assert states[1.0][0] > static_state[0] > states[-1.0][0]
    assert states[1.0][1] > static_lift[0] > states[-1.0][1]


def test_parameters_and_inputs():
    assert GomanKhrabrov() == GomanKhrabrov(tau1=1.04, tau2=9.0)
    for bad in (-1, np.nan, np.inf, True, "9"):
        for key in ("tau1", "tau2"):
            with pytest.raises(ValueError, match=key):
                GomanKhrabrov(**{key: bad})
    with pytest.raises(ValueError, match="polars"):
        vt.time_response(*_case(), n_steps=2, dynamic_stall=GomanKhrabrov())
    with pytest.raises(ValueError, match="dynamic_stall"):
        vt.time_response(*_case(), n_steps=2, polars=_stall_polar(), dynamic_stall="unknown")


@pytest.fixture(params=["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def device(request):
    if request.param == "gpu" and not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    old, precision = gpu.get_device(), gpu._precision
    try:
        gpu.set_device(request.param)
        gpu.set_precision("float64")
        yield request.param
    finally:
        gpu.set_device(old)
        gpu.set_precision(precision)


def test_attached_identity_and_default_bits(device):
    case = _case(4)
    kw = dict(n_steps=12, motion={"pitch": lambda t: 0.025 * np.sin(18 * t)}, initial_wake="steady", store="strengths")
    ref = vt.time_response(*case, **kw)
    explicit = vt.time_response(*case, **kw, dynamic_stall=None, polars=None)
    coupled = vt.time_response(*case, **kw, dynamic_stall=GomanKhrabrov(), polars=vt.LinearAirfoil())
    assert coupled.device == ref.device == device
    for key in ("CL", "CD", "CY", "Cl", "Cm", "Cn", "strip_cl", "gamma_bound", "gamma_wake"):
        np.testing.assert_array_equal(getattr(explicit, key), getattr(ref, key))
        np.testing.assert_allclose(getattr(coupled, key), getattr(ref, key), rtol=0, atol=1e-10)


def _stepper(case, **kwargs):
    ac, fc, cfg = case
    lattice = build_lattice(ac, cfg, collocation="vlm", n_chord=cfg.n_chord)
    return _TimeDomainStepper.from_prescribed(
        lattice, fc, S_ref=ac.S_ref, b_ref=ac.b_ref, c_ref=ac.c_ref, ref_point=ac.ref_point,
        aircraft=ac, initial_wake="steady", polars=_stall_polar(), dynamic_stall=GomanKhrabrov(), **kwargs,
    )


def test_restore_replays_stall_and_shedding(device):
    stepper = _stepper(_case(14), n_steps=8, theta=lambda t: 0.04 * np.sin(16 * t))
    try:
        assert stepper.device == device
        for _ in range(4):
            stepper.advance_prescribed()
        saved = stepper.save_state()
        a = stepper.advance_prescribed()
        state = stepper.save_state()
        assert state.viscous is not None
        assert bool((saved.viscous[1] != state.viscous[1]).any())
        if device == "gpu":
            assert state.viscous[1].is_cuda
        if device == "gpu":
            gpu.release()
        stepper.restore_state(saved)
        b = stepper.advance_prescribed()
        for left, right in zip(state.viscous, stepper.save_state().viscous):
            assert bool((left == right).all())
        for key in ("F_tot", "M_tot", "strip_cl"):
            np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
        gamma = stepper.gamma_bound().copy()
        stepper.advance_prescribed()
        np.testing.assert_array_equal(stepper.gamma_wake()[0], gamma[stepper.te_idx])
    finally:
        stepper.release_gpu()


def test_section_loads_and_two_mode_correction():
    """A single panel needs a lumped couple. Two modes redistribute circulation."""
    for nc in (1, 3):
        case = _case(0, chordwise=nc)
        kw = dict(n_steps=2, initial_wake="steady", store="strengths")
        ref = vt.time_response(*case, **kw, polars=vt.LinearAirfoil())
        polar = vt.LinearAirfoil(Cd0=0.012, Cm0=-0.03)
        result = vt.time_response(*case, **kw, polars=polar, profile_drag=True)
        assert result.CD[0] - ref.CD[0] == pytest.approx(0.012, abs=1e-5)
        if nc == 1:
            np.testing.assert_allclose(result.Cm, -0.03, atol=1e-12)
        else:
            assert result.Cm[0] < -0.02
            assert np.max(np.abs(result.gamma_bound - ref.gamma_bound)) > 0.01


@pytest.mark.slow
@pytest.mark.parametrize("model", [None, GomanKhrabrov(0, 0), GomanKhrabrov()])
def test_slow_ramp_through_steady_peak(model):
    """Compare a pitch ramp with steady V1, including the peak from the sweep."""
    polar = _stall_polar()
    ac, fc, cfg = _case(9, chordwise=1)
    angles = np.arange(9, 20)
    sweep = solve_viscous(ac, [_case(a)[1] for a in angles], cfg, polar, model="vlm")
    cl = np.array([s.totals.CL for s in sweep])
    peak = int(np.argmax(cl))
    assert 0 < peak < len(angles) - 1 and all(s.converged for s in sweep[:peak + 1])
    # omega = pi / (2 * duration), k = omega c / (2 V) < 0.005.
    stride = 40
    steps = stride * peak
    dt = 1 / fc.V_inf
    assert np.pi / (4 * steps * dt * fc.V_inf) <= 0.005
    pitch = np.linspace(0, np.radians(angles[peak] - angles[0]), steps + 1)
    result = vt.time_response(ac, fc, cfg, n_steps=steps, dt=dt, motion={"pitch": pitch},
                              initial_wake="steady", polars=polar, dynamic_stall=model)
    np.testing.assert_allclose(result.CL[::stride], cl[:peak + 1], rtol=0.01, atol=0)
    assert not any("did not converge" in n for n in result.notes)


@pytest.mark.slow
@pytest.mark.parametrize("mean,amplitude", [(4, 11.5), (10, 7)])
def test_oscillating_wing_hysteresis(mean, amplitude):
    """Test signed loop area, peak lift and attachment on both strokes."""
    case = _case(mean, pivot=1.0)
    period = 128
    phase = np.arange(2 * period + 1) * (2 * np.pi / period)
    pitch = -np.radians(amplitude) * np.cos(phase)
    stepper = _stepper(case, n_steps=2 * period, theta=pitch)
    try:
        cl, attached = [], []
        for _ in phase:
            cl.append(stepper.advance_prescribed().CL)
            attached.append(float(stepper.save_state().viscous[1].mean()))
        notes = " ".join(stepper.viscous_notes(2 * period))
    finally:
        stepper.release_gpu()
    cycle = np.array(cl[-period:])
    angle = pitch[-period:]
    # Positive signed area means counterclockwise in the (alpha, CL) plane.
    # Past the static peak, delayed separation keeps the upstroke lift above
    # the downstroke lift: the stall lobe is clockwise. In attached flow,
    # the wake lag puts the upstroke below the downstroke: that lobe is
    # counterclockwise. The 10 deg mean case has mostly the stall lobe.
    if mean == 10:
        assert np.sum(angle * np.roll(cycle, -1) - cycle * np.roll(angle, -1)) < 0
    # Compare the two strokes of the last cycle at the same angle [deg].
    up = period + np.arange(1, period // 2)
    down = 3 * period - up
    np.testing.assert_allclose(pitch[up], pitch[down], rtol=0, atol=1e-12)
    degrees = mean + np.degrees(pitch[up])
    lift_excess = np.array(cl)[up] - np.array(cl)[down]
    # The static polar leaves its linear part at 8 deg. On the downstroke
    # the delayed angle is above the geometric angle, so the strokes cross
    # slightly below 8 deg. Check the attached lobe below 7 deg.
    assert np.all(lift_excess[degrees > 12.0] > 0)
    assert np.all(lift_excess[degrees < 7.0] < 0)
    steady = solve_viscous(case[0], [_case(a)[1] for a in range(-8, 18)], case[2], _stall_polar(), model="vlm")
    assert np.degrees(stepper.viscous_alpha[-period:].max()) > 12.0
    assert max(cycle) > max(r.totals.CL for r in steady)
    assert attached[-period // 4 - 1] < attached[-3 * period // 4 - 1]
    assert "peak dynamic overshoot" in notes and "uncalibrated" in notes
    assert "did not converge" not in notes
    assert "outside" not in notes


def test_initial_equilibrium_and_moving_flap():
    """Start at static equilibrium and use the instantaneous flap angle."""
    ac, cond, cfg = _case(6, chordwise=4)
    ac.surfaces[0].controls = [vt.ControlSurface("flap", 0.0, 1.0, 0.75, 0.0)]
    kw = dict(n_steps=6, initial_wake="steady", controls={"flap": np.linspace(0, 0.1, 7)},
              motion={"pitch": np.full(7, 0.1)}, polars=_stall_polar(), store="strengths")
    static = vt.time_response(ac, cond, cfg, **kw)
    dynamic = vt.time_response(ac, cond, cfg, **kw, dynamic_stall=GomanKhrabrov())
    np.testing.assert_allclose(dynamic.strip_cl[0], static.strip_cl[0], atol=1e-12, rtol=1e-12)
    assert abs(dynamic.CL[-1] - static.CL[-1]) > 1e-4
    assert not any("outside" in note and "polar" in note for note in dynamic.notes)


def test_ground_and_range_warnings():
    result = vt.time_response(*_case(15, height=1.0), n_steps=5, initial_wake="steady",
                              motion={"z": lambda t: 0.1 * t}, polars=_stall_polar(), dynamic_stall=GomanKhrabrov())
    assert any("free-air" in note and "ground" in note for note in result.notes)
    a = np.radians([-1, 0, 1])
    clipped = vt.TabulatedAirfoil(name="short", alpha=a, Cl_data=6 * a, Cd_data=0 * a)
    result = vt.time_response(*_case(6), n_steps=2, polars=clipped)
    assert any("outside" in note and "polar" in note for note in result.notes)


def test_change_of_source_moment_data():
    """A change of local speed can change the number of available modes."""
    ac, cond, cfg = _case(5)
    for section in ac.surfaces[0].sections:
        section.airfoil = vt.LinearAirfoil(name="NACA0012")

    class Source:
        def polar(self, section, Re, alphas_deg, *, flap):
            return _stall_polar(-0.03 if Re > 1.4e6 else None)

    def gust(points, t):
        return np.broadcast_to([2.0 if 0.02 < t < 0.08 else 0.0, 0.0, 0.0], points.shape)

    result = vt.time_response(ac, cond, cfg, n_steps=5, polars=Source(), gust=gust,
                              dynamic_stall=GomanKhrabrov(0, 1))
    assert np.all(np.isfinite(result.CL))
    assert result.Cm[1] < result.Cm[0] - 0.01
    assert not any("did not converge" in n for n in result.notes)


@pytest.mark.gpu
@pytest.mark.parametrize("precision,tol", [("float64", 1e-12), ("float32", 1e-5)])
def test_gpu_stall_parity(precision, tol):
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    old, prec = gpu.get_device(), gpu._precision
    try:
        case = _case(13, chordwise=3)
        kw = dict(n_steps=12, initial_wake="steady", motion={"pitch": lambda t: 0.06 * np.sin(17 * t)},
                  store="strengths", polars=_stall_polar(-0.025), dynamic_stall=GomanKhrabrov())
        gpu.set_device("cpu")
        cpu = vt.time_response(*case, **kw)
        gpu.set_device("gpu")
        gpu.set_precision(precision)
        cuda = vt.time_response(*case, **kw)
        assert cuda.device == "gpu" and cuda.precision == precision
        assert any("CPU" in note and "polar" in note for note in cuda.notes)
        for key in ("CL", "CD", "CY", "Cl", "Cm", "Cn", "strip_cl", "gamma_bound", "gamma_wake"):
            ref = getattr(cpu, key)
            assert np.max(np.abs(getattr(cuda, key) - ref)) <= tol * max(1.0, np.max(np.abs(ref))), key
    finally:
        gpu.set_device(old)
        gpu.set_precision(prec)
