"""Test the low-speed vortex model in the lattice time march."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero.polar_table import PolarTable
from ventorum.geometry.lattice import build_lattice
from ventorum.unsteady.dynamic_stall import (
    GomanKhrabrov,
    ShengGalbraithCoton,
    _kirchhoff,
    _onset_side,
    _sheng_target,
    _StripCoupling,
    _vortex,
)
from ventorum.unsteady.gusts import one_minus_cosine
from ventorum.unsteady.timedomain import _TimeDomainStepper
from ventorum.viscous._strip_reads import _pack, read_strips


def _case(alpha=8.0, span=10.0, panels=5, chordwise=2, height=None):
    """Make a rectangular wing with a 1 m chord and a quarter-chord pivot."""
    wing = vt.LiftingSurface(
        name="wing", semi_span=span / 2, n_panels=panels, spacing="uniform",
        sections=[vt.WingSection(y, 1.0) for y in (0.0, 1.0)],
    )
    ac = vt.Aircraft(surfaces=[wing], ref_point=np.array([0.25, 0.0, 0.0]))
    ac.compute_reference_values()
    condition = vt.FlightCondition(V_inf=20.0, alpha=np.radians(alpha), h=height)
    settings = vt.SolverSettings(solver_type="vlm", n_chord=chordwise, chord_spacing="uniform")
    return ac, condition, settings


def _polar(moment=True):
    """Use a symmetric test polar with a lift peak at 14 deg."""
    angle = np.radians(np.arange(-45.0, 46.0))
    a = np.abs(angle)
    excess = np.maximum(a - np.radians(12), 0)
    cl = 6 * (a - excess) + 0.12 * np.tanh(40 * excess) - 1.2 * excess
    cm = -0.06 * np.sign(angle) * np.tanh(8 * excess)
    return vt.TabulatedAirfoil(
        alpha=angle, Cl_data=np.sign(angle) * cl, Cd_data=0.01 + 3 * excess**2,
        Cm_data=cm if moment else None,
    )


def _pitch(model, *, case=None, amplitude=10.0, moment=True, steps=80, cycles=1, k=0.10):
    """Pitch about the quarter chord with amplitude in deg and frequency k [-]."""
    case = case or _case(15, span=40)
    pitch = -np.radians(amplitude) * np.cos(2 * np.pi * np.arange(cycles * steps + 1) / steps)
    result = vt.time_response(
        *case, n_steps=cycles * steps, dt=np.pi / (case[1].V_inf * steps * k),
        initial_wake="steady", initial_wake_length=10.0, motion={"pitch": pitch}, polars=_polar(moment),
        dynamic_stall=model, store="strengths",
    )
    assert not any("did not converge" in note for note in result.trust_notes)
    return result


def test_parameters_and_vortex_lifetime():
    """Check Sheng et al. (2008), Table 1 and Eqs. 16 and 17."""
    model = ShengGalbraithCoton()
    assert model.alpha_ss == pytest.approx(np.radians(14.95))
    assert model.alpha_ds0 == pytest.approx(np.radians(18.73))
    assert model.t_alpha == 3.9 and model.r0 == 0.01
    assert model.t_f == 3.0
    for name in ("t_alpha", "r0", "alpha_ss", "alpha_ds0", "t_v", "t_vl", "t_r", "b1", "b2", "t_f"):
        for bad in (True, "a", np.nan, np.inf):
            with pytest.raises(ValueError, match=name):
                replace(model, **{name: bad})
    for name in ("t_alpha", "r0", "alpha_ss", "t_v", "t_vl", "t_r", "t_f"):
        with pytest.raises(ValueError, match=name):
            replace(model, **{name: 0})
    with pytest.raises(ValueError, match="alpha_ds0"):
        replace(model, alpha_ds0=model.alpha_ss / 2)
    with pytest.raises(ValueError, match="b1"):
        replace(model, b1=-1)
    with pytest.raises(ValueError, match="polars"):
        vt.time_response(*_case(), n_steps=1, dynamic_stall=model)
    with pytest.raises(ValueError, match="lattice"):
        vt.time_response(*_case()[:2], vt.SolverSettings(solver_type="panel3d"),
                         polars=_polar(), n_steps=1, dynamic_stall=model)
    age = np.array([-1, 0, model.t_v / 2, model.t_v, model.t_v + model.t_vl / 4,
                    model.t_v + model.t_vl / 2, model.t_v + model.t_vl])
    gain, arm = _vortex(age, model, np)
    np.testing.assert_allclose(gain, model.b1 * np.array([0, 0, 2**-0.75, 1, 0.5, 0, 0]), atol=1e-14)
    assert arm[3] == pytest.approx(2 * model.b2)
    assert arm[3] < 0


def test_frozen_onset_and_section_derivatives():
    """Check both signs of incidence and both Newton slopes in a vortex pulse."""
    polar = _polar()
    data = _pack([polar, polar], [[polar], [polar]])
    model = ShengGalbraithCoton()
    sign = np.array([-1.0, 1.0])
    ds = np.ones(2)
    old = np.radians(20.0) * sign
    # Last accepted shifted incidence lies on opposite sides of the trigger.
    shifted = sign * (model.alpha_ss + 1e-6 * sign)
    side = _onset_side(data, shifted, model, np)
    history = (None, np.full(2, 0.8), shifted, old, old, old, old, np.full(2, 0.7), side, -ds)

    def target(angle, previous, rate):
        cl, slope = read_strips(data, angle)[:2]
        return _sheng_target(data, angle, cl, slope, previous, model, ds, rate, np)

    for trial in (old - 0.05, old + 0.05):
        data["polar_zero"] = trial - old
        *_, age = target(trial, history, sign * 0.01)
        np.testing.assert_array_equal(age, [-1, 1])
    data["polar_zero"] = np.zeros(2)
    previous = (*history[:6], np.radians(16) * sign, history[7], sign, (model.t_v - 1) * ds)
    angle = np.radians(21.4) * sign
    for rate in (0.005, 0.02):
        result = target(angle, previous, sign * rate)
        lift, slope, x, delayed, drag, cm, dcm, lag, _, age = result
        w = -np.expm1(-1 / model.t_alpha)
        expected = previous[6] + w * (old - previous[6]) + (1 - w * model.t_alpha) * (angle - old)
        np.testing.assert_allclose(lag, expected, rtol=1e-13)
        shift = (model.alpha_ds0 - model.alpha_ss) * min(rate / model.r0, 1)
        np.testing.assert_allclose(delayed, lag - sign * shift, atol=1e-14)
        assert np.all(age == model.t_v)
        assert np.all((x >= 0) & (x <= 1))
        assert np.all(cm * sign < 0) and np.all(drag > 0)
        np.testing.assert_allclose([lift[0], cm[0]], [-lift[1], -cm[1]], atol=1e-13)
        eps = 1e-7
        left, right = [target(angle + h, previous, sign * rate) for h in (-eps, eps)]
        for derivative, index in ((slope, 0), (dcm, 5)):
            fd = (right[index] - left[index]) / (2 * eps)
            np.testing.assert_allclose(derivative, fd, rtol=1e-7, atol=1e-8)


def test_static_start_and_no_model_bits():
    """A wing that starts above stall must not shed a new vortex at rest."""
    case = _case(24, span=36)
    options = dict(n_steps=4, polars=_polar(), store="strengths", initial_wake="steady", initial_wake_length=10)
    ref = vt.time_response(*case, **options)
    explicit = vt.time_response(*case, **options, dynamic_stall=None)
    assert ref.to_dict() == explicit.to_dict()
    model = ShengGalbraithCoton()
    stalled = vt.time_response(*case, **options, dynamic_stall=model)
    # Bound strengths are final values. The oldest shed row holds step zero.
    for name in ("CL", "Cm"):
        np.testing.assert_allclose(getattr(stalled, name)[0], getattr(ref, name)[0], rtol=0, atol=1e-13)
    np.testing.assert_array_equal(stalled.gamma_wake[3:], ref.gamma_wake[3:])
    assert any("At most 0 strips" in n and "vortex" in n for n in stalled.trust_notes)
    for result in (
        vt.indicial_response(*_case(), kind="alpha", s_end=3, polars=vt.LinearAirfoil(), dynamic_stall=model),
        vt.time_response_batch(*_case(), cases=[{}], n_steps=2, n_jobs=1, polars=_polar(), dynamic_stall=model)[0],
    ):
        assert any("Sheng" in n and "uncalibrated" in n for n in result.trust_notes)


@pytest.mark.slow
def test_light_and_deep_pitch_loops():
    """Check the order of the loads in the NACA 0012 pitch regimes of McCroskey et al."""
    model = ShengGalbraithCoton()
    # Compare complete cycles after the starting transient in all three runs.
    light = _pitch(model, case=_case(12, span=40), amplitude=5, k=0.15, cycles=2)
    deep = _pitch(model, cycles=2)
    gk = _pitch(GomanKhrabrov(), cycles=2)
    assert deep.CL[-80:].max() > light.CL[-80:].max() > _polar().Cl_data.max()
    assert deep.Cm[-80:].min() < min(light.Cm[-80:].min(), gk.Cm[-80:].min())
    # The peak local Mach number stays far below 0.3 at 20 m/s.
    assert not any("local Mach" in n for n in deep.trust.warnings)
    for start in (0, 80):
        lift = deep.CL[start:start + 81]
        peak = np.argmax(lift)
        assert 15 - 10 * np.cos(2 * np.pi * peak / 80) > 14
        assert lift[30] > lift[50]
        assert lift[60] < lift[20]
        assert lift[80] > 0


@pytest.mark.slow
def test_vortex_lift_falls_towards_tip():
    """Check that the vortex part of the peak lift falls towards the tip.

    Piziali (1994), Fig. 45(a), shows inboard dynamic stall and attached
    flow near the tip. A wing without the vortex also unloads towards
    the tip. Thus compare with b1 = 0 to isolate the vortex part.
    """
    model = ShengGalbraithCoton(alpha_ss=np.radians(14.67), alpha_ds0=np.radians(17.81),
                               t_alpha=5.78, t_r=6.50, b1=0.50)
    case = _case(17.04, panels=10)
    on = _pitch(model, case=case, amplitude=4.05, k=0.038, steps=128)
    off = _pitch(replace(model, b1=0), case=case, amplitude=4.05, k=0.038, steps=128)
    lattice = build_lattice(case[0], case[2], collocation="vlm", n_chord=2)
    eta = np.abs(lattice.qc_mid[:, 1]) / 5
    vortex = on.strip_cl[1:].max(axis=0) - off.strip_cl[1:].max(axis=0)
    inboard = vortex[(eta > 0.4) & (eta < 0.6)].min()
    assert inboard > 1e-2
    assert vortex[eta > 0.9].max() < 0.25 * inboard


@pytest.mark.slow
@pytest.mark.parametrize("moment", [False, True])
def test_vortex_changes_lift_and_pitch_couple(moment):
    """Retain the vortex moment even if the polar has no moment column."""
    model = ShengGalbraithCoton()
    case = _case(15, span=40, chordwise=1 if not moment else 2)
    loads = _pitch(model, case=case, moment=moment)
    off = _pitch(replace(model, b1=0), case=case, moment=moment)
    assert (loads.CL - off.CL).max() > 1e-3
    assert (loads.Cm - off.Cm).min() < -1e-3
    assert np.max(np.abs(loads.gamma_wake - off.gamma_wake)) > 1e-3


def test_ground_table_and_free_air_warning():
    """Use the circulation column at the moving local height [m]."""
    polar = _polar()
    cl = np.array([1.1, 1.0])[None, None, :, None] * polar.Cl_data
    cl = np.repeat(cl, 2, axis=0)
    common = dict(
        Re=np.array([1e6, 2e6]), flap_deg=np.array([0.0]), h_over_c=np.array([0.5, 2.0]),
        alpha_deg=np.degrees(polar.alpha), Cd=0.01 + 0.02 * cl**2, Cm=-0.01 * cl,
    )
    case = _case(16, height=1)
    options = dict(n_steps=20, initial_wake="steady", dynamic_stall=ShengGalbraithCoton(),
                   motion={"pitch": np.linspace(0, 0.2, 21), "z": lambda t: 0.2 * t})
    runs = [vt.time_response(*case, **options, polars=PolarTable(Cl=c * cl, Cl_circulation=cl, **common))
            for c in (0.8, 1.0)]
    np.testing.assert_array_equal(runs[0].CL, runs[1].CL)
    assert np.isfinite(runs[0].Cm).all()
    assert any("free-air" in n and "ground" in n for n in runs[0].trust.warnings)
    assert not any("did not converge" in n for n in runs[0].trust_notes)


@pytest.mark.slow
def test_free_flight_replays_the_onset():
    """A gust takes the coupled system through onset with converged subiterations."""
    run = vt.free_flight(
        *_case(12, span=24), mass=1500, inertia=np.diag([3000, 3000, 3000]), dofs=("pitch",),
        initial_wake="steady", n_steps=60, polars=_polar(), dynamic_stall=ShengGalbraithCoton(),
        gust=one_minus_cosine(6.5, 20.0), coupling_tol=1e-9, max_subiterations=20,
    )
    assert run.n_steps == 60 and np.max(run.residuals) <= 1e-9
    assert np.max(run.subiterations) > 1
    assert any("vortex" in n and "At most 0 strips" not in n for n in run.trust_notes)
    assert not any("did not converge" in n for n in run.trust_notes)


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_restore_during_vortex(device):
    if device == "gpu" and not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    old = gpu.get_device()
    gpu.set_device(device)
    ac, fc, cfg = _case(12, span=40)
    lattice = build_lattice(ac, cfg, collocation="vlm", n_chord=2)
    march = _TimeDomainStepper.from_prescribed(
        lattice, fc, S_ref=ac.S_ref, b_ref=ac.b_ref, c_ref=ac.c_ref, ref_point=ac.ref_point,
        aircraft=ac, initial_wake="steady", polars=_polar(), dynamic_stall=ShengGalbraithCoton(),
        n_steps=30, theta=np.linspace(0, 0.35, 31), initial_wake_length=10,
    )
    try:
        previous = None
        lagged = False
        for _ in range(30):
            march.advance_prescribed()
            saved = march.save_state()
            age = saved.viscous[-1]
            if previous is not None and bool((age < 0).all()):
                x, target = saved.viscous[1], saved.viscous[-3]
                lagged |= bool(((target < previous[1]) & (x > target + 1e-5)).any())
            previous = saved.viscous
            if bool(((age > 0) & (age < 4)).any()):
                break
        else:
            pytest.fail("No vortex in the pitch ramp.")
        assert lagged
        if device == "gpu":
            assert all(v.is_cuda for v in saved.viscous)
        a = march.advance_prescribed()
        next_step = march.save_state()
        march.restore_state(saved)
        b = march.advance_prescribed()
        for left, right in zip(next_step.viscous, march.save_state().viscous, strict=True):
            assert bool((left == right).all())
        np.testing.assert_array_equal(a.strip_cl, b.strip_cl)
        np.testing.assert_array_equal(a.M_tot, b.M_tot)
    finally:
        march.release_gpu()
        gpu.set_device(old)


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("precision,tol", [("float64", 1e-12), ("float32", 1e-5)])
def test_vortex_gpu_parity(precision, tol):
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    old, saved = gpu.get_device(), gpu._precision
    try:
        gpu.set_device("cpu")
        ref = _pitch(ShengGalbraithCoton())
        gpu.set_device("gpu")
        gpu.set_precision(precision)
        result = _pitch(ShengGalbraithCoton())
        assert result.device == "gpu" and result.precision == precision
        for name in ("CL", "Cm", "CY", "CD", "Cl", "Cn", "strip_cl", "gamma_bound", "gamma_wake"):
            a = getattr(ref, name)
            assert np.max(np.abs(getattr(result, name) - a)) <= tol * max(1, np.max(np.abs(a))), name
    finally:
        gpu.set_device(old)
        gpu.set_precision(saved)


def test_vortex_feed_uses_lagged_attachment():
    """The vortex feed is B1 (f'' - f) V_x with the lagged attachment f''.

    See E. Dyachuk and A. Goude (2015), Energies 8, 1353-1372, Eq. 13.
    """
    polar = _polar()
    data = _pack([polar, polar], [[polar], [polar]])
    model = ShengGalbraithCoton()
    sign = np.array([-1.0, 1.0])
    ds = np.ones(2)
    old = np.radians(21.0) * sign
    # A pulse near its peak with a high lagged attachment.
    previous = (None, np.full(2, 0.9), old, old, old, old, np.radians(16) * sign,
                np.full(2, 0.8), sign, (model.t_v - 1) * ds)
    angle = np.radians(21.4) * sign
    cl, slope = read_strips(data, angle)[:2]
    *_, x, delayed, drag, cm, dcm, lag, _, age = _sheng_target(data, angle, cl, slope, previous, model, ds,
                                                            sign * 0.005, np)
    static = _kirchhoff(cl, slope, data["polar_slope"] * angle, data["polar_slope"], np)[0]
    polar_cl, polar_slope = read_strips(data, delayed)[:2]
    target = _kirchhoff(polar_cl, polar_slope, data["polar_slope"] * delayed, data["polar_slope"], np)[0]
    gain, arm = _vortex(age, model, np)
    normal = drag / np.sin(angle)
    np.testing.assert_allclose(normal, sign * gain * (x - static), rtol=1e-12)
    np.testing.assert_allclose(cm, arm * normal, rtol=1e-12)
    # The lagged state keeps the feed above the shifted target form.
    assert np.all(x - static > target - static + 0.05)
    np.testing.assert_allclose(x, target + (previous[1] - target) * np.exp(-ds / model.t_v), rtol=0, atol=1e-14)
    recovering = (None, np.full(2, 0.3), *previous[2:])
    recovery = _sheng_target(data, angle, cl, slope, recovering, model, ds, sign * 0.005, np)
    assert np.all(target > recovering[1])
    np.testing.assert_allclose(recovery[2], target + (recovering[1] - target) * np.exp(-ds / model.t_r),
                               rtol=0, atol=1e-14)


@pytest.mark.parametrize("t_f", [3.0, 1.5])
@pytest.mark.parametrize("recover", [False, True])
def test_separation_lag_before_onset(t_f, recover):
    """Check Dyachuk and Goude (2015), Eqs. 10 to 12, on both sides of zero lift."""
    polar = _polar()
    data = _pack([polar, polar], [[polar], [polar]])
    model = ShengGalbraithCoton(t_f=t_f)
    sign = np.array([-1.0, 1.0])
    ds = np.array([0.4, 1.0])
    old = np.radians(14.2) * sign
    old_x = np.full(2, 0.7 if recover else 0.98)
    old_target = np.full(2, 0.75 if recover else 0.95)
    history = (None, old_x, old, old, old, old, old, old_target, np.zeros(2), -np.ones(2))

    def evaluate(angle):
        cl, slope = read_strips(data, angle)[:2]
        return _sheng_target(data, angle, cl, slope, history, model, ds, np.zeros(2), np)

    angle = np.radians(14.6) * sign
    lift, slope, x, delayed, drag, cm, _, _, target, age = evaluate(angle)
    assert np.all(np.abs(delayed) < model.alpha_ss) and np.all(age < 0)
    assert np.all(drag == 0) and np.all(cm == 0)
    a0 = data["polar_slope"]
    expected = _kirchhoff(*read_strips(data, delayed)[:2], a0 * delayed, a0, np)[0]
    np.testing.assert_array_equal(target, expected)
    deficiency = ((old_target - old_x) * np.exp(-ds / t_f)
                  + (target - old_target) * np.exp(-ds / (2 * t_f)))
    np.testing.assert_allclose(x, target - deficiency, rtol=0, atol=1e-14)
    if recover:
        assert np.all((old_x < x) & (x < target))
    else:
        assert np.all((target < x) & (x < old_x))
    np.testing.assert_allclose(lift, a0 * angle * ((1 + np.sqrt(x)) / 2)**2, rtol=0, atol=1e-14)
    eps = 1e-7
    fd = (evaluate(angle + eps)[0] - evaluate(angle - eps)[0]) / (2 * eps)
    np.testing.assert_allclose(slope, fd, rtol=1e-7, atol=1e-8)


@pytest.mark.slow
def test_slow_ramp_converges_to_static_polar():
    """Reduce the pitch rate [rad per semichord time] through the static lift peak."""
    polar = _polar()
    data = _pack([polar], [[polar]])
    model = ShengGalbraithCoton()
    ds = np.ones(1)

    def ramp(steps):
        angles = np.linspace(np.radians(12), np.radians(16), steps + 1)
        previous = None
        errors = []
        for angle in angles:
            alpha = np.array([angle])
            cl, slope = read_strips(data, alpha)[:2]
            rate = (angles[1] - angles[0]) * ds
            lift, _, x, delayed, _, _, _, lag, target, age = _sheng_target(
                data, alpha, cl, slope, previous, model, ds, rate, np,
            )
            side = _onset_side(data, delayed, model, np)
            previous = (None, x, delayed, alpha, alpha, alpha, lag, target, side, age)
            errors.append(abs(lift[0] - cl[0]))
        assert age[0] > 0
        return max(errors)

    fast, medium, slow = map(ramp, (80, 320, 1280))
    assert 0 < slow < medium / 2 < fast / 4
    assert slow < 0.01 * polar.Cl_data.max()


def test_vortex_centre_of_pressure_moves_aft_only():
    """The arm grows to 2 B2 at t_v and holds until the pulse ends."""
    model = ShengGalbraithCoton()
    age = np.linspace(0, model.t_v + 0.5 * model.t_vl, 400)
    arm = _vortex(age, model, np)[1]
    assert np.all(np.diff(arm) <= 0)
    np.testing.assert_allclose(arm[age >= model.t_v], 2 * model.b2, rtol=1e-14)


@pytest.mark.parametrize("model", [ShengGalbraithCoton(alpha_ss=np.radians(13.5)), ShengGalbraithCoton()])
def test_attached_limit_matches_static_march(model):
    """Below stall, the model gives the polar march to round-off over the history."""
    case = _case(3, span=20)
    options = dict(n_steps=40, dt=0.01, initial_wake="steady", initial_wake_length=10.0,
                   motion={"pitch": np.radians(3) * np.sin(np.linspace(0, 2 * np.pi, 41))},
                   polars=_polar(), store="strengths")
    ref = vt.time_response(*case, **options)
    result = vt.time_response(*case, **options, dynamic_stall=model)
    for name in ("CL", "CD", "Cm", "strip_cl", "gamma_wake", "gamma_bound"):
        np.testing.assert_allclose(getattr(result, name), getattr(ref, name), rtol=0, atol=1e-12, err_msg=name)
    assert result.trust.score == ref.trust.score
    assert any("At most 0 strips" in n and "vortex" in n for n in result.trust_notes)


def test_one_pulse_per_cycle():
    """Each strip sheds at most one vortex per pitch cycle and rearms below the threshold."""
    ac, fc, cfg = _case(15, span=40)
    steps, k = 48, 0.10
    n = np.arange(2 * steps + 1)
    lattice = build_lattice(ac, cfg, collocation="vlm", n_chord=2)
    march = _TimeDomainStepper.from_prescribed(
        lattice, fc, S_ref=ac.S_ref, b_ref=ac.b_ref, c_ref=ac.c_ref, ref_point=ac.ref_point,
        aircraft=ac, initial_wake="steady", polars=_polar(), dynamic_stall=ShengGalbraithCoton(),
        n_steps=2 * steps, dt=np.pi / (fc.V_inf * steps * k), initial_wake_length=10,
        theta=-np.radians(10) * np.cos(2 * np.pi * n / steps),
    )
    ages = []
    try:
        for _ in range(2 * steps):
            march.advance_prescribed()
            ages.append(np.array(march.save_state().viscous[-1], dtype=float))
    finally:
        march.release_gpu()
    ages = np.array(ages)
    onsets = (ages[1:] > 0) & (ages[:-1] <= 0)
    for cycle in (slice(0, steps - 1), slice(steps - 1, None)):
        count = onsets[cycle].sum(axis=0)
        assert count.max() == 1
    assert onsets.sum(axis=0).max() == 2


@pytest.mark.slow
def test_negative_incidence_mirrors_the_march():
    """A mirrored pitch loop gives mirrored loads and a nose-up vortex couple."""
    model = ShengGalbraithCoton()
    positive = _pitch(model)
    negative = _pitch(model, case=_case(-15, span=40), amplitude=-10)
    off = _pitch(replace(model, b1=0), case=_case(-15, span=40), amplitude=-10)
    for name in ("CL", "Cm"):
        np.testing.assert_allclose(getattr(negative, name), -getattr(positive, name), rtol=0, atol=1e-9)
    assert (negative.CL - off.CL).min() < -1e-3
    assert (negative.Cm - off.Cm).max() > 1e-3


def test_late_onset_and_mach_warnings():
    """Warn when alpha_ss is far above the polar peak and above Mach 0.3 locally."""
    options = dict(n_steps=2, polars=_polar(), initial_wake="steady")
    default = vt.time_response(*_case(), **options, dynamic_stall=ShengGalbraithCoton())
    late = vt.time_response(*_case(), **options, dynamic_stall=ShengGalbraithCoton(alpha_ss=np.radians(15.5)))
    assert not any("alpha_ss" in n for n in default.trust.warnings)
    assert any("alpha_ss" in n and "peak" in n for n in late.trust.warnings)
    model = ShengGalbraithCoton()
    for mach, expected in ((0.29, False), (0.31, True)):
        coupling = SimpleNamespace(diagnostics=np.zeros((2, 6)), notes=[], model=model, mach=mach)
        notes = _StripCoupling.report(coupling, 1, False, False)
        assert any("local Mach" in n for n in notes) == expected


def test_local_mach_note_lowers_trust_above_limit(monkeypatch):
    """Apply the steady local-Mach penalty [-] at Mach 0.31 and not at 0.29."""
    from ventorum.core.trust import _compressibility_penalty
    from ventorum.unsteady import dynamic_stall
    from ventorum.unsteady.response import _add_viscous_notes

    model = ShengGalbraithCoton()
    for mach, lowered in ((0.29, False), (0.31, True)):
        coupling = SimpleNamespace(diagnostics=np.zeros((2, 6)), notes=[], model=model, mach=mach)
        notes = _StripCoupling.report(coupling, 1, False, False)
        trust = vt.TrustScore(score=0.9, rating="HIGH", factors={"numerical": 0.0}, warnings=[])
        _add_viscous_notes(trust, [], notes, None, mach)
        if lowered:
            penalty = _compressibility_penalty(mach)
            assert penalty > 0
            assert trust.factors["compressibility"] == penalty
            assert trust.score == pytest.approx(1.0 - penalty, abs=1e-15)
            assert trust.score < 0.9
        else:
            assert "compressibility" not in trust.factors
            assert trust.score == 0.9

    # The march passes its own peak local Mach number. At 20 m/s it is far
    # below 0.3, so a forced note gives no penalty.
    options = dict(n_steps=2, polars=_polar(), initial_wake="steady", dynamic_stall=model)
    reference = vt.time_response(*_case(), **options)
    report = dynamic_stall._StripCoupling.report

    def forced(self, last, ground, gpu):
        return [*report(self, last, ground, gpu), f"{dynamic_stall.LOCAL_MACH_NOTE} 0.31 is above 0.3."]

    monkeypatch.setattr(dynamic_stall._StripCoupling, "report", forced)
    result = vt.time_response(*_case(), **options)
    assert result.peak_local_mach < 0.3
    assert result.trust.score == reference.trust.score
