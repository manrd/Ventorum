"""Test the low-speed vortex model in the lattice time march."""

from dataclasses import replace

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero.polar_table import PolarTable
from ventorum.geometry.lattice import build_lattice
from ventorum.unsteady.dynamic_stall import (
    GomanKhrabrov,
    ShengGalbraithCoton,
    _onset_side,
    _sheng_target,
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
    for name in ("t_alpha", "r0", "alpha_ss", "alpha_ds0", "t_v", "t_vl", "t_r", "b1", "b2"):
        for bad in (True, "a", np.nan, np.inf):
            with pytest.raises(ValueError, match=name):
                replace(model, **{name: bad})
    for name in ("t_alpha", "r0", "alpha_ss", "t_v", "t_vl", "t_r"):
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
    history = (None, np.full(2, 0.8), shifted, old, old, old, old, side, -ds)

    def target(angle, previous, rate):
        cl, slope = read_strips(data, angle)[:2]
        return _sheng_target(data, angle, cl, slope, previous, model, ds, rate, np)

    for trial in (old - 0.05, old + 0.05):
        data["polar_zero"] = trial - old
        *_, age = target(trial, history, sign * 0.01)
        np.testing.assert_array_equal(age, [-1, 1])
    data["polar_zero"] = np.zeros(2)
    previous = (*history[:6], np.radians(16) * sign, sign, (model.t_v - 1) * ds)
    angle = np.radians(21.4) * sign
    for rate in (0.005, 0.02):
        result = target(angle, previous, sign * rate)
        lift, slope, x, delayed, drag, cm, dcm, lag, age = result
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
    assert any("Mach" in n and "0.3" in n for n in deep.trust.warnings)
    for start in (0, 80):
        lift = deep.CL[start:start + 81]
        peak = np.argmax(lift)
        assert 15 - 10 * np.cos(2 * np.pi * peak / 80) > 14
        assert lift[30] > lift[50]
        assert lift[60] < lift[20]
        assert lift[80] > 0


@pytest.mark.slow
def test_finite_wing_unloads_towards_tip():
    """Check the spanwise trend of Piziali (1994), Fig. 45(a)."""
    model = ShengGalbraithCoton(alpha_ss=np.radians(14.67), alpha_ds0=np.radians(17.81),
                               t_alpha=5.78, t_r=6.50, b1=0.50)
    case = _case(17.04, panels=10)
    result = _pitch(model, case=case, amplitude=4.05, k=0.038, steps=128)
    lattice = build_lattice(case[0], case[2], collocation="vlm", n_chord=2)
    eta = np.abs(lattice.qc_mid[:, 1]) / 5
    peak = result.strip_cl[1:].max(axis=0)
    assert peak[eta > 0.9].max() < peak[(eta > 0.4) & (eta < 0.6)].min()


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
        for _ in range(30):
            march.advance_prescribed()
            saved = march.save_state()
            age = saved.viscous[-1]
            if bool(((age > 0) & (age < 4)).any()):
                break
        else:
            pytest.fail("No vortex in the pitch ramp.")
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
