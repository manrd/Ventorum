"""Cross-check harmonic, time-domain, indicial, and free-flight responses."""

from dataclasses import replace

import numpy as np
import pytest

import ventorum as vt
from consistency_cases import CONFIGURATIONS, aircraft, condition, settings
from consistency_cases import cpu_float64  # noqa: F401

COEFFICIENTS = ("CL", "CY", "Cl", "Cm", "Cn")


@pytest.mark.slow
@pytest.mark.parametrize("configuration", CONFIGURATIONS)
@pytest.mark.parametrize("controls", ["none", "flap", "multiple"])
@pytest.mark.parametrize("height", [None, 0.15, 0.5])
def test_harmonic_zero_frequency_matches_steady(configuration, controls, height):
    """The ring steady limit matches the steady lattice at the same mean state."""
    ac, cond, st = aircraft(configuration, controls), condition(height), settings()
    response = vt.dynamic_derivatives(ac, cond, st, k=(0.0,), controls=ac.control_names())
    steady = vt.analyze(ac, cond, st).totals
    # Existing default ring closure/core comparison allows 5e-3 * max(|C|, 1).
    for name in ("CL", "Cm"):
        assert getattr(response, f"{name}0") == pytest.approx(
            getattr(steady, name), abs=5e-3 * max(abs(getattr(steady, name)), 1.0), rel=0.0,
        )
    step = 1e-4  # Alpha step [rad].
    plus = vt.analyze(ac, replace(cond, alpha=cond.alpha + step), st).totals
    minus = vt.analyze(ac, replace(cond, alpha=cond.alpha - step), st).totals
    for name in COEFFICIENTS:
        slope = (getattr(plus, name) - getattr(minus, name)) / (2 * step)
        assert response.k0[f"{name}_alpha"] == pytest.approx(slope, abs=5e-3 * max(abs(slope), 1.0), rel=0.0)
    if ac.control_names():
        derivative = vt.control_derivatives(ac, cond, st, step_deg=0.02, hinge_alpha=False)
        for control in ac.control_names():
            for name in COEFFICIENTS:
                slope = getattr(derivative.derivatives[control], name)
                assert response.H_delta[control][name][0] == pytest.approx(
                    slope, abs=5e-3 * max(abs(slope), 1.0), rel=0.0,
                )


@pytest.mark.parametrize("configuration", CONFIGURATIONS)
@pytest.mark.parametrize("height", [None, 0.5])
def test_frozen_free_flight_equals_prescribed_march(configuration, height):
    """Frozen dynamics retain the same motion [m, rad] and absolute controls [rad]."""
    ac, cond, st = aircraft(configuration, "multiple"), condition(height), settings()
    controls = {name: (lambda t: 0.01 * np.sin(8.0 * t)) for name in ac.control_names()}
    kwargs = dict(n_steps=5, controls=controls, motion={"pitch": lambda t: 0.001 * np.sin(5.0 * t)})
    prescribed = vt.time_response(ac, cond, st, **kwargs)
    frozen = vt.free_flight(ac, cond, st, mass=10.0, inertia=np.diag([2., 3., 4.]), dofs=(), **kwargs)
    for name in (*COEFFICIENTS, "CD"):
        # Same equations and state; only floating-point accumulation may differ.
        np.testing.assert_allclose(getattr(frozen, name), getattr(prescribed, name), atol=1e-11, rtol=1e-10)
    for name in ac.control_names():
        np.testing.assert_allclose(frozen.controls[name], prescribed.controls[name], atol=1e-15, rtol=0.0)


@pytest.mark.slow
@pytest.mark.parametrize("configuration", CONFIGURATIONS)
@pytest.mark.parametrize("controls", ["none", "multiple"])
@pytest.mark.parametrize("height", [None, 0.5])
def test_long_steady_march_matches_steady_lattice(configuration, controls, height):
    """A finite starting wake tends to the steady prescribed lattice solution."""
    ac, cond, st = aircraft(configuration, controls), condition(height), settings()
    steady = vt.analyze(ac, cond, st).totals
    response = vt.time_response(ac, cond, st, n_steps=160)
    # 2% of max(|C|, 0.1) allows finite wake truncation and default ring cores.
    for name in COEFFICIENTS:
        expected = getattr(steady, name)
        assert getattr(response, name)[-1] == pytest.approx(expected, abs=0.02 * max(abs(expected), 0.1), rel=0.0)


@pytest.mark.slow
@pytest.mark.parametrize("configuration", CONFIGURATIONS)
@pytest.mark.parametrize("control", ["flap", "elevator"])
@pytest.mark.parametrize("height", [None, 0.5])
def test_control_indicial_large_time_matches_steady(configuration, control, height):
    """A small control step tends to its central steady derivative [1/rad]."""
    if configuration == "C1" and control == "elevator":
        pytest.skip("C1 has no tail or elevator.")
    ac, cond, st = aircraft(configuration, "multiple"), condition(height), settings()
    response = vt.indicial_response(ac, cond, st, kind="control", control=control, s_end=60.0)
    independent = vt.control_derivatives(ac, cond, st, step_deg=0.02, controls=[control], hinge_alpha=False)
    for name in COEFFICIENTS:
        expected = getattr(independent.derivatives[control], name)
        # 5% allows the remaining wake transient at 60 semichords.
        assert getattr(response, name)[-1] == pytest.approx(expected, abs=0.05 * max(abs(expected), 0.1), rel=0.0)


@pytest.mark.slow
@pytest.mark.parametrize("configuration", ["C1", "C3"])
@pytest.mark.parametrize("height", [None, 0.5])
@pytest.mark.parametrize("kind", ["pitch", "control"])
def test_harmonic_against_sinusoidal_march(configuration, height, kind):
    """Fit the last cycle using the harmonic solver's exp(i omega t) convention."""
    ac = aircraft(configuration, "multiple", deflection=0.0)
    cond, st = condition(height, alpha=0.0), settings()
    k, amplitude = 0.5, 1e-4  # Reduced frequency [-], angle amplitude [rad].
    omega = 2 * k * cond.V_inf / ac.c_ref  # Angular frequency [rad/s].
    period = 2 * np.pi / omega  # Period [s].
    name = "flap" if configuration == "C1" else "elevator"
    harmonic = vt.dynamic_derivatives(ac, cond, st, k=(k,), controls=[name] if kind == "control" else ())
    kwargs = {"motion": {"pitch": lambda t: amplitude * np.sin(omega * t)}} if kind == "pitch" else {
        "controls": {name: lambda t: amplitude * np.sin(omega * t)},
    }
    response = vt.time_response(ac, cond, st, t_end=3 * period, **kwargs)
    mask = response.time >= 2 * period
    t = response.time[mask]
    basis = np.column_stack([np.ones_like(t), np.sin(omega * t), np.cos(omega * t)])
    for coefficient in ("CL", "Cm"):
        fit = np.linalg.lstsq(basis, getattr(response, coefficient)[mask], rcond=None)[0]
        measured = complex(fit[1], fit[2]) / amplitude
        expected = (harmonic.H_theta if kind == "pitch" else harmonic.H_delta[name])[coefficient][0]
        # 5% allows default convective time-step error and a finite transient.
        assert measured == pytest.approx(expected, abs=0.05 * max(abs(expected), 0.2), rel=0.0)


@pytest.mark.slow
@pytest.mark.parametrize("configuration", CONFIGURATIONS)
@pytest.mark.parametrize("height", [None, 0.5])
def test_slow_multiple_control_ramp_matches_steady(configuration, height):
    """A smooth ramp ends with zero control rate and approaches the steady state."""
    ac = aircraft(configuration, "multiple", deflection=0.0)
    cond, st = condition(height), settings()
    amplitude, duration = 1e-4, 3.0  # Deflection [rad] and ramp duration [s].
    controls = {name: (lambda t: amplitude * (1 - np.cos(np.pi * t / duration)) / 2)
                for name in ac.control_names()}
    moving = vt.time_response(ac, cond, st, t_end=duration, controls=controls)
    baseline = vt.time_response(ac, cond, st, t_end=duration)
    final_ac = ac.clone()
    for name in ac.control_names():
        final_ac.set_deflection(name, amplitude)
    final = vt.analyze(final_ac, cond, st).totals
    initial = vt.analyze(ac, cond, st).totals
    for name in COEFFICIENTS:
        expected = getattr(final, name) - getattr(initial, name)
        measured = getattr(moving, name)[-1] - getattr(baseline, name)[-1]
        # 5% response error plus 2e-6 coefficient floor for finite ramp history.
        assert measured == pytest.approx(expected, abs=2e-6 + 0.05 * abs(expected), rel=0.0)


@pytest.mark.slow
@pytest.mark.parametrize("configuration", ["C2", "C3"])
@pytest.mark.parametrize("height", [None, 0.5])
def test_trimmed_start_holds_short_free_flight(configuration, height):
    """Trim CL and Cm, balance steady force, then release heave and pitch."""
    ac, cond, st = aircraft(configuration, "multiple"), condition(height), settings()
    trim = vt.trim(ac, cond, st, CL_target=0.2, pitch_control="elevator")
    assert trim.converged
    cond = replace(cond, alpha=np.radians(trim.alpha_deg))
    common = dict(mass=10.0, inertia=np.diag([2., 3., 4.]), initial_wake="steady")
    probe = vt.free_flight(trim.aircraft, cond, st, dofs=(), n_steps=1, **common)
    force, moment = -probe.steady_force_imbalance_body, -probe.steady_moment_imbalance_body
    response = vt.free_flight(
        trim.aircraft, cond, st, dofs=("z", "pitch"), n_steps=8,
        thrust=lambda t: (force, moment), **common,
    )
    # Short steady-wake drift budget: 0.1 mm heave and 1e-4 rad pitch.
    assert np.max(np.abs(response.z)) <= 1e-4
    assert np.max(np.abs(response.pitch)) <= 1e-4


@pytest.mark.slow
@pytest.mark.parametrize("configuration", CONFIGURATIONS)
@pytest.mark.parametrize("controls", ["none", "multiple"])
@pytest.mark.parametrize("height", [None, 0.15, 0.5])
def test_alpha_indicial_limit_with_sideslip_and_bank(configuration, controls, height):
    """Compare the long-time onset step with its fixed-ground, fixed-axis steady solve."""
    ac = aircraft(configuration, controls)
    response = vt.indicial_response(
        ac, condition(height, beta=0.02, phi=0.01), settings(), kind="alpha", s_end=60.0,
    )
    # The reported steady map uses the same frozen ground plane and mean wind
    # axes as the onset step. A pitched aircraft is a different ground case.
    for name in (*COEFFICIENTS, "CD"):
        expected = response.steady[name]
        assert getattr(response, name)[-1] == pytest.approx(expected, abs=0.05 * max(abs(expected), 0.1), rel=0.0)


@pytest.mark.slow
@pytest.mark.parametrize("height", [None, 0.5])
def test_harmonic_mirror_with_controls_sideslip_and_bank(height):
    """Reflection preserves complex response phase and reverses lateral response signs."""
    ac = aircraft("C3", "multiple", lateral=0.02)
    mirror = aircraft("C3", "multiple", lateral=-0.02)
    cond = condition(height, beta=0.03, phi=0.02)
    first = vt.dynamic_derivatives(ac, cond, settings(), k=(0.0, 0.5), controls=ac.control_names())
    second = vt.dynamic_derivatives(
        mirror, replace(cond, beta=-cond.beta, phi=-cond.phi), settings(), k=(0.0, 0.5), controls=mirror.control_names(),
    )
    for name in (*COEFFICIENTS, "CD"):
        parity = -1 if name in ("CY", "Cl", "Cn") else 1
        # Reflection is exact. Allow differentiation and complex solve round-off.
        np.testing.assert_allclose(second.H_theta[name], parity * first.H_theta[name], atol=1e-7, rtol=1e-6)
        for control in ac.control_names():
            control_parity = -1 if control in ("aileron", "rudder") else 1
            np.testing.assert_allclose(second.H_delta[control][name],
                                       parity * control_parity * first.H_delta[control][name], atol=1e-7, rtol=1e-6)
