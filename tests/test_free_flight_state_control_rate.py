# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""The first-step rate of a state-dependent control includes the change through the motion.

A flap command 2 z(t) with z(t) = 0.1 t m gives the same deflections as
the command 0.2 t rad, so both runs must give the same flap rates and
loads. Before the fix, the first rate of the state-dependent command was
0 rad/s (the state was held fixed in the difference).
"""

from __future__ import annotations

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu


@pytest.fixture
def cpu():
    old = gpu.get_device()
    gpu.set_device("cpu")
    yield
    gpu.set_device(old)


def _run(controls, dofs):
    wing = vt.LiftingSurface(
        name="wing", semi_span=3.0, n_panels=4,
        sections=[vt.WingSection(y_frac=0.0, chord=1.0), vt.WingSection(y_frac=1.0, chord=1.0)],
        controls=[vt.ControlSurface(name="flap", eta_start=0.0, eta_end=1.0, hinge_x_c=0.75, deflection=0.0)],
    )
    settings = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=8, chord_spacing="uniform")
    condition = vt.FlightCondition(V_inf=25.0, rho=1.225, alpha=0.0)
    return vt.free_flight(
        wing, condition, settings, mass=400.0, inertia=np.diag([80.0, 120.0, 180.0]),
        n_steps=3, dt=0.005, dofs=dofs, motion={"z": lambda t: 0.1 * t}, controls=controls,
    )


@pytest.mark.parametrize("dofs", [(), ("x",)])
def test_state_control_rate_matches_the_equivalent_time_control(cpu, dofs):
    by_time = _run({"flap": lambda t: 0.2 * t}, dofs)
    by_state = _run({"flap": lambda t, state: 2.0 * state.z}, dofs)
    np.testing.assert_allclose(by_state.controls["flap"], by_time.controls["flap"], atol=1e-15)
    np.testing.assert_allclose(by_state.controls_dot["flap"][0], 0.2, rtol=1e-6)
    np.testing.assert_allclose(by_state.CL, by_time.CL, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(by_state.Cm, by_time.Cm, rtol=1e-6, atol=1e-9)


def test_law_that_reads_its_own_control_has_no_spurious_rate(cpu):
    # A time-independent command with no body motion: its first rate is 0.
    res = _run_static({"flap": lambda t, state: 0.01 + 0.5 * state.controls["flap"]})
    assert abs(res.controls_dot["flap"][0]) < 1e-6
    assert abs(res.CL[0]) < 0.1


@pytest.mark.parametrize("dofs", [(), ("x",)])
def test_velocity_feedback_includes_the_prescribed_acceleration(cpu, dofs):
    by_time = _run_quad({"flap": lambda t: 0.2 * t}, dofs)
    by_state = _run_quad({"flap": lambda t, state: 2.0 * state.z_dot}, dofs)
    np.testing.assert_allclose(by_state.controls_dot["flap"][0], 0.2, rtol=1e-4)
    np.testing.assert_allclose(by_state.CL, by_time.CL, rtol=1e-4, atol=1e-7)


def _wing_and_settings():
    wing = vt.LiftingSurface(
        name="wing", semi_span=3.0, n_panels=4,
        sections=[vt.WingSection(y_frac=0.0, chord=1.0), vt.WingSection(y_frac=1.0, chord=1.0)],
        controls=[vt.ControlSurface(name="flap", eta_start=0.0, eta_end=1.0, hinge_x_c=0.75, deflection=0.0)],
    )
    return wing, vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=8, chord_spacing="uniform")


def _run_static(controls):
    wing, settings = _wing_and_settings()
    return vt.free_flight(wing, vt.FlightCondition(V_inf=25.0, rho=1.225, alpha=0.0), settings,
                          mass=400.0, inertia=np.diag([80.0, 120.0, 180.0]), n_steps=3, dt=0.005,
                          dofs=(), controls=controls)


def _run_quad(controls, dofs):
    wing, settings = _wing_and_settings()
    return vt.free_flight(wing, vt.FlightCondition(V_inf=25.0, rho=1.225, alpha=0.0), settings,
                          mass=400.0, inertia=np.diag([80.0, 120.0, 180.0]), n_steps=3, dt=0.005,
                          dofs=dofs, motion={"z": lambda t: 0.05 * t * t}, controls=controls)


def test_state_law_that_reads_a_time_control_gets_its_rate(cpu):
    wing = vt.LiftingSurface(
        name="wing", semi_span=3.0, n_panels=4,
        sections=[vt.WingSection(y_frac=0.0, chord=1.0), vt.WingSection(y_frac=1.0, chord=1.0)],
        controls=[vt.ControlSurface(name="elev", eta_start=0.0, eta_end=0.5, hinge_x_c=0.75, deflection=0.0),
                  vt.ControlSurface(name="flap", eta_start=0.5, eta_end=1.0, hinge_x_c=0.75, deflection=0.0)],
    )
    settings = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=8, chord_spacing="uniform")
    cond = vt.FlightCondition(V_inf=25.0, rho=1.225, alpha=0.0)
    kw = dict(mass=400.0, inertia=np.diag([80.0, 120.0, 180.0]), n_steps=3, dt=0.005, dofs=())
    by_time = vt.free_flight(wing, cond, settings, controls={"elev": lambda t: 0.1 * t, "flap": lambda t: 0.2 * t},
                             **kw)
    by_state = vt.free_flight(wing, cond, settings,
                              controls={"elev": lambda t: 0.1 * t,
                                        "flap": lambda t, st: 2.0 * st.controls["elev"]}, **kw)
    np.testing.assert_allclose(by_state.controls_dot["flap"][0], 0.2, rtol=1e-4)
    np.testing.assert_allclose(by_state.CL, by_time.CL, rtol=1e-4, atol=1e-7)
