# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Moving control surfaces in the time march: baselines of the built deflections."""

from __future__ import annotations

import numpy as np

import ventorum as vt


def test_shared_control_name_keeps_each_built_deflection():
    """Two physical controls with one name and different built deflections.

    Regression: the time march kept one built deflection per (surface,
    name), the last one in the list, so an absolute command subtracted the
    wrong baseline on the strips of the other control. A zero command for
    both must give the history of the same wing built with neutral
    controls, independent of the names and of the list order.
    """
    import warnings

    settings = vt.SolverSettings(solver_type="vlm", n_panels=6, n_chord=8,
                                 spacing="uniform", chord_spacing="uniform")
    condition = vt.FlightCondition(V_inf=20.0, alpha=np.radians(3.0))

    def aircraft(names, deflections, reverse=False):
        controls = [vt.ControlSurface(names[0], 0.0, 0.3, 0.75, deflections[0]),
                    vt.ControlSurface(names[1], 0.6, 1.0, 0.75, deflections[1])]
        if reverse:
            controls.reverse()
        return vt.Aircraft(surfaces=[vt.LiftingSurface(
            semi_span=3.0, controls=controls,
            sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)])])

    built = (0.0, np.radians(4.0))
    zero = np.zeros(4)
    cases = {
        "shared": (aircraft(["flap", "flap"], built), {"flap": zero}),
        "reversed": (aircraft(["flap", "flap"], built, reverse=True), {"flap": zero}),
        "separate": (aircraft(["inner", "outer"], built), {"inner": zero, "outer": zero}),
        "neutral": (aircraft(["inner", "outer"], (0.0, 0.0)), None),
    }
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for key, (ac, controls) in cases.items():
            r = vt.time_response(ac, condition, settings, controls=controls, n_steps=3, dt=0.01)
            out[key] = np.concatenate([r.CL, r.Cm])
    for key in ("shared", "reversed", "separate"):
        np.testing.assert_allclose(out[key], out["neutral"], rtol=0, atol=1e-12, err_msg=key)


def test_free_flight_steady_imbalance_keeps_each_physical_control():
    """The steady imbalance of free flight with two controls of one name.

    Regression: the steady trim callback kept one built deflection per
    (surface name, control name), the last one in the list. A command equal
    to that deflection returned the steady loads of the built geometry,
    although the other physical control changed. The steady force then
    depended on the list order. It must equal the force of the same wing
    built with both controls at the commanded deflection.
    """
    import math
    import warnings

    settings = vt.SolverSettings(n_panels=4, n_chord=4, spacing="uniform", chord_spacing="uniform")
    condition = vt.FlightCondition(V_inf=20.0, alpha=math.radians(3.0))
    command = math.radians(4.0)

    def aircraft(deflections, reverse=False):
        controls = [vt.ControlSurface("flap", 0.0, 0.3, 0.75, deflections[0]),
                    vt.ControlSurface("flap", 0.6, 1.0, 0.75, deflections[1])]
        if reverse:
            controls.reverse()
        return vt.Aircraft(surfaces=[vt.LiftingSurface(
            semi_span=3.0, controls=controls,
            sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)])])

    cases = {
        "listed": aircraft((0.0, command)),
        "reversed": aircraft((0.0, command), reverse=True),
        "built": aircraft((command, command)),
    }
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for key, ac in cases.items():
            r = vt.free_flight(ac, condition, settings, mass=100.0, inertia=np.diag([20.0, 30.0, 40.0]),
                               gravity=0.0, dofs=(), n_steps=1, dt=0.01,
                               controls={"flap": np.full(2, command)})
            out[key] = np.concatenate([r.steady_force_imbalance_body, r.steady_moment_imbalance_body])
    for key in ("listed", "reversed"):
        np.testing.assert_allclose(out[key], out["built"], rtol=0, atol=1e-9, err_msg=key)
