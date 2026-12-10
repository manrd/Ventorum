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
