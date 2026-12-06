# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Pure pitch-rate derivatives at unloaded states with sideslip or bank.

The shortcut ``H_theta + H_z / (2 i k)`` holds only when the heave axis is
``cos(beta) L_0``. With sideslip, or banked in ground effect, the unloaded
state must give the same rate derivatives as a nearly unloaded state
(alpha 1e-6 deg), which uses the direct pure pitch-rate solve.

At a loaded mean state in free air the shortcut is exact and keeps the
loaded-mean-state wake terms. A small-amplitude time march of the pure
pitch-rate motion is an independent check of it.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import ventorum as vt


def _wing() -> vt.LiftingSurface:
    return vt.LiftingSurface(
        name="wing", semi_span=3.0, n_panels=8,
        sections=[vt.WingSection(y_frac=0.0, chord=1.0), vt.WingSection(y_frac=1.0, chord=1.0)],
    )


@pytest.mark.parametrize(
    "extra",
    [{"beta": math.radians(20.0)}, {"phi": math.radians(20.0), "h": 1.5}],
    ids=["sideslip", "banked_ground"],
)
def test_unloaded_rate_derivatives_have_no_jump(extra):
    """CL_q, Cm_q, CL_alpha_dot and Cm_alpha_dot are continuous at alpha = 0."""
    sett = vt.SolverSettings(n_chord=4)
    r0 = vt.dynamic_derivatives(_wing(), vt.FlightCondition(V_inf=30.0, alpha=0.0, **extra), sett, k=(0.05, 0.2))
    r1 = vt.dynamic_derivatives(
        _wing(), vt.FlightCondition(V_inf=30.0, alpha=math.radians(1e-6), **extra), sett, k=(0.05, 0.2),
    )
    for key in ("CL_q", "Cm_q", "CL_alpha_dot", "Cm_alpha_dot"):
        for i in range(2):
            assert r0.derivatives[key][i] == pytest.approx(r1.derivatives[key][i], rel=1e-4, abs=1e-8), key


def _loaded_free_air_case():
    wing = vt.LiftingSurface(
        name="wing", semi_span=3.0, n_panels=4,
        sections=[vt.WingSection(y_frac=0.0, chord=1.0), vt.WingSection(y_frac=1.0, chord=1.0)],
    )
    ac = vt.Aircraft(surfaces=[wing], ref_point=[0.25, 0.0, 0.0])
    cond = vt.FlightCondition(V_inf=25.0, alpha=math.radians(5.0))
    return ac, cond, vt.SolverSettings(n_panels=4, n_chord=4)


def test_loaded_free_air_q_is_continuous_at_k0():
    """At a loaded mean state in free air, C_q(k) tends to its k -> 0 value without a jump."""
    ac, cond, sett = _loaded_free_air_case()
    from ventorum.unsteady.derivatives import K_ZERO_PROBE

    res = vt.dynamic_derivatives(ac, cond, sett, k=(0.0, K_ZERO_PROBE, 2.0e-3))
    for key in ("CL_q", "Cm_q", "CL_alpha_dot", "Cm_alpha_dot"):
        k0 = res.k0[key]
        assert res.derivatives[key][0] == pytest.approx(k0, rel=1e-12)
        # The k -> 0 value is the value at the probe frequency of the same response.
        assert res.derivatives[key][1] == pytest.approx(k0, rel=1e-9, abs=1e-12), key
    for key in ("CL_q", "Cm_q"):
        assert res.derivatives[key][2] == pytest.approx(res.k0[key], rel=2e-3), key
    assert any("loaded mean state in free air" in n.lower() for n in res.notes)


def test_loaded_free_air_q_is_continuous_in_sideslip():
    """At a loaded free-air state, C_q and C_alpha_dot do not jump when beta leaves zero.

    In free air the combination scales the heave by cos(beta), so it also
    holds in sideslip. Before this, a sideslip of 1e-4 deg moved the state to
    the straight-wake direct solve, and CL_q jumped by about 1 %.
    """
    ac, _, sett = _loaded_free_air_case()
    res = {
        b: vt.dynamic_derivatives(
            ac, vt.FlightCondition(V_inf=25.0, alpha=math.radians(5.0), beta=math.radians(b)), sett, k=(0.0, 0.3),
        )
        for b in (0.0, 1.0e-3)
    }
    for key in ("CL_q", "Cm_q", "CL_alpha_dot", "Cm_alpha_dot"):
        for i in range(2):
            assert res[1.0e-3].derivatives[key][i] == pytest.approx(res[0.0].derivatives[key][i], rel=1e-6), key


@pytest.mark.slow
@pytest.mark.parametrize("beta_deg", [0.0, 10.0])
def test_loaded_free_air_q_matches_a_time_march(beta_deg):
    """C_q at a loaded free-air state agrees with a small-amplitude time march of the pure pitch-rate motion.

    The motion is pitch ``theta0 sin(omega t)`` with heave
    ``z = cos(beta) V theta0 (1 - cos(omega t)) / omega``, so the incidence
    stays constant (also in sideslip). The in-phase part of the load change gives ``C_q``. The
    straight-wake direct solve that this state used before differed from
    the march by 0.58 % in CL_q and 0.63 % in Cm_q on this mesh.
    """
    ac, _, sett = _loaded_free_air_case()
    cond = vt.FlightCondition(V_inf=25.0, alpha=math.radians(5.0), beta=math.radians(beta_deg))
    V, k = 25.0, 0.3
    cos_beta = math.cos(math.radians(beta_deg))
    res = vt.dynamic_derivatives(ac, cond, sett, k=[k])

    omega = 2.0 * k * V / 1.0
    th0 = math.radians(0.1)
    period = 2.0 * math.pi / omega
    n_steps = int(round(5.0 * period / 0.01))
    motion = {
        "pitch": lambda t: th0 * math.sin(omega * t),
        "z": lambda t: cos_beta * V * th0 * (1.0 - math.cos(omega * t)) / omega,
    }
    kw = dict(n_steps=n_steps, initial_wake="steady", initial_wake_length=60.0)
    moving = vt.time_response(ac, cond, sett, motion=motion, **kw)
    still = vt.time_response(ac, cond, sett, **kw)
    assert moving.dt == pytest.approx(0.01, rel=1e-12)

    t = np.asarray(moving.time)
    last = t >= t[-1] - 3.0 * period
    basis = np.column_stack([np.cos(omega * t[last]), np.sin(omega * t[last]), np.ones(int(last.sum()))])
    for name in ("CL", "Cm"):
        dy = np.asarray(getattr(moving, name)) - np.asarray(getattr(still, name))
        c_q_march = np.linalg.lstsq(basis, dy[last], rcond=None)[0][0] / (th0 * k)
        c_q = res.derivatives[f"{name}_q"][0]
        assert abs(c_q - c_q_march) <= 3.0e-3 * abs(c_q_march), (name, c_q, c_q_march)
