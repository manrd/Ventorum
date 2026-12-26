# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Section-mode hinge moment on swept, sideslipping and yawing strips (:func:`ventorum.hinge_moments`)."""

from __future__ import annotations

import math
import os

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.geometry.controls import flap_effectiveness, hinge_moment_derivatives

D2R = math.pi / 180.0
HINGE, DELTA = 0.75, 5.0 * D2R


def _wing(sweep=0.0, AR=8.0, taper=1.0, delta=DELTA):
    """Wing with a full-span flap: quarter-chord sweep [deg], mean chord 1 m, span AR [m]."""
    semi = 0.5 * AR
    cr, ct = 2.0 / (1.0 + taper), 2.0 * taper / (1.0 + taper)
    x_tip = 0.25 * cr + semi * math.tan(sweep * D2R) - 0.25 * ct
    sections = [vt.WingSection(0.0, cr, x_le=0.0), vt.WingSection(1.0, ct, x_le=x_tip)]
    flap = vt.ControlSurface(name="flap", eta_start=0.0, eta_end=1.0, hinge_x_c=HINGE, deflection=delta)
    return vt.LiftingSurface(name="wing", semi_span=semi, sections=sections, controls=[flap])


def _solve(wing, solver, alpha=4.0, beta=0.0, r=0.0, n=12):
    cond = vt.FlightCondition(V_inf=30.0, alpha=alpha * D2R, beta=beta * D2R, r=r)
    kw = dict(n_chord=1) if solver == "vlm" else dict(tolerance=1e-12)
    return vt.analyze(wing, cond, vt.SolverSettings(solver_type=solver, n_panels=n, **kw))


def _strip_values(result, cos_hinge=1.0, speed=None, lift_scale=1.0):
    """Hinge moment of each copy [N m]: thin-airfoil theory on the section in the plane normal to the span.

    *lift_scale* turns the lift angle of the result into that of the section-plane speed.
    """
    lat, cond = result.details["lattice"], result.condition
    alpha_eff = np.asarray(result.details["loads"].alpha_eff, float)
    ch_a, ch_d = hinge_moment_derivatives(HINGE)
    tau = flap_effectiveness(HINGE)
    speed = np.full(lat.n_strips, cond.V_inf) if speed is None else speed
    q = 0.5 * cond.rho * speed**2
    cf = (1.0 - HINGE) * lat.chord
    lift = lift_scale * (alpha_eff - lat.alpha_L0)  # the lift angle of the deflected section
    section = cos_hinge * ch_a * lift + cos_hinge**2 * (ch_d - tau * ch_a) * DELTA
    values = q * cf**2 * lat.width * section
    return {side: float(np.sum(values[lat.strip_is_right == right]))
            for side, right in (("right", True), ("left", False))}


def _moments(result):
    return {m.side: m.H for m in vt.hinge_moments(result)}


@pytest.mark.parametrize("solver", ["linear", "nonlinear", "vlm"])
def test_unswept_wing_keeps_the_thin_airfoil_value(solver):
    result = _solve(_wing(), solver)
    expected = _strip_values(result)
    for side, value in _moments(result).items():
        assert value == pytest.approx(expected[side], rel=1e-13)


@pytest.mark.parametrize("solver", ["linear", "vlm"])
def test_sideslip_uses_the_speed_in_the_section_plane(solver):
    # Rectangular wing: the flow along the span does not load the flap.
    beta = 15.0
    result = _solve(_wing(), solver, beta=beta)
    # The one-panel lattice gives its section angle on the whole onset speed: 1 / cos(beta) turns
    # it into that of the section-plane speed, which the lifting line gives already.
    scale = 1.0 / math.cos(beta * D2R) if solver == "vlm" else 1.0
    speed = np.full(result.details["lattice"].n_strips, result.condition.V_inf * math.cos(beta * D2R))
    expected = _strip_values(result, speed=speed, lift_scale=scale)
    for side, value in _moments(result).items():
        assert value == pytest.approx(expected[side], rel=1e-12)


@pytest.mark.parametrize("solver", ["linear", "nonlinear", "vlm"])
def test_swept_wing_takes_the_hinge_line_factors(solver):
    sweep, taper = 35.0, 0.4
    wing = _wing(sweep, AR=6.0, taper=taper)
    result = _solve(wing, solver)
    cr, ct = 2.0 / (1.0 + taper), 2.0 * taper / (1.0 + taper)
    slope = math.tan(sweep * D2R) + (HINGE - 0.25) * (ct - cr) / 3.0
    expected = _strip_values(result, cos_hinge=1.0 / math.hypot(1.0, slope))
    for side, value in _moments(result).items():
        assert value == pytest.approx(expected[side], rel=1e-12)


def test_yaw_rate_changes_the_two_sides():
    # With a yaw rate, each half sees its own onset speed at the strips.
    result = _solve(_wing(), "linear", r=0.5)
    lat, cond = result.details["lattice"], result.condition
    omega = np.array([0.0, 0.0, -cond.r])
    ref = result.details["ref_point"]
    ref = np.zeros(3) if ref is None else ref
    onset = cond.V_inf * np.array([math.cos(cond.alpha), 0.0, math.sin(cond.alpha)]) - np.cross(omega, lat.qc_mid - ref)
    plane = onset.copy()
    plane[:, 1] = 0.0
    expected = _strip_values(result, speed=np.linalg.norm(plane, axis=1))
    values = _moments(result)
    for side, value in values.items():
        assert value == pytest.approx(expected[side], rel=1e-12)
    assert abs(values["right"] / values["left"] - 1.0) > 0.05


@pytest.mark.parametrize("sweep", [30.0, 45.0])
def test_swept_hinge_moment_follows_the_chordwise_lattice(sweep):
    """A long wing: the section mode is near the chordwise lattice, and the former value was far from it.

    The lattice turns the flap about the swept hinge line. The section mode reads the angle as that of the
    streamwise section, so it gets the deflection times the cosine of the sweep.
    """
    cosine = math.cos(sweep * D2R)
    lattice = vt.analyze(_wing(sweep, AR=20.0), vt.FlightCondition(V_inf=30.0, alpha=6.0 * D2R),
                         vt.SolverSettings(solver_type="vlm", n_panels=16, n_chord=24))
    line = _solve(_wing(sweep, AR=20.0, delta=DELTA * cosine), "linear", alpha=6.0, n=16)
    expected = _moments(lattice)["right"]
    assert _moments(line)["right"] == pytest.approx(expected, rel=0.05)
    cond = line.condition
    former = _strip_values(line, speed=np.full(line.details["lattice"].n_strips, cond.V_inf))["right"]
    assert abs(former / expected - 1.0) > 0.2


def _need_gpu():
    if not gpu.available():
        pytest.skip(f"GPU pipeline unavailable: {gpu.unavailable_reason()}")
    if os.environ.get("VENTORUM_DEVICE", "").strip().lower() == "cpu":
        pytest.skip("VENTORUM_DEVICE=cpu selects CPU device.")


@pytest.fixture
def gpu_device():
    """Restore the device after a GPU test."""
    _need_gpu()
    old = gpu.get_device(), gpu._precision
    gpu.set_precision("float64")
    yield
    gpu.set_device(old[0])
    gpu.set_precision(old[1])


@pytest.mark.gpu
@pytest.mark.parametrize("solver", ["linear", "nonlinear", "vlm"])
def test_gpu_results_give_the_cpu_hinge_moment(gpu_device, solver):
    wing = _wing(30.0, taper=0.6)
    values = []
    for device in ("cpu", "gpu"):
        gpu.set_device(device)
        values.append(_moments(_solve(wing, solver, beta=10.0, r=0.2)))
    for side, value in values[0].items():
        assert values[1][side] == pytest.approx(value, rel=1e-9)
