# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Unsteady strip coupling with a flap that moves on a wing with a mean line.

The section relation needs the zero-lift angle of the section without the flap.
A lattice that is built without a deflection has no separate normals of this
section. When a command then turns the flap, the coupling must take the normals
of the build, or it reads the camber as a part of the flap.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero.polar_table import PolarTable
from ventorum.geometry.controls import flap_effectiveness
from ventorum.unsteady.dynamic_stall import GomanKhrabrov
from ventorum.viscous import _strip_reads
from ventorum.viscous.alpha_correction import solve_viscous

HINGE = 0.75
SETTINGS = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=4)


@pytest.fixture(autouse=True)
def device(request):
    """Use the CPU, or the device that the test asks for."""
    name = getattr(request, "param", "cpu")
    if name == "gpu" and not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    previous, precision = gpu.get_device(), gpu._precision
    gpu.set_device(name)
    gpu.set_precision("float64")
    yield name
    gpu.set_device(previous)
    gpu.set_precision(precision)


def _wing(built_deg, shape="4402", span=(0.0, 1.0)):
    """Return a wing of aspect ratio 6 with the control ``flap`` at *built_deg* [deg]."""
    flap = vt.ControlSurface(name="flap", eta_start=span[0], eta_end=span[1], hinge_x_c=HINGE,
                             deflection=math.radians(built_deg))
    airfoil = vt.LinearAirfoil(alpha_L0=math.radians(-4.0))
    wing = vt.LiftingSurface(name="wing", semi_span=3.0, controls=[flap], sections=[
        vt.WingSection(eta, 1.0, airfoil=airfoil, shape=shape) for eta in (0.0, 1.0)])
    aircraft = vt.Aircraft(surfaces=[wing], ref_point=np.array([0.25, 0.0, 0.0]))
    aircraft.compute_reference_values()
    return aircraft


def _case(h):
    return vt.FlightCondition(V_inf=30.0, alpha=math.radians(3.0), h=h)


def _polar(kind):
    """Return a polar with 95 % of the thin-airfoil slope: linear, a table with flap and height axes, or one of its polars."""
    if kind == "linear":
        return vt.LinearAirfoil(a0=5.97, alpha_L0=math.radians(-4.14), Cd0=0.01, Cm0=-0.1)
    angles, flaps, heights = np.arange(-12.0, 16.1, 1.0), np.array([0.0, 4.0, 8.0]), np.array([0.3, 0.6, 1.2])
    shift = flap_effectiveness(HINGE) * np.radians(flaps)[:, None, None]
    lift = 5.97 * (np.radians(angles) + math.radians(4.14) + shift) * (1.0 + 0.08 / heights[:, None])
    moment = np.broadcast_to(-0.1 - 0.6 * np.radians(flaps)[:, None, None], lift.shape)
    both = lambda values: np.stack([values, values])  # noqa: E731
    table = PolarTable(Re=np.array([1e4, 1e9]), flap_deg=flaps, alpha_deg=angles, h_over_c=heights, Cl=both(lift),
                       Cd=np.full((2, *lift.shape), 0.01), Cm=both(moment), Cl_circulation=both(lift))
    return table if kind == "table" else table.at(Re=1e6, flap_deg=0.0, h_over_c=0.6)


def _march(aircraft, h, deflection_deg, polars, **options):
    """Return the lift history with the commanded flap angle of each step [deg]."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return vt.time_response(aircraft, _case(h), SETTINGS, n_steps=len(deflection_deg) - 1, initial_wake="steady",
                                polars=polars, controls={"flap": np.radians(deflection_deg)}, **options)


CASES = [(None, "linear"), (0.6, "linear"), (0.6, "table"), (0.6, "one ground polar"), (None, "one ground polar")]


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)], indirect=True)
@pytest.mark.parametrize("h, kind", CASES)
def test_a_commanded_flap_gives_the_result_of_a_built_flap(h, kind, device):
    """The lift was 44 % too large in free air when the lattice was built with the flap at 0 deg."""
    polars, steps = _polar(kind), np.full(4, 5.0)
    built, commanded = (_march(_wing(deg), h, steps, polars) for deg in (5.0, 0.0))
    np.testing.assert_allclose(commanded.CL, built.CL, rtol=1e-9)
    np.testing.assert_allclose(commanded.Cm, built.Cm, rtol=1e-9)


def test_two_surfaces_with_a_lag_model_keep_their_clean_sections():
    """Each surface has its own mean line and its own command."""
    def aircraft(first, second):
        wing, tail = (_wing(deg, shape).surfaces[0] for deg, shape in ((first, "4402"), (second, "2402")))
        tail.name, tail.semi_span, tail.position = "tail", 1.2, np.array([4.0, 0.0, 0.5])
        tail.controls[0].name = "elevator"
        both = vt.Aircraft(surfaces=[wing, tail], ref_point=np.array([0.25, 0.0, 0.0]))
        both.compute_reference_values()
        return both

    controls = {"flap": np.full(4, math.radians(5.0)), "elevator": np.full(4, math.radians(-3.0))}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        built, commanded = (vt.time_response(aircraft(*angles), _case(None), SETTINGS, n_steps=3, initial_wake="steady",
                                             polars=_polar("linear"), dynamic_stall=GomanKhrabrov(), controls=controls)
                            for angles in ((5.0, -3.0), (0.0, 0.0)))
    np.testing.assert_allclose(commanded.CL, built.CL, rtol=1e-9)
    np.testing.assert_allclose(commanded.Cm, built.Cm, rtol=1e-9)


@pytest.mark.parametrize("h, kind", CASES)
def test_one_step_has_the_lift_of_the_steady_coupling(h, kind):
    """The start of the march is a steady flow. The ratio to the lattice without polars removes the wake model."""
    polars, steps = _polar(kind), np.full(2, 5.0)
    march = _march(_wing(0.0), h, steps, polars).CL[-1] / _march(_wing(0.0), h, steps, None).CL[-1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # The march has two modes, because the polars have moment data.
        steady = solve_viscous(_wing(5.0), _case(h), SETTINGS, polars, model="vlm", decambering="two_variable", tol=1e-11)
        plain = vt.analyze(_wing(5.0), _case(h), SETTINGS)
    assert march == pytest.approx(steady.totals.CL / plain.totals.CL, rel=5e-4)


@pytest.mark.parametrize("h, kind", CASES)
def test_a_flap_ramp_does_not_depend_on_the_angle_of_the_build(h, kind):
    """A lattice with a very small deflection has the normals of the clean section. It gives the reference."""
    polars, ramp = _polar(kind), np.linspace(0.0, 6.0, 7)
    zero, tiny = (_march(_wing(deg), h, ramp, polars) for deg in (0.0, 1e-4))
    np.testing.assert_allclose(zero.CL, tiny.CL, rtol=1e-5)
    np.testing.assert_allclose(zero.Cm, tiny.Cm, rtol=1e-4)


@pytest.mark.parametrize("shape, span", [("4402", (0.0, 0.5)), (None, (0.0, 1.0))], ids=["part span", "no mean line"])
def test_the_clean_section_does_not_change_with_the_command(shape, span, monkeypatch):
    """The zero-lift angle of the clean section belongs to the build, on strips with and without the flap."""
    found, real = [], _strip_reads._vlm_section_lines

    def record(*args, **options):
        values = real(*args, **options)
        found.append(values[2])
        return values

    monkeypatch.setattr(_strip_reads, "_vlm_section_lines", record)
    _march(_wing(0.0, shape, span), None, np.linspace(0.0, 6.0, 4), _polar("linear"))
    assert len(found) >= 3
    for values in found[1:]:
        np.testing.assert_allclose(values, found[0], rtol=1e-12)
    assert np.all(found[0] < math.radians(-3.0))
