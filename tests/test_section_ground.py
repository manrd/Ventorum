# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Section polars of a ground height: the ground moment counts once, and the hinge angle has no image.

The polars are those of thin sections above the ground (discrete vortices, ``validation/section_couple.py``).
"""

from __future__ import annotations

import math
import os

import numpy as np
import pytest

import ventorum as vt
from validation.section_couple import section_polar
from ventorum import gpu
from ventorum.viscous.alpha_correction import solve_viscous

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

D2R = math.pi / 180.0
HEIGHT = 0.5


@pytest.fixture(autouse=True)
def _cpu():
    """Run on the CPU, and restore the device."""
    previous = gpu.get_device()
    gpu.set_device("cpu")
    yield
    gpu.set_device(previous)


def _aircraft(camber=False, flap=None):
    shape = {"shape": "4412"} if camber else {}
    sections = [vt.WingSection(y, 1.0, **shape) for y in (0.0, 1.0)]
    controls = [] if flap is None else [vt.ControlSurface(name="flap", eta_start=0.0, eta_end=1.0,
                                                          hinge_x_c=0.75, deflection=flap)]
    wing = vt.LiftingSurface(name="wing", semi_span=4.0, sections=sections, controls=controls)
    return vt.Aircraft(surfaces=[wing], ref_point=np.array([0.25, 0.0, 0.0]))


def _condition(h):
    return vt.FlightCondition(V_inf=30.0, alpha=4.0 * D2R, h=h)


SETTINGS = vt.SolverSettings(solver_type="vlm", n_panels=16, n_chord=12)


@pytest.mark.parametrize("mp,h", [(None, HEIGHT), (None, None), ((0.04, 0.4), HEIGHT)])
def test_ground_polar_gives_the_moment_of_the_lattice_once(mp, h):
    """The polar of the lattice section at the height of the wing returns the moment of the lattice.

    The coupled strips have no mean line, so they take the polar couple; the lattice on the mean line is the
    reference. Before, the ground moment of the polar was added to that of the lattice images, and these
    differences were 0.006 to 0.02. A cambered ground polar in free air is left out: there the lift of the
    coupling differs too (a section without a mean line near the ground, see the manual).
    """
    reference = vt.analyze(_aircraft(camber=mp is not None), _condition(h), SETTINGS)
    polar = section_polar(HEIGHT, mp, panels=SETTINGS.n_chord)
    coupled = solve_viscous(_aircraft(), _condition(h), SETTINGS, polar, model="vlm")
    assert coupled.converged
    assert coupled.totals.Cm == pytest.approx(reference.totals.Cm, abs=3e-3)


def test_fixed_lift_takes_the_ground_moment_once_too():
    reference = vt.analyze(_aircraft(), _condition(HEIGHT), SETTINGS)
    polar = section_polar(HEIGHT, panels=SETTINGS.n_chord)
    coupled = solve_viscous(_aircraft(), _condition(HEIGHT), SETTINGS, polar, model="vlm", decambering="fixed_lift")
    assert coupled.totals.Cm == pytest.approx(reference.totals.Cm, abs=3e-3)


def test_gradients_follow_the_ground_moment():
    polar = section_polar(HEIGHT, (0.04, 0.4), panels=SETTINGS.n_chord)
    out = vt.check_gradients(_aircraft(), _condition(HEIGHT), SETTINGS, outputs=("Cm", "CL"), wrt=("alpha", "h"),
                             coupling="v1", polars=polar, tol=1e-12)
    assert out["pass"], out["details"]


@pytest.mark.parametrize("solver", ["linear", "nonlinear"])
def test_hinge_angle_of_a_ground_polar_is_free_of_its_image(solver):
    """The lifting line takes the image out of a ground polar; its hinge angle then matches that of free air."""
    settings = vt.SolverSettings(solver_type=solver, n_panels=16)

    def moment(polar):
        aircraft = _aircraft(flap=5.0 * D2R)
        for section in aircraft.surfaces[0].sections:
            section.airfoil = polar
        result = vt.analyze(aircraft, _condition(1.1), settings)
        return {m.side: m.H for m in vt.hinge_moments(result)}["right"]

    free = moment(section_polar(1e4))
    ground = moment(section_polar(1.1))
    assert ground == pytest.approx(free, rel=5e-3)


@pytest.mark.gpu
def test_gpu_coupling_takes_the_ground_moment_once():
    """The GPU coupling gives the CPU moment with a ground polar (the removal is the same step)."""
    if not gpu.available():
        pytest.skip(f"GPU pipeline unavailable: {gpu.unavailable_reason()}")
    if os.environ.get("VENTORUM_DEVICE", "").strip().lower() == "cpu":
        pytest.skip("VENTORUM_DEVICE=cpu selects CPU device.")
    polar = section_polar(HEIGHT, (0.04, 0.4), panels=SETTINGS.n_chord)
    precision = gpu.get_precision()
    values = []
    try:
        for device in ("cpu", "gpu"):
            gpu.set_device(device)
            gpu.set_precision("float64")
            values.append(solve_viscous(_aircraft(), _condition(HEIGHT), SETTINGS, polar, model="vlm"))
    finally:
        gpu.set_precision(precision)
    assert values[1].details["dispatch"]["device"] == "gpu"
    assert values[1].totals.Cm == pytest.approx(values[0].totals.Cm, abs=1e-10)
