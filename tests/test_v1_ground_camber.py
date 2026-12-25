# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Camber and flaps near the ground in the vortex-lattice coupling with ground polars.

The ground images lower the speed along the chord, so they lower the lift of
the camber. The lattice holds this loss in its boundary condition, and a section
polar of a ground height holds it too. The section relation of the coupling must
hold it once: a long wing then has the lift of its own ground polar. A deflected
flap is a camber too.

The polars come from the 2D solution of ``validation/v1_ground_camber.py``. It
uses no function of the package.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from validation import v1_ground_camber as measurement
from validation.v1_ground_camber import N_CHORD, Section, ideal_polar, make_wing, middle_lift, section_lift, turned_normal
from ventorum import LLTSettings, analyze
from ventorum.aero.system import ground_plane_from_condition
from ventorum.core.datatypes import FlightCondition, SolverSettings
from ventorum.solvers.factory import make_solver
from ventorum.viscous import alpha_correction
from ventorum.viscous.alpha_correction import _thin_airfoil_zero_lift, _vlm_section_lines, solve_viscous

FLAT, TURNED, LINE = measurement.SECTIONS.values()
NEGATIVE = Section(turned_normal(4.0), 4.0)
SYMMETRIC = Section(turned_normal(0.0), shape="0002")
#: Names of the sections in the test output.
NAMES = {FLAT: "flat", TURNED: "turned normal", LINE: "mean line", NEGATIVE: "negative", SYMMETRIC: "symmetric shape"}


def _lattice(n_panels=8, n_chord=N_CHORD, **options):
    return SolverSettings(solver_type="vlm", n_panels=n_panels, n_chord=n_chord, **options)


def _case(h, alpha_deg=4.0):
    return FlightCondition(V_inf=30.0, alpha=np.radians(alpha_deg), h=h)


# ═══════════════════════════════════════════════════════════════════════════════
# Section relation with camber
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("h", [0.3, 0.6, 1.2])
@pytest.mark.parametrize("section", [FLAT, TURNED, NEGATIVE, LINE], ids=NAMES.get)
def test_a_long_wing_has_the_lift_of_its_ground_polar(section, h):
    """With camber, the lift was 1.4 to 4.8 % too small. The rest is the small-angle form of the relation."""
    alpha_deg = -4.0 if section is NEGATIVE else 4.0
    result = solve_viscous(make_wing(section, 150.0), _case(h, alpha_deg), _lattice(24, spacing="uniform"),
                           ideal_polar(section, h), model="vlm", tol=1e-10)
    assert middle_lift(result) == pytest.approx(section_lift(section.line, np.radians(alpha_deg), h), rel=3e-3)


@pytest.mark.parametrize("h", [0.3, 0.6, 1.2])
@pytest.mark.parametrize("section", [FLAT, TURNED], ids=NAMES.get)
def test_a_flap_on_one_chordwise_row_gives_the_lift_of_its_ground_polar(section, h):
    """The strip normal holds the flap like a zero-lift angle. The lift was 1.9 to 8.3 % too small."""
    flap_deg = 10.0
    result = solve_viscous(make_wing(section, 150.0, flap_deg), _case(h), _lattice(24, n_chord=1, spacing="uniform"),
                           ideal_polar(section, h, flap_deg), model="vlm", tol=1e-10)
    expected = section_lift(section.line, np.radians(4.0), h, measurement.FLAP_POLAR_PANELS, np.radians(flap_deg))
    assert middle_lift(result) == pytest.approx(expected, rel=3e-3)


@pytest.mark.parametrize("h", [1.2, 2.0])
def test_a_wing_of_aspect_ratio_8_is_between_the_lattice_and_the_coupled_line(h):
    """Compare the gain of lift near the ground. The coupled lattice was below the lattice without polars."""
    wing, table, free = make_wing(TURNED, 8.0), ideal_polar(TURNED, h), ideal_polar(TURNED, None)
    line = LLTSettings(solver_type="linear", n_panels=16)
    plain = analyze(wing, _case(h), _lattice(16)).totals.CL / analyze(wing, _case(None), _lattice(16)).totals.CL
    lattice, coupled_line = (
        solve_viscous(wing, _case(h), settings, table, model=model).totals.CL
        / solve_viscous(wing, _case(None), settings, free, model=model).totals.CL
        for model, settings in (("vlm", _lattice(16)), ("llt", line)))
    assert plain < lattice < coupled_line


def _relation(section, h, flap_deg=0.0, images=True, alpha_deg=4.0):
    """Return the section slope [1/rad], the zero-lift angle and the clean zero-lift angle [rad] of the first strip."""
    wing = make_wing(section, 8.0, flap_deg)
    solver, case = make_solver("vlm"), _case(h, alpha_deg)
    lattice = solver.build(wing, _lattice(), case, None, wing.moment_reference())
    lattice.geom_cache.pop("vlm_section_lines", None)  # The lattice cache keeps the relation of an earlier call.
    ground = ground_plane_from_condition(lattice, case, wing.moment_reference())
    return np.array(_vlm_section_lines(lattice, np.arange(1), ground, np.array([images])))[:, 0]


@pytest.mark.parametrize("section, rel", [(TURNED, 1e-9), (NEGATIVE, 1e-9), (LINE, 1e-3)], ids=NAMES.get)
def test_the_relation_is_the_linear_form_of_the_boundary_condition(section, rel):
    """The section of the lattice at zero incidence gives the relation without any small-angle error.

    The points of a shape give the mean line of the lattice, so its height differs a little from the formula.
    """
    slope, zero, _ = _relation(section, 0.4, alpha_deg=0.0)
    assert -slope * zero == pytest.approx(section_lift(section.line, 0.0, 0.4), rel=rel)


def test_the_loss_of_camber_lift_has_the_size_of_the_lumped_vortex():
    """One vortex and its image: the camber lowers the slope by |alpha_L0| / (4 h/c) of its value."""
    h = 1.5
    flat, cambered = _relation(FLAT, h)[0], _relation(TURNED, h)[0]
    assert flat / cambered - 1.0 == pytest.approx(np.radians(4.0) / (4.0 * h), rel=0.05)


@pytest.mark.parametrize("section, h, flap_deg, images", [
    (FLAT, 0.3, 0.0, True),
    (SYMMETRIC, 0.3, 0.0, True),
    (TURNED, 0.3, 10.0, False),
    (LINE, 0.3, 0.0, False),
    (LINE, None, 10.0, True),
], ids=NAMES.get)
def test_other_strips_keep_every_bit(section, h, flap_deg, images, monkeypatch):
    """A flat section, a free-air polar and free air use the influence along the strip normal."""
    new = _relation(section, h, flap_deg, images)
    monkeypatch.setattr(alpha_correction, "_normal_slopes", lambda theta, base: (None, theta))
    np.testing.assert_array_equal(new, _relation(section, h, flap_deg, images))


@pytest.mark.parametrize("section, flap_deg", [(TURNED, 0.0), (FLAT, 10.0)], ids=["camber", "flap"])
def test_camber_near_the_ground_changes_the_relation(section, flap_deg, monkeypatch):
    """Control of the test above: the replaced function acts on a strip with camber or a flap."""
    new = _relation(section, 0.3, flap_deg)
    monkeypatch.setattr(alpha_correction, "_normal_slopes", lambda theta, base: (None, theta))
    assert _relation(section, 0.3, flap_deg)[0] / new[0] - 1.0 > 0.05


@pytest.mark.parametrize("section", [TURNED, LINE], ids=NAMES.get)
def test_a_sweep_gives_the_results_of_single_solves(section):
    """The heights and angles of a sweep each have their own section relation."""
    cases = [_case(0.6, a) for a in (0.0, 5.0)] + [_case(0.55, 5.0)]
    wing, table = make_wing(section, 8.0), ideal_polar(section, 0.6)
    sweep = solve_viscous(wing, cases, _lattice(), table, model="vlm", tol=1e-11)
    for case, result in zip(cases, sweep):
        alone = solve_viscous(wing, case, _lattice(), table, model="vlm", tol=1e-11)
        assert result.totals.CL == pytest.approx(alone.totals.CL, rel=1e-9)
        np.testing.assert_array_equal(result.details["lift_slope_section"], alone.details["lift_slope_section"])


def test_two_modes_give_the_lift_of_the_ground_polar_too():
    """Two-variable decambering uses the same influence for both modes."""
    h = 0.4
    result = solve_viscous(make_wing(TURNED, 150.0), _case(h), _lattice(24, spacing="uniform"), ideal_polar(TURNED, h),
                           model="vlm", decambering="two_variable", tol=1e-10)
    assert result.converged
    assert middle_lift(result) == pytest.approx(section_lift(TURNED.line, np.radians(4.0), h), rel=3e-3)


@pytest.mark.gpu
@pytest.mark.parametrize("section", [TURNED, LINE], ids=NAMES.get)
def test_the_gpu_solve_uses_the_same_relation(section):
    from ventorum import gpu

    if not gpu.available():
        pytest.skip("No GPU.")
    wing, table = make_wing(section, 8.0), ideal_polar(section, 0.4)
    previous = gpu.get_device()
    try:
        gpu.set_device("cpu")
        cpu = solve_viscous(wing, _case(0.4), _lattice(16), table, model="vlm", tol=1e-11)
        gpu.set_device("gpu")
        device = solve_viscous(wing, _case(0.4), _lattice(16), table, model="vlm", tol=1e-11)
    finally:
        gpu.set_device(previous)
    assert device.details["device"] == "gpu"
    np.testing.assert_array_equal(device.details["lift_slope_section"], cpu.details["lift_slope_section"])
    # The device can solve in single precision.
    assert device.totals.CL == pytest.approx(cpu.totals.CL, rel=1e-6)


# ═══════════════════════════════════════════════════════════════════════════════
# Deflected flap
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("flap_deg", [5.0, 10.0])
@pytest.mark.parametrize("h", [0.3, 0.6, 1.2])
@pytest.mark.parametrize("section", [FLAT, TURNED, LINE], ids=NAMES.get)
def test_a_flap_near_the_ground_gives_the_lift_of_the_lattice(section, h, flap_deg):
    """Ideal polars of the flapped section. The lift was 0.5 to 4.3 % too small."""
    wing = make_wing(section, 8.0, flap_deg)
    coupled = solve_viscous(wing, _case(h), _lattice(16), ideal_polar(section, h, flap_deg), model="vlm", tol=1e-10)
    assert coupled.totals.CL == pytest.approx(analyze(wing, _case(h), _lattice(16)).totals.CL, rel=5e-3)


def test_the_ground_factor_of_the_flap_holds_the_camber():
    """The converged section has the camber and the flap in its panels, as a section of the lattice with many rows."""
    h, flap_deg, strips, images = 0.3, 10.0, np.arange(1), np.array([True])
    wing, case = make_wing(Section(turned_normal(-8.0), -8.0), 8.0, flap_deg), _case(h)
    lattice = make_solver("vlm").build(wing, _lattice(4, n_chord=64), case, None, wing.moment_reference())
    ground = ground_plane_from_condition(lattice, case, wing.moment_reference())
    slope, zero, clean = _vlm_section_lines(lattice, strips, ground, images)
    _, free, free_clean = _vlm_section_lines(lattice, strips, None, images)
    _, turn = _thin_airfoil_zero_lift(lattice, wing, strips, slope, zero, clean, ground, images)
    # Without the camber, the factor is 0.013 larger.
    assert turn[0] / np.radians(flap_deg) == pytest.approx((zero - clean)[0] / (free - free_clean)[0], abs=4e-3)


@pytest.mark.parametrize("h", [0.3, 0.6, 1.2, None])
def test_a_flap_up_stays_near_the_lattice(h):
    """The scale is the lift with the flap down: a flap up almost cancels the lift of the wing.

    The section relation has its points before the flap turn, and the images of the turned panels are a little farther.
    """
    wing, down = make_wing(FLAT, 8.0, -10.0), make_wing(FLAT, 8.0, 10.0)
    coupled = solve_viscous(wing, _case(h), _lattice(16), ideal_polar(FLAT, h, -10.0), model="vlm", tol=1e-10)
    difference = coupled.totals.CL - analyze(wing, _case(h), _lattice(16)).totals.CL
    assert abs(difference) < 1e-2 * analyze(down, _case(h), _lattice(16)).totals.CL


def test_a_flap_on_a_long_wing_gives_its_ground_polar():
    """With many chordwise panels, the lattice has the full flap effect, and the strip has the lift of its polar."""
    h, flap_deg = 0.4, 5.0
    result = solve_viscous(make_wing(FLAT, 150.0, flap_deg), _case(h), _lattice(16, n_chord=32, spacing="uniform"),
                           ideal_polar(FLAT, h, flap_deg), model="vlm", tol=1e-10)
    expected = section_lift(FLAT.line, np.radians(4.0), h, 128, np.radians(flap_deg))
    assert middle_lift(result) == pytest.approx(expected, rel=1e-2)


def test_an_unsteady_run_with_a_flap_has_the_lift_of_the_steady_coupling():
    """The time march reads the section relation of the steady coupling. It has two modes with these polars."""
    from ventorum.unsteady.response import time_response

    wing, polar = make_wing(TURNED, 8.0, 8.0), ideal_polar(TURNED, 0.5, 8.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        coupled, plain = (time_response(wing, _case(0.5), _lattice(), n_steps=2, initial_wake="steady", polars=data).CL[-1]
                          for data in (polar, None))
    steady = solve_viscous(wing, _case(0.5), _lattice(), polar, model="vlm", decambering="two_variable", tol=1e-11)
    assert coupled / plain == pytest.approx(steady.totals.CL / analyze(wing, _case(0.5), _lattice()).totals.CL, rel=1e-4)


def test_the_table_of_the_manual_is_inside_its_limit():
    """The script gives the numbers of the theory manual."""
    long_wing, wing, one = measurement.measure()
    # One polar at all heights: small differences for the thin section, and the thickness of the NACA 0012 stays in its polar.
    assert max(abs(v) for name, values in one.items() if name.startswith("thin") for v in values.values()) < 1.6
    assert max(abs(v) for name, values in one.items() if name.startswith("NACA") for v in values.values()) > 10.0
    assert max(abs(v) for row in long_wing.values() for v in row.values()) < measurement.LONG_WING_LIMIT
    # The error that the manual names: a mean line in free air.
    assert -0.6 < wing["NACA 4402 mean line"][None] < -0.3
    assert all(abs(v) < 0.7 for name, row in wing.items() if "flap" in name for v in row.values())
