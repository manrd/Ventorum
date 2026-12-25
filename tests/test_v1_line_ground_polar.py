# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""The lifting-line coupling counts the 2D ground effect of a ground polar once.

A polar with the ground height holds the 2D ground effect of the section. The
bound vortex of the lifting line has its image in the ground, so the line
holds a part of the same effect. The section relation of the coupling takes
this part out. The checks use the inviscid polar of a thin flat plate near
the ground (see ``validation/v1_line_ground_polar.py``).
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

import ventorum as vt
from test_v1_ground_lift_definition import _linear_free_polar, _thin_joukowski, _wing_and_fin
from test_viscous_gpu import _compare, cuda  # noqa: F401
from validation import v1_line_ground_polar as measurement
from ventorum import LLTSettings, gpu
from ventorum.aero.polar_table import PolarTable
from ventorum.core.datatypes import (
    Aircraft,
    ControlSurface,
    FlightCondition,
    LiftingSurface,
    LinearAirfoil,
    SolverSettings,
    TabulatedAirfoil,
    WingSection,
)
from ventorum.geometry.controls import flap_effectiveness
from ventorum.panel2d.solver import solve_inviscid
from ventorum.viscous.alpha_correction import solve_viscous

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

#: Largest difference [% of CL] of the coupled lift from the inviscid lift with the ideal polar.
#: The coupled lattice has differences of the same size (see ``test_ideal_polar_gives_the_inviscid_line``).
IDENTITY_LIMIT = 0.45


def _wing(semi_span: float = 4.0, name: str = "w", x: float = 0.0, **options) -> LiftingSurface:
    """Return an unswept wing with a chord of 1 m and its quarter-chord line at *x* [m]."""
    return LiftingSurface(name=name, semi_span=semi_span, position=np.array([x, 0.0, 0.0]), sections=[
        WingSection(eta, 1.0, x_le=-0.25, shape="0012") for eta in (0.0, 1.0)], **options)


def _height(gap: float, alpha: float) -> float:
    """Return the height of the quarter chord [m] for the clearance *gap* [chord] of the trailing edge."""
    return gap + 0.75 * math.sin(alpha)


# ── The ideal polar ──────────────────────────────────────────────────────────

def test_plate_polar_agrees_with_the_panel_code():
    """The ratio of the lift near the ground to the free-air lift agrees with a thin section in Ventorum-2D."""
    alpha_deg, height = 4.0, 1.05
    alpha = math.radians(alpha_deg)
    assert measurement.plate_lift(alpha) == pytest.approx(2.0 * math.pi * math.sin(alpha), rel=1e-12)
    section = _thin_joukowski()
    near, free = (solve_inviscid(section, alpha_deg, height=h).Cl_circulation for h in (height, None))
    ratio = measurement.plate_lift(alpha, height) / measurement.plate_lift(alpha)
    assert ratio > 1.03
    assert ratio == pytest.approx(near / free, abs=5e-4)
    # The extrapolated value does not depend on the panel count.
    assert measurement.plate_lift(alpha, height, 100) == pytest.approx(measurement.plate_lift(alpha, height), rel=1e-6)


# ── Section relation of the lifting line ─────────────────────────────────────

@pytest.mark.parametrize("ar, alpha_deg", [(8.0, 4.0), (4.0, 8.0), (16.0, 2.0)])
def test_ideal_polar_gives_the_inviscid_line(ar, alpha_deg):
    """The ideal ground polar gives back the inviscid lift, as closely as in the vortex lattice.

    Before the change, the coupled lifting line had 1.8 to 4.9 % of CL more
    lift than the inviscid line at the lowest height.
    """
    rows = measurement.measure((ar,), (alpha_deg,), gaps=(1.0, 1.5, 1.95))
    for model in ("line", "lattice"):
        errors = measurement.identity_errors(rows, model)
        assert max(map(abs, errors)) < (IDENTITY_LIMIT if model == "line" else 0.6), (model, errors)
    # The coupled lifting line agrees with the coupled lattice, for both section rules.
    for row in rows:
        assert row["line"][1] == pytest.approx(row["lattice"][1], abs=0.2), row
        assert row["quarter_chord_line"][1] == pytest.approx(row["lattice"][1], abs=0.8), row


@pytest.mark.parametrize("rule", ["weissinger", "quarter_chord", "auto"])
def test_very_long_wing_has_the_lift_of_the_polar(rule):
    """At mid-span of a very long wing the strip has the polar lift at its geometric angle.

    The strip has no induced angle there. The lift must be the lift of the
    polar: the 2D ground effect of the section, counted once. Before the
    change, the lift was 4 % too high with the three-quarter chord point and
    1.7 % too low with the quarter chord point.
    """
    alpha = math.radians(4.0)
    h = _height(1.0, alpha) + 1e-9
    result = solve_viscous(_wing(100.0, spacing="uniform"), FlightCondition(V_inf=30.0, alpha=alpha, h=h),
                           LLTSettings(n_panels=40, section_point=rule, spacing="uniform"),
                           measurement.plate_polar((0.95 * h, h, 1.05 * h)), model="llt", tol=1e-11)
    assert result.converged
    strips = result.spanwise[0]
    middle = np.argmin(np.abs(strips.y))
    assert float(strips.Cl[middle]) == pytest.approx(measurement.plate_lift(alpha, h), rel=1.5e-3)
    assert float(np.degrees(result.details["alpha_eff"][middle])) == pytest.approx(4.0, abs=0.01)


@pytest.mark.parametrize("rule", ["weissinger", "quarter_chord"])
def test_very_long_wing_with_camber_has_the_lift_of_the_polar(rule):
    """The image lowers the chordwise speed too, so it also changes the lift of the camber.

    The polar is that of the plate at the angle from the zero-lift line.
    When the section slope leaves out the chordwise velocity of the image,
    the strip reads the polar at a wrong angle, and its lift is more than
    1 % away from the lift of the polar.
    """
    alpha, alpha_L0 = math.radians(4.0), math.radians(-4.0)
    h = _height(1.0, alpha) + 1e-9
    wing = _wing(100.0, spacing="uniform")
    for section in wing.sections:
        section.shape, section.airfoil = None, LinearAirfoil(alpha_L0=alpha_L0)
    angles = measurement.POLAR_ANGLES_DEG
    lift = np.array([measurement.plate_lift(math.radians(angle) - alpha_L0, h) for angle in angles])
    data = np.broadcast_to(lift, (2, 1, 2, lift.size)).copy()
    polar = PolarTable(Re=np.array([1e4, 1e9]), flap_deg=np.array([0.0]), alpha_deg=angles, Cl=data, Cd=0.0 * data,
                       Cm=0.0 * data, h_over_c=np.array([0.95 * h, 1.05 * h]), Cl_circulation=data,
                       source_info={"section": "plate with a zero-lift angle"})
    result = solve_viscous(wing, FlightCondition(V_inf=30.0, alpha=alpha, h=h),
                           LLTSettings(n_panels=40, section_point=rule, spacing="uniform"), polar, model="llt", tol=1e-11)
    assert result.converged
    strips = result.spanwise[0]
    middle = np.argmin(np.abs(strips.y))
    assert float(strips.Cl[middle]) == pytest.approx(measurement.plate_lift(alpha - alpha_L0, h), rel=4e-3)
    assert float(np.degrees(result.details["alpha_eff"][middle])) == pytest.approx(4.0, abs=0.04)


def _general_wing() -> Aircraft:
    """Return a wing with sweep, dihedral, taper and twist."""
    wing = LiftingSurface(
        name="w", semi_span=4.0, sweep_le=np.radians(20.0), dihedral=np.radians(8.0),
        sections=[WingSection(0.0, 1.0, twist=np.radians(2.0)), WingSection(1.0, 0.6, twist=np.radians(-2.0))])
    aircraft = Aircraft(surfaces=[wing], ref_point=np.array([0.25, 0.0, 0.0]))
    aircraft.compute_reference_values()
    return aircraft


def test_section_slope_is_that_of_a_lattice_with_one_chordwise_panel():
    """The line and the lattice with one chordwise panel have the same strip section, also with bank and sideslip.

    The lattice finds its section slope from the solution of a 2D vortex
    system. The lifting line uses a formula. Both have one vortex with its
    image and one control point at the three-quarter chord.
    """
    condition = FlightCondition(V_inf=30.0, alpha=np.radians(4.0), beta=np.radians(3.0), phi=np.radians(4.0), h=3.0)
    polar = measurement.plate_polar((1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 12.0))
    slopes = {}
    for model, settings in (("vlm", SolverSettings(solver_type="vlm", n_panels=10, n_chord=1, spacing="cosine")),
                            ("llt", LLTSettings(n_panels=10, spacing="cosine"))):
        result = solve_viscous(_general_wing(), condition, settings, polar, model=model)
        assert result.converged
        slopes[model] = result.details["lift_slope_section"]
    np.testing.assert_allclose(slopes["llt"], slopes["vlm"], rtol=1e-12)
    # The images change the slope, and the heights of the strips are different.
    assert np.ptp(slopes["llt"]) > 1e-3
    assert np.max(np.abs(slopes["llt"] - 2.0 * np.pi)) > 1e-3


def test_slope_follows_the_section_slope_of_the_strip():
    """The relation uses the slope of the strip airfoil: ``a0 / (1 - a0 c K / 2)``."""
    alpha, h = math.radians(3.0), 1.3
    wing = _wing()
    for section in wing.sections:
        section.airfoil = LinearAirfoil(a0=5.2)
    result = solve_viscous(wing, FlightCondition(V_inf=30.0, alpha=alpha, h=h), LLTSettings(n_panels=6),
                           measurement.plate_polar((1.2, 1.3, 1.4)), model="llt")
    # Vector from the image vortex to the three-quarter chord point, in the ground axes [m].
    x, z = 0.5 * math.cos(alpha), 2.0 * h - 0.5 * math.sin(alpha)
    upwash = (x * math.cos(alpha) - z * math.sin(alpha)) / (2.0 * math.pi * (x * x + z * z))
    np.testing.assert_allclose(result.details["lift_slope_section"], 5.2 / (1.0 - 0.5 * 5.2 * upwash), rtol=1e-12)


# ── Strips and conditions without a ground polar ─────────────────────────────

def test_free_air_relation_stays_without_a_ground_polar():
    """Free air, and a free-air polar near the ground, keep the slope of the strip airfoil bit for bit."""
    alpha = np.radians(np.linspace(-6.0, 14.0, 21))
    free_polar = TabulatedAirfoil(name="free", alpha=alpha, Cl_data=5.9 * alpha, Cd_data=0.0 * alpha + 0.01,
                                  Cm_data=0.0 * alpha)
    for h in (None, 1.2):
        condition = FlightCondition(V_inf=30.0, alpha=np.radians(4.0), h=h)
        details = solve_viscous(_wing(), condition, LLTSettings(n_panels=6), free_polar, model="llt").details
        assert np.array_equal(details["lift_slope_section"], details["lattice"].a0)


def test_only_the_strips_with_a_ground_polar_have_the_image():
    """With mixed polars, each surface keeps the relation of its own polar."""
    alpha = math.radians(4.0)
    aircraft = Aircraft(surfaces=[_wing(), _wing(1.5, "tail", 4.0)])
    aircraft.compute_reference_values()
    condition = FlightCondition(V_inf=30.0, alpha=alpha, h=1.6)
    ground = measurement.plate_polar((1.0, 1.3, 1.6, 2.0))
    settings = LLTSettings(n_panels=8)
    result = solve_viscous(aircraft, condition, settings, {"w": ground, "tail": _linear_free_polar()}, model="llt")
    assert result.converged
    lattice, slope = result.details["lattice"], result.details["lift_slope_section"]
    tail = lattice.strip_surface == 1
    assert np.array_equal(slope[tail], lattice.a0[tail])
    assert np.all(np.abs(slope[~tail] / lattice.a0[~tail] - 1.0) > 1e-3)
    both = solve_viscous(aircraft, condition, settings, ground, model="llt").details["lift_slope_section"]
    np.testing.assert_allclose(both[~tail], slope[~tail], rtol=1e-14)
    assert np.all(np.abs(both[tail] / lattice.a0[tail] - 1.0) > 1e-3)


class _PlateSource:
    """Polar source with ground support: the ideal flat plate at the height of the strip."""

    supports_ground = True

    def __init__(self) -> None:
        self.heights: list = []

    def polar(self, section, Re, alphas_deg, *, mach=0.0, flap=None, height=None, **options):
        """Return the circulation lift of the plate at the section angles [deg]."""
        self.heights.append(height)
        alpha = np.radians(np.asarray(alphas_deg, dtype=float))
        lift = np.array([measurement.plate_lift(float(a), height) for a in alpha])
        return TabulatedAirfoil(name="plate", alpha=alpha, Cl_data=lift, Cl_circulation_data=lift, Cd_data=0.0 * alpha,
                                Cm_data=0.0 * alpha, Re=float(Re))


def test_steep_strip_keeps_the_free_air_relation():
    """A fin above the ground reads free-air data, so its section has no image. The wing section has one."""
    aircraft = _wing_and_fin()
    for surface in aircraft.surfaces:
        for section in surface.sections:
            section.shape = "0012"
    condition = FlightCondition(V_inf=30.0, alpha=np.radians(4.0), beta=np.radians(3.0), h=1.5)
    source = _PlateSource()
    for polars in (source, {"w": measurement.plate_polar((1.4, 1.5, 1.6)), "fin": _linear_free_polar()}):
        result = solve_viscous(aircraft, condition, LLTSettings(n_panels=6), polars, model="llt")
        assert result.converged
        lattice, slope = result.details["lattice"], result.details["lift_slope_section"]
        fin = lattice.strip_surface == 1
        assert np.array_equal(slope[fin], lattice.a0[fin])
        assert np.all(np.abs(slope[~fin] / lattice.a0[~fin] - 1.0) > 1e-3)
    # The source ran with the height for the wing and without it for the fin.
    assert None in source.heights and any(height is not None for height in source.heights)


def test_live_source_gives_the_result_of_the_table():
    """A source with ground support uses the same section relation as a table with a height axis."""
    alpha, h = math.radians(4.0), 1.2
    condition = FlightCondition(V_inf=30.0, alpha=alpha, h=h)
    lift = [solve_viscous(_wing(), condition, LLTSettings(n_panels=8), polars, model="llt", tol=1e-11).totals.CL
            for polars in (_PlateSource(), measurement.plate_polar((1.1, h, 1.3)))]
    # The source and the table have different section angles, so the interpolated lift differs slightly.
    assert lift[0] == pytest.approx(lift[1], rel=1e-5)


# ── Flap ─────────────────────────────────────────────────────────────────────

def test_flapped_strip_reads_the_flap_effect_of_the_ground_polar():
    """The lifting line has no ground factor of the flap shift, so the polar gives it, once.

    At mid-span of a very long wing with a flap the lift is the lift of the
    flapped polar. The zero-lift angle of the strip has the Glauert shift only.
    """
    alpha, h, hinge, deflection = math.radians(3.0), 1.3, 0.75, math.radians(5.0)
    shift = flap_effectiveness(hinge) * deflection
    angles = measurement.POLAR_ANGLES_DEG
    factor = 0.97

    def lift(angle_deg, flap):
        # A section with a flap shift near the ground that is 3 % below the free-air shift.
        return measurement.plate_lift(math.radians(angle_deg) + factor * shift * flap, h)

    data = np.array([[lift(angle, flap) for angle in angles] for flap in (0.0, 1.0)])
    data = np.stack([data, data])[:, :, None]
    data = np.concatenate([data, data], axis=2)
    polar = PolarTable(Re=np.array([1e4, 1e9]), flap_deg=np.array([0.0, 5.0]), alpha_deg=angles, Cl=data,
                       Cd=0.0 * data, Cm=0.0 * data, h_over_c=np.array([1.2, 1.4]), Cl_circulation=data,
                       source_info={"section": "plate with a flap", "x_hinge": hinge})
    wing = _wing(100.0, spacing="uniform", controls=[ControlSurface("flap", 0.0, 1.0, hinge, deflection)])
    result = solve_viscous(wing, FlightCondition(V_inf=30.0, alpha=alpha, h=h),
                           LLTSettings(n_panels=40, spacing="uniform"), polar, model="llt", tol=1e-11)
    assert result.converged
    details = result.details
    np.testing.assert_allclose(details["alpha0_section"], -shift, rtol=1e-9)
    assert np.array_equal(details["alpha0_thin_airfoil"], details["alpha0_section"])
    strips = result.spanwise[0]
    middle = np.argmin(np.abs(strips.y))
    assert float(strips.Cl[middle]) == pytest.approx(lift(3.0, 1.0), rel=1.5e-3)


# ── Gradients ────────────────────────────────────────────────────────────────

def _one_height_polar(height: float) -> PolarTable:
    """Return a polar at one *height* [chord] whose data do not depend on this height."""
    alpha_deg = np.linspace(-10.0, 20.0, 31)
    alpha = np.radians(alpha_deg)
    lift, drag, moment = (np.stack([values, values])[:, None, None] for values in (
        5.5 * (alpha + 0.02), 0.01 + 0.02 * alpha**2, -0.05 - 0.1 * alpha))
    return PolarTable(Re=np.array([1e5, 1e8]), flap_deg=np.array([0.0]), alpha_deg=alpha_deg, Cl=lift, Cd=drag,
                      Cm=moment, h_over_c=np.array([height]), Cl_circulation=lift, source_info={"section": "one height"})


@pytest.mark.parametrize("rule", ["weissinger", "quarter_chord"])
def test_height_gradient_has_the_image_of_the_section(rule):
    """The derivative with respect to the height agrees with central differences.

    The table has one height entry, and the section has the image at this
    height. The stepped solves read the same polar, so the ground images of the
    wing give the whole change of the lift. With an image that moves with the
    strip, the derivative had no 2D part.
    """
    wing = _wing()
    condition = FlightCondition(V_inf=30.0, alpha=math.radians(4.0), h=1.1)
    settings = LLTSettings(solver_type="linear", n_panels=8, section_point=rule)
    gradient = vt.gradients(wing, condition, settings, outputs=("CL", "CD", "Cm"), wrt=("h",), coupling="v1",
                            polars=_one_height_polar(condition.h), tol=1e-13)
    step = 1e-4
    polar = _one_height_polar(condition.h).at(Re=1e6, flap_deg=0.0, h_over_c=condition.h)
    up, down = (solve_viscous(wing, dataclasses.replace(condition, h=height), settings, polar,
                              model="llt", tol=1e-13).totals for height in (condition.h + step, condition.h - step))
    for output, name in (("CL", "CL"), ("CD", "CD_total"), ("Cm", "Cm")):
        difference = (getattr(up, name) - getattr(down, name)) / (2.0 * step)
        assert gradient.jacobian[output]["h"] == pytest.approx(difference, rel=1e-6), output


# ── GPU ──────────────────────────────────────────────────────────────────────

@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("rule", ["weissinger", "quarter_chord"])
def test_gpu_gives_the_cpu_result_with_a_ground_polar(cuda, rule, precision):  # noqa: F811
    """The GPU path of the lifting-line coupling uses the section slope with the image."""
    polar = measurement.plate_polar((1.0, 1.3, 1.6, 2.0, 3.0))
    condition = FlightCondition(V_inf=30.0, alpha=np.radians(4.0), h=1.5)
    settings = LLTSettings(n_panels=8, section_point=rule)
    wing = _wing(dihedral=np.radians(4.0))
    gpu.set_device("cpu")
    cpu = solve_viscous(wing, condition, settings, polar, model="llt")
    gpu.set_device("gpu")
    gpu.set_precision(precision)
    device = solve_viscous(wing, condition, settings, polar, model="llt")
    assert np.array_equal(device.details["lift_slope_section"], cpu.details["lift_slope_section"])
    assert np.max(np.abs(cpu.details["lift_slope_section"] - 2.0 * np.pi)) > 1e-3
    _compare(cpu, device, precision)
