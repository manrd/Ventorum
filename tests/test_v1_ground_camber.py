# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Camber and flaps near the ground in the vortex-lattice coupling with ground polars.

The ground images lower the speed along the chord, so they lower the lift of
the camber. The lattice holds this loss in its boundary condition, and a section
polar of a ground height holds it too. The section relation of the coupling must
hold it once: a long wing then has the lift of its own ground polar. The relation
does not hold the part of a deflected flap, and the result has a warning.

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
from ventorum.core.datatypes import FlightCondition, LinearAirfoil, SolverSettings
from ventorum.core.trust import RATING_SCORE_MODERATE
from ventorum.solvers.factory import make_solver
from ventorum.viscous import alpha_correction
from ventorum.viscous.alpha_correction import _GROUND_FLAP_NOTE, _vlm_section_lines, solve_viscous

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


@pytest.mark.parametrize("section", [TURNED, LINE], ids=NAMES.get)
def test_a_flap_on_a_section_with_camber_has_only_the_error_of_the_flap(section):
    """The relation leaves out the loss of flap lift (see the warning below). The camber adds no other error.

    The lift of the cambered wings was 2.9 and 3.6 % below the lattice without polars.
    """
    h, flap_deg = 0.6, 5.0

    def difference(kind):
        wing = make_wing(kind, 8.0, flap_deg)
        coupled = solve_viscous(wing, _case(h), _lattice(16), ideal_polar(kind, h, flap_deg), model="vlm", tol=1e-10)
        return coupled.totals.CL / analyze(wing, _case(h), _lattice(16)).totals.CL - 1.0

    flap_error = difference(FLAT)
    assert -0.02 < flap_error < -0.01
    assert difference(section) == pytest.approx(flap_error, abs=6e-3)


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
    (FLAT, 0.3, 10.0, True),
    (SYMMETRIC, 0.3, 0.0, True),
    (SYMMETRIC, 0.3, -10.0, True),
    (TURNED, 0.3, 10.0, False),
    (LINE, 0.3, 0.0, False),
    (LINE, None, 10.0, True),
], ids=NAMES.get)
def test_other_strips_keep_every_bit(section, h, flap_deg, images, monkeypatch):
    """A section without camber, a free-air polar and free air use the influence along the strip normal."""
    new = _relation(section, h, flap_deg, images)
    monkeypatch.setattr(alpha_correction, "_camber_slopes", lambda theta, base: (None, theta))
    np.testing.assert_array_equal(new, _relation(section, h, flap_deg, images))


def test_camber_near_the_ground_changes_the_relation(monkeypatch):
    """Control of the test above: the replaced function acts on a strip with camber."""
    new = _relation(TURNED, 0.3)
    monkeypatch.setattr(alpha_correction, "_camber_slopes", lambda theta, base: (None, theta))
    assert _relation(TURNED, 0.3)[0] / new[0] - 1.0 > 0.05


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
# Warning of a deflected flap
# ═══════════════════════════════════════════════════════════════════════════════

def _couple(section, h, flap_deg=0.0, settings=None, polar=None, model="vlm"):
    """Return the results at 2 and 4 deg of a wing with its ideal polar, and the runtime warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        results = solve_viscous(make_wing(section, 8.0, flap_deg), [_case(h, a) for a in (2.0, 4.0)],
                                settings or _lattice(16, n_chord=16), polar or ideal_polar(section, h, flap_deg), model=model)
    return results, [str(w.message) for w in caught]


@pytest.mark.parametrize("section", [TURNED, LINE], ids=NAMES.get)
def test_camber_without_a_flap_has_no_warning(section):
    results, texts = _couple(section, 0.6)
    for result in results:
        assert result.totals.trust.rating == "HIGH"
        assert _GROUND_FLAP_NOTE not in result.totals.trust.warnings + texts


@pytest.mark.parametrize("section", [FLAT, TURNED], ids=NAMES.get)
def test_a_flap_near_the_ground_gives_a_warning_and_at_most_moderate(section):
    """The lift of the wing without camber is 1.1 % of CL too small, and its rating was HIGH."""
    results, texts = _couple(section, 0.6, 4.0)
    for result in results:
        trust = result.totals.trust
        assert trust.rating == "MODERATE"
        assert trust.score == RATING_SCORE_MODERATE
        assert trust.factors["ground_polar_flap"] > 0.0
        assert trust.uncertainty_CL > 0.09 * abs(result.totals.CL)
        assert _GROUND_FLAP_NOTE in trust.warnings
    assert texts.count(_GROUND_FLAP_NOTE) == 1


@pytest.mark.parametrize("case", ["far", "free polar", "one panel", "line"])
def test_no_flap_warning_when_the_relation_holds_the_flap_or_the_images_are_far(case):
    h = 4.0 if case == "far" else 1.2
    settings = {"one panel": _lattice(n_chord=1), "line": LLTSettings(solver_type="linear", n_panels=8)}.get(case)
    polar = LinearAirfoil() if case == "free polar" else None
    results, texts = _couple(FLAT, h, 5.0, settings, polar, "llt" if case == "line" else "vlm")
    for result in results:
        assert _GROUND_FLAP_NOTE not in result.totals.trust.warnings + texts
        assert "ground_polar_flap" not in result.totals.trust.factors


def test_an_unsteady_run_with_ground_polars_has_the_same_warning_and_cap():
    """The time march reads the section relation of the steady coupling."""
    from ventorum.unsteady.response import time_response

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        flap, camber = (time_response(make_wing(section, 8.0, deg), _case(0.6), _lattice(16, n_chord=16), n_steps=1,
                                      polars=ideal_polar(section, 0.6, deg)) for section, deg in ((FLAT, 4.0), (TURNED, 0.0)))
    assert _GROUND_FLAP_NOTE in flap.trust.warnings
    assert flap.trust.rating != "HIGH"
    assert flap.trust.factors["ground_polar_flap"] > 0.0
    assert _GROUND_FLAP_NOTE not in camber.trust.warnings


def test_the_table_of_the_manual_is_inside_its_limit():
    """The script gives the numbers of the theory manual."""
    long_wing, wing, one = measurement.measure()
    # One polar at all heights: small differences for the thin section, and the thickness of the NACA 0012 stays in its polar.
    assert max(abs(v) for name, values in one.items() if name.startswith("thin") for v in values.values()) < 1.6
    assert max(abs(v) for name, values in one.items() if name.startswith("NACA") for v in values.values()) > 10.0
    assert max(abs(v) for row in long_wing.values() for v in row.values()) < measurement.LONG_WING_LIMIT
    # The two errors that the manual names: a mean line in free air and a flap near the ground.
    assert -0.6 < wing["NACA 4402 mean line"][None] < -0.3
    assert wing["no camber, flap 10 deg down"][0.3] < -4.0
