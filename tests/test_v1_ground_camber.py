# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Camber and flaps near the ground in the vortex-lattice coupling with ground polars.

The ground images lower the speed along the chord, so they lower the lift of
the camber and of a flap. The lattice holds this loss in its boundary condition, and a
section polar of a ground height holds it too. The section relation of the
coupling must take it out once.

The polars come from a 2D solver in this file (own vortices, own images, flow
tangential to the mean line). It uses no function of the package.
"""

from __future__ import annotations

import functools
import warnings

import numpy as np
import pytest

from ventorum import LLTSettings
from ventorum.aero.polar_table import PolarTable
from ventorum.core.datatypes import (
    Aircraft,
    ControlSurface,
    FlightCondition,
    LiftingSurface,
    LinearAirfoil,
    SolverSettings,
    WingSection,
)
from ventorum.core.trust import RATING_SCORE_MODERATE
from ventorum.viscous.alpha_correction import _GROUND_CAMBER_NOTE, solve_viscous

#: Zero-lift angle [deg] of the test sections in the boundary condition of the lattice.
ALPHA_L0 = -4.0
#: Chordwise panels of the lattice and of the 2D sections [-].
N_CHORD = 8
#: Hinge of the flap [chord]: an edge between two panels.
HINGE = 0.75
#: Angles of the polars [deg].
ANGLES = np.arange(-9.0, 15.1, 1.5)


def _tilt(alpha_L0_deg):
    """Return the height [-] and the slope [-] of a flat section whose normals have the zero-lift angle [deg]."""
    return lambda s: (0.0 * s, 0.0 * s + np.tan(np.radians(alpha_L0_deg)))


def _naca(m, p):
    """Return the height [-] and the slope [-] of a NACA 4-digit mean line at the chord fractions."""
    def line(s):
        fore = s < p
        height = np.where(fore, m / p**2 * (2 * p * s - s * s), m / (1 - p) ** 2 * (1 - 2 * p + 2 * p * s - s * s))
        return height, np.where(fore, 2 * m / p**2 * (p - s), 2 * m / (1 - p) ** 2 * (p - s))
    return line


def _section_lift(line, alpha, h, n=N_CHORD, flap=0.0):
    """Return the circulation lift 2 G / (V c) [-] of a thin section at the height *h* [chord].

    Each of the *n* equal panels has a vortex at its quarter point and a
    control point at its three-quarter point, on the mean line. The part
    behind :data:`HINGE` turns down by *flap* [rad]. The section turns by
    *alpha* [rad] about its quarter chord. The ground is at z = 0.
    """
    edge = np.arange(n) / n
    ca, sa = np.cos(alpha), np.sin(alpha)

    def place(s):
        z, slope = line(s)
        turn = np.where(s > HINGE, flap, 0.0)
        z_hinge = line(np.array(HINGE))[0]
        x = np.where(s > HINGE, HINGE, s) + np.where(s > HINGE, (s - HINGE) * np.cos(turn) + (z - z_hinge) * np.sin(turn), 0.0)
        z = np.where(s > HINGE, z_hinge - (s - HINGE) * np.sin(turn) + (z - z_hinge) * np.cos(turn), z)
        point = np.stack([(x - 0.25) * ca + z * sa, h - (x - 0.25) * sa + z * ca], -1)
        angle = np.arctan(slope) - turn - alpha
        return point, np.stack([-np.sin(angle), np.cos(angle)], -1)

    vortex, _ = place(edge + 0.25 / n)
    control, normal = place(edge + 0.75 / n)
    matrix = 0.0
    for source, sign in ((vortex, 1.0), (vortex * [1.0, -1.0], -1.0)):
        r = control[:, None] - source[None]
        flow = sign * np.stack([r[..., 1], -r[..., 0]], -1) / (2 * np.pi * (r**2).sum(-1))[..., None]
        matrix = matrix + (flow * normal[:, None]).sum(-1)
    return 2.0 * np.linalg.solve(matrix, -normal[:, 0]).sum()


@functools.cache
def _ground_table(kind, h, flap_deg=0.0):
    """Return the ideal ground table of the section *kind* (a zero-lift angle [deg] or a NACA name) near *h* [chord]."""
    line = _tilt(kind) if isinstance(kind, float) else _naca(int(kind[0]) / 100, int(kind[1]) / 10)
    heights = h * np.array([0.8, 1.0, 1.2])
    cl = np.array([[_section_lift(line, a, hh, flap=np.radians(flap_deg)) for a in np.radians(ANGLES)] for hh in heights])
    cl = np.broadcast_to(cl, (2, 1, *cl.shape)).copy()
    return PolarTable(Re=np.array([1e4, 1e9]), flap_deg=np.array([flap_deg]), alpha_deg=ANGLES, Cl=cl, Cd=0 * cl, Cm=0 * cl,
                      h_over_c=heights, Cl_circulation=cl, source_info={"section": "thin section, method of images"})


def _wing(kind=ALPHA_L0, aspect_ratio=8.0, flap_deg=0.0):
    """Return a rectangular wing (chord 1 m) with the section *kind* and the reference point at the quarter chord."""
    shape = None if isinstance(kind, float) else kind
    foil = LinearAirfoil(alpha_L0=np.radians(kind if shape is None else ALPHA_L0))
    sections = [WingSection(y_frac=y, chord=1.0, airfoil=foil, shape=shape) for y in (0.0, 1.0)]
    flap = ControlSurface(name="flap", eta_start=0.0, eta_end=1.0, hinge_x_c=HINGE, deflection=np.radians(flap_deg))
    wing = Aircraft(surfaces=[LiftingSurface(name="w", semi_span=0.5 * aspect_ratio, sections=sections,
                                             controls=[flap] if flap_deg else [])],
                    ref_point=np.array([0.25, 0.0, 0.0]))
    wing.compute_reference_values()
    return wing


def _lattice(n_panels=8, **options):
    return SolverSettings(solver_type="vlm", n_panels=n_panels, n_chord=N_CHORD, **options)


def _case(h, alpha_deg=4.0):
    return FlightCondition(V_inf=30.0, alpha=np.radians(alpha_deg), h=h)


def _couple(kind=ALPHA_L0, h=0.6, table=None, flap_deg=0.0):
    """Return the coupled result of the lattice and the runtime warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = solve_viscous(_wing(kind, flap_deg=flap_deg), _case(h), _lattice(),
                               table or _ground_table(kind, h, flap_deg), model="vlm")
    return result, [str(w.message) for w in caught]


# ═══════════════════════════════════════════════════════════════════════════════
# Warning
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("kind", [ALPHA_L0, 4.0, "4402"])
def test_camber_near_the_ground_gives_a_warning_and_at_most_moderate(kind):
    """The lift is 1.6 % of CL or more off at a height of 0.6 chords, and the rating was HIGH."""
    result, texts = _couple(kind)
    trust = result.totals.trust
    assert trust.rating == "MODERATE"
    assert trust.score == RATING_SCORE_MODERATE
    assert trust.factors["ground_polar_camber"] > 0.0
    assert trust.uncertainty_CL > 0.09 * abs(result.totals.CL)
    assert _GROUND_CAMBER_NOTE in trust.warnings
    assert _GROUND_CAMBER_NOTE in result.details["notes"]
    assert texts.count(_GROUND_CAMBER_NOTE) == 1


def test_a_flap_near_the_ground_gives_the_warning():
    """A flap is a camber too: the lift was 5.8 % of CL too low. The mesh rule gives such a wing a lower rating."""
    result, texts = _couple(0.0, flap_deg=10.0)
    assert result.totals.trust.rating != "HIGH"
    assert _GROUND_CAMBER_NOTE in result.totals.trust.warnings
    assert texts.count(_GROUND_CAMBER_NOTE) == 1


def test_a_sweep_warns_once():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        results = solve_viscous(_wing(), [_case(0.6, a) for a in (2.0, 4.0, 6.0)], _lattice(),
                                _ground_table(ALPHA_L0, 0.6), model="vlm")
    assert all(_GROUND_CAMBER_NOTE in r.totals.trust.warnings for r in results)
    assert sum(str(w.message) == _GROUND_CAMBER_NOTE for w in caught) == 1


@pytest.mark.parametrize("kind, h", [(0.0, 0.3), (ALPHA_L0, 4.0), ("0002", 0.3)])
def test_no_warning_without_camber_or_far_from_the_ground(kind, h):
    table = _ground_table(kind, h) if isinstance(kind, float) else _ground_table(0.0, h)
    result, texts = _couple(kind, h, table)
    assert _GROUND_CAMBER_NOTE not in result.totals.trust.warnings + texts
    assert "ground_polar_camber" not in result.totals.trust.factors


def test_no_warning_with_a_free_air_polar():
    """A free-air polar holds no ground effect, so its section relation has no images."""
    result, texts = _couple(table=LinearAirfoil(alpha_L0=np.radians(ALPHA_L0)))
    assert _GROUND_CAMBER_NOTE not in result.totals.trust.warnings + texts


def test_no_warning_for_the_lifting_line():
    """The section relation of the line has both velocities of its image."""
    settings = LLTSettings(solver_type="linear", n_panels=8)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = solve_viscous(_wing(), _case(1.2), settings, _ground_table(ALPHA_L0, 1.2), model="llt")
    assert _GROUND_CAMBER_NOTE not in result.totals.trust.warnings + [str(w.message) for w in caught]


def test_an_unsteady_run_with_ground_polars_has_the_same_warning_and_cap():
    """The time march reads the section relation of the steady coupling."""
    from ventorum.unsteady.response import time_response

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = time_response(_wing(), _case(0.6), _lattice(), n_steps=2, polars=_ground_table(ALPHA_L0, 0.6))
    assert _GROUND_CAMBER_NOTE in result.trust.warnings
    assert result.trust.rating != "HIGH"
    assert result.trust.factors["ground_polar_camber"] > 0.0
