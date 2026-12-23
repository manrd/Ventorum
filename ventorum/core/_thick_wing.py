# Author: Manuel Alejandro Rodriguez Diaz, PhD
r"""
Ground rule of the trust score for a thick wing at low lift.

Section thickness adds speed to the flow in the gap below a wing near the
ground and lowers its lift. The vortex lattice has no thickness, so it gives
too much lift. An inviscid 3D panel solve overstates the effect, so it gives
too little lift. In a wind-tunnel test of wings with an 18 % thick section
the measured lift is between the two solvers:

* S. O. Kjelgaard and J. W. Paulson, Jr., "Effect of sweep and aspect ratio
  on the longitudinal aerodynamics of a spanloader wing in and out of ground
  effect", NASA TM-80199, 1981, https://ntrs.nasa.gov/citations/19810023576.
* J. W. Paulson, Jr. and S. O. Kjelgaard, "An experimental and theoretical
  investigation of thick wings at various sweep angles in and out of ground
  effect", NASA TP-2068, 1982, https://ntrs.nasa.gov/citations/19830001746.

The rule lowers the rating of both solvers when three conditions apply:

* Height: the clearance ratio of the ground proximity rule, h_min/c_max, is
  below the limits :data:`HEIGHTS` of the solver. It is the smallest clearance
  of the lattice sheet or of the panel skin divided by the largest physical
  chord.
* Thickness: the mean streamwise t/c of the main wing is
  :data:`MIN_THICKNESS` or more.
* Lift: the lift coefficient of the result on the area of the main wing is
  below the limit

  .. math::

     C_L < K \cos^2\Lambda \, \frac{AR}{AR + 2} \sqrt{t/c} \, \ln\frac{\bar c}{\bar h}

  A zero or a negative lift is also a low lift. :math:`\bar c` is the mean
  chord and :math:`\bar h` the mean clearance of the main wing,
  :math:`\Lambda` its quarter-chord sweep and K = :data:`LIFT_FACTOR`. The
  limit falls with the height, and it is zero at a mean clearance of one
  mean chord.

The limit is a fit, not a theory. ``validation/thick_wing_ground.py`` finds
the lift coefficient at which the ground lift gains of the two solvers differ
by 5 % of the lift, and compares it with the limit. The factor ``AR/(AR + 2)``
is the lift slope of an elliptic wing in the Lanchester–Prandtl lifting-line
theory divided by the section slope 2 pi. The factor ``cos^2`` is the dynamic
pressure ratio of the flow normal to the quarter-chord line, which sets the
pressures of a long swept wing (R. T. Jones, "Wing plan forms for high-speed
flight", NACA Report 863, 1947, https://ntrs.nasa.gov/citations/19930091936).

The height limits and the ratings are owner rules, with one set for each
solver. They are caps: they are not calibrated against measurements.

The effect of the thickness does not go to zero with the lift, so it can be
larger than the heuristic band ``uncertainty_CL`` of the trust score. The band
of a result with the rule is thus not smaller than this estimate of the effect:

.. math::

   \Delta C_L = 0.05\, C_{L,\mathrm{lim}} + r\, (C_{L,\mathrm{lim}} - C_L),
   \qquad r = \frac{t/2}{\bar h - t/2}

:math:`C_{L,\mathrm{lim}}` is the lift limit. The first term is the effect at
this limit (:data:`LEVEL`). The effect grows when the lift falls. The slope r
of the vortex lattice is the half thickness divided by the gap below the skin,
with the mean clearance :math:`\bar h` of the sheet. The lift of the 3D panel
method already contains the effect, so the same line has the slope r/(1 + r)
there. This is the half thickness divided by the clearance of the sheet, the
mean clearance of the skin plus t/2. The slope is an estimate, not a theory.
``validation/thick_wing_ground.py`` compares it with the measured effect.
"""

from __future__ import annotations

import functools
import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ventorum.core.datatypes import Aircraft, WingSection

#: Height limits h_min/c_max [-] of each solver. Below the first the rating is
#: at most MODERATE. Below the second the rating of the vortex lattice is at
#: most LOW, and the rating of the 3D panel method is UNRELIABLE.
HEIGHTS = {"vlm": (0.45, 0.30), "panel3d": (0.70, 0.30)}
#: Cap penalties [-] of the two height ranges (cap scores 0.80 and 0.60 of the
#: vortex lattice, 0.80 and 0.35 of the 3D panel method). The larger of this
#: penalty and the ground proximity penalty counts, so the ground penalty never
#: falls when the wing goes down.
PENALTIES = {"vlm": (0.20, 0.40), "panel3d": (0.20, 0.65)}
#: The solver names of the trust score and their entry in the two tables.
SOLVERS = {"vlm": "vlm", "viscous_vlm": "vlm", "panel3d": "panel3d", "3dp": "panel3d", "viscous_panel3d": "panel3d"}
#: Smallest mean streamwise thickness ratio t/c [-] of the main wing.
MIN_THICKNESS = 0.06
#: Factor K [-] of the lift limit.
LIFT_FACTOR = 1.6
#: Effect of the thickness at the lift limit, as a fraction of the lift [-].
LEVEL = 0.05
#: Largest half thickness [-] in the estimate of the effect, as a fraction of
#: the clearance of the lattice sheet. At 1 the skin is on the ground.
MAX_HALF_THICKNESS = 0.9

#: Start of the note [-]. The merged warnings of a sweep use it as the name.
LABEL = "Thick wing near the ground at low lift"
LATTICE_TEXT = (
    "the vortex lattice misses the lift loss from the section thickness, so it gives too much lift here. "
    "The 3D panel method gives too little lift here. Run it too and take the lift between the two results."
)
PANEL_TEXT = (
    "the 3D panel method overstates the lift loss from the section thickness, so it gives too little lift here. "
    "The vortex lattice gives too much lift here. Run it too and take the lift between the two results."
)
#: End of the lattice note with a viscous coupling: free-air polars have no
#: ground effect. Polars at the strip height hold the thickness effect, and
#: the solver then does not give the wing data to the rule.
FREE_POLAR_TEXT = " The free-air section polars do not correct this error."
#: End of the panel note with a viscous coupling, for a zero or negative lift
#: and for a positive lift. Two effects of the boundary layer change the lift.
#: It lowers the lift from the angle of attack and the camber, and it weakens
#: the suction that the thickness causes in the gap, which raises the lift.
#: Without a positive lift from the angle of attack and the camber, both raise
#: the lift, so the error is smaller. Else they compete: a small lift can rise
#: or fall, and a higher lift falls. The second text thus gives no direction.
COUPLED_TEXTS = (
    " The viscous coupling makes this error smaller. It does not remove it.",
    " The viscous coupling does not remove this error.",
)


@functools.lru_cache(maxsize=64)
def _outline_thickness(points: bytes) -> float:
    """Return the largest thickness of a section outline over its chord [-] from its (x, y) points as bytes."""
    from ventorum.airfoil import airfoil

    return float(airfoil(np.frombuffer(points).reshape(-1, 2)).to_unit_chord().max_thickness()[0])


def section_thickness(section: WingSection, default_shape: str | None = None) -> float | None:
    """Return the streamwise thickness ratio t/c [-] of a wing section, or None when it is not known.

    A NACA designation gives the value with its last two digits. Without a
    shape, *default_shape* applies, else the designation in the name of the
    section airfoil.
    """
    from ventorum.airfoil.naca import is_naca_designation

    spec = section.shape if section.shape is not None else default_shape
    if spec is None:
        spec = getattr(section.airfoil, "name", None)
        if not is_naca_designation(spec):
            return None
    if is_naca_designation(spec):
        return int(str(spec).strip()[-2:]) / 100.0
    from ventorum.geometry.lattice import _section_shape

    try:
        points = spec if isinstance(spec, np.ndarray) else _section_shape(spec).coords
        return _outline_thickness(np.asarray(points, dtype=float).tobytes())
    except ValueError:
        return None  # The solver reports a shape that it cannot use.


def main_wing(aircraft: Aircraft, default_shape: str | None = None, refs: dict | None = None) -> dict | None:
    """Return the data of a thick main wing, or None when the wing is thin or its section is not known.

    The rule describes the main surface and its mirror copies. The mean
    thickness ratio and the mean sweep use the wing area as the weight.
    *default_shape* is the section that the solver uses for a section
    without a shape.

    Parameters
    ----------
    aircraft : Aircraft
        The geometry.
    default_shape : str or None, optional
        NACA designation of a section without a shape.
    refs : dict or None, optional
        The automatic reference values of the aircraft, if the caller has
        them: projected span ``b_ref`` [m] and area ``S_ref`` [m^2].

    Returns
    -------
    dict or None
        ``surfaces`` (the indices of the main surface and its copies),
        ``area`` (projected area [m^2]), ``chord`` (mean chord [m]),
        ``t_over_c`` (mean t/c [-], rounded to 0.001) and ``lift`` (the lift
        limit [-] divided by the logarithm of the height ratio).
    """
    from ventorum.geometry.lattice import surface_reference_line

    parts = aircraft.reference_surfaces()
    sections = sorted(parts[0].sections, key=lambda s: s.y_frac)
    known = [(float(s.y_frac), t) for s in sections if (t := section_thickness(s, default_shape)) is not None]
    if not known:
        return None
    eta = np.linspace(0.0, 1.0, 101)
    chord = np.interp(eta, [s.y_frac for s in sections], [s.chord for s in sections])
    t_over_c = round(float(np.average(np.interp(eta, *zip(*known)), weights=chord)), 3)
    if t_over_c < MIN_THICKNESS:
        return None
    x_le, y, z = surface_reference_line(parts[0], eta)
    span2 = np.diff(y) ** 2 + np.diff(z) ** 2
    cos2 = span2 / (span2 + np.diff(x_le + 0.25 * chord) ** 2)
    refs = aircraft._auto_reference_values() if refs is None else refs
    span, area = refs["b_ref"], refs["S_ref"]
    aspect_ratio = span**2 / area
    return {
        "surfaces": tuple(i for i, s in enumerate(aircraft.surfaces) if any(s is part for part in parts)),
        "area": area,
        "chord": area / span,
        "t_over_c": t_over_c,
        "lift": (LIFT_FACTOR * float(np.average(cos2, weights=chord[1:] + chord[:-1]))
                 * aspect_ratio / (aspect_ratio + 2.0) * math.sqrt(t_over_c)),
    }


def on_main_wing(wing: dict, strip_surface: np.ndarray) -> np.ndarray:
    """Return True for each strip of the main wing. *strip_surface* has the surface index of each strip [-]."""
    on = strip_surface == wing["surfaces"][0]
    for index in wing["surfaces"][1:]:
        on = on | (strip_surface == index)
    return on


def case(wing: dict, clearance: float, CL: float, S_ref: float, share: float = 1.0) -> dict | None:
    """Return the trust input of one case near the ground, or None when the section polars hold the effect.

    Parameters
    ----------
    wing : dict
        The result of :func:`main_wing`.
    clearance : float
        Mean over the span of the main wing of the smallest height of each
        strip above the ground [m].
    CL : float
        Lift coefficient of the result on *S_ref* [-].
    S_ref : float
        Reference area of the result [m^2].
    share : float, optional
        Part of the wing area [-] whose section polar does not hold the
        height above the ground. It lowers the thickness ratio of the rule.

    Returns
    -------
    dict or None
        ``t_over_c`` [-], ``CL`` (on the area of the main wing [-]) and
        ``CL_limit`` [-]. The limit is 0 at a mean clearance of one mean
        chord or more. ``half_thickness`` is the half thickness divided by
        *clearance* [-] and ``area_ratio`` the area of the main wing divided
        by *S_ref* [-].
    """
    if round(wing["t_over_c"] * share, 3) < MIN_THICKNESS:
        return None
    limit = half = 0.0
    if 0.0 < clearance < wing["chord"]:
        limit = wing["lift"] * math.sqrt(share) * math.log(wing["chord"] / clearance)
        half = 0.5 * wing["t_over_c"] * share * wing["chord"] / clearance
    return {"t_over_c": wing["t_over_c"], "CL": CL * S_ref / wing["area"], "CL_limit": limit,
            "half_thickness": half, "area_ratio": wing["area"] / S_ref}


def thickness_effect(family: str, wing: dict) -> float:
    """Return the estimate of the thickness effect on the lift coefficient of a result with the rule [-].

    Parameters
    ----------
    family : {"vlm", "panel3d"}
        Entry of the solver in :data:`HEIGHTS`.
    wing : dict
        The result of :func:`case`.

    Returns
    -------
    float
        The effect on the reference area of the result (see the notes of this
        module).
    """
    half = wing["half_thickness"]
    if family == "vlm":
        half = min(half, MAX_HALF_THICKNESS)
        slope = half / (1.0 - half)
    else:
        slope = half / (1.0 + half)
    limit = wing["CL_limit"]
    return float((LEVEL * limit + slope * (limit - wing["CL"])) * wing["area_ratio"])


def outcome(solver: str | None, h_over_c: float | None, wing: dict | None) -> tuple[float, str, float] | None:
    """Return the penalty [-], the note and the thickness effect [-], or None when the rule does not apply.

    Parameters
    ----------
    solver : str or None
        Solver name as in :func:`ventorum.core.trust.evaluate_aerodynamic_trust`.
    h_over_c : float or None
        Clearance ratio h_min/c_max of the ground proximity rule [-].
    wing : dict or None
        The result of :func:`case`.

    Returns
    -------
    tuple of (float, str, float) or None
        The penalty of the height range, the note and the estimate of
        :func:`thickness_effect`.
    """
    name = (solver or "").lower()
    family = SOLVERS.get(name)
    if wing is None or h_over_c is None or family is None or not h_over_c < HEIGHTS[family][0]:
        return None
    lift, limit = wing["CL"], wing["CL_limit"]
    if not (limit > 0.0 and lift < limit):
        return None
    if family == "vlm":
        text = LATTICE_TEXT + (FREE_POLAR_TEXT if name == "viscous_vlm" else "")
    else:
        text = PANEL_TEXT + (COUPLED_TEXTS[int(lift > 0.0)] if name == "viscous_panel3d" else "")
    note = (f"{LABEL} (h_min/c_max={h_over_c:.3f}, t/c={wing['t_over_c']:.3f}, "
            f"wing CL={lift:.3f} < {limit:.3f}): {text}")
    return PENALTIES[family][int(h_over_c < HEIGHTS[family][1])], note, thickness_effect(family, wing)
