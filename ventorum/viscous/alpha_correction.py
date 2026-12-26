# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Viscous-inviscid coupling by angle-of-attack correction (V1, decambering with 2D polars).

This module couples the linear potential-flow solvers with
two-dimensional section polars: the vortex-lattice method
(``model="vlm"``), the linear lifting line (``model="llt"``) and the 3D
panel method of the thick surface (``model="panel3d"``, strip lift from
the surface pressure). The nonlinear lifting line is not a model of this
coupling: it reads the section polars itself. By default, one
correction angle ``delta_j`` [rad] per spanwise strip changes the
right-hand side of that strip (a uniform change of its section angle of
attack: the onset turns about the span axis ``n x c`` of the strip, in
the plane of its 2D section).
The panel method also supports a moment-only correction at the
inviscid effective angle (Düssler and Palacios 2024). It keeps the
pressure forces and adds only the change in the section couple.
All three models can instead read the section moment at fixed strip
lift (Sivells and Neely 1947). Only the equivalent 2D couple changes.
The wing keeps the one-variable forces and its finite-span moment increment.
For a vortex lattice with at least two panels along the chord,
two-variable decambering also matches the quarter-chord moment
of the equivalent section (Mukherjee and Gopalarathnam 2006, with
the moment correction of Stadlberger 2016). It uses a linear camber
slope (Glauert 1926) as the second mode. The finite wing keeps its
own chordwise loading and can unload at a free tip (Tuck 1993).
The lattice and the zero-lift shift use the same slope at the clean
control point of each panel.
The system matrix does not change, so its LU factorization is reused in
every iteration, for the response matrix of the corrections, for the
second branch of a post-stall case and for every condition of a sweep
whose matrix is the same.

Effective angle and flaps. Each strip of the lattice behaves like a 2D
section of the lattice model: ``cl = a_j (alpha_e - alpha0_j)``. For the
vortex-lattice method, ``a_j`` [1/rad] and ``alpha0_j`` [rad] come from
the lattice itself: the chordwise vortices, control points and boundary
normals of the strip (flap panels included) form a 2D discrete-vortex
section, and two right-hand sides (a uniform angle and the normal angles
of the panels) with one factorization give its lift slope and its
zero-lift angle (thin-airfoil theory; Katz and Plotkin 2001, discrete
vortex method). For the lifting line the section model is the strip
airfoil of the lattice (its ``a0`` and ``alpha_L0``, with the Glauert flap
shift on a deflected strip). The effective angle of strip j is then
``alpha_e,j = alpha0_j + cl_inv,j / a_j``, measured from the chord of the
clean section, and the viscous polar of the strip (flapped when the strip
has a deflected control) is read at ``alpha_v,j = alpha_e,j + delta_j``
by default. With two modes, the zero-lift shift is
``delta1_j + k_j delta2_j`` [rad]. Both polar reads include this shift
(Mukherjee, Gopalarathnam and Kim 2003, Eq. 10).
The flap is thus counted once: the lattice gives the inviscid flap effect
in ``cl_inv``, and ``alpha0_j`` takes it out of the effective angle.

Reference of a flapped lattice strip. The coarse lattice has a smaller
flap effect than thin-airfoil theory (the error falls as 1 / n_chord),
while a flapped polar carries the full flap effect. The coupling
therefore uses the departure of the polar from its own thin-airfoil
value, added to the lift of the lattice section (the decambering idea of
Mukherjee and Gopalarathnam 2006: only the departure from the linear
model is a correction). The thin-airfoil model of strip j has the slope
``a_j`` and the zero-lift angle
``alpha0_TA,j = alpha0_clean,j - tau(x_h) phi_j kappa_j``: the clean
section of the lattice (its camber tilt), the Glauert flap shift of the
polar flap (hinge ``x_h`` [-], deflection ``phi_j`` [rad]) and, when the
polar holds the ground height, the ground factor ``kappa_j`` of the flap
shift from a converged 2D discrete-vortex section with images (1 in free
air). When the coupling adds the flap to one polar of a ground height, the
polar holds the clean section at a larger angle, and ``alpha0_TA,j`` gives the
lift of this section (:func:`_clean_section_lift`). The target lift is
``cl_target = cl_visc(alpha_v) - a_j (alpha0_j - alpha0_TA,j)``. In the
one-variable model a thin-airfoil polar then gives zero correction at
any chordwise panel count. The two-variable model also requires the
moment residual to vanish for this identity to hold. Strips
without a deflected control and the lifting line (whose strip airfoil
already has the Glauert shift) have ``alpha0_TA,j = alpha0_j``: no change.

Ground effect. When the polar of a strip has the ground height (a table
with a height axis or a source with ground support), the 2D section of
the vortex-lattice or lifting-line strip also has its images in the
ground, so the 2D ground effect is not counted twice. The section of the
lifting line is its bound vortex with one image, and the section point of
the solver (:func:`_llt_section_slopes`). The images are in the ground line of
the section plane of the strip: a point at the height ``h`` has the
distance ``h / cos(Gamma_g)`` from that line, with ``Gamma_g`` the angle of
the span axis from the ground plane (the 3D panel coupling uses the same
line). The polar is read at the same section-plane height
``h / (c cos(Gamma_g))`` in every coupling. The images lower the speed along
the chord and thus the lift of the camber and of a flap. Such a section then
uses the full boundary condition of its panels (:func:`_normal_slopes`), so
this loss is not counted twice. A free-air polar is read with
the free-air section relation. A strip steeper than
``STEEP_STRIP_LIMIT_DEG`` (60 deg, a code setting) to the ground plane is not a section above a parallel ground: it uses
free-air section data (a source runs without the height) and a section
relation without images, with a trust note. A ground table has no
free-air data, so a steep strip with a ground table is refused.

One polar with ``h_over_c``, or a table with one height entry, holds the
images of that height only, and not their change with the height. Its
section relation has the images at the height of the polar, also in free air
and on a steep strip (:func:`_polar_ground_lines`). The images of the wing
then give the change of the lift from this height to that of the strip.

Lift definitions. The lift ``cl_inv`` of a lattice strip
is its circulation lift ``2 Gamma / (V c)``, and the section relation and
the ground factor ``kappa`` also come from circulations. On a strip of the
lifting line, ``V`` is the speed of the onset in the section plane, without
the flow along the bound vortex, and the correction turns this onset
(:func:`ventorum.aero.section_speed.section_onset`). The reported strip
``Cl`` stays on the speed of the whole onset. Near a wall the
force (pressure) lift of a section differs from its circulation lift
(Coulliette and Plotkin 1996). The two can differ even in free air.
At all heights the lattice residual uses ``TabulatedAirfoil.Cl_circulation``
when available. Otherwise it uses ``Cl``. A ground polar without
circulation data also gives a trust note.
The reported loads are the Kutta-Joukowski
forces of the lattice with the local velocity, images included: the force
on the wing.

Residual and Newton iteration for the one-variable model::

    cl_inv(delta) = cl_inv(0) - D delta
    alpha_v(delta) = alpha0 + cl_inv(delta) / a + delta
    r(delta) = cl_inv(delta) - cl_visc(alpha_v(delta)) + a (alpha0 - alpha0_TA)
    J = -(I - diag(m / a)) D - diag(m),   m = dcl_visc / dalpha at alpha_v

with a backtracking line search, an optional under-relaxation factor and
a damped fixed-point step when the Newton step fails. If the lifting
line fails past stall, first use the trajectory for Newton starts only.
If these fail, use the stall tags of Wu, Gopalarathnam and Kim (2005,
NASA NTRS 20050207439) to select the target crossing at each step.
Test the strip equations, circulation and strip angles in both passes.
Check a successful restart against continuation from a clean adjacent root.

References
----------
* J. C. Sivells and R. H. Neely, "Method for Calculating Wing
  Characteristics by Lifting-Line Theory Using Nonlinear Section
  Lift Data", NACA Report 865, 1947, Eqs. 18 and 19.
* J. B. Tseng and C. E. Lan, NASA TP-2828, 1988 (alpha-reduction coupling
  of a vortex lattice with section data).
* C. P. van Dam, J. C. Vander Kam and P. C. Paris, "Design-Oriented
  High-Lift Methodology for General Aviation and Civil Transport Aircraft",
  Journal of Aircraft 38(6), 2001, pp. 1076-1084.
* S. Gallay and E. Laurendeau, "Nonlinear Generalized Lifting-Line Coupling
  Algorithms for Pre/Poststall Flows", AIAA Journal 53(7), 2015,
  pp. 1784-1792.
* R. Mukherjee and A. Gopalarathnam, "Poststall Prediction of
  Multiple-Lifting-Surface Configurations Using a Decambering Approach",
  Journal of Aircraft 43(3), 2006, pp. 660-668.
* F. Wu, A. Gopalarathnam and S. Kim, "Post-Stall Aerodynamic Modeling
  and Gain-Scheduled Control Design", AIAA 2005-6169, NASA NTRS
  20050207439, pp. 2-3.
* R. Mukherjee, A. Gopalarathnam and S. Kim, AIAA Paper 2003-1097,
  Eq. 10 and the single-variable rule for methods without section moments.
* K. F. Stadlberger, "Modelling and Performance Aspects of Coanda Flap
  Systems", doctoral dissertation, Technical University of Munich,
  2016, mediaTUM 1307255, Sec. 3.5.2 (finite-wing correction).
* S. Düssler and R. Palacios, "Enhanced Unsteady Vortex Lattice
  Aerodynamics for Nonlinear Flexible Aircraft Dynamic Simulation",
  AIAA Journal, 2024, Eqs. 11, 12 and 15, doi:10.2514/1.J063174.
* E. O. Tuck, "Some accurate solutions of the lifting surface integral
  equation", J. Austral. Math. Soc. Ser. B 35, 1993, pp. 127-144.
* H. Glauert, "Theoretical Relationships for an Aerofoil with Hinged
  Flap", ARC R&M 1095, 1927 (thin-airfoil flap shift).
* H. Glauert, "The Elements of Aerofoil and Airscrew Theory", Cambridge
  University Press, 1926 (thin-airfoil theory, flap effectiveness).
* J. Katz and A. Plotkin, "Low-Speed Aerodynamics", 2nd ed., Cambridge
  University Press, 2001 (discrete vortex method, method of images).
* C. Coulliette and A. Plotkin, "Aerofoil ground effect revisited", The
  Aeronautical Journal 100, 1996 (pressure lift and circulation lift of a
  section in ground effect).
* ISO 2533:1975 (ISA sea-level dynamic viscosity of air).
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import math
import re
import time
import warnings
from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np
import scipy.linalg
from scipy.interpolate import PPoly
from scipy.optimize import brentq

from ventorum.aero.loads import compute_loads, max_onset_speed, near_field_shares, prandtl_glauert_beta
from ventorum.core.constants import MU_SL
from ventorum.aero.polar_table import PolarTable, _SourcePolar, source_supports_ground
from ventorum.aero.polars import blend_tabulated
from ventorum.aero.section_couple import (
    couple_axis_parts,
    couple_geometry,
    section_plane_couple,
    zero_lift_couple,
)
from ventorum.aero.section_speed import (
    STEEP_STRIP_LIMIT_DEG,
    image_velocity,
    section_axis,
    section_onset,
    section_speed_ratio,
    zero_lift_direction,
)
from ventorum.aero.system import GroundPlane, UnknownMap, freestream_direction, has_rates, rotation_velocity
from ventorum.core import _thick_wing
from ventorum.core.datatypes import (
    Aircraft,
    FlightCondition,
    LiftingSurface,
    LinearAirfoil,
    SolverResult,
    SolverSettings,
    TabulatedAirfoil,
    _LiftLookup,
    _same_interpolation,
)
from ventorum.core.errors import InputError, ValidityError
from ventorum.core.trust import (
    FLOAT32_RESIDUAL_WARNING,
    REFINEMENT_RESIDUAL_UNRELIABLE,
    _INFLOW_EDGE_NOTE,
    _largest_lift_point,
    _SAW_TOOTH_RUN,
    _sign_change_run,
    _evaluate_aerodynamic_trust_case,
    _inflow_wake_load,
    _strip_spike_note,
    _apply_post_stall_branch_trust,
    cap_refinement_trust,
    _llt_sweep_notes,
    _lift_curve_start,
    _limits_at,
    _llt_weissinger_mask,
    evaluate_aerodynamic_trust,
    _joint_slit_error,
    _near_field_input,
    lattice_error_inputs,
    lattice_spanwise_stats,
    polar_coverage_note,
    polar_gap_note,
    polar_limits,
    polar_stats,
    trailing_edge_clearance,
)
from ventorum.geometry.controls import deflected_airfoil, flap_effectiveness, flap_moment_derivative
from ventorum.geometry.lattice import (
    VortexLattice,
    _AirfoilBlender,
    _sorted_sections,
    _surface_eta,
    resolve_spacing,
    section_cl,
    section_cl_slope,
    section_cd,
    section_cm,
)
from ventorum.solvers.core import (
    _assemble_llt_linear,
    _llt_strip_data,
    _unknown_map,
    assemble_vlm,
    check_asymmetric_seed,
)
from ventorum.solvers.factory import make_solver
from ventorum.solvers.lattice_base import (
    _cpu_dispatch,
    _ground_chord,
    _thick_wing_input,
    as_aircraft,
    main_surface_strip_count,
    quarter_chord_sweep_deg,
)
from ventorum.utils.parallel import blas_single_thread, solve_threads
from ventorum.utils.validation import check_polar_height, validate_aircraft
from ventorum.viscous.coverage import extend_sources, extension_note, new_knots, run_source_jobs, strip_coverage

__all__ = [
    "BRANCH_CL_DIFFERENCE",
    "SOURCE_ALPHAS_DEG",
    "STALL_START_MARGIN_DEG",
    "STEEP_STRIP_LIMIT_DEG",
    "solve_viscous",
    "strip_reynolds_number",
]

#: Angles of attack [deg] that a section polar source computes for each
#: strip polar. The range -15 to 25 deg in steps of 0.5 deg is a code
#: setting, not from a source; no measurement in the code or its tests
#: supports it.
SOURCE_ALPHAS_DEG = np.arange(-15.0, 25.0 + 1e-9, 0.5)

#: Two converged solutions are different branches when their CL differ by
#: more than this value [-]. A code setting, not from a source. It is 1000
#: times the default convergence tolerance of the strip Cl residual (1e-6),
#: so two solutions of the same branch do not count as two branches.
BRANCH_CL_DIFFERENCE = 1e-3

#: Smallest asymmetry measure max|G - G_mirror| / max|G| [-] of a converged
#: seeded result that counts as an asymmetric root for the post-stall branch
#: rule. A seeded start can decay to the symmetric root (below 1e-6 on the
#: fold wing, 16 panels, 6 deg, seed 0.02), while the measured asymmetric
#: roots are 0.019 to 0.56 with the V1 lattice coupling. The limit 1e-3 sits
#: in this gap.
_ASYMMETRIC_ROOT_LIMIT = 1.0e-3

#: The branch search starts once with every strip this angle [deg] past
#: the stall extremum of its polar (stalled start) and once with every
#: strip this angle towards attachment (attached start). At negative stall
#: the extremum is the Cl minimum and the directions reverse. A code setting, not from a
#: source; no measurement in the code or its tests supports the value.
STALL_START_MARGIN_DEG = 5.0

#: Smallest absolute correction [rad] on a strip that the coupling refuses
#: (90 deg). A strip needs a correction of about its own incidence to lose all
#: its lift, so a state with a larger turn closes the strip equations without a
#: physical meaning. An attached wing with a polar table that is too short keeps
#: its result (see :func:`_refuse_large_correction`). A code limit, not from a
#: source. In the two-variable mode the correction of a strip is its largest
#: turn on the chord (see :func:`_decambering_turn`).
_CORRECTION_LIMIT = 0.5 * np.pi

#: Smallest part of the span [-] of a surface that must read inside its polar
#: table for the short-table exception of the correction limit. A code limit, not
#: from a source: with more held strips the table does not describe the surface.
_SHORT_TABLE_INSIDE = 0.5

#: Largest lift error [-], relative to the lift, that the coupling accepts from
#: strips outside their polar table. The rating of a result with a larger estimate
#: (:func:`_held_lift_change`) is UNRELIABLE. The value is a decision.
#: ``validation/v1_panel_short_table.py`` shows that the estimate gives the lift
#: error, and that the angle of the correction does not.
_HELD_LIFT_LIMIT = 0.05

#: Lift error [-] that the same rule accepts at any lift coefficient. It is the smallest
#: uncertainty band of CL (:func:`ventorum.core.trust.uncertainty_bands`), so the band of
#: each rating contains a smaller error. The lift of an antisymmetric load is zero, and
#: round-off would decide its rating without this value.
_HELD_LIFT_FLOOR = 0.015

#: Angle [rad] from the zero-lift angle past which each section is stalled (30 deg), also when its polar
#: table ends before the stall. The same rule then gives no estimate of the lift. A code setting.
_STALLED_ANGLE = np.radians(30.0)

#: Hinge height of a control surface for a polar source, as a fraction of
#: the local thickness [-] (ControlSurface has no hinge height).
SOURCE_Y_HINGE = 0.5

#: Chordwise panels of the converged 2D discrete-vortex section that gives
#: the ground factor of the thin-airfoil flap shift [-].
GROUND_FLAP_REFERENCE_PANELS = 256

#: Trust and runtime warning when a thick section polar runs with a flap in ground effect.
_THICK_GROUND_FLAP_NOTE = (
    "The ground factor of the flap increment is a thin-airfoil value; "
    "for thick sections below h/c 0.30 it can differ by more than 2 % "
    "(about 0.1 to 0.2 deg of flap shift)."
)

#: Trust and runtime warning when a ground-effect polar gives no circulation lift.
_GROUND_LIFT_NOTE = (
    "A section polar in ground effect gives no circulation lift (Cl_circulation); "
    "the coupling compares the circulation lift of the lattice with the Cl of the polar. "
    "When that Cl is the pressure lift, the two lift definitions differ near the ground "
    "(Coulliette and Plotkin 1996) and the coupled lift is too low at small h/c."
)

#: Relative difference of the height of a strip and of its one ground polar [-] above which the result has a
#: note. A code setting.
_POLAR_HEIGHT_TOLERANCE = 0.01

#: Start of the note about section polars of another ground height (:meth:`_StripPolars.height_note`).
_POLAR_HEIGHT_NOTE = "Section polar of another ground height:"

_SECTION_COMPRESSIBILITY_NOTE = (
    "The viscous coupling has no section compressibility rule: the section relation "
    "has no Prandtl-Glauert factor at nonzero Mach. The effective angle and polar "
    "lookup can differ from the compressible inviscid section quantities."
)

#: Notes that warn once per call of :func:`solve_viscous`.
_ONCE_PER_CALL_NOTES = frozenset({_THICK_GROUND_FLAP_NOTE, _GROUND_LIFT_NOTE, _POLAR_HEIGHT_NOTE})

_NACA_NAME = re.compile(r"^\s*(?:naca)?\s*(\d{4,5})\s*$", re.IGNORECASE)


# ═══════════════════════════════════════════════════════════════════════════════
# Strip data
# ═══════════════════════════════════════════════════════════════════════════════

def strip_reynolds_number(
    condition: FlightCondition,
    chord: float,
    mu: float = MU_SL,
) -> float:
    """Return the Reynolds number of a strip.

    Parameters
    ----------
    condition : FlightCondition
        Flight condition: speed ``V_inf`` [m/s] and density ``rho``
        [kg/m^3]. The condition has no viscosity field.
    chord : float
        Local chord [m].
    mu : float
        Dynamic viscosity [Pa s]. Default: the single ISA sea-level
        constant of the package, :data:`ventorum.core.constants.MU_SL`.

    Returns
    -------
    float
        ``rho V c / mu`` [-].
    """
    return float(condition.rho) * float(condition.V_inf) * float(chord) / float(mu)


def _strip_control(lattice: VortexLattice, aircraft: Aircraft, s: int) -> tuple[float, float | None]:
    """Return the flap deflection [deg] and the hinge [-] of strip *s* (0 and None without a control).

    On a vortex lattice with chordwise controls the deflection is the
    chord-weighted mean of the join over the strip, the angle that turns
    the control point and its normal. A strip in the join at a control side
    edge thus has a partial deflection (see
    :class:`ventorum.geometry.controls.ControlJoinField`).
    """
    field = lattice.geom_cache.get("flap_field")
    if field is not None:
        if not np.isfinite(field["hinge"][s]) or field["strip_angle"][s] == 0.0:
            return 0.0, None
        return float(np.degrees(field["strip_angle"][s])), float(field["hinge_x_c"][s])
    surf = aircraft.surfaces[int(lattice.strip_surface[s])]
    eta = abs(float(lattice.eta[s]))
    is_right = bool(lattice.strip_is_right[s])
    for c in getattr(surf, "controls", []) or []:
        if c.eta_start - 1e-9 <= eta <= c.eta_end + 1e-9:
            if getattr(surf, "mirror_y", False):
                delta = c.deflection if c.symmetric else -c.deflection
            else:
                delta = c.deflection if (c.symmetric or is_right) else -c.deflection
            if delta == 0.0:
                return 0.0, None
            return float(np.degrees(delta)), float(c.hinge_x_c)
    return 0.0, None


def _base_airfoil(aircraft: Aircraft, lattice: VortexLattice, s: int) -> Any:
    """Return the section airfoil of strip *s* without a flap deflection."""
    surf = aircraft.surfaces[int(lattice.strip_surface[s])]
    return _AirfoilBlender(_sorted_sections(surf)).at(abs(float(lattice.eta[s])))


def _section_spec(section: Any) -> Any:
    """Return the shape of a wing section for a polar source, or None."""
    if section.shape is not None:
        return section.shape
    name = str(getattr(section.airfoil, "name", "") or "")
    if _NACA_NAME.match(name):
        return name
    return None


def _source_section(spec: Any, keep_reference: bool = True) -> tuple[Any, str]:
    """Return the section argument of a polar source and its memo key.

    A shape goes to the source at unit chord with the leading edge at the
    origin, not rotated (:meth:`ventorum.airfoil.AirfoilShape.to_unit_chord`).
    Thus a shape of any size and position gives the strip polar of the
    unit-chord section (the height h/c and the hinge x/c of the strip are in
    chords), and a scaled copy has the same memo key.

    A shape without a stored reference geometry goes as points. A shape
    with a stored reference geometry (for example a pre-flapped section,
    whose reference is the chord line of the section before the
    deflection) goes as the mapped :class:`ventorum.airfoil.AirfoilShape`:
    its own :meth:`~ventorum.airfoil.AirfoilShape.to_unit_chord` maps the
    reference with the points, so the source keeps it. The memo key then
    also holds the mapped reference geometry.

    Alpha frame. The map does not turn the section, so the source
    measures the angle of attack from the x axis of the section as given.
    The vortex-lattice mean line measures it from its own chord line, from
    the point farthest from the trailing-edge midpoint to that midpoint.
    For some cambered sections (for example NACA 4412) the two frames
    differ by about 0.2 deg; the theory manual of the viscous alpha
    correction gives the values. This difference is not corrected.

    Parameters
    ----------
    spec : Any
        Section shape: a NACA designation, an AirfoilShape, points or a
        coordinate file (see :func:`ventorum.airfoil.airfoil`).
    keep_reference : bool, optional
        True (default) to give a shape with a stored reference geometry as
        an AirfoilShape. False gives the points only (for a source that
        takes points, not shapes).

    Returns
    -------
    tuple
        The section argument (a NACA name, points (N, 2) [chord units] or
        an AirfoilShape) and its memo key.
    """
    from ventorum.airfoil import airfoil

    if isinstance(spec, (str, int, np.integer)) and _NACA_NAME.match(str(spec)):
        digits = _NACA_NAME.match(str(spec)).group(1)  # type: ignore[union-attr]
        return f"naca {digits}", f"naca {digits}"
    shape = airfoil(spec)
    if shape.reference is None or not keep_reference:
        coords = np.asarray(airfoil(shape.coords).to_unit_chord().coords, dtype=float)
        key = hashlib.sha256(np.round(coords, 9).tobytes()).hexdigest()
        return coords, key
    unit = shape.to_unit_chord()
    ref = unit.reference
    ref_values = np.array([*ref.leading_edge, *ref.trailing_edge, float(ref.chord_ref)], dtype=float)
    digest = hashlib.sha256(np.round(np.asarray(unit.coords, dtype=float), 9).tobytes())
    digest.update(b"reference")
    digest.update(np.round(ref_values, 9).tobytes())
    return unit, digest.hexdigest()


def _takes_shape(source: Any) -> bool:
    """Return True if the polar source takes an AirfoilShape as its section (Ventorum-2D)."""
    from ventorum.aero.polar_source_v2d import Ventorum2DPolarSource

    return isinstance(source, Ventorum2DPolarSource)


def _strip_sections(aircraft: Aircraft, lattice: VortexLattice, s: int) -> list[tuple[Any, float]]:
    """Return the bracketing section shapes of strip *s* and their weights.

    Raises
    ------
    ValueError
        If a needed section has no shape: no silent default section.
    """
    surf = aircraft.surfaces[int(lattice.strip_surface[s])]
    secs = _sorted_sections(surf)
    eta = abs(float(lattice.eta[s]))
    fr = [float(sec.y_frac) for sec in secs]
    if eta <= fr[0]:
        picks = [(secs[0], 1.0)]
    elif eta >= fr[-1]:
        picks = [(secs[-1], 1.0)]
    else:
        j = int(np.clip(np.searchsorted(fr, eta, side="right") - 1, 0, len(fr) - 2))
        span = fr[j + 1] - fr[j]
        w = 0.0 if span <= 0.0 else (eta - fr[j]) / span
        picks = [(secs[j], 1.0 - w), (secs[j + 1], w)]
    out = []
    for sec, w in picks:
        if w <= 1e-12:
            continue
        spec = _section_spec(sec)
        if spec is None:
            raise ValueError(
                f"Surface {surf.name!r}: the section at y_frac={sec.y_frac:g} has no shape for the "
                "polar source. Set WingSection.shape (a NACA designation or coordinates), name its "
                "airfoil with a NACA designation, or give a PolarTable or a TabulatedAirfoil."
            )
        out.append((spec, float(w)))
    return out


def _strip_thickness_ratio(aircraft: Aircraft, lattice: VortexLattice, s: int, cand: Any = None) -> float:
    """Return the thickness-to-chord ratio t/c [-] of strip *s*, or 0.0 if not found.

    The ratio is the largest thickness of the section at unit chord
    (:meth:`ventorum.airfoil.AirfoilShape.to_unit_chord`), so a section
    given in another length unit gives the same t/c.
    """
    surf = aircraft.surfaces[int(lattice.strip_surface[s])]
    secs = _sorted_sections(surf)
    eta = abs(float(lattice.eta[s]))
    fr = [float(sec.y_frac) for sec in secs]
    if eta <= fr[0]:
        picks = [(secs[0], 1.0)]
    elif eta >= fr[-1]:
        picks = [(secs[-1], 1.0)]
    else:
        j = int(np.clip(np.searchsorted(fr, eta, side="right") - 1, 0, len(fr) - 2))
        span = fr[j + 1] - fr[j]
        w = 0.0 if span <= 0.0 else (eta - fr[j]) / span
        picks = [(secs[j], 1.0 - w), (secs[j + 1], w)]

    t_vals = []
    w_sum = 0.0
    for sec, w in picks:
        if w <= 1e-12:
            continue
        spec = _section_spec(sec)
        if spec is not None:
            try:
                from ventorum.airfoil import airfoil

                af = airfoil(spec).to_unit_chord()
            except (KeyError, ValueError):
                continue
            t_vals.append(w * float(af.max_thickness()[0]))
            w_sum += w
    if w_sum > 0.0:
        return float(sum(t_vals) / w_sum)

    if isinstance(cand, PolarTable) and isinstance(cand.source_info.get("section"), str):
        try:
            from ventorum.airfoil import airfoil

            return float(airfoil(cand.source_info["section"]).to_unit_chord().max_thickness()[0])
        except (KeyError, ValueError):
            pass
    return 0.0


# ═══════════════════════════════════════════════════════════════════════════════
# Section polars of the strips
# ═══════════════════════════════════════════════════════════════════════════════

class _StripPolars:
    """Resolve the section polar of each strip; memo over the conditions of one call.

    A dict of polars maps a strip index, a surface name, an airfoil name or
    ``"default"`` to a polar. A key that matches none of these raises a
    ``ValueError``. A strip without an entry uses the section airfoil of the
    geometry; ``last_fallback`` flags these strips of the last
    :meth:`resolve` call, and :meth:`fallback_note` gives the trust note.
    """

    def __init__(self, polars: Any, aircraft: Aircraft, *, coupled: bool = False,
                 fixed_lift: bool = False) -> None:
        if polars is None:
            raise ValueError("polars must be a PolarTable, a SectionPolarSource, an airfoil or a dict.")
        self.polars = polars
        self.aircraft = aircraft
        self._coupled = coupled
        self._fixed_lift = fixed_lift
        self._force_tables = {}
        self._memo: dict[Any, TabulatedAirfoil] = {}
        self._source_dropped: dict[Any, int] = {}
        self._last_dropped: dict[int, int] = {}
        self._table_memo: dict[Any, tuple[TabulatedAirfoil, bool, int]] = {}
        self._deflected_memo: dict[Any, Any] = {}
        self._memo_inputs: dict[int, Any] = {}
        self._polar_counts: dict[int, int] = {}
        self._extensions = {}
        self._shifted = {}
        self._blend_weights = {}
        self.last_extended: list[dict[str, Any]] = []
        self._keys_checked = False
        self.last_fallback = np.zeros(0, dtype=bool)
        self.last_steep = np.zeros(0, dtype=bool)
        self.last_polar_height = np.zeros(0)
        self.last_image_height = np.zeros(0)
        self.last_flap_factor = np.zeros(0)
        self._height_note: str | None = None
        self.last_components: list[list[Any]] = []
        self.last_surface_names: list[str] = []

    def _force_polar(self, i, polar):
        """Keep the lift and drag laws when a moment coefficient is not finite."""
        if not self._fixed_lift or not _invalid_moment_data(polar):
            return polar
        self.last_invalid_cm[i] = True
        if isinstance(polar, LinearAirfoil):
            # The force lookup does not use Cm0. Keep the original object.
            return polar
        # A table builds all interpolators together. Give the force lookup
        # a separate cache without Cm. Keep subclass state and source links.
        # The normal copy calls clone(), which can discard the subclass.
        key = id(polar)
        if key not in self._force_tables:
            self._memo_inputs[key] = polar
            view = object.__new__(type(polar))
            attrs, slots = object.__getstate__(polar)
            if attrs:
                vars(view).update(attrs)
            for name, value in slots.items():
                object.__setattr__(view, name, value)
            view.Cm_data = None
            self._force_tables[key] = view
        return self._force_tables[key]

    def _combine(self, i):
        """Blend the force tables after the first read or a live extension."""
        parts = self.last_components[i]
        if len(parts) == 1:
            return parts[0]
        return self._force_polar(i, blend_tabulated(*parts, self._blend_weights[i]))

    def check_keys(self, lattice: VortexLattice) -> None:
        """Refuse dict keys that match no strip, surface or airfoil name.

        Raises
        ------
        ValueError
            If a key of the polar dict is not a strip index of *lattice*, a
            surface name, an airfoil name of a section or ``"default"``. The
            message lists the valid keys.
        """
        if self._keys_checked or not isinstance(self.polars, dict):
            return
        surfaces = {str(surf.name) for surf in self.aircraft.surfaces if surf.name}
        airfoils = {str(getattr(sec.airfoil, "name", "") or "")
                    for surf in self.aircraft.surfaces for sec in surf.sections}
        airfoils |= {str(getattr(_base_airfoil(self.aircraft, lattice, s), "name", "") or "")
                     for s in range(lattice.n_strips)}
        airfoils.discard("")
        n = int(lattice.n_strips)
        unknown = []
        for key in self.polars:
            if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
                if 0 <= int(key) < n:
                    continue
            elif isinstance(key, str) and (key == "default" or key in surfaces or key in airfoils):
                continue
            unknown.append(key)
        if unknown:
            raise ValueError(
                f"The polar dict keys {unknown!r} match no strip, surface or airfoil. Valid keys: "
                f"strip indices 0 to {n - 1}, surface names {sorted(surfaces)}, airfoil names "
                f"{sorted(airfoils)} and 'default'."
            )
        self._keys_checked = True

    def _entry(self, lattice: VortexLattice, s: int) -> tuple[Any, bool]:
        """Return the polar of strip *s* and True when it falls back to the section airfoil."""
        if not isinstance(self.polars, dict):
            return self.polars, False
        surf = self.aircraft.surfaces[int(lattice.strip_surface[s])]
        base = _base_airfoil(self.aircraft, lattice, s)
        for key in (s, surf.name, getattr(base, "name", None), "default"):
            if key is not None and key in self.polars:
                return self.polars[key], False
        return base, True

    def _candidate(self, lattice: VortexLattice, s: int) -> Any:
        return self._entry(lattice, s)[0]

    def mirror_differs(self, lattice: VortexLattice) -> bool:
        """Return True when a strip and its mirror strip get different polar entries.

        Only a polar dict can give them different entries. The symmetric half
        system resolves the right strips only, so it is valid only when every
        left strip has the same entry (the same object) as its mirror strip.
        """
        if not isinstance(self.polars, dict):
            return False
        mirror = np.asarray(getattr(lattice, "strip_mirror", np.empty(0)), dtype=int)
        right = np.asarray(lattice.strip_is_right, dtype=bool)
        for s in np.flatnonzero(~right):
            m = int(mirror[s]) if s < mirror.size else -1
            if m >= 0 and self._entry(lattice, int(s))[0] is not self._entry(lattice, m)[0]:
                return True
        return False

    def fallback_note(self, lattice: VortexLattice, strips: np.ndarray) -> str | None:
        """Return the trust note of the strips of the last resolve without a dict entry, or None."""
        flags = self.last_fallback
        if flags.size == 0 or not np.any(flags):
            return None
        names = sorted({str(self.aircraft.surfaces[int(lattice.strip_surface[s])].name)
                        for s in np.asarray(strips)[flags]})
        return (
            f"{int(np.sum(flags))} of {len(flags)} strips (surfaces {', '.join(names)}) have no entry "
            "in the polar dict; they use the section airfoil of the geometry."
        )

    def steep_note(self) -> str | None:
        """Return the trust note of the steep strips of the last resolve that use free-air data, or None."""
        count = int(np.sum(self.last_steep))
        if count == 0:
            return None
        return (
            f"{count} of {len(self.last_steep)} strips are steeper than {STEEP_STRIP_LIMIT_DEG:g} deg "
            "to the ground plane; they use free-air section data (no 2D ground effect in their polar "
            "or in their section relation)."
        )

    def zero_moment_note(self, lattice: VortexLattice, strips: np.ndarray) -> str | None:
        """Return the trust note of the strips that read a ground polar whose Cm values are all zero, or None.

        A column of zeros is a moment: the section has none. The ground moment of the lattice section then counts
        as not held by the polar. Zeros are often a placeholder for missing data, so the result says so.
        """
        count = sum(bool(np.isfinite(height)) and _zero_moment_column(self._candidate(lattice, int(s)))
                    for height, s in zip(self.last_image_height, strips))
        if count == 0:
            return None
        return (
            f"{count} of {len(strips)} strips read a ground polar whose Cm values are all zero. The coupling takes "
            "them as a section without pitching moment. If the zeros are a placeholder, give the polar no Cm data."
        )

    def height_note(self) -> str | None:
        """Return the trust note of the strips of the last resolve whose one ground polar has another height, or None."""
        return self._height_note

    def _compare_heights(
        self, uses_height: np.ndarray, strip_height: np.ndarray, steep: np.ndarray, free_air: bool
    ) -> None:
        """Set the flag of the strips at the height of their one-height polar [chord]. Write the note about the others."""
        polar_height = self.last_polar_height
        one = np.isfinite(polar_height)
        self._height_note = None
        if not np.any(one):
            return
        if not free_air:
            # A steep strip is not a section above a parallel ground: it has no such height.
            near = np.abs(strip_height[one] / polar_height[one] - 1.0) <= _POLAR_HEIGHT_TOLERANCE
            uses_height[one] = near & ~steep[one]
        other = one & ~uses_height
        if not np.any(other):
            return

        def listed(values: np.ndarray) -> str:
            low, high = f"{values.min():.3g}", f"{values.max():.3g}"
            return f"h/c {low}" if low == high else f"h/c {low} to {high}"

        places, better = [], []
        level = other & ~steep
        if free_air:
            places.append("in free air")
            better.append("a free-air polar")
        elif np.any(level):
            places.append(f"at {listed(strip_height[level])}")
            better.append("a polar table with a height axis")
        if np.any(other & steep):
            places.append(f"steeper than {STEEP_STRIP_LIMIT_DEG:g} deg to the ground plane")
            better.append("a free-air polar for the steep strips")
        self._height_note = (
            f"{_POLAR_HEIGHT_NOTE} {int(other.sum())} of {one.size} strips are {' or '.join(places)}, but each reads one "
            f"polar that was made at {listed(polar_height[other])}. The wing solver gives the change of the inviscid lift "
            "from this height to the strip, the vortex lattice and the lifting line without the thickness of the section. "
            "The other effects of the ground stay those of the height of the polar. They can be large when one of the two "
            f"heights is below one chord. Use {' and '.join(better)}."
        )

    def gap_flags(self, alpha_v: np.ndarray) -> np.ndarray:
        """Flag reads [rad] inside a gap of either component of a strip."""
        return np.array([
            any(getattr(p, "has_gaps", False) and p.in_gap(float(a)) for p in parts)
            for parts, a in zip(self.last_components, alpha_v)
        ], dtype=bool)

    def gap_note(self, alpha_v: np.ndarray) -> str | None:
        """Return the trust note of the strips that read a polar inside a bridged interval, or None.

        Parameters
        ----------
        alpha_v : np.ndarray
            Angle [rad] at which each strip of the last :meth:`resolve`
            call reads its polar.

        Returns
        -------
        str or None
            The note (see :func:`ventorum.core.trust.polar_gap_note`) when
            a polar of the last resolve has a bridged interval (gap mask),
            else None.
        """
        comps = self.last_components
        polars = {id(p): p for parts in comps for p in parts}
        if not any(getattr(p, "has_gaps", False) for p in polars.values()):
            return None
        reads = int(self.gap_flags(alpha_v).sum())
        # Equal memo inputs share an object. Keep the diagnostic count of
        # the separate strip polars that these objects replace.
        dropped = sum(self._last_dropped.get(k, 0) * self._polar_counts.get(k, 1) for k in polars)
        return polar_gap_note(reads, len(comps), dropped,
                              sum(self._polar_counts.get(k, 1) for k, p in polars.items()
                                  if getattr(p, "has_gaps", False)))

    def two_solution_flags(self, alpha_v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Flag reads [rad] whose PCHIP interpolation uses a two-solution flagged angle of a strip polar.

        A strip reads the interval between the two nearest table angles of
        each polar that it uses. The PCHIP value there uses the angles of the
        stencil of that interval, from one angle below it to one angle above
        it (see :meth:`TabulatedAirfoil.two_solution_rating_at`). A flag at
        any of them makes the read depend on the start route of the 2D solve.

        Parameters
        ----------
        alpha_v : np.ndarray
            Angle [rad] at which each strip of the last :meth:`resolve`
            call reads its polar.

        Returns
        -------
        tuple of numpy.ndarray
            ``flagged`` (a flag of any level) and ``unreliable`` (a flag at
            the UNRELIABLE level), one bool per strip.
        """
        n = len(alpha_v)
        flagged = np.zeros(n, dtype=bool)
        unreliable = np.zeros(n, dtype=bool)
        for i, (parts, angle) in enumerate(zip(self.last_components, alpha_v)):
            for p in parts:
                rating = p.two_solution_rating_at(float(angle)) if isinstance(p, TabulatedAirfoil) else None
                if rating is None:
                    continue
                flagged[i] = True
                if rating == "UNRELIABLE":
                    unreliable[i] = True
        return flagged, unreliable

    def two_solution_note(self, alpha_v: np.ndarray, full=None) -> str | None:
        """Return the trust note of the strips whose read uses a two-solution flagged angle, or None.

        The note names each section polar that a strip reads and its flagged
        angles [deg], with their ratings.

        Parameters
        ----------
        alpha_v : np.ndarray
            Angle [rad] at which each strip of the last :meth:`resolve`
            call reads its polar.
        full : callable, optional
            Expansion of a solved-strip array to all strips of the reported
            lattice (the mirror of the symmetry). With it, the count of the
            note uses the same strips as the details record
            ``two_solution_strips`` of the coupling results. Without it, the
            note counts the solved strips.

        Returns
        -------
        str or None
            The note, or None when no strip reads an interval whose PCHIP
            interpolation uses a flagged angle.
        """
        flagged, unreliable = self.two_solution_flags(alpha_v)
        if not np.any(flagged):
            return None
        flagged_all = flagged if full is None else np.asarray(full(flagged), dtype=bool)
        lines = []
        seen = set()
        for parts in self.last_components:
            for p in parts:
                if id(p) in seen or not isinstance(p, TabulatedAirfoil):
                    continue
                ends = p.two_solution_angles()
                if ends is None:
                    continue
                seen.add(id(p))
                angles, ratings = ends
                text = ", ".join(f"{np.degrees(a):g} deg ({r})" for a, r in zip(angles, ratings))
                lines.append(f"{p.name.split(' Re=')[0]}: {text}")
        level = ("the UNRELIABLE level" if unreliable.any() else "a lower level (one rating step)")
        names = sorted({self.last_surface_names[i] for i in np.flatnonzero(flagged)
                        if i < len(self.last_surface_names)})
        where = f" (surfaces {', '.join(names)})" if names else ""
        return (f"{int(flagged_all.sum())} of {len(flagged_all)} strips read a section polar interval whose PCHIP "
                f"interpolation uses a two-solution flagged angle at {level}{where}: {'; '.join(lines)}. "
                "The loads at a flagged angle depend on the start route of the 2D solve.")

    def extend(self, polars, alpha_v, *, circulation=False):
        """Extend live inputs at uncovered strip angles [rad]. Rebuild affected blends."""
        reads = {}
        for parts, angle in zip(self.last_components, alpha_v):
            for p in parts:
                base = p
                shift = 0.0
                if id(p) in self._shifted:
                    base, delta, hinge = self._shifted[id(p)]
                    shift = flap_effectiveness(hinge) * delta
                if isinstance(base, _SourcePolar) and base.provider is not None:
                    reads.setdefault(id(base), (base, []))[1].append(angle + shift)
        replacements = extend_sources(reads, SOURCE_ALPHAS_DEG, self._extensions, circulation)
        if not replacements:
            return False
        # Record the new knots of each extended polar for the result.
        for ident, (enlarged, _) in replacements.items():
            base = reads[ident][0]
            knots = [] if enlarged is base else new_knots(base, enlarged)
            if knots:
                self.last_extended.append({"polar": base.name, "Re": base.Re, "new_alpha_deg": knots})
        for ident, (base, delta, hinge) in self._shifted.items():
            if id(base) in replacements:
                enlarged, dropped = replacements[id(base)]
                if enlarged is not base:
                    shifted = deflected_airfoil(enlarged, delta, hinge)
                    if self._preserve_missing_cm and base.Cm_data is None:
                        shifted = dataclasses.replace(shifted, Cm_data=None)
                    replacements[ident] = shifted, dropped
        changed = False
        for i, parts in enumerate(self.last_components):
            if not any(id(p) in replacements and replacements[id(p)][0] is not p for p in parts):
                continue
            for j, p in enumerate(parts):
                if id(p) in replacements:
                    enlarged, dropped = replacements[id(p)]
                    parts[j] = self._force_polar(i, enlarged)
                    self._last_dropped[id(parts[j])] = dropped
                    self._polar_counts[id(parts[j])] = self._polar_counts.get(id(p), 1)
                    changed |= parts[j] is not p
            polars[i] = self._combine(i)
        return changed

    def resolve(
        self,
        lattice: VortexLattice,
        strips: np.ndarray,
        condition: FlightCondition,
        ground: GroundPlane | None,
        speed: np.ndarray | None = None,
        require_cm: bool = False,
        preserve_missing_cm: bool = False,
    ) -> tuple[list[Any], np.ndarray, np.ndarray]:
        """Return the polar of each strip, the flags "polar of the strip height" and the strip h/c [-].

        The Reynolds number of a strip uses the speed ``condition.V_inf``
        [m/s], or ``speed[i]`` [m/s] of strip ``strips[i]`` when *speed* is
        given (the local onset speed with body rates).
        With ``require_cm``, check for base moment data before the flap
        shift can supply a constant flap moment on its own.
        With ``preserve_missing_cm``, leave the moment data absent after
        the shift. The 3D panel pressures already include the flap.

        A strip whose span axis is steeper than :data:`STEEP_STRIP_LIMIT_DEG`
        to the ground plane does not read a polar in ground effect: a source
        with ground support runs without the height (free air), and
        ``last_steep`` flags the strip (see :meth:`steep_note`). A free-air
        polar is read as for any strip.

        One polar of a ground height (:attr:`TabulatedAirfoil.h_over_c`) and a
        polar table with one height entry hold the ground effect of that
        height only. ``last_polar_height`` gives it [chord], NaN for the other
        strips (see :func:`_polar_ground_lines`). The flag of such a strip is
        True only at that height (see :meth:`height_note`).
        ``last_image_height`` is the height [chord] of the 2D ground images
        that the polar of each strip holds, NaN for a free-air polar. The
        coupling adds the flap to one polar. ``last_flap_factor`` is then the
        ground factor of its flap shift at the height of the polar
        (:func:`_level_flap_factor`), NaN for the other strips.

        Raises
        ------
        ValueError
            If a steep strip has a polar table with a height axis: the table
            has no free-air data. The message names the surface and its angle.
        InputError
            If the ground height of a polar is not positive and finite.
        """
        self.check_keys(lattice)
        n = len(strips)
        self.last_surface_names = [str(self.aircraft.surfaces[int(lattice.strip_surface[s])].name) for s in strips]
        self.last_fallback = np.zeros(n, dtype=bool)
        self.last_steep = np.zeros(n, dtype=bool)
        self.last_components = [[] for _ in range(n)]
        self.last_invalid_cm = np.zeros(n, dtype=bool)
        self._last_dropped = {}
        self._polar_counts = {}
        self._shifted = {}
        self._blend_weights = {}
        self._preserve_missing_cm = preserve_missing_cm
        self.last_extended = []
        steep = np.zeros(n, dtype=bool)
        tilt_deg = np.zeros(n)
        if ground is not None and n > 0:
            axes = _strip_span_axes(lattice, np.asarray(strips))
            sin_tilt = np.clip(np.abs(axes @ ground.normal) / np.linalg.norm(ground.normal), 0.0, 1.0)
            tilt_deg = np.degrees(np.arcsin(sin_tilt))
            steep = tilt_deg > STEEP_STRIP_LIMIT_DEG
        out: list[Any] = [None] * n
        uses_height = np.zeros(n, dtype=bool)
        h_over_c = np.full(n, np.nan)
        polar_height = self.last_polar_height = np.full(n, np.nan)
        self.last_flap_factor = np.full(n, np.nan)
        jobs: dict[Any, tuple[Any, Any, float, tuple | None, float | None]] = {}
        mapped: dict[int, tuple[Any, str]] = {}
        pending: list[tuple[int, list[tuple[Any, float]]]] = []
        if ground is not None and n > 0:
            listed = np.asarray(strips)
            points, normal = lattice.qc_mid[listed], ground.normal
            # The explicit dot product keeps the bits of the row by row
            # np.dot calls (a matrix-vector product adds them in another order).
            heights = (points[:, 0] * normal[0] + points[:, 1] * normal[1] + points[:, 2] * normal[2]
                       - ground.offset)
            h_over_c[:] = heights / lattice.chord[listed]
        # The polar is read at the section-plane height (see _polar_read_heights).
        h_read = h_over_c if ground is None else _polar_read_heights(lattice, np.asarray(strips), ground, h_over_c)
        for i, s in enumerate(strips):
            chord = float(lattice.chord[s])
            if speed is None:
                re_s = strip_reynolds_number(condition, chord)
            else:
                re_s = float(condition.rho) * float(speed[i]) * chord / float(MU_SL)
            flap_deg, hinge = _strip_control(lattice, self.aircraft, s)
            cand, self.last_fallback[i] = self._entry(lattice, s)
            if isinstance(cand, PolarTable):
                if steep[i] and cand.h_over_c is not None:
                    name = self.aircraft.surfaces[int(lattice.strip_surface[s])].name
                    raise ValueError(
                        f"Surface {name!r} has a strip at {tilt_deg[i]:.1f} deg to the ground plane, and its "
                        "polar is a table with a height axis (no free-air data). Give a free-air polar for "
                        f"this surface in the polar dict (strips steeper than {STEEP_STRIP_LIMIT_DEG:g} deg "
                        "do not read ground tables)."
                    )
                if cand.h_over_c is not None and cand.h_over_c.size == 1:
                    polar_height[i] = cand.h_over_c[0]
                # Keep exact inputs. A free-air table does not read height.
                height = None if cand.h_over_c is None else float(h_read[i])
                key = (id(cand), re_s, flap_deg, hinge, height, ground is None)
                if key not in self._table_memo:
                    self._memo_inputs[id(cand)] = cand
                    polar, uses = self._from_table(cand, re_s, flap_deg, hinge, h_read[i], ground)
                    self._table_memo[key] = (polar, uses, int(cand.last_dropped))
                out[i], uses_height[i], dropped = self._table_memo[key]
                out[i] = self._force_polar(i, out[i])
                cand.last_dropped = dropped
                ident = id(out[i])
                self._last_dropped[ident] = dropped
                self._polar_counts[ident] = self._polar_counts.get(ident, 0) + 1
            elif isinstance(cand, (TabulatedAirfoil, LinearAirfoil)):
                cand = self._force_polar(i, cand)
                if require_cm and isinstance(cand, TabulatedAirfoil) and cand.Cm_data is None:
                    raise ValueError(f"Two-variable decambering needs Cm data on strip {s}.")
                one_height = getattr(cand, "h_over_c", None)
                if one_height is not None:
                    check_polar_height(one_height, f"tabulated airfoil {cand.name!r}")
                    polar_height[i] = one_height
                if flap_deg == 0.0:
                    out[i] = cand
                else:
                    if one_height is not None and 0.0 < float(hinge) < 1.0:
                        self.last_flap_factor[i] = _level_flap_factor(float(hinge), float(one_height))
                        flap_deg *= self.last_flap_factor[i]
                    key = (id(cand), flap_deg, hinge, preserve_missing_cm)
                    if key not in self._deflected_memo:
                        # A blended section can be temporary. Keep it alive
                        # so another section cannot reuse its identity.
                        self._memo_inputs[id(cand)] = cand
                        shifted = deflected_airfoil(cand, np.radians(flap_deg), hinge)
                        if preserve_missing_cm and isinstance(cand, TabulatedAirfoil) and cand.Cm_data is None:
                            shifted = dataclasses.replace(shifted, Cm_data=None)
                        self._deflected_memo[key] = shifted
                    out[i] = self._deflected_memo[key]
                    ident = id(out[i])
                    if isinstance(cand, _SourcePolar):
                        self._shifted[ident] = cand, np.radians(flap_deg), hinge
                    self._polar_counts[ident] = self._polar_counts.get(ident, 0) + 1
            elif callable(getattr(cand, "polar", None)):
                with_height = ground is not None and source_supports_ground(cand)
                if with_height and steep[i]:
                    with_height = False
                    self.last_steep[i] = True
                uses_height[i] = with_height
                flap = None if flap_deg == 0.0 else (hinge, SOURCE_Y_HINGE, flap_deg)
                h_arg = round(float(h_read[i]), 6) if with_height else None
                keys = []
                keep_reference = _takes_shape(cand)
                for spec, w in _strip_sections(self.aircraft, lattice, s):
                    # The same wing section can bracket many strips. Map
                    # its points once here. The polar memo still compares
                    # the contents across sections and flight conditions.
                    if keep_reference and not isinstance(spec, str):
                        if id(spec) not in mapped:
                            mapped[id(spec)] = _source_section(spec, keep_reference=True)
                        section, skey = mapped[id(spec)]
                    else:
                        section, skey = _source_section(spec, keep_reference=keep_reference)
                    key = (id(cand), skey, round(re_s, 3), flap, h_arg)
                    if key not in self._memo:
                        jobs[key] = (cand, section, re_s, flap, h_arg)
                    keys.append((key, w))
                pending.append((i, keys))
            else:
                raise TypeError(
                    "Each strip polar must be a PolarTable, a SectionPolarSource, a TabulatedAirfoil "
                    f"or a LinearAirfoil; got {type(cand).__name__}."
                )
        self._compare_heights(uses_height, h_read, steep, ground is None)
        self.last_image_height = np.where(np.isfinite(polar_height), polar_height, np.where(uses_height, h_over_c, np.nan))
        self._run_jobs(jobs)
        for i, keys in pending:
            # The polars that the strip reads (before a blend): their gap masks give the trust note.
            if len(keys) == 2:
                self._blend_weights[i] = keys[1][1]
            for k, _ in keys:
                part = self._force_polar(i, self._memo[k])
                self.last_components[i].append(part)
                self._last_dropped[id(part)] = self._source_dropped.get(k, 0)
            out[i] = self._combine(i)
        for i in range(n):
            if not self.last_components[i]:
                self.last_components[i] = [out[i]]
                if isinstance(out[i], _SourcePolar) and out[i].provider is not None:
                    self._last_dropped[id(out[i])] = len(out[i].requested_deg) - len(out[i].alpha)
        return out, uses_height, h_over_c

    @staticmethod
    def _from_table(
        table: PolarTable,
        re_s: float,
        flap_deg: float,
        hinge: float | None,
        h_over_c: float,
        ground: GroundPlane | None,
    ) -> tuple[TabulatedAirfoil, bool]:
        if flap_deg != 0.0:
            x_table = (table.source_info.get("options") or {}).get("x_hinge")
            if x_table is not None and abs(float(x_table) - float(hinge)) > 1e-9:
                raise ValueError(
                    f"The polar table has its flap hinge at x/c = {float(x_table):g}, but the control "
                    f"surface has its hinge at x/c = {float(hinge):g}. Build the table with the hinge "
                    "of the control."
                )
        if table.h_over_c is None:
            return table.at(Re=re_s, flap_deg=flap_deg), False
        if ground is None:
            raise ValueError(
                "The polar table has a height axis, but the condition is in free air "
                "(condition.h is None). Use a free-air table."
            )
        return table.at(Re=re_s, flap_deg=flap_deg, h_over_c=float(h_over_c)), True

    def _run_jobs(self, jobs: dict) -> None:
        """Run the source calls that are not in the memo (in parallel threads)."""
        if not jobs:
            return

        from ventorum.aero.polar_source_v2d import _strip_batch, _warning_caller

        # A solver callback can request another set of polars. Even a
        # single direct job must bypass the outer warning recorder.
        caller = _warning_caller.get()
        if caller is not None:
            return caller.copy().run(self._run_jobs, jobs)

        def run(item):
            key, (src, section, re_s, flap, h_arg) = item
            kwargs: dict[str, Any] = {"flap": flap}
            if h_arg is not None:
                kwargs["height"] = h_arg
            inputs = dict(section=section, Re=re_s, **kwargs)
            polar = src.polar(alphas_deg=SOURCE_ALPHAS_DEG, **inputs)
            if type(polar) is TabulatedAirfoil:
                polar = _SourcePolar.wrap(polar, src, SOURCE_ALPHAS_DEG, **inputs)
            return key, polar

        # Angles far from the strip reads still set the stall limits,
        # the gap counts and the transition resolution warning.
        batch = None
        shapes = all(_takes_shape(job[0]) for job in jobs.values())
        if len(jobs) > 1 and shapes:
            batch = _strip_batch(list(jobs.values()), SOURCE_ALPHAS_DEG, self._coupled)
        if batch is None:
            results = run_source_jobs(run, list(jobs.items()), shapes)
        else:
            results = zip(jobs, batch)
        n_requested = np.unique(SOURCE_ALPHAS_DEG).size
        for key, polar in results:
            if len(np.asarray(polar.alpha)) < 2:
                raise ValueError(
                    f"The polar source gave fewer than 2 converged angles for a strip ({polar.name})."
                )
            self._memo[key] = polar
            # The source computed SOURCE_ALPHAS_DEG: the angles it dropped (its last_dropped).
            self._source_dropped[key] = int(n_requested - np.unique(np.asarray(polar.alpha)).size)


# ═══════════════════════════════════════════════════════════════════════════════
# Section relation of the lattice strips
# ═══════════════════════════════════════════════════════════════════════════════

def _section_frame(
    pts: np.ndarray, origin: np.ndarray, cdir: np.ndarray, nrm: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the chordwise and normal coordinates [m] of points in the strip section plane."""
    d = pts - origin
    return d @ cdir, d @ nrm


def _section_images(ground: GroundPlane, pts: np.ndarray, cdir: np.ndarray, nrm: np.ndarray) -> np.ndarray:
    """Return the images [m] of section points in the ground line of the section plane.

    The 2D section of a strip lies in the plane of its chord direction
    *cdir* and its normal *nrm*. The ground cuts this plane in a line. Its
    normal in the plane is the projection ``n_s`` of the ground normal
    ``n``, with ``|n_s| = cos(Gamma_g)``, where ``Gamma_g`` is the angle of
    the span axis of the strip from the ground plane. A point at the height
    ``h`` above the ground has the distance ``h / |n_s|`` from this line in
    the section plane. Its 2D image is at twice that distance, on the other
    side of the line: ``p - 2 h n / |n_s|^2`` (the in-plane displacement is
    ``2 h n_s / |n_s|^2``). The 3D panel coupling uses the same ground line
    for its 2D section reference. When the span axis lies in the ground
    plane (``|n_s| = 1``), this is the 3D mirror image.

    Parameters
    ----------
    ground : GroundPlane
        The ground plane.
    pts : numpy.ndarray
        Points of the section [m], shape (n, 3).
    cdir, nrm : numpy.ndarray
        Unit chord direction and unit normal of the strip [-], shape (3,).

    Returns
    -------
    numpy.ndarray
        Image points [m], shape (n, 3). Only their coordinates in the
        section frame are used.

    Raises
    ------
    ValueError
        If the ground plane has no normal in the section plane (a section
        plane normal to the ground line, |n_s| < 1e-12).
    """
    axis = np.cross(nrm, cdir)
    if abs(float(ground.normal @ axis)) <= 1e-12 * float(np.linalg.norm(axis)):
        # The span axis lies in the ground plane: the 3D mirror image is in
        # the section plane at the section-plane distance.
        return ground.reflect_points(pts)
    ns2 = float(ground.normal @ cdir) ** 2 + float(ground.normal @ nrm) ** 2
    if ns2 < 1e-24:
        raise ValueError("The ground plane has no normal in this 2D section plane.")
    return pts - 2.0 * (ground.height(pts) / ns2)[..., None] * ground.normal


def _polar_ground_lines(
    lattice: VortexLattice, model: str, direction: np.ndarray, strips: np.ndarray, polar_height: np.ndarray
) -> np.ndarray:
    """Return the ground line of one polar of a ground height in the section plane of each strip.

    A strip of the wing has the images of its own height. A polar that was
    made at one height ``h_p`` holds the 2D images of that height, and it
    does not hold their change with the height. The section relation takes
    out what the polar already holds: the images at ``h_p``. The difference
    between the images of the strip and those of the polar stays in the
    effective angle, and the lattice gives it. The lift thus follows the
    height of the strip, and a polar of a very large height is read as a
    polar of free air. In ground effect, the nonlinear lifting line uses the
    same rule (:func:`ventorum.solvers.core.polar_image_velocity`).

    The section of the polar had its onset parallel to its ground. The line
    is therefore parallel to the onset in the section plane of the strip, at
    the distance ``h_p c`` below the quarter chord. It needs no ground plane:
    the rule also holds in free air and for a strip of any slope.

    Parameters
    ----------
    lattice : VortexLattice
        The lattice.
    model : str
        ``"llt"`` takes out the onset along the bound vortex
        (:func:`ventorum.aero.section_speed.section_onset`).
    direction : numpy.ndarray
        Unit direction of the onset [-], shape (3,), or that of each strip,
        shape (n_strips, 3).
    strips : numpy.ndarray
        Strip indices.
    polar_height : numpy.ndarray
        Height of the polar of each strip [chord], NaN for the other strips.

    Returns
    -------
    numpy.ndarray or None
        Unit normal of the line along the chord and along the normal of the
        strip [-], and height of the quarter chord above the line [chord],
        shape (n_strips, 3). NaN for the other strips. None without a polar
        of one ground height.

    Raises
    ------
    ValueError
        If an edge of a section at the attitude of its strip is at or below
        this line.
    """
    on = np.flatnonzero(np.isfinite(polar_height))
    if not on.size:
        return None
    lines = np.full((len(strips), 3), np.nan)
    s = np.asarray(strips)[on]
    onset = np.broadcast_to(np.asarray(direction, dtype=float), (len(strips), 3))[on]
    if model == "llt":
        onset = section_onset(onset, lattice.chord_dir[s], lattice.dl[s])
    angle = np.arctan2(np.sum(onset * lattice.normal[s], axis=1), np.sum(onset * lattice.chord_dir[s], axis=1))
    lines[on] = _ground_lines_at(angle, np.asarray(polar_height, dtype=float)[on], s)
    return lines


def _ground_lines_at(angle: np.ndarray, height: np.ndarray, strips: np.ndarray) -> np.ndarray:
    """Return the rows of :func:`_polar_ground_lines` for sections at *angle* [rad] and *height* [chord]."""
    gx, gz = -np.sin(angle), np.cos(angle)
    low = np.flatnonzero(height + np.minimum(0.75 * gx, -0.25 * gx) <= 0.0)
    if low.size:
        k = int(low[0])
        raise ValueError(
            f"Strip {int(strips[k])} reads its polar with the section at {math.degrees(angle[k]):.1f} deg to the onset, "
            f"and the polar was made at h/c {height[k]:.3g}. An edge of this section is below the ground of the polar. "
            "Give a polar of a larger height or a polar table with a height axis."
        )
    return np.column_stack((gx, gz, height))


def _polar_images(line: np.ndarray, chord: float, x: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the images [m] of the section points *x* and *z* [m] in the ground line of the polar of a strip.

    *line* is a row of :func:`_polar_ground_lines`. *x* starts at the leading
    edge, and *z* is normal to the chord.
    """
    gx, gz, height = line
    distance = height * chord + (x - 0.25 * chord) * gx + z * gz
    return x - 2.0 * distance * gx, z - 2.0 * distance * gz


def _polar_read_heights(
    lattice: VortexLattice, strips: np.ndarray, ground: GroundPlane, h_over_c: np.ndarray
) -> np.ndarray:
    """Return the height [chord] at which each strip reads a polar in ground effect.

    The height is the section-plane distance ``h / (c cos(Gamma_g))`` of
    the quarter-chord point from the ground line of the section plane of
    the strip (see :func:`_section_images`): the 2D section relation of the
    strip and the polar then have the same ground distance. A strip whose
    span axis lies in the ground plane (``|n . e| <= 1e-12``) keeps its
    vertical height ``h / c`` without an arithmetic change.

    Parameters
    ----------
    lattice : VortexLattice
        The lattice.
    strips : numpy.ndarray
        Strip indices.
    ground : GroundPlane
        The ground plane (unit normal).
    h_over_c : numpy.ndarray
        Vertical height of the quarter-chord point of each strip divided by
        its chord [-].

    Returns
    -------
    numpy.ndarray
        Section-plane height of each strip divided by its chord [-]. A
        section plane that holds the ground normal (no ground line) gives
        NaN; such a strip is steeper than :data:`STEEP_STRIP_LIMIT_DEG` and
        does not read a polar in ground effect.
    """
    out = np.array(h_over_c, dtype=float, copy=True)
    listed = np.asarray(strips, dtype=int)
    cdirs, nrms = lattice.chord_dir[listed], lattice.normal[listed]
    normal = ground.normal
    # The cross product and the norm of all rows at once give the bits of
    # the row by row calls.
    axes = np.cross(nrms, cdirs)
    lengths = np.linalg.norm(axes, axis=1)
    # The explicit dot products keep the bits of the row by row np.dot calls
    # (a matrix-vector product adds them in another order).
    axis_dot = axes[:, 0] * normal[0] + axes[:, 1] * normal[1] + axes[:, 2] * normal[2]
    chord_dot = cdirs[:, 0] * normal[0] + cdirs[:, 1] * normal[1] + cdirs[:, 2] * normal[2]
    normal_dot = nrms[:, 0] * normal[0] + nrms[:, 1] * normal[1] + nrms[:, 2] * normal[2]
    in_plane = np.abs(axis_dot) <= 1e-12 * lengths
    ns2 = chord_dot ** 2 + normal_dot ** 2
    ok = ~in_plane & (ns2 >= 1e-24)
    out[ok] = out[ok] / np.sqrt(ns2[ok])
    out[~in_plane & ~ok] = np.nan
    return out


def _clean_section_points(lattice: VortexLattice) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the bound endpoints and control points [m] before the flap turn."""
    return lattice.geom_cache.get("flap_points_clean", (lattice.a, lattice.b, lattice.cp))


def _control_chords(lattice: VortexLattice) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the clean leading edge [m], projected chord [m] and chord slope [-] at each control station."""
    le = np.full_like(lattice.le_left, np.nan)
    cut = np.full_like(le, np.nan)
    for surface in lattice.surfaces:
        strips = surface.strips
        f = lattice.control_frac[strips, None]
        # Interpolate the clean chord vectors. Twist changes their direction.
        start = surface.edge_le_chord if surface.edge_le_chord is not None else surface.edge_le
        end = surface.edge_te_chord if surface.edge_te_chord is not None else surface.edge_te
        edge = end - start
        le[strips] = start[:-1] + f * np.diff(start, axis=0)
        cut[strips] = edge[:-1] + f * np.diff(edge, axis=0)
    if np.isnan(cut).any():
        raise ValueError("Some lattice strips belong to no surface slice; the section chords are not defined.")
    chord = np.sum(cut * lattice.chord_dir, axis=1)
    slope = np.sum(cut * lattice.normal, axis=1) / chord
    return le, chord, slope


#: Section relations kept per lattice by :func:`_vlm_section_lines` [-]. A sweep
#: reads one entry; a ground sweep or other outputs add entries. A code setting.
_SECTION_LINE_ENTRIES = 8


def _vlm_section_lines(
    lattice: VortexLattice,
    strips: np.ndarray,
    ground: GroundPlane | None,
    with_images: np.ndarray,
    flap_cm: np.ndarray | None = None,
    mode2_shift: np.ndarray | None = None,
    section_moment: np.ndarray | None = None,
    polar_lines: np.ndarray | None = None,
    without_flap: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the lift slope [1/rad] and zero-lift angle [rad] of each VLM strip section.

    The chordwise bound vortices and control points of the strip form a 2D
    discrete-vortex section (Katz and Plotkin 2001, small angles). Take
    the section at the span fraction of the control points. Express it
    on the strip chord [m] for the lift and the ground images. The
    boundary normals give the panel angles ``theta_k`` (camber and flap).
    Two right-hand sides with one factorization give ``Gamma_alpha`` (unit
    angle) and ``Gamma_theta`` (the panel angles): the slope is
    ``a = 2 sum(Gamma_alpha) / c`` and the zero-lift angle is
    ``alpha0 = -sum(Gamma_theta) / sum(Gamma_alpha)``. With
    ``with_images`` the section has its image vortices in the ground plane.
    A strip with a row in ``polar_lines`` has them in the ground line of its
    polar instead, also in free air (:func:`_polar_ground_lines`).
    With camber or a flap, the section then takes the velocity along the chord
    too, as the boundary condition of the lattice does (see
    :func:`_normal_slopes`). With ``without_flap`` a section with images has
    the panel normals before the flap turn.
    If supplied, fill ``flap_cm`` with the change in the quarter-chord
    moment coefficient [-] at zero incidence due to the flap.
    If supplied, fill ``mode2_shift`` with the ratio of the lift responses
    to a linear slope and a uniform turn [-]. Use the same section points
    and images for both modes.
    If supplied, fill the three columns of ``section_moment`` with the
    quarter-chord moment at zero lift [-], its slope with lift [-] and
    its slope with the second mode at fixed lift [1/rad].

    Strips with the same section get one solve (see
    :func:`_section_line_values`). The lattice keeps the values in its
    ``geom_cache`` under a digest of all inputs (see
    :func:`_section_line_key`), so the conditions of a sweep solve the
    sections once. The values are the same bits as the solve of each strip.

    Returns
    -------
    tuple of numpy.ndarray
        Lift slope [1/rad], zero-lift angle [rad] and the zero-lift angle
        of the clean strip [rad]. The points of the section are the lattice
        points before the turn of a chordwise flap: the section is the
        linear model, with the flap in the boundary normals (the lattice
        itself has the turned points). The clean strip has the panel normals
        before the flap turn. Without a mean line, all its panels have the
        strip normal: a uniform panel angle, so this angle is its zero-lift
        angle for any panel count, also with images. On a mean line, the
        panel angles follow the camber, and a third right-hand side gives
        the zero-lift angle of the clean section.
    """
    n = len(strips)
    second_mode = mode2_shift is not None or section_moment is not None
    # Use the points before the flap turn. The boundary normals supply the turn.
    pa, pb, pc = _clean_section_points(lattice)
    le, chord_at_cp, slope = _control_chords(lattice)
    images = np.zeros(n, dtype=bool)
    if ground is not None:
        images[:] = [bool(with_images[i]) for i in range(n)]
    outputs = (flap_cm is not None, second_mode, section_moment is not None, without_flap)
    key = _section_line_key(lattice, strips, ground, images, polar_lines, outputs, (pa, pb, pc, le, chord_at_cp, slope))
    store = None if key is None else lattice.geom_cache.setdefault("vlm_section_lines", {})
    values = None if store is None else store.get(key)
    if values is None:
        values = _section_line_values(lattice, strips, ground, images, polar_lines, outputs, pa, pb, pc, le, chord_at_cp,
                                      slope)
        if store is not None:
            store[key] = values
            for old in list(store)[:-_SECTION_LINE_ENTRIES]:
                store.pop(old, None)
    a_out, a0_out, clean_out, flap, shift, moment = values
    if flap_cm is not None:
        flap_cm[:n] = flap
    if mode2_shift is not None:
        mode2_shift[:n] = shift
    if section_moment is not None:
        section_moment[:n] = moment
    # Copies: a caller can change its arrays without a change of the stored values.
    return a_out.copy(), a0_out.copy(), clean_out.copy()


def _section_line_key(
    lattice: VortexLattice,
    strips: np.ndarray,
    ground: GroundPlane | None,
    images: np.ndarray,
    polar_lines: np.ndarray | None,
    outputs: tuple[bool, bool, bool, bool],
    arrays: tuple[np.ndarray, ...],
) -> bytes | None:
    """Return a digest of every input of the strip section relation, or None for no cache.

    The digest holds the contents, shapes and types of the lattice arrays
    that :func:`_section_line_values` reads, the clean section points and
    control chords (*arrays*), the strips, the image flags, the ground plane,
    the ground lines of the polars and the requested outputs. A changed array,
    an array edited in place, a copy with other points or another ground plane
    thus gives another key.
    A subclass of :class:`GroundPlane` can change the image rule, so it
    gives None (no cache).
    """
    if ground is not None and type(ground) is not GroundPlane:
        return None
    digest = hashlib.blake2b(digest_size=32)

    def add(value: Any) -> None:
        if value is None:
            digest.update(b"None;")
            return
        data = np.ascontiguousarray(value)
        digest.update(f"{data.dtype.str}{data.shape};".encode())
        digest.update(data)

    add(np.asarray(strips, dtype=np.int64))
    add(images)
    add(polar_lines)
    add(np.array(outputs, dtype=bool))
    for name in ("panel_strip", "control_frac", "chord", "chord_dir", "normal", "normal_bc", "normal_bc_strip",
                 "qc_mid", "normal_bc_clean", "geometric_camber"):
        add(getattr(lattice, name))
    for data in arrays:
        add(data)
    if ground is None:
        add(None)
    else:
        add(ground.normal)
        add(np.float64(ground.offset))
    return digest.digest()


#: Largest panel angle [rad] of a section without camber: round-off of the normals. A code setting.
_FLAT_ANGLE = 1e-12


def _normal_slopes(theta: np.ndarray, base: np.ndarray) -> tuple[np.ndarray | None, np.ndarray]:
    """Return the slopes of the panels of a strip section near the ground [-], for the influence and for the onset.

    The boundary condition of a lattice panel is the velocity along its
    normal ``n_k``. Divide it by the component of ``n_k`` along the strip
    normal. For a 2D section with the vortices ``Gamma_j`` it is then::

        sum_j (w_kj - t_k u_kj) Gamma_j = -V (sin(alpha) - t_k cos(alpha))

    with the slope ``t_k`` of the panel. ``w_kj`` and ``u_kj`` are the
    velocities along the strip normal and along the chord per unit
    circulation, of the own vortices and of their images. An image lowers the
    speed along the chord. The flow follows the slope at this lower speed, so
    the camber and a flap give less lift. A section polar of a ground height
    holds the same loss. The relation must therefore hold it too.

    The points of the section are on the mean line, so its slope is
    ``tan(base)``. A flap adds its angle, because the points of the section
    are those before the flap turn: the small-angle form of the section in
    free air.

    Parameters
    ----------
    theta : numpy.ndarray
        Panel angles of the boundary normals, with the flap [rad].
    base : numpy.ndarray
        Panel angles before the flap turn: the camber [rad].

    Returns
    -------
    tuple
        The slope of each panel for the influence and for the right-hand
        side. A section without camber and without a flap gives None and
        *theta*: it keeps the relation of the strip normal.
    """
    turned = np.any(np.abs(theta - base) > _FLAT_ANGLE)
    if not turned and not np.any(np.abs(base) > _FLAT_ANGLE):
        return None, theta
    slopes = np.tan(base) + (theta - base)
    # Without a flap, theta - base is the round-off of the normals.
    return slopes if turned else np.tan(base), slopes


def _section_line_values(
    lattice: VortexLattice,
    strips: np.ndarray,
    ground: GroundPlane | None,
    images: np.ndarray,
    polar_lines: np.ndarray | None,
    outputs: tuple[bool, bool, bool, bool],
    pa: np.ndarray,
    pb: np.ndarray,
    pc: np.ndarray,
    le: np.ndarray,
    chord_at_cp: np.ndarray,
    slope: np.ndarray,
) -> tuple[np.ndarray, ...]:
    """Return the section relation of each strip (see :func:`_vlm_section_lines`).

    Strips with the same section points, image points, panel angles and
    chord have the same 2D system and the same right-hand sides (for
    example the strips of an untwisted wing with a constant chord). The
    function solves each such group once and gives the values to all its
    strips, so each strip gets the bits of its own solve.

    Returns
    -------
    tuple
        Lift slope [1/rad], zero-lift angle [rad], clean zero-lift angle
        [rad], the flap moment change [-] (or None), the mode ratio [-]
        (or None) and the three section moment values (or None), one row
        per strip of *strips*.
    """
    want_flap, second_mode, want_moment, without_flap = outputs
    n = len(strips)
    a_out = np.empty(n)
    a0_out = np.empty(n)
    clean_out = np.empty(n)
    flap_out = np.empty(n) if want_flap else None
    shift_out = np.empty(n) if second_mode else None
    moment_out = np.empty((n, 3)) if want_moment else None
    sections = []
    groups: dict[tuple, list[int]] = {}
    for i, s in enumerate(strips):
        pidx = np.flatnonzero(lattice.panel_strip == s)
        cdir = lattice.chord_dir[s]
        nrm = lattice.normal[s]
        # A swept strip has a different leading edge at each span station.
        # Take both offsets at the control station, then scale them together
        # to the reference section of the strip polar and its ground images.
        bound = pa[pidx] + lattice.control_frac[s] * (pb[pidx] - pa[pidx])
        chord = float(lattice.chord[s])
        scale = chord / chord_at_cp[s]
        # Measure camber from the clean cut. Its tilt relative to the
        # strip chord is part of the twist and gives no camber.
        xq, zq = _section_frame(bound, le[s], cdir, nrm)
        xp, zp = _section_frame(pc[pidx], le[s], cdir, nrm)
        zq = (zq - xq * slope[s]) * scale
        zp = (zp - xp * slope[s]) * scale
        xq *= scale
        xp *= scale
        xi = zi = None
        if polar_lines is not None and np.isfinite(polar_lines[i, 2]):
            xi, zi = _polar_images(polar_lines[i], chord, xq, zq)
        elif ground is not None and images[i]:
            origin = lattice.qc_mid[s] - 0.25 * chord * cdir
            q = origin + xq[:, None] * cdir + zq[:, None] * nrm
            xi, zi = _section_frame(_section_images(ground, q, cdir, nrm), origin, cdir, nrm)
        nb = lattice.normal_bc[pidx]
        theta = np.arctan2(-(nb @ cdir), nb @ nrm)
        mean_line = lattice.geometric_camber is not None and bool(lattice.geometric_camber[s])
        on_mean_line = lattice.normal_bc_clean is not None and mean_line
        theta_clean = clean = None
        if on_mean_line:
            nb_c = lattice.normal_bc_clean[pidx]
            theta_clean = np.arctan2(-(nb_c @ cdir), nb_c @ nrm)
        else:
            nb_clean = lattice.normal_bc_strip[s]
            clean = float(np.arctan2(-(nb_clean @ cdir), nb_clean @ nrm))
        slopes = None
        if xi is not None:
            # A mean line of a lattice without chordwise flaps has no separate clean angles.
            base = theta_clean if on_mean_line else theta if mean_line else np.full(len(theta), clean)
            theta = base if without_flap else theta
            slopes, theta = _normal_slopes(theta, base)
            if slopes is not None:
                theta_clean = np.tan(theta_clean) if on_mean_line else None
                clean = None if on_mean_line else math.tan(clean)
        sections.append((chord, xq, zq, xp, zp, xi, zi, theta, theta_clean, clean, slopes))
        signature = tuple(
            None if v is None else np.asarray(v, dtype=float).tobytes()
            for v in (chord, xq, zq, xp, zp, xi, zi, theta, theta_clean, clean, slopes)
        )
        groups.setdefault(signature, []).append(i)
    for members in groups.values():
        chord, xq, zq, xp, zp, xi, zi, theta, theta_clean, clean, slopes = sections[members[0]]
        rx = xp[:, None] - xq[None, :]
        rz = zp[:, None] - zq[None, :]
        M = -rx / (2.0 * np.pi * (rx * rx + rz * rz))
        if xi is not None:
            rxi = xp[:, None] - xi[None, :]
            rzi = zp[:, None] - zi[None, :]
            M = M + rxi / (2.0 * np.pi * (rxi * rxi + rzi * rzi))
        if slopes is not None:
            # Velocity along the chord of the own vortices and of the images.
            u = rz / (2.0 * np.pi * (rx * rx + rz * rz)) - rzi / (2.0 * np.pi * (rxi * rxi + rzi * rzi))
            M = M - slopes[:, None] * u
        rhs = [-np.ones(len(xq)), theta]
        if theta_clean is not None:
            rhs.append(theta_clean)
        if second_mode:
            # Apply x/c - 1/2 to the unit incidence column.
            rhs.append(0.5 - xp / chord)
        # One factorization for all right-hand sides.
        g = np.linalg.solve(M, np.column_stack(rhs))
        g_alpha, g_theta = g[:, 0].sum(), g[:, 1].sum()
        a = 2.0 * g_alpha / chord
        a0 = -g_theta / g_alpha
        if second_mode:
            shift = g[:, -1].sum() / g_alpha
            shift_out[members] = shift
        if want_moment:
            # At fixed lift a uniform turn cancels. The second mode
            # includes the incidence that restores the same lift.
            arm = -2.0 / chord * (xq / chord - 0.25)
            moments = arm @ g
            moment_out[members] = (moments[1] + a0 * moments[0], moments[0] / a, shift * moments[0] - moments[-1])
        if theta_clean is not None:
            clean = -g[:, 2].sum() / g_alpha
        if want_flap:
            g_clean = g[:, 2] if theta_clean is not None else -clean * g[:, 0]
            flap_out[members] = -2.0 / chord * ((xq / chord - 0.25) @ (g[:, 1] - g_clean))
        a_out[members] = a
        a0_out[members] = a0
        clean_out[members] = clean
    return a_out, a0_out, clean_out, flap_out, shift_out, moment_out


def _flap_panels(x_hinge: float, n_panels: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the start and the length of each panel [chord] of a section with a panel edge at the hinge [-]."""
    n1 = int(np.clip(round(n_panels * x_hinge), 1, n_panels - 1))
    edges = np.concatenate([np.linspace(0.0, x_hinge, n1 + 1), np.linspace(x_hinge, 1.0, n_panels - n1 + 1)[1:]])
    return edges[:-1], np.diff(edges)


@functools.lru_cache(maxsize=256)
def _level_flap_factor(x_hinge: float, height: float) -> float:
    """Return the ground factor of the flap shift of a level section at one height [-].

    The section is the one of :func:`_section_flap_shift` with its chord
    parallel to the ground. One polar of a ground height has no flap: the
    coupling adds the Glauert shift, and this factor gives the shift near the
    ground. It belongs to the height of the polar, so the polar does not
    change with the attitude and the height of the strip.

    Parameters
    ----------
    x_hinge : float
        Hinge position [chord], in (0, 1).
    height : float
        Height of the section above the ground [chord].
    """
    x0, dx = _flap_panels(x_hinge, GROUND_FLAP_REFERENCE_PANELS)
    rx = (x0 + 0.75 * dx)[:, None] - (x0 + 0.25 * dx)[None, :]
    free = -1.0 / (2.0 * np.pi * rx)
    rhs = np.column_stack([-np.ones(rx.shape[0]), x0 >= x_hinge - 1e-12])
    shift = []
    # BLAS on one thread: a threaded solve of this size is much slower.
    with blas_single_thread():
        for matrix in (free + rx / (2.0 * np.pi * (rx * rx + 4.0 * height * height)), free):
            g = np.linalg.solve(matrix, rhs).sum(axis=0)
            shift.append(g[1] / g[0])
    return float(shift[0] / shift[1])


def _section_flap_shift(
    lattice: VortexLattice,
    s: int,
    x_hinge: float,
    ground: GroundPlane | None,
    n_panels: int = GROUND_FLAP_REFERENCE_PANELS,
    polar_line: np.ndarray | None = None,
    flap_angle: float = 0.0,
    slope: float = 0.0,
) -> float:
    """Return the zero-lift shift per unit flap angle of a converged 2D strip section.

    The section is the undeflected chord line of strip *s* (one chord
    long, at the strip quarter-chord height) with
    *n_panels* lumped vortices (vortex at the quarter point and control
    point at the three-quarter point of each panel; thin-airfoil theory,
    Katz and Plotkin 2001), a panel edge at the hinge and a unit panel
    angle behind it. The flap deflection does not move the section points.
    With *ground* the vortices have their images in the ground plane. The
    images also have a velocity along the chord. With *flap_angle* and
    *slope*, the boundary condition of the panels holds it, as in the section
    of the strip (:func:`_normal_slopes`). The default values give the shift
    of a small flap on a section without camber.
    The panel angle has the sign of the angles ``theta_k`` of
    :func:`_vlm_section_lines` (positive for a trailing-edge-up turn), so in
    free air the shift tends to ``+tau(x_hinge)`` of Glauert as the panel
    count grows. The coupling uses only the ratio of two shifts.

    Parameters
    ----------
    lattice : VortexLattice
        The lattice.
    s : int
        Strip index.
    x_hinge : float
        Hinge position as a fraction of the chord [-], in (0, 1).
    ground : GroundPlane or None
        Ground plane for the images, or None for free air.
    n_panels : int
        Chordwise panel count of the section [-].
    polar_line : numpy.ndarray, optional
        Ground line of the polar of the strip, a row of
        :func:`_polar_ground_lines`. The images are then in this line, and
        *ground* has no effect.
    flap_angle : float
        Angle of the flap panels near the ground [rad], positive for a
        trailing-edge-up turn.
    slope : float
        Slope of the clean section near the ground [-]: its zero-lift angle.

    Returns
    -------
    float
        Change of the zero-lift angle per unit flap angle [rad/rad].

    Raises
    ------
    ValueError
        If *ground* is given and the trailing edge of the section or the
        deflected trailing edge of strip *s* is at or below the ground
        plane (height <= 0).
    """
    x0, dx = _flap_panels(x_hinge, n_panels)
    cdir = lattice.chord_dir[s]
    nrm = lattice.normal[s]
    le = lattice.qc_mid[s] - 0.25 * float(lattice.chord[s]) * cdir
    # The section is on the undeflected chord line: the chord direction and
    # the chord of the strip before the flap turn. The flap is only in the
    # panel angles, as in the lattice section of _vlm_section_lines.
    te = le + float(lattice.chord[s]) * cdir
    if ground is not None and polar_line is None:
        # The trailing edge of the section and the deflected trailing edge
        # of the strip must be above the ground.
        te_flap = 0.5 * (lattice.te_left[s] + lattice.te_right[s])
        h_te = min(float(ground.height(te)), float(ground.height(te_flap)))
        if h_te <= 0.0:
            raise ValueError(
                f"Strip {s} trailing edge is at or below the ground (height {h_te:.4g} m <= 0); "
                "increase the height or reduce the angle."
            )
    q = le + (x0 + 0.25 * dx)[:, None] * (te - le)
    p = le + (x0 + 0.75 * dx)[:, None] * (te - le)
    xq, zq = _section_frame(q, le, cdir, nrm)
    xp, zp = _section_frame(p, le, cdir, nrm)
    rx = xp[:, None] - xq[None, :]
    rz = zp[:, None] - zq[None, :]
    M = -rx / (2.0 * np.pi * (rx * rx + rz * rz))
    if ground is not None or polar_line is not None:
        if polar_line is not None:
            xi, zi = _polar_images(polar_line, float(lattice.chord[s]), xq, zq)
        else:
            xi, zi = _section_frame(_section_images(ground, q, cdir, nrm), le, cdir, nrm)
        rxi = xp[:, None] - xi[None, :]
        rzi = zp[:, None] - zi[None, :]
        M = M + rxi / (2.0 * np.pi * (rxi * rxi + rzi * rzi))
    theta = (x0 >= x_hinge - 1e-12).astype(float)
    if (ground is not None or polar_line is not None) and (flap_angle != 0.0 or slope != 0.0):
        # The own vortices are on the chord line: only the images have a velocity along the chord.
        M = M + (slope + flap_angle * theta)[:, None] * rzi / (2.0 * np.pi * (rxi * rxi + rzi * rzi))
    g = np.linalg.solve(M, np.column_stack([-np.ones(n_panels), theta]))
    return float(-g[:, 1].sum() / g[:, 0].sum())


def _clean_section_lift(
    lattice: VortexLattice, strips: np.ndarray, polar_lines: np.ndarray, shift: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the attitude [rad] of each strip and the lift [-] of its clean section at a larger attitude.

    The coupling adds a flap to one polar of a ground height by a shift: it
    reads the polar of the clean section at a larger angle. The polar then
    holds the ground effect of the clean section at that attitude, which is
    not the one of the flapped strip. This function gives the lift of the
    thin clean section there, with the relation of :func:`_vlm_section_lines`.

    Parameters
    ----------
    lattice : VortexLattice
        The lattice with the flap.
    strips : numpy.ndarray
        Strip indices.
    polar_lines : numpy.ndarray
        Ground lines of the polars of these strips (:func:`_polar_ground_lines`).
    shift : numpy.ndarray
        Shift of the angle at which the polar is read [rad].
    """
    angle = np.arctan2(-polar_lines[:, 0], polar_lines[:, 1])
    lines = _ground_lines_at(angle + shift, polar_lines[:, 2], strips)
    slope, zero, _ = _vlm_section_lines(lattice, strips, None, np.zeros(len(strips), dtype=bool), polar_lines=lines,
                                        without_flap=True)
    return angle, slope * (angle + shift - zero)


def _thin_airfoil_zero_lift(
    lattice: VortexLattice,
    aircraft: Aircraft,
    strips: np.ndarray,
    a_sec: np.ndarray,
    alpha0: np.ndarray,
    alpha0_clean: np.ndarray,
    ground: GroundPlane | None,
    with_images: np.ndarray,
    polar_lines: np.ndarray | None = None,
    flap_factor: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the zero-lift angle [rad] of the thin-airfoil model of each VLM strip, and the flap angle of its polar.

    A strip without a deflected control keeps the zero-lift angle of the
    lattice section, so its lift offset is zero. A strip with a control has
    ``alpha0_clean - tau(x_h) phi kappa``: the clean lattice section, the
    Glauert flap shift of the polar flap (hinge ``x_h`` [-], deflection
    ``phi`` [rad]) and the ground factor ``kappa`` of the flap shift. In
    free air (or with a free-air polar) ``kappa`` is 1. With a polar that
    holds the ground height, ``kappa`` is the ratio of the flap shifts of
    the converged 2D section with and without images
    (:func:`_section_flap_shift`), at the deflection and with the zero-lift
    angle of the clean section, as in the lattice section. The images are
    those that the polar holds, as in :func:`_vlm_section_lines`.

    When the coupling adds the flap to one polar of a ground height, the
    model is the clean section at the angle at which the polar is read
    (:func:`_clean_section_lift`). Its lift at the attitude of the strip gives
    the zero-lift angle.

    Parameters
    ----------
    lattice : VortexLattice
        The lattice.
    aircraft : Aircraft
        The geometry (controls of the strips).
    strips : numpy.ndarray
        Independent strip indices.
    a_sec : numpy.ndarray
        Lift slopes of the lattice sections [1/rad].
    alpha0 : numpy.ndarray
        Zero-lift angles of the lattice sections [rad].
    alpha0_clean : numpy.ndarray
        Zero-lift angles of the clean lattice sections [rad].
    ground : GroundPlane or None
        Ground plane of the case.
    with_images : numpy.ndarray
        True for the strips whose polar holds the ground height.
    polar_lines : numpy.ndarray, optional
        Ground lines of the polars of one ground height (:func:`_polar_ground_lines`).
    flap_factor : numpy.ndarray, optional
        Ground factor of the flap shift that the coupling added to the polar
        of each strip [-], NaN for the other strips.

    Returns
    -------
    tuple of numpy.ndarray
        Zero-lift angles of the thin-airfoil models [rad], and the flap angle
        ``phi kappa`` [rad] whose thin-airfoil moment the polar holds.
    """
    out = np.asarray(alpha0, dtype=float).copy()
    turn = np.zeros(len(strips))
    free_shift: dict[float, float] = {}
    for i, s in enumerate(strips):
        flap_deg, hinge = _strip_control(lattice, aircraft, s)
        if flap_deg == 0.0 or hinge is None:
            continue
        kappa = 1.0
        line = None if polar_lines is None or not np.isfinite(polar_lines[i, 2]) else polar_lines[i]
        if flap_factor is not None and np.isfinite(flap_factor[i]):
            kappa = float(flap_factor[i])
        elif (line is not None or (ground is not None and with_images[i])) and 0.0 < float(hinge) < 1.0:
            key = round(float(hinge), 12)
            # BLAS on one thread: a threaded solve of this size is much slower.
            with blas_single_thread():
                if key not in free_shift:
                    free_shift[key] = _section_flap_shift(lattice, s, float(hinge), None)
                kappa = _section_flap_shift(lattice, s, float(hinge), ground, polar_line=line, slope=float(alpha0_clean[i]),
                                            flap_angle=-np.radians(flap_deg)) / free_shift[key]
        tau = flap_effectiveness(float(hinge))
        out[i] = float(alpha0_clean[i]) - tau * np.radians(flap_deg) * kappa
        turn[i] = (alpha0_clean[i] - out[i]) / tau if tau != 0.0 else 0.0
    added = np.flatnonzero(np.isfinite(flap_factor)) if flap_factor is not None else np.empty(0, dtype=int)
    if added.size:
        shift = np.asarray(alpha0_clean)[added] - out[added]
        angle, lift = _clean_section_lift(lattice, np.asarray(strips)[added], polar_lines[added], shift)
        out[added] = angle - lift / np.asarray(a_sec)[added]
    return out, turn


def _llt_section_slopes(
    lattice: VortexLattice, strips: np.ndarray, ground: GroundPlane | None, with_images: np.ndarray,
    polar_lines: np.ndarray | None = None,
) -> np.ndarray:
    """Return the lift slope [1/rad] of each lifting-line strip section.

    The section is the strip airfoil with its slope ``a0``. With
    ``with_images`` the bound vortex of the section also has its image in
    the ground line of the section plane, as in the lifting-line equations
    (method of images, Katz and Plotkin 2001). Per unit circulation, the
    image gives the velocity ``K`` [1/m] normal to the chord and ``K_a``
    [1/m] along the chord at the section point of the solver (the
    three-quarter chord or the quarter chord), from
    :func:`ventorum.aero.section_speed.image_velocity`. For an unswept wing
    of infinite span, the equation of a strip is ``(2 / (a0 c) - K +
    alpha_L0 K_a) Gamma = V (alpha - alpha_L0)``, so the slope is ``a0 / (1 -
    a0 c (K - alpha_L0 K_a) / 2)`` and the zero-lift angle does not change.
    ``K_a`` is negative: the image lowers the chordwise speed, and thus the
    lift of the camber. A polar that holds the ground height replaces this
    lift. It does not add to it.

    Parameters
    ----------
    lattice : VortexLattice
        The lifting-line lattice.
    strips : numpy.ndarray
        Independent strip indices.
    ground : GroundPlane or None
        Ground plane of the case.
    with_images : numpy.ndarray
        True for the strips whose polar holds the ground height.
    polar_lines : numpy.ndarray, optional
        Ground lines of the polars of one ground height
        (:func:`_polar_ground_lines`). Such a strip has its image in this
        line, also in free air.

    Returns
    -------
    numpy.ndarray
        Lift slopes of the strip sections [1/rad].
    """
    a_sec = np.maximum(lattice.a0[strips], 1e-6)
    lined = np.zeros(len(strips), dtype=bool) if polar_lines is None else np.isfinite(polar_lines[:, 2])

    def add_image(on: np.ndarray, ground_normal: np.ndarray, distance: np.ndarray) -> None:
        # *distance* [m] is that of the bound vortex from the ground line in the section plane.
        s = np.asarray(strips)[on]
        chord, chord_dir, normal = lattice.chord[s], lattice.chord_dir[s], lattice.normal[s]
        image = image_velocity(chord_dir, normal, ground_normal, 0.5 * chord * _llt_weissinger_mask(lattice)[s],
                               distance, np)
        direction = zero_lift_direction(normal, section_axis(chord_dir, lattice.dl[s]), lattice.alpha_L0[s])
        a_sec[on] /= 1.0 - 0.5 * a_sec[on] * chord * np.sum(image * direction, axis=1)

    on = np.flatnonzero(np.asarray(with_images, dtype=bool) & ~lined)
    if ground is not None and on.size:
        s = np.asarray(strips)[on]
        in_plane = np.hypot(lattice.chord_dir[s] @ ground.normal, lattice.normal[s] @ ground.normal)
        add_image(on, ground.normal, ground.height(lattice.qc_mid[s]) / in_plane)
    on = np.flatnonzero(lined)
    if on.size:
        s = np.asarray(strips)[on]
        gx, gz, height = polar_lines[on].T
        add_image(on, gx[:, None] * lattice.chord_dir[s] + gz[:, None] * lattice.normal[s], height * lattice.chord[s])
    return a_sec


def _strip_span_axes(lattice: VortexLattice, strips: np.ndarray) -> np.ndarray:
    """Return the unit span axis ``n x c`` [-] of each strip, shape (n_strips, 3).

    The axis is normal to the section plane of the strip: the plane of its
    chord direction ``c`` and its normal ``n``. The 2D section relation of
    the strip and the section cut of the panel coupling use this plane. An
    axis within 1e-12 of +y is set to +y exactly, so a planar strip keeps
    the arithmetic of the global angle of attack.
    """
    axes = np.cross(lattice.normal[strips], lattice.chord_dir[strips])
    axes = axes / np.linalg.norm(axes, axis=1)[:, None]
    planar = (np.abs(axes[:, 0]) < 1e-12) & (np.abs(axes[:, 2]) < 1e-12) & (axes[:, 1] > 0.0)
    axes[planar] = (0.0, 1.0, 0.0)
    return axes


def _section_onset_derivative(direction: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """Return the change of the onset direction per unit section angle [1/rad].

    The section angle of a strip is the angle of the onset in its section
    plane, measured from the chord towards the strip normal. A change of
    this angle turns the in-plane part of the onset ``d_p = d - (d . e) e``
    about the span axis ``e``. Thus the onset changes by ``d_p x e`` per
    radian. The spanwise part of the onset does not change. For a planar
    strip (``e`` = +y) this is the derivative of the free-stream direction
    with respect to the angle of attack,
    ``cos(beta) [-sin(alpha), 0, cos(alpha)]``.

    Parameters
    ----------
    direction : numpy.ndarray
        Unit free-stream direction [-], shape (3,), or the unit local
        onset direction of each strip [-], shape (n_strips, 3) (with body
        rates).
    axes : numpy.ndarray
        Unit span axes of the strips [-], shape (n_strips, 3).

    Returns
    -------
    numpy.ndarray
        Onset change per unit section angle [1/rad], shape (n_strips, 3).
        Its norm is the in-plane part of the unit onset; it is parallel to
        the section lift direction.
    """
    direction = np.asarray(direction, dtype=float)
    if direction.ndim == 2:
        in_plane = direction - np.sum(axes * direction, axis=1)[:, None] * axes
        return np.cross(in_plane, axes)
    in_plane = direction[None, :] - (axes @ direction)[:, None] * axes
    return np.cross(in_plane, axes)


def _strip_onset_derivative(
    lattice: VortexLattice, model: str, direction: np.ndarray, strips: np.ndarray
) -> np.ndarray:
    """Return the onset change per unit section angle of each strip of *model* [1/rad].

    A section of the lifting line has the onset without its part along the
    bound vortex (:func:`ventorum.aero.section_speed.section_onset`). The
    result and *direction* are those of :func:`_section_onset_derivative`.
    """
    if model == "llt":
        direction = section_onset(direction, lattice.chord_dir[strips], lattice.dl[strips])
    return _section_onset_derivative(direction, _strip_span_axes(lattice, strips))


def _rhs_derivative(
    lattice: VortexLattice,
    model: str,
    umap: UnknownMap,
    V_inf: float | np.ndarray,
    u_strip: np.ndarray,
    strips: np.ndarray,
) -> np.ndarray:
    """Return the right-hand-side change per unit correction of each strip.

    A correction ``delta_s`` lowers the section angle of strip s: the
    in-plane onset of its boundary condition turns about the strip span
    axis by ``-delta_s``. The onset changes by ``-delta_s u_s``, with
    ``u_s`` from :func:`_strip_onset_derivative` (one row per strip of
    *strips*, [1/rad]; a single vector applies to all strips). The columns
    are ``d rhs / d delta_s``, shape (n_unknowns, n_strips). The right-hand
    side of the lifting line is the onset along the zero-lift direction of
    the strip (:func:`ventorum.aero.section_speed.zero_lift_direction`).

    *V_inf* is the free-stream speed [m/s], or with body rates an array
    of the local onset speed of each strip of *strips* [m/s]: the
    correction then turns the local onset of the strip.
    """
    u_strip = np.atleast_2d(np.asarray(u_strip, dtype=float))
    unk_strip = lattice.panel_strip[umap.unknown_panels]
    if model == "vlm":
        n_vec = lattice.normal_bc[umap.unknown_panels]
        sign = 1.0
    else:
        n_vec = _llt_strip_data(lattice, umap)["zero_lift"]
        sign = -1.0
    if np.ndim(V_inf) > 0:
        # Local onset speed of each strip (body rates).
        speed = np.asarray(V_inf, dtype=float)
        col_of = np.full(lattice.n_strips, -1)
        col_of[strips] = np.arange(len(strips))
        cols = col_of[unk_strip]
        w = np.zeros(len(unk_strip))
        own = cols >= 0
        w[own] = sign * speed[cols[own]] * np.sum(n_vec[own] * u_strip[cols[own]], axis=1)
    elif np.all(u_strip == u_strip[0]):
        # One onset change for all strips (a planar configuration).
        w = sign * V_inf * (n_vec @ u_strip[0])
    else:
        col_of = np.full(lattice.n_strips, -1)
        col_of[strips] = np.arange(len(strips))
        cols = col_of[unk_strip]
        w = np.zeros(len(unk_strip))
        own = cols >= 0
        w[own] = sign * V_inf * np.sum(n_vec[own] * u_strip[cols[own]], axis=1)
    B = np.zeros((umap.n, len(strips)))
    listed = np.asarray(strips, dtype=int)
    if np.unique(listed).size == listed.size:
        # One assignment: the column of each unknown of a listed strip.
        col_of = np.full(lattice.n_strips, -1)
        col_of[listed] = np.arange(listed.size)
        cols = col_of[unk_strip]
        rows = np.flatnonzero(cols >= 0)
        B[rows, cols[rows]] = w[rows]
        return B
    for col, s in enumerate(strips):
        mask = unk_strip == s
        B[mask, col] = w[mask]
    return B


def _strip_sums(values: np.ndarray, unk_strip: np.ndarray, strips: np.ndarray) -> np.ndarray:
    """Return the sum of the rows of *values* of each strip of *strips* (axis 0).

    The rows of strip s are the rows with ``unk_strip == s``. When the rows
    are in blocks of equal length in the order of *strips* (the unknowns of
    a lattice are in strip order), one reduction over a reshaped array
    gives the sums. It adds the rows of each block in the same order as a
    sum over the rows of the block alone, so the values are the same bits.
    Otherwise the function sums the rows of each strip in turn.
    """
    strips = np.asarray(strips, dtype=int)
    n = strips.size
    per = unk_strip.size // n if n else 0
    if n and per and per * n == unk_strip.size and np.array_equal(unk_strip, np.repeat(strips, per)):
        blocks = np.ascontiguousarray(values).reshape(n, per, *values.shape[1:])
        return blocks.sum(axis=1)
    return np.array([np.sum(values[unk_strip == s], axis=0) for s in strips])


# ═══════════════════════════════════════════════════════════════════════════════
# One condition
# ═══════════════════════════════════════════════════════════════════════════════

#: First names of the ``geom_cache`` keys of the loads that depend only on
#: the lattice geometry: the Trefftz core data, the load points and
#: segments, the symmetric fold and the full unknown map (see
#: :mod:`ventorum.aero.loads`). The airfoil groups are not in the list.
_LOADS_GEOMETRY_KEYS = frozenset({"trefftz_core_data", "loads_geom", "symmetric_fold_geometry", "loads_full_map",
                                  "loads_points"})

#: Lattice fields that do not set the load geometry: the airfoils, the
#: caches, and lists that the lattice cache copies for each caller.
_NOT_LOADS_GEOMETRY = frozenset({"airfoils", "geom_cache", "kernel_cache", "control_info", "mesh_warnings",
                                 "join_warnings"})


def _is_loads_geometry(key: Any) -> bool:
    """Return True for a ``geom_cache`` key of the load geometry."""
    name = key[0] if isinstance(key, tuple) and key else key
    return isinstance(name, str) and name in _LOADS_GEOMETRY_KEYS


def _shared_loads_geometry(lattice: VortexLattice) -> dict:
    """Return the load geometry data that the V1 load lattices of *lattice* share.

    The loads of each condition use a copy of *lattice* with the strip
    polars as airfoils (``dataclasses.replace``). The copy has the same
    geometry arrays, but a new ``geom_cache``. The geometry entries of the
    loads (see :data:`_LOADS_GEOMETRY_KEYS`) depend only on these arrays,
    so the copies of all conditions and calls can share them. The entries
    that depend on the airfoils stay with each copy.

    The store is in ``lattice.geom_cache`` with the field objects of
    *lattice*. A lattice with other field objects (for example a copy with
    new arrays) gets a new store. The arrays of a cached lattice are
    read-only, so they cannot change in place.
    """
    fields = tuple(getattr(lattice, f.name) for f in dataclasses.fields(lattice)
                   if f.name not in _NOT_LOADS_GEOMETRY)
    held = lattice.geom_cache.get("v1_loads_geometry")
    if held is not None and len(held[0]) == len(fields) and all(
            a is b or (type(a) is type(b) and isinstance(a, (bool, int, float, str)) and a == b)
            for a, b in zip(held[0], fields)):
        return held[1]
    store: dict = {}
    lattice.geom_cache["v1_loads_geometry"] = (fields, store)
    return store


def _keep_loads_geometry(loads_lattice: VortexLattice, store: dict) -> None:
    """Add the new load geometry entries of a V1 load lattice to the shared *store*."""
    for key, value in list(loads_lattice.geom_cache.items()):
        if key not in store and _is_loads_geometry(key):
            store[key] = value


@dataclasses.dataclass
class _Factorization:
    """LU factors of the last system matrix and the number of factorizations."""

    matrix: np.ndarray | None = None
    lu: tuple | None = None
    count: int = 0
    device_matrix: Any = None
    device_lu: tuple | None = None

    def get(self, A: np.ndarray) -> tuple[tuple, bool]:
        """Return the LU factors of *A*; reuse them when *A* did not change."""
        if self.matrix is not None and self.matrix.shape == A.shape and np.array_equal(self.matrix, A):
            return self.lu, False  # type: ignore[return-value]
        self.lu = scipy.linalg.lu_factor(A)
        self.matrix = A.copy()
        self.count += 1
        return self.lu, True


def _device_response(lattice, solver, model, condition, ground, wd, ref_point, use_sym, two_variable,
                     n_cases, in_ground, cpu_reason=None):
    """Select the device for this batch and prepare the current lattice system.

    With *cpu_reason* the CPU solves the case, and the dispatch record gives
    this reason (see :func:`_solve_with_memory_fallback`).
    """
    n = lattice.n_panels
    if cpu_reason is not None:
        return None, _cpu_dispatch(n, 1, cpu_reason, solver.name)
    from ventorum import gpu
    from ventorum.gpu import pipeline
    from ventorum.hardware.profile import active_profile
    from ventorum.utils.parallel import _local

    if gpu.get_device() == "auto" and getattr(_local, "worker_threads", None) is not None:
        use, reason = False, "called inside a CPU worker thread"
    else:
        work = pipeline.work_estimate(lattice, n_cases, in_ground)
        use, reason = gpu.use_gpu(work, solver.name, n_cases, n, return_reason=True)
    if use:
        from ventorum.gpu.memory import DeviceMemoryShort
        from ventorum.gpu.viscous_lattice import prepare

        precision = gpu.get_precision()
        umap = _unknown_map(lattice, condition, ground, use_sym)
        try:
            response = prepare(lattice, model, condition, ground, wd, ref_point, umap, precision, two_variable)
        except DeviceMemoryShort as exc:
            # A short device memory is not a refusal (owner decision): the
            # case goes to the CPU path with one warning.
            from ventorum.gpu import memory as gpu_memory

            reason = gpu_memory.warn_device_memory_fallback(exc, "The viscous lattice solve")
            gpu.memory.trim()
            return None, _cpu_dispatch(n, 1, reason, solver.name)
        if response is not None:
            return response, dict(device="gpu", precision=precision, reason=reason,
                                  backends=pipeline._backends(solver.name), profile=active_profile() is not None,
                                  threads=None, workers=None, plan_source=None)
        reason = "The GPU needs the same number of sources for each unknown."
        gpu.memory.trim()
    return None, _cpu_dispatch(n, 1, reason, solver.name)


def _solve_with_memory_fallback(solver, model, aircraft, condition, settings, resolver, fact, *args,
                                **kwargs) -> SolverResult:
    """Solve one condition (:func:`_solve_condition`), on the CPU after an out-of-memory error of the GPU.

    A device memory that is short at its check sends the case to the CPU
    before the first allocation (:func:`_device_response`). The GPU can also
    run out of memory later, for example when another process takes memory.
    The condition then runs again on the CPU, with one warning and the note
    of the lattice fallback (:func:`_memory_fallback_note`). The result is
    the one of a CPU solve with the same start. The parameters are those of
    :func:`_solve_condition`.
    """
    count = fact.count
    try:
        return _solve_condition(solver, model, aircraft, condition, settings, resolver, fact, *args, **kwargs)
    except (RuntimeError, MemoryError) as exc:
        from ventorum.gpu.pipeline import is_out_of_memory

        if not is_out_of_memory(exc):
            raise
        # Drop the traceback: its frames hold device tensors.
        error = exc.with_traceback(None)
    from ventorum.gpu import memory as gpu_memory

    fact.count, fact.device_matrix, fact.device_lu = count, None, None
    gpu_memory.trim()
    reason = gpu_memory.warn_out_of_memory_fallback(error, "The viscous lattice solve")
    return _solve_condition(solver, model, aircraft, condition, settings, resolver, fact, *args, cpu_reason=reason,
                            **kwargs)


def _memory_fallback_note(result, reason) -> None:
    """Add the note of a GPU memory fallback (see :func:`_solve_with_memory_fallback`) to a CPU *result*.

    The note gives the device reason (owner decision), in the notes and the
    trust warnings. Other CPU reasons add no note.
    """
    from ventorum.gpu import memory as gpu_memory

    if gpu_memory.is_memory_fallback_reason(reason):
        gpu_memory.add_device_memory_note([result], reason)


#: Floors of the relative residual [-] after the float32 LU refinement with
#: float64 residuals. They are design constants and regression bounds with a
#: wide margin over the refined residuals that the GPU tests measure (see
#: tests/test_viscous_gpu.py and the theory manual). The moment-only option
#: uses the unit solutions of the inviscid panel solver. That solver rounds
#: the refined solution to float32, so the option keeps the float32 limit of
#: the inviscid panel solve (:data:`ventorum.core.trust.FLOAT32_RESIDUAL_WARNING`).
REFINEMENT_FLOOR_LATTICE = 1.0e-12
REFINEMENT_FLOOR_PANEL = 1.0e-8


def _record_refinement(result, residual, floor):
    """Report the largest relative defect [-] of the float32 solves.

    A defect above *floor* [-] gives a trust note and a rating cap (see
    :func:`ventorum.core.trust.cap_refinement_trust`).
    """
    if residual is None:
        return
    result.details["dispatch"]["refinement_residual"] = residual
    result.details["dispatch"]["refinement_floor"] = floor
    if not np.isfinite(residual) or residual > floor:
        worst = "MODERATE" if residual <= REFINEMENT_RESIDUAL_UNRELIABLE else "UNRELIABLE"
        note = (f"The float32 LU refinement missed the relative residual limit of {floor:g} "
                f"(largest residual {residual:.3g}). The rating is at most {worst}. "
                "Check the result in float64.")
        result.details["notes"].append(note)
        totals = result.totals
        totals.trust = cap_refinement_trust(totals.trust, residual, floor, totals.CL, totals.CDi, totals.CD_total)
        totals.trust.warnings.append(note)


def _not_converged_note(sol: dict, max_iter: int, tol: float) -> str:
    """Return the warning text of a coupling that did not converge."""
    coefficient = "Cl or Cm" if "delta2" in sol else "Cl"
    history = sol.get("primary_residual_history", sol["hist"])
    iterations = sol.get("total_iterations", sol.get("primary_iterations", len(sol["hist"]) - 1))
    diagnostic = (" The first in-table saw-tooth root is shown for diagnosis only."
                  if "primary_residual_history" in sol else "")
    large = sol.get("large_correction")
    if large is not None:
        turn = (f"{large['strips']} of {large['of']} strips have a correction of 90 deg or more "
                f"(largest {np.degrees(large['largest']):.1f} deg). "
                "A strip needs a correction of about its own incidence to lose all its lift.")
        if large["closed"]:
            return (
                f"The alpha-correction coupling did not converge to a usable state. {turn} "
                f"The largest strip {coefficient} residual is below the tolerance after {iterations} iterations "
                f"({history[-1]:.2e}, tolerance {tol:.1e}). "
                "The result is not reliable; no branch search was run."
            )
        diagnostic += " " + turn
    return (
        f"The alpha-correction coupling did not converge in {iterations} iterations "
        f"(largest strip {coefficient} residual {history[-1]:.2e}, tolerance {tol:.1e}). "
        "The result is not reliable; no branch search was run." + diagnostic
    )


def _polar_lift_table(polar: Any, circulation: bool = False) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the angles [rad] and the lift coefficients [-] of a tabulated polar, or None.

    With *circulation* the lift is the circulation lift.
    """
    if not isinstance(polar, TabulatedAirfoil):
        return None
    alpha, cl, _, _ = polar.tables()
    alpha = np.asarray(alpha, dtype=float)
    cl = np.asarray(polar.Cl_circulation(alpha) if circulation else cl, dtype=float)
    return alpha, cl


def _stall_points(cl: np.ndarray) -> tuple[int | None, int | None]:
    """Return the points of the positive and of the negative stall of a lift table, or None for a side without a stall.

    A stall is the largest or the smallest lift *cl* [-] at an interior point.
    The negative stall is below the positive one in angle. A table that does
    not contain both can have them in the other order: the lift past the
    positive stall can be smaller than at the first point of a table that
    starts above its zero-lift angle. Then only the point whose lift has the
    sign of its stall counts.
    """
    top, low, last = int(np.argmax(cl)), int(np.argmin(cl)), len(cl) - 1
    ordered = low < top
    return (top if 0 < top < last and (ordered or cl[top] > 0.0) else None,
            low if 0 < low < last and (ordered or cl[low] < 0.0) else None)


def _alpha_cl_extremum(polar: Any, circulation: bool = False, *, negative: bool = False) -> float | None:
    """Return the stall angle [rad] of a tabulated polar, or None.

    Use the Cl minimum at negative stall and the maximum otherwise.
    With *circulation* the circulation lift is used. An extremum at
    an end of the table is not a stall (the table can stop before the
    stall, for example a ground polar that stops where the section touches
    the ground), so the function returns None for it, as
    :func:`ventorum.core.trust.polar_limits` does.
    """
    return _table_cl_extremum(_polar_lift_table(polar, circulation), negative)


def _table_cl_extremum(table: tuple[np.ndarray, np.ndarray] | None, negative: bool) -> float | None:
    """Return the angle [rad] of an interior lift extremum, if present."""
    if table is None:
        return None
    alpha, cl = table
    k = int(np.argmin(cl) if negative else np.argmax(cl))
    if not 0 < k < alpha.size - 1:
        return None
    return float(alpha[k])


def _alpha_cl_max(polar: Any, circulation: bool = False) -> float | None:
    """Return the angle [rad] of the interior Cl maximum, or None."""
    return _alpha_cl_extremum(polar, circulation)


#: Flag of a strip whose section slope is zero or negative past a stall of its polar.
FLAG_POST_STALL = "post-stall, non-unique"
#: Flag of a strip whose angle is outside its polar table and not past a stall
#: of the table: the polar gives its end values there (slope zero).
FLAG_OUTSIDE_TABLE = "outside polar table"
#: Flag of a strip with a positive section slope.
FLAG_ATTACHED = "attached"


def _strip_stall_state(
    polars: Sequence[Any],
    alpha_v: np.ndarray,
    m: np.ndarray,
    circulation: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the post-stall and the outside-table masks of the strips.

    A strip with a section slope ``m <= 0`` is post-stall, except when its
    angle is outside the table of its polar and did not pass a stall of the
    table (:func:`_stall_points`). There the zero slope comes from the end
    values of the table, not from a stall.

    Parameters
    ----------
    polars : sequence
        Polar of each solved strip.
    alpha_v : numpy.ndarray
        Section angle of each strip [rad].
    m : numpy.ndarray
        Section lift slope of each strip at ``alpha_v`` [1/rad].
    circulation : numpy.ndarray or None
        True on a strip that reads the circulation lift of its polar.

    Returns
    -------
    post_stall : numpy.ndarray
        Boolean mask of the post-stall strips.
    outside : numpy.ndarray
        Boolean mask of the strips whose angle is outside their polar table.
    """
    alpha_v = np.asarray(alpha_v, dtype=float)
    stalled = np.asarray(m, dtype=float) <= 0.0
    outside = np.zeros(alpha_v.shape, dtype=bool)
    past_stall = np.zeros(alpha_v.shape, dtype=bool)
    for j, polar in enumerate(polars):
        circ = bool(circulation[j]) if circulation is not None else False
        table = _polar_lift_table(polar, circ)
        if table is None:
            continue
        alpha, cl = table
        a = float(alpha_v[j])
        if alpha[0] <= a <= alpha[-1]:
            continue
        outside[j] = True
        top, low = _stall_points(cl)
        past_stall[j] = bool((top is not None and a > alpha[top]) or (low is not None and a < alpha[low]))
    post_stall = stalled & (~outside | past_stall)
    return post_stall, outside


def _strip_flag_names(post_stall: np.ndarray, outside: np.ndarray) -> np.ndarray:
    """Return the flag of each strip from its post-stall and outside-table masks."""
    return np.where(post_stall, FLAG_POST_STALL, np.where(outside, FLAG_OUTSIDE_TABLE, FLAG_ATTACHED))


def _uses_circulation_lift(polars: Sequence[Any]) -> np.ndarray:
    """Select circulation lift for each lattice strip whose polar supplies it."""
    return np.array(
        [isinstance(p, TabulatedAirfoil) and p.has_circulation_lift for p in polars],
        dtype=bool,
    )


# Row sums, polar interpolation and differences of nearly equal values
# can lose several bits. Allow 64 binary64 epsilons on the unit scale
# (angles in rad, lift coefficients and relative circulation steps).
# This margin applies to restart decisions only. Keep the residual test.
_RESTART_EPS = 64 * np.finfo(float).eps


def _stall_thresholds(excess):
    """Return one lower bound [rad] per group of tied positive stall excesses [rad]."""
    values = np.sort(excess[excess > _RESTART_EPS])
    return values[np.diff(values, prepend=-np.inf) > _RESTART_EPS]


def _crossing_order(angles, zero):
    """Order crossing angles [rad] by distance from zero lift [rad], then by angle."""
    distance = np.abs(angles - zero)
    order = np.argsort(distance, kind="stable")
    steps = np.diff(distance[order])
    if np.any(steps <= _RESTART_EPS):
        groups = np.cumsum(np.r_[True, steps > _RESTART_EPS])
        order = order[np.lexsort((angles[order], groups))]
    return order


def _trajectory_start(
    tables: Sequence[tuple[np.ndarray, np.ndarray] | None],
    alpha0: np.ndarray,
    slope: np.ndarray,
    delta: np.ndarray,
    cl: np.ndarray,
    response: np.ndarray,
    stalled: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate a start correction [rad] on the selected branch.

    Use the inclined trajectory of Wu, Gopalarathnam and Kim (2005,
    scheme 2). A change h [rad] moves lift by -response * h [-] and
    angle by (1 - response / slope) * h [rad]. Intersect the line with
    the segments between polar knots. Only the start uses these segments.
    The polar angles, zero-lift angles and corrections are in rad.
    The slope and response are in 1/rad.
    """
    seed = delta.copy()
    for i, table in enumerate(tables):
        if table is None:
            continue
        angles, lift = table
        # Eliminate h without dividing by the angle or lift response.
        turn = angles - alpha0[i] - lift / slope[i]
        gap = cl[i] - lift - response[i] * (turn - delta[i])
        # Include a crossing at a knot even when the sign does not change.
        gap[np.abs(gap) <= _RESTART_EPS] = 0.
        j = np.flatnonzero((gap[:-1] * gap[1:] <= 0) & (gap[:-1] != gap[1:]))
        if j.size:
            fraction = gap[j] / (gap[j] - gap[j + 1])
            crossings = angles[j] + fraction * (angles[j + 1] - angles[j])
            distances = np.abs(crossings - alpha0[i])
            # The knots are in increasing angle order. Keep the lower
            # angle when two distances agree to round-off.
            if stalled is not None and stalled[i]:
                k = np.argmax(distances >= distances.max() - _RESTART_EPS)
            else:
                k = np.argmax(distances <= distances.min() + _RESTART_EPS)
            left = j[k]
            seed[i] = turn[left] + fraction[k] * (turn[left + 1] - turn[left])
    return seed


def _trajectory_starts(tables, alpha0, a_sec, cl0, D):
    """Yield Newton starts [rad] from the crossings nearest zero lift.

    Adapt the trajectory of Wu, Gopalarathnam and Kim (2005).
    First change all strips together, then each strip alone. Next keep
    the common estimate only on strips past stall. Move the boundary
    towards the largest excess angle [rad]. These starts have no tags.
    """
    collective = _trajectory_start(tables, alpha0, a_sec, np.zeros_like(cl0), cl0, D.sum(axis=1))
    yield _trajectory_start(tables, alpha0, a_sec, collective, cl0 - D @ collective, D.diagonal()), None
    excess = np.zeros_like(cl0)
    for i, angle in enumerate(alpha0 + cl0 / a_sec):
        stall = _table_cl_extremum(tables[i], angle < 0)
        if stall is not None:
            excess[i] = stall - angle if angle < 0 else angle - stall
    for threshold in _stall_thresholds(excess):
        yield np.where(excess >= threshold, collective, 0.), None


def _stall_tags(previous, multiple, single, surfaces):
    """Fill ambiguous attached runs between stalled strips on the same surface.

    Keep the tags of multiple crossings from the previous step. A single
    crossing sets its own tag (Wu, Gopalarathnam and Kim 2005,
    NASA NTRS 20050207439, p. 3).
    """
    tags = np.where(multiple, previous, single)
    stalled = np.flatnonzero(tags)
    for left, right in zip(stalled, stalled[1:]):
        if right > left + 1 and surfaces[left] == surfaces[right] and multiple[left + 1:right].all():
            tags[left + 1:right] = True
    return tags


#: Relative distance to a double root of a section cubic that uses the
#: reference solver [-]. Below it the closed form loses digits.
_CROSSING_DISC_EPS = 1e-12

#: Distance to an interval end, in units of the interval, that uses the
#: reference solver [-].
_CROSSING_END_EPS = 64 * np.finfo(float).eps


def _cubic_roots(k0: float, k1: float, k2: float, k3: float, width: float) -> tuple[list[float], bool]:
    """Return the real roots in ``[0, width]`` of ``k0 s^3 + k1 s^2 + k2 s + k3``.

    Scale the polynomial to ``t = s / width`` in [0, 1] and solve it in
    closed form: the trigonometric form for three real roots, Cardano's
    formula for one real root and for a double root at a zero
    discriminant (Press et al. 2007, Numerical Recipes, 3rd ed.,
    section 5.6). Two Newton steps on the scaled polynomial give each
    root to round-off. A cubic or quadratic term that is below the
    round-off of the other terms on the interval is dropped, so the
    degree falls to the polynomial that the interval resolves.

    Parameters
    ----------
    k0, k1, k2, k3 : float
        Coefficients of the cubic in the offset s [rad] from the left
        knot.
    width : float
        Width of the interval [rad].

    Returns
    -------
    roots : list of float
        Real roots in ``[0, width]`` [rad], ascending.
    ambiguous : bool
        True when a root is near a double root or near an interval end.
        The closed form then loses digits, and the caller must use the
        reference solver.
    """
    w2 = width * width
    b0, b1, b2, b3 = k0 * w2 * width, k1 * w2, k2 * width, k3
    a0, a1, a2, a3 = abs(b0), abs(b1), abs(b2), abs(b3)
    if max(a0, a1, a2, a3) == 0.0:
        return [], True
    ambiguous = False
    if a0 <= _CROSSING_END_EPS * max(a1, a2, a3):
        # The cubic term is below the round-off of the others on [0, 1].
        # The far roots can still move a close root, so use the reference.
        b0 = 0.0
        ambiguous = True
    if b0 == 0.0:
        if a1 <= _CROSSING_END_EPS * max(a2, a3):
            b1 = 0.0
            ambiguous = True
        if b1 == 0.0:
            roots = [0.0] if b2 == 0.0 and b3 == 0.0 else ([] if b2 == 0.0 else [-b3 / b2])
            ambiguous = ambiguous or b2 == 0.0
        else:
            disc = b2 * b2 - 4.0 * b1 * b3
            limit = _CROSSING_DISC_EPS * max(b2 * b2, abs(4.0 * b1 * b3))
            if disc < 0.0:
                roots = []
                ambiguous = ambiguous or disc > -limit
            elif disc == 0.0:
                roots, ambiguous = [-b2 / (2.0 * b1)], True
            else:
                sq = math.sqrt(disc)
                roots = sorted([(-b2 - sq) / (2.0 * b1), (-b2 + sq) / (2.0 * b1)])
                ambiguous = ambiguous or disc <= limit
    else:
        a, b, c = b1 / b0, b2 / b0, b3 / b0
        p = b - a * a / 3.0
        q = 2.0 * a * a * a / 27.0 - a * b / 3.0 + c
        half = 0.5 * q
        cube = (p / 3.0) ** 3
        disc = half * half + cube
        ambiguous = ambiguous or abs(disc) <= _CROSSING_DISC_EPS * max(half * half, abs(cube))
        if disc > 0.0:
            sq = math.sqrt(disc)
            u = math.cbrt(-half + sq)
            v = math.cbrt(-half - sq)
            roots = [u + v - a / 3.0]
            # A critical point on the zero line is a grazing (double) root that
            # the rounded coefficients can hide from the closed form.
            qa, qb, qc = 3.0 * b0, 2.0 * b1, b2
            turn_disc = qb * qb - 4.0 * qa * qc
            if turn_disc >= 0.0:
                sq = math.sqrt(turn_disc)
                scale = abs(b0) + abs(b1) + abs(b2) + abs(b3)
                for t in ((-qb - sq) / (2.0 * qa), (-qb + sq) / (2.0 * qa)):
                    if 0.0 < t < 1.0 and abs(((b0 * t + b1) * t + b2) * t + b3) <= 1e-8 * scale:
                        roots.append(t)
        elif disc == 0.0:
            u = math.cbrt(-half)
            roots = [2.0 * u - a / 3.0, -u - a / 3.0]
        else:
            r = math.sqrt(-cube)
            phi = math.acos(max(-1.0, min(1.0, -half / r)))
            radius = 2.0 * math.sqrt(-p / 3.0)
            roots = [radius * math.cos((phi + 2.0 * math.pi * k) / 3.0) - a / 3.0 for k in range(3)]
        polished = []
        for t in roots:
            for _ in range(2):
                f = ((b0 * t + b1) * t + b2) * t + b3
                fp = (3.0 * b0 * t + 2.0 * b1) * t + b2
                if fp == 0.0:
                    break
                step = f / fp
                if step == 0.0:
                    break
                t -= step
            polished.append(t)
        roots = polished
    for t in roots:
        if -_CROSSING_END_EPS <= t <= 1.0 + _CROSSING_END_EPS and min(abs(t), abs(t - 1.0)) <= _CROSSING_END_EPS:
            ambiguous = True
            break
    roots.sort()
    return [t * width for t in roots if 0.0 <= t <= 1.0], ambiguous


class _SectionTrajectory:
    """Intersect a strip trajectory with the PCHIP lift curve at every step.

    Use the trajectory of Wu, Gopalarathnam and Kim (2005) with the
    local response d [1/rad]. Along it Cl + d delta is constant. At a
    crossing, delta = alpha - alpha0 - Cl / slope [rad]. Thus a change
    of the intercept only changes the right side of a cubic equation.
    """

    def __init__(self, polar, circulation, alpha0, slope, d):
        self.lift = polar._pchip()["Clc" if circulation else "Cl"]
        x = self.lift.x
        coefficients = (1. - d / slope) * self.lift.c
        coefficients[-2] += d
        coefficients[-1] += d * (x[:-1] - alpha0)
        self.curve = PPoly(coefficients, x, extrapolate=False)
        # Only solve cubics whose range includes the intercept. Include
        # interior extrema so that a grazing crossing is not lost.
        y = self.curve(x)
        self.low = np.minimum(y[1:], y[:-1])
        self.high = np.maximum(y[1:], y[:-1])
        extrema = self.curve.derivative().roots(extrapolate=False)
        extrema = extrema[np.isfinite(extrema)]
        j = np.clip(np.searchsorted(x, extrema) - 1, 0, len(x) - 2)
        np.minimum.at(self.low, j, self.curve(extrema))
        np.maximum.at(self.high, j, self.curve(extrema))
        self.lower = _alpha_cl_extremum(polar, circulation, negative=True)
        self.upper = _alpha_cl_extremum(polar, circulation)
        self._pieces: dict[int, tuple[float, ...]] = {}

    def _piece(self, j: int) -> tuple[float, ...]:
        """Return the coefficients and bounds of interval *j*, kept after the first use.

        The curve of a trajectory does not change, so an interval has the
        same coefficients at every crossing call. The stored Python floats
        avoid the extraction of the coefficients from the array per call.
        """
        data = self._pieces.get(j)
        if data is None:
            k0, k1, k2, k3 = (float(v) for v in self.curve.c[:, j])
            lo, hi = float(self.curve.x[j]), float(self.curve.x[j + 1])
            data = (k0, k1, k2, k3, lo, hi, hi - lo)
            self._pieces[j] = data
        return data

    def crossings(self, intercept):
        """Return the crossing angles [rad] for the intercept Cl + d delta [-].

        Each piece of the curve is a cubic in the offset s [rad] from its
        left knot. Solve it in closed form (see :func:`_cubic_roots`).
        """
        y = float(intercept)
        indices = np.flatnonzero((self.low <= y) & (y <= self.high)).tolist()
        if not indices:
            return np.empty(0)
        roots: list[float] = []
        for j in indices:
            k0, k1, k2, k3, lo, hi, width = self._piece(j)
            found, ambiguous = _cubic_roots(k0, k1, k2, k3 - y, width)
            if ambiguous:
                # The reference solver: the closed form loses digits near a
                # double root or an interval end.
                part = PPoly.construct_fast(self.curve.c[:, j:j + 1], self.curve.x[j:j + 2], extrapolate=False)
                found = [float(r) - lo for r in part.solve(y, discontinuity=False) if lo <= r <= hi]
            for s in found:
                r = lo + s
                if math.isfinite(r):
                    roots.append(lo if r < lo else (hi if r > hi else r))
        if len(roots) <= 1:
            return np.asarray(roots, dtype=float)
        # The per-interval roots of PPoly.solve are not always sorted (a
        # quadratic piece can give them in descending order). Sort before
        # the deduplication, or it drops a real root of an unsorted pair.
        roots.sort()
        out = [roots[0]]
        previous = roots[0]
        for r in roots[1:]:
            # Two adjacent segments can give the same root at a knot.
            if r - previous > 1e-12:
                out.append(r)
            previous = r
        return np.asarray(out, dtype=float)

    def stalled(self, angle):
        """Test the angle [rad] against both interior lift extrema."""
        return ((self.lower is not None and angle < self.lower - _RESTART_EPS)
                or (self.upper is not None and angle > self.upper + _RESTART_EPS))


def _strip_spike_strips(
    angles: np.ndarray, stalled: np.ndarray, angle_scale: np.ndarray, lattice: VortexLattice,
) -> np.ndarray:
    """Return the centre strip indices of a one-strip stall region or sharp turn [rad].

    Use the full span. Ignore steps across surfaces and at control edges.
    At a turn, compare both angle gradients [rad/m] with the angle range
    of the linear section [rad] per local chord [m]. Each returned index is
    the centre strip of a three-strip stencil: an isolated stalled strip, an
    attached strip between stalled strips, or a sharp turn of the strip
    angles. Index 0 is the first strip in the spanwise order of the lattice
    [0 to n_strips - 1].

    Parameters
    ----------
    angles : numpy.ndarray
        Strip section angles [rad] for the full span of the lattice.
    stalled : numpy.ndarray
        Boolean post-stall mask for the full span of the lattice.
    angle_scale : numpy.ndarray
        Equivalent angle range [rad] of the linear section of each strip:
        the lift range of the strip lift table divided by its section lift
        slope [1/rad], or infinity without a table.
    lattice : VortexLattice
        Lattice geometry. Lengths in m.

    Returns
    -------
    numpy.ndarray
        Sorted full-span strip indices [0 to n_strips - 1] at the centre of
        each spike, or an empty integer array when there is no spike.
    """
    valid = np.diff(lattice.strip_surface) == 0
    if lattice.control_edge_step is not None:
        valid &= ~lattice.control_edge_step[:-1]
    interior = valid[:-1] & valid[1:]
    isolated = np.abs(np.diff(stalled.astype(int), n=2)) == 2
    step = np.diff(angles)
    spacing = 0.5 * (lattice.width[:-1] + lattice.width[1:])
    limit = angle_scale[1:-1] / lattice.chord[1:-1]
    turn = step[:-1] * step[1:] < 0
    # Reject an unresolved turn even if round-off puts it just below the limit.
    magnitude = np.abs(step) + _RESTART_EPS
    sharp = (magnitude[:-1] >= spacing[:-1] * limit) & (magnitude[1:] >= spacing[1:] * limit)
    return np.flatnonzero(interior & (isolated | (turn & sharp))) + 1


def _has_strip_spike(
    angles: np.ndarray, stalled: np.ndarray, angle_scale: np.ndarray, lattice: VortexLattice,
) -> bool:
    """Check for a one-strip stall region or a sharp turn in the strip angles [rad].

    Use the full span. Ignore steps across surfaces and at control edges.
    At a turn, compare both angle gradients [rad/m] with the angle range
    of the linear section [rad] per local chord [m].
    """
    return bool(_strip_spike_strips(angles, stalled, angle_scale, lattice).size)


def _restart_oscillates(lattice, spanwise):
    """Apply the trust rule with a conservative margin on relative circulation steps."""
    stats = lattice_spanwise_stats(lattice, spanwise)
    if stats is not None and stats["sign_change_run"] >= _SAW_TOOTH_RUN:
        return True
    scale = max(np.max(np.abs(sw.gamma)) for sw in spanwise)
    edges = lattice.control_edge_step if stats is not None else None
    for i, sw in enumerate(spanwise):
        # Use the same control edges as the trust check. Count a step
        # tied with its 1e-6 cutoff as active, so a tie cannot hide a run.
        skip = None if edges is None else edges[lattice.surfaces[i].strips][:-1]
        if _sign_change_run(sw.gamma, rel_tol=1e-6 - _RESTART_EPS, skip=skip, case_scale=scale) >= _SAW_TOOTH_RUN:
            return True
    return False


def _restart_boundaries(tables, angles, post):
    """Resolve ties at lift extrema and flag angles [rad] near a held table end."""
    post = post.copy()
    edge = False
    for i, table in enumerate(tables):
        if table is None:
            continue
        x, lift = table
        angle = angles[i]
        if angle <= x[0] + _RESTART_EPS or angle >= x[-1] - _RESTART_EPS:
            edge = True
        # At an interior turn the PCHIP slope is zero. Use its exact
        # stall flag if a few ulp could put the read on either side.
        j = np.searchsorted(x, angle - _RESTART_EPS)
        if 0 < j < x.size - 1 and x[j] <= angle + _RESTART_EPS:
            if (lift[j] - lift[j - 1]) * (lift[j + 1] - lift[j]) <= 0.:
                post[i] = True
    return post, edge


def _strip_spike_result_indices(
    angles: np.ndarray,
    post_stall: np.ndarray,
    tables: Sequence[tuple[np.ndarray, np.ndarray] | None],
    angle_scale: np.ndarray,
    lattice: VortexLattice,
    full: Callable,
) -> list[int]:
    """Return full-span strip-spike centres for a converged lifting-line result.

    Resolve post-stall boundary ties as the restart checks do, then apply
    :func:`_strip_spike_strips` to the full span. The angles [rad], post-stall
    mask, lift tables and equivalent linear-section angle range [rad] are for
    the solved strips before *full* expands them to the full span.

    Parameters
    ----------
    angles : numpy.ndarray
        Section angles [rad] of the solved strips before expansion.
    post_stall : numpy.ndarray
        Boolean post-stall mask of the solved strips before expansion.
    tables : sequence of tuple or None
        Lift tables of the solved strips (see :func:`_polar_lift_table`).
    angle_scale : numpy.ndarray
        Equivalent angle range [rad] of the linear section of each solved
        strip: the lift range of its table divided by its section lift slope
        [1/rad], or infinity without a table.
    lattice : VortexLattice
        Lattice geometry. Lengths in m.
    full : callable
        Map an array of the solved strips to the full span (keyword *dtype*
        gives the output dtype).

    Returns
    -------
    list of int
        Sorted full-span strip indices [0 to n_strips - 1] at the centre of
        each spike.
    """
    post, _ = _restart_boundaries(tables, angles, post_stall)
    return [
        int(s) for s in _strip_spike_strips(
            full(angles), full(post, dtype=bool), full(angle_scale), lattice)
    ]


def _clean_restart_start(result):
    """Test a converged root before it can supply tags or a continuation start."""
    data = result.details
    if data.get("recovery_runs"):
        return True  # This root already passed all restart checks.
    lattice = data["lattice"]
    if data["outside_table_strips"].any() or _restart_oscillates(lattice, result.spanwise):
        return False
    tables = [_polar_lift_table(p, circ) for p, circ in zip(lattice.airfoils, data["strip_circulation_lift"])]
    post, edge = _restart_boundaries(tables, data["alpha_eff"], data["post_stall_strips"])
    ranges = np.array([np.ptp(t[1]) if t is not None else np.inf for t in tables])
    return not edge and not _has_strip_spike(data["alpha_eff"], post, ranges / data["lift_slope_section"], lattice)


def _distinct_restart(difference):
    """Keep the first accepted root on a tie in equivalent lift coefficient [-]."""
    return difference > BRANCH_CL_DIFFERENCE + _RESTART_EPS


def _continue_llt(newton: Callable, neighbour: SolverResult, strips: np.ndarray, cl0: np.ndarray, D: np.ndarray):
    """Follow a neighbour to the current strip equations with four load increments.

    Reconstruct its lift [-] from the section angles and corrections [rad].
    Keep the new response D [1/rad] and polars fixed. Vary the intercept
    of the lift law so that the final solve uses the unmodified equations.
    """
    data = neighbour.details
    delta = data["delta"][strips]
    previous_cl = data["lift_slope_section"][strips] * (
        data["alpha_eff"][strips] - data["alpha0_section"][strips] - delta
    )
    shift = previous_cl - (cl0 - D @ delta)
    # These are work limits for the branch check. A single full step
    # can move Newton to a different root even on a smooth branch.
    histories = []
    for fraction in (0.75, 0.5, 0.25, 0.):
        trial = newton(delta, 8, lift_shift=fraction * shift if fraction else None)
        histories.append(trial["hist"])
        if not trial["converged"]:
            break
        delta = trial["delta"]
    return trial, histories


def _recover_llt(
    primary: dict,
    newton: Callable,
    max_iter: int,
    polars: Sequence[Any],
    use_circ: np.ndarray,
    cl0: np.ndarray,
    D: np.ndarray,
    alpha0: np.ndarray,
    a_sec: np.ndarray,
    previous: SolverResult | None,
    neighbour: SolverResult | None,
    strips: np.ndarray,
    lattice: VortexLattice,
    loads_of: Callable,
    full: Callable,
    incidence: float,
) -> dict:
    """Try trajectory starts, then scheme 2 after a failed post-stall solve.

    Only the second restart pass selects a crossing at each step
    (Wu, Gopalarathnam and Kim 2005, NASA NTRS 20050207439). Each pass can use
    max_iter steps. The response D and section slopes are in 1/rad.
    Corrections and incidence are in rad.
    """
    if not max_iter or not np.any(_strip_stall_state(polars, primary["alpha_v"], primary["m"], use_circ)[0]):
        return primary

    tables = [_polar_lift_table(p, circ) for p, circ in zip(polars, use_circ)]
    d = D.diagonal()
    lines = [_SectionTrajectory(p, use_circ[i], alpha0[i], a_sec[i], d[i]) if _same_interpolation(p) else None
             for i, p in enumerate(polars)]
    # The centre of a symmetric wing is inside the surface. A run
    # across the centre can have a stalled strip at each end.
    index = full(np.arange(len(strips)), dtype=int)

    def tags_at(angles):
        return np.array([line is not None and line.stalled(a) for line, a in zip(lines, angles)])

    def target(delta, tags, residual, slopes):
        # The line through the present state has intercept Cl + d delta.
        cl = cl0 - D @ delta
        near = delta.copy()
        far = delta.copy()
        multiple = np.zeros(len(delta), dtype=bool)
        single = tags.copy()
        found = np.zeros_like(multiple)
        for i, line in enumerate(lines):
            if line is None or d[i] == 0.:
                continue
            roots = line.crossings(cl[i] + d[i] * delta[i])
            if not roots.size:
                continue
            found[i] = True
            if roots.size == 1:
                single[i] = line.stalled(roots[0])
                near[i] = far[i] = roots[0]
            else:
                multiple[i] = True
                ordered = roots[_crossing_order(roots, alpha0[i])]
                near[i], far[i] = ordered[0], ordered[min(2, roots.size - 1)]
        tags = _stall_tags(tags[index], multiple[index], single[index], lattice.strip_surface)[strips]
        angle = np.where(tags, far, near)
        r, m = residual.copy(), slopes.copy()
        # Read each distinct lift curve once for all of its strips: an array
        # call of a PPoly gives the bits of the scalar calls, with less
        # Python overhead.
        found_strips = np.flatnonzero(found)
        if found_strips.size:
            by_curve: dict[int, list[int]] = {}
            for i in found_strips:
                by_curve.setdefault(id(lines[i].lift), []).append(i)
            for members in by_curve.values():
                idx = np.asarray(members, dtype=np.intp)
                lift = lines[idx[0]].lift
                angles = angle[idx]
                r[idx] = cl[idx] - lift(angles)
                m[idx] = lift(angles, nu=1)
        # Differentiate the moving target. Scale the rows to use the
        # usual Newton matrix with the slopes at the selected crossings.
        mismatch = float(np.max(np.abs(r)))
        r[found] *= 1. - m[found] / a_sec[found] + m[found] / d[found]
        return r, m, tags, mismatch

    zero = np.zeros_like(cl0)
    inviscid = alpha0 + cl0 / a_sec
    stalled = tags_at(inviscid)

    def tagged_starts():
        if previous is not None and previous.details["delta"].size == lattice.n_strips:
            tags = previous.details.get("recovery_stall_tags")
            prior = tags[strips] if tags is not None else tags_at(previous.details["alpha_eff"][strips])
            yield previous.details["delta"][strips], prior
        # Update the collective estimate with the coupled strip lifts.
        common = D.sum(axis=1)
        collective = _trajectory_start(tables, alpha0, a_sec, zero, cl0, common, stalled)
        yield _trajectory_start(tables, alpha0, a_sec, collective, cl0 - D @ collective,
                                common, stalled), stalled
        # Use the same stall margin as the alternate branch search.
        margin = np.radians(STALL_START_MARGIN_DEG)
        seed = zero.copy()
        uniform = zero.copy()
        excess = np.zeros_like(cl0)
        for i in np.flatnonzero(stalled):
            line = lines[i]
            negative = line.lower is not None and inviscid[i] < line.lower
            excess[i] = line.lower - inviscid[i] if negative else inviscid[i] - line.upper
            angle = line.lower - margin if negative else line.upper + margin
            angle = np.clip(angle, line.lift.x[0], line.lift.x[-1])
            seed[i] = angle - alpha0[i] - line.lift(angle) / a_sec[i]
            a = np.clip(incidence, line.lift.x[0], line.lift.x[-1])
            uniform[i] = a - alpha0[i] - line.lift(a) / a_sec[i]
        thresholds = _stall_thresholds(excess)
        # Try the wing incidence inside the inviscid stall boundary.
        if thresholds.size:
            interior = excess >= thresholds[1] if thresholds.size > 1 else np.zeros_like(stalled)
            yield np.where(interior, uniform, 0.), interior
        # Move the stall boundary in both directions. In one family
        # expand the stalled start into the collective estimate. In
        # the other, contract the collective estimate towards zero.
        for high, low in zip(thresholds[::-1], thresholds):
            yield np.where(excess >= high, seed, collective), excess >= high
            yield np.where(excess >= low, collective, 0.), excess >= low
        yield seed, stalled
        yield collective, stalled
        yield collective, np.zeros_like(stalled)
        yield zero, stalled
        yield _trajectory_start(tables, alpha0, a_sec, collective, cl0 - D @ collective, d, stalled), stalled

    histories = []
    rejected = 0
    spikes = 0
    diagnostic = None
    first = len(primary["hist"]) - 1
    angle_scale = full(np.array([np.ptp(t[1]) if t is not None else np.inf for t in tables]) / a_sec)

    def rejection(trial, loads, *, continuation=False):
        nonlocal rejected, spikes, diagnostic
        post, outside = _strip_stall_state(polars, trial["alpha_v"], trial["m"], use_circ)
        if _restart_oscillates(lattice, loads[0].spanwise):
            if not continuation:
                rejected += 1
            if not continuation and diagnostic is None and not outside.any():
                # Keep the first closed solution for inspection. It
                # cannot supply a branch or a continuation state.
                diagnostic = dict(trial, converged=False, recovery_loads=loads,
                                  primary_residual_history=primary["hist"])
            return "saw-tooth circulation"
        post, edge = _restart_boundaries(tables, trial["alpha_v"], post)
        if outside.any() or edge:
            return "a held polar endpoint"
        if _has_strip_spike(full(trial["alpha_v"]), post[index], angle_scale, lattice):
            if not continuation:
                spikes += 1
            return "a strip spike"
        trial["restart_post"] = post
        return None

    def check_neighbour(trial):
        if neighbour is None or not neighbour.converged or neighbour.details["delta"].size != lattice.n_strips:
            return trial
        if neighbour is not previous:
            # The adjacent solution failed a span or range check.
            # Do not cross it to continue an older clean root.
            trial["continuation_iterations"] = 0
            return trial
        other, runs = _continue_llt(newton, neighbour, strips, cl0, D)
        trial["continuation_iterations"] = sum(len(run) - 1 for run in runs)
        if not other["converged"]:
            return trial
        loads = loads_of(other)
        trial["continuation_CL"] = loads[0].totals.CL
        lift_difference = abs(loads[0].totals.CL - trial["recovery_loads"][0].totals.CL)
        # Two different strip distributions can give the same total lift.
        strip_difference = np.max(a_sec * np.abs(other["alpha_v"] - trial["alpha_v"]))
        if not _distinct_restart(max(lift_difference, strip_difference)):
            return trial
        note = "Possible branch change. Newton continuation from the previous angle found a different root. "
        reason = rejection(other, loads, continuation=True)
        if reason:
            trial["continuation_note"] = note + f"The solver rejected it for {reason}."
            return trial
        # Keep the original restart as a separate branch when its lift differs.
        other.update(recovery_loads=loads, recovery_method=trial["recovery_method"], tags=tags_at(other["alpha_v"]),
                     continuation_iterations=trial.pop("continuation_iterations"),
                     continuation_CL=trial.pop("continuation_CL"),
                     continuation_note=note + "The solver selected the continued root.")
        if _distinct_restart(lift_difference):
            original_loads = trial.pop("recovery_loads")
            other["alternative"] = (trial, original_loads)
        histories.extend(runs)
        return other

    starts = _trajectory_starts(tables, alpha0, a_sec, cl0, D)
    for candidates, trajectory in ((starts, None), (tagged_starts(), target)):
        remaining = max_iter
        for seed, tags in candidates:
            # The first residual counts the new start, even if no step succeeds.
            trial = newton(seed, remaining - 1, trajectory, tags)
            histories.append(trial["hist"])
            remaining -= len(trial["hist"])
            loads = loads_of(trial) if trial["converged"] else None
            if loads is not None and not rejection(trial, loads):
                trial["recovery_loads"] = loads
                if trajectory is None:
                    trial["tags"] = tags_at(trial["alpha_v"])
                    trial["recovery_method"] = "trajectory starts"
                else:
                    trial["recovery_method"] = "stall tags"
                trial = check_neighbour(trial)
                trial["hist"] = primary["hist"] + [value for run in histories for value in run]
                primary = trial
                break
            if remaining == 0:
                break
        if primary["converged"]:
            break
    if not primary["converged"] and diagnostic is not None:
        primary = diagnostic
    primary["primary_iterations"] = first
    primary["total_iterations"] = first + sum(map(len, histories))
    primary["recovery_residual_histories"] = histories
    primary["rejected_sawtooth"] = rejected
    primary["rejected_spikes"] = spikes
    return primary


#: Merit values of the last steps that the nonmonotone line search of a vortex-lattice restart compares with
#: (:func:`_restart_lattice`). A code setting.
_NONMONOTONE_MEMORY = 10


def _stall_seeds(sol: dict, polars: Sequence[Any], use_circ: np.ndarray) -> list[np.ndarray]:
    """Return the stalled and the attached start of the corrections [rad] from the state *sol*.

    The stalled start puts every strip past its stall extremum. The attached start moves it towards attachment.
    Both directions reverse at a negative stall. A strip without an interior extremum keeps its correction.
    """
    margin = np.radians(STALL_START_MARGIN_DEG)
    up_shift = np.zeros_like(sol["delta"])
    down_shift = np.zeros_like(sol["delta"])
    for i, p in enumerate(polars):
        a_v = float(sol["alpha_v"][i])
        negative = a_v < 0.0
        a_stall = _alpha_cl_extremum(p, bool(use_circ[i]), negative=negative)
        if a_stall is not None:
            if negative:
                up_shift[i] = -max(0.0, a_v - (a_stall - margin))
                down_shift[i] = -max(0.0, a_stall + margin - a_v)
            else:
                up_shift[i] = max(0.0, a_stall + margin - a_v)
                down_shift[i] = max(0.0, a_v - (a_stall - margin))
    return [sol["delta"] + up_shift, sol["delta"] - down_shift]


def _neighbour_corrections(neighbour: SolverResult | None, strips: np.ndarray, n_strips: int,
                           two_variable: bool) -> np.ndarray | None:
    """Return the corrections [rad] of the independent strips of a converged neighbour condition, or None."""
    if neighbour is None or not neighbour.converged or neighbour.details["delta"].size != n_strips:
        return None
    delta = neighbour.details["delta"][strips]
    return np.r_[delta, neighbour.details["delta2"][strips]] if two_variable else delta.copy()


def _from_lattice_restart(result: SolverResult) -> bool:
    """Return True for a vortex-lattice result whose solve used the restarts (:func:`_restart_lattice`)."""
    return result.solver_type == "viscous_vlm" and bool(result.details.get("recovery_runs"))


def _restart_lattice(primary: dict, newton: Callable, max_iter: int, polars: Sequence[Any], use_circ: np.ndarray,
                     refused: Callable[[dict], bool], near: np.ndarray | None = None) -> dict:
    """Restart a failed vortex-lattice coupling with strips past the stall.

    Past the maximum of a lift curve, two section angles have the same lift.
    The strip equations then have many roots. The Newton iteration can stop
    between them, where the Jacobian is nearly singular and the residual norm
    has a minimum that is not a root. The restarts are, in this order: from the
    corrections of the neighbour condition of a sweep (*near*), then from zero
    correction, each with half and with full Newton steps and the nonmonotone
    line search of L. Grippo, F. Lampariello and S. Lucidi (*A nonmonotone line
    search technique for Newton's method*, SIAM J. Numer. Anal. 23(4), 1986,
    pp. 707-716), which accepts a step below the largest of the last merit
    values; then the stalled and the attached starts of the branch search, as
    in the 3D panel coupling. The neighbour comes first, so a restarted state
    stays near the branch of the sweep. Each restart takes at most *max_iter*
    steps. The first root that the correction limit does not refuse is the
    result.

    Parameters
    ----------
    primary : dict
        State of the failed solve.
    newton : callable
        ``newton(start, restart_budget, step_scale=..., memory=...)`` of the coupling.
    max_iter : int
        Newton steps of one restart.
    polars : sequence
        Polar of each solved strip.
    use_circ : np.ndarray
        True on a strip that reads the circulation lift of its polar.
    refused : callable
        The correction limit of a final state (True refuses it).
    near : np.ndarray or None
        Unknowns [rad] of the neighbour condition (:func:`_neighbour_corrections`).

    Returns
    -------
    dict
        The state of the restart that converged, or *primary*, with the record of the restarts.
    """
    post = _strip_stall_state(polars, primary["alpha_v"], primary["m"], use_circ)[0]
    if not max_iter or not np.any(post):
        return primary
    stalled, attached = _stall_seeds(primary, polars, use_circ)
    zero = np.zeros_like(primary["delta"])
    nonmonotone = {"memory": _NONMONOTONE_MEMORY}
    half = {"step_scale": 0.5, **nonmonotone}
    starts = [("half Newton steps", zero, half), ("full Newton steps", zero, nonmonotone),
              ("the stalled start", stalled, {}), ("the attached start", attached, {})]
    if near is not None:
        starts[:0] = [("half Newton steps from the neighbour condition", near, half),
                      ("full Newton steps from the neighbour condition", near, nonmonotone)]
    histories, steps = [], len(primary["hist"]) - 1
    result = primary
    for method, start, options in starts:
        if np.allclose(start, primary["delta"], atol=1e-9) and not options:
            continue
        trial = newton(start, max_iter, **options)
        histories.append(trial["hist"])
        steps += len(trial["hist"]) - 1
        if trial["converged"] and not refused(trial):
            result = trial
            result["recovery_method"] = method
            break
    result.update(recovery_residual_histories=histories, primary_iterations=len(primary["hist"]) - 1,
                  total_iterations=steps)
    return result


def _chord_position(
    lattice: VortexLattice, panels: np.ndarray, points: np.ndarray, *, at_control: bool = False
) -> np.ndarray:
    """Return x/c [-] at the control station or at the bound-vortex midpoint."""
    s = lattice.panel_strip[panels]
    if at_control:
        le, chord, _ = _control_chords(lattice)
    else:
        le = 0.5 * (lattice.le_left + lattice.le_right)
        chord = lattice.chord
    return np.sum((points - le[s]) * lattice.chord_dir[s], axis=1) / chord[s]


def _past_lift_peak(polars: Sequence[Any], alpha_v: np.ndarray, m: np.ndarray, alpha0: np.ndarray,
                    circulation: np.ndarray | None = None) -> np.ndarray:
    """Return True on each strip whose lift curve does not rise all the way to the angle of the strip.

    The curve runs from the zero-lift angle of the polar to the angle of the
    strip. The slope at the strip alone does not show a stall, because the
    lift of a stalled section rises again (a flat plate: up to 45 deg). The
    interpolation is monotone between two table points, so the points decide.
    A strip that holds an end value is past a stall when the curve up to this
    end is past one.

    Parameters
    ----------
    polars : sequence
        Polar of each solved strip.
    alpha_v : np.ndarray
        Section angle of each strip [rad].
    m : np.ndarray
        Section lift slope of each strip at ``alpha_v`` [1/rad]. It decides
        for a polar without a table.
    alpha0 : np.ndarray
        Zero-lift angle of the wing section of each strip [rad]. The zero
        lift of the polar next to it starts the curve. A table with reverse
        flow has more than one zero.
    circulation : np.ndarray or None
        True on a strip that reads the circulation lift of its polar.

    Returns
    -------
    np.ndarray
        Boolean mask of the strips.
    """
    past = np.asarray(m, dtype=float) <= 0.0
    for j, polar in enumerate(polars):
        table = _polar_lift_table(polar, bool(circulation[j]) if circulation is not None else False)
        if table is None:
            continue
        alpha, cl = table
        # Start at the zero lift of the polar next to the zero-lift angle of the wing section.
        start = alpha[_lift_curve_start(alpha, cl, float(alpha0[j]))]
        low, high = sorted((float(start), float(alpha_v[j])))
        first = max(int(np.searchsorted(alpha, low, side="right")) - 1, 0)
        last = int(np.searchsorted(alpha, high, side="left"))
        past[j] = bool(np.any(np.diff(cl[first:last + 1]) <= 0.0))
    return past


def _count_lift_peaks(stats: dict, past: np.ndarray, cl: np.ndarray) -> None:
    """Count in the polar statistics of a restarted state the strips that are past a lift peak (in place).

    The trust limits of a polar take the first real lift maximum of its table
    as its stall (:func:`ventorum.core.trust.polar_limits`). A table can lose
    lift before this maximum, for example in a small dip, and a restarted root
    can have strips past such a peak. Count these strips also: a restarted state
    is not a smooth continuation of an attached one. ``n_past_stall`` becomes at
    least the number of strips of *past*.

    Parameters
    ----------
    stats : dict
        The result of :func:`ventorum.core.trust.polar_stats` for all strips.
    past : np.ndarray
        The mask of :func:`_past_lift_peak` for all strips.
    cl : np.ndarray
        Section lift coefficient [-] of all strips.
    """
    count = int(np.count_nonzero(past))
    if count > stats["n_past_stall"]:
        stats["n_past_stall"] = count
        if not math.isfinite(stats["cl_max_at_peak"]):
            # No strip has a stall limit at the peak ratio: the peak lift is that of the counted strips.
            stats["peak_cl"] = float(cl[past][np.argmax(np.abs(cl[past]))])


def _refuse_large_correction(sol: dict, delta: np.ndarray, past_stall: np.ndarray, outside: np.ndarray,
                             width: np.ndarray, surfaces: Sequence[slice]) -> bool:
    """Report a state with a correction of 90 deg or more as not converged.

    The Newton solve can close the strip equations with a turn that has no
    physical meaning. The rule reads the final state only: the iteration and
    the loads do not change.

    Exception: an attached wing with a polar table that is too short. The tip
    strips then hold the end value of the table, and only a large correction
    gives that lift where the lift of the wing goes to zero. The rule keeps
    such a state when no strip is past a stall, every strip above the limit
    holds an end value, and each surface with a strip above the limit reads
    inside its table on at least ``_SHORT_TABLE_INSIDE`` of its span. A strip
    counts with its width, because a mesh can have many narrow strips at the
    tips. A surface inside its table does not count for another surface. The
    trust score rates a kept state UNRELIABLE: its induced drag and its total
    drag are not usable.

    Parameters
    ----------
    sol : dict
        The final state of a solve (changed in place). A refused state gets
        ``converged`` False and ``large_correction``: the largest absolute
        correction [rad], the number of refused strips, the number of all
        strips and True when the strip equations were closed. A kept state
        of the exception gets ``short_table`` with the first three values.
    delta : np.ndarray
        The corrections [rad] of all strips of the lattice. In the
        two-variable mode, the largest turn on the chord of each strip.
    past_stall : np.ndarray
        The mask of :func:`_past_lift_peak` for all strips.
    outside : np.ndarray
        The outside-table mask of :func:`_strip_stall_state` for all strips.
    width : np.ndarray
        The width [m] of all strips.
    surfaces : sequence of slice
        The strips of each surface.

    Returns
    -------
    bool
        True when the rule refuses the state.
    """
    size = np.abs(delta)
    over = size >= _CORRECTION_LIMIT
    if not np.any(over):
        return False
    found = {"largest": float(np.max(size[over])), "strips": int(np.count_nonzero(over)), "of": len(size)}
    # The margin keeps a span share of exactly one half when the sums have round-off.
    described = all(np.average(~outside[s], weights=width[s]) >= _SHORT_TABLE_INSIDE - 1e-12
                    for s in surfaces if np.any(over[s]))
    if sol["converged"] and not np.any(past_stall) and np.all(outside[over]) and described:
        sol["short_table"] = found
        return False
    sol["large_correction"] = {**found, "closed": bool(sol["converged"])}
    sol["converged"] = False
    return True


def _held_lift_change(state: dict, polars: Sequence[Any], lift_area: np.ndarray,
                      circulation: np.ndarray | None = None,
                      loads_change: Callable[[np.ndarray], float] | None = None) -> tuple[float, bool]:
    """Estimate the change of the lift when each polar table contains the angles of its strips.

    A strip outside its table holds the end lift of the table. The estimate
    continues the lift curve of each held strip with the slope of the last
    table interval and makes one Newton step of the strip equations from the
    final state. The step uses the matrix of the state, so it includes the
    effect on the other strips. The change of the lift is ``dc`` times the step,
    or *loads_change* of the step. When the zero-lift angle of the section is
    past the same end, the curve is not flatter than the line to this angle.
    A table that starts past a stall falls from its first point, and it then
    has the slope of this line. A strip past the falling end of its table
    does not count.

    Parameters
    ----------
    state : dict
        A final state of a coupling, with the section angle ``alpha_v`` [rad]
        and the zero-lift angle ``section_zero`` [rad] of each strip, the
        Jacobian ``jac``, the derivatives ``dc`` of the strip lift and the
        slope ``local_slope`` [1/rad] of the 2D curve that gives the section
        angle. In the two-variable mode, ``mode2_shift`` [-] is the change of
        this angle with the second angle, and the rows and columns of the
        second mode follow those of the first one.
    polars : sequence
        Polar of each solved strip.
    lift_area : np.ndarray
        Area [m^2] of each solved strip that gives lift.
    circulation : np.ndarray or None
        True on a strip that reads the circulation lift of its polar.
    loads_change : callable or None
        Function of the Newton step that returns the change of the lift of the
        loads of the solver, as a change of the sum of area times strip lift
        coefficient [m^2]. The vortex lattice and the lifting line need it in
        ground effect. Their lift is the Kutta-Joukowski force with the local
        velocity (Katz and Plotkin 2001), and the images of the bound vortices
        lower the speed along the chord when the circulation rises. For one
        vortex at the height h [m] the force rises by 1 - Cl c / (4 pi h) of its
        free-air rise. None: the change is the step times ``dc``.

    Returns
    -------
    change : float
        Change of the sum of area times strip lift coefficient [m^2]. It is
        zero when no strip is held, and NaN when the step has no solution.
    known : bool
        False when the change does not give the right lift: the step has no
        solution, the lift falls at the end of a table that a strip holds, or
        a strip past the end that is away from its zero-lift angle is stalled
        (``_STALLED_ANGLE``).
    """
    matrix, rhs = state["jac"].copy(), np.zeros(len(state["jac"]))
    known = True
    n = len(polars)
    for j, (polar, angle) in enumerate(zip(polars, state["alpha_v"])):
        table = _polar_lift_table(polar, bool(circulation[j]) if circulation is not None else False)
        if table is None or table[0][0] <= angle <= table[0][-1]:
            continue
        # The first or the last interval of the table, with its outer end first.
        near, far = (0, 1) if angle < table[0][0] else (-1, -2)
        end, lift, zero = table[0][near], table[1][near], state["section_zero"][j]
        slope = (table[1][far] - lift) / (table[0][far] - end)
        known = known and bool(slope > 0.0)
        if (angle - end) * (zero - end) > 0.0:
            slope = max(slope, lift / (end - zero))
        elif abs(angle - zero) > _STALLED_ANGLE:
            known = False
        if slope > 0.0:
            # The derivative of the section angle. The angle of a strip past the end of its 2D curve does not follow its lift.
            turn = np.zeros(len(rhs))
            if state["local_slope"][j] != 0.0:
                turn += state["dc"][j] / state["local_slope"][j]
            turn[j] += 1.0
            if "mode2_shift" in state:
                # The moment curve continues with its own end slope.
                turn[n + j] += state["mode2_shift"][j]
                cm = polar.tables()[3]
                moment_slope = (cm[far] - cm[near]) / (table[0][far] - end)
                matrix[n + j] -= moment_slope * turn
                rhs[n + j] = moment_slope * (angle - end)
            matrix[j] -= slope * turn
            rhs[j] = slope * (angle - end)
    if not np.any(rhs):
        return 0.0, known
    try:
        step = np.linalg.solve(matrix, rhs)
    except np.linalg.LinAlgError:
        return math.nan, False
    if loads_change is not None and np.all(np.isfinite(step)):
        change = float(loads_change(step))
    else:
        change = float(lift_area @ (state["dc"][:n] @ step))
    return change, known and math.isfinite(change)


def _wrong_held_lift(state: dict, polars: Sequence[Any], lift_area: np.ndarray, delta: np.ndarray, CL: float,
                     per_area: float, full: Callable[[np.ndarray], np.ndarray],
                     circulation: np.ndarray | None = None,
                     loads_change: Callable[[np.ndarray], float] | None = None) -> dict | None:
    """Return the entry ``short_table`` of a converged state with a wrong lift, or None.

    The lift is wrong when strips hold an end value of their polar table and
    :func:`_held_lift_change` is above ``_HELD_LIFT_LIMIT`` of the lift and
    above ``_HELD_LIFT_FLOOR``.

    Parameters
    ----------
    state, polars, lift_area, circulation, loads_change
        See :func:`_held_lift_change`. The rule also reads the strip lift
        ``cl`` [-] and the slope ``m`` [1/rad] of the polar on each strip.
    delta : np.ndarray
        Correction [rad] of each solved strip.
    CL : float
        Lift coefficient of the result [-].
    per_area : float
        Lift coefficient per area times strip lift coefficient [1/m^2].
    full : callable
        Function that expands values of the solved strips to all strips.

    Returns
    -------
    dict or None
        ``largest`` (the largest absolute correction of a held strip [rad]),
        ``strips`` and ``of`` (the numbers of held strips and of all strips)
        and ``CL``: the lift coefficient and its estimate [-]. It is None when
        the change is not known or a strip is past a peak of its lift curve
        (:func:`_past_lift_peak`). The linear step then shows that the lift can
        be wrong, but its value has no meaning.
    """
    held = _strip_stall_state(polars, state["alpha_v"], state["m"], circulation)[1]
    if not np.any(held):
        return None
    change, known = _held_lift_change(state, polars, lift_area, circulation, loads_change)
    after = CL + per_area * change
    # A change that is not a number is not below the limit.
    if abs(after - CL) <= max(_HELD_LIFT_LIMIT * abs(after), _HELD_LIFT_FLOOR):
        return None
    if polar_stats(_limits_at(polars, _largest_lift_point), state["cl"], state["alpha_v"])["n_past_stall"]:
        # Past the largest lift of its table, a strip is deep in the stall. The estimate has no meaning, and the stall
        # rule of the trust score gives UNRELIABLE. A strip between the first real lift peak (the stall of that rule) and
        # the largest lift keeps the entry: _past_lift_peak then gives no estimate.
        return None
    known = known and not np.any(_past_lift_peak(polars, state["alpha_v"], state["m"], state["section_zero"], circulation))
    held = np.asarray(full(held), dtype=bool)
    return {"largest": float(np.max(np.abs(full(delta)[held]))), "strips": int(np.count_nonzero(held)), "of": len(held),
            "CL": (CL, after) if known else None}


def _short_table_note(found: dict) -> str:
    """Return the note of a state with a polar table that is too short (*found* is its ``short_table``).

    The state is one that :func:`_refuse_large_correction` keeps, or one of
    :func:`_wrong_held_lift`.
    """
    if "CL" in found:
        estimate = ("A strip is past a stall, or the lift falls from the table end that it holds, so the lift with a longer "
                    "table is not known. ")
        if found["CL"] is not None:
            estimate = ("An estimate that continues the lift curve past the end of the table changes CL from "
                        f"{found['CL'][0]:.3f} to {found['CL'][1]:.3f}. It does not see a stall past the end of the table. ")
        return (f"{found['strips']} of {found['of']} strips hold the end value of a polar table that does not contain "
                f"their angle (largest correction {np.degrees(found['largest']):.1f} deg). {estimate}"
                "The lift, the drag, the side force and the moments of this result are not usable. Extend the polar table, "
                "so that it contains the angles of all strips. The lift goes to zero at a tip, so the table of a wing must "
                "contain the zero-lift angle.")
    return (f"{found['strips']} of {found['of']} strips hold the end value of a polar table that does not contain their "
            f"angle and need a correction of 90 deg or more (largest {np.degrees(found['largest']):.1f} deg). Their local "
            "loads are not physical. The induced drag and the total drag of this result are not usable, and its lift is "
            "approximate. Extend the polar table past the zero-lift angle, so that it contains the angles of all strips.")


def _decambering_turn(delta: np.ndarray) -> np.ndarray:
    """Return the largest absolute turn [rad] on each strip.

    A linear change of slope reaches its extremes at the chord ends.
    """
    first, second = np.split(delta, 2)
    return np.abs(first) + 0.5 * np.abs(second)


def _two_mode_response(
    lattice: VortexLattice,
    panels: np.ndarray,
    strips: np.ndarray,
    gamma0: np.ndarray,
    G: np.ndarray,
    scale: np.ndarray,
    cl0: np.ndarray,
    D: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the strip Cl and Cm intercepts [-] and negative derivatives [1/rad].

    Mukherjee and Gopalarathnam (2006) match lift and quarter-chord
    moment. Integrate each bound vortex with its moment arm.
    The columns of G give the change in circulation [m^2/s] per
    radian. The scale is twice the inverse of speed times chord [s/m^2].
    """
    midpoint = 0.5 * (lattice.a[panels] + lattice.b[panels])
    arm = _chord_position(lattice, panels, midpoint) - 0.25
    cm0 = np.empty_like(cl0)
    dm = np.empty_like(D)
    panel_strip = lattice.panel_strip[panels]
    for i, s in enumerate(strips):
        mask = panel_strip == s
        weight = scale[i] * arm[mask]
        cm0[i] = -weight @ gamma0[mask]
        dm[i] = weight @ G[mask]
    return np.r_[cl0, cm0], np.vstack((D, dm))


def _section_moment_response(
    base: np.ndarray, D: np.ndarray, section: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the intercepts [-] and negative derivatives [1/rad] for section matching.

    Adapt the moment correction of Stadlberger (2016, Sec. 3.5.2)
    to the lift-equivalent incidence. The finite-wing moment
    minus the expected 2D moment adds to the polar target. Cancel the
    wing moment on both sides before the Newton solve. The expected
    moment is affine in strip lift and the second angle [rad].
    """
    zero, slope, turn = section.T
    n = len(section)
    cm = zero + slope * base[:n]
    dm = slope[:, None] * D[:n]
    i = np.arange(n)
    dm[i, n + i] -= turn
    return np.r_[base[:n], cm], np.vstack((D[:n], dm))


class _MomentLookup:
    """Read each distinct moment polar once per iteration."""

    def __init__(self, polars: Sequence[Any], strips: np.ndarray) -> None:
        self.constant = np.zeros(len(polars))
        groups = {}
        for i, p in enumerate(polars):
            if isinstance(p, LinearAirfoil):
                self.constant[i] = p.Cm0
            else:
                if p.Cm_data is None:
                    raise ValueError(f"Two-variable decambering needs Cm data on strip {strips[i]}.")
                groups.setdefault(id(p), []).append(i)
        self.groups = [(polars[idx[0]], np.asarray(idx)) for idx in groups.values()]

    def __call__(self, alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return polar Cm [-] and its slope [1/rad] at the section angles [rad]."""
        cm = self.constant.copy()
        slope = np.zeros_like(cm)
        for polar, idx in self.groups:
            angles = alpha[idx]
            cm[idx] = polar.Cm(angles)
            knots = polar.tables()[0]
            inside = (angles >= knots[0]) & (angles <= knots[-1])
            slope[idx[inside]] = polar._pchip()["Cm"](angles[inside], nu=1)
        return cm, slope


def _solve_condition(
    solver: Any,
    model: str,
    aircraft: Aircraft,
    condition: FlightCondition,
    settings: SolverSettings,
    resolver: _StripPolars,
    fact: _Factorization,
    ref_point: np.ndarray,
    main_surface: int,
    delta0: np.ndarray | None,
    max_iter: int,
    tol: float,
    relaxation: float,
    warned: set[str] | None = None,
    two_variable: bool = False,
    n_cases: int = 1,
    in_ground: bool = False,
    previous: SolverResult | None = None,
    neighbour: SolverResult | None = None,
    fixed_lift: bool = False,
    state: dict | None = None,
    cpu_reason: str | None = None,
    lattice_restarts: bool = True,
) -> SolverResult:
    """Solve one condition with the alpha-correction coupling.

    When *state* is a dict, the function fills it with the converged coupling
    state (see :func:`_fill_state`) after the solve. The solve path is the
    same, so the result is bit-identical. *cpu_reason* sends the condition to
    the CPU (see :func:`_solve_with_memory_fallback`).
    """
    t0 = time.perf_counter()
    S_ref, b_ref, c_ref = aircraft.S_ref, aircraft.b_ref, aircraft.c_ref
    V_inf = float(condition.V_inf)
    lattice = solver.build(aircraft, settings, condition, None, ref_point)
    ground, h_min, notes, wd = solver._case_setup(lattice, condition, settings, c_ref, None, ref_point)
    if condition.mach is not None and condition.mach > 0:
        notes = [*notes, _SECTION_COMPRESSIBILITY_NOTE]
    use_sym = getattr(settings, "use_symmetry", True)
    if use_sym and resolver.mirror_differs(lattice):
        # Different polars on the two halves: the symmetric half system would
        # use the right polars on both halves, so solve the full system.
        use_sym = False

    with solve_threads(lattice.n_panels):
        response, dispatch = _device_response(
            lattice, solver, model, condition, ground, wd, ref_point, use_sym, two_variable, n_cases, in_ground,
            cpu_reason,
        )
        if response is not None:
            umap = response.umap
            assembly_lattice = lattice
        elif model == "vlm":
            # Keep the fixed points. The viscous residual supplies its own
            # incidence correction, so it needs the raw influence matrix.
            raw = dataclasses.replace(lattice, fixed_control_points=False) if lattice.fixed_control_points else lattice
            A, rhs0, umap = assemble_vlm(raw, condition, ground, use_sym, wd, ref_point)
            assembly_lattice = raw
        else:
            # The corrected normal matrix acts on the circulation. Keep
            # the streamwise section reference and the physical force
            # points below, also for a swept line (Cayon et al. 2023).
            A, rhs0, umap, _ = _assemble_llt_linear(lattice, condition, ground, use_sym, wd, ref_point)
            assembly_lattice = lattice
        if response is None:
            lu, factorized = fact.get(A)
        strips = np.flatnonzero(lattice.strip_is_right) if umap.symmetric else np.arange(lattice.n_strips)
        # The correction turns the onset in the section plane of each strip.
        direction = freestream_direction(condition.alpha, condition.beta)
        speed = None
        if has_rates(condition):
            # Body rates: the onset of strip s is the local onset U_qc (free
            # stream and rotation, no induced velocity) at its quarter-chord
            # point, the onset of the reported strip Cl = 2 Gamma / (|U_qc| c)
            # (compute_loads). The residual, the correction response, the
            # Reynolds number of the polar and the output use its speed.
            onset = V_inf * direction[None, :] + rotation_velocity(condition, lattice.qc_mid[strips], ref_point)
            speed = np.linalg.norm(onset, axis=1)
            direction = onset / speed[:, None]
        u_strip = _strip_onset_derivative(lattice, model, direction, strips)
        B = _rhs_derivative(lattice, model, umap, V_inf if speed is None else speed, u_strip, strips)
        if two_variable:
            # Invert the section law for the same mode that turns the 3D onset.
            panels = umap.unknown_panels
            pc = _clean_section_points(lattice)[2]
            shape = _chord_position(lattice, panels, pc[panels], at_control=True) - 0.5
            B = np.hstack((B, shape[:, None] * B))
        if response is None:
            G = scipy.linalg.lu_solve(lu, B)
            gamma0 = scipy.linalg.lu_solve(lu, rhs0)
        else:
            gamma0, G, factorized = response.solve(B, fact)

    n_ind = len(strips)
    unk_strip = lattice.panel_strip[umap.unknown_panels]
    scale = 2.0 / ((V_inf if speed is None else speed) * np.maximum(lattice.chord[strips], 1e-12))
    if model == "llt":
        # The lift coefficient of the section relation is on the onset speed
        # in the section plane, not on that of the whole onset.
        scale = scale / section_speed_ratio(direction, lattice.chord_dir[strips], lattice.dl[strips], np)
    cl0 = _strip_sums(gamma0, unk_strip, strips) * scale
    # cl_inv(delta) = cl0 - D delta: a correction lowers the lift of the strips.
    D = -_strip_sums(G, unk_strip, strips) * scale[:, None]
    base = cl0
    if two_variable:
        base, D = _two_mode_response(lattice, umap.unknown_panels, strips, gamma0, G, scale, cl0, D)

    polars, uses_height, h_over_c = resolver.resolve(
        lattice, strips, condition, ground, speed=speed, require_cm=two_variable, preserve_missing_cm=fixed_lift,
    )
    # Circulation with circulation: a polar with circulation lift is read
    # with it, in free air and in ground effect (see the module notes).
    use_circ = _uses_circulation_lift(polars)
    if np.any(np.isfinite(resolver.last_image_height) & ~use_circ) and _GROUND_LIFT_NOTE not in notes:
        notes.append(_GROUND_LIFT_NOTE)
    fallback = resolver.fallback_note(lattice, strips)
    if fallback is not None:
        notes = [*notes, fallback]
    notes = [*notes, *(note for note in (resolver.steep_note(), resolver.height_note()) if note is not None)]
    # A note in the result, without a Python warning: an ideal polar can hold its zeros on purpose.
    zero_note = resolver.zero_moment_note(lattice, strips)
    if ground is not None and model in ("vlm", "llt"):
        h_vals = h_over_c[np.isfinite(h_over_c)]
        if h_vals.size > 0 and float(np.min(h_vals)) < 0.30:
            for s in strips:
                flap_deg, hinge = _strip_control(lattice, aircraft, int(s))
                if flap_deg != 0.0 and hinge is not None:
                    cand = resolver._candidate(lattice, int(s))
                    if _strip_thickness_ratio(aircraft, lattice, int(s), cand) > 0.04:
                        if _THICK_GROUND_FLAP_NOTE not in notes:
                            notes.append(_THICK_GROUND_FLAP_NOTE)
                        break
    polar_lines = _polar_ground_lines(lattice, model, direction, strips, resolver.last_polar_height)
    if model == "vlm":
        flap_cm = np.empty(n_ind) if two_variable else None
        mode2_shift = np.empty(n_ind) if two_variable else None
        section_moment = np.empty((n_ind, 3)) if two_variable else None
        a_sec, alpha0, alpha0_clean = _vlm_section_lines(
            lattice, strips, ground, uses_height, flap_cm, mode2_shift, section_moment, polar_lines,
        )
        if two_variable:
            # Keep the actual 3D response for reporting on every branch.
            wing_cm, wing_dm = base[n_ind:], D[n_ind:]
            base, D = _section_moment_response(base, D, section_moment)
        if lattice.n_chord == 1:
            # Section mode already includes the Glauert shift in its normal.
            alpha0_ta = alpha0.copy()
        else:
            alpha0_ta, flap_turn = _thin_airfoil_zero_lift(
                lattice, aircraft, strips, a_sec, alpha0, alpha0_clean, ground, uses_height, polar_lines,
                resolver.last_flap_factor)
    else:
        a_sec = _llt_section_slopes(lattice, strips, ground, uses_height, polar_lines)
        alpha0 = lattice.alpha_L0[strips].astype(float)
        # The strip airfoil of the lifting line already has the Glauert flap shift.
        alpha0_ta = alpha0.copy()
    # The ground moment that the section polars hold and the lattice makes again: the coupling counts it once.
    ground_moment = moment_data = None
    if model == "vlm" and lattice.n_chord > 1 and not two_variable and not fixed_lift:
        # The polar as given: a flap added by the coupling gives a table without Cm data a moment of its own.
        moment_data = np.array([getattr(resolver._candidate(lattice, int(s)), "Cm_data", True) is not None
                                for s in strips])
        clean_shift = _clean_read_shift(lattice, aircraft, strips, resolver.last_flap_factor, flap_turn)
        ground_moment = _ground_section_moment(lattice, strips, ground, uses_height, polar_lines, moment_data,
                                               clean_shift)
    # Lift of the lattice section minus the lift of its thin-airfoil model.
    # The polar departs from thin-airfoil theory by cl_visc - cl_TA, and
    # this departure is added to the lift of the lattice section. The
    # offset is zero on a strip without a deflected control.
    cl_offset = a_sec * (alpha0 - alpha0_ta)

    # The tabulated strip polars are read together (one vectorised PCHIP
    # evaluation for each group of polars with the same angles); the values
    # are those of the per-strip reads. The other strips read their polar.
    lookup = _LiftLookup(polars, use_circ)
    unhandled = np.flatnonzero(~lookup.handled)
    if two_variable:
        moment = _MomentLookup(polars, strips)
        cm_offset = np.zeros(n_ind)
        for i, s in enumerate(strips):
            flap_deg, hinge = _strip_control(lattice, aircraft, int(s))
            if flap_deg != 0.0 and hinge is not None:
                cm_offset[i] = flap_cm[i] - flap_moment_derivative(hinge) * flap_turn[i]
        # Both polar slopes multiply the same derivative of the lookup angle.
        d_alpha = np.eye(n_ind, 2 * n_ind) - D[:n_ind] / a_sec[:, None]
        d_alpha[:, n_ind:] += np.diag(mode2_shift)

    def evaluate(delta: np.ndarray, lift_shift=None):
        values = base - D @ delta
        if lift_shift is not None:
            values += lift_shift
        cl_inv = values[:n_ind]
        alpha_v = alpha0 + cl_inv / a_sec + delta[:n_ind]
        if two_variable:
            alpha_v += mode2_shift * delta[n_ind:]
        cl_v, m = lookup(alpha_v)
        for i in unhandled:
            p, a = polars[i], alpha_v[i]
            cl_v[i] = float(p.Cl_circulation(a)) if use_circ[i] else float(section_cl(p, a))
            m[i] = float(p.Cl_circulation_slope(a)) if use_circ[i] else float(section_cl_slope(p, a))
        residual = cl_inv - (cl_v - cl_offset)
        if two_variable:
            cm_v, cm_slope = moment(alpha_v)
            residual = np.r_[residual, values[n_ind:] - (cm_v + cm_offset)]
            return residual, cm_slope, alpha_v, m
        return residual, None, alpha_v, m

    def jacobian(m: np.ndarray, cm_slope: np.ndarray | None) -> np.ndarray:
        """Return the derivative of the residual at the polar slopes [1/rad] of the strips."""
        if two_variable:
            return -D - np.vstack((m[:, None] * d_alpha, cm_slope[:, None] * d_alpha))
        return -(1.0 - (m / a_sec))[:, None] * D - np.diag(m)

    def newton(start: np.ndarray, restart_budget: int | None = None, trajectory=None, tags=None, *, lift_shift=None,
               step_scale: float = 1.0, memory: int = 1):
        # A turn beyond the principal range cannot represent a signed
        # rotation. In that case keep this solve in the forward half-plane.
        # Scale the two modes together and test the original residuals.
        def bounded(proposal, forward_only):
            if not two_variable:
                return proposal, False
            turn = _decambering_turn(proposal)
            if not forward_only and np.all(turn <= np.pi):
                return proposal, False
            scale = np.maximum(1.0, turn / (0.5 * np.pi))
            return proposal / np.tile(scale, 2), True

        delta, forward_only = bounded(start.copy(), False)
        r, cm_slope, alpha_v, m = evaluate(delta, lift_shift)
        hist = [float(np.max(np.abs(r)))]
        conv = hist[-1] < tol
        it = 0
        limit = max_iter if restart_budget is None else restart_budget
        merits = [0.5 * float(r @ r)]  # The nonmonotone line search of a restart reads the last ones.
        while not conv and it < limit:
            it += 1
            f0 = 0.5 * float(r @ r)
            if trajectory is not None:
                r, m, tags, _ = trajectory(delta, tags, r, m)
            J = jacobian(m, cm_slope)
            accepted = False
            try:
                step = relaxation * np.linalg.solve(J, -r)
            except np.linalg.LinAlgError:
                step = None
            if step is not None and np.all(np.isfinite(step)):
                if step_scale != 1.0:
                    step = step_scale * step
                lam = 1.0
                while lam >= 1.0 / 1024.0:
                    trial_delta, limited = bounded(delta + lam * step, forward_only)
                    trial = evaluate(trial_delta, lift_shift)
                    bound = (1.0 - 1e-4 * lam) * f0 if memory == 1 else max(merits[-memory:]) - 1e-4 * lam * f0
                    if 0.5 * float(trial[0] @ trial[0]) <= bound:
                        delta, forward_only = trial_delta, limited
                        r, cm_slope, alpha_v, m = trial
                        accepted = True
                        break
                    lam *= 0.5
            if not accepted and restart_budget is None:
                # Damped fixed-point step on the inviscid response.
                # At a restart, a failed line search tries the next
                # stall boundary instead of repeating the fixed point.
                try:
                    target = delta + np.linalg.solve(D, r)
                except np.linalg.LinAlgError:
                    # D is singular: a fixed step of 0.1 rad per unit Cl
                    # residual. A code setting, not from a source. It is
                    # below 1 / (2 pi), the inverse of the thin-airfoil
                    # section slope, and the damping loop below cuts it more.
                    target = delta + 0.1 * r
                for omega in (0.5, 0.25, 0.1, 0.05, 0.02):
                    trial_delta, limited = bounded(delta + omega * relaxation * (target - delta), forward_only)
                    trial = evaluate(trial_delta, lift_shift)
                    if 0.5 * float(trial[0] @ trial[0]) < f0:
                        delta, forward_only = trial_delta, limited
                        r, cm_slope, alpha_v, m = trial
                        accepted = True
                        break
            if not accepted:
                break
            merits.append(0.5 * float(r @ r))
            hist.append(float(np.max(np.abs(r))))
            conv = hist[-1] < tol
        if trajectory is not None and conv:
            _, _, tags, mismatch = trajectory(delta, tags, r, m)
            conv = mismatch < tol
        sol = {"delta": delta, "alpha_v": alpha_v, "m": m, "hist": hist, "converged": bool(conv)}
        if trajectory is not None:
            sol["tags"] = tags
        if two_variable:
            sol["delta2"] = delta[n_ind:]
            sol["cm"] = wing_cm - wing_dm @ delta
            sol["cm_expected"] = base[n_ind:] - D[n_ind:] @ delta
            sol["cm_target"] = sol["cm_expected"] - r[n_ind:]
            # The limit of the trial turns scales a strip to 90 deg with round-off. Such a strip counts as 90 deg.
            turn = _decambering_turn(delta)
            turn[np.abs(turn - 0.5 * np.pi) <= 4 * np.finfo(float).eps] = 0.5 * np.pi
            sol["turn"] = turn
            sol["large_turn"] = np.any(turn >= 0.5 * np.pi)
            sol["forward_only"] = forward_only
        return sol

    start = np.zeros(D.shape[1])
    if delta0 is not None and np.asarray(delta0).shape == start.shape:
        start = np.asarray(delta0, dtype=float).copy()
    primary = newton(start)
    if resolver.extend(polars, primary["alpha_v"], circulation=True):
        lookup = _LiftLookup(polars, use_circ)
        unhandled = np.flatnonzero(~lookup.handled)
        if two_variable:
            moment = _MomentLookup(polars, strips)
        primary = newton(start)
    extended = list(resolver.last_extended)

    # The airfoils change. Keep the section rule and the flap geometry.
    # The leg-force rules of a lattice with chordwise
    # controls come from the lattice before the flap turn and cannot be
    # found again from its points.
    keep = ("flap_hinges", "flap_field", "flap_points_clean", "leg_force_rules", "llt_section_point", "leg_split")
    loads_lattice = dataclasses.replace(
        lattice, airfoils=list(lattice.airfoils),
        geom_cache={k: lattice.geom_cache[k] for k in keep if k in lattice.geom_cache}, kernel_cache=None,
    )
    # The load geometry does not change with the airfoils: share it with
    # the load lattices of the other conditions and calls.
    shared_geometry = _shared_loads_geometry(lattice)
    loads_lattice.geom_cache.update(shared_geometry)
    if two_variable or fixed_lift:
        # Omit the polar couple from the load integration. Two modes
        # carry it on the vortices. Fixed lift adds it after the solve.
        loads_lattice.geometric_camber = np.ones(lattice.n_strips, dtype=bool)
    for i, s in enumerate(strips):
        polar = polars[i]
        if not two_variable and not fixed_lift and model == "vlm" and lattice.n_chord > 1:
            flap_deg, hinge = _strip_control(lattice, aircraft, int(s))
            if flap_deg != 0.0 and hinge is not None:
                # Glauert (1927): add only the polar moment departure from
                # the thin-airfoil flap moment already in the lattice forces.
                cm_flap = flap_moment_derivative(hinge) * flap_turn[i]
                if isinstance(polar, TabulatedAirfoil):
                    cm = 0.0 if polar.Cm_data is None else np.asarray(polar.Cm_data)
                    polar = dataclasses.replace(polar, Cm_data=cm - cm_flap)
                elif isinstance(polar, LinearAirfoil):
                    polar = dataclasses.replace(polar, Cm0=polar.Cm0 - cm_flap)
        loads_lattice.airfoils[s] = polar
    left = np.flatnonzero(~lattice.strip_is_right) if umap.symmetric else np.empty(0, dtype=int)
    for s in left:
        loads_lattice.airfoils[s] = loads_lattice.airfoils[lattice.strip_mirror[s]]
    # Keep the geometry flags in the reported lattice. The mask above
    # applies only while the load kernel integrates the forces.
    reported_lattice = (dataclasses.replace(loads_lattice, geometric_camber=lattice.geometric_camber)
                        if fixed_lift else loads_lattice)

    def full(values: np.ndarray, dtype=float) -> np.ndarray:
        out = np.empty(lattice.n_strips, dtype=dtype)
        out[strips] = values
        if umap.symmetric:
            out[left] = out[lattice.strip_mirror[left]]
        return out

    def loads_of(sol: dict):
        if response is not None:
            out = response.loads(loads_lattice, sol["delta"], full(sol["alpha_v"]), S_ref, b_ref, c_ref)
        else:
            gamma_unk = gamma0 + G @ sol["delta"]
            out = compute_loads(
                loads_lattice, gamma_unk[umap.panel_column], condition, S_ref, b_ref, c_ref,
                ground=ground, ref_point=ref_point, alpha_eff_strip=full(sol["alpha_v"]), wake_dir=wd,
            ), gamma_unk
        _keep_loads_geometry(loads_lattice, shared_geometry)
        return out

    def refused(sol: dict) -> bool:
        # The correction limit applies to a final state only.
        size = sol["turn"] if two_variable else sol["delta"]
        if not np.any(np.abs(size) >= _CORRECTION_LIMIT):
            return False
        _, outside = _strip_stall_state(polars, sol["alpha_v"], sol["m"], use_circ)
        past = _past_lift_peak(polars, sol["alpha_v"], sol["m"], alpha0, use_circ)
        return _refuse_large_correction(sol, full(size), full(past, dtype=bool), full(outside, dtype=bool),
                                        lattice.width, [s.strips for s in lattice.surfaces])

    def wrong_held_lift(sol: dict, CL: float) -> dict | None:
        """Return the entry ``short_table`` of a converged state with a wrong lift (see :func:`_wrong_held_lift`)."""
        alpha_v, m = sol["alpha_v"], sol["m"]
        state = {
            "alpha_v": alpha_v, "m": m, "cl": cl0 - D[:n_ind] @ sol["delta"], "section_zero": alpha0_ta, "dc": -D[:n_ind],
            "local_slope": a_sec, "jac": jacobian(m, moment(alpha_v)[1] if two_variable else None),
            **({"mode2_shift": mode2_shift} if two_variable else {}),
        }
        # The strip lift is on the onset speed of its section relation.
        speed_ratio = 2.0 / (scale * np.maximum(lattice.chord[strips], 1e-12) * V_inf)
        lift_area = lattice.width[strips] * lattice.chord[strips] * speed_ratio**2 * _strip_span_axes(lattice, strips)[:, 1]
        per_area = (2.0 if umap.symmetric else 1.0) / S_ref

        def loads_change(step: np.ndarray) -> float:
            # The lift of the result is the force on the vortices with the local velocity. Near the ground, the
            # images change the speed along the chord with the circulation, so the change of the circulation lift
            # is not the change of this force. Compute the loads at the new circulation (see _held_lift_change).
            # The loads keep the section angles of the state: the lift needs no section data at new angles, and a
            # read there could give a gap warning of a polar that no strip of the result reads.
            trial = loads_of({"delta": sol["delta"] + step, "alpha_v": sol["alpha_v"]})
            return (trial[0].totals.CL - CL) / per_area

        return _wrong_held_lift(state, polars, lift_area, sol["turn"] if two_variable else sol["delta"], CL,
                                per_area, full, use_circ, None if ground is None else loads_change)

    if model == "llt" and not primary["converged"]:
        primary = _recover_llt(primary, newton, max_iter, polars, use_circ, cl0, D, alpha0, a_sec,
                               previous, neighbour, strips, lattice, loads_of, full, condition.alpha)
    elif model == "vlm" and lattice_restarts and not primary["converged"]:
        near = _neighbour_corrections(neighbour, strips, lattice.n_strips, two_variable)
        primary = _restart_lattice(primary, newton, max_iter, polars, use_circ, refused, near)
    refused(primary)
    gap_note = resolver.gap_note(primary["alpha_v"])
    primary_loads = primary.pop("recovery_loads", None) or loads_of(primary)
    branches: list[tuple[dict, Any]] = []
    if "alternative" in primary:
        alternative = primary.pop("alternative")
        if primary["converged"] and not refused(alternative[0]):
            branches.append(alternative)
    post_stall, _ = _strip_stall_state(polars, primary["alpha_v"], primary["m"], use_circ)
    post_stall = primary.get("restart_post", post_stall)
    if primary["converged"] and np.any(post_stall):
        for seed in _stall_seeds(primary, polars, use_circ):
            if np.allclose(seed, primary["delta"], atol=1e-9):
                continue
            other = newton(seed)
            if not other["converged"] or refused(other):
                continue
            other_loads = loads_of(other)
            cls = [primary_loads[0].totals.CL] + [b_l[0].totals.CL for _, b_l in branches]
            if all(abs(other_loads[0].totals.CL - c) > BRANCH_CL_DIFFERENCE for c in cls):
                branches.append((other, other_loads))
    non_unique = bool(branches)

    # The sweep of the main surface, as in the inviscid lattice result.
    sweep_deg = quarter_chord_sweep_deg(lattice, main_surface)
    # The mesh limit of the lifting line, as in the inviscid lattice result.
    mesh_notes = _llt_sweep_notes(lattice, main_surface) if model == "llt" else []
    main_strips = main_surface_strip_count(lattice, main_surface)
    limits = polar_limits(loads_lattice.airfoils)
    solver_name = f"viscous_{model}"

    def make_result(sol: dict, loads_gamma, is_primary: bool) -> SolverResult:
        loads, gamma_unk = loads_gamma
        totals = loads.totals
        res_notes = [*notes, *(m for m in mesh_notes if m not in notes)]
        if zero_note is not None:
            res_notes.append(zero_note)
        branch_note = gap_note if is_primary else resolver.gap_note(sol["alpha_v"])
        if branch_note is not None:
            res_notes.append(branch_note)
        if extended:
            res_notes.append(extension_note(extended))
        sol_post, sol_outside = _strip_stall_state(polars, sol["alpha_v"], sol["m"], use_circ)
        sol_post = sol.get("restart_post", sol_post)
        if sol["converged"] and np.any(sol_outside):
            wrong = wrong_held_lift(sol, totals.CL)
            if wrong is not None:
                sol["short_table"] = wrong
        if "short_table" in sol:
            res_notes.append(_short_table_note(sol["short_table"]))
        if two_variable and (sol["large_turn"] or sol["forward_only"]):
            reason = ("A trial turn exceeded 180 deg. Further trials use a 90 deg limit. "
                      if sol["forward_only"] else "The onset turn reached or exceeded 90 deg. ")
            res_notes.append(
                "Two-variable decambering is outside the small-angle range. " + reason +
                "Check the tip loads under mesh refinement and the section Cl and Cm residuals."
            )
        if not sol["converged"]:
            res_notes.append(_not_converged_note(sol, max_iter, tol))
        elif "recovery_residual_histories" in sol:
            coupling = "The lifting line" if model == "llt" else "The vortex lattice"
            res_notes.append(
                f"{coupling} converged after a post-stall restart with {sol['recovery_method']} "
                f"in {sol['total_iterations']} iterations across all passes. "
                "Other branches can exist. Check the strip angles and repeat with a finer mesh."
            )
        if sol.get("rejected_sawtooth"):
            res_notes.append(f"The lifting line rejected {sol['rejected_sawtooth']} saw-tooth restart roots.")
        if sol.get("rejected_spikes"):
            res_notes.append(f"The lifting line rejected {sol['rejected_spikes']} restart roots with a strip spike.")
        if "recovery_residual_histories" in sol and not sol["converged"]:
            res_notes.append("No post-stall restart gave a usable root. Do not use these loads.")
        if non_unique:
            res_notes.append(
                f"Non-unique post-stall solution: {len(branches) + 1} converged branches differ in CL by "
                f"more than {BRANCH_CL_DIFFERENCE:g}; see details['branches']."
            )
        spike_strips: list[int] = []
        # The strip-spike rule applies to the converged primary post-stall root only.
        # Alternative branches and attached flow get no strip-spike warning.
        if model == "llt" and is_primary and sol["converged"] and np.any(sol_post):
            lift_tables = [_polar_lift_table(p, circ) for p, circ in zip(polars, use_circ)]
            spike_scale = np.array([
                np.ptp(t[1]) if t is not None else np.inf for t in lift_tables
            ]) / a_sec
            spike_strips = _strip_spike_result_indices(
                sol["alpha_v"], sol_post, lift_tables, spike_scale, lattice, full)
            if spike_strips:
                res_notes.append(_strip_spike_note(spike_strips))
        change = (model == "llt" and is_primary and sol["converged"] and neighbour is not None
                  and neighbour.converged and not np.array_equal(neighbour.details["post_stall_strips"],
                                                                 full(sol_post, dtype=bool)))
        if change:
            res_notes.append("Possible branch change. The post-stall strip pattern changed since the previous angle.")
        if "continuation_note" in sol:
            change = True
            res_notes.append(sol["continuation_note"])
        held = full(sol_outside, dtype=bool)
        gap = full(resolver.gap_flags(sol["alpha_v"]), dtype=bool) & ~held
        two_flags, two_unreliable = resolver.two_solution_flags(sol["alpha_v"])
        two_flags, two_unreliable = full(two_flags, dtype=bool), full(two_unreliable, dtype=bool)
        two_note = resolver.two_solution_note(sol["alpha_v"], full)
        coverage = strip_coverage(lattice.width, loads.spanwise, held, gap,
                                  extra={"two": two_unreliable} if two_unreliable.any() else None)
        if np.any(held | gap):
            res_notes.append(polar_coverage_note(coverage))
        if two_note is not None:
            res_notes.append(two_note)
        polar = None
        if limits is not None:
            cl_strip = np.empty(lattice.n_strips)
            ae_strip = np.empty(lattice.n_strips)
            for surf, sw in zip(lattice.surfaces, loads.spanwise):
                cl_strip[surf.strips] = sw.Cl
                ae_strip[surf.strips] = sw.alpha_eff
            polar = polar_stats(limits, cl_strip, ae_strip)
            if polar is not None:
                polar["coverage"] = coverage
                if model == "vlm" and "recovery_method" in sol:  # A lattice root from a restart.
                    past = _past_lift_peak(polars, sol["alpha_v"], sol["m"], alpha0, use_circ)
                    _count_lift_peaks(polar, full(past, dtype=bool), cl_strip)
        if polar is not None and two_note is not None:
            # The trust rules read the flag from the polar record.
            polar["two_solution"] = {"hard_span": coverage.get("two_span", 0.0),
                                     "hard_lift": coverage.get("two_lift", 0.0),
                                     "flagged_reads": int(two_flags.sum()),
                                     "note": two_note}
        inflow = _inflow_wake_load(lattice, loads.spanwise, wd)
        if inflow is not None and inflow["rating"] == "LOW":
            res_notes.append(_INFLOW_EDGE_NOTE)
        trust_inputs = dict(
            AR=lattice.geom_cache["main_aspect_ratio"],
            surfaces=None,
            condition=condition,
            spanwise_list=loads.spanwise,
            CL=totals.CL,
            CDi=totals.CDi,
            CD_total=totals.CD_total,
            converged=sol["converged"],
            n_panels=main_strips,
            max_sweep_rad=np.radians(sweep_deg),
            solver_type=solver_name,
            h_over_c=None if h_min is None else h_min / _ground_chord(lattice),
            te_clearance=trailing_edge_clearance(lattice, ground),
            n_chord=lattice.n_chord,
            notes=res_notes,
            spanwise_stats=lattice_spanwise_stats(lattice, loads.spanwise),
            polar=polar,
            CY=totals.CY,
            CY_farfield=totals.CY_farfield,
            Cn_trefftz=totals.Cn_trefftz,
            post_stall_branch=non_unique,
            CDp=totals.CDp,
            Cl=totals.Cl,
            Cm=totals.Cm,
            Cn=totals.Cn,
            # Body rates raise the local onset speed; the Mach rule uses the largest one.
            local_speed_max=(max_onset_speed(lattice, condition, ref_point)
                             if has_rates(condition) else None),
            **lattice_error_inputs(lattice, main_surface),
        )
        # The public trust entry does not take these seven inputs. The height flags
        # change only the text of the ground proximity warning.
        private_inputs = {}
        if inflow is not None:
            private_inputs["inflow_wake"] = inflow
        slit = _joint_slit_error(lattice, gamma_unk[umap.panel_column]) if model == "vlm" else 0.0
        if slit:
            private_inputs["joint_slit"] = slit
        near = _near_field_input(near_field_shares(loads_lattice, condition, loads), trust_inputs["AR"],
                                 trust_inputs["h_over_c"])
        if near is not None:
            private_inputs["near_field"] = near
        if "short_table" in sol:
            private_inputs["short_table"] = True
        if spike_strips:
            private_inputs["strip_spike_strips"] = spike_strips
        if np.any(uses_height):
            private_inputs["uses_height"] = uses_height
        if model == "vlm":
            thick = _thick_wing_input(lattice, ground, trust_inputs["h_over_c"], totals, b_ref,
                                      full(uses_height, dtype=bool))
            if thick is not None:
                private_inputs["thick_wing"] = thick
        if private_inputs:
            totals.trust = _evaluate_aerodynamic_trust_case(**trust_inputs, **private_inputs)
        else:
            totals.trust = evaluate_aerodynamic_trust(**trust_inputs)
        flags = _strip_flag_names(sol_post, sol_outside)
        res = SolverResult(
            spanwise=loads.spanwise,
            totals=totals,
            solver_type=solver_name,
            converged=sol["converged"],
            iterations=sol.get("total_iterations", len(sol["hist"]) - 1),
            residual_history=list(sol["hist"]),
            condition=condition,
            execution_time=time.perf_counter() - t0,
            symmetry_used=umap.symmetric,
            b_ref=float(b_ref),
            c_ref=float(c_ref),
        )
        res.details = {
            "dispatch": dict(dispatch),
            "lattice": reported_lattice,
            "loads": loads,
            "ground": ground,
            "h_min": h_min,
            "notes": res_notes,
            "gamma": gamma_unk[umap.panel_column],
            "wake_dir": wd,
            "ref_point": np.asarray(ref_point, dtype=float),
            "delta": full(sol["delta"][:n_ind]),
            "alpha_eff": full(sol["alpha_v"]),
            "alpha0_section": full(alpha0),
            "alpha0_thin_airfoil": full(alpha0_ta),
            "lift_slope_section": full(a_sec),
            "strip_h_over_c": full(h_over_c),
            "strip_circulation_lift": full(use_circ, dtype=bool),
            "post_stall": bool(np.any(sol_post)),
            "post_stall_strips": full(sol_post, dtype=bool),
            "outside_table_strips": held,
            "polar_gap_strips": gap,
            "polar_coverage": coverage,
            **({"two_solution_strips": two_flags, "two_solution_unreliable_strips": two_unreliable}
               if two_flags.any() else {}),
            "polar_extended": extended,
            "strip_flags": list(full(flags, dtype=object)),
            "non_unique": non_unique,
            "factorized": bool(factorized) if is_primary else False,
            "viscous_iterations": res.iterations,
            "viscous_residual_history": list(sol["hist"]),
        }
        if model == "llt":
            res.details["branch_change"] = change
            res.details["strip_spike"] = bool(spike_strips)
            res.details["strip_spike_strips"] = spike_strips
        if "recovery_residual_histories" in sol:
            histories = sol["recovery_residual_histories"]
            res.details.update(recovery_runs=len(histories), recovery_residual_histories=histories,
                               primary_iterations=sol["primary_iterations"])
            for key in ("rejected_sawtooth", "rejected_spikes", "continuation_iterations", "continuation_CL"):
                if key in sol:
                    res.details[key] = sol[key]
            if sol["converged"] and model == "llt":
                res.details["recovery_stall_tags"] = full(sol["tags"], dtype=bool)
            elif "primary_residual_history" in sol:
                res.details["primary_residual_history"] = sol["primary_residual_history"]
        if response is not None:
            res.details.update(device="gpu", precision=dispatch["precision"])
            if response.loads_reason:
                from ventorum.aero.vortex import _kernel_backends_for

                host = _kernel_backends_for(lattice.n_panels)
                res.details["dispatch"]["loads_reason"] = response.loads_reason
                res.details["dispatch"]["backends"].update(loads="cpu", induced=host["induced"], trefftz=host["trefftz"])
            _record_refinement(res, response.refinement_residual, REFINEMENT_FLOOR_LATTICE)
        if two_variable:
            res.details.update(
                delta2=full(sol["delta2"]), cm_inviscid=full(sol["cm"]),
                cm_expected=full(sol["cm_expected"]),
                cm_flap_offset=full(cm_offset), cm_viscous=full(sol["cm_target"]),
            )
        if fixed_lift:
            _lattice_fixed_lift(res, model, aircraft, lattice, full(uses_height, bool), polars, strips, resolver, full,
                                None if polar_lines is None else np.column_stack([full(v) for v in polar_lines.T]))
        if ground_moment is not None:
            _take_ground_moment(res, aircraft, lattice, full(ground_moment[0]), full(ground_moment[1]))
        if response is None:
            _memory_fallback_note(res, dispatch.get("reason"))
        return res

    result = make_result(primary, primary_loads, True)
    if state is not None:
        stalled, outside = _strip_stall_state(polars, primary["alpha_v"], primary["m"], use_circ)
        _fill_state(
            state, model=model, two_variable=two_variable, result=result, sol=primary,
            loads_lattice=loads_lattice, lattice=lattice, umap=umap, strips=strips, polars=polars,
            use_circ=use_circ, n_ind=n_ind, D=D, base=base, a_sec=a_sec, alpha0=alpha0,
            alpha0_ta=alpha0_ta, cl_offset=cl_offset, scale=scale, gamma0=gamma0, G=G,
            mode2_shift=mode2_shift if two_variable else None,
            cm_offset=cm_offset if two_variable else None,
            d_alpha=d_alpha if two_variable else None,
            section_moment=section_moment if two_variable else None,
            post_stall=primary.get("restart_post", stalled), outside=outside,
            gap=resolver.gap_flags(primary["alpha_v"]), extended=extended,
            non_unique=non_unique, branches=branches, full=full,
            B=B, lu=fact.lu, lu_matrix=fact.matrix, uses_height=uses_height,
            polar_height=resolver.last_polar_height, flap_factor=resolver.last_flap_factor,
            assembly_lattice=assembly_lattice, ground_moment=ground_moment, moment_data=moment_data,
        )
    if not primary["converged"]:
        warnings.warn(_not_converged_note(primary, max_iter, tol), RuntimeWarning, stacklevel=3)
    if non_unique:
        result.details["branches"] = [result] + [make_result(sol, bl, False) for sol, bl in branches]
    if gap_note is not None:
        notes = [*notes, gap_note]
    mesh = getattr(lattice, "mesh_warnings", ())
    for msg in notes:
        if msg in mesh:
            continue  # Issued by build_lattice or by the lattice cache.
        # The heights in this note change along a sweep.
        kind = _POLAR_HEIGHT_NOTE if msg.startswith(_POLAR_HEIGHT_NOTE) else msg
        if warned is not None and (kind in _ONCE_PER_CALL_NOTES or (fixed_lift and msg == _SECTION_COMPRESSIBILITY_NOTE)):
            if kind in warned:
                continue
            warned.add(kind)
        warnings.warn(msg, RuntimeWarning, stacklevel=3)
    return result


def _fill_state(
    state: dict,
    *,
    model: str,
    two_variable: bool,
    result: SolverResult,
    sol: dict,
    loads_lattice: Any,
    lattice: Any,
    umap: Any,
    strips: np.ndarray,
    polars: list,
    use_circ: np.ndarray,
    n_ind: int,
    D: np.ndarray,
    base: np.ndarray,
    a_sec: np.ndarray,
    alpha0: np.ndarray,
    alpha0_ta: np.ndarray,
    cl_offset: np.ndarray,
    scale: np.ndarray,
    gamma0: np.ndarray,
    G: np.ndarray,
    mode2_shift: np.ndarray | None,
    cm_offset: np.ndarray | None,
    d_alpha: np.ndarray | None,
    section_moment: np.ndarray | None,
    post_stall: np.ndarray,
    outside: np.ndarray,
    gap: np.ndarray,
    extended: list,
    non_unique: bool,
    branches: list,
    full: Any,
    B: np.ndarray,
    lu: Any,
    lu_matrix: np.ndarray | None,
    uses_height: np.ndarray,
    polar_height: np.ndarray,
    flap_factor: np.ndarray,
    assembly_lattice: Any,
    ground_moment: tuple | None = None,
    moment_data: np.ndarray | None = None,
) -> None:
    """Fill *state* with the converged coupling state (private).

    The gradient code reads it after :func:`solve_viscous`. Every array is a
    copy or a new array of the solve, so a later change of the result does
    not change the state. The state holds the strip data of the independent
    strips, expanded to all strips with *full* where a field is per strip:
    ``delta`` [rad], ``delta2`` [rad], ``m`` [1/rad] (the polar slope),
    ``alpha_v`` [rad], the lift response ``D`` [-], ``base`` [-], ``a_sec``
    [1/rad], ``alpha0`` [rad], the thin-airfoil zero-lift angle
    ``alpha0_ta`` [rad], the offset ``cl_offset`` [-], the strip scale
    [1/m], the inviscid circulation ``gamma0`` [m^2/s] and the response
    ``G`` [m^2/s], the polars and the validity flags. ``B`` is the
    right-hand-side change per unit correction [m/s], with the LU factors of
    the system matrix (``lu``, ``lu_matrix``) when the CPU path made them.
    ``two_solution`` and ``two_unreliable`` are the per-strip flags of the
    section polar reads whose PCHIP interpolation uses a two-solution
    flagged angle (any level, and the UNRELIABLE level), and ``two_rating``
    is the worst rating there.
    """
    delta = np.asarray(sol["delta"], dtype=float)
    n_strips = int(lattice.n_strips)
    two_ratings = np.full(len(strips), None, dtype=object)
    for i, (p, angle) in enumerate(zip(polars, sol["alpha_v"])):
        if isinstance(p, TabulatedAirfoil):
            two_ratings[i] = p.two_solution_rating_at(float(angle))
    state.update({
        "model": model,
        "two_variable": bool(two_variable),
        "converged": bool(result.converged),
        "delta_ind": delta.copy(),
        "delta": full(delta[:n_ind]),
        "delta2": full(delta[n_ind:]) if two_variable else None,
        "m": full(sol["m"]),
        "alpha_v": full(sol["alpha_v"]),
        "D": np.array(D, dtype=float),
        "base": np.array(base, dtype=float),
        "a_sec": full(a_sec),
        "alpha0": full(alpha0),
        "alpha0_ta": full(alpha0_ta),
        "cl_offset": full(cl_offset),
        "scale": full(np.broadcast_to(scale, n_ind)),
        "gamma0": np.array(gamma0, dtype=float),
        "G": np.array(G, dtype=float),
        "strips": np.asarray(strips, dtype=int).copy(),
        "polars": list(polars),
        "use_circ": np.asarray(use_circ, dtype=bool).copy(),
        "polar_extended": [dict(entry) for entry in extended],
        "post_stall": full(post_stall, dtype=bool),
        "outside": full(outside, dtype=bool),
        "gap": full(gap, dtype=bool),
        "two_solution": np.asarray(
            result.details.get("two_solution_strips", np.zeros(n_strips)), dtype=bool).copy(),
        "two_unreliable": np.asarray(
            result.details.get("two_solution_unreliable_strips", np.zeros(n_strips)),
            dtype=bool).copy(),
        "two_rating": full(two_ratings, dtype=object),
        "non_unique": bool(non_unique),
        "n_branches": len(branches),
        "loads_lattice": loads_lattice,
        "ground_moment": None if ground_moment is None else tuple(np.array(v, dtype=float) for v in ground_moment),
        "moment_data": None if moment_data is None else np.array(moment_data, dtype=bool),
        "lattice": lattice,
        "umap": umap,
        "loads": result.details.get("loads"),
        "B": np.array(B, dtype=float),
        "lu": lu,
        "lu_matrix": None if lu_matrix is None else np.array(lu_matrix, dtype=float),
        "uses_height": full(uses_height, dtype=bool),
        "polar_height": full(polar_height),
        "flap_factor": full(flap_factor),
        "assembly_lattice": assembly_lattice,
    })
    if two_variable:
        state.update(
            mode2_shift=full(mode2_shift),
            cm_offset=full(cm_offset),
            d_alpha=np.array(d_alpha, dtype=float),
            section_moment=np.array(section_moment, dtype=float),
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Public API
# ═══════════════════════════════════════════════════════════════════════════════

def _zero_moment_column(polar) -> bool:
    """Return True for a polar with moment data whose finite values are all zero."""
    if isinstance(polar, TabulatedAirfoil):
        data = polar.Cm_data
    elif isinstance(polar, PolarTable):
        data = polar.Cm
    else:
        return False
    if data is None:
        return False
    values = np.asarray(data, dtype=float)
    values = values[np.isfinite(values)]
    return bool(values.size) and not np.any(values)


def _invalid_moment_data(polar):
    """Return True for nonfinite section moment coefficients [-]."""
    data = polar.Cm0 if isinstance(polar, LinearAirfoil) else polar.Cm_data
    return data is not None and not np.isfinite(data).all()


def _custom_lift_angle(lift, target, a):
    """Bracket the prescribed lift [-] on the rising branch through angle a [rad].

    A custom Cl method need not have the slope or the zero of the
    stored line. Follow the public curve from the force angle towards
    both zero lift and the target. Use the source grid spacing [rad]
    for the search. A missing bracket alone gives no evidence of stall.
    """
    step = np.radians(SOURCE_ALPHAS_DEG[1] - SOURCE_ALPHAS_DEG[0])
    h = np.cbrt(np.finfo(float).eps)
    value = float(lift(a))
    if not np.isfinite(value):
        return np.nan, False
    angle = a if value == target else np.nan
    for sign, limit in ((-1, min(0., target)), (1, max(0., target))):
        x, y = a, value
        # Check the local slope even when the force solve hit the target.
        distance = h
        while True:
            t = x + sign * distance
            if abs(t) > np.pi / 2:
                return np.nan, False
            z = float(lift(t))
            if not np.isfinite(z):
                return np.nan, False
            rise = sign * (z - y)
            if rise <= 0:
                return np.nan, rise < 0
            if sign * (target - y) > 0 and sign * (z - target) >= 0:
                angle = brentq(lambda u: float(lift(u)) - target, min(t, x), max(t, x), xtol=1e-15)
            if sign * (z - limit) >= 0:
                break
            x, y, distance = t, z, step
    left, right = float(lift(angle - h)), float(lift(angle + h))
    if not np.isfinite([left, right]).all():
        return np.nan, False
    if right <= left:
        return np.nan, right < left
    return angle, False


def _fixed_lift_angles(polars, cl, alpha, circulation):
    """Find the attached polar angles [rad] at prescribed lift coefficients [-].

    Sivells and Neely (1947, NACA Report 865, Eqs. 18 and 19) read
    the section moment at the given lift. Stay on the rising branch
    through zero lift. Check the actual lift law at the inverse.
    """
    angles = np.full_like(alpha, np.nan, dtype=float)
    outside = np.zeros(len(alpha), dtype=bool)
    stalled = np.zeros(len(alpha), dtype=bool)
    for i, (polar, target, a, circ) in enumerate(zip(polars, cl, alpha, circulation)):
        lift = polar.Cl_circulation if circ else polar.Cl
        if not np.isfinite(a) or not np.isfinite(target):
            continue
        if isinstance(polar, LinearAirfoil):
            if getattr(lift, "__func__", None) is LinearAirfoil.Cl:
                if not np.isfinite(polar.a0) or polar.a0 <= 0:
                    stalled[i] = np.isfinite(polar.a0) and polar.a0 <= 0
                    continue
                angle = polar.alpha_L0 + target / polar.a0
            else:
                try:
                    angle, stalled[i] = _custom_lift_angle(lift, target, a)
                except (ValueError, ArithmeticError):
                    # The method can have a limited domain inside the search.
                    continue
        else:
            x = polar.tables()[0]
            if _same_interpolation(polar):
                curve = polar._pchip()["Clc" if circ else "Cl"]
                y = curve(x)
            else:
                curve = lift
                y = np.array([float(lift(t)) for t in x])
            # A flat or falling interval separates rising branches.
            # Reject a later rise even if it contains the solved angle.
            k = np.clip(np.searchsorted(x, a, side="right") - 1, 0, len(x) - 2)
            if not np.isfinite(y).all():
                continue
            if y[k + 1] <= y[k]:
                stalled[i] = True
                continue
            breaks = np.flatnonzero(np.diff(y) <= 0)
            split = np.searchsorted(breaks, k)
            lo = breaks[split - 1] + 1 if split else 0
            hi = breaks[split] if split < len(breaks) else len(x) - 1
            if breaks.size:
                # Include an exact zero only once. Separate rising
                # zero crossings do not identify a unique attached branch.
                zeros = np.flatnonzero((y[:-1] <= 0) & (y[1:] > 0))
                if len(zeros) != 1 or not lo <= zeros[0] < hi:
                    stalled[i] = True
                    continue
            if target < y[lo] or target > y[hi]:
                outside[i] = (target < y[lo] and lo == 0) or (target > y[hi] and hi == len(x) - 1)
                stalled[i] = not outside[i]
                continue
            j = np.searchsorted(y[lo:hi + 1], target) + lo
            # Keep exact knots out of adjacent gaps.
            angle = x[j] if target == y[j] else brentq(
                lambda t, f=curve, value=target: f(t) - value, x[j - 1], x[j], xtol=1e-15,
            )
            slope = polar.Cl_circulation_slope(angle) if circ else polar.Cl_slope(angle)
            if not np.isfinite(slope) or slope <= 0:
                stalled[i] = np.isfinite(slope) and slope <= 0
                continue
        if np.isfinite(angle) and np.isclose(lift(angle), target, atol=1e-14, rtol=1e-12):
            angles[i] = angle
    return angles, stalled, outside


def _couple_directions(lattice, onset, axis):
    """Return the couple direction of each strip for *onset*, shape (n_strips, 3), and its part along *axis*.

    It is :func:`ventorum.aero.section_couple.couple_axis_parts` on the span axis *axis* of the path: ``along e +
    chordwise a``. Without flow along the span it is *axis*, to the last bit.
    """
    along, chordwise = couple_axis_parts(lattice.chord_dir, lattice.dl, onset, axis=axis)
    return axis * along[:, None] + lattice.chord_dir * chordwise[:, None], along


def _apply_couple(result, aircraft, area, chord, axes, q_ratio, delta_cm):
    """Add pure strip couples about the local axes (Sivells and Neely 1947).

    Use area [m^2], chord [m], local to free-stream dynamic pressure
    ratio [-] and quarter-chord moment increment [-]. Keep all forces.
    """
    couple = np.sum((area * chord * delta_cm * q_ratio)[:, None] * axes, axis=0)
    result.totals.Cl -= couple[0] / (aircraft.S_ref * aircraft.b_ref)
    result.totals.Cm += couple[1] / (aircraft.S_ref * aircraft.c_ref)
    result.totals.Cn -= couple[2] / (aircraft.S_ref * aircraft.b_ref)
    if "loads" in result.details:
        condition = result.condition
        result.details["loads"].extras["moment_total_geometry_axes"] += 0.5 * condition.rho * condition.V_inf**2 * couple


def _fixed_lift_read(polars, components, cl, alpha, circ, inv, stalled, outside, gap, *,
                     invalid_cm=False, curve_outside=None, reverse=False):
    """Read the polar couple at the solved strip lift (Sivells and Neely 1947).

    The input angle [rad] and coverage masks describe the force
    solution. Check both that read and the inverse angle [rad].
    A held end value can otherwise appear to be an exact knot.
    """
    angles, post, held = _fixed_lift_angles(polars, cl, alpha, circ)
    gaps = np.array([any(getattr(p, "has_gaps", False) and p.in_gap(a) for p in parts)
                     for parts, a in zip(components, angles)])
    flags = _moment_flags(polars, stalled | post, outside | held, gap | gaps)
    flags[(flags == FLAG_ATTACHED) & ~np.isfinite(angles)] = "inverse unavailable"
    flags = np.where(invalid_cm, "nonfinite Cm", flags)
    if curve_outside is not None:
        flags = np.where(curve_outside, "outside attached section curve", flags)
    if reverse:
        flags[:] = "reverse flow at trailing edge"
    change = np.zeros_like(inv)
    for i in np.flatnonzero(flags == FLAG_ATTACHED):
        cm = float(section_cm(polars[i], angles[i]))
        if not np.isfinite(inv[i]):
            flags[i] = "nonfinite reference Cm"
        elif not np.isfinite(cm):
            flags[i] = "nonfinite Cm"
        else:
            change[i] = cm - inv[i]
    return angles, flags, change


def _record_fixed_lift(result, angles, flags, change):
    """Report the section moment read separately from convergence of the forces."""
    applied = flags == FLAG_ATTACHED
    result.details.update(decambering="fixed_lift", alpha_polar=angles, delta_cm=change,
                          moment_applied=applied, strip_flags=list(flags))
    result.totals.trust.warnings.append(
        "Section moment at fixed lift. The forces and convergence data refer to the one-variable solve. "
        "The trust score does not assess the polar moment."
    )
    if not np.all(applied):
        reasons = ", ".join(np.unique(flags[~applied]))
        note = f"Kept the original moment on {np.count_nonzero(~applied)} of {len(flags)} strips ({reasons})."
        result.details["notes"].append(note)
        result.totals.trust.warnings.append(note)
        if "panel_result" not in result.details:
            warnings.warn(note, RuntimeWarning, stacklevel=4)


def _clean_read_shift(lattice, aircraft, strips, flap_factor, flap_turn):
    """Return the shift [rad] of the angle at which the coupling reads a clean polar with an added flap.

    NaN for the other strips. *flap_factor* is finite on the strips whose flap the coupling adds to one polar of a
    ground height (``_StripPolars.last_flap_factor``), and *flap_turn* [rad] is their flap angle of the thin-airfoil
    model (:func:`_thin_airfoil_zero_lift`).
    """
    shift = np.full(len(strips), np.nan)
    for i in np.flatnonzero(np.isfinite(flap_factor)):
        _, hinge = _strip_control(lattice, aircraft, int(strips[i]))
        shift[i] = flap_effectiveness(float(hinge)) * flap_turn[i]
    return shift


def _ground_section_moment(lattice, strips, ground, uses_height, polar_lines, measured, clean_shift=None):
    """Return the part of the 2D quarter-chord moment of each lattice strip that the ground adds, or None.

    A section polar of a ground height (one polar with ``h_over_c``, or a table or source read at the height of the
    strip) holds the moment of the ground images of its section. The lattice has its own images, so its forces already
    give this moment. The one-variable coupling takes it out of the polar couple: ``M0 + M1 cl``, the change of the
    moment of the 2D lattice section with the ground (:func:`_vlm_section_lines`). A strip on a mean line takes no
    polar couple. *measured* is False on a strip whose polar has no Cm data: the coupling keeps the lattice moment
    there. A strip with a finite *clean_shift* [rad]
    (:func:`_clean_read_shift`) reads a clean polar at that larger angle: its ground moment is that of the clean
    section at that attitude, as its thin-airfoil model (:func:`_clean_section_lift`).

    Returns
    -------
    tuple of numpy.ndarray or None
        ``M0`` [-] and ``M1`` [-] of each strip of *strips*, zero where the rule does not apply. None when it applies
        to no strip.
    """
    on = np.asarray(uses_height, dtype=bool) & (ground is not None)
    if polar_lines is not None:
        on = on | np.isfinite(polar_lines[:, 0])
    on &= np.asarray(measured, dtype=bool)
    if lattice.geometric_camber is not None:
        on &= ~lattice.geometric_camber[strips]
    if not on.any():
        return None
    near, free = np.empty((len(strips), 3)), np.empty((len(strips), 3))
    _vlm_section_lines(lattice, strips, ground, uses_height, section_moment=near, polar_lines=polar_lines)
    _vlm_section_lines(lattice, strips, None, np.zeros(len(strips), dtype=bool), section_moment=free)
    part = np.where(on[:, None], near - free, 0.0)
    added = np.flatnonzero(on & np.isfinite(clean_shift)) if clean_shift is not None else np.empty(0, dtype=int)
    if added.size:
        angle = np.arctan2(-polar_lines[added, 0], polar_lines[added, 1]) + clean_shift[added]
        rows = np.asarray(strips)[added]
        lines = _ground_lines_at(angle, polar_lines[added, 2], rows)
        # The clean section in free air: the same section with its images very far away.
        far = lines.copy()
        far[:, 2] = 1e9
        clean, clean_free = np.empty((added.size, 3)), np.empty((added.size, 3))
        for height_lines, out in ((lines, clean), (far, clean_free)):
            _vlm_section_lines(lattice, rows, None, np.zeros(added.size, dtype=bool), section_moment=out,
                               polar_lines=height_lines, without_flap=True)
        part[added] = clean - clean_free
    return part[:, 0], part[:, 1]


def _take_ground_moment(result, aircraft, lattice, m0, m1):
    """Take the ground moment ``m0 + m1 Cl`` [-] of each strip out of the section couples of *result*."""
    condition = result.condition
    cl = np.concatenate([sw.Cl for sw in result.spanwise])
    onset = condition.V_inf * freestream_direction(condition.alpha, condition.beta)
    if has_rates(condition):
        onset = onset + rotation_velocity(condition, lattice.qc_mid, result.details["ref_point"])
    couple = -section_plane_couple(lattice, onset, m0 + m1 * cl, m0)
    axes, along = _couple_directions(lattice, onset, couple_geometry(lattice).axis)
    for surf, sw in zip(lattice.surfaces, result.spanwise):
        sw.Cm_section = sw.Cm_section + (couple * along)[surf.strips]
    speed = np.linalg.norm(onset, axis=-1)
    _apply_couple(result, aircraft, lattice.width * lattice.chord, lattice.chord, axes,
                  (speed / condition.V_inf) ** 2, couple)


def _lattice_fixed_lift(result, model, aircraft, lattice, height, polars, strips, resolver, full, polar_lines):
    """Correct the quarter-chord couple at the one-variable circulation lift [-].

    Use the strip read of Sivells and Neely (1947, Eqs. 18 and 19).
    Retain the finite-wing contribution as in Stadlberger (2016,
    Sec. 3.5.2). The load integration already includes pitch damping
    and the profile drag arm. Add the static couple only once.
    """
    d = result.details
    condition = result.condition
    cl = np.concatenate([sw.Cl for sw in result.spanwise])
    beta = prandtl_glauert_beta([condition])[0]
    static = np.array([af.Cm0 / beta if isinstance(af, LinearAirfoil) else float(section_cm(af, a))
                       for af, a in zip(lattice.airfoils, d["alpha_eff"] - d["delta"])])
    # The part of the static couple at zero lift, and the flap moment in it.
    static0 = zero_lift_couple(lattice.airfoils)
    flap_cm = couple_geometry(lattice).flap_cm
    linear = np.array([isinstance(af, LinearAirfoil) for af in lattice.airfoils])
    static0[linear] /= beta
    flap_cm = np.where(linear, flap_cm / beta, flap_cm)
    if lattice.geometric_camber is not None:
        static[lattice.geometric_camber] = 0.0
        static0[lattice.geometric_camber] = 0.0
    inv = static.copy()
    inv0 = static0.copy()
    onset = condition.V_inf * freestream_direction(condition.alpha, condition.beta)
    if has_rates(condition):
        onset = onset + rotation_velocity(condition, lattice.qc_mid, d["ref_point"])
    section_cl = cl
    if model == "vlm":
        section = np.empty((len(cl), 3))
        _vlm_section_lines(lattice, np.arange(len(cl)), d["ground"], height, section_moment=section,
                           polar_lines=polar_lines)
        inv += section[:, 0] + section[:, 1] * cl
        inv0 += section[:, 0]
    else:
        # The lift of the polar is on the onset speed in the section plane.
        section_cl = cl / section_speed_ratio(onset, lattice.chord_dir, lattice.dl, np)
    angles, flags, change = _fixed_lift_read(
        polars, resolver.last_components, section_cl[strips], d["alpha_eff"][strips],
        d["strip_circulation_lift"][strips], inv[strips], d["post_stall_strips"][strips],
        d["outside_table_strips"][strips], d["polar_gap_strips"][strips],
        invalid_cm=resolver.last_invalid_cm,
    )
    change = full(change)
    applied = full(flags, object) == FLAG_ATTACHED
    polar0 = full(zero_lift_couple(polars, lattice.alpha_L0[strips]))
    change0 = np.where(applied, polar0 - np.where(np.isfinite(inv0), inv0, 0.0), 0.0)
    couple = np.where(np.isfinite(static), static, 0.0) + change
    couple0 = np.where(np.isfinite(static0), static0, 0.0) + change0
    # The swept-wing factors of ventorum.aero.section_couple, on the dynamic pressure of the strip Cl.
    applied_couple = section_plane_couple(lattice, onset, couple, couple0, flap_cm)
    axes, along = _couple_directions(lattice, onset, couple_geometry(lattice).axis)
    # The increment about the span axis, which Cm_section holds.
    change = section_plane_couple(lattice, onset, change, change0) * along
    for surf, sw in zip(lattice.surfaces, result.spanwise):
        sw.Cm_section = sw.Cm_section + (applied_couple * along)[surf.strips]
    speed = np.linalg.norm(onset, axis=-1)
    area = lattice.width * lattice.chord
    _apply_couple(result, aircraft, area, lattice.chord, axes, (speed / condition.V_inf)**2, applied_couple)
    d.update(cl_inviscid=cl, strip_area=area, cm_section_inviscid=inv)
    _record_fixed_lift(result, full(angles), full(flags, object), change)


def _moment_flags(polars, stalled, outside, gap):
    """Mark strips without usable quarter-chord moment data."""
    missing = np.array([isinstance(p, TabulatedAirfoil) and p.Cm_data is None for p in polars])
    flags = _strip_flag_names(stalled, outside)
    flags = np.where(gap, "polar gap", flags)
    return np.where(missing, "missing Cm", flags)


def solve_viscous(
    aircraft: Aircraft | LiftingSurface,
    conditions: FlightCondition | Sequence[FlightCondition],
    settings: SolverSettings,
    polars: Any,
    *,
    model: Literal["vlm", "llt", "panel3d"] = "vlm",
    coupling: Literal["v1", "v2_strip_ibl"] = "v1",
    ncrit: float = 9.0,
    xtr: tuple[float, float] = (1.0, 1.0),
    decambering: Literal["one_variable", "two_variable", "moment_only", "fixed_lift"] = "one_variable",
    max_iter: int = 50,
    tol: float = 1e-6,
    relaxation: float = 1.0,
    hysteresis: bool = False,
    _state: dict | None = None,
) -> SolverResult | list[SolverResult]:
    """Solve the viscous-inviscid coupling of a lifting surface.

    Parameters
    ----------
    aircraft : Aircraft or LiftingSurface
        The geometry.
    conditions : FlightCondition or sequence of FlightCondition
        One condition or a sweep. The density [kg/m^3] and the speed [m/s]
        of each condition set the strip Reynolds numbers (dynamic
        viscosity :data:`ventorum.core.constants.MU_SL` [Pa s]). With
        body rates the vortex-lattice and lifting-line couplings use the
        local onset speed [m/s] at the strip quarter chord instead of the
        speed, in the Reynolds number and in the strip lift coefficient.
        The lifting line reads the polar with the lift coefficient on the
        onset speed in the section plane of the strip.
    settings : SolverSettings
        Discretisation settings of the lattice.
    polars : PolarTable, SectionPolarSource, TabulatedAirfoil, LinearAirfoil or dict
        Section polars. A table gives the polar at the strip Reynolds
        number, flap deflection [deg] and, with a height axis, the strip
        height h/c [-]. A source runs at the strip Reynolds number with the
        flap ``(hinge_x_c, 0.5, deflection_deg)`` of the strip control and,
        when it supports ground effect, the strip height; the strip section
        comes from ``WingSection.shape`` or a NACA airfoil name (no default
        section). A single airfoil is used on every strip, with the Glauert
        flap shift on a deflected strip. A single polar with
        ``h_over_c`` (a polar of one ground height) is read as a table with
        this height, and strips at another height give a note. A dict maps a strip index, a
        surface name, an airfoil name or ``"default"`` to one of these.
        A key that matches none of them raises ``ValueError``. Strips
        without an entry use their section airfoil, with a trust note.
    model : {"vlm", "llt", "panel3d"}
        Potential-flow solver. The panel method matches surface-pressure
        strip lift and also closes the pressure Kutta residual when selected.
    coupling : {"v1", "v2_strip_ibl"}
        Use the polar correction by default. With experimental ``"v2_strip_ibl"``,
        solve the strip integral boundary layers on the thick panel mesh
        and update the wall and wake sources. Give None for ``polars``.
        Both panel Kutta conditions are accepted (Morino and pressure).
        The flow must be steady and incompressible. It accepts ground
        effect (``h``), body rates and a blunt section cut. It refuses a
        quarter-chord segment with sweep outside -5 to 20 deg. This
        threshold comes from a screen at 2 deg only and is not an
        operating envelope. The panel responses use the selected device
        (see ``panel_backend``); the strip layers stay on the host in
        float64.
    ncrit : float
        Critical amplification exponent [-] for free transition in V2.
    xtr : tuple of float
        Forced upper and lower transition positions x/c [-] for V2.
        A value of 1 leaves transition free on that side.
    decambering : {"one_variable", "two_variable", "moment_only", "fixed_lift"}
        By default, match strip lift only. A solution with a correction
        of 90 deg or more on a strip has ``converged`` False: such a turn
        is not physical. The note of the result gives the largest
        correction and the number of strips. An attached wing whose tip
        strips read outside a table that is too short keeps ``converged``
        with the rating UNRELIABLE. Its induced drag and its total drag
        are not usable. A note says to extend the table. Strips outside
        a table can also give a wrong lift with a smaller
        correction. When the estimated error is above 5 % of the lift and
        above 0.015 in CL, the result has the same rating, and the note
        gives the estimated lift. The drag, the side force and the moments
        have no such check.
        With ``"two_variable"``, also
        match the polar quarter-chord moment on the equivalent 2D
        section at the strip lift. The wing keeps its 3D moment.
        Supply section Cm data and use ``model="vlm"`` with at least
        two panels along the chord.
        The rule for a correction of 90 deg or more also applies here, to
        the largest turn on the chord of each strip,
        ``abs(delta) + abs(delta2) / 2``. A trial turn above 180 deg
        limits the later turns of the solve to 90 deg. If this prevents a
        match, the result reports the residual and does not converge.
        With ``"moment_only"`` and ``model="panel3d"``, keep the inviscid
        pressure solution. Apply only the quarter-chord moment increment
        at the inviscid effective angle [rad]. Skip the lift iteration
        and the profile drag force. The Newton settings and the 90 deg
        limit of the default mode do not apply.
        This is a published post-process that keeps the lift, not a
        better pitch prediction: no improvement against reference data
        is shown yet. A polar moment of zero counts as measured data, so
        ``Cm0 = 0`` (the ``LinearAirfoil`` default) removes the inviscid
        2D moment of a cambered section.
        With ``"fixed_lift"``, all three models keep the forces of the
        default one-variable coupling, including profile drag. Read
        the quarter-chord moment at the solved strip lift (Sivells
        and Neely 1947). Replace only the equivalent static 2D
        couple. Use attached flow. The Newton settings and the 90 deg
        limit of the default mode apply.
    max_iter : int
        Largest number of primary Newton iterations per condition in V1.
        Each of the two lifting-line restart methods has the same separate
        limit. Each new start counts as one step. The lifting-line result
        counts at most three times this limit plus 36 steps if it uses a
        continued root. Each restart of a failed vortex-lattice solve also
        takes at most this limit. A restarted lattice result counts at most
        five times it, or seven times it when a converged neighbour condition
        gives two more starts. The later starts of the 3D panel coupling use
        the rest of this limit, and its continuation past the ends of the
        polar tables takes at most this limit again. The counts exclude the
        search for other branches. In V2 this limits the outer updates and
        each section Newton solve.
    tol : float
        Tolerance on the largest strip Cl residual [-] and, for two
        variables, the largest strip Cm residual [-]. In V2 the limit
        applies to the layer residuals and the edge speed mismatch [-].
    relaxation : float
        Under-relaxation factor of the Newton step, in (0, 1]. Default 1.
        In V2 this sets the initial source relaxation. With the pressure
        Kutta condition the Aitken update can raise it to 5 (see the theory
        page of the viscous coupling).
    hysteresis : bool
        False (default): one pass over the conditions, as today. True: a
        second pass solves every condition again, in descending angle
        order, started from the result at the highest angle, or from the
        highest converged lower result when the top did not converge, and
        keeps it as the down branch. Only the V1 lattice coupling (model
        ``"vlm"`` or ``"llt"``) supports it; the panel method and V2 raise
        ValueError. The returned results stay those of the first pass, in
        the input order. ``details["hysteresis"]`` of each result, up and
        down, has the common schema: ``branch``, ``other`` (CL, CDi, Cm,
        converged and alpha_deg of the other branch), signed
        ``difference`` (other minus this branch), ``differ`` (True when both
        branches converged and the absolute CL difference is above
        ``tolerance`` = :data:`BRANCH_CL_DIFFERENCE`), ``range_deg``,
        ``differing_deg`` (the list of differing angles [deg]),
        ``start`` (``"top"`` or ``"cold"``) and ``other_result`` (the full
        other-branch result). A differing pair sets ``post_stall_branch``
        on both branches, adds the down root to ``details["branches"]`` when
        new, keeps one record per root and puts the note into the trust
        warnings. With one condition no descending pass runs and the result
        carries a note. The option needs at least two conditions and costs
        one more solve per condition. For negative angles the first pass
        already runs downward from 0 deg, so the descending pass does not
        explore a negative-stall loop. With a non-zero
        ``SolverSettings.asymmetric_seed`` (public unit deg, range [0, 1))
        the lattice coupling starts from
        ``delta_i += s sign(y_i)`` on the full map and applies the offset
        to every case of a seeded pass except the exact top start of the
        down branch; each seeded result reports ``details["asymmetry"]``
        and a note. The default zero seed leaves the results unchanged.

    Returns
    -------
    SolverResult or list of SolverResult
        One result per condition, in the input order. In V2 the pressure
        sets the lift, and the strip wake losses give ``totals.CDp``. The
        moments hold the pressure part and the part of the strip
        profile-drag force.
        See ``details["strip_ibl"]`` for the stations of each strip and
        ``details["CD_friction"]`` for the separate friction estimate [-].
        If V2 fails to converge, every wing load is NaN: CL, CDi, CY,
        Cl, Cm, Cn, span efficiency, profile drag, total drag and the
        near-field and Trefftz diagnostics. Use the panel field for
        diagnosis only.
        The fields below describe V1. ``totals.CDp`` is the
        profile drag from the polars at the solved angles and ``totals.CDi``
        the induced drag. ``details`` holds ``delta`` [rad] and
        ``alpha_eff`` [rad] (the viscous section angle of each strip),
        ``alpha0_section`` [rad] and ``lift_slope_section`` [1/rad] (the
        section relation of the lattice), ``alpha0_thin_airfoil`` [rad]
        (the zero-lift angle of the thin-airfoil model of each strip; it
        differs from ``alpha0_section`` only on a vortex-lattice strip with
        a deflected control), ``strip_h_over_c`` [-],
        ``strip_circulation_lift`` (lattice models only: True on a strip
        whose residual reads the circulation lift of its polar),
        ``post_stall_strips``, ``strip_spike`` and ``strip_spike_strips``
        (lifting line only: True when the converged primary post-stall
        root has a one-strip stall region or a sharp turn of the strip
        angles, and the full-span strip indices at the centre of each
        spike; an alternative branch or an attached-flow result gives
        False and an empty list),
        ``outside_table_strips`` (the table holds an end value),
        ``polar_gap_strips`` (the read bridges a failed angle),
        ``polar_coverage`` (fractions of span and absolute lift [-] in
        ``held_span``, ``held_lift``, ``gap_span`` and ``gap_lift``),
        ``polar_extended`` (one dict for each live section polar that the
        coupling extended: ``polar`` name, ``Re`` [-] and the new knots
        ``new_alpha_deg`` [deg]; empty when no extension occurred),
        ``strip_flags`` (``"post-stall, non-unique"``,
        ``"outside polar table"`` or ``"attached"``), ``non_unique``,
        ``branches`` (when a post-stall case has more than one converged
        solution), ``factorized`` (True when this condition needed a new
        factorization) and ``factorization_count`` (the number of LU
        factorizations of the system matrix in the whole call).
        Two-variable results also give ``delta2`` [rad] (the linear
        camber-slope coefficient), ``cm_inviscid`` [-] (the finite-wing
        circulation moment), ``cm_expected`` and ``cm_viscous`` [-]
        (the equivalent section moment and its target), and ``cm_flap_offset``
        [-] (the mesh flap increment minus the thin-airfoil increment).
        For ``"moment_only"``, ``CDp`` and ``Cd_profile`` stay None. The
        convergence data refer to the panel solve. Instead of lift
        matching data, ``details`` gives the strip mask ``moment_applied``
        and the applied section increments ``delta_cm`` [-]. A skipped
        strip keeps its pressure moment. See ``strip_flags`` for the reason.
        For ``"fixed_lift"``, the same mask and increments apply. The
        couples take the swept-wing factors of
        :mod:`ventorum.aero.section_couple`, and ``delta_cm`` holds the
        applied increments.
        ``alpha_polar`` [rad] gives the polar angle at fixed lift
        (NaN if the inversion failed). The strip flag
        ``inverse unavailable`` indicates that the solver could not
        verify a rising root without evidence of stall.
        ``alpha_eff`` [rad] gives the
        one-variable polar angle. ``cm_section_inviscid`` [-] gives the
        equivalent static moment before the correction.

    Notes
    -----
    A sweep runs from the angle nearest to zero upward and from there
    downward. A primary solve uses the last converged primary corrections.
    A state that the coupling refuses for a correction of 90 deg or more is
    not converged, so it is not a start, a branch or the top of a hysteresis
    pass. An attached wing with a table that is too short is not refused.
    After a post-stall failure the lifting line first tries Newton
    from the polar crossings nearest zero lift. If necessary, it then
    uses stall tags to select a target crossing at each step (Wu,
    Gopalarathnam and Kim 2005, NASA NTRS 20050207439). It first tries the
    last clean corrections, including a restart. Both passes reject
    oscillating circulation, strip spikes and angles outside the polar.
    The result notes identify the successful method. See
    ``primary_iterations``, ``recovery_runs``, ``recovery_residual_histories``,
    ``rejected_sawtooth`` and ``rejected_spikes`` in ``details`` after a restart.
    A change of the post-stall mask between adjacent converged
    lifting-line results sets ``branch_change``. A restart also sets
    this flag if Newton
    continuation from a clean adjacent solution finds a different root.
    Prefer that root if it passes the same checks. See
    ``continuation_iterations`` and, on convergence, ``continuation_CL`` [-].
    A failed vortex-lattice solve with a strip past a stall restarts, unless
    it has an asymmetric seed or belongs to the descending pass of the
    hysteresis option. A failed 3D panel solve with a strip outside its polar
    table continues past the table ends. The result notes name the method
    that gave the result.
    The factorization is reused when the system matrix does not
    change between conditions (for example ``wake_alignment="body"`` out
    of ground effect). With the default free-stream wake the matrix
    depends on the angle of attack, so a sweep factorizes once per
    condition. The device selection of :mod:`ventorum.gpu` applies to
    the influence solve. The strip iteration and polar reads use the
    CPU. See ``details["dispatch"]`` for the device and the reason.

    On a fixed control point mesh, the viscous coupling uses the same
    points as the steady lattice. The section polar sets the lift law.
    The steady linear incidence correction would count the slope twice.

    The private keyword ``_state`` fills a dict with the converged coupling
    state of one condition (the gradient code passes one condition and reads
    it after the call, see :func:`_solve_condition`). A sequence of
    conditions, hysteresis or a nonzero ``asymmetric_seed`` raises
    ``ValueError``: the dict would hold the state of the last solved
    condition, not of each result, or the state of a seeded branch that the
    adjoint does not differentiate.

    For ``panel3d``, free-air conditions share the fixed panel wake and
    one body factorization. Strip lift comes from surface pressure. The
    section relation comes from a 2D Morino solve of the mesh section:
    the effective angle inverts its lift curve (the pitch curve in ground
    effect). It follows the attached branch to its first lift extremum.
    A polar without moment data leaves the strip pressure moment intact.
    The polar is read relative to the converged inviscid 2D
    section (Ventorum-2D on the same cut section with 128 chordwise panels
    per side): the target lift is ``cl_visc - cl_conv + cl_mesh`` at the
    viscous angle, so a polar equal to the converged inviscid section gives
    the inviscid 3D panel result at the same mesh. Ground ``auto`` uses
    a direct solve per configuration for lift matching. The coupling
    refuses explicit ``krylov``. The value of ``solve_count`` counts body
    solves before refinement. The value of ``solve_rhs_count`` counts
    their columns. The GPU solves all columns in one block.

    On a vortex-lattice strip with a deflected control the polar is read
    relative to its thin-airfoil model: the target lift is the polar lift
    minus ``lift_slope_section * (alpha0_section - alpha0_thin_airfoil)``.
    In the default model, a polar that follows thin-airfoil theory
    (slope 2 pi, Glauert flap shift) gives the inviscid vortex-lattice
    lift at the same chordwise panel count. With two variables, both
    polar reads include the zero-lift shift of both modes.

    The lattice compares circulation lift with circulation lift in free
    air and in ground effect. It uses ``Cl_circulation_data`` when the polar
    supplies it. Otherwise it uses ``Cl``. A ground polar without circulation
    data also gives a trust note. The thick-surface coupling uses ``Cl``.

    A strip steeper than :data:`STEEP_STRIP_LIMIT_DEG` to the ground plane
    (a fin) uses free-air section data, with a trust note. A steep strip
    whose polar is a table with a height axis raises ``ValueError``: give
    a free-air polar for its surface in the polar dict.
    """
    if isinstance(aircraft, Aircraft) and aircraft.bodies:
        raise ValidityError(
            "The viscous solver does not support slender bodies. Use the inviscid analysis (analyze), or remove the bodies."
        )
    if coupling == "v2_strip_ibl":
        warnings.warn("The V2 strip boundary-layer coupling is experimental. Check convergence and trust.",
                      RuntimeWarning, stacklevel=2)
    model_str = str(model).lower()
    if model_str not in ("vlm", "llt", "panel3d"):
        raise ValueError(f"model must be 'vlm', 'llt' or 'panel3d', got {model!r}.")
    if decambering not in ("one_variable", "two_variable", "moment_only", "fixed_lift"):
        raise ValueError("decambering must be 'one_variable', 'two_variable', 'moment_only' "
                         f"or 'fixed_lift', got {decambering!r}.")
    if decambering == "moment_only" and model_str != "panel3d":
        raise ValueError("The moment-only correction requires model='panel3d'.")
    if model_str == "panel3d" and decambering == "two_variable":
        raise ValueError("Two-variable decambering is not available for model='panel3d'.")
    if decambering == "two_variable" and (model_str == "llt" or settings.n_chord == 1):
        method = "model='llt'" if model_str == "llt" else "model='vlm', n_chord=1"
        raise InputError(
            f"Two-variable decambering requires a resolved chord. With {method}, a single bound vortex "
            "cannot give the section pitching moment about the quarter chord. Use decambering='one_variable' "
            "as in Mukherjee, Gopalarathnam and Kim (2003), or use model='vlm' with n_chord >= 2."
        )
    if not 0.0 < float(relaxation) <= 1.0:
        raise ValueError(f"relaxation must lie in (0, 1], got {relaxation}.")
    if not isinstance(hysteresis, (bool, np.bool_)):
        raise TypeError(f"hysteresis must be True or False, got {hysteresis!r}.")
    if hysteresis and (model_str == "panel3d" or coupling == "v2_strip_ibl"):
        raise ValueError("hysteresis is available only for the V1 lattice coupling (model 'vlm' or 'llt').")
    seed_value = check_asymmetric_seed(getattr(settings, "asymmetric_seed", 0.0))
    if seed_value > 0.0 and (model_str == "panel3d" or coupling == "v2_strip_ibl"):
        raise ValueError(
            "asymmetric_seed is supported only by the nonlinear lifting line and the V1 lattice coupling "
            "(model 'vlm' or 'llt')."
        )
    if int(max_iter) < 0:
        raise ValueError(f"max_iter must not be negative, got {max_iter}.")
    if not float(tol) > 0.0:
        raise ValueError(f"tol must be positive, got {tol}.")
    if coupling == "v2_strip_ibl":
        if model_str != "panel3d" or decambering != "one_variable":
            raise ValueError("V2 requires model='panel3d' with the default decambering setting.")
        from ventorum.viscous.strip_ibl import solve_strip_ibl

        return solve_strip_ibl(aircraft, conditions, settings, ncrit, xtr, max_iter, tol, relaxation)
    if coupling != "v1":
        raise ValueError(f"Unknown coupling {coupling!r}. Use 'v1' or 'v2_strip_ibl'.")
    if model_str == "panel3d":
        return _solve_panel_viscous(aircraft, conditions, settings, polars,
                                    int(max_iter), float(tol), float(relaxation),
                                    moment_only=decambering == "moment_only", fixed_lift=decambering == "fixed_lift")

    from ventorum.utils.validation import validate_solver_settings

    if seed_value > 0.0:
        probe = settings.clone()
        probe.asymmetric_seed = 0.0
        validate_solver_settings(probe)
    else:
        validate_solver_settings(settings)

    aircraft_obj = as_aircraft(aircraft)
    validate_aircraft(aircraft_obj)
    aircraft_obj.compute_reference_values()
    rp = aircraft_obj.moment_reference()
    main_surface = aircraft_obj.main_surface_index()

    is_seq = isinstance(conditions, Sequence) and not isinstance(conditions, (str, bytes))
    cond_list = list(conditions) if is_seq else [conditions]
    if not cond_list:
        return []
    if _state is not None and (len(cond_list) > 1 or hysteresis or seed_value > 0.0):
        reasons = []
        if len(cond_list) > 1:
            reasons.append(f"{len(cond_list)} conditions")
        if hysteresis:
            reasons.append("hysteresis")
        if seed_value > 0.0:
            reasons.append("asymmetric_seed")
        raise ValueError(
            "The private _state hook holds the coupling state of one unseeded condition "
            "without hysteresis. Got " + ", ".join(reasons) + ". Use one condition without "
            "hysteresis and with asymmetric_seed=0 (the gradient code does).")

    seed_on = seed_value > 0.0
    seed_rad = float(np.radians(seed_value)) if seed_on else 0.0
    if seed_on:
        sym_settings = settings.clone()
        sym_settings.asymmetric_seed = 0.0
        settings = settings.clone()
        settings.use_symmetry = False
        settings.asymmetric_seed = 0.0
    solver = make_solver("vlm" if model_str == "vlm" else "linear")
    resolver = _StripPolars(polars, aircraft_obj, coupled=True,
                            fixed_lift=decambering == "fixed_lift")
    fact = _Factorization()
    in_ground = any(c.h is not None for c in cond_list)
    warned: set[str] = set()
    results: list[SolverResult | None] = [None] * len(cond_list)
    alphas = np.array([float(c.alpha) for c in cond_list])
    up = [int(i) for i in np.argsort(alphas, kind="stable") if alphas[i] >= 0.0]
    down = [int(i) for i in np.argsort(-alphas, kind="stable") if alphas[i] < 0.0]
    seed_sign = None
    seed_n = 0
    seed_cache: dict[int, SolverResult] = {}
    if seed_on:
        seed_lattice = solver.build(aircraft_obj, settings, cond_list[0], None, rp)
        seed_sign = np.where(seed_lattice.qc_mid[:, 1] >= 0.0, 1.0, -1.0)
        seed_n = int(seed_lattice.n_strips)

    def report_seed(res: SolverResult, index: int) -> None:
        measure = _report_seed_asymmetry(res, seed_value)
        if not (res.converged and measure > _ASYMMETRIC_ROOT_LIMIT):
            return
        if index not in seed_cache:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                seed_cache[index] = _solve_with_memory_fallback(
                    solver, model_str, aircraft_obj, cond_list[index], sym_settings, resolver,
                    _Factorization(), rp, main_surface, None, int(max_iter), float(tol),
                    float(relaxation), set(), decambering == "two_variable", len(cond_list),
                    in_ground, None, None, decambering == "fixed_lift", lattice_restarts=False,
                )
        sym = seed_cache[index]
        if sym is None or not sym.converged or _seed_asymmetry_measure(sym) > _ASYMMETRIC_ROOT_LIMIT:
            return
        _apply_seed_branch_rule(res, sym)

    def run(order: list[int], start: np.ndarray | None, neighbour=None,
            out: list | None = None, state: dict | None = None, *,
            seed: bool = False, seed_first: bool = True, lattice_restarts: bool = True) -> np.ndarray | None:
        out = results if out is None else out
        # The down pass and a seeded solve do not restart. A restart would drop the seed.
        kept = {} if lattice_restarts and not seed_on else {"lattice_restarts": False}
        delta = start
        previous = None
        for k_pos, i in enumerate(order):
            # Keep the adjacent result for branch reporting, even if
            # only an older solution qualifies for a tagged start.
            if neighbour is not None and neighbour.converged and model_str == "llt" and _clean_restart_start(neighbour):
                previous = neighbour
            case_delta = delta
            if seed and seed_on and (seed_first or k_pos > 0):
                n = seed_n * (2 if decambering == "two_variable" else 1)
                base = np.zeros(n) if delta is None else np.asarray(delta, dtype=float).copy()
                base[:seed_n] += seed_rad * seed_sign
                case_delta = base
            res = _solve_with_memory_fallback(
                solver, model_str, aircraft_obj, cond_list[i], settings, resolver, fact, rp,
                main_surface, case_delta, int(max_iter), float(tol), float(relaxation), warned,
                decambering == "two_variable", len(cond_list), in_ground,
                previous, neighbour, decambering == "fixed_lift", state, **kept,
            )
            if seed_on:
                report_seed(res, i)
            out[i] = res
            neighbour = res
            # A restart must not change the root of a later condition
            # that converged from the last successful primary start.
            if res.converged and not res.details.get("recovery_runs"):
                delta = _independent(res)
        return delta

    try:
        first_up = run(up[:1], None, state=_state, seed=seed_on) if up else None
        first = results[up[0]] if up and results[up[0]].converged else None
        run(up[1:], first_up, first, state=_state, seed=seed_on)
        run(down, first_up, first, state=_state, seed=seed_on)
        if hysteresis and len(cond_list) > 1:
            # Down branch: every condition again, from the highest angle
            # downward, started from the result at the highest angle.
            order_desc = [int(i) for i in np.argsort(-alphas, kind="stable")]
            def starts_a_solve(r):
                # A lattice root from a restart does not start another solve.
                return r is not None and r.converged and not _from_lattice_restart(r)

            top_res = results[order_desc[0]]
            top_converged = starts_a_solve(top_res)
            start_res = top_res
            if not top_converged:
                start_res = None
                for i in order_desc:
                    r = results[i]
                    if starts_a_solve(r):
                        start_res = r
                        break
            seeded = start_res is not None
            down_results: list = [None] * len(cond_list)
            run(order_desc, _independent(start_res) if seeded else None,
                start_res if seeded else None, out=down_results,
                seed=seed_on, seed_first=not top_converged, lattice_restarts=False)
            _attach_hysteresis(results, down_results, "top" if top_converged else "cold")
    finally:
        if fact.device_matrix is not None:
            from ventorum.gpu import memory

            fact.device_matrix = fact.device_lu = None
            memory.trim()
    for res in results:
        for branch in res.details.get("branches", [res]):  # type: ignore[union-attr]
            branch.details["factorization_count"] = fact.count
    if hysteresis and len(cond_list) == 1:
        note = ("hysteresis: the option needs at least two conditions; with one condition "
                "no descending pass is solved.")
        for res in results:
            if res is None:
                continue
            notes = res.details.setdefault("notes", [])
            if note not in notes:
                notes.append(note)
            trust = getattr(res.totals, "trust", None)
            if trust is not None and note not in trust.warnings:
                trust.warnings.append(note)
    return results if is_seq else results[0]  # type: ignore[return-value]


def _independent(res: SolverResult) -> np.ndarray:
    """Return the corrections of the independent strips of a result."""
    lattice = res.details["lattice"]
    idx = np.flatnonzero(lattice.strip_is_right) if res.symmetry_used else slice(None)
    delta = np.asarray(res.details["delta"][idx], dtype=float)
    if "delta2" in res.details:
        return np.r_[delta, res.details["delta2"][idx]]
    return delta


def _hysteresis_clean_deg(angle_deg: float) -> float:
    """Return an angle [deg] rounded to remove the radian conversion noise."""
    return float(round(float(angle_deg), 12)) + 0.0


def _seed_asymmetry_measure(res: SolverResult) -> float:
    """Return max|G - G_mirror| / max|G| of a V1 result [-]."""
    gamma = np.asarray(res.details["gamma"], dtype=float)
    mirror = np.asarray(res.details["lattice"].panel_mirror, dtype=int)
    ok = mirror >= 0
    scale = float(np.max(np.abs(gamma))) if gamma.size else 0.0
    return 0.0 if scale == 0.0 or not np.any(ok) else float(
        np.max(np.abs(gamma[ok] - gamma[mirror[ok]])) / scale)


def _report_seed_asymmetry(res: SolverResult, seed_deg: float) -> float:
    """Record the asymmetry measure and the seed note on a V1 result; return the measure."""
    measure = _seed_asymmetry_measure(res)
    res.details["asymmetry"] = measure
    note = (
        f"Asymmetric seed s={seed_deg:g} deg: the start correction has a left-right part. The result asymmetry "
        f"max|G - G_mirror| / max|G| is {measure:.3g}. A seed selects a root; it cannot prove that no "
        "asymmetric root exists."
    )
    notes = res.details.setdefault("notes", [])
    if note not in notes:
        notes.append(note)
    trust = getattr(res.totals, "trust", None)
    if trust is not None and note not in trust.warnings:
        trust.warnings.append(note)
    return measure


def _old_branch_note(text: str) -> bool:
    """Return True for a branch evidence note that is consolidated on update."""
    return text.startswith(("Non-unique post-stall solution:", "Hysteresis:"))


def _branch_note_causes(note: str | None) -> list[str]:
    """Return the cause clauses of a consolidated branch note."""
    if not note:
        return []
    start = note.find("; ")
    end = note.find(". The steady solution")
    if start < 0 or end < 0 or end <= start:
        return []
    body = note[start + 2:end]
    return [part.strip().rstrip(".") for part in body.split("; ") if part.strip()]


def _set_branch_note(roots: list, note: str) -> None:
    """Keep one consolidated branch note on every root result."""
    for res in roots:
        notes = [n for n in res.details.get("notes", []) if not _old_branch_note(n)]
        notes.append(note)
        res.details["notes"] = notes
        trust = getattr(getattr(res, "totals", None), "trust", None)
        if trust is not None:
            trust.warnings[:] = [w for w in trust.warnings if not _old_branch_note(w)]
            if note not in trust.warnings:
                trust.warnings.append(note)


def _apply_seed_branch_rule(res: SolverResult, symmetric: SolverResult) -> None:
    """Add the symmetric root to the branch record and apply the V1 branch rule.

    The seeded result *res* and the unseeded *symmetric* root of the same
    condition are converged roots. Both go into ``details["branches"]`` when
    the symmetric root is new, every root gets the ``post_stall_branch`` cap,
    and one consolidated note with the full root count stays on every root.
    """
    tolerance = float(BRANCH_CL_DIFFERENCE)
    roots: list = list(res.details.get("branches", [res]))
    if not any(r is res for r in roots):
        roots.insert(0, res)
    old_note = next((n for n in res.details.get("notes", []) if _old_branch_note(n)), None)
    causes = _branch_note_causes(old_note)
    diff = {
        "CL": float(res.totals.CL) - float(symmetric.totals.CL),
        "CDi": float(res.totals.CDi) - float(symmetric.totals.CDi),
        "Cm": float(res.totals.Cm) - float(symmetric.totals.Cm),
    }
    seed_cause = (
        "Asymmetric seed: the seeded root and the symmetric root of the same condition both converged "
        f"(dCL = {diff['CL']:+.3g}, dCDi = {diff['CDi']:+.3g}, dCm = {diff['Cm']:+.3g})"
    )
    if not any(cause.startswith("Asymmetric seed: the seeded root") for cause in causes):
        causes.append(seed_cause)
    if not any(abs(float(symmetric.totals.CL) - float(root.totals.CL)) <= tolerance for root in roots):
        roots.append(symmetric)
    for root in roots:
        root.details["branches"] = roots
        totals = root.totals
        totals.trust = _apply_post_stall_branch_trust(
            totals.trust, float(totals.CL), float(totals.CDi), totals.CD_total)
    has_hysteresis = any(cause.startswith("Hysteresis:") for cause in causes)
    note = (
        f"Non-unique post-stall solution: {len(roots)} converged branches differ in CL by more than "
        f"{tolerance:g}; {'; '.join(causes)}. The steady solution is not unique at this angle; see "
        "details['branches']" + (" and details['hysteresis']." if has_hysteresis else ".")
    )
    _set_branch_note(roots, note)


def _attach_hysteresis(up_results: list, down_results: list, start: str = "top") -> None:
    """Add the down branch of a hysteresis pass to the results (in place).

    Each result, up and down, gets ``details["hysteresis"]`` with the common
    schema: ``branch``, ``other`` (the CL, CDi, Cm, convergence and angle
    [deg] of the other branch), ``difference`` (signed other minus this
    branch), ``differ``, ``tolerance``, ``range_deg`` (the lowest and highest
    differing angle [deg], or None), ``differing_deg`` (the list of differing
    angles [deg]), ``start`` (``"top"`` or ``"cold"``) and ``other_result``
    (the full other-branch result). A differing pair adds the down root to
    ``details["branches"]`` and applies ``post_stall_branch`` to both
    branches; the trust warning gets one consolidated note. The public loads
    do not change.

    Parameters
    ----------
    up_results : list of SolverResult
        Results of the first pass, in the input order.
    down_results : list of SolverResult or None
        Results of the descending pass, in the same order.
    start : str, optional
        ``"top"`` when the down branch started from the converged top
        result, else ``"cold"``.
    """
    pairs = [(up, down) for up, down in zip(up_results, down_results)
             if up is not None and down is not None]
    tolerance = float(BRANCH_CL_DIFFERENCE)
    angles = [_hysteresis_clean_deg(np.degrees(up.condition.alpha)) if up.condition is not None else float("nan")
              for up, _ in pairs]
    pair_data = []
    for up, down in pairs:
        diff = {
            "CL": float(down.totals.CL) - float(up.totals.CL),
            "CDi": float(down.totals.CDi) - float(up.totals.CDi),
            "Cm": float(down.totals.Cm) - float(up.totals.Cm),
        }
        # A restarted lattice root does not show the direction of the sweep: the range does not change with it.
        differ = bool(up.converged and down.converged and abs(diff["CL"]) > tolerance
                      and not _from_lattice_restart(up))
        pair_data.append((diff, differ))
    differing_angles = sorted({angles[j] for j in range(len(pairs)) if pair_data[j][1]})
    range_deg = [differing_angles[0], differing_angles[-1]] if differing_angles else None

    def _entry(branch: str, other: SolverResult, difference: dict, differs: bool, angle: float) -> dict:
        return {
            "branch": branch,
            "other": {
                "CL": float(other.totals.CL),
                "CDi": float(other.totals.CDi),
                "Cm": float(other.totals.Cm),
                "converged": bool(other.converged),
                "alpha_deg": angle,
            },
            "difference": {key: float(value) for key, value in difference.items()},
            "differ": differs,
            "tolerance": tolerance,
            "range_deg": None if range_deg is None else list(range_deg),
            "differing_deg": list(differing_angles),
            "start": start,
            "other_result": other,
        }

    for (up, down), angle, (diff, differ) in zip(pairs, angles, pair_data):
        up.details["hysteresis"] = _entry("up", down, diff, differ, angle)
        back = {key: -value for key, value in diff.items()}
        down.details["hysteresis"] = _entry("down", up, back, differ, angle)
        if differ:
            roots: list = list(up.details.get("branches", [up]))
            if not any(root is up for root in roots):
                roots.insert(0, up)
            if not any(abs(float(down.totals.CL) - float(q.totals.CL)) <= tolerance for q in roots):
                roots.append(down)
            for root in roots:
                root.details["branches"] = roots
                totals = root.totals
                totals.trust = _apply_post_stall_branch_trust(
                    totals.trust, float(totals.CL), float(totals.CDi), totals.CD_total)
            note = (
                f"Non-unique post-stall solution: {len(roots)} converged branches differ in CL by more than "
                f"{tolerance:g}; Hysteresis: the descending pass found a different converged "
                f"solution (dCL = {diff['CL']:+.3g}, dCDi = {diff['CDi']:+.3g}, dCm = {diff['Cm']:+.3g}). "
                "The steady solution is not unique at this angle; see details['branches'] and "
                "details['hysteresis']."
            )
            _set_branch_note(roots, note)


def _panel_residual(x, velocity0, dv, speed, incidence, weights, area,
                    zero, slope, polars, offset, up, lo, pressure, onset_sq=None, curves=None,
                    references=None, *, surface=None, past_end=None):
    """Return the coupled residual and its analytic Jacobian.

    Body velocities and their columns are in m/s; speed is in m/s. The
    first unknowns are strip angles [rad], followed by optional wake
    strengths [m^2/s]. Cl and the trailing-edge Cp jump are dimensionless.
    The chain rule uses dCp/dx = -2 V dot (dV/dx) / V_inf^2. With body
    rates, onset_sq holds the squared onset speed |V_k|^2 [m^2/s^2] of each
    panel and Cp = (|V_k|^2 - |V|^2) / V_inf^2 (see
    :func:`ventorum.panel3d.post.compute_surface_velocity_and_cp`); None
    means no rates.

    Without *curves*, the effective angle of a strip is ``zero + cl /
    slope`` [rad] (the section line) and the target lift is the polar lift
    ``cl_visc(alpha_v)``. *curves* gives the same-mesh 2D lift curve
    ``cl_mesh`` of each strip (the pitch curve with images, or the
    free-air curve of its cut section; ``ventorum.solvers.panel3d``), and
    *references* the converged inviscid 2D curve ``cl_conv`` of the same
    section (``_ConvergedSectionCurve``). The effective angle is then the
    angle at which ``cl_mesh`` has the lift ``cl``, and the target lift is
    the defect-corrected polar lift
    ``cl_visc(alpha_v) - cl_conv(alpha_v) + cl_mesh(alpha_v)``. The
    Jacobian uses ``dalpha_e / dcl = 1 / cl_mesh'(alpha_e)``.

    *past_end* holds the first and last angle [rad] of each polar table and a
    share [-] of the section correction ``cl_mesh - cl_conv``. Past an end of
    its table, a strip then has the correction of the end plus this share of
    its change from there (:func:`_continue_past_table_ends`). None keeps the
    full correction, and so does a share of 1.
    """
    ns = len(area)
    n = len(weights)
    if surface is not None:
        velocity, cp, cl, dc, jump_rows = surface.evaluate(x)
    else:
        velocity = velocity0 + np.einsum("ijk,k->ij", dv, x)
        if onset_sq is None:
            cp = 1 - np.sum(velocity**2, axis=1) / speed**2
        else:
            cp = (onset_sq - np.sum(velocity**2, axis=1)) / speed**2
        dcp = -2 * np.einsum("ij,ijk->ik", velocity, dv) / speed**2
        cl = (incidence @ (weights * cp[:n])) / area
        dc = (incidence @ (weights[:, None] * dcp[:n])) / area[:, None]
        if pressure:
            jump_rows = dcp[up] - dcp[lo]
    alpha_e = zero + cl / slope
    local_slope = np.asarray(slope, dtype=float).copy()
    outside = np.zeros(ns, dtype=bool)
    if curves is not None:
        for j, curve in enumerate(curves):
            if curve is not None:
                alpha_e[j], local_slope[j], outside[j] = curve.invert(cl[j], alpha_e[j], slope[j])
    alpha_v = alpha_e + x[:ns]
    clv = np.array([float(section_cl(p, a)) for p, a in zip(polars, alpha_v)])
    m = np.array([float(section_cl_slope(p, a)) for p, a in zip(polars, alpha_v)])
    target, target_slope = clv, m
    cl_mesh = cl_conv = None
    if references is not None:
        cl_mesh = np.array([curve.lift(a) for curve, a in zip(curves, alpha_v)])
        mesh_slope = np.array([curve.slope(a) for curve, a in zip(curves, alpha_v)])
        conv = np.array([reference.evaluate(a) for reference, a in zip(references, alpha_v)])
        cl_conv = conv[:, 0]
        target = clv - cl_conv + cl_mesh
        target_slope = m - conv[:, 1] + mesh_slope
        if past_end is not None:
            first, last, share = past_end
            end = np.clip(alpha_v, first, last)
            for j in np.flatnonzero(end != alpha_v):
                at_end = curves[j].lift(end[j]) - references[j].evaluate(end[j])[0]
                target[j] = clv[j] + at_end + share * (cl_mesh[j] - cl_conv[j] - at_end)
                target_slope[j] = m[j] + share * (mesh_slope[j] - conv[j, 1])
    residual = cl - target + offset
    # At the limit use the derivative on the constant side of the inverse.
    ratio = np.divide(target_slope, local_slope, out=np.zeros_like(local_slope), where=local_slope != 0)
    jac = (1 - ratio)[:, None] * dc
    jac[np.arange(ns), np.arange(ns)] -= target_slope
    jump = cp[up] - cp[lo]
    if pressure:
        residual = np.concatenate([residual, jump])
        jac = np.vstack([jac, jump_rows])
        dc = np.vstack([dc, jump_rows])
    return dict(r=residual, jac=jac, dc=dc, cl=cl, alpha_e=alpha_e, alpha_v=alpha_v, m=m,
                cp=cp, velocity=velocity, jump=jump, curve_outside=outside, local_slope=local_slope, cl_polar=clv,
                cl_mesh=cl_mesh, cl_conv=cl_conv)


#: Newton steps of one increment of :func:`_continue_past_table_ends` and its smallest increment of the share of
#: the section correction [-]. A failed increment is halved. Code settings.
_END_STEP_ITERATIONS = 8
_SMALLEST_END_STEP = 1.0 / 16.0


def _continue_past_table_ends(newton: Callable, evaluate: Callable, polars: Sequence[Any], size: int, budget: int):
    """Solve a failed panel coupling with strips past their polar tables by continuation.

    Past an end of its table, a strip holds the end lift of its polar. The
    section correction ``cl_mesh - cl_conv`` of the 3D panel method still
    changes with the angle, so the target lift of the strip can fall as its
    angle rises. The strip equations are then not monotone, and the slope of
    the target jumps at the table end. The line search of the Newton iteration can stop there at
    a minimum of the residual norm that is not a solution. This function
    continues (E. L. Allgower and K. Georg, *Numerical Continuation Methods*,
    Springer, 1990) in the share of the change of the correction past the end.
    A share of 0 holds the correction at its value at the end, so the target is
    flat there. A share of 1 is the equation. Each increment starts from the
    solution of the increment before, with the same line search. A failed
    increment is halved.

    Parameters
    ----------
    newton : callable
        ``newton(start, budget, residual)`` of the coupling.
    evaluate : callable
        ``evaluate(x, past_end=...)`` of the coupling (:func:`_panel_residual`).
    polars : sequence
        Polar of each solved strip.
    size : int
        Number of unknowns.
    budget : int
        Newton steps of all increments together.

    Returns
    -------
    state : dict or None
        The converged state at a share of 1, which solves the equations of the coupling, or None.
    steps : int
        Newton steps of all increments.
    history : list of float
        Largest residual of each step.
    """
    tables = [_polar_lift_table(p) for p in polars]
    first = np.array([-np.inf if t is None else t[0][0] for t in tables])
    last = np.array([np.inf if t is None else t[0][-1] for t in tables])

    def at(share: float) -> Callable:
        return evaluate if share == 1.0 else functools.partial(evaluate, past_end=(first, last, share))

    state = newton(np.zeros(size), budget, at(0.0))
    history = list(state["hist"])
    steps = len(history) - 1
    share, step = 0.0, 0.5
    while state["converged"] and share < 1.0 and steps < budget:
        target = min(1.0, share + step)
        trial = newton(state["x"], min(_END_STEP_ITERATIONS, budget - steps), at(target))
        history += trial["hist"]
        steps += len(trial["hist"]) - 1
        if trial["converged"]:
            state, share, step = trial, target, 2.0 * (target - share)
        else:
            step = 0.5 * (target - share)
            if step < _SMALLEST_END_STEP:
                break
    return (state if share == 1.0 and state["converged"] else None), steps, history


def _ground_curve_note(count: int, total: int) -> str:
    """Return the trust note for lift outside the attached section branch."""
    return (
        f"{count} of {total} strips have lift outside the attached branch of the 2D section curve. "
        "The inversion holds the angle at the first lift extremum. At ground contact it uses "
        "the last clear tangent or the section line if the tangent has no inverse."
    )


class _PanelCoupling:
    """Pressure-based strip correction and simultaneous pressure Kutta closure.

    The onset change is the linear transpiration equivalent of an angle
    reduction (Lighthill 1958). Source and doublet responses use the Morino
    system (Katz and Plotkin 2001). Wake shifts enforce the pressure Kutta
    condition of Kinnas and Hsin (1992). Use Ventorum's 3D extension of
    the edge potential of Bose (1994) and its side selection. All angles
    are in rad.
    """

    def __init__(self, polars, max_iter, tol, relaxation, *, moment_only=False, fixed_lift=False):
        self.polars = polars
        self.moment_only = moment_only
        self.fixed_lift = fixed_lift
        self.max_iter = max_iter
        self.tol = tol
        self.relaxation = relaxation
        self.states = {}
        self.previous = None
        self.first_positive = None
        self.negative_started = False
        self.last_factorization_count = 0
        self._polygon_cache = {}

    @staticmethod
    def _metadata_lattice(aircraft, settings):
        """Return the lattice of one chordwise panel that holds the strip metadata."""
        from ventorum.geometry import lattice_cache
        from ventorum.geometry.lattice import _build_lattice
        from ventorum.panel3d.mesh import CONTROL_TRANSITION, _active_controls, _transition_edge_lists

        metadata_settings = dataclasses.replace(settings, n_chord=1)
        chord_spacing = metadata_settings.chord_spacing
        # The strips of the panel mesh: each surface is one closed body with its own spacing.
        key = ("panel", *lattice_cache.lattice_key(aircraft, metadata_settings, "vlm", 1, chord_spacing))
        lattice = lattice_cache.get_or_build(key, lambda: _build_lattice(
            aircraft, metadata_settings, n_chord=1, chord_spacing=chord_spacing, match_joints=False,
        ))
        # Keep the cached section-mode lattice intact. Only the panel
        # metadata uses the sealed control transition of the thick mesh.
        field = {"hinge": np.full(lattice.n_strips, np.nan),
                 "hinge_x_c": np.full(lattice.n_strips, np.nan),
                 "strip_angle": np.zeros(lattice.n_strips)}
        for i, surf in enumerate(aircraft.surfaces):
            controls = _active_controls(surf)
            if not controls:
                continue
            ids = np.flatnonzero(lattice.strip_surface == i)
            n_span = len(ids) // 2 if surf.is_symmetric else len(ids)
            spacing = resolve_spacing(surf.spacing if surf.spacing is not None else settings.spacing, surf, "vlm")
            edges, _ = _surface_eta(surf, n_span, spacing)
            mid = 0.5 * (edges[:-1] + edges[1:])
            if surf.is_symmetric:
                eta = np.r_[mid[::-1], mid]
            elif getattr(surf, "mirror_y", False):
                eta = mid[::-1]
            else:
                eta = mid
            sections = _sorted_sections(surf)
            fr = [float(s.y_frac) for s in sections]
            chords = [float(s.chord) for s in sections]
            stations, entries, factors = _transition_edge_lists(
                surf, np.r_[0.0, eta, 1.0], controls,
                lambda e, fr=fr, chords=chords: float(np.interp(e, fr, chords)), CONTROL_TRANSITION,
            )
            for s, e in zip(ids, eta):
                k = int(np.argmin(np.abs(stations - e)))
                control = entries[k]
                if control is None:
                    continue
                sign = (-1.0 if not control.symmetric and
                        (getattr(surf, "mirror_y", False) or not lattice.strip_is_right[s]) else 1.0)
                field["hinge"][s] = field["hinge_x_c"][s] = control.hinge_x_c
                field["strip_angle"][s] = sign * control.deflection * factors[k]
        return dataclasses.replace(lattice, geom_cache={**lattice.geom_cache, "flap_field": field})

    @staticmethod
    def _strip_order(meta, n):
        """Return the permutation from the lattice strip order to the panel map order of one side.

        The panel map of one side runs from the root to the tip. The
        lattice strips of a one-sided ``mirror_y`` surface run from the tip
        to the root (y increasing, as on the left half of a symmetric
        surface). Thus strip k of such a surface has the map n - 1 - k.
        The other surfaces keep the order.
        """
        if meta.get("mirror_y", False):
            return np.arange(n)[::-1]
        return np.arange(n)

    def mirror_differs(self, aircraft, settings):
        """Return True when a strip and its mirror strip get different polar entries.

        The half mesh resolves the right strips only and mirrors their
        state, so the panel solver must use the full mesh in that case, as
        the lattice coupling does (:meth:`_StripPolars.mirror_differs`).
        The panel solver calls this before it chooses the mesh.
        """
        if not isinstance(self.polars, dict):
            return False
        lattice = self._metadata_lattice(aircraft, settings)
        return _StripPolars(self.polars, aircraft).mirror_differs(lattice)

    def prepare(self, solver, geometry, aircraft, settings, conditions):
        """Prepare strip metadata and 2D Morino references before assembly."""
        import scipy.sparse

        from ventorum.airfoil import airfoil
        from ventorum.panel3d.mesh import _refuse_jump_lines
        from ventorum.solvers.panel3d import SECTION_REFERENCE_PANELS, _build_geometry, _panel_section_lines

        _refuse_jump_lines(solver.mesh, "The viscous coupling")
        # The lattice supplies only section/polar metadata, never aerodynamic
        # loads or section slopes. Its strips have the same reporting stations.
        # Spanwise panel count of the error model: the smallest per-semi-span count of the surfaces, as
        # in the inviscid 3D panel solve.
        self.n_span = min(len(right) for right, _ in geometry.strip_maps)
        # The panel solver has checked this geometry and its own mesh rules.
        self.lattice = self._metadata_lattice(aircraft, settings)
        self.strips = (np.flatnonzero(self.lattice.strip_is_right) if solver.mesh.half
                       else np.arange(self.lattice.n_strips))
        self.maps = []
        areas = []
        widths = []
        for (right, left), meta in zip(geometry.strip_maps, geometry.geom_meta):
            order = self._strip_order(meta, len(right))
            self.maps.extend((left or []) + [right[k] for k in order])
            areas.extend(np.concatenate([meta["area"][::-1], meta["area"]])
                         if left is not None else np.asarray(meta["area"])[order])
            widths.extend(np.concatenate([meta["width"][::-1], meta["width"]])
                          if left is not None else np.asarray(meta["width"])[order])
        self.area = np.asarray(areas)
        self.width = self.full(np.asarray(widths))
        self.slope, self.zero, self.moment, self.curves = _panel_section_lines(
            geometry.mesh, self.maps, self.lattice, self.strips, curves=True,
        )
        self.geometry = geometry
        # The moment-only solve also uses the section coefficients in
        # the final loads. Keep the same 2D arithmetic as the direct source.
        self.resolver = _StripPolars(self.polars, aircraft, coupled=True,
                                     fixed_lift=self.fixed_lift)
        if self.moment_only:
            # Keep the native panel solve. No strip response or lift target is needed.
            return
        # The converged inviscid 2D reference: the same cut sections of a
        # mesh with SECTION_REFERENCE_PANELS cosine-spaced chordwise panels
        # (same spanwise mesh, controls and root treatment).
        section_coords = [[airfoil(sec.shape if sec.shape is not None else "0012").coords
                           for sec in s.sections] for s in aircraft.surfaces]
        fine = _build_geometry(aircraft, settings, section_coords, SECTION_REFERENCE_PANELS, "cosine",
                               solver.mesh.half, settings.panel_scale_root_thickness)
        self.reference_maps = [
            ids for (right, left), meta in zip(fine.strip_maps, fine.geom_meta)
            for ids in (left or []) + [right[k] for k in self._strip_order(meta, len(right))]
        ]
        self.reference_mesh = fine.mesh
        self.reference_memo = {}
        # No thin-airfoil flap offset: the converged and the same-mesh
        # references are both the flapped cut section, so a polar equal to
        # the converged flapped section is the identity. The vortex-lattice
        # coupling keeps its offset (its reference is the thin lattice).
        self.aircraft = aircraft
        row = np.repeat(np.arange(len(self.maps)), [len(ids) for ids in self.maps])
        col = np.concatenate(self.maps)
        self.incidence = scipy.sparse.csr_matrix(
            (np.ones(len(col)), (row, col)), shape=(len(self.maps), len(solver.centroids)),
        )
        self.owner = np.empty(len(col), dtype=int)
        self.owner[col] = row
        # Span axes of the reporting sections. A strip whose axis is not +y
        # (dihedral, fin) needs the y onset response of its panels.
        self.axes = _strip_span_axes(self.lattice, self.strips)
        self.lateral = bool(np.any(self.axes != np.array([0.0, 1.0, 0.0])))
        solver._set_viscous_strips(self.maps, lateral=self.lateral)
        solver._viscous_evaluator = self.evaluate

    def references(self, ground, uses_height, curves):
        """Return the converged inviscid 2D reference curve of each strip.

        A strip with images has the pitch curve of its converged cut section
        at the quarter-chord height of its same-mesh pitch curve [chord], also
        in free air when its polar belongs to a ground height;
        the other strips have the free-air curve. Equal sections share one
        curve for all conditions of the coupling.
        """
        from ventorum.solvers.panel3d import _ConvergedSectionCurve, _panel_section_polygons

        polygons = _panel_section_polygons(self.reference_mesh, self.reference_maps, self.lattice, self.strips,
                                           cache=self._polygon_cache)
        out = []
        for (coords, _), curve in zip(polygons, curves):
            # Only a pitch curve above a ground line has a height.
            height = getattr(curve, "height", None)
            key = (np.round(coords, 12).tobytes(), None if height is None else round(float(height), 12))
            if key not in self.reference_memo:
                self.reference_memo[key] = _ConvergedSectionCurve(coords, height)
            out.append(self.reference_memo[key])
        return out

    def full(self, values):
        """Expand independent values to public strip order (same units)."""
        values = np.asarray(values)
        result = np.empty((self.lattice.n_strips, *values.shape[1:]), dtype=values.dtype)
        result[self.strips] = values
        if len(self.strips) < self.lattice.n_strips:
            left = np.flatnonzero(~self.lattice.strip_is_right)
            result[left] = result[self.lattice.strip_mirror[left]]
        return result

    def _section_curves(self, ground, uses_height, direction):
        """Return the strip lift curves and moment quadratics with the polar ground model.

        *direction* is the unit onset [-], or that of each strip.
        """
        from ventorum.solvers.panel3d import _panel_section_lines

        polar_lines = _polar_ground_lines(self.lattice, "panel3d", direction, self.strips,
                                          self.resolver.last_polar_height)
        if np.any(uses_height) or polar_lines is not None:
            return _panel_section_lines(
                self.geometry.mesh, self.maps, self.lattice, self.strips, ground, uses_height, curves=True,
                cache=self._polygon_cache, polar_lines=polar_lines,
            )
        return self.slope, self.zero, self.moment, self.curves

    def evaluate(self, solver, cfg, condition):
        """Solve one condition with analytic Cp and strip-lift Jacobians."""
        from ventorum.panel3d.kutta import _EdgeGradient, _edge_gradient
        from ventorum.panel3d.post import (
            compute_surface_velocity_and_cp, integrate_forces_and_moments, surface_gradient,
        )
        from ventorum.panel3d.solver import PanelResult, _pressure_diagnostics

        ns = len(self.maps)
        n = len(solver.centroids)
        factorized = solver.factorization_count != self.last_factorization_count
        self.last_factorization_count = solver.factorization_count
        speed = float(condition.V_inf)
        coeffs = solver._condition_coeffs(condition)
        rated = has_rates(condition)
        strip_speed = None
        strip_onset = None
        if rated:
            strip_onset = solver._condition_velocity(condition, self.lattice.qc_mid[self.strips])
            strip_speed = np.linalg.norm(strip_onset, axis=1)
            u_strip = _section_onset_derivative(strip_onset / strip_speed[:, None], self.axes)
            lift_strip = u_strip / np.maximum(np.linalg.norm(u_strip, axis=1)[:, None], 1e-300)
            # _viscous_response uses V_inf; these directions give the local
            # onset derivative |U_qc| u_strip of the lattice coupling.
            response_direction = u_strip * (strip_speed / speed)[:, None]
        elif self.lateral:
            # Section onset change and section lift direction of each strip.
            u_strip = _section_onset_derivative(freestream_direction(condition.alpha, condition.beta), self.axes)
            norm = np.linalg.norm(u_strip, axis=1)
            lift_strip = u_strip / np.where(norm > 1e-12, norm, np.inf)[:, None]
            response_direction = u_strip
        else:
            u_strip = lift_strip = None
            response_direction = None
        surface = None
        up, lo = cfg.wake.wake_up, cfg.wake.wake_lo

        def expand(values):
            return np.tile(values, 2) if solver.mesh.half else values

        if solver.backend == "gpu":
            from ventorum.gpu.viscous_panel import PanelSurface

            surface = PanelSurface(solver, cfg, condition, coeffs, response_direction)
            grad0 = surface.grad0
            response = surface.response
            dv = None
        else:
            mu0 = cfg.unit_mu @ coeffs
            mu_full0 = solver._reconstruct_full_mu(cfg.unit_mu, coeffs)
            g = solver._viscous_response(cfg, condition, response_direction)
            gf = np.vstack([g, g]) if solver.mesh.half else g
            if solver.kutta == "pressure":
                z, zf, up, lo, expand = solver._viscous_pressure_response(cfg, coeffs)
            else:
                z, zf = np.zeros((n, 0)), np.zeros((len(mu_full0), 0))
            response = np.column_stack([g, z])
            response_full = np.column_stack([gf, zf])
            grad0 = surface_gradient(solver._grad_op, mu_full0)
            grad_response = surface_gradient(solver._grad_op, response_full)
        normal = solver._full_geom.normal
        onset = solver._condition_velocity(condition, solver._full_geom.centroid)
        pairs = None
        if solver.kutta == "pressure":
            morino, _ = compute_surface_velocity_and_cp(onset, normal, grad0, speed, rated)
            pairs = _edge_gradient(
                solver._full_mesh, solver._full_geom, cfg.full_wake, expand(np.arange(len(up))),
                morino, onset, rated,
            )
            if pairs is None:
                return solver._pressure_refusal(condition)
        edge = pairs if isinstance(pairs, _EdgeGradient) else None
        if edge is not None:
            # The angle columns change the doublets but have no direct
            # wake jump. Only the last columns carry a unit wake shift.
            edge.apply(grad0, np.zeros(len(up)))
            if surface is None:
                edge.apply(grad_response, np.eye(len(up), response.shape[1], k=ns))
        velocity0, _ = compute_surface_velocity_and_cp(onset, normal, grad0, speed, rated)
        owners = np.tile(self.owner, 2) if solver.mesh.half else self.owner
        if self.lateral or rated:
            onset_delta = -speed * response_direction[owners]
            if solver.mesh.half:
                # The mirrored panels have the mirrored onset change.
                onset_delta[n:, 1] *= -1.0
            tangential = onset_delta - np.sum(normal * onset_delta, axis=1)[:, None] * normal
            # Strip lift along the section lift direction: in the section
            # plane, normal to the in-plane onset (the 2D section reference).
            if self.lateral:
                weights = -solver.areas * np.sum(solver.normals * lift_strip[self.owner], axis=1)
            else:
                lift_axis = np.array([-np.sin(condition.alpha), 0, np.cos(condition.alpha)])
                weights = -solver.areas * (solver.normals @ lift_axis)
            source_rate = speed * np.sum(solver.normals * response_direction[self.owner], axis=1)
        else:
            ua = np.cos(condition.beta) * np.array([-np.sin(condition.alpha), 0, np.cos(condition.alpha)])
            onset_delta = -speed * ua
            tangential = onset_delta - (normal @ onset_delta)[:, None] * normal
            lift_axis = np.array([-np.sin(condition.alpha), 0, np.cos(condition.alpha)])
            weights = -solver.areas * (solver.normals @ lift_axis)
            source_rate = speed * (solver.normals @ ua)
        onset_sq = np.sum(onset**2, axis=1) if rated else None
        ground = None if cfg.ground is None else GroundPlane(*cfg.ground)
        polars, uses_height, h_over_c = self.resolver.resolve(
            self.lattice, self.strips, condition, ground, speed=strip_speed, preserve_missing_cm=True,
        )
        fallback = [note for note in (self.resolver.fallback_note(self.lattice, self.strips),
                                      self.resolver.steep_note(), self.resolver.height_note(),
                                      self.resolver.zero_moment_note(self.lattice, self.strips)) if note is not None]
        direction = freestream_direction(condition.alpha, condition.beta) if strip_onset is None else (
            strip_onset / strip_speed[:, None])
        slope, zero, moment, curves = self._section_curves(ground, uses_height, direction)
        # Every strip has the flapped cut section as its converged and
        # same-mesh reference: the flap offset is zero (see prepare).
        offset = np.zeros_like(slope)
        references = self.references(ground, uses_height, curves)
        # Cp stays on q_inf. Strip Cl uses the local onset dynamic pressure,
        # as in the public panel strip result and the lattice coupling.
        residual_area = self.area if strip_speed is None else self.area * (strip_speed / speed)**2
        if surface is not None:
            dv_target = surface.prepare(velocity0, owners, tangential, edge, weights, residual_area, onset_sq)
        else:
            dv = np.negative(grad_response, out=grad_response)
            dv[np.arange(len(owners)), :, owners] += tangential
            if edge is not None:
                dv_target = dv[edge.target[:len(up)]]

        device_options = {} if surface is None else {"surface": surface}

        def evaluate(x, past_end=None):
            kept = {} if past_end is None else {"past_end": past_end}  # The continuation only.
            return _panel_residual(x, velocity0, dv, speed, self.incidence, weights, residual_area,
                                   zero, slope, polars, offset, up, lo, solver.kutta == "pressure",
                                   onset_sq, curves, references, **device_options, **kept)

        def newton(start, budget=None, residual=evaluate):
            x = start.copy()
            state = residual(x)
            hist = [float(np.max(np.abs(state["r"])))]
            target_tol = min(self.tol, 1e-9) if solver.kutta == "pressure" else self.tol
            for _ in range(self.max_iter if budget is None else budget):
                if hist[-1] < target_tol:
                    break
                accepted = False
                rhs = state["r"]
                if edge is not None:
                    # Both Newton matrices have the same pressure rows.
                    # Keep the actual Cp jump for the search and stopping test.
                    jump, rows = edge.outflow_step(
                        state["velocity"], dv_target, speed, state["jump"], state["jac"][ns:],
                    )
                    rhs = np.concatenate([rhs[:ns], jump])
                    state["jac"][ns:] = state["dc"][ns:] = rows
                for matrix in (state["jac"], state["dc"]):
                    try:
                        step = self.relaxation * np.linalg.solve(matrix, -rhs)
                    except np.linalg.LinAlgError:
                        continue
                    if not np.all(np.isfinite(step)):
                        continue
                    f0 = float(state["r"] @ state["r"])
                    lam = 1.0
                    while lam >= 1 / 1024:
                        trial = residual(x + lam * step)
                        if float(trial["r"] @ trial["r"]) <= (1 - 1e-4 * lam) * f0:
                            x += lam * step
                            state = trial
                            accepted = True
                            break
                        lam *= 0.5
                    if accepted:
                        break
                if not accepted:
                    break
                hist.append(float(np.max(np.abs(state["r"]))))
            state.update(x=x, hist=hist, converged=hist[-1] < self.tol and (
                solver.kutta != "pressure" or np.max(np.abs(state["jump"])) < 1e-8))
            state.update(section_slope=slope, section_zero=zero, section_moment=moment)
            return state

        def panel_result(state):
            if surface is None:
                mu = mu0 + response @ state["x"]
                muf = mu_full0 + response_full @ state["x"]
            else:
                mu, muf = surface.doublets(state["x"])
            force = integrate_forces_and_moments(
                state["cp"], solver._full_geom.area, normal, solver._moment_points,
                condition, solver.S_ref, solver.b_ref, solver.c_ref, solver.ref_point,
            )
            wake = muf[cfg.full_wake.wake_up] - muf[cfg.full_wake.wake_lo]
            diagnostics = {}
            if pairs is not None:
                wake += expand(state["x"][ns:])
                panel_cp = state["cp"]
                if edge is not None:
                    # Keep the incidence change and the original kinematic
                    # term when measuring the ordinary panel-gradient jump.
                    plain = surface_gradient(solver._grad_op, muf)
                    plain -= tangential * state["x"][owners, None]
                    _, panel_cp = compute_surface_velocity_and_cp(onset, normal, plain, speed, rated)
                diagnostics = _pressure_diagnostics(pairs, panel_cp, state["velocity"])
            sigma = solver._unit_sigma @ coeffs + source_rate * state["x"][:ns][self.owner]
            # Trefftz drag, yawing moment (stability axes) and side force (wind
            # axes) of the coupled wake, with the rules of the inviscid solve.
            cdi, cn_trefftz, cy_farfield = solver._trefftz_pair(cfg, muf, condition, coeffs, wake_gamma=wake)
            return PanelResult(
                CL=force["CL"], CD_pressure=force["CD_pressure"], CY=force["CY"],
                Cl=force["Cl"], Cm=force["Cm"], Cn=force["Cn"],
                CDi_trefftz=cdi, Cn_trefftz=cn_trefftz, CY_farfield=cy_farfield,
                cp=state["cp"][:n], mu=mu, sigma=sigma, velocity=state["velocity"][:n],
                condition=condition, kutta=solver.kutta,
                kutta_iters=state.get("primary_iterations", len(state["hist"]) - 1),
                kutta_residual=float(np.max(np.abs(state["jump"]))), kutta_converged=state["converged"],
                mu_w=wake[:len(cfg.wake.wake_up)],
                **diagnostics,
            )

        def branch_seed(state, sign):
            seed = state["x"].copy()
            for j, polar in enumerate(polars):
                negative = state["alpha_v"][j] < 0.0
                extremum = _alpha_cl_extremum(polar, negative=negative)
                direction = -sign if negative else sign
                if extremum is not None:
                    shift = extremum + direction * np.radians(STALL_START_MARGIN_DEG) - state["alpha_v"][j]
                    seed[j] += max(0, shift) if direction == 1 else min(0, shift)
            return seed

        start = np.zeros(response.shape[1])
        if condition.alpha < 0 and not self.negative_started:
            self.previous = self.first_positive
            self.negative_started = True
        if self.previous is not None:
            start[:ns] = self.previous
        primary = newton(start)
        if self.resolver.extend(polars, primary["alpha_v"]):
            primary = newton(start)
        extended = list(self.resolver.last_extended)
        # A sharp polar turnover can stop a mixed attached/stalled start
        # at a local residual minimum. Reuse the V1 branch seeds within
        # the remaining primary iteration budget. Failed attempts are
        # never reported as branches.
        used = len(primary["hist"]) - 1
        recovery_runs = 0
        recovery_histories = []
        if not primary["converged"] and np.any(primary["m"] <= 0):
            for sign in (1, -1):
                if used >= self.max_iter:
                    break
                recovered = newton(branch_seed(primary, sign), self.max_iter - used)
                recovery_histories.append(recovered["hist"].copy())
                recovery_runs += 1
                used += len(recovered["hist"]) - 1
                if recovered["converged"]:
                    primary = recovered
                    break
        # A failed solve with strips past their polar tables continues from a flat target past the table ends.
        if not primary["converged"] and np.any(_strip_stall_state(polars, primary["alpha_v"], primary["m"])[1]):
            continued, steps, history = _continue_past_table_ends(
                newton, evaluate, polars, response.shape[1], self.max_iter)
            recovery_histories.append(history)
            recovery_runs += 1
            used += steps
            if continued is not None:
                primary = continued
                primary["continuation"] = True
        primary["recovery_runs"] = recovery_runs
        primary["recovery_residual_histories"] = recovery_histories
        primary["primary_iterations"] = used
        primary["factorized"] = factorized
        if pairs is not None:
            residual = float(np.max(np.abs(primary["jump"])))
            if not residual < 1e-8:
                return solver._pressure_refusal(condition, used, residual)

        def refused(sol: dict) -> bool:
            # The correction limit applies to a final state only.
            delta = sol["x"][:ns]
            if not np.any(np.abs(delta) >= _CORRECTION_LIMIT):
                return False
            _, outside = _strip_stall_state(polars, sol["alpha_v"], sol["m"])
            past = _past_lift_peak(polars, sol["alpha_v"], sol["m"], zero)
            return _refuse_large_correction(sol, self.full(delta), self.full(past), self.full(outside),
                                            self.width, [s.strips for s in self.lattice.surfaces])

        refused(primary)
        primary["panel"] = panel_result(primary)
        branches = []
        branch_runs = 0
        if primary["converged"]:
            if not primary.get("continuation"):
                # A continuation does not change the start of a later angle of a sweep.
                self.previous = primary["x"][:ns].copy()
                if condition.alpha >= 0 and self.first_positive is None:
                    self.first_positive = self.previous.copy()
            if np.any(_strip_stall_state(polars, primary["alpha_v"], primary["m"])[0]):
                for sign in (1, -1):
                    seed = branch_seed(primary, sign)
                    branch_runs += 1
                    other = newton(seed)
                    if other["converged"] and not refused(other):
                        other["panel"] = panel_result(other)
                        if all(abs(other["panel"].CL - s["panel"].CL) > BRANCH_CL_DIFFERENCE
                               for s in [primary, *branches]):
                            branches.append(other)
        self.states[id(condition)] = (primary, branches, polars, offset, h_over_c, branch_runs, fallback,
                                      uses_height)
        for state in [primary, *branches]:
            if self.fixed_lift:
                # A sweep can resolve another set of polars before finish_result.
                state["components"] = self.resolver.last_components
                state["invalid_cm"] = self.resolver.last_invalid_cm
            state["gap_note"] = self.resolver.gap_note(state["alpha_v"])
            state["gap"] = self.resolver.gap_flags(state["alpha_v"])
            state["two_flags"], state["two_unreliable"] = self.resolver.two_solution_flags(state["alpha_v"])
            state["two_note"] = self.resolver.two_solution_note(state["alpha_v"], self.full)
            state["extended"] = extended
            if state["converged"]:
                wrong = _wrong_held_lift(state, polars, residual_area * self.axes[:, 1], state["x"][:ns], state["panel"].CL,
                                         (2 if solver.mesh.half else 1) / solver.S_ref, self.full)
                if wrong is not None:
                    state["short_table"] = wrong
            state.pop("jac")
            state.pop("dc")
        return primary["panel"]

    def _finish_moment_only(self, result, solver, aircraft):
        """Add the section couple at the inviscid angle [rad].

        Adapt Düssler and Palacios (2024, Eqs. 11, 12 and 15) to a
        thick wing. Invert the same-mesh lift curve in place of the
        thin-airfoil line. Their Eq. 15 adds the full polar moment.
        Here, subtract the 2D inviscid moment already in the pressure
        loads, as in the one-variable panel correction. This
        subtraction is a Ventorum step. No improvement against
        reference data is shown yet.
        """
        from ventorum.solvers.panel3d import _ground_of, _section_moment

        condition = result.condition
        ground = _ground_of(condition, None, solver.ref_point)
        speed = None
        q_ratio = 1.0
        direction = freestream_direction(condition.alpha, condition.beta)
        if has_rates(condition):
            onset = solver._condition_velocity(condition, self.lattice.qc_mid)
            speeds = np.linalg.norm(onset, axis=1)
            speed = speeds[self.strips]
            direction = onset[self.strips] / speed[:, None]
            q_ratio = (speeds / condition.V_inf)**2
        polars, uses_height, heights = self.resolver.resolve(
            self.lattice, self.strips, condition, ground, speed=speed, preserve_missing_cm=True,
        )
        slope, zero, moment, curves = self._section_curves(ground, uses_height, direction)
        cl = np.concatenate([sw.Cl for sw in result.spanwise])
        alpha = zero + cl[self.strips] / slope
        outside_curve = np.zeros(len(alpha), dtype=bool)
        for i, curve in enumerate(curves):
            alpha[i], _, outside_curve[i] = curve.invert(cl[self.strips[i]], alpha[i], slope[i])

        self.resolver.extend(polars, alpha)
        angles = alpha
        gap = self.resolver.gap_flags(alpha)
        m = np.array([float(section_cl_slope(p, a)) if not g else np.nan
                      for p, a, g in zip(polars, alpha, gap)])
        stalled, outside = _strip_stall_state(polars, alpha, m)
        flags = _moment_flags(polars, stalled, outside, gap)
        flags = np.where(outside_curve, "outside attached section curve", flags)
        if result.details["panel_result"].reverse_flow_strips:
            flags[:] = "reverse flow at trailing edge"
        applied = flags == FLAG_ATTACHED
        inv = np.array([_section_moment(coeff, a) for coeff, a in zip(moment, alpha)])
        increment = np.zeros_like(inv)
        for i in np.flatnonzero(applied):
            increment[i] = float(section_cm(polars[i], angles[i])) - inv[i]
        # The increment at zero lift takes the sweep factor (ventorum.aero.section_couple).
        inv0 = np.array([_section_moment(coeff, a) for coeff, a in zip(moment, zero)])
        increment0 = np.where(applied, zero_lift_couple(polars, zero) - inv0, 0.0)

        area = self.full(self.area)
        # The onset of each strip [m/s or -]: the speed ratio of the couple does not read its size.
        couple_onset = onset if has_rates(condition) else freestream_direction(condition.alpha, condition.beta)
        coefficient = section_plane_couple(self.lattice, couple_onset, self.full(increment), self.full(increment0))
        axes, along = _couple_directions(self.lattice, couple_onset,
                                         _strip_span_axes(self.lattice, np.arange(len(cl))))
        delta_cm = coefficient * along
        pressure_cm = np.concatenate([sw.Cm_section for sw in result.spanwise])
        effective = self.full(alpha)
        for surf, sw in zip(self.lattice.surfaces, result.spanwise):
            sw.Cm_section = sw.Cm_section + delta_cm[surf.strips]
            geometric = sw.alpha_i + sw.alpha_eff
            sw.alpha_eff = effective[surf.strips]
            sw.alpha_i = geometric - sw.alpha_eff
        # Cm_section uses the chord at the reporting station. On a curved
        # planform this can differ from the mean of the edge chords.
        chord = np.concatenate([sw.chord for sw in result.spanwise])
        _apply_couple(result, aircraft, area, chord, axes, q_ratio, coefficient)

        held = self.full(outside)
        gaps = self.full(gap) & ~held
        result.solver_type = "viscous_panel3d"
        result.details.update(
            decambering="moment_only",
            delta=np.zeros_like(cl), alpha_eff=effective,
            lift_slope_section=self.full(slope), alpha0_section=self.full(zero),
            cl_inviscid=cl, strip_area=area, strip_h_over_c=self.full(heights),
            cm_section_inviscid=self.full(inv), cm_section_pressure=pressure_cm,
            delta_cm=delta_cm, moment_applied=self.full(applied), strip_flags=list(self.full(flags)),
            outside_table_strips=held, polar_gap_strips=gaps, post_stall_strips=self.full(stalled),
            post_stall=bool(np.any(stalled)), polar_extended=self.resolver.last_extended,
            polar_coverage=strip_coverage(self.width, result.spanwise, held, gaps),
            factorization_count=solver.factorization_count,
        )
        # Retain the inviscid trust assessment for the unchanged forces.
        result.totals.trust.warnings.append(
            "Moment-only correction. The pressure loads are inviscid. "
            "The trust score does not assess the polar moment. Profile drag is absent."
        )
        notes = [self.resolver.fallback_note(self.lattice, self.strips), self.resolver.steep_note(),
                 self.resolver.height_note(), self.resolver.zero_moment_note(self.lattice, self.strips)]
        if not np.all(applied):
            reasons = ", ".join(np.unique(flags[~applied]))
            notes.append(f"Kept the pressure moment on {np.count_nonzero(~self.full(applied))} "
                         f"of {len(cl)} strips ({reasons}).")
        for note in notes:
            if note:
                result.details["notes"].append(note)
                result.totals.trust.warnings.append(note)

    def finish_result(self, result, solver, geometry, aircraft, main_n_span, h_min_over_c, te_clearance,
                      thick_wing=None):
        """Add polar drag, the lumped moment correction, and branch reports.

        *thick_wing* holds the data of a thick main wing and its mean
        clearance [m] near the ground (:mod:`ventorum.core._thick_wing`), or None.
        """
        from ventorum.solvers.panel3d import _max_onset_speed, _spanwise_results_batch

        if result.details["panel_result"].kutta_error:
            result.solver_type = "viscous_panel3d"
            # A refused pressure solve has no strip solution.
            result.details.update(polar_coverage=None, outside_table_strips=None, polar_gap_strips=None,
                                  polar_extended=None)
            if self.fixed_lift:
                result.details.update(decambering="fixed_lift", moment_applied=None, alpha_polar=None, delta_cm=None)
            return
        if self.moment_only:
            self._finish_moment_only(result, solver, aircraft)
            return
        (primary, branches, polars, offset, heights, branch_runs, fallback,
         uses_height) = self.states[id(result.condition)]
        for note in fallback:
            if note not in result.details["notes"]:
                result.details["notes"].append(note)
        area = self.full(self.area)
        chord = self.lattice.chord
        axis = np.cross(self.lattice.normal, self.lattice.chord_dir)
        q_ratio = np.ones_like(chord)
        profile_direction = freestream_direction(result.condition.alpha, result.condition.beta)
        if has_rates(result.condition):
            onset = solver._condition_velocity(result.condition, self.lattice.qc_mid)
            speed = np.linalg.norm(onset, axis=1)
            q_ratio = (speed / result.condition.V_inf)**2
            profile_direction = onset / speed[:, None]

        def finish(res, state):
            slope, zero = state["section_slope"], state["section_zero"]
            alpha_e = state["alpha_e"]
            co, si = np.cos(alpha_e), np.sin(alpha_e)
            cm_inv = np.sum(state["section_moment"] * np.column_stack([np.ones_like(co), co**2, co * si, si**2]), axis=1)
            stall_post, stall_outside = _strip_stall_state(polars, state["alpha_v"], state["m"])
            if self.fixed_lift:
                cl = np.concatenate([sw.Cl for sw in res.spanwise])
                angles, flags, increment = _fixed_lift_read(
                    polars, state["components"], cl[self.strips], state["alpha_v"], np.zeros_like(stall_post),
                    cm_inv, stall_post, stall_outside, state["gap"], invalid_cm=state["invalid_cm"],
                    curve_outside=state["curve_outside"],
                    reverse=res.details["panel_result"].reverse_flow_strips,
                )
                delta_cm = self.full(increment)
                measured = flags == FLAG_ATTACHED
            else:
                # Without a measured moment, keep the full pressure moment.
                measured = np.array([not (isinstance(p, TabulatedAirfoil) and p.Cm_data is None) for p in polars])
                cm_visc = np.array([
                    float(section_cm(p, a)) if known else inv
                    for p, a, inv, known in zip(polars, state["alpha_v"], cm_inv, measured)
                ])
                delta_cm = self.full(cm_visc - cm_inv)
            # The increment at zero lift takes the sweep factor (ventorum.aero.section_couple).
            co0, si0 = np.cos(zero), np.sin(zero)
            inv0 = np.sum(state["section_moment"] * np.column_stack([np.ones_like(co0), co0**2, co0 * si0, si0**2]), axis=1)
            couple_onset = (solver._condition_velocity(res.condition, self.lattice.qc_mid) if has_rates(res.condition)
                            else freestream_direction(res.condition.alpha, res.condition.beta))
            coefficient = section_plane_couple(self.lattice, couple_onset, delta_cm,
                                               self.full(np.where(measured, zero_lift_couple(polars, zero) - inv0, 0.0)))
            couple_axes, along = _couple_directions(self.lattice, couple_onset, axis)
            delta_cm = coefficient * along
            cd = np.array([float(section_cd(p, a)) for p, a in zip(polars, state["alpha_v"])])
            pressure_cm = np.concatenate([sw.Cm_section.copy() for sw in res.spanwise])
            cd_full = self.full(cd)
            av = self.full(state["alpha_v"])
            for surf, sw in zip(self.lattice.surfaces, res.spanwise):
                ids = surf.strips
                # Cm_section is the moment about the strip span axis, so the
                # section increment adds directly (also on fins and dihedral).
                sw.Cm_section = sw.Cm_section + delta_cm[ids]
                alpha_geo = sw.alpha_i + sw.alpha_eff
                sw.alpha_eff = av[ids]
                sw.alpha_i = alpha_geo - sw.alpha_eff
                sw.Cd_profile = np.array(cd_full[ids], dtype=float)
            moment = np.sum((area * chord * coefficient * q_ratio)[:, None] * couple_axes, axis=0) / aircraft.S_ref
            # Profile drag at each strip quarter chord follows the free
            # stream without rates, and the local onset with rates, as in
            # the lattice loads (Katz and Plotkin 2001, chapter 12).
            # Its moment r x F about the moment
            # reference point is added in full. Units: m^2 per unit q,
            # divided by S_ref below.
            drag_dir = freestream_direction(res.condition.alpha, res.condition.beta)
            profile_force = (area * cd_full * q_ratio)[:, None] * profile_direction
            arm = self.lattice.qc_mid - np.asarray(solver.ref_point, dtype=float)[None, :]
            moment = moment + np.sum(np.cross(arm, profile_force), axis=0) / aircraft.S_ref
            res.totals.Cl -= moment[0] / aircraft.b_ref
            res.totals.Cm += moment[1] / aircraft.c_ref
            res.totals.Cn -= moment[2] / aircraft.b_ref
            res.totals.CDp = (float(area @ cd_full / aircraft.S_ref) if not has_rates(res.condition)
                              else float(np.sum(profile_force @ drag_dir) / aircraft.S_ref))
            if has_rates(res.condition):
                # A drag force along the local onset can also have lift
                # and side-force components in the aircraft wind axes.
                lift_axis = np.array([-np.sin(res.condition.alpha), 0.0, np.cos(res.condition.alpha)])
                side_axis = np.cross(lift_axis, drag_dir)
                res.totals.CL += float(np.sum(profile_force @ lift_axis) / aircraft.S_ref)
                res.totals.CY += float(np.sum(profile_force @ side_axis) / aircraft.S_ref)
            res.totals.CD_total = res.totals.CDi + res.totals.CDp
            res.totals.e = (res.totals.CL**2 / (np.pi * res.totals.AR * res.totals.CDi)
                            if res.totals.CDi > 1e-12 else float("nan"))
            res.solver_type = "viscous_panel3d"
            res.converged = state["converged"]
            res.iterations = state.get("primary_iterations", len(state["hist"]) - 1)
            res.residual_history = state["hist"].copy()
            held = self.full(stall_outside)
            gap = self.full(state["gap"]) & ~held
            two_flags = np.asarray(self.full(state["two_flags"]), dtype=bool)
            two_unreliable = np.asarray(self.full(state["two_unreliable"]), dtype=bool)
            coverage = strip_coverage(self.width, res.spanwise, held, gap,
                                      extra={"two": two_unreliable} if two_unreliable.any() else None)
            if np.any(held | gap):
                res.details["notes"].append(polar_coverage_note(coverage))
            if state["gap_note"] is not None:
                res.details["notes"].append(state["gap_note"])
            if state["two_note"] is not None:
                res.details["notes"].append(state["two_note"])
            if state["extended"]:
                res.details["notes"].append(extension_note(state["extended"]))
            if "short_table" in state:
                res.details["notes"].append(_short_table_note(state["short_table"]))
            res.details.update(
                delta=self.full(state["x"][:len(self.maps)]), alpha_eff=av,
                alpha0_section=self.full(zero), lift_slope_section=self.full(slope),
                alpha0_thin_airfoil=self.full(zero - offset / slope),
                cl_inviscid=self.full(state["cl"]), cl_viscous=self.full(state["cl"] - state["r"][:len(self.maps)] + offset),
                cl_polar=self.full(state["cl_polar"]), cl_section_mesh=self.full(state["cl_mesh"]),
                cl_section_converged=self.full(state["cl_conv"]),
                flap_offset=self.full(offset), strip_area=area, strip_h_over_c=self.full(heights),
                cd_profile=cd_full,
                cm_section_inviscid=self.full(cm_inv), cm_section_pressure=pressure_cm,
                trailing_edge_pressure_jump=state["jump"].copy(),
                post_stall=bool(np.any(stall_post)), post_stall_strips=self.full(stall_post),
                outside_table_strips=held, polar_gap_strips=gap, polar_coverage=coverage,
                **({"two_solution_strips": two_flags, "two_solution_unreliable_strips": two_unreliable}
                   if two_flags.any() else {}),
                polar_extended=state["extended"],
                strip_flags=list(self.full(_strip_flag_names(stall_post, stall_outside))),
                non_unique=bool(branches), branch_search_runs=branch_runs,
                recovery_runs=state.get("recovery_runs", 0),
                recovery_residual_histories=state.get("recovery_residual_histories", []),
                factorized=state.get("factorized", False),
                factorization_count=solver.factorization_count, solve_count=solver._viscous_solve_count,
                solve_rhs_count=solver._viscous_rhs_count,
                viscous_iterations=res.iterations, viscous_residual_history=res.residual_history.copy(),
            )
            outside = np.count_nonzero(state["curve_outside"])
            if outside:
                res.details["notes"].append(_ground_curve_note(outside, len(self.maps)))
            if state.get("continuation"):
                res.details["notes"].append(
                    "The panel coupling converged with a continuation past the ends of the polar tables. "
                    "The angles of neighbouring strips can differ much. Extend the polar tables to contain the angles "
                    "of all strips.")
            if not res.converged:
                note = _not_converged_note(state, self.max_iter, self.tol)
                # A state that the correction limit refuses closes the strip equations: it has a solution.
                if np.any(held) and not state.get("large_correction", {}).get("closed"):
                    note += (f" {np.count_nonzero(held)} of {held.size} strips are outside their polar table. Past a "
                             "table end, the target lift of a strip can fall as its angle rises, and the strip "
                             "equations can then have no solution. Extend the polar table to contain the angles "
                             "of all strips.")
                res.details["notes"].append(note)
            if branches:
                res.details["notes"].append("Non-unique post-stall solution; see details['branches'].")
            limits = polar_limits(list(self.full(np.asarray(polars, dtype=object))))
            stats = polar_stats(limits, self.full(state["cl"]), av)
            if stats is not None:
                stats["coverage"] = coverage
                if state.get("continuation"):  # A root from the continuation past the table ends.
                    past = _past_lift_peak(polars, state["alpha_v"], state["m"], zero)
                    _count_lift_peaks(stats, np.asarray(self.full(past), dtype=bool), self.full(state["cl"]))
                if state["two_note"] is not None:
                    # The trust rules read the flag from the polar record.
                    stats["two_solution"] = {"hard_span": coverage.get("two_span", 0.0),
                                             "hard_lift": coverage.get("two_lift", 0.0),
                                             "flagged_reads": int(two_flags.sum()),
                                             "note": state["two_note"]}
            # The public trust entry does not take these three inputs.
            private_inputs = {}
            if "short_table" in state:
                private_inputs["short_table"] = True
            if np.any(uses_height):
                private_inputs["uses_height"] = uses_height
            if thick_wing is not None:
                wing, clearance = thick_wing
                on = _thick_wing.on_main_wing(wing, self.lattice.strip_surface)
                share = float(np.average(~self.full(uses_height)[on], weights=area[on]))
                thick = _thick_wing.case(wing, clearance, res.totals.CL, aircraft.S_ref, share)
                if thick is not None:
                    private_inputs["thick_wing"] = thick
            evaluate = _evaluate_aerodynamic_trust_case if private_inputs else evaluate_aerodynamic_trust
            res.totals.trust = evaluate(
                AR=self.lattice.geom_cache["main_aspect_ratio"], condition=res.condition, spanwise_list=res.spanwise,
                CL=res.totals.CL, CDi=res.totals.CDi, CD_total=res.totals.CD_total,
                converged=res.converged, n_panels=main_n_span,
                solver_type=res.solver_type,
                n_chord=res.details["panel"]["n_chord"], mesh_stats=geometry.mesh_stats,
                h_over_c=h_min_over_c,
                te_clearance=te_clearance,
                notes=res.details["notes"], CD_nearfield=res.totals.CDi_nearfield,
                polar=stats,
                float32_residuals=res.details["dispatch"]["float64_relative_residuals"],
                post_stall_branch=bool(branches), n_span=self.n_span,
                reverse_flow_strips=res.details["panel_result"].reverse_flow_strips,
                # Near-field and far-field side force, as in the lattice coupling
                # (no near-field Cn in stability axes there either).
                CY=res.totals.CY, CY_farfield=res.totals.CY_farfield, Cn_trefftz=res.totals.Cn_trefftz,
                local_speed_max=_max_onset_speed(res.condition, solver),
                CDp=res.totals.CDp, Cl=res.totals.Cl, Cm=res.totals.Cm, Cn=res.totals.Cn,
                **private_inputs,
            )
            if self.fixed_lift:
                _record_fixed_lift(res, self.full(angles), self.full(flags), delta_cm)
            return res

        branch_results = []
        for branch in branches:
            panel = branch["panel"]
            totals = dataclasses.replace(result.totals, CL=panel.CL, CDi=panel.CDi_trefftz,
                                          Cm=panel.Cm, Cl=panel.Cl, Cn=panel.Cn, CY=panel.CY,
                                          CDi_nearfield=panel.CD_pressure, Cn_trefftz=panel.Cn_trefftz,
                                          CY_farfield=panel.CY_farfield)
            sw = _spanwise_results_batch(solver, [panel], [result.condition], geometry.strip_maps, geometry.geom_meta)[0]
            details = {**result.details, "panel_result": panel, "cp": panel.cp, "panel_cp": panel.cp,
                       "notes": list(result.details["notes"])}
            if panel.trust_note:
                notes = details["notes"]
                notes[notes.index(primary["panel"].trust_note)] = panel.trust_note
            branch_results.append(finish(dataclasses.replace(result, totals=totals, spanwise=sw, details=details), branch))
        finish(result, primary)
        if branch_results:
            result.details["branches"] = [result, *branch_results]


def _solve_panel_viscous(aircraft, conditions, settings, polars, max_iter, tol, relaxation, *,
                         moment_only=False, fixed_lift=False):
    """Dispatch the panel coupling with one LU per configuration."""
    from ventorum import gpu

    if settings.panel_estimate_mesh_error:
        raise ValueError(
            "panel_estimate_mesh_error is not supported with the viscous panel coupling; "
            "run the mesh study inviscid"
        )
    backend = str(settings.panel_backend).lower()
    if backend == "gpu" and not (gpu.available() and gpu.has_kernels("panel3d")):
        raise ValueError("Select a CPU panel backend. The GPU panel pipeline is unavailable.")
    if settings.panel_ground_solver == "krylov":
        raise ValueError("Viscous panel coupling needs one direct LU per configuration; Krylov is not supported.")
    # The moment-only option keeps the float32 limit of the inviscid panel solve.
    floor = FLOAT32_RESIDUAL_WARNING if moment_only else REFINEMENT_FLOOR_PANEL
    single = isinstance(conditions, FlightCondition)
    conds = [conditions] if single else list(conditions)
    if not conds:
        return []
    coupling = _PanelCoupling(polars, max_iter, tol, relaxation, moment_only=moment_only, fixed_lift=fixed_lift)
    solver = make_solver("panel3d")
    solver._viscous_coupling = coupling
    up = sorted((i for i, c in enumerate(conds) if c.alpha >= 0), key=lambda i: conds[i].alpha)
    down = sorted((i for i, c in enumerate(conds) if c.alpha < 0), key=lambda i: -conds[i].alpha)
    order = up + down
    solved = solver.solve(aircraft, [conds[i] for i in order], settings)
    results = [None] * len(conds)
    for i, result in zip(order, solved):
        for branch in result.details.get("branches", [result]):
            _record_refinement(branch, branch.details["dispatch"].get("refinement_residual"), floor)
        results[i] = result
    return results[0] if single else results
