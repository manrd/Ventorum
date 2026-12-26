# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""
Validity checks and trust score for a solution.

The score (0 to 1) of the lifting line (``linear``, ``nonlinear``,
``fourier``), the vortex lattice (``vlm``) and the 3D panel method
(``panel3d``) comes from a calibrated error model: a fitted prediction of the
result error from the geometry and the mesh (see :func:`predicted_error` and
the notes of the ``ERROR_*`` constants). The rating is the error band of the
prediction. Envelope rules for conditions where the method in use is known
to be weak add penalties; these rules are caps on the score (they are not
calibrated):

* All methods are inviscid and incompressible. The lifting line and the
  vortex lattice use thin-wing theory. The 3D panel method models the
  section thickness. In ground effect, viscous effects (and thickness
  effects for the thin-wing methods) grow when the gap is small compared
  with the chord; the limits below are stated in h/c.
* With tabulated section polars, the stall limits come from each polar
  (the lift and the angle of its first real lift maximum from zero lift,
  see :func:`_stall_point`), and a section angle outside the table (where
  the end values are used) lowers the score.
* Sideslip above 5 deg in magnitude limits the score. The calibration
  excludes side force, roll, yaw and their derivatives, even at zero
  sideslip. See :func:`_sideslip_outcome`. A 3D panel body alone has no
  sideslip rule: the body incidence rule counts beta.
* A wing of low aspect ratio at a high angle of attack can get vortex lift
  from its side edges or leading edges. Potential flow omits this lift.
  E. C. Polhamus, "A concept of the vortex lift of sharp-edge delta wings
  based on a leading-edge-suction analogy", NASA TN D-3767, 1966;
  J. E. Lamar, "Extension of leading-edge-suction analogy to wings with
  separated flow around the side edges at subsonic speeds", NASA TR R-428,
  1974.
* The 3D panel method (``panel3d``) adds mesh rules: the panel shape and
  validity, and the near-field/far-field drag difference. A mesh-error
  study of the method calibrated their thresholds (see
  :func:`panel3d_mesh_checks` and the ``PANEL3D_*`` constants). The
  error model rates the chordwise and spanwise panel counts.

The uncertainty values (``uncertainty_CL`` and the others) are heuristic
bands. They are NOT calibrated against experimental data. Do not use them as
error bars in a report.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from types import MappingProxyType as _MappingProxyType

from ventorum.core import _thick_wing
from ventorum.core.constants import (
    A_SL,
    MACH_LIMIT_INCOMPRESSIBLE,
    MACH_LIMIT_REFUSED,
    MACH_SPEED_TOLERANCE,
    RHO_SL,
)

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from typing import Any

    from ventorum.aero.system import GroundPlane
    from ventorum.geometry.lattice import _OpenSlit, VortexLattice
    from ventorum.panel3d.mesh import PanelMesh

from ventorum.core.datatypes import (
    TRUST_RATING_ORDER,
    DiscretizedSurface,
    FlightCondition,
    LiftingSurface,
    SpanwiseResult,
    TabulatedAirfoil,
    TrustScore,
)

LIFTING_LINE_SOLVERS = ("linear", "linear_llt", "llt", "nonlinear", "fourier")

#: Section point for numerical lifting lines when the caller gives no rule.
DEFAULT_LLT_SECTION_POINT = "weissinger"

#: Quarter-chord sweep [deg] above which a surface needs the Weissinger
#: correction. The uncorrected line is not mesh convergent with sweep. Drift grows
#: with the sweep angle. Below this angle the drift of the induced drag
#: factor over an eightfold strip refinement is small compared with the
#: difference between the lifting line and the vortex lattice on a
#: straight wing (``tests/test_swept_llt.py`` checks this).
LLT_MESH_SWEEP_DEG = 1.0

#: Largest absolute quarter-chord sweep [deg] in the strip refinement checks.
_LLT_VERIFIED_SWEEP_DEG = 45.0
_SWEEP_ROUND_OFF_DEG = np.degrees(1e-12)

# ISA constants for the speed of sound from the air density.
_ISA_T0 = 288.15                 # Sea-level temperature [K]
_ISA_RHO_TROPOPAUSE = 0.36392    # Density at 11 000 m [kg/m^3]
_ISA_T_TROPOPAUSE = 216.65       # Temperature at and above 11 000 m [K]
_ISA_DENSITY_EXPONENT = 4.25588  # rho/rho0 = (T/T0)^4.25588 in the troposphere
_GAMMA_R_AIR = 1.4 * 287.05287   # Ratio of specific heats times the gas constant of air [J/(kg K)]

#: Threshold for the trailing-edge clearance trust warning on Trefftz CDi [-].
_CDI_TE_CLEARANCE = 0.15

#: Limit on either clearance ratio for quantitative use of drag [-].
_DRAG_CLEARANCE_LIMIT = 0.10

#: Largest change of the strip lift between neighbouring strips of a mean-line lattice before the
#: conditioning warning [-]. Converged cambered wings stay below about 0.25 (NACA 2412 to 6409).
_MEAN_LINE_STRIP_JUMP = 0.3

#: If two neighbours differ by more than twice the warning scale,
#: at least one differs from their mean by more than that scale [-].
_UNRELIABLE_STRIP_JUMP = 2.0 * _MEAN_LINE_STRIP_JUMP

#: Estimate of the 1-norm condition number of the system matrix [-] above which the result
#: gets a trust warning (``SolverSettings.report_condition``) and the VLM rating
#: becomes UNRELIABLE. The relative error
#: of a solution of a linear system is bounded by about ``kappa * u`` (N. J. Higham, Accuracy and
#: Stability of Numerical Algorithms, 2nd ed., SIAM, 2002, chapter 7: the forward error of a
#: backward-stable solve), with ``u = 1.1e-16`` the unit round-off of float64. Above 1e10 the bound is 1e-6: about 10
#: of the 16 significant float64 digits of the circulation can be lost, and about 6 remain.
CONDITION_NUMBER_WARNING = 1.0e10

#: Largest float64 relative residual ``||b - A64 x|| / ||b||`` [-] of a unit solution of the float32
#: GPU 3D panel solve without a trust warning (``details["dispatch"]["float64_relative_residuals"]``).
#: The relative residual bounds the normwise backward error of the solution (Higham, 2002, chapter 7):
#: the float32 solution is the exact solution of a system whose matrix and right-hand side differ by
#: about this relative amount. Measured values are 2.6e-7 to 1.65e-5 (free air and ground effect,
#: up to 3660 panels); the float32 round-off alone gives about 1e-7 per entry. The same limit applies
#: in free air and in ground effect (no penalty, a warning only).
FLOAT32_RESIDUAL_WARNING = 1.0e-4

#: Smallest run of consecutive sign changes of the strip-to-strip step of the spanwise
#: circulation that the rule ``numerical`` flags as a saw-tooth [-]. A load feature one strip
#: wide (a narrow control, a gap between controls, the root joint) gives at most two
#: consecutive sign changes; a saw-tooth (odd-even oscillation of neighbouring strips) gives more.
#: The steps near a side edge of a control do not count (see
#: :func:`ventorum.geometry.lattice.control_edge_steps`).
_SAW_TOOTH_RUN = 3

#: Numerical-health penalty [-] of a saw-tooth in the spanwise circulation:
#: the rule ``numerical`` adds it when a surface has at least
#: :data:`_SAW_TOOTH_RUN` consecutive sign changes of the strip-to-strip step.
#: A code setting, not calibrated.
_SAW_TOOTH_PENALTY = 0.40

#: Numerical-health penalty [-] of a strip spike in the converged primary
#: post-stall root of the viscous lifting line: the rule ``numerical`` adds
#: it when the strip angles have a sharp turn or a one-strip stall region (see
#: :func:`ventorum.viscous.alpha_correction._strip_spike_strips`). The value
#: is the same as :data:`_SAW_TOOTH_PENALTY`. These two numerical indicators
#: are independent and their penalties add. A code setting, not calibrated.
_STRIP_SPIKE_PENALTY = _SAW_TOOTH_PENALTY

#: Cap penalty [-] of a viscous coupling whose section polar table is too short:
#: tip strips hold an end value and need a correction of 90 deg or more (see
#: :func:`ventorum.viscous.alpha_correction._refuse_large_correction`), or the
#: strips outside the table make the lift wrong (see
#: :func:`ventorum.viscous.alpha_correction._wrong_held_lift`). These
#: strips also get the penalty 0.30 of a held end value (``polar_range``). The
#: score is thus at most 0.35 and the rating is UNRELIABLE (owner rule). The
#: value is below :data:`NONCONVERGENCE_PENALTY`: the same state does not get a
#: better score when the coupling refuses it. A code setting, not calibrated.
_SHORT_TABLE_PENALTY = 0.35

#: Limits of the rule for a wake over the surface that sheds it
#: (:func:`_inflow_wake_load`). An inflow strip lets the stream in through its
#: trailing edge, so its free-stream wake lies over the surface. The flow
#: equations do not determine the circulation of such strips
#: (docs/theory/vortex_lattice.md, "Wake outflow in sideslip"). The limit of
#: their largest circulation, as a fraction of the largest one of the outflow
#: strips [-], is at least the first value. It is the second value times the
#: elliptic loading at the inner end of the inflow strips where that is more:
#: with a large part of the span on the inflow edge, a high circulation is
#: normal there. It is at most the third value. The fourth value is the limit of
#: the wake lift of the inflow strips as a fraction of that of the outflow
#: strips [-]. Past a limit the rating is UNRELIABLE. The limits come from a
#: comparison with lattices without these wakes. They do not separate all cases:
#: some results with a lift error above 15 % stay within the limits, most often
#: for a wing with winglets, and a few results with an error below 5 % are past
#: them. Code settings, not from a source.
_INFLOW_CIRCULATION_LIMIT = 0.64
_INFLOW_ELLIPTIC_LIMIT = 1.53
_INFLOW_CIRCULATION_MAX = 1.1
_INFLOW_LIFT_LIMIT = 0.15
#: The rating is at most LOW above this fraction of the circulation limit [-],
#: and when the inflow strips have more than this share of the span [-] (a
#: straight, strongly swept part of the trailing edge is an inflow edge).
_INFLOW_LOW_FRACTION = 2.0 / 3.0
_INFLOW_SPAN_LIMIT = 0.25
#: Largest circulation [-] of a sheet, as a fraction of the largest one of the
#: case, below which the rule does not act: a surface without load.
_INFLOW_LOAD_FLOOR = 0.05
#: Cap penalty [-] of a result past the limits. The score is at most 0.35, so the
#: rating is UNRELIABLE. A code setting, not calibrated.
_INFLOW_WAKE_PENALTY = 0.65

#: Thresholds of the low-aspect-ratio vortex-lift rule (vortex lattice).
LOW_AR_SIDE_EDGE_AR = 2.0
LOW_AR_SIDE_EDGE_ALPHA_DEG = 10.0

#: Largest aspect ratio in the rectangular wing tests of M. P. Fink and
#: J. L. Lastinger (NASA TN D-926, 1961, Figs. 5 and 6). The pitch note
#: uses the existing high incidence and strong ground effect limits.
_GROUND_PITCH_MAX_AR = 6.0

#: Near-field and far-field lateral comparison: relative limit [-] and the
#: absolute floors of CY and Cn [-]. A warning needs both limits passed.
NEAR_FAR_RELATIVE = 0.05
NEAR_FAR_FLOOR_CY = 0.001
NEAR_FAR_FLOOR_CN = 0.0002

#: Mesh-adequacy thresholds of the 3D panel method (Ventorum-3DP).
#:
#: These thresholds were calibrated by a mesh-error study of the method. Wings
#: of different aspect ratio, taper, sweep, dihedral, section (symmetric and
#: cambered), ground clearance and flap deflection were solved on a grid of
#: chordwise and spanwise panel counts with the default spacings. The error of
#: each mesh is the relative difference of CL and of the Trefftz-plane CDi from
#: a reference value: the Richardson extrapolation of separate chordwise and
#: spanwise refinements (``ventorum.panel3d.convergence.order_and_extrapolation``),
#: checked on a sphere and an ellipsoid against the exact solutions
#: (``ventorum.reference.analytic3d``). Each indicator below was compared with
#: that error:
#:
#: * A *warning* threshold marks the meshes with an error above 2 % in CL or
#:   4 % in CDi. A *strong* threshold marks an error above 5 % in CL or 10 % in
#:   CDi. The CDi limits are twice the CL limits because the induced drag goes
#:   with the square of the lift: one circulation error gives about twice the
#:   relative error in CDi.
#: * The chordwise panel count and the near-field/far-field drag difference
#:   predicted the error. The largest panel aspect ratio and the largest
#:   skew did not: on a normal wing mesh they come from the trailing-edge
#:   base panels, the tip caps, the triangles at the edges of a control
#:   surface and the short panels of the cosine spacing, not from a mesh
#:   error. The shape rules therefore use the median panel. At a fixed
#:   chordwise count, a large median aspect ratio means few spanwise strips
#:   and a larger error, so the aspect-ratio limit is a calibrated warning
#:   that adds to the drag rule. The skew limit and the warp limit were not
#:   calibrated: the median skew of the study meshes stayed well below the
#:   limit (the swept wing had the largest), and no study mesh had warped
#:   panels.
#: * Panels that are not convex (a folded strip) gave results with no value.
#:
#: Recalibration: solve the same kind of wing set on a grid of panel counts,
#: compute the reference values in the same way, and set each threshold to
#: the value that best separates the meshes above the error limit from the
#: meshes below it (the largest balanced accuracy; on a flat optimum, a
#: round value inside it). Keep the error limits of the two levels, so that
#: the meaning of a warning does not change.
PANEL3D_ASPECT_RATIO_PERCENTILE = 50.0
PANEL3D_MAX_ASPECT_RATIO = 30.0
PANEL3D_SKEW_PERCENTILE = 50.0
PANEL3D_MAX_SKEW = 0.85
PANEL3D_MAX_WARP = 0.10
PANEL3D_PENALTY_ASPECT_RATIO = 0.15
PANEL3D_PENALTY_SKEW = 0.20
PANEL3D_PENALTY_WARP = 0.20
PANEL3D_PENALTY_WATERTIGHT = 0.35
PANEL3D_PENALTY_NONCONVEX = 0.60

#: Limit [-] of the leading-edge offset across half of a swept root strip,
#: in root nose radii (:func:`panel3d_root_nose_offset`). A Ventorum choice
#: from uniform-span NACA 0012 and 0006 wings at 30 and 45 deg sweep and
#: 6 deg incidence, with 36 and 72 chord panels. With the original node
#: reconstruction, at a ratio up to 4.9 the
#: first root nose panels had Cp of 0.28 or more. At 5.6 the Cp dropped
#: on some meshes, and at 7.2 and above every mesh had a false suction peak.
PANEL3D_ROOT_NOSE_OFFSET_RATIO = 5.0

#: Discretization-error indicators of the 3D panel method (calibrated as
#: above). Near-field pressure drag against far-field Trefftz induced drag:
#: relative difference ``|CD_nearfield - CDi| / |CDi|`` of the warning and of
#: the strong warning, and the absolute floor of the difference [-] below
#: which the rule does not act (at zero lift both drags are zero). Chordwise
#: panel count per surface: the smallest count without a warning and without
#: a strong warning [-]. The penalty of the worse of the two indicators is
#: the factor ``mesh_resolution``.
PANEL3D_DRAG_WARN_REL = 0.15
PANEL3D_DRAG_STRONG_REL = 0.45
PANEL3D_DRAG_ABSOLUTE_FLOOR = 0.0005
PANEL3D_N_CHORD_WARN = 28
PANEL3D_N_CHORD_STRONG = 14
PANEL3D_PENALTY_RESOLUTION_WARN = 0.20
PANEL3D_PENALTY_RESOLUTION_STRONG = 0.40

#: Body panel budget of the 3D panel method with slender bodies [-] and
#: bodies per body [-]: one body mesh has at most 2000 panels (the full
#: body mesh), a configuration above 8000 solved panels gets a trust
#: warning, and a configuration above 10000 solved panels is refused. The
#: body mesh defaults (32 rings by 32 circumferential panels) give 1280
#: panels for the spheroid.
PANEL3D_BODY_PANEL_CAP = 2000
PANEL3D_TOTAL_PANEL_WARN = 8000
PANEL3D_TOTAL_PANEL_CAP = 10000

#: Penalty [-] of the factor ``body_resolution`` of the count rule: a body
#: mesh entry without a volume error (a direct call of the mesh checks with
#: hand-made statistics) below the default counts of
#: :data:`ventorum.panel3d.body_mesh.BODY_N_RINGS` and
#: :data:`ventorum.panel3d.body_mesh.BODY_N_CIRC`. The same value as the
#: warning level of the wing mesh resolution, a cap rule not calibrated. The
#: 3D panel solver gives the volume error of each body mesh, so its results
#: use the graded rule of ``_PANEL3D_BODY_VOLUME_FACTOR``.
PANEL3D_PENALTY_BODY_RESOLUTION = PANEL3D_PENALTY_RESOLUTION_WARN

#: Volume factor [-] of the graded body mesh rule, by body profile
#: (:attr:`ventorum.bodies.SlenderBody.profile`). The predicted Munk moment
#: error of a body mesh is the factor of its profile times the absolute error
#: of the enclosed volume of the mesh against the exact body volume, which
#: the 3D panel solver computes for each body mesh. A linear body (straight
#: lines between stations) has a second part for its corners
#: (``_PANEL3D_BODY_CORNER_ERROR``). The penalty of the factor
#: ``body_resolution`` is one minus :func:`error_score` of that predicted
#: error (the largest over the bodies), so the rating follows the error bands
#: of the trust score. The factor of a spheroid is the 90th percentile of the
#: ratio of the Munk moment error to the volume error of three spheroids (the
#: percentile of the factors k of the calibrated error model), rounded up to
#: 0.05: validation/panel3d_body_mesh.py --volume-table measures it (exact Lamb
#: Munk moment, counts from the refusal limits of 4 rings and 16
#: circumferential panels to 40 x 40).
_PANEL3D_BODY_VOLUME_FACTOR = _MappingProxyType({"linear": 1.25, "spheroid": 1.25})

#: Corner part of the graded body mesh rule: the predicted Munk moment error
#: [-] for each unit of ``corner_sum`` of the mesh
#: (:func:`ventorum.panel3d.body_mesh._body_corners`). The sum follows the
#: turn of each convex corner, the section there and the axial length of the
#: panel rings near it: a corner of 45 deg at the largest section of a slender
#: body with rings of one diameter is one unit. A short body has a small Munk
#: moment, so the same corner counts more there. The volume error of a linear
#: body follows from the circumferential count only, so it cannot show the error
#: at a corner or the error of few axial intervals.
#: validation/panel3d_body_mesh.py --corner-table measures 23 round bodies with
#: corners of 11 to 59 deg, at 4 to 34 axial intervals, against an independent
#: Munk moment. It derives this value and the volume factor of a linear body
#: together: the pair with the largest number of meshes in the band of their
#: error, minus two times the number of meshes in a better band. The same
#: option checks the pair on other bodies.
_PANEL3D_BODY_CORNER_ERROR = 0.08

#: Levels [-] of the pressure force check of a 3D panel result with a body
#: alone, by body profile (:attr:`ventorum.bodies.SlenderBody.profile`). A
#: closed body without a wake has no pressure force in steady potential flow
#: (d'Alembert), so the check measures the near-field pressure drag (minus
#: the far-field Trefftz induced drag, zero without a wake) on q times the
#: largest section area of the bodies, not on the user's reference area. A
#: force above the level gives the strong penalty of the factor
#: ``mesh_resolution``. validation/panel3d_body_mesh.py --force-table measures
#: the forces and checks the levels:
#:
#: * A spheroid mesh is the same at the nose and at the tail, so a correct
#:   solution has no force in free air. Near the ground it has a small one. The
#:   level is the largest one measured at gaps of 0.05 and 0.3 diameters, rounded
#:   up to 0.01. In a smaller gap to the ground or to a second body, a correct
#:   solution on a coarse mesh can have a larger force. The level is below the
#:   force of a solution with an error of 5 % in the Munk moment from wrong
#:   sources on one half of the body (up to a fineness of 8 at 4 deg). An error
#:   that is the same at the nose and at the tail gives no force: the check
#:   cannot see it.
#: * A linear body (straight lines between stations) has corners at its
#:   stations. The panels resolve the flow at a corner only slowly, so a
#:   correct solution has a corner force. It changes sign with the mesh and
#:   grows with the square of the corner. The value ``linear`` is the level at a
#:   largest convex corner of ``_PANEL3D_BODY_FORCE_CORNER_DEG``, and
#:   ``concave`` that at a largest concave corner of this size (the start of a
#:   flare, the end of a rear step). Both grow with the square of the corner,
#:   and the larger one counts. Each value is the largest force of a mesh with a
#:   Munk moment error below 5 %, scaled to this corner and rounded up to 0.1.
#:
#: The levels of several linear bodies add, because their forces can add
#: (:func:`_body_force_level`). With body rates the pressure force is physical
#: (the momentum of the fluid turns with the body), so the check does not act. A
#: body with a blunt end keeps its own rule (``body_blunt_end``).
_PANEL3D_BODY_FORCE_LEVELS = _MappingProxyType({"linear": 0.30, "concave": 0.20, "spheroid": 0.01})
_PANEL3D_BODY_FORCE_CORNER_DEG = 40.0

#: Level [-] of the pressure force note of a linear body alone. The note has no
#: penalty: a correct solution can have this force, but most measured meshes
#: with such a force had an error of 5 % or more in the Munk moment. The level
#: is the largest force of a few pointed bodies (a double cone, a
#: cone-cylinder-cone hull and a pointed body with elliptic sections, each at
#: three section sizes) at counts from the refusal limits to 40 x 40 and at
#: alpha 0, 4 and 8 deg, rounded up to 0.01 (the same script).
_PANEL3D_BODY_FORCE_NOTE_LEVEL = 0.07

#: Penalty [-] of the factor ``body_blunt_end`` of a 3D panel result with a
#: body alone that has a blunt end (an end with a positive section, which the
#: body mesh closes with a flat nose or base disk; with a lifting surface the
#: solver refuses such a body). The panel solve gives attached potential flow
#: at the end, while real flow separates there, and the pressure force on the
#: disk and at its edge is not physical: exact attached flow has a singular
#: suction at the sharp rim that the base rings of the mesh resolve only
#: slowly. An owner rule until a base-separation model exists (a cap rule,
#: not calibrated): alone it gives the rating LOW. The near-field pressure drag check of the same result
#: (factor ``mesh_resolution``) reads the same spurious base force, so the
#: two penalties do not add: ``body_blunt_end`` is this value minus the
#: ``mesh_resolution`` penalty, and at least 0.
_PANEL3D_PENALTY_BODY_BLUNT_END = 0.40

#: Text of the blunt body end warning for a base disk (a blunt tail) [-].
#: The base pressure coefficient of a real separated base is from the
#: empirical relation of Hoerner (1965), Fluid-Dynamic Drag, as given by
#: Diebler and Smith (2002), NASA/TM-2002-210737. It applies to a base only.
_PANEL3D_BODY_BLUNT_BASE_TEXT = (
    "The panel solve gives attached potential flow at a base disk, so no base drag and no base lift. "
    "A real base separates: its base pressure coefficient is about -0.1 for small bodies (Hoerner)."
)

#: Text of the blunt body end warning for a flat nose disk (a blunt nose)
#: [-]. A real flow separates at the sharp rim of the flat face and
#: reattaches on the body side behind it: L. W. Sigurdson (1986), The
#: Structure and Control of a Turbulent Reattaching Flow, PhD thesis,
#: California Institute of Technology, doi:10.7907/prfm-x404 (the
#: separation bubble behind the sharp-edged blunt face of a circular
#: cylinder in axial flow).
_PANEL3D_BODY_FLAT_NOSE_TEXT = (
    "The panel solve gives attached potential flow at a flat nose: the result includes the "
    "attached-flow pressure on the nose disk (stagnation at its centre and suction toward its sharp "
    "rim, which the mesh resolves only in part). A real flow separates at the sharp rim of a flat nose "
    "and reattaches on the body side behind it (a separation bubble; Sigurdson 1986). The panel solve "
    "has no separation model, so the result does not include this bubble, its pressure change on the "
    "body side or its drag."
)

#: End of the blunt end warning for each set of blunt ends [-]: the model
#: that the rating waits for.
_PANEL3D_BODY_BLUNT_END_MODEL = _MappingProxyType({
    ("tail",): "until a base-separation model exists",
    ("nose",): "until a separation model of a flat nose exists",
    ("nose", "tail"): "until separation models of a flat nose and of a base exist",
})


def _blunt_end_warning(parts: str, ends) -> str:
    """Return the blunt body end warning [-] for the body names *parts* and the blunt *ends*.

    A flat nose and a base disk get their own text: the base pressure of a
    real separated base applies to a base only.
    """
    key = tuple(end for end in ("nose", "tail") if end in set(ends))
    texts = [f"Blunt body end: {parts}."]
    if "nose" in key:
        texts.append(_PANEL3D_BODY_FLAT_NOSE_TEXT)
    if "tail" in key:
        texts.append(_PANEL3D_BODY_BLUNT_BASE_TEXT)
    texts.append(
        "The pressure force on the disk and at its sharp rim is not physical. The rating is at most LOW "
        f"{_PANEL3D_BODY_BLUNT_END_MODEL[key]}."
    )
    return " ".join(texts)

#: Smallest penalty [-] of the factor ``ground_proximity`` of a 3D panel
#: result of a body alone in ground effect (owner rule: such a result is at
#: most MODERATE; a wing with bodies in ground effect gets the ground note
#: only). The value of the strong ground effect rule: alone it gives
#: MODERATE. The rule takes the larger of this value and the ground
#: proximity penalty of the clearance, so the two do not add.
_PANEL3D_PENALTY_BODY_GROUND = 0.20

#: Range [%] of the ground force error of the default body mesh: the lift
#: (ground suction) of a spheroid alone in ground effect was this much low
#: against a Richardson value on the measured cases. The floor of the
#: smallest and the ceiling of the largest measured magnitude;
#: validation/panel3d_body_mesh.py --ground measures and checks it.
_PANEL3D_BODY_GROUND_BIAS_PERCENT = (3, 5)

#: Trust note of a 3D panel result with a body in ground effect [-]. A body
#: alone also gets ``_PANEL3D_BODY_GROUND_CAP_NOTE`` appended.
_PANEL3D_BODY_GROUND_NOTE = (
    "Body in ground effect: the panel suction force of a body near the ground was "
    f"{_PANEL3D_BODY_GROUND_BIAS_PERCENT[0]} to {_PANEL3D_BODY_GROUND_BIAS_PERCENT[1]} % low with the "
    "default body mesh on the measured cases (a spheroid alone against a Richardson value; "
    "validation/panel3d_body_mesh.py --ground)."
)

#: End of the body ground note of a body alone in ground effect [-].
_PANEL3D_BODY_GROUND_CAP_NOTE = " The rating of a body alone in ground effect is at most MODERATE."

#: Ground proximity text of the thin-wing methods [-]. The sheet of the method
#: has no section thickness. The effect of the thickness depends on the lift
#: coefficient; docs/user/ground_effect.md gives its sources and its size.
_THIN_WING_GROUND_LIMIT = (
    "The ground model uses thin-wing theory without thickness or viscous effects in the gap. "
    "At low lift, a real thick section gains less lift here, or loses lift."
)

#: Ground proximity text of the angle-of-attack coupling when every strip reads
#: its section polar at its height above the ground [-].
_GROUND_POLAR_LIMIT = (
    "The section polars include 2D thickness and viscous effects at the strip height. "
    "Three-dimensional viscous flow in the gap is not modelled."
)

#: End of each ground proximity text of a lattice with polars at the strip height [-].
_GROUND_POLAR_END = "Three-dimensional viscous flow in the gap is not modelled."

#: The same text when only some of the strips read their polar at their height [-].
_MIXED_GROUND_POLAR_LIMIT = (
    "Some strips read their section polar at the strip height, with 2D thickness and viscous effects. "
    "The other strips do not include these effects in the gap. At low lift, a real thick section "
    "gains less lift there, or loses lift. Three-dimensional viscous flow in the gap is not modelled."
)


def _thin_wing_ground_limit(uses_height: Sequence[bool] | None, thick_note: bool = False) -> str:
    """Return the ground proximity text of a thin-wing method.

    *uses_height* has one flag [-] per strip of the angle-of-attack coupling:
    True when the strip reads its section polar at its height above the
    ground. None means a method without such polars. *thick_note* is True
    when the result has the note of the thick-wing ground rule. That note
    gives the effect of the thickness at low lift, so this text does not.
    """
    flags = np.asarray(() if uses_height is None else uses_height, dtype=bool)
    text = _THIN_WING_GROUND_LIMIT
    if flags.any():
        text = _GROUND_POLAR_LIMIT if flags.all() else _MIXED_GROUND_POLAR_LIMIT
    if thick_note:
        head, _, tail = text.partition(" At low lift, ")
        text = head + tail.partition("or loses lift.")[2]
    return text


def _panel_ground_limit(uses_height: Sequence[bool] | None, extreme: bool, thick_note: bool) -> str:
    """Return the ground proximity text of the 3D panel method.

    *uses_height* has one flag [-] per strip of a viscous coupling: True when
    the section polar or the boundary layer of the strip is at its height
    above the ground. None means a solve without such strips. *extreme* is
    True below h/c 0.1. *thick_note* is True when the result has the note of
    the thick-wing ground rule, which gives the effect of the missing gap flow.
    """
    flags = np.asarray(() if uses_height is None else uses_height, dtype=bool)
    model = "It does not model viscous flow in the gap."
    if flags.any():
        strips = ("The viscous coupling adds 2D viscous effects at the strip height." if flags.all() else
                  "Some strips read their section polar at the strip height, with 2D viscous effects. "
                  "The other strips do not include these effects in the gap.")
        model = f"{strips} Three-dimensional viscous flow in the gap is not modelled."
    text = f"The 3D panel method includes section thickness. {model} Check the loads with a finer mesh near the ground."
    if extreme and not thick_note and not flags.any():
        text += " Viscous effects in the gap, which this method does not model, can change the loads here."
    return text


#: Body incidence limits [deg] of a 3D panel result with bodies. The
#: incidence of a body is the angle between its axis (nose to tail) and the
#: free stream (alpha and beta with the body attitude). From the first limit
#: the result gets a warning, from the second the rating is one band lower,
#: and from the third it is also at most LOW. The panel solve has no viscous
#: cross-flow force: a real inclined body gets a normal force from its
#: separated cross flow that the potential-flow solve does not give (Allen
#: and Perkins 1951, NACA Report 1048). An owner rule, not calibrated.
_PANEL3D_BODY_INCIDENCE_DEG = (10.0, 15.0, 20.0)

#: Round-off allowance [deg] of the body incidence limits. The incidence is
#: the arc cosine of the dot product of two unit vectors, so it has a
#: round-off error of about 1e-14 deg (14.999999999999996 deg at 15 deg of
#: alpha). An incidence within this allowance below a limit counts as at the
#: limit; the allowance is far below the precision of any input angle.
_PANEL3D_BODY_INCIDENCE_TOL_DEG = 1e-9

#: Trust warning of a body at incidence [-]. The placeholder takes the bodies
#: and their incidences.
_PANEL3D_BODY_INCIDENCE_WARNING = (
    "Body at incidence: {parts} to the free stream (" + f"{_PANEL3D_BODY_INCIDENCE_DEG[0]:g}"
    + " deg or more). The panel solve has no viscous cross-flow force: a real inclined body gets a "
    "normal force from its separated cross flow that the potential-flow solve does not give (Allen "
    "and Perkins (1951), NACA Report 1048). From " + f"{_PANEL3D_BODY_INCIDENCE_DEG[1]:g}"
    + " deg the rating is one band lower; from " + f"{_PANEL3D_BODY_INCIDENCE_DEG[2]:g}"
    + " deg it is also at most LOW."
)

#: Trust note of a 3D panel solve with bodies when the mesh-error study is
#: requested [-].
PANEL3D_BODY_MESH_NOTE = (
    "The mesh error estimate refines the lifting-surface counts only; the body mesh counts do "
    "not change (panel_body_n_rings, panel_body_n_circ)."
)

#: Trust note of a body-only 3D panel solve when the mesh-error study is
#: requested [-].
PANEL3D_BODY_ONLY_MESH_NOTE = (
    "A body-only configuration has no lifting-surface mesh counts to refine, so no mesh error "
    "estimate is computed."
)

#: Smallest chordwise panel count per surface [-] at which the near-field
#: pressure drag (``CD_pressure``, ``CDi_nearfield``) of the 3D panel method
#: is within 5 % of the Trefftz CDi of the same mesh. The surface gradient
#: uses least-squares node values. Measured on rectangular wings of aspect
#: ratio 8 (NACA 0012 and NACA 2412, alpha 4 deg, 24 cosine spanwise panels,
#: 6 to 64 chordwise panels, free air and h/c 0.5): the ratio of the two
#: drags converges to 1 as the chordwise count grows, but slowly on the
#: symmetric section. In free air the NACA 0012 wing gave 1.44 at 16, 1.12
#: at 32, 1.06 at 48 and 1.04 at 64 chordwise panels; the NACA 2412 wing was
#: within 6 % from 6 chordwise panels. At h/c 0.5 the NACA 2412 wing was
#: within 5 % from 32 chordwise panels, and the NACA 0012 wing gave 1.13 at
#: 64 (its extrapolated limit is about 6 % above the Trefftz CDi). The
#: previous inverse-distance node values gave values below the Trefftz CDi
#: (negative values on coarse meshes). Below this count the trust score
#: gets a note that names the Trefftz CDi as the drag value to use. The
#: note adds no penalty, and no result is removed.
PANEL3D_CD_PRESSURE_MIN_N_CHORD = 64

#: Note of a near-field pressure drag on a coarse chordwise mesh [-]. The
#: placeholder ``{n_chord}`` takes the chordwise panel count.
PANEL3D_CD_PRESSURE_COARSE_NOTE = (
    "Near-field pressure drag (CD_pressure) can differ from the far-field value by more than 5 % "
    "with {n_chord} chordwise panels (below " + str(PANEL3D_CD_PRESSURE_MIN_N_CHORD) + "). "
    "Use the Trefftz-plane CDi as the induced drag."
)

#: Smallest chordwise panel count per side [-] of an explicit vortex-lattice
#: grid on a cambered main surface before the trust warning. A chordwise mesh
#: study on cambered sections found that an explicit coarse grid can change
#: the sign of the pitching moment: NACA 23012 at aspect ratio 40 with 4
#: uniform chord rows gave a pitching moment of opposite sign to the 2D panel
#: reference and to finer grids. The study starts at 16 uniform rows and
#: repeats at 32 with the same control option. The automatic count is at
#: least 16 when a surface has a mean line (``CONTROL_MIN_AUTO_N_CHORD``).
#: The note has no penalty: the score, the rating and the factors do not
#: change.
_VLM_CAMBER_MIN_N_CHORD = 16

#: Far-field kernel trust note in ground effect [-].
PANEL3D_FAR_FIELD_GROUND_NOTE = (
    "The default far-field kernel (second-moment expansion about the panel centroid) agreed with "
    "exact integration within about 0.03 % in lift and induced drag and about 0.035 % in the "
    "moment in the tested ground cases (h/c 0.2: 0.0044 % in lift, 0.035 % in the moment and "
    "0.0073 % in induced drag; h/c 0.1: 0.029 %, 0.022 % and 0.031 %); use far_ratio=inf for "
    "reference values."
)

#: Far-field kernel trust note in free air with fine spanwise refinement [-].
PANEL3D_FAR_FIELD_FREE_AIR_NOTE = (
    "The default far-field kernel (second-moment expansion about the panel centroid) agreed with "
    "exact integration within about 0.03 % in lift and induced drag and about 0.1 % in the "
    "moment in the tested free-air cases with more than 80 spanwise panels; use "
    "far_ratio=inf for reference values."
)

#: Prefix and text of the far-field trust note for a non-default finite ratio [-].
_PANEL3D_FAR_FIELD_OTHER_PREFIX = (
    "The far-field kernel (second-moment expansion about the panel centroid) of this result uses "
)
_PANEL3D_FAR_FIELD_OTHER_NOTE = (
    _PANEL3D_FAR_FIELD_OTHER_PREFIX
    + "far_ratio={ratio:g}, not the solver default ratio {default:g}; the accuracy figures of the "
    "default ratio do not apply to this value. Use far_ratio=inf for reference values."
)

#: Outer-strip section load trust note in ground effect [-].
PANEL3D_OUTER_STRIP_GROUND_NOTE = (
    "In ground effect, the strip loads of the outermost strip of a closed tip are not "
    "resolved (sharp-edge feature); CL and Cm are not affected by more than the mesh error."
)

#: Trust note of a 3D panel solve with slender bodies: the bodies carry pressure loads only [-].
PANEL3D_BODY_NO_WAKE_NOTE = (
    "The body has no wake in this version: the Trefftz induced drag of the configuration is computed "
    "from the lifting-surface wake only."
)

#: Trust note of a 3D panel solve with slender bodies clear of the wing: no carry-over at a junction [-].
PANEL3D_BODY_CARRYOVER_NOTE = (
    "Each body is clear of every lifting surface, so the result has no carry-over at a junction. The panels "
    "of the body carry pressure loads only."
)

#: Trust notes of a 3D panel result with a wing on a body, in one closed mesh
#: (:mod:`ventorum.panel3d.junction`) [-]. They take the place of the two notes
#: above, which are for a body clear of the wing. Sources: Maskew (1987), NASA
#: CR-4023, section 3.5 (the wake line on the fuselage side); Pitts, Nielsen and
#: Kaattari (1957), NACA Report 1307 (slender-body lift factors, without a
#: change of the lift behind the largest span).
_PANEL3D_JUNCTION_WAKE_NOTE = (
    "The wake of the wing root lies along the body side to the tail and then on the body axis. The Trefftz "
    "induced drag of the configuration includes the width of the body with the strength of the root strip. The "
    "cross flow of the body loads this wake, so CD_pressure converges to a value below CDi."
)
#: The first note above a ground plane, and the note on the height derivatives [-].
_PANEL3D_JUNCTION_GROUND_WAKE_NOTE = (
    "The wake of the wing root lies along the body side to the tail and leaves the tail parallel to the ground. The "
    "Trefftz induced drag of the configuration includes the width of the body with the strength of the root strip. "
    "When the ground is parallel to the free stream, this wake has no drag and CD_pressure converges to CDi."
)
_PANEL3D_JUNCTION_HEIGHT_NOTE = (
    "The moment of the body changes with the height. The height derivative of Cm and the height centre of a wing on a "
    "body converge more slowly with the mesh than the lift and the neutral point: near the ground, compare them on two "
    "meshes."
)
_PANEL3D_JUNCTION_LIFT_NOTE = (
    "The wing and the body are one closed surface, so the lift that each one induces on the other is part of the "
    "solution. The slender-body factors of NACA Report 1307 are a lower reference for the lift of a body that "
    "closes behind the wing, and the part of the body in the lift is a diagnostic only. The body moment and the "
    "neutral point converge more slowly with the mesh than the lift. The model has no boundary layer: it has no "
    "corner flow at the junction and no separation of the afterbody."
)

#: Range of the shapes and angles that the checks of a wing on a body cover in
#: the 3D panel solver: fineness [-] of the body (length over largest diameter),
#: sweep [deg] of the leading edge of the exposed wing, and largest magnitude of
#: the angle of attack [deg]. The shapes of validation/panel3d_wing_body.py are
#: inside this range, and tests/test_panel3d_wing_body_analysis.py solves its
#: ends. A result outside this range gets a note without a penalty, because its
#: loads are not checked.
_PANEL3D_JUNCTION_FINENESS = (4.0, 14.0)
_PANEL3D_JUNCTION_SWEEP_DEG = (-20.0, 45.0)
_PANEL3D_JUNCTION_ALPHA_DEG = 8.0
#: The same for a ground plane: smallest clearance of the wing and the body over
#: the largest chord [-], and largest angle [deg] of an explicit plane to the
#: free stream. The cases are those of validation/panel3d_wing_body_ground.py.
_PANEL3D_JUNCTION_CLEARANCE = 0.15
_PANEL3D_JUNCTION_PLANE_DEG = 8.0

#: Trust note of a wing on a body outside the range of the checks [-]. The
#: placeholder takes the quantities outside the range.
_PANEL3D_JUNCTION_RANGE_NOTE = (
    "This wing on a body is outside the range of the checks of the wing-body mesh: {parts}. The loads are not "
    "checked there. Compare with a finer mesh and with another method."
)

#: Trust note of a wing on a body with a narrow root strip [-] (a spacing rule
#: that the caller gives, or very many spanwise panels).
_PANEL3D_JUNCTION_STRIP_NOTE = (
    "The root strip of the wing is only {ratio:.2g} times as wide as the body panel beside it (below {limit:g}). The "
    "lift is then too low and the neutral point too far forward. Use the automatic spanwise spacing, fewer "
    "spanwise panels, or more panels around the body (panel_body_n_circ)."
)

#: Trust note of every 3D panel result with bodies: limits of the potential-flow body model [-].
#: Sources of the limits: Munk (1924), NACA Report 184 (Munk moment); Multhopp
#: (1942), NACA TM 1036 (afterbody separation and the moment of a real body);
#: Allen and Perkins (1951), NACA Report 1048 (viscous cross-flow lift);
#: Jorgensen (1977), NASA TR R-474 (cross-flow and blunt-base limits). A
#: closed body without a wake has no pressure force in steady potential flow
#: (d'Alembert's paradox); a blunt base or a sharp edge gives a spurious
#: force. See docs/theory/bodies.md.
_PANEL3D_BODY_POTENTIAL_FLOW_NOTE = (
    "The body loads use potential flow: the panel solve has no viscous cross-flow lift, the Munk "
    "moment is usually larger than the moment of a real body (afterbody separation), and a blunt "
    "base separates in real flow. A closed body without a wake has no pressure force in steady "
    "potential flow (d'Alembert's paradox); a blunt base or a sharp edge gives a spurious force."
)

#: Threshold [-] of the small wing-body gap note in local panel sizes. Set from
#: the mesh-pair spread measured by validation/panel3d_body_gap.py (the total
#: lift coefficient change between two mesh levels against the gap). The
#: criterion in the script is the smallest gap ratio of the coarser mesh level
#: at which the measured spread is at most 0.5 %, rounded up to a whole local
#: panel size; the script derives and checks this value.
_PANEL3D_BODY_GAP_RATIO = 1.0

#: Range [%] of the change of the body component Cm between the two mesh
#: levels of validation/panel3d_body_gap.py at its smallest measured gaps:
#: the floor of the smallest and the ceiling of the largest magnitude. The
#: script derives and checks it. The rule of the note stays on the total
#: lift (owner rule); the note states this range because the body component
#: loads change most at small gaps.
_PANEL3D_BODY_GAP_CM_PERCENT = (6, 10)

#: Trust note of a 3D panel result with bodies when the wing-body gap is small [-].
_PANEL3D_BODY_GAP_NOTE = (
    "Small wing-body gap: the smallest wing-body gap is {ratio:.3g} local panel sizes "
    "(below {threshold:g}). The result depends on the mesh at this gap: refine the wing "
    "and body meshes and compare. The body component loads change most: at the smallest "
    "measured gaps the body Cm changed by "
    f"{_PANEL3D_BODY_GAP_CM_PERCENT[0]} to {_PANEL3D_BODY_GAP_CM_PERCENT[1]} % between two wing "
    "meshes (validation/panel3d_body_gap.py)."
)

#: Dihedral root thickness scaling trust warning [-].
PANEL3D_ROOT_SCALE_WARNING = (
    "The root thickness scaling is not verified above 75 deg dihedral (lift can change by more than 10 %)."
)

#: Trust warning of a steep root dihedral without the root thickness scaling
#: [-]. The limit is ``ventorum.panel3d.mesh.STEEP_ROOT_DIHEDRAL_DEG``.
PANEL3D_STEEP_ROOT_UNSCALED_WARNING = (
    "Steep root without the root thickness scaling: the first panel row of a symmetric surface has a "
    "dihedral of 60 deg or more and scale_root_thickness is False. The pressure coefficient at the root is "
    "singular, so the loads are not reliable."
)

#: Cap penalty of a steep root dihedral without the root thickness scaling
#: [-] (factor ``mesh_adequacy``, with
#: :data:`PANEL3D_STEEP_ROOT_UNSCALED_WARNING`). The root pressure
#: coefficient is singular there. The value is a choice (a cap rule, not
#: calibrated): alone it gives the rating LOW.
PANEL3D_PENALTY_STEEP_ROOT_UNSCALED = 0.40

#: Trust note of a steep root dihedral with the root thickness scaling [-].
#: The limit is ``ventorum.panel3d.mesh.STEEP_ROOT_DIHEDRAL_DEG``.
PANEL3D_STEEP_ROOT_CONVERGENCE_NOTE = (
    "Steep root: the first panel row of a symmetric surface has a dihedral of 60 deg or more. The lift "
    "converges slowly with the spanwise panel count, so the result needs a spanwise convergence study."
)

#: Penalty for non-unique post-stall solution branches in viscous coupling.
POST_STALL_BRANCH_PENALTY = 0.35
#: Relative part of the graded two-solution limit of a coefficient [-]. Above
#: ``max(_TWO_SOLUTION_RELATIVE_LIMIT * |value|, _TWO_SOLUTION_ABSOLUTE_LIMIT)``
#: the two-solution evidence gives the trust rating UNRELIABLE; else one band lower.
_TWO_SOLUTION_RELATIVE_LIMIT = 0.01
#: Absolute floors of the graded two-solution limit of Cl, Cd and Cm [-]. Cl is
#: the owner rule (0.01); Cd and Cm come from the matrix scan of branch pairs
#: (largest branch differences 9.2e-2, 9.0e-4 and 2.0e-2; each floor is a tenth,
#: the ratio of the Cl floor to its largest difference).
_TWO_SOLUTION_ABSOLUTE_LIMIT = {"Cl": 0.01, "Cd": 1e-4, "Cm": 2e-3}
#: Absolute floors of the same graded rule for the lattice coefficients [-] of
#: CL, CDi and Cm. The values use the same coefficient floors as the 2D rule.
_TWO_SOLUTION_LATTICE_ABSOLUTE_LIMIT = {"CL": 0.01, "CDi": 1e-4, "Cm": 2e-3}
#: Cap penalty of a vortex lattice with fixed control points whose strip
#: incidence feedback amplifies a mode by 2 to 10 in ground effect (see
#: :mod:`ventorum.aero.section_slope`). The same size as the post-stall
#: branch penalty: the result is at most MODERATE. It is not calibrated.
SECTION_FEEDBACK_PENALTY = 0.35

#: Round-off allowance of a total drag coefficient [-]: a total drag (``CD_total``, or ``CDi``
#: when there is no profile drag) or a total profile drag ``CDp`` below ``-NEGATIVE_DRAG_TOLERANCE``
#: is negative and makes the result UNRELIABLE. The far-field induced drag is a non-negative
#: quadratic form of the trailing circulation, so a negative value is not physical; at zero lift
#: its round-off is far below this value. 1e-8 is 1e-4 of one drag count (1e-4).
NEGATIVE_DRAG_TOLERANCE = 1.0e-8

#: Smallest scores of the ratings HIGH, MODERATE and LOW [-]. A lower score
#: is UNRELIABLE.
RATING_SCORE_HIGH = 0.85
RATING_SCORE_MODERATE = 0.65
RATING_SCORE_LOW = 0.40

#: Numerical-health penalty [-] of a solve that did not converge. The steady
#: solvers, the viscous coupling, the unsteady strip solve and the panel time
#: march use the same value.
NONCONVERGENCE_PENALTY = 0.55
#: Former name of :data:`NONCONVERGENCE_PENALTY`.
NOT_CONVERGED_PENALTY = NONCONVERGENCE_PENALTY

#: Error bands of the ratings [-, fraction]: HIGH below 2 %, MODERATE below
#: 5 %, LOW below 15 %, UNRELIABLE at 15 % and above. The error is
#: ``k * E`` of the calibrated error model (see :func:`predicted_error`).
ERROR_BAND_HIGH = 0.02
ERROR_BAND_MODERATE = 0.05
ERROR_BAND_LOW = 0.15
#: Predicted error ``k * E`` [-] at and below which the score is 1.0.
ERROR_SCORE_ONE = 0.002

#: Calibrated error model of the trust rating.
#:
#: A calibration study of 1157 known-answer cases fitted a model of the
#: result error of each method family. The error measure is
#: ``E3 = max(eCL, eCDi / 2, eCm)``: the relative errors of CL and of the
#: Trefftz-plane CDi, and ``eCm = |dCm| / |CL|`` (the shift of the centre of
#: pressure as a fraction of the reference chord). The truth was a
#: three-level Richardson extrapolation of the vortex lattice (a lifting
#: surface) and a separable Richardson extrapolation of the 3D panel method
#: with the exact kernel. Each factor ``k`` is the 90th percentile of the
#: ratio of the true error to the predicted error ``E`` on the training
#: cases, so ``k * E`` is a probable upper bound of the error. On 336 cases
#: of geometries not used in the fit, the band of ``k * E`` gave the right
#: rating in 76.5 % of the cases and an optimistic rating in 1.5 % (HIGH: 133
#: cases below 2 %, 2 at 2 to 5 %, none above 5 %), with a rank correlation
#: of 0.96 of ``E`` with the true error (lifting line 0.97, vortex lattice
#: 0.92, vortex lattice in ground effect 0.87, 3D panel method 0.99). The
#: rules that the model does not cover (stall, Mach number, side edges,
#: polar range, convergence, saw-tooth, thickness and viscous effects near
#: the ground, panel validity) stay as caps of the rating; they are not
#: calibrated.
#:
#: Lifting line: ``E = exp(-1.1) AR^-0.67 exp(0.063 sweep_qc_deg) exp(-0.82 (1 - taper))``.
ERROR_LL_LOG_C = -1.1
ERROR_LL_AR_EXP = -0.67
ERROR_LL_SWEEP_DEG = 0.063
ERROR_LL_TAPER = -0.82
ERROR_K_LIFTING_LINE = 1.3
#: Vortex lattice: ``E = exp(-2.7) AR^-1 nc^-2.4 + exp(-5.5) exp(3.4 sweep_qc_rad) ns^-0.68``,
#: plus in ground effect ``exp(-6.9) hc^-2.4 nc^-2.2``, plus for each deflected
#: chordwise control ``exp(-1.7) d n_flap^-1.3 + exp(0.042) d ns^-0.94``.
ERROR_VLM_CHORD = (-2.7, -1.0, -2.4)          # log coefficient, AR exponent, nc exponent
ERROR_VLM_SPAN = (-5.5, 3.4, -0.68)           # log coefficient, sweep [1/rad], ns exponent
ERROR_VLM_GROUND = (-6.9, -2.4, -2.2)         # log coefficient, hc exponent, nc exponent
ERROR_VLM_CONTROL_CHORD = (-1.7, -1.3)        # log coefficient, n_flap exponent
ERROR_VLM_CONTROL_SPAN = (0.042, -0.94)       # log coefficient, ns exponent
ERROR_K_VLM = 1.8
#: 3D panel method: ``E = exp(-0.46) n_chord^-1 + exp(-2.7) n_span^-0.66``.
ERROR_P3D_CHORD = (-0.46, -1.0)               # log coefficient, n_chord exponent
ERROR_P3D_SPAN = (-2.7, -0.66)                # log coefficient, n_span exponent
ERROR_K_PANEL3D = 1.5


def lifting_line_error(AR: float, sweep_qc_deg: float = 0.0, taper: float = 1.0) -> float:
    """Return the predicted error of a lifting-line result (calibrated error model).

    ``E = exp(-1.1) AR^-0.67 exp(0.063 |sweep_qc_deg|) exp(-0.82 (1 - taper))``.
    The error is the model error of the Lanchester–Prandtl lifting line
    against a converged lifting surface (see the notes of the ``ERROR_*``
    constants). A spanwise-count term and a ground term were fitted and came
    out as zero.

    Parameters
    ----------
    AR : float
        Aspect ratio of the main wing [-], positive.
    sweep_qc_deg : float
        Quarter-chord sweep [deg].
    taper : float
        Tip chord divided by the root chord [-], clipped to [0, 1].

    Returns
    -------
    float
        The predicted error ``E`` [-, fraction]. The rating uses
        ``ERROR_K_LIFTING_LINE * E``.
    """
    t = min(1.0, max(0.0, float(taper)))
    return float(math.exp(ERROR_LL_LOG_C) * float(AR) ** ERROR_LL_AR_EXP
                 * math.exp(ERROR_LL_SWEEP_DEG * abs(float(sweep_qc_deg)))
                 * math.exp(ERROR_LL_TAPER * (1.0 - t)))


def _power(x: float, exponent: float) -> float:
    """Return ``x ** exponent`` for a negative exponent, or inf when ``x <= 0``."""
    x = float(x)
    return x ** exponent if x > 0.0 else math.inf


def vlm_error_terms(
    AR: float,
    n_chord: float,
    n_span: float,
    sweep_qc_rad: float = 0.0,
    h_over_c: float | None = None,
    controls: Sequence[tuple[float, float]] = (),
) -> dict[str, float]:
    """Return the terms of the predicted error of a vortex-lattice result (calibrated error model).

    The predicted error is the sum of the terms (see the notes of the
    ``ERROR_*`` constants):

    * ``"chordwise"``: ``exp(-2.7) AR^-1 nc^-2.4``.
    * ``"spanwise"``: ``exp(-5.5) exp(3.4 |sweep_qc_rad|) ns^-0.68``.
    * ``"ground"`` (with *h_over_c*): ``exp(-6.9) hc^-2.4 nc^-2.2``.
    * ``"control"`` (with *controls*): the sum over the controls of
      ``exp(-1.7) d n_flap^-1.3 + exp(0.042) d ns^-0.94``, with
      ``n_flap = nc (1 - hinge x/c)``. This term is calibrated on 4
      geometries only.

    Parameters
    ----------
    AR : float
        Aspect ratio of the main wing [-], positive.
    n_chord : float
        Effective chordwise panel count ``nc`` [-] (1 for the section mode).
    n_span : float
        Spanwise strip count ``ns`` [-]: the smallest count per semi-span of
        the lifting surfaces.
    sweep_qc_rad : float
        Quarter-chord sweep [rad].
    h_over_c : float or None
        Smallest ground clearance divided by the largest physical chord [-]. None
        in free air.
    controls : sequence of (float, float)
        For each deflected chordwise control: the absolute deflection
        ``d`` [rad] and the hinge position ``x/c`` [-].

    Returns
    -------
    dict of str to float
        The terms [-, fraction]; their sum is the predicted error ``E``. The
        rating uses ``ERROR_K_VLM * E``.
    """
    nc, ns = float(n_chord), float(n_span)
    c0, a_ar, a_nc = ERROR_VLM_CHORD
    s0, s_sw, s_ns = ERROR_VLM_SPAN
    terms = {
        "chordwise": math.exp(c0) * _power(AR, a_ar) * _power(nc, a_nc),
        "spanwise": math.exp(s0) * math.exp(s_sw * abs(float(sweep_qc_rad))) * _power(ns, s_ns),
    }
    if h_over_c is not None:
        g0, g_hc, g_nc = ERROR_VLM_GROUND
        terms["ground"] = math.exp(g0) * _power(h_over_c, g_hc) * _power(nc, g_nc)
    if controls:
        f0, f_n = ERROR_VLM_CONTROL_CHORD
        p0, p_n = ERROR_VLM_CONTROL_SPAN
        total = 0.0
        for d, hinge in controls:
            d = abs(float(d))
            total += (math.exp(f0) * d * _power(nc * (1.0 - float(hinge)), f_n)
                      + math.exp(p0) * d * _power(ns, p_n))
        terms["control"] = total
    return terms


def panel3d_error_terms(n_chord: float | None, n_span: float | None) -> dict[str, float]:
    """Return the terms of the predicted error of a 3D panel result (calibrated error model).

    ``E = exp(-0.46) n_chord^-1 + exp(-2.7) n_span^-0.66`` (see the notes of
    the ``ERROR_*`` constants). A count of None leaves out its term.

    Parameters
    ----------
    n_chord : float or None
        Chordwise panels per surface [-].
    n_span : float or None
        Spanwise panels per semi-span [-].

    Returns
    -------
    dict of str to float
        The terms ``"chordwise"`` and ``"spanwise"`` [-, fraction]; their sum
        is the predicted error ``E``. The rating uses ``ERROR_K_PANEL3D * E``.
    """
    terms: dict[str, float] = {}
    if n_chord is not None:
        terms["chordwise"] = math.exp(ERROR_P3D_CHORD[0]) * _power(n_chord, ERROR_P3D_CHORD[1])
    if n_span is not None:
        terms["spanwise"] = math.exp(ERROR_P3D_SPAN[0]) * _power(n_span, ERROR_P3D_SPAN[1])
    return terms


#: Points of the score function: (predicted error ``k * E`` [-], score [-]).
_ERROR_SCORE_POINTS = (
    (ERROR_SCORE_ONE, 1.0),
    (ERROR_BAND_HIGH, RATING_SCORE_HIGH),
    (ERROR_BAND_MODERATE, RATING_SCORE_MODERATE),
    (ERROR_BAND_LOW, RATING_SCORE_LOW),
)


#: Fit of the error of an open slit at a joint (:func:`_joint_slit_error`) [-].
_JOINT_SLIT_A = 1.9
_JOINT_SLIT_B = 16.5
_JOINT_SLIT_K = 1.55
_JOINT_SLIT_OVER = 40.0
#: The same at an inner edge of a surface: an edge that moves over the other surface, and any other edge.
_INNER_SLIT_OVER = 2.5
_INNER_SLIT = 0.8


def error_score(k_error: float) -> float:
    """Return the trust score of a predicted error.

    The score is a continuous, decreasing, piecewise-linear function of
    ``ln(k E)``. It is 1.0 at and below ``k E = 0.2 %`` and passes through
    the smallest score of each rating at the limit of its error band: 0.85
    at 2 %, 0.65 at 5 % and 0.40 at 15 %. Above 15 % the slope of the last
    segment continues down to 0. The rating from the score and the rating
    from the band of ``k E`` therefore agree.

    Parameters
    ----------
    k_error : float
        Predicted error ``k * E`` [-, fraction].

    Returns
    -------
    float
        The score [-], from 0 to 1. A value that is not finite gives 0.
    """
    e = float(k_error)
    if not math.isfinite(e):
        return 0.0
    pts = _ERROR_SCORE_POINTS
    if e <= pts[0][0]:
        return 1.0
    x = math.log(e)
    # The segment that holds e; above the last point, the last segment.
    i = next((j for j in range(1, len(pts)) if e <= pts[j][0]), len(pts) - 1)
    (e0, s0), (e1, s1) = pts[i - 1], pts[i]
    x0, x1 = math.log(e0), math.log(e1)
    return float(min(1.0, max(0.0, s0 + (s1 - s0) * (x - x0) / (x1 - x0))))


def _slit_error(slit: _OpenSlit) -> float:
    """Return the predicted error ``k E`` of one slit between two loaded surfaces [-] (see :func:`_joint_slit_error`).

    At an inner edge it is the error per unit of the ratio of the loads.
    """
    if slit.inner:
        return (_INNER_SLIT_OVER if slit.over else _INNER_SLIT) * slit.gap
    square = slit.gap**2
    error = _JOINT_SLIT_K * _JOINT_SLIT_A * square / (1.0 + _JOINT_SLIT_B * square)
    return min(1.0, max(error, _JOINT_SLIT_OVER * square**2)) if slit.over else error


def _joint_slit_error(lattice: VortexLattice, gamma: np.ndarray | None, slits: list[_OpenSlit] | None = None) -> float:
    """Return the predicted error ``k E`` of the loads with an open slit at a joint of two surfaces [-].

    A deflected control that ends at a joint opens a slit between the
    trailing edges of the two surfaces. The two trailing vortices there are
    a pair with the full circulation and opposite signs. At the distance d
    of the next control point their velocity goes with ``(gap / d)^2`` for a
    small gap, and it does not grow further for a large one. So the error is
    ``E = A q^2 / (1 + B q^2)``, with q the gap over the least strip width.

    A slit at a surface without a load has no pair of vortices. So the error
    falls linearly to zero when the largest strip circulation of the less
    loaded surface is below one third of the largest one of the lattice (a
    setting).

    ``A``, ``B`` and the factor k (the 90th percentile of the true error over
    E) are a fit to 219 lattices with a flat joint against the same wing as
    one surface: aspect ratios of 4 to 16, taper, sweep, camber, flaps and
    ailerons on 25 % to 75 % of the semi-span with hinges at 0.6 to 0.9 of
    the chord, 10 to 40 strips on each part and 1 to 20 deg. The error
    measure is that of :func:`predicted_error`:
    ``max(e_CL, e_CDi / 2, e_Cm)``.

    The deflected edge can move along the span of the other surface, for
    example a flap that goes down next to a winglet that points down. Its
    trailing vortex then lies on this surface. It passes the control points
    when the gap is about half of a strip width, and the velocity there is
    almost singular. So the bound is at least ``C q^4`` in this case. With
    this term the prediction covers 93 % of 252 cases of a flap up to one or
    two winglets, against the same flap with its edge sealed just before the
    joint.

    At an inner edge, for example of a tail above a fin, there are strips on
    both sides of the vortex pair. Its velocity on the two strips has one
    sign, so it does not cancel, and it goes with the first power of the gap:
    ``Gamma d / w^2`` for the trailing circulation Gamma of the edge, the gap d
    and the width w of the strip. The error of the force of this strip over
    the load of the lattice is then ``k E = C (d / w) Gamma c / sum(|Gamma_s| w_s)``
    with the chord c and the sum over all strips. C has one value for an edge
    that moves over the other surface and one for any other edge. They are a
    fit to 330 tails with a rudder or an elevator of 0.2 to 20 deg against a
    vortex-ring lattice on the same strips whose mesh lines follow the
    deflected edges (87 % of the cases are covered, one has a rating that is
    one band too good). The error measure uses the resultant of the lift and
    the side force there.

    Parameters
    ----------
    lattice : VortexLattice
        The lattice.
    gamma : numpy.ndarray or None
        Circulation of every panel [m^2/s], shape (n_panels,). None takes all
        surfaces as loaded.
    slits : list of _OpenSlit or None
        The slits (:func:`ventorum.geometry.lattice._joint_slits`). None uses the
        slits of the deflections of *lattice*.

    Returns
    -------
    float
        ``k E`` of the worst slit [-, fraction], 0 without a slit.
    """
    owner = np.asarray(lattice.strip_surface)
    if slits is None:
        slits = lattice.geom_cache.get("flap_field", {}).get("slits", ())
    slits = [slit for slit in slits if owner[slit.strip] != owner[slit.other]]
    if not slits:
        return 0.0
    signed = np.ones(owner.size) if gamma is None else np.asarray(gamma, dtype=float).reshape(-1, lattice.n_chord).sum(axis=1)
    strip = np.abs(signed)
    largest = float(strip.max())
    if not largest > 0.0:
        return 0.0

    def trailing(number: int) -> float:
        # Largest trailing circulation that one surface has at this joint.
        at, side = np.nonzero(lattice.strip_joint == number)
        parts = signed[at] * np.where(side == 1, 1.0, -1.0)
        return 1.0 if gamma is None else max(abs(float(parts[owner[at] == k].sum())) for k in np.unique(owner[at]))

    error = 0.0
    for slit in slits:
        if slit.inner:
            share = trailing(int(lattice.strip_joint[slit.strip, slit.side])) * float(lattice.chord[slit.other]) / float(strip @ lattice.width)
        else:
            share = min(1.0, 3.0 * min(float(strip[owner == owner[k]].max()) for k in (slit.strip, slit.other)) / largest)
        error = max(error, min(1.0, _slit_error(slit) * share))
    return error


#: Near field against circulation (:func:`ventorum.aero.loads.near_field_shares`) [-]. The near field: the limit
#: of a main wing with an aspect ratio of at least _NEAR_FIELD_AR that is one chord or more above the ground, and the
#: limit elsewhere (tip and side-edge loads of a low aspect ratio and ground images are real). The legs on the
#: mixed edges: the same two cases by aspect ratio, and not below _EDGE_LEG_CLEARANCE chords above the ground.
_NEAR_FIELD_LIMIT = 0.15
_NEAR_FIELD_LOOSE_LIMIT = 0.3
_NEAR_FIELD_AR = 2.0
_EDGE_LEG_LIMIT = 0.05
_EDGE_LEG_LOOSE_LIMIT = 0.25
_EDGE_LEG_CLEARANCE = 0.15


def _near_field_outcome(shares: tuple[float, float], AR: float,
                        h_over_c: float | None) -> tuple[float, list[str], list[str]]:
    """Return the penalty [-], the warnings and the recommendations of a near field off the circulation.

    *shares* is the result of :func:`ventorum.aero.loads.near_field_shares` [-],
    *AR* the main-wing aspect ratio [-] and *h_over_c* the ground clearance over
    the chord [-] (None in free air). A share above its limit gets the penalty
    of an error of that size: one minus :func:`error_score`.
    """
    wing, legs = shares
    regular = AR >= _NEAR_FIELD_AR
    clearance = math.inf if h_over_c is None else h_over_c
    wing_limit = _NEAR_FIELD_LIMIT if regular and clearance >= 1.0 else _NEAR_FIELD_LOOSE_LIMIT
    leg_limit = _EDGE_LEG_LIMIT if regular else _EDGE_LEG_LOOSE_LIMIT
    found = []
    if not wing <= wing_limit:
        found.append((wing, "The near-field force differs from the force of the circulation by"))
    if not legs <= leg_limit and clearance >= _EDGE_LEG_CLEARANCE:
        found.append((legs, "The legs at strip edges where the two sides have other bound points carry"))
    if not found:
        return 0.0, [], []
    error, start = max(found)
    size = "more than 100 %" if error > 1.0 else f"{100.0 * error:.2g} %"
    warning = (
        f"{start} {size} of the force of the circulation across the free stream, on a group of joined surfaces "
        f"({error_band(error)}). The near-field strip loads of that group can be wrong by about that fraction, and "
        "CL, CY and the moments by its part of them. The Trefftz-plane induced drag does not use the near field.")
    return 1.0 - error_score(error), [warning], [
        "Change the chordwise panel count or the spanwise strips and compare the loads."]


def _near_field_input(shares: tuple[float, float] | None, AR: float,
                      h_over_c: float | None) -> tuple[float, float] | None:
    """Return *shares* [-] when :func:`_near_field_outcome` gives them a penalty, else None.

    The solvers pass the private input only then, as for an open slit.
    """
    if shares is None or not _near_field_outcome(shares, AR, h_over_c)[0]:
        return None
    return shares


def _joint_slit_outcome(error: float) -> tuple[float, list[str], list[str]]:
    """Return the penalty [-], the warnings and the recommendations of an open slit at a joint.

    *error* is the result of :func:`_joint_slit_error` [-]. The penalty is one
    minus the score of this error, so the rating follows the error bands.
    """
    if error < ERROR_BAND_HIGH:
        return 1.0 - error_score(error), [], []
    warning = (
        f"Open slit at a joint of surfaces: a deflected control ends there, so the trailing edges do not meet. "
        f"The predicted error is {100.0 * error:.2g} % of CL or {200.0 * error:.2g} % of CDi ({error_band(error)}). "
        "The change of the loads with the deflection has a larger relative error. More strips make it worse, "
        "unless they give a gap between two controls a strip of its own."
    )
    return 1.0 - error_score(error), [warning], [
        "End the control 0.05 chord before the joint: the loads then converge, with a control that is a little shorter.",
        "Strips narrower than four times the gap between two controls at the joint give that gap a strip of its own."]


def error_band(k_error: float) -> str:
    """Return the rating of the error band of a predicted error ``k * E`` [-, fraction]."""
    e = float(k_error)
    if e < ERROR_BAND_HIGH:
        return "HIGH"
    if e < ERROR_BAND_MODERATE:
        return "MODERATE"
    if e < ERROR_BAND_LOW:
        return "LOW"
    return "UNRELIABLE"


def lattice_error_inputs(lattice: VortexLattice | None, main_surface: int = 0) -> dict:
    """Return the geometry inputs of the calibrated error model from a lattice.

    Parameters
    ----------
    lattice : VortexLattice or None
        Vortex lattice geometry.
    main_surface : int
        Index of the main surface in ``lattice.surfaces``.

    Returns
    -------
    dict
        Keyword arguments of :func:`evaluate_aerodynamic_trust`: ``taper``
        (tip chord over the largest chord of the main surface [-], or None),
        ``n_span`` (the smallest spanwise strip count per semi-span of the
        surfaces [-]) and ``controls`` (the absolute deflection [rad] and the
        hinge ``x/c`` [-] of each deflected chordwise control). Empty for
        None.
    """
    if lattice is None:
        return {}
    surf_index = np.asarray(lattice.strip_surface)
    right = np.asarray(lattice.strip_is_right, dtype=bool)
    counts = []
    for i in range(len(lattice.surfaces)):
        on = surf_index == i
        n_right = int(np.sum(on & right))
        counts.append(n_right if n_right > 0 else int(np.sum(on)))
    counts = [c for c in counts if c > 0]
    controls = [(abs(float(info["deflection_rad"])), float(info["hinge_x_c"]))
                for info in getattr(lattice, "control_info", []) or []
                if info.get("mode") == "chordwise" and float(info.get("deflection_rad", 0.0)) != 0.0]
    return {
        "taper": lattice_tip_chord_ratio(lattice, main_surface),
        "n_span": min(counts) if counts else None,
        "controls": controls,
    }


def predicted_error(
    solver_type: str | None,
    AR: float,
    *,
    sweep_qc_deg: float = 0.0,
    taper: float | None = None,
    n_chord: int | None = None,
    n_span: int | None = None,
    h_over_c: float | None = None,
    controls: Sequence[tuple[float, float]] = (),
) -> tuple[float, float, dict[str, float]] | None:
    """Return the predicted error of a result from the calibrated error model.

    Parameters
    ----------
    solver_type : str or None
        The solver: a lifting-line solver (``"linear"``, ``"nonlinear"``,
        ``"fourier"``; None is the linear lifting line), ``"vlm"`` or
        ``"panel3d"``.
    AR : float
        Aspect ratio of the main wing [-].
    sweep_qc_deg : float
        Quarter-chord sweep [deg].
    taper : float or None
        Tip chord over the root chord [-] (lifting line). None is 1.
    n_chord : int or None
        Chordwise panel count [-]. For the vortex lattice None is 1 (the
        section mode); for the 3D panel method None leaves out the
        chordwise term.
    n_span : int or None
        Spanwise strip count per semi-span [-] (vortex lattice and 3D panel
        method). None leaves out the spanwise term of the 3D panel method.
    h_over_c : float or None
        Smallest ground clearance over the largest physical chord [-] (vortex
        lattice).
    controls : sequence of (float, float)
        Absolute deflection [rad] and hinge ``x/c`` [-] of each deflected
        chordwise control (vortex lattice).

    Returns
    -------
    tuple of (float, float, dict) or None
        The predicted error ``E`` [-, fraction], the factor ``k`` [-] and
        the terms of ``E`` (one term ``"model"`` for the lifting line). None
        for another solver, or when the inputs do not define the model (a
        non-positive aspect ratio, no panel count).
    """
    solver = (solver_type or "linear").lower()
    if solver in LIFTING_LINE_SOLVERS:
        if not (_is_finite(AR) and float(AR) > 0.0):
            return None
        e = lifting_line_error(AR, sweep_qc_deg, 1.0 if taper is None else taper)
        return e, ERROR_K_LIFTING_LINE, {"model": e}
    if solver == "vlm":
        if not (_is_finite(AR) and float(AR) > 0.0) or n_span is None:
            return None
        nc = 1 if n_chord is None or int(n_chord) < 1 else int(n_chord)
        terms = vlm_error_terms(AR, nc, n_span, math.radians(sweep_qc_deg), h_over_c, controls)
        return float(sum(terms.values())), ERROR_K_VLM, terms
    if solver in ("panel3d", "3dp"):
        nc = None if n_chord is None or int(n_chord) < 1 else int(n_chord)
        terms = panel3d_error_terms(nc, n_span)
        if not terms:
            return None
        return float(sum(terms.values())), ERROR_K_PANEL3D, terms
    return None


#: Text of each term of the predicted error in the trust warning.
_ERROR_TERM_TEXT = {
    "chordwise": "the chordwise panel count",
    "spanwise": "the spanwise panel count (it grows with the sweep for the vortex lattice)",
    "ground": "the chordwise panel count compared with the ground gap",
    "control": "the panels of the deflected control (chordwise panels aft of the hinge and spanwise strips)",
}


def _error_model_messages(
    solver: str,
    k: float,
    error: float,
    terms: dict[str, float],
    AR: float,
    sweep_deg: float,
) -> tuple[list[str], list[str]]:
    """Return the warnings and recommendations of a predicted error at or above the HIGH band."""
    k_error = k * error
    band = error_band(k_error)
    warnings = []
    recs = []
    head = (f"Predicted error about {100.0 * k_error:.1f} % (calibrated error model of the "
            f"{{method}}: probable upper bound of max(eCL, eCDi/2, eCm), band {band}).")
    if solver in LIFTING_LINE_SOLVERS:
        warnings.append(head.format(method="lifting line") + " The lifting-line model error against a lifting "
                        "surface falls with the aspect ratio.")
        if sweep_deg > 2.5:
            warnings.append(
                f"Lifting line with sweep angle {sweep_deg:.1f} deg: the model error grows with the sweep "
                f"(factor {math.exp(ERROR_LL_SWEEP_DEG * sweep_deg):.2f} on the predicted error)."
            )
            recs.append("Use the VLM solver (solver='vlm') for swept wings.")
        elif AR < 5.0:
            warnings.append(f"Low aspect ratio (AR={AR:.2f} < 5) for a lifting-line method: chordwise effects are large.")
            recs.append("Use the VLM solver (solver='vlm') for a low aspect ratio.")
        else:
            recs.append("Use the VLM solver (solver='vlm') for a smaller model error.")
        return warnings, recs
    method = "vortex lattice" if solver == "vlm" else "3D panel method"
    dominant = max(terms, key=terms.get)
    share = terms[dominant] / error if error > 0.0 else 1.0
    warnings.append(head.format(method=method)
                    + f" The largest term ({100.0 * share:.0f} % of the error) comes from {_ERROR_TERM_TEXT[dominant]}.")
    if solver == "vlm":
        recs.append({
            "chordwise": "Increase n_chord: the chordwise term dominates the predicted error.",
            "spanwise": "Increase the spanwise panel count (n_panels): the spanwise term dominates the predicted error.",
            "ground": "Increase n_chord so that c/n_chord < h_min.",
            "control": "Increase n_chord (more chordwise panels aft of the hinge) and the spanwise panel count.",
        }[dominant])
    else:
        recs.append({
            "chordwise": ("Increase n_chord: the chordwise panel count controls most of the 3D panel mesh error. "
                          "Set panel_estimate_mesh_error=True for an error estimate of this mesh."),
            "spanwise": "Increase the spanwise panel count (n_panels).",
        }[dominant])
    return warnings, recs


def _camber_chord_note(n_chord: int, surface: str | None = None) -> str:
    """Return the trust warning of an explicit coarse chordwise VLM grid on a cambered main surface.

    The chordwise mesh study of cambered sections found that an explicit grid
    with fewer than ``_VLM_CAMBER_MIN_N_CHORD`` chord panels per side can change
    the sign of the pitching moment. The note applies only to a main surface
    with nonzero geometric camber, not to a flat symmetric mean line. The note
    adds no penalty: the score, the rating and the factors do not change.

    Parameters
    ----------
    n_chord : int
        Chordwise panels per side [-], from 2 to
        ``_VLM_CAMBER_MIN_N_CHORD - 1``.
    surface : str or None, optional
        Name of the main surface.

    Returns
    -------
    str
        The warning text. It tells the user to repeat the case with at least
        ``_VLM_CAMBER_MIN_N_CHORD`` chord rows.
    """
    where = f"[{surface}] " if surface else ""
    return (
        f"{where}Explicit chordwise grid with {int(n_chord)} chordwise panels per side on a cambered "
        f"main surface (below {_VLM_CAMBER_MIN_N_CHORD}). The panel loads supply the camber moment in place "
        "of the polar Cm0. A coarse chordwise grid can change the sign of the pitching moment. "
        f"Repeat the case with at least {_VLM_CAMBER_MIN_N_CHORD} chord rows."
    )


def _surface_has_geometric_camber(lattice: VortexLattice | None, surface_index: int = 0) -> bool:
    """Return True when a lattice surface lies on a cambered mean line.

    The lattice marks every surface with a section mean line in
    ``geometric_camber``, including symmetric mean lines with zero camber. This
    check also reads the mean-line ordinates of the surface. It uses the
    mean-line frames when the lattice has them, and the lattice camber flag
    otherwise.

    Parameters
    ----------
    lattice : VortexLattice or None
        Vortex lattice geometry.
    surface_index : int, optional
        Index of the surface in ``lattice.surfaces``.

    Returns
    -------
    bool
        True when the surface has a mean line with nonzero camber. A surface
        with a flat symmetric mean line, or without a mean line, gives False.
    """
    if lattice is None:
        return False
    camber = getattr(lattice, "geometric_camber", None)
    strip_surface = getattr(lattice, "strip_surface", None)
    if camber is None or strip_surface is None:
        return False
    index = int(surface_index)
    on_surface = np.asarray(strip_surface) == index
    if not np.any(on_surface & np.asarray(camber, dtype=bool)):
        return False
    frames = getattr(lattice, "camber_frames", None)
    if frames and 0 <= index < len(frames):
        lines = frames[index].get("lines") or ()
        for line in lines:
            if line is None:
                continue
            z = np.asarray(getattr(line, "z", ()), dtype=float)
            if z.size and np.any(np.abs(z) > 1e-12):
                return True
        return False
    return bool(getattr(lattice, "has_camber_offset", False))


def _main_surface_has_geometric_camber(lattice: VortexLattice | None, main_surface: int = 0) -> bool:
    """Return True when the main surface of a lattice lies on a cambered mean line.

    This is the main-surface form of :func:`_surface_has_geometric_camber`.

    Parameters
    ----------
    lattice : VortexLattice or None
        Vortex lattice geometry.
    main_surface : int, optional
        Index of the main surface in ``lattice.surfaces``.

    Returns
    -------
    bool
        True when the main surface has a mean line with nonzero camber. A
        surface with a flat symmetric mean line, or without a mean line, gives
        False.
    """
    return _surface_has_geometric_camber(lattice, main_surface)


def control_chord_note(n_chord: int) -> str:
    """Return the trust note of a deflected control with too few chordwise panels.

    The flap effectiveness of the vortex lattice converges at first order
    with the chordwise panel count: about 40/n_chord % below the converged
    value (rectangular wing of aspect ratio 40, full-span flap with the
    hinge at 0.75 c, against Glauert's tau). The note does not change the
    score.

    Parameters
    ----------
    n_chord : int
        Chordwise panels of the vortex lattice [-], 2 or more.

    Returns
    -------
    str
        The note, with the expected error in percent.
    """
    error_pct = 40.0 / float(n_chord)
    return (
        f"Deflected control with n_chord = {int(n_chord)}: flap effectiveness about {error_pct:.3g} % low "
        "(first-order chordwise convergence). The automatic n_chord uses 16 or more chordwise panels "
        "when a surface has a control."
    )



def polar_coverage_note(coverage: dict[str, float]) -> str:
    """Report the span and absolute lift fractions [-] of both types of missing data."""
    note = (
        f"Section polar coverage. End values held on {coverage['held_span']:.3%} of span "
        f"and {coverage['held_lift']:.3%} of absolute lift. Reads in a gap cover "
        f"{coverage['gap_span']:.3%} of span and {coverage['gap_lift']:.3%} of absolute lift."
    )
    if coverage["held_span"] > 0.0:
        note += (" An end value hides a stall past the end of the table. The drag, the side force and the moments can be "
                 "far wrong, also when the lift is right.")
    return note


def polar_gap_note(n_reads: int, n_strips: int, n_dropped: int, n_polars: int) -> str:
    """Return the trust note of a viscous coupling whose section polars have gaps.

    A section polar source drops the angles that do not converge, and the
    polar interpolates across them (a bridged interval, see
    :attr:`ventorum.core.datatypes.TabulatedAirfoil.gap_mask`). A value
    there is not a solution of the source.

    Parameters
    ----------
    n_reads : int
        Number of strips that read their polar inside a bridged interval
        at the solution [-].
    n_strips : int
        Number of strips of the coupling [-].
    n_dropped : int
        Number of dropped angles of the section polars of the condition
        (the ``last_dropped`` values of their sources and tables) [-].
    n_polars : int
        Number of section polars with a bridged interval [-].

    Returns
    -------
    str
        The note.
    """
    return (
        f"{int(n_reads)} of {int(n_strips)} strips read their section polar inside an angle interval that "
        f"the polar bridges across a failed angle of its source ({int(n_polars)} polars with gaps; "
        f"last_dropped: {int(n_dropped)} angles dropped in total). The polar values in a bridged interval "
        "are interpolated, not solutions."
    )


def _strip_spike_note(strip_indices: Sequence[int]) -> str:
    """Return the trust warning of a strip spike in the strip angles [rad].

    Parameters
    ----------
    strip_indices : sequence of int
        Full-span strip indices [0 to n_strips - 1] at the centre of each
        spike. The warning names them when the sequence is not empty.

    Returns
    -------
    str
        The warning text.
    """
    indices = [int(i) for i in strip_indices]
    if indices:
        label = ", ".join(str(i) for i in indices)
        head = f"Strip spike at strip {label}" if len(indices) == 1 else f"Strip spike at strips {label}"
    else:
        head = "Strip spike"
    return (
        f"{head}: the strip angles have a sharp turn or one strip has a different stall state from its "
        "neighbours. This is a probable numerical problem. Check the strip angles and repeat with a finer "
        "spanwise mesh."
    )


def _negligible_side_force(CY: float | None, CY_farfield: float | None) -> bool:
    """Return True when the near-field and far-field side forces are below the CY floor."""
    for v in (CY, CY_farfield):
        if v is not None and _is_finite(v) and abs(float(v)) > NEAR_FAR_FLOOR_CY:
            return False
    return True


def _within_floor(near: object, far: object, floor: float) -> bool:
    """Return True when a near-field and a far-field value are finite and differ by *floor* or less.

    :func:`near_far_lateral_warnings` gives no warning for such a pair. This
    test compares Python floats, as that function does, so a numpy float32
    value gives the same answer, and infinities make no numpy warning.
    """
    if near is None or far is None or not (_is_finite(near) and _is_finite(far)):
        return False
    return abs(float(near) - float(far)) <= floor


def _sideslip_outcome(beta: float, solver: str, ground: bool) -> tuple[float, str]:
    """Return the envelope penalty and warning for nonzero sideslip [rad].

    Goodman and Brewer (1948, NACA TN 1669) measured local roll slopes.
    Poland et al. (2026, Figs. 11 and 13) and DeVoria and Mohseni (2017,
    Fig. 10) show how the discrepancies depend on the load and the wing.
    The steps are conservative rating limits. No experiment calibrates
    these penalties.
    """
    angle = abs(beta)
    # Select the interval in radians before rounding the displayed angle.
    if angle > math.radians(10):
        penalty, interval = 0.40, "|beta| > 10 deg"
    elif angle > math.radians(5):
        penalty, interval = 0.20, "5 < |beta| <= 10 deg"
    else:
        penalty, interval = 0.0, "0 < |beta| <= 5 deg"
    message = (
        f"Sideslip (beta {math.degrees(beta):.6g} deg, rounded). The rating uses {interval}. "
        "Errors in side force CY, roll Cl, "
        "yaw Cn and their sideslip derivatives are uncalibrated. "
    )
    if penalty > 0:
        message += (
            f"Outside the local comparison range of +/-5 deg, the score is at most {1 - penalty:.2f}. "
            "Check for flow separation. Compare the loads with measurements. "
        )
    if solver in LIFTING_LINE_SOLVERS:
        message += "The roll response of a planar wing can have the wrong sign. "
    elif solver in ("panel3d", "3dp"):
        message += ("The wake follows the flow parallel to the ground. " if ground else
                    "The wake follows the body x axis. Check roll, yaw and induced drag. ")
    elif solver == "vlm":
        message += ("The wake follows the free stream. " if ground else
                    "Check sensitivity to wake direction with the body and free-stream options. ")
    if ground:
        message += "Sideslip in ground effect has no separate validated range. Check bank and both tip gaps."
    return penalty, message.rstrip()


def near_far_lateral_warnings(
    CY: float | None = None,
    CY_farfield: float | None = None,
    Cn: float | None = None,
    Cn_trefftz: float | None = None,
    beta: float | None = None,
) -> list[str]:
    """Return the warnings of the near-field and far-field lateral comparison.

    The near-field value must be in the axes of the far-field value: ``CY``
    in wind axes (the side force normal to the free stream) and ``Cn`` in
    stability axes. For each coefficient, the rule warns when
    ``|near - far| > 0.05 |far|`` and ``|near - far|`` is larger than the
    floor (0.001 for CY, 0.0002 for Cn). A pair with a None or a non-finite
    value gives no warning.

    The Cn pair is compared only when each available (finite) side force,
    near and far field, is at or below the CY floor. The Trefftz plane has no chordwise position, so
    ``Cn_trefftz`` does not contain the yawing moment of a side force that
    acts ahead of or behind the reference point; with a side force the two
    Cn values differ for that reason alone.

    In sideslip, the Trefftz-plane values of a planar wing are zero or
    nearly zero: the wake trace does not see the yaw and the side force
    that the sideslip gives on a planar wing (the 3D panel wake and the
    lattice wake with either alignment). On a planar wing the near-field
    ``Cn`` passes its floor at about 5 deg of sideslip. When *beta* is not
    zero, each warning says so, because the difference then does not show
    a solve problem.

    The viscous couplings do not compare ``Cn``. The section profile drag
    of the two wing halves differs in sideslip and with a yaw rate, and
    gives a real near-field yawing moment. The far field is inviscid and
    cannot contain it, so a ``Cn`` comparison would warn for a real effect.

    Parameters
    ----------
    CY : float or None
        Near-field side-force coefficient in wind axes [-].
    CY_farfield : float or None
        Side-force coefficient of the Trefftz plane in wind axes [-].
    Cn : float or None
        Near-field yawing-moment coefficient in stability axes [-].
    Cn_trefftz : float or None
        Yawing-moment coefficient of the Trefftz-plane induced drag in
        stability axes [-].
    beta : float or None
        Sideslip angle of the condition [rad]. None or 0 gives no sideslip
        note.

    Returns
    -------
    list of str
        One warning per coefficient that fails the rule (empty if none).
    """
    out: list[str] = []
    pairs = (("CY", "CY_farfield", "wind axes", CY, CY_farfield, NEAR_FAR_FLOOR_CY),
             ("Cn", "Cn_trefftz", "stability axes", Cn, Cn_trefftz, NEAR_FAR_FLOOR_CN))
    for name, far_name, axes, near, far, floor in pairs:
        if near is None or far is None or not (_is_finite(near) and _is_finite(far)):
            continue
        if name == "Cn" and not _negligible_side_force(CY, CY_farfield):
            continue
        near_v, far_v = float(near), float(far)
        diff = abs(near_v - far_v)
        if diff > NEAR_FAR_RELATIVE * abs(far_v) and diff > floor:
            text = (
                f"Near field and far field do not agree for {name} ({axes}): near field {near_v:.6g}, "
                f"{far_name} {far_v:.6g}, difference {diff:.3g}. Probable causes: a junction of surfaces that "
                "the mesh does not resolve (for example a fin on a tail tip, a winglet, or joined edges with "
                "chordwise grids or strip widths that do not match), a deflected control, whose trailing-edge "
                "displacement the Trefftz-plane trace does not include, or a coarse spanwise mesh (compare "
                "with a finer mesh; see the theory manual, forces and moments)."
            )
            if beta is not None and _is_finite(beta) and float(beta) != 0.0:
                text += (
                    f" The condition is in sideslip (beta {np.degrees(float(beta)):.3g} deg). On a planar "
                    "wing the Trefftz-plane values are zero or nearly zero in sideslip, because the wake trace "
                    "does not see the yaw and the side force of the sideslip; above about 5 deg of sideslip "
                    "a difference is then expected and does not show a solve problem."
                )
            out.append(text)
    return out


_WAKE_CORE_PREFIX = "VLM wake ray from strip "

_CAMBER_JOINT_NOTE = (
    "At a folded joint with one-sided camber or with different chords, the VLM reduces the mean-line height to zero "
    "at the shared chord. This joint approximation is unverified. The VLM rating is at most MODERATE."
)

_CAMBER_MISMATCH_NOTE = (
    "At a folded joint with different camber profiles, the VLM blends the larger profile into the "
    "smaller one. This joint approximation is unverified. The VLM rating is at most MODERATE."
)

#: Trust note of a projected fold of the rigid VLM wake at a curved
#: trailing edge (``ventorum.aero.vortex._check_wake_outflow``). With
#: this note a HIGH VLM rating becomes MODERATE.
_WAKE_FOLD_NOTE = (
    "The projected VLM wake turns back over the wing at a curved trailing edge. "
    "The rigid free-stream wake crosses the planform, so the tip loads can change with the mesh. "
    "Use wake_alignment='body' or a relaxed wake. The VLM rating is at most MODERATE."
)

#: Trust note of a wake over the surface that sheds it, within the limits of
#: :func:`_inflow_wake_load`. With this note a HIGH or MODERATE rating becomes LOW.
_INFLOW_EDGE_NOTE = (
    "The stream enters a lifting surface through its trailing edge, and the free-stream wake of these strips "
    "lies over the surface. The strips are a long part of the edge or have a large circulation, so the loads "
    "can change with the mesh. The rating is at most LOW."
)


def _wake_core_rows(lattice: VortexLattice, forward: bool, groups: np.ndarray) -> tuple:
    """Select possible target rows and keep the squared strip radii [m^2].

    For a ray with non-negative x direction and zero y direction, the
    y gap is constant. A negative x gap can only grow in magnitude.
    Both give lower bounds on the distance. Keep complete rows so the
    projection has the same shape along the strip axis as the full scan.
    """
    from ventorum.geometry.lattice import CROSS_SURFACE_CORE_FRACTION

    source2 = lattice.rc.reshape(-1, lattice.n_chord).max(axis=1)**2
    target2 = (CROSS_SURFACE_CORE_FRACTION * lattice.width)**2
    batches = []
    if forward:
        # A straight wing often needs no pair tests at all.
        gap = min(lattice.wake_left[:, 0].min(), lattice.wake_right[:, 0].min()) - lattice.cp[:, 0].max()
        limit2 = source2.max()
        if (groups != groups[0]).any():
            limit2 += target2.max()
        if gap > 0.0 and gap * gap >= limit2:
            return source2, target2, batches

    # Preserve the original block and side order even when rows drop out.
    block = max(1, 65536 // lattice.n_strips)
    for start in range(0, lattice.n_panels, block):
        rows = np.arange(start, min(start + block, lattice.n_panels))
        if forward:
            strips = lattice.panel_strip[rows]
            radius2 = source2 + (groups[strips, None] != groups) * target2[strips, None]
            points = lattice.cp[rows]
        for side, origins in enumerate((lattice.wake_left, lattice.wake_right)):
            if forward:
                dx = np.minimum(points[:, None, 0] - origins[:, 0], 0.0)
                dy = points[:, None, 1] - origins[:, 1]
                keep = ((dx * dx < radius2) & (dy * dy < radius2)).any(axis=1)
                if keep.any():
                    batches.append((rows[keep], side))
            else:
                batches.append((rows, side))
    return source2, target2, batches


def _wake_core_selection(lattice: VortexLattice, forward: bool, groups: np.ndarray) -> tuple:
    """Reuse a row selection only while all its inputs have the same values."""
    from ventorum.geometry import lattice as lattice_module

    cache = lattice.geom_cache
    if not hasattr(cache, "__dict__"):
        return _wake_core_rows(lattice, forward, groups)

    # The owner of a read-only view can still edit its storage. Compare
    # exact bytes in logical order, including the type and shape of each array.
    inputs = (lattice.cp, lattice.wake_left, lattice.wake_right, lattice.panel_strip,
              lattice.panel_length, lattice.width, lattice.core_width, groups)
    # The source core radii (lattice.rc) and the target core radii use the
    # module core fractions when this function runs. Keep them in the key.
    geometry = (lattice.n_chord, lattice.n_panels, lattice.n_strips,
                lattice_module.CORE_RADIUS_FRACTION, lattice_module.CROSS_SURFACE_CORE_FRACTION,
                [(a.shape, a.dtype, a.tobytes()) for a in inputs])
    # Keep the selection outside stored histories. A clear of the mapping
    # leaves these attributes in place, so check the contents on every use.
    key = "_wake_rows_forward" if forward else "_wake_rows_general"
    entry = getattr(cache, key, None)
    if entry is not None and entry[0] == geometry:
        return entry[1]
    rows = _wake_core_rows(lattice, forward, groups)
    setattr(cache, key, (geometry, rows))
    return rows


#: Relative margin [-] of the wake-core prefilter. The rounding of the
#: full scan and of the prefilter changes a squared gap by less than
#: 4e-15 times the squared extent of the lattice [m^2], and a projected
#: gap by less than 2e-15 times the size of the lattice [m]. The margin
#: is more than 250 times larger, so the prefilter never drops a pair
#: that the scan can find inside a core. These round-off bounds are
#: for float64 arrays. The prefilter does not run for other float types
#: (see :func:`_wake_core_band`).
_WAKE_CORE_MARGIN = 1e-12

#: Largest y component [-] of a unit ray for the wake-core prefilter. The
#: band axis is the y axis minus its component along the ray, so its length
#: before the normalisation is at least 0.71 and its rounding stays small.
#: A ray with a larger y component uses the full scan.
_WAKE_CORE_MAX_LATERAL = 0.7

#: Smallest size [pairs] of the full wake-core scan for which the prefilter
#: runs: the number of (control point, strip ray) pairs that the scan projects,
#: that is the rows of all its batches times the number of strips. The
#: prefilter costs about 0.2 to 0.3 ms for each ray with a cold geometry cache,
#: and the scan costs about 45 to 100 ns for each pair. For a ray without a
#: note the prefilter breaks even at about 4 000 pairs. A ray with a note pays
#: the prefilter and then the scan of one batch, so below about 16 000 pairs
#: the scan is faster for it by more than 30 percent. The value was measured
#: on wing-tail lattices of 192 to 204 800 pairs, with and without a note, in
#: free stream and in sideslip, with a cold and with a warm geometry cache.
_WAKE_CORE_MIN_PAIRS = 16384

#: Largest share [-] of the pairs of one batch that the prefilter keeps as
#: candidates. A batch with more candidates goes to the full scan. A
#: candidate costs about twice as much as a pair of the scan (index arrays and
#: gathers, measured on batches where every pair is a candidate), so the
#: candidate test of a batch costs at most about half of its scan. The
#: candidate arrays hold at most this share of the 65536 pairs of a batch,
#: less than the arrays of the scan.
_WAKE_CORE_DENSE_FRACTION = 0.25

#: Largest number of candidate pairs [pairs] that one lattice keeps for the
#: rays with a zero y component. The y axis is the band axis of these rays, so
#: the candidates do not depend on the ray, and a sweep in angle of attack
#: finds them again. A pair takes 32 bytes, so the limit is about 2 MB. A
#: batch that does not fit is computed again for each ray.
_WAKE_CORE_CACHE_PAIRS = 65536


def _wake_core_band(lattice: VortexLattice, groups: np.ndarray, selection: tuple) -> tuple | None:
    """Return the direction-free bounds of the prefilter, or None if the prefilter does not apply.

    The prefilter does not apply when an input is not finite or not float64:
    the margin :data:`_WAKE_CORE_MARGIN` covers the round-off of float64 only.

    Parameters
    ----------
    lattice : VortexLattice
        Vortex lattice geometry.
    groups : numpy.ndarray
        Core group of each strip, shape (n_strips,).
    selection : tuple
        ``(source2, target2, batches)`` of :func:`_wake_core_selection`.

    Returns
    -------
    tuple or None
        ``(margin2, half)``: the squared-gap margin [m^2] and, for each
        panel row, the half width [m] of its band. The band contains
        every ray origin whose gap to the row can be below the core
        radius.
    """
    source2, target2, _ = selection
    arrays = (lattice.cp, lattice.wake_left, lattice.wake_right)
    if any(a.dtype != np.float64 for a in arrays + (source2, target2)):
        return None
    # Bounds of every offset length and of every point distance from the origin [m].
    # A NaN or an infinity in an array gives a NaN or an infinity in its bounds.
    low = np.minimum.reduce([a.min(axis=0) for a in arrays])
    high = np.maximum.reduce([a.max(axis=0) for a in arrays])
    if not (np.isfinite(low).all() and np.isfinite(high).all()
            and np.isfinite(source2).all() and np.isfinite(target2).all()):
        return None
    extent = high - low
    reach2 = float(extent @ extent)
    size = math.sqrt(3.0) * float(max(-low.min(), high.max()))
    margin2 = _WAKE_CORE_MARGIN * reach2
    # Upper bound of the squared core radius of each row [m^2]: the largest
    # source core plus the target core of the row, if a strip has another group.
    limit2 = float(source2.max())
    if (groups != groups[0]).any():
        radius2 = limit2 + target2[lattice.panel_strip]
    else:
        radius2 = np.full(lattice.n_panels, limit2)
    half = (np.sqrt(radius2 + margin2) * (1.0 + _WAKE_CORE_MARGIN)
            + _WAKE_CORE_MARGIN * (size + math.sqrt(reach2)))
    return margin2, half


def _wake_core_frame(lattice: VortexLattice, axis: np.ndarray, half: np.ndarray) -> tuple:
    """Return the bands of the control points and the sorted ray origins along *axis*.

    Parameters
    ----------
    lattice : VortexLattice
        Vortex lattice geometry.
    axis : numpy.ndarray
        Unit vector [-] normal to the ray, shape (3,).
    half : numpy.ndarray
        Half width of the band of each panel row [m], shape (n_panels,).

    Returns
    -------
    tuple
        ``(lower, upper, sides)``: the lower and upper end of the band of
        each control point along the axis [m], each shape (n_panels,), and
        for the left and the right ray origins a pair ``(order, ordered)``
        with the strip indices sorted by their component along the axis,
        and the sorted components [m], each shape (n_strips,).
    """
    sides = []
    for edge in (lattice.wake_left, lattice.wake_right):
        keys = edge @ axis
        order = np.argsort(keys, kind="stable")
        sides.append((order, keys[order]))
    along = lattice.cp @ axis
    return along - half, along + half, sides


def _wake_core_plan(lattice: VortexLattice, direction: np.ndarray, groups: np.ndarray,
                    selection: tuple) -> tuple | None:
    """Return the data of the prefilter for one ray, or None when the full scan must run.

    A pair (control point, strip ray) gives the note only when its
    squared gap to the ray [m^2] is below the squared core radius
    ``rc2`` [m^2]. The gap to the ray is at least the gap to the
    infinite line along the ray, and that gap is at least the
    component of the offset along a unit vector ``u`` normal to the
    ray. For a ray with zero y component, ``u`` is the y axis.
    Otherwise ``u`` is the y axis minus its component along the ray,
    normalised (up to :data:`_WAKE_CORE_MAX_LATERAL`). Each row has
    an upper bound of ``rc2``: the largest source core plus the
    target core of its strip. ``lattice.geom_cache`` keeps the
    direction-free bounds, and for the y axis the bands, the sorted
    ray origins and a limited number of candidate pairs, while it keeps
    the same row selection.

    The prefilter does not apply to a small scan (see
    :data:`_WAKE_CORE_MIN_PAIRS`), to a ray that is not finite, not a
    unit vector or too lateral, and to inputs that are not finite
    float64 arrays.

    Parameters
    ----------
    lattice : VortexLattice
        Vortex lattice geometry.
    direction : numpy.ndarray
        Ray direction [-] in body axes, shape (3,).
    groups : numpy.ndarray
        Core group of each strip, shape (n_strips,).
    selection : tuple
        ``(source2, target2, batches)`` of :func:`_wake_core_selection`.

    Returns
    -------
    tuple or None
        ``(d, margin2, frame, store)``: the ray as float64 [-], the
        squared-gap margin [m^2], the result of :func:`_wake_core_frame`
        and the dict of the kept candidate pairs of each batch (None for a
        ray with a non-zero y component).
    """
    batches = selection[2]
    if lattice.n_strips * sum(len(rows) for rows, _ in batches) < _WAKE_CORE_MIN_PAIRS:
        return None
    d = np.asarray(direction, dtype=float)
    if d.shape != (3,) or not np.isfinite(d).all():
        return None
    norm2 = float(d @ d)
    if abs(norm2 - 1.0) > 1e-6 or abs(d[1]) > _WAKE_CORE_MAX_LATERAL:
        return None
    cache = lattice.geom_cache
    stored = hasattr(cache, "__dict__")
    # One entry for each row selection of _wake_core_warning. The same
    # selection object means equal inputs (see _wake_core_selection). The
    # module constants that the kept data depend on are part of the check.
    name = "_wake_band_forward" if d[0] >= 0.0 and d[1] == 0.0 else "_wake_band_general"
    constants = (_WAKE_CORE_MARGIN, _WAKE_CORE_DENSE_FRACTION)
    entry = getattr(cache, name, None) if stored else None
    if entry is None or entry[0] is not selection or entry[4] != constants:
        entry = [selection, _wake_core_band(lattice, groups, selection), None, {}, constants]
        if stored:
            setattr(cache, name, entry)
    if entry[1] is None:
        return None
    margin2, half = entry[1]
    if d[1] == 0.0:
        # The y axis is normal to the ray, and the bands and candidates do not depend on the ray.
        if entry[2] is None:
            entry[2] = _wake_core_frame(lattice, np.array([0.0, 1.0, 0.0]), half)
        return d, margin2, entry[2], entry[3]
    axis = d * (-d[1] / norm2)
    axis[1] += 1.0
    axis /= math.sqrt(float(axis @ axis))
    return d, margin2, _wake_core_frame(lattice, axis, half), None


def _wake_core_pairs(lattice: VortexLattice, groups: np.ndarray, selection: tuple, plan: tuple,
                     index: int) -> tuple | None:
    """Return the candidate pairs of the batch *index*, or None if the batch has too many.

    A binary search on the sorted components of the ray origins keeps
    only the pairs inside the band of their row. A batch with more
    candidates than :data:`_WAKE_CORE_DENSE_FRACTION` times its pairs
    returns None, so the candidate arrays of one batch stay smaller than
    the arrays of the scan of that batch (at most 65536 pairs). For a ray
    with a zero y component, the plan holds a dict that keeps the result
    of each batch while the kept pairs of the lattice stay within
    :data:`_WAKE_CORE_CACHE_PAIRS`.

    Parameters
    ----------
    lattice : VortexLattice
        Vortex lattice geometry.
    groups : numpy.ndarray
        Core group of each strip, shape (n_strips,).
    selection : tuple
        ``(source2, target2, batches)`` of :func:`_wake_core_selection`.
    plan : tuple
        Result of :func:`_wake_core_plan`.
    index : int
        Index of the batch in ``selection[2]``.

    Returns
    -------
    tuple or None
        ``(offset, rc2)``: the offset from the ray origin to the control
        point of each candidate [m], shape (n_candidates, 3), and its
        squared core radius [m^2], shape (n_candidates,). None when the
        batch has too many candidates.
    """
    source2, target2, batches = selection
    rows, side = batches[index]
    _, _, (lower, upper, sides), store = plan
    if store is not None and index in store:
        return store[index]
    order, ordered = sides[side]
    lo = np.searchsorted(ordered, lower[rows], side="left")
    counts = np.searchsorted(ordered, upper[rows], side="right") - lo
    total = int(counts.sum())
    if total > _WAKE_CORE_DENSE_FRACTION * len(rows) * lattice.n_strips:
        result = None
    else:
        pair_rows = np.repeat(rows, counts)
        cand = order[np.arange(total) - np.repeat(np.cumsum(counts) - counts - lo, counts)]
        strips = lattice.panel_strip[pair_rows]
        offset = lattice.cp[pair_rows] - (lattice.wake_left, lattice.wake_right)[side][cand]
        result = offset, source2[cand] + (groups[cand] != groups[strips]) * target2[strips]
    if store is not None:
        # Other threads can insert into the store of a shared lattice, and a loop over the
        # dict would fail. The copy is atomic. The count is a bound for the memory only, so
        # two threads that insert at the same time can exceed the limit by one batch each.
        kept_pairs = sum(len(kept[1]) for kept in list(store.values()) if kept is not None)
        if result is None or kept_pairs + total <= _WAKE_CORE_CACHE_PAIRS:
            store[index] = result
    return result


def _wake_core_possible(lattice: VortexLattice, groups: np.ndarray, selection: tuple, plan: tuple,
                        index: int) -> bool:
    """Return False only if no pair of the batch *index* can be inside a wake core.

    The candidates of one batch (:func:`_wake_core_pairs`) get the
    projection of the scan, and the test adds the margin
    :data:`_WAKE_CORE_MARGIN`. A batch with too many candidates returns
    True without the projection.

    Parameters
    ----------
    lattice : VortexLattice
        Vortex lattice geometry.
    groups : numpy.ndarray
        Core group of each strip, shape (n_strips,).
    selection : tuple
        ``(source2, target2, batches)`` of :func:`_wake_core_selection`.
    plan : tuple
        Result of :func:`_wake_core_plan`.
    index : int
        Index of the batch in ``selection[2]``.

    Returns
    -------
    bool
        True when the full scan must test the batch.
    """
    pairs = _wake_core_pairs(lattice, groups, selection, plan, index)
    if pairs is None:
        return True
    offset, rc2 = pairs
    if len(rc2) == 0:
        return False
    d, margin2 = plan[:2]
    gap = offset - np.maximum(offset @ d, 0.0)[:, None] * d
    return bool(((gap * gap).sum(axis=1) < (rc2 + margin2) * (1.0 + _WAKE_CORE_MARGIN)).any())


def _wake_core_scan(lattice: VortexLattice, direction: np.ndarray, groups: np.ndarray,
                    source2: np.ndarray, target2: np.ndarray, batches: list) -> str | None:
    """Test all pairs of *batches* in order and return the note of the first hit, or None.

    Distances [m] and squared core radii [m^2] use the full projection
    on each row and strip, so the note gives the exact gap.
    """
    edges = (lattice.wake_left, lattice.wake_right)
    for rows, side in batches:
        strips = lattice.panel_strip[rows]
        rc2 = source2 + (groups[strips, None] != groups) * target2[strips, None]
        delta = lattice.cp[rows, None] - edges[side]
        delta -= np.maximum(delta @ direction, 0.0)[..., None] * direction
        distance2 = np.einsum("ijk,ijk->ij", delta, delta)
        hit = distance2 < rc2
        if hit.any():
            i, j = np.unravel_index(hit.argmax(), hit.shape)
            return (
                f"{_WAKE_CORE_PREFIX}{j} passes within one core radius of control point "
                f"{rows[i]}. The gap is {math.sqrt(distance2[i, j]):.4g} m and the core "
                f"radius is {math.sqrt(rc2[i, j]):.4g} m. Check the loads on a second mesh."
            )
    return None


def _wake_core_warning(lattice: VortexLattice, direction: np.ndarray) -> str | None:
    """Return the VLM trust note for a control point inside a wake core.

    Use the unit ray direction [-] of this case in body axes. Distances
    and core radii are in m. All chord rows of a strip shed the same
    two rays. Check the largest source core and add the target core in
    quadrature only between different sheets, as in the velocity kernel.
    A conservative prefilter skips each batch of rows that cannot hit
    (:func:`_wake_core_plan`). The full scan tests every other batch in
    order and writes the note of the first hit, so the note is the one of
    the scan of all batches.
    """
    forward = direction[0] >= 0.0 and direction[1] == 0.0
    # Equal copies can share the rows. Always project with this copy's edges and groups.
    groups = lattice.strip_core_group
    if groups is None:
        groups = lattice.strip_surface
    selection = _wake_core_selection(lattice, forward, groups)
    source2, target2, batches = selection
    if not batches:
        return None
    plan = _wake_core_plan(lattice, direction, groups, selection)
    if plan is None:
        return _wake_core_scan(lattice, direction, groups, source2, target2, batches)
    for index, batch in enumerate(batches):
        if _wake_core_possible(lattice, groups, selection, plan, index):
            note = _wake_core_scan(lattice, direction, groups, source2, target2, [batch])
            if note is not None:
                return note
    return None


def trailing_edge_clearance(lattice: VortexLattice | None, ground: GroundPlane | None) -> float | None:
    """Return the smallest trailing-edge height divided by the local chord.

    Parameters
    ----------
    lattice : VortexLattice or None
        Vortex lattice geometry.
    ground : GroundPlane or None
        Ground plane, or None for free air.

    Returns
    -------
    float or None
        Smallest trailing-edge clearance as a fraction of the local chord [-],
        or None in free air (when *ground* is None).
    """
    if ground is None or lattice is None or getattr(lattice, "n_strips", 0) == 0:
        return None
    if not (hasattr(lattice, "te_left") and hasattr(lattice, "te_right") and hasattr(lattice, "chord")):
        return None
    h_l = ground.height(lattice.te_left)
    h_r = ground.height(lattice.te_right)
    # Divide the height of each strip end by the chord at that end. A strip
    # mean chord gives a wrong local ratio at a tapered tip.
    if getattr(lattice, "surfaces", None):
        return min(
            float(np.min(height[s.strips] / np.maximum(chord, 1e-300)))
            for s in lattice.surfaces
            for height, chord in ((h_l, s.edge_chord[:-1]), (h_r, s.edge_chord[1:]))
        )
    chord = np.maximum(np.asarray(lattice.chord, dtype=float), 1e-300)
    return float(np.min(np.minimum(h_l, h_r) / chord))


def _may_have_inflow_edge(lattice: VortexLattice, direction: np.ndarray) -> bool:
    """Return False when the wake leaves the surface through the trailing edge of each strip.

    This is a fast bound for the cases of a sweep. Let ``v = t x n`` be the
    outward vector of the trailing edge of a strip in its own surface [m]. The
    width ``d . v`` of its wake (:func:`ventorum.aero.vortex._wake_outflow_width`)
    is positive on each strip when ``dx > max|vy / vx| |dy| + max|vz / vx| |dz|``.
    The two slopes [-] depend only on the lattice. They are a side-car
    attribute of ``lattice.geom_cache``.

    Parameters
    ----------
    lattice : VortexLattice
        Lattice of the case.
    direction : numpy.ndarray
        Unit wake direction *d* of the case [-], shape (3,).

    Returns
    -------
    bool
        False when no strip has an inflow edge. After True, measure the widths.
    """
    edges = lattice.te_left, lattice.te_right, lattice.normal
    # Keep the slopes out of stored histories: a history keeps the lattice and the items of its cache.
    cache = lattice.geom_cache
    known = getattr(cache, "_te_outflow_slopes", None)
    # A copy of the lattice can have new arrays and the old cache.
    if known is None or any(old is not new for old, new in zip(known[0], edges, strict=True)):
        out = np.cross(edges[1] - edges[0], edges[2])
        slopes = (math.inf, math.inf)
        if np.all(out[:, 0] > 0.0):
            slopes = tuple((np.abs(out[:, 1:]) / out[:, :1]).max(axis=0).tolist())
        known = edges, slopes
        if hasattr(cache, "__dict__"):
            cache._te_outflow_slopes = known
    dx, dy, dz = direction.tolist()
    # The factor covers the round-off of a width. Infinity times 0 is not a number, and the result is then True.
    return not known[1][0] * abs(dy) + known[1][1] * abs(dz) < (1.0 - 1e-9) * dx


def _inflow_wake_load(
    lattice: VortexLattice, spanwise_list: Sequence[SpanwiseResult], direction: np.ndarray,
) -> dict | None:
    """Measure the load of the strips whose trailing edge lets the stream in.

    The free-stream wake of such an inflow strip lies over its own surface.
    There, a change of the circulation of the strip and an equal change of the
    circulation of the panels behind it along the stream cancel, so the flow
    equations do not determine the circulation. The discrete system then has an
    eigenvalue near zero of either sign, and the circulation of the inflow
    strips can take any size (docs/theory/vortex_lattice.md, "Wake outflow in
    sideslip"). In a sound solution it falls from the inner end of the inflow
    strips to the tip. So a large value shows a wrong solution.

    Each core group (one vortex sheet) is measured alone. The elliptic loading
    at the inner end of the inflow strips is ``sqrt(1 - (1 - 2 p)^2)`` of its
    largest value, with *p* the span share of these strips [-].

    Parameters
    ----------
    lattice : VortexLattice
        Lattice of the case.
    spanwise_list : sequence of SpanwiseResult
        Spanwise results of the case, one per surface of the lattice.
    direction : numpy.ndarray
        Unit wake direction of the case [-], shape (3,).

    Returns
    -------
    dict or None
        None without a loaded inflow strip, or when the case needs no limit.
        Else the values of the worst sheet: ``surface`` (name), ``strips``
        (number of inflow strips), ``span`` (their span share), ``ratio``
        (their largest circulation over that of the outflow strips), ``limit``
        (its limit), ``lift`` (their wake lift over that of the outflow
        strips), all [-], and ``rating`` (the best rating of the result,
        ``"LOW"`` or ``"UNRELIABLE"``).
    """
    if not _may_have_inflow_edge(lattice, direction):
        return None
    from ventorum.aero.vortex import _wake_outflow_width

    left, right = lattice.te_left, lattice.te_right
    width = _wake_outflow_width(left, right, direction, lattice.normal)
    # The round-off of the ends must not make an inflow strip of an edge parallel to the stream.
    inflow = width < -1e-9 * np.abs(right - left).sum(axis=1)
    if not inflow.any():
        return None
    gamma = np.zeros(lattice.n_strips)
    for surf, sw in zip(lattice.surfaces, spanwise_list):
        gamma[surf.strips] = np.abs(sw.gamma)
    if not np.isfinite(gamma).all():
        return None  # Another rule names a value that is not finite.
    groups = lattice.strip_core_group
    if groups is None:
        groups = lattice.strip_surface
    worst = None
    for group in np.unique(groups[inflow]):
        sheet = groups == group
        entry, rest = sheet & inflow, sheet & ~inflow
        if gamma[sheet].max() <= _INFLOW_LOAD_FLOOR * gamma.max():
            continue
        span = float(lattice.width[entry].sum() / lattice.width[sheet].sum())
        elliptic = math.sqrt(1.0 - (1.0 - 2.0 * min(span, 0.5)) ** 2)
        limit = min(max(_INFLOW_CIRCULATION_LIMIT, _INFLOW_ELLIPTIC_LIMIT * elliptic), _INFLOW_CIRCULATION_MAX)
        top = float(gamma[rest].max(initial=0.0))
        outflow = float((gamma[rest] * width[rest]).sum())
        ratio = float(gamma[entry].max()) / top if top > 0.0 else math.inf
        lift = float((gamma[entry] * -width[entry]).sum()) / outflow if outflow > 0.0 else math.inf
        past = ratio > limit or lift > _INFLOW_LIFT_LIMIT
        if not past and ratio <= _INFLOW_LOW_FRACTION * limit and span <= _INFLOW_SPAN_LIMIT:
            continue
        severity = past, max(ratio / limit, lift / _INFLOW_LIFT_LIMIT)
        if worst is None or severity > worst[0]:
            index = int(lattice.strip_surface[np.flatnonzero(entry)[0]])
            worst = severity, {
                "surface": lattice.surfaces[index].name, "strips": int(entry.sum()), "span": span, "ratio": ratio,
                "limit": limit, "lift": lift, "rating": "UNRELIABLE" if past else "LOW",
            }
    return None if worst is None else worst[1]


def mean_line_lattice(lattice: VortexLattice | None) -> bool:
    """Return True when a surface of the lattice lies on a cambered section mean line.

    Only then :func:`mean_line_strip_jump` gives a value. The test uses only
    the lattice geometry, so a batch can do it once per lattice.

    Parameters
    ----------
    lattice : VortexLattice or None
        Vortex lattice geometry.

    Returns
    -------
    bool
        True when the lattice has strips on a cambered mean line and its
        mean surface has a camber offset.
    """
    camber = getattr(lattice, "geometric_camber", None)
    if lattice is None or camber is None or not np.any(camber):
        return False
    return bool(getattr(lattice, "has_camber_offset", True))


def mean_line_strip_jump(lattice: VortexLattice | None, spanwise_list: Sequence | None) -> float | None:
    """Return the largest change of the strip lift between neighbouring strips on a mean-line lattice.

    Only surfaces whose lattice lies on a cambered section mean line count,
    and strips at a deflected control (and their neighbours) are left out,
    because a deflection changes the strip lift by design. Straight
    horseshoe legs on such a lattice left the curved mean surface; with
    narrow strips they passed close to the control points of other strips,
    the linear system was near-singular, and the strip lift oscillated from
    strip to strip. The legs now follow the mean surface
    (``VortexLattice.leg_next``); the value stays as a diagnostic of an
    ill-conditioned mean-line solve.

    Parameters
    ----------
    lattice : VortexLattice or None
        Vortex lattice geometry.
    spanwise_list : sequence of SpanwiseResult or None
        Spanwise results, one per surface of the lattice.

    Returns
    -------
    float or None
        Largest absolute difference of the strip lift coefficient between
        neighbouring strips of one surface [-], or None when no surface lies
        on a cambered mean line.
    """
    if spanwise_list is None or not mean_line_lattice(lattice):
        return None
    camber = lattice.geometric_camber
    control = np.zeros(lattice.n_strips, dtype=bool)
    eta = np.abs(np.asarray(lattice.eta, dtype=float))
    for info in getattr(lattice, "control_info", []) or []:
        if float(info.get("deflection_rad", 0.0)) == 0.0:
            continue
        s_idx = info.get("surface_index")
        if s_idx is not None:
            sf = next((s for s in lattice.surfaces if s.index == s_idx), None)
        else:
            sf = next((s for s in lattice.surfaces if s.name == info.get("surface")), None)
        if sf is None:
            continue
        idx = np.arange(sf.strips.start, sf.strips.stop)
        lo = float(info.get("eta_start_eff", 0.0)) - 0.05
        hi = float(info.get("eta_end_eff", 1.0)) + 0.05
        control[idx[(eta[idx] >= lo) & (eta[idx] <= hi)]] = True
    field = getattr(lattice, "geom_cache", {}).get("flap_field", {})
    if "crossing" in field:
        # The join of a control of another surface turns these strips.
        turned = field["crossing"] & np.any(field["angle"] != 0.0, axis=1)
        control |= turned | np.r_[turned[1:], False] | np.r_[False, turned[:-1]]
    jump = 0.0
    for sf, sw in zip(lattice.surfaces, spanwise_list):
        cl = np.asarray(getattr(sw, "Cl", []), dtype=float)
        idx = np.arange(sf.strips.start, sf.strips.stop)
        if cl.shape[0] != idx.shape[0] or idx.shape[0] < 2:
            continue
        use = camber[idx[:-1]] & camber[idx[1:]] & ~control[idx[:-1]] & ~control[idx[1:]]
        if np.any(use):
            jump = max(jump, float(np.max(np.abs(np.diff(cl))[use])))
    return jump


def _robust_value(stats: dict, array_key: str, max_key: str, percentile: float, default: float) -> tuple[float, bool]:
    """Return a percentile of a per-panel array of *stats*, or its maximum value.

    Parameters
    ----------
    stats : dict
        Mesh statistics (:func:`ventorum.panel3d.mesh.check_mesh`).
    array_key : str
        Key of the per-panel array (for example ``"aspect_ratio"``).
    max_key : str
        Key of the maximum value, used when the array is absent or empty.
    percentile : float
        Percentile of the array [%], from 0 to 100.
    default : float
        Value when the statistics have neither key.

    Returns
    -------
    tuple of (float, bool)
        The value and True when it is the percentile of the array (False
        when it is the maximum value or the default).
    """
    arr = stats.get(array_key)
    if arr is not None:
        values = np.asarray(arr, dtype=float).ravel()
        values = values[np.isfinite(values)]
        if values.size:
            return float(np.percentile(values, percentile)), True
    return float(stats.get(max_key, default)), False


#: Texts of the two levels of the 3D panel discretization-error indicators.
_RESOLUTION_TEXT = {
    1: "the mesh error is probably above 2 % in CL or 4 % in CDi.",
    2: "the mesh error is probably above 5 % in CL or 10 % in CDi.",
}


def _percentile_name(percentile: float, quantity: str) -> str:
    """Return "the median <quantity>" or "the <q>th percentile of the <quantity>"."""
    if float(percentile) == 50.0:
        return f"the median {quantity}"
    return f"the {percentile:g}th percentile of the {quantity}"


def _body_moment_error(info: Mapping[str, Any]) -> tuple[float, float]:
    """Return the two parts of the predicted Munk moment error of a body mesh [-]: the volume part and the corner part.

    *info* is an entry ``body_meshes`` of the mesh statistics with ``profile``,
    ``volume_error`` [-] and ``corner_sum`` [-]. An unknown profile takes the
    largest volume factor, and an entry without the sum has no corner part.
    """
    factor = _PANEL3D_BODY_VOLUME_FACTOR.get(str(info.get("profile", "linear")), max(_PANEL3D_BODY_VOLUME_FACTOR.values()))
    return factor * abs(float(info["volume_error"])), _PANEL3D_BODY_CORNER_ERROR * float(info.get("corner_sum", 0.0))


def panel3d_body_checks(
    mesh_stats: dict | None,
) -> tuple[dict[str, float], list[str], list[str]]:
    """Return the body rules of the 3D panel method: penalties, warnings and recommendations.

    The rules read the body entries of the mesh statistics of
    :func:`ventorum.panel3d.mesh.check_mesh`:

    * ``body_meshes``: one dict per body with ``name``, ``n_rings`` (axial
      base intervals before the closure rings, the ``n_rings`` argument of
      :func:`ventorum.panel3d.body_mesh.mesh_body`), ``n_circ``
      (circumferential panels of a full ring) and ``n_panels`` (full body
      mesh panels) [-], and from the 3D panel solver ``profile``,
      ``volume_error`` (enclosed volume of the mesh over the exact body
      volume, minus one) [-], and ``corner_deg`` [deg] and ``corner_sum`` [-]
      for the convex corners of a body with straight lines between its
      stations (:func:`ventorum.panel3d.body_mesh._body_corners`). The graded
      rule: the predicted Munk moment error of a body mesh is the factor of
      its profile in ``_PANEL3D_BODY_VOLUME_FACTOR`` times the absolute volume
      error, plus ``_PANEL3D_BODY_CORNER_ERROR`` times ``corner_sum``. The
      penalty factor ``body_resolution`` is one minus :func:`error_score` of
      the largest predicted error. A predicted error
      in the MODERATE band or above (2 % or more) also gives a warning and a
      recommendation. An entry without ``volume_error`` uses the count rule:
      a body mesh below the default counts of
      :data:`ventorum.panel3d.body_mesh.BODY_N_RINGS` and
      :data:`ventorum.panel3d.body_mesh.BODY_N_CIRC` gets a warning and the
      penalty :data:`PANEL3D_PENALTY_BODY_RESOLUTION`.
    * ``blunt_ends`` of each entry: the ends ("nose", "tail") that the body
      mesh closes with a flat disk. A body with a blunt end gets a warning
      (a flat nose and a base disk each get their own text) and the penalty
      factor ``body_blunt_end``
      (``_PANEL3D_PENALTY_BODY_BLUNT_END``, an interim owner rule until a
      base-separation model exists).
    * ``n_panels_total``: solved panels of the configuration [-]. Above
      :data:`PANEL3D_TOTAL_PANEL_WARN` (8000) the result gets a warning
      without a penalty. The hard cap of :data:`PANEL3D_TOTAL_PANEL_CAP`
      (10000) is refused by the solver before the solve.

    Parameters
    ----------
    mesh_stats : dict or None
        Mesh statistics. A dict without the body entries gives no rules.

    Returns
    -------
    tuple of (dict, list of str, list of str)
        Penalties by factor name, warnings and recommendations.
    """
    penalties: dict[str, float] = {}
    warnings: list[str] = []
    recommendations: list[str] = []
    if not mesh_stats:
        return penalties, warnings, recommendations
    body_meshes = mesh_stats.get("body_meshes") or []
    if body_meshes:
        from ventorum.panel3d.body_mesh import BODY_N_CIRC, BODY_N_RINGS

        def advice(entries) -> str:
            """Return the body mesh advice: the default counts, or the cap when the default is refused."""
            if any(bool(info.get("default_mesh_refused", False)) for info in entries):
                return ("Raise panel_body_n_rings and panel_body_n_circ as far as the 2000-panel "
                        "body cap allows (the default 32 x 32 mesh is refused for this body), and "
                        "check the moment with a finer body mesh.")
            return ("Use the default body mesh counts (panel_body_n_rings=32 and "
                    "panel_body_n_circ=32, or n_rings and n_circ of mesh_body for a direct "
                    "call) and check the moment with a finer body mesh.")

        graded = [info for info in body_meshes if info.get("volume_error") is not None]
        counted = [info for info in body_meshes if info.get("volume_error") is None]
        if graded:
            predicted = []
            for info in graded:
                volume_part, corner_part = _body_moment_error(info)
                predicted.append((volume_part + corner_part, corner_part, float(info["volume_error"]), info))
            worst = max(item[0] for item in predicted)
            penalties["body_resolution"] = 1.0 - error_score(worst)
            large = [item for item in predicted if item[0] >= ERROR_BAND_HIGH]
            if large:
                parts = "; ".join(
                    f"{str(info.get('name', 'Body'))!r} ({int(info.get('n_rings', BODY_N_RINGS))} x "
                    f"{int(info.get('n_circ', BODY_N_CIRC))}): volume error {100.0 * volume_error:+.2f} %, "
                    + (f"largest corner {info['corner_deg']:.0f} deg, " if corner_part else "")
                    + f"predicted Munk moment error about {100.0 * error:.1f} % (band {error_band(error)})"
                    for error, corner_part, volume_error, info in large
                )
                warnings.append(
                    f"Body mesh error: {parts}. The predicted error is the volume factor of the body "
                    "profile times the error of the enclosed volume of the body mesh "
                    "(validation/panel3d_body_mesh.py --volume-table)"
                    + (", plus a part for the corners of a body with straight lines between its stations and the axial "
                       "length of the panels there (--corner-table)." if any(item[1] for item in large) else ".")
                )
                recommendations.append(advice([info for _, _, _, info in large]))
                steep = [repr(str(info.get("name", "Body"))) for error, corner_part, _, info in large if corner_part > 0.5 * error]
                if steep:
                    recommendations.append(
                        f"The corners of body {', '.join(steep)} give the largest part of the predicted error. More axial "
                        "intervals (panel_body_n_rings) make this part smaller, but only slowly. If the real body is round "
                        "at a corner, give more stations with a smaller corner at each."
                    )
        coarse = []
        for info in counted:
            n_rings = int(info.get("n_rings", BODY_N_RINGS))
            n_circ = int(info.get("n_circ", BODY_N_CIRC))
            if n_rings < BODY_N_RINGS or n_circ < BODY_N_CIRC:
                coarse.append((str(info.get("name", "Body")), n_rings, n_circ, info))
        if coarse:
            parts = ", ".join(f"{name!r} ({rings} x {circ})" for name, rings, circ, _ in coarse)
            warnings.append(
                f"Coarse body mesh: body {parts} is below the default body mesh counts "
                f"{BODY_N_RINGS} rings x {BODY_N_CIRC} circumferential panels. The default "
                "counts keep the spheroid Munk moment error below 1 % "
                "(validation/panel3d_body_mesh.py)."
            )
            recommendations.append(advice([info for _, _, _, info in coarse]))
            penalties["body_resolution"] = max(
                penalties.get("body_resolution", 0.0), PANEL3D_PENALTY_BODY_RESOLUTION)
        blunt = [(str(info.get("name", "Body")), list(info.get("blunt_ends") or ())) for info in body_meshes]
        blunt = [(name, ends) for name, ends in blunt if ends]
        if blunt:
            parts = "; ".join(f"body {name!r} has a blunt {' and a blunt '.join(ends)}" for name, ends in blunt)
            warnings.append(_blunt_end_warning(parts, [end for _, ends in blunt for end in ends]))
            recommendations.append(
                "To check the loads, solve the body with a pointed or rounded end in place of each "
                "blunt end and compare."
            )
            penalties["body_blunt_end"] = _PANEL3D_PENALTY_BODY_BLUNT_END
        total = mesh_stats.get("n_panels_total")
        if total is not None and int(total) > PANEL3D_TOTAL_PANEL_WARN:
            warnings.append(
                f"Large panel configuration with bodies: {int(total)} solved panels is above "
                f"{PANEL3D_TOTAL_PANEL_WARN} panels. The dense factorization cost grows with the "
                f"cube of the panel count; the hard cap is {PANEL3D_TOTAL_PANEL_CAP} panels."
            )
            recommendations.append("Reduce n_panels, n_chord or the number of body stations.")
    return penalties, warnings, recommendations


def _panel3d_junction_notes(junction: dict | None, alpha: float, h_over_c: float | None = None) -> list[str]:
    """Return the notes of a 3D panel result with a wing on a body.

    Two notes replace the notes of a separate body. A third note names each
    quantity outside the range of the checks (``_PANEL3D_JUNCTION_FINENESS``,
    ``_PANEL3D_JUNCTION_SWEEP_DEG``, ``_PANEL3D_JUNCTION_ALPHA_DEG``, and in
    ground effect ``_PANEL3D_JUNCTION_CLEARANCE`` and
    ``_PANEL3D_JUNCTION_PLANE_DEG``), and a fourth one a root strip that is too
    narrow for the body panels. In ground effect the note on the wake is
    another one, and there is a note on the height derivatives. No note has a
    penalty.

    Parameters
    ----------
    junction : dict or None
        Entry ``junction`` of the mesh statistics: ``fineness`` [-],
        ``sweep_deg`` (smallest and largest value [deg]),
        ``root_strip_ratio`` [-], and in ground effect ``wake_angle_deg``, the
        angle [deg] from the wake to the free stream. None gives no notes.
    alpha : float
        Angle of attack [rad].
    h_over_c : float or None, optional
        Smallest clearance of the wing and the body over the largest chord [-].
        None is free air.

    Returns
    -------
    list of str
        The notes.
    """
    if not junction:
        return []
    from ventorum.panel3d.junction import JUNCTION_ROOT_STRIP_LIMIT

    if h_over_c is None:
        notes = [_PANEL3D_JUNCTION_WAKE_NOTE, _PANEL3D_JUNCTION_LIFT_NOTE]
    else:
        notes = [_PANEL3D_JUNCTION_GROUND_WAKE_NOTE, _PANEL3D_JUNCTION_LIFT_NOTE, _PANEL3D_JUNCTION_HEIGHT_NOTE]
    parts = []
    low, high = _PANEL3D_JUNCTION_FINENESS
    fineness = float(junction["fineness"])
    if not low * (1.0 - 1e-9) <= fineness <= high * (1.0 + 1e-9):
        parts.append(f"body fineness {fineness:.3g} (checked from {low:g} to {high:g})")
    low, high = _PANEL3D_JUNCTION_SWEEP_DEG
    smallest, largest = (float(v) for v in junction["sweep_deg"])
    if smallest < low - 1e-6 or largest > high + 1e-6:
        outside = smallest if smallest < low - 1e-6 else largest
        parts.append(f"leading-edge sweep {outside:.3g} deg (checked from {low:g} to {high:g} deg)")
    angle = math.degrees(float(alpha))
    if abs(angle) > _PANEL3D_JUNCTION_ALPHA_DEG + 1e-6:
        parts.append(f"angle of attack {angle:.3g} deg (checked up to {_PANEL3D_JUNCTION_ALPHA_DEG:g} deg)")
    if h_over_c is not None and float(h_over_c) < _PANEL3D_JUNCTION_CLEARANCE * (1.0 - 1e-9):
        parts.append(f"smallest clearance {float(h_over_c):.3g} chords (checked from {_PANEL3D_JUNCTION_CLEARANCE:g})")
    tilt = abs(float(junction.get("wake_angle_deg", 0.0)))
    if tilt > _PANEL3D_JUNCTION_PLANE_DEG + 1e-6:
        parts.append(f"ground plane at {tilt:.3g} deg to the free stream (checked up to "
                     f"{_PANEL3D_JUNCTION_PLANE_DEG:g} deg)")
    if parts:
        notes.append(_PANEL3D_JUNCTION_RANGE_NOTE.format(parts="; ".join(parts)))
    ratio = float(junction["root_strip_ratio"])
    if ratio < JUNCTION_ROOT_STRIP_LIMIT * (1.0 - 1e-9):
        notes.append(_PANEL3D_JUNCTION_STRIP_NOTE.format(ratio=ratio, limit=JUNCTION_ROOT_STRIP_LIMIT))
    return notes


def _body_incidences(mesh_stats: dict | None, condition: FlightCondition | None) -> list[tuple[str, float]]:
    """Return the name and the incidence [deg] of each body of the mesh statistics.

    The incidence is the angle between the body axis (``axis`` of each
    ``body_meshes`` entry, nose to tail, geometry axes) and the free-stream
    direction of *condition* (:func:`ventorum.aero.system.freestream_direction`).
    Entries without an axis and a missing condition give no value.
    """
    if not mesh_stats or condition is None:
        return []
    entries = [info for info in mesh_stats.get("body_meshes") or [] if info.get("axis") is not None]
    if not entries:
        return []
    from ventorum.aero.system import freestream_direction

    stream = freestream_direction(float(condition.alpha), float(getattr(condition, "beta", 0.0) or 0.0))
    out = []
    for info in entries:
        axis = np.asarray(info["axis"], dtype=float)
        cosine = float(np.dot(axis, stream) / max(float(np.linalg.norm(axis)), 1e-300))
        out.append((str(info.get("name", "Body")), math.degrees(math.acos(min(1.0, max(-1.0, cosine))))))
    return out


def _body_force_scale(mesh_stats: dict) -> float:
    """Return the ratio [-] of the reference area to the largest body section area.

    A force coefficient on the reference area ``S_ref`` [m^2] of
    *mesh_stats* times this ratio is the force on q times the largest
    section area of the bodies (``largest_section_area`` [m^2] of the
    ``body_meshes`` entries). Without these values the ratio is 1: the
    coefficients are taken as on the largest section area.
    """
    areas = [float(info["largest_section_area"]) for info in mesh_stats.get("body_meshes") or []
             if info.get("largest_section_area") is not None]
    s_ref = mesh_stats.get("S_ref")
    if not areas or s_ref is None or not (_is_finite(s_ref) and float(s_ref) > 0.0 and max(areas) > 0.0):
        return 1.0
    return float(s_ref) / max(areas)


def _body_force_level(entries: Sequence[Mapping]) -> float:
    """Return the level of the pressure force check of the bodies alone [-], on q times the largest section area.

    A linear body has two levels: the values ``linear`` and ``concave`` of
    ``_PANEL3D_BODY_FORCE_LEVELS`` times the square of its largest convex and
    of its largest concave corner over ``_PANEL3D_BODY_FORCE_CORNER_DEG``, on
    its own section area. The larger one counts. The rim of a blunt end is a
    convex corner of 90 deg here: its force has the penalty of the blunt end
    rule. The levels of several linear bodies add. The level is never below
    that of a spheroid.

    Parameters
    ----------
    entries : sequence of mapping
        Entries ``body_meshes`` of the mesh statistics, with ``profile``,
        ``corner_deg`` and ``concave_deg`` [deg], ``blunt_ends`` and
        ``largest_section_area`` [m^2]. An entry without a profile counts as a
        linear body, one without a convex corner has the reference corner, and
        one without an area the largest area.

    Returns
    -------
    float
        The level [-].
    """
    areas = [float(info.get("largest_section_area", 0.0)) for info in entries]
    largest = max(areas, default=0.0)
    level = 0.0
    for info, area in zip(entries, areas):
        if info.get("profile") != "spheroid":
            convex = 90.0 if info.get("blunt_ends") else float(info.get("corner_deg", _PANEL3D_BODY_FORCE_CORNER_DEG))
            own = max(_PANEL3D_BODY_FORCE_LEVELS["linear"] * (convex / _PANEL3D_BODY_FORCE_CORNER_DEG) ** 2,
                      _PANEL3D_BODY_FORCE_LEVELS["concave"]
                      * (float(info.get("concave_deg", 0.0)) / _PANEL3D_BODY_FORCE_CORNER_DEG) ** 2)
            level += own * (area / largest if area > 0.0 else 1.0)
    if not entries:
        level = _PANEL3D_BODY_FORCE_LEVELS["linear"]
    return max(level, _PANEL3D_BODY_FORCE_LEVELS["spheroid"])


def _body_force_outcome(force: float, entries: Sequence[Mapping[str, Any]]) -> tuple[int, list[str], list[str]]:
    """Return the level of the pressure force of a body alone, with the warnings and the recommendations.

    Parameters
    ----------
    force : float
        Magnitude of the pressure drag on q times the largest section area [-].
        Above a ground plane that is not parallel to the stream it is the
        pressure force along the plane.
    entries : sequence of mapping
        Entries ``body_meshes`` of the mesh statistics. The key ``profile``
        selects the level (``_PANEL3D_BODY_FORCE_LEVELS``). An entry without
        it counts as a linear body.

    Returns
    -------
    tuple of (int, list of str, list of str)
        2 above the level (the strong penalty) and 0 below it, the warnings and
        the recommendations.
    """
    smooth = bool(entries) and all(info.get("profile") == "spheroid" for info in entries)
    limit = _body_force_level(entries)
    if force <= (limit if smooth else min(limit, _PANEL3D_BODY_FORCE_NOTE_LEVEL)):
        return 0, [], []
    size = ("the magnitude of the near-field pressure drag (above a ground plane that is not parallel to the stream, of the "
            f"pressure force along the plane) is {force:.4f} times q times the largest body section area")
    source = "(validation/panel3d_body_mesh.py --force-table)"
    law = "A closed body without a wake has no such force in steady potential flow (d'Alembert's paradox)"
    if smooth:
        return 2, [
            f"Body pressure force check: {size}, above the level {limit:g} of a spheroid {source}. {law}. A correct "
            "solution of a spheroid has a force above this level only on a coarse body mesh very close to the ground or to "
            "another body. In each other case this is probably a wrong solution."
        ], ["Solve the body again with another body mesh (panel_body_n_rings, panel_body_n_circ) and with another "
            "kernel backend (panel_backend), and compare."]
    law += "; a blunt base or a sharp edge gives a spurious force"
    advice = ["Refine the body mesh (panel_body_n_rings, panel_body_n_circ) and compare. A force that does not decrease "
              "with the body mesh comes from a blunt end or a sharp edge."]
    if force > limit:
        return 2, [
            f"Body pressure force check: {size}, above the level {limit:.3g} that the corners at the stations of a body with "
            f"straight lines can explain {source}. {law}. Each mesh of this script with a Munk moment error below 5 % had a "
            "force below this level, so this is probably a wrong solution or a body mesh that is too coarse."
        ], advice
    return 0, [
        f"Body pressure force note: {size}, above {_PANEL3D_BODY_FORCE_NOTE_LEVEL:g} {source}. {law}. The corners at the "
        "stations can give this force on a correct solution, so the note does not lower the rating. But most measured "
        "meshes with such a force had a Munk moment error of 5 % or more: compare the moment with that of a finer body mesh."
    ], advice


def panel3d_mesh_checks(
    mesh_stats: dict | None,
    CDi: float | None = None,
    CD_nearfield: float | None = None,
    n_chord: int | None = None,
    error_model: bool = False,
) -> tuple[dict[str, float], list[str], list[str]]:
    """Return the mesh rules of the 3D panel method: penalties, warnings and recommendations.

    The thresholds are the ``PANEL3D_*`` constants of this module, calibrated
    by a mesh-error study of the method (see the notes of the constants). Two
    groups of rules give two factors:

    * ``mesh_adequacy`` (needs *mesh_stats*): the shape and the validity of
      the panels. A percentile (the median) of the panel aspect ratio and of
      the panel skew, not the largest value; the largest warp; a mesh that is not
      watertight, panels that are not convex (a folded strip), and a surface
      that intersects itself or its mirror image (``n_self_intersections``,
      same penalty as the folded panels). The penalties add. A steep root
      dihedral (``steep_root_dihedral``, 60 deg or more) without the root
      thickness scaling (``scale_root_thickness`` False) gives a warning
      and the penalty :data:`PANEL3D_PENALTY_STEEP_ROOT_UNSCALED`: the
      root pressure coefficient is singular. With the scaling it gives a
      note without a penalty: the lift needs a spanwise convergence
      study.
    * ``mesh_resolution``: the discretization-error indicators. The relative
      difference of the near-field pressure drag and the far-field Trefftz
      induced drag, and the chordwise panel count when it is given. Each
      indicator gives a level: none, warning (probable error above 2 % in CL
      or 4 % in CDi) or strong warning (above 5 % in CL or 10 % in CDi). The
      penalty is that of the worse level. When *mesh_stats* marks a
      body-only case (``"body_only": True``), the drag comparison is the
      pressure force check of a closed body: a closed body without a wake
      has no pressure force in potential flow, and a blunt base or a
      sharp edge gives a spurious force. The check measures the force on q
      times the largest body section area (``largest_section_area`` [m^2]
      of the ``body_meshes`` entries; the coefficients are on ``S_ref``
      [m^2] of *mesh_stats*, and without these keys they are taken as on
      the largest section area), so the rating does not depend on the
      reference area. A force above the level of the bodies
      (:func:`_body_force_level`) gives the strong penalty. A linear
      body with a smaller force above ``_PANEL3D_BODY_FORCE_NOTE_LEVEL``
      gets a note without a penalty: its corners can give this force on a
      correct solution. For a wing on a body the drag comparison includes the
      load on the rigid wake (``CD_wake`` of the entry ``junction``): the
      cross flow of a body that closes behind the wing loads the wake, so the
      surface pressures alone give less drag than the Trefftz plane, also on
      a fine mesh.

    Parameters
    ----------
    mesh_stats : dict or None
        Mesh statistics of :func:`ventorum.panel3d.mesh.check_mesh`. The
        per-panel arrays ``aspect_ratio`` [-] and ``skew`` [-] give the
        percentiles; without them the largest values are used.
    CDi : float or None, optional
        Far-field Trefftz-plane induced drag coefficient [-].
    CD_nearfield : float or None, optional
        Near-field pressure drag coefficient [-].
    n_chord : int or None, optional
        Chordwise panels per surface [-]. None skips the chordwise rule.
        Below :data:`PANEL3D_CD_PRESSURE_MIN_N_CHORD` the warnings also get
        :data:`PANEL3D_CD_PRESSURE_COARSE_NOTE` (no penalty): the
        near-field pressure drag is not reliable on that mesh.
    error_model : bool, optional
        True when the calibrated error model of :func:`predicted_error`
        rates the mesh resolution (as in :func:`evaluate_aerodynamic_trust`):
        the chordwise rule is not applied, and the elongated-panel rule (a
        spanwise resolution indicator) gives its warning without a penalty.
        The drag rule and the validity rules do not change.

    Returns
    -------
    tuple of (dict, list of str, list of str)
        The penalties by factor name, the warnings and the recommendations.
    """
    penalties: dict[str, float] = {}
    warnings: list[str] = []
    recommendations: list[str] = []

    if mesh_stats is not None:
        mesh_pen = 0.0
        q_ar = PANEL3D_ASPECT_RATIO_PERCENTILE
        ar, ar_is_pct = _robust_value(mesh_stats, "aspect_ratio", "max_aspect_ratio", q_ar, 1.0)
        if ar > PANEL3D_MAX_ASPECT_RATIO:
            if not error_model:
                mesh_pen += PANEL3D_PENALTY_ASPECT_RATIO
            what = _percentile_name(q_ar, "panel aspect ratio") if ar_is_pct else "the panel aspect ratio"
            warnings.append(
                f"Elongated panels: {what} is {ar:.1f} (above {PANEL3D_MAX_ASPECT_RATIO:g}). The spanwise "
                "panel count is probably low for the chordwise count; the mesh error is probably above 2 % "
                "in CL or 4 % in CDi."
            )
            recommendations.append("Increase the spanwise panel count (n_panels).")
        q_sk = PANEL3D_SKEW_PERCENTILE
        sk, sk_is_pct = _robust_value(mesh_stats, "skew", "max_skew", q_sk, 0.0)
        if sk > PANEL3D_MAX_SKEW:
            mesh_pen += PANEL3D_PENALTY_SKEW
            what = _percentile_name(q_sk, "panel skew") if sk_is_pct else "the panel skew"
            warnings.append(f"Skewed mesh: {what} is {sk:.2f} (above {PANEL3D_MAX_SKEW:g}).")
        max_wp = float(mesh_stats.get("max_warp", 0.0))
        if max_wp > PANEL3D_MAX_WARP:
            mesh_pen += PANEL3D_PENALTY_WARP
            warnings.append(
                f"Warped panels: maximum panel warp reaches {max_wp:.3f} (above {PANEL3D_MAX_WARP:g})."
            )
        if not bool(mesh_stats.get("watertight", True)):
            mesh_pen += PANEL3D_PENALTY_WATERTIGHT
            warnings.append("Panel mesh is not watertight.")
        n_nonconvex = int(mesh_stats.get("n_nonconvex", 0) or 0)
        if n_nonconvex > 0:
            mesh_pen += PANEL3D_PENALTY_NONCONVEX
            warnings.append(
                f"Folded panels: {n_nonconvex} panels are not convex. A folded strip makes the "
                "result not valid."
            )
            recommendations.append(
                "Change the spanwise panel count or spacing so that no strip folds (for example a "
                "root strip narrower than the section thickness on a wing with dihedral)."
            )
        n_self_x = int(mesh_stats.get("n_self_intersections", 0) or 0)
        if n_self_x > 0:
            mesh_pen += PANEL3D_PENALTY_NONCONVEX
            warnings.append(
                f"Self-intersecting surface: {n_self_x} panel edges cross panels of the same closed "
                "surface or of its mirror image. A surface that passes through itself makes the result "
                "not valid."
            )
            recommendations.append(
                "Use the root thickness scaling (panel_scale_root_thickness=True, the default), or change "
                "the spanwise panel count or the dihedral, so that the surface does not pass through "
                "itself or its mirror image."
            )
        if bool(mesh_stats.get("root_scale_warning", False)):
            warnings.append(PANEL3D_ROOT_SCALE_WARNING)
        if bool(mesh_stats.get("steep_root_dihedral", False)):
            if bool(mesh_stats.get("scale_root_thickness", True)):
                warnings.append(PANEL3D_STEEP_ROOT_CONVERGENCE_NOTE)
                recommendations.append(
                    "Solve with at least two spanwise panel counts and compare the lift."
                )
            else:
                mesh_pen += PANEL3D_PENALTY_STEEP_ROOT_UNSCALED
                warnings.append(PANEL3D_STEEP_ROOT_UNSCALED_WARNING)
                recommendations.append(
                    "Use the root thickness scaling (panel_scale_root_thickness=True, the default)."
                )
        penalties["mesh_adequacy"] = mesh_pen

    levels: list[int] = []
    body_only = bool(mesh_stats and mesh_stats.get("body_only"))
    if (body_only and CD_nearfield is not None and CDi is not None and _is_finite(CD_nearfield)
            and _is_finite(CDi)):
        # A closed body alone: the pressure force on q times the largest body section area.
        force = abs(float(CD_nearfield) - float(CDi)) * _body_force_scale(mesh_stats)
        level, body_messages, body_advice = _body_force_outcome(force, mesh_stats.get("body_meshes") or [])
        warnings.extend(body_messages)
        recommendations.extend(body_advice)
        levels.append(level)
    elif CD_nearfield is not None and CDi is not None and _is_finite(CD_nearfield) and _is_finite(CDi):
        near, wake_text = float(CD_nearfield), ""
        load = (mesh_stats or {}).get("junction") or {}
        wake_drag = load.get("CD_wake")
        # A wake along the free stream (ground effect) has no drag to name.
        if wake_drag is not None and (wake_drag != 0.0 or load.get("CZ_wake") is not None):
            near += float(wake_drag)
            wake_text = f", with {float(wake_drag):+.4f} for the load on the wake along the body"
        drag_diff = abs(near - float(CDi))
        drag_ref = max(abs(float(CDi)), 1e-4)
        rel = drag_diff / drag_ref
        level = 0
        if drag_diff > PANEL3D_DRAG_ABSOLUTE_FLOOR:
            if rel > PANEL3D_DRAG_STRONG_REL:
                level = 2
            elif rel > PANEL3D_DRAG_WARN_REL:
                level = 1
        if level:
            limit = PANEL3D_DRAG_STRONG_REL if level == 2 else PANEL3D_DRAG_WARN_REL
            warnings.append(
                f"Near-field pressure drag ({near:.4f}{wake_text}) and far-field Trefftz induced drag "
                f"({float(CDi):.4f}) differ by {drag_diff:.4f} (relative difference {rel:.1%}, above "
                f"{limit:.0%}): {_RESOLUTION_TEXT[level]}"
            )
        levels.append(level)
    if n_chord is not None and int(n_chord) > 0 and not error_model:
        n_c = int(n_chord)
        level = 2 if n_c < PANEL3D_N_CHORD_STRONG else (1 if n_c < PANEL3D_N_CHORD_WARN else 0)
        if level:
            limit = PANEL3D_N_CHORD_STRONG if level == 2 else PANEL3D_N_CHORD_WARN
            warnings.append(
                f"Coarse chordwise mesh: {n_c} chordwise panels (below {limit}): {_RESOLUTION_TEXT[level]}"
            )
        levels.append(level)
    # The pressure-drag note holds whatever rates the resolution (the
    # chordwise rule above or the calibrated error model).
    if n_chord is not None and 0 < int(n_chord) < PANEL3D_CD_PRESSURE_MIN_N_CHORD:
        warnings.append(PANEL3D_CD_PRESSURE_COARSE_NOTE.format(n_chord=int(n_chord)))
    if levels:
        worst = max(levels)
        penalties["mesh_resolution"] = (0.0, PANEL3D_PENALTY_RESOLUTION_WARN, PANEL3D_PENALTY_RESOLUTION_STRONG)[worst]
        if worst and not body_only:
            # A body has no chordwise panels: the force check above gives its advice.
            recommendations.append(
                "Increase n_chord: the chordwise panel count controls most of the 3D panel mesh error. "
                "Set panel_estimate_mesh_error=True for an error estimate of this mesh."
            )
    body_penalties, body_warnings, body_recommendations = panel3d_body_checks(mesh_stats)
    if "body_blunt_end" in body_penalties:
        # The drag check above reads the same spurious end force: count it once.
        body_penalties["body_blunt_end"] = max(
            0.0, body_penalties["body_blunt_end"] - penalties.get("mesh_resolution", 0.0))
    drag_penalty = 0.0 if body_only else penalties.get("mesh_resolution", 0.0)
    cornered = [info for info in (mesh_stats or {}).get("body_meshes") or []
                if info.get("volume_error") is not None and info.get("corner_sum")]
    if drag_penalty > 0.0 and cornered:
        # With a wing, the force at a corner of a body is also in the drag comparison above. Count the corner once:
        # keep only the part of its penalty above the penalty of the drag comparison.
        smooth_stats = dict(mesh_stats, body_meshes=[dict(info, corner_sum=0.0) for info in mesh_stats["body_meshes"]])
        smooth = panel3d_body_checks(smooth_stats)[0]["body_resolution"]
        body_penalties["body_resolution"] = max(smooth, body_penalties["body_resolution"] - drag_penalty)
    penalties.update(body_penalties)
    warnings.extend(body_warnings)
    recommendations.extend(body_recommendations)
    return penalties, warnings, recommendations


#: Start of each trust note on the load of a slender body in the field of the
#: lifting surfaces of a lattice solver (:mod:`ventorum.bodies.induced`) [-].
#: The notes do not change the score.
_BODY_FIELD_PREFIX = "Body load in the field of the surfaces"

#: Ranges [-] in which this load was compared with a panel model of the closed
#: junction (validation/body_field.py): the fineness of the body, the height
#: over the width of its section, the aspect ratio of the surface, the half
#: width over the semi-span of the surface at the junction, the height of the
#: surface over the half height of the section, and the ground clearance over
#: the chord at the junction.
_BODY_FIELD_RANGES = _MappingProxyType({
    "fineness": (4.4, 13.0), "section": (0.6, 1.5), "aspect": (4.0, 12.0), "radius": 0.30, "height": 0.7,
    "clearance": 0.25})

#: Limits [-] of two configurations at the edge of the acceptance. A wing with
#: a nose at least twice as long as the tail, from the middle of the chord, at
#: a radius ratio of at least 0.25. A body with more than 60 % of its length
#: ahead of the wing at a ground clearance of at most 0.6 chords.
_BODY_FIELD_LONG_NOSE = (2.0, 0.25)
_BODY_FIELD_AHEAD = (0.60, 0.60)

#: Trust note of every lattice result with a slender body [-].
_BODY_FIELD_NOTE = (
    f"{_BODY_FIELD_PREFIX}: two-term slender-body model without viscosity. It was compared with a panel model of "
    "the closed junction for bodies of fineness 4.4 to 13, a wing aspect ratio of 4 to 12, a body radius of 0.1 to "
    "0.3 semi-spans and a wing height up to 0.7 body radii. The error of the pitching moment slope can be 0.05 per "
    "rad or 25 %, whichever is larger. "
    "The lift of a body that a wing crosses stays the carry-over lift of the lattice."
)

#: Trust note of a lattice result with a surface that clears a slender body [-].
_BODY_FIELD_CLEAR_NOTE = (
    f"{_BODY_FIELD_PREFIX}: the load of a body from a surface that clears it was compared with the 3D panel method "
    "only for plain wings and a plain tail at 1.3 to 3 body radii above the axis of a round body."
)

#: Trust note of a lattice result with slender bodies in an asymmetric flow [-].
_BODY_FIELD_LATERAL_NOTE = (
    f"{_BODY_FIELD_PREFIX}: the model has the vertical part only. The side force, the rolling moment and the yawing "
    "moment of the bodies do not contain the field of the surfaces."
)


def _body_field_notes(facts: Sequence[Mapping[str, Any]], *, lateral: bool = False) -> list[str]:
    """Return the trust notes on the load of slender bodies in the field of the lifting surfaces.

    The notes give the range of the comparison with a panel model and name
    each value outside it. They do not change the score.

    Parameters
    ----------
    facts : sequence of mapping
        One mapping per body: ``name``; ``fineness`` and ``section`` (height
        over width) [-]; ``beside`` (not on the plane of symmetry, or with
        roll or yaw), ``shared`` (another body on the same surface),
        ``blunt_nose`` (a front face with an area), ``open_end`` (an open end
        or a separation station) and ``clears`` (a surface clears the body)
        as bool; ``clearance`` [m] above the ground or None; and
        ``junctions``, one mapping per surface that crosses the body:
        ``surface`` (name), ``main`` (True for the main wing), ``upright``
        (True for a vertical surface beside the body axis),
        ``aspect`` (aspect ratio), ``radius`` and ``height`` [-], ``chord``
        [m], ``nose`` and ``tail`` (lengths from the middle of the chord
        [m]), ``ahead`` (part of the body length ahead of the quarter chord
        [-]) and ``partial`` (an end of the body is inside the chord).
    lateral : bool, optional
        True with sideslip, a roll rate or a yaw rate.

    Returns
    -------
    list of str
        The notes. Each note starts with ``_BODY_FIELD_PREFIX``.
    """
    limits = _BODY_FIELD_RANGES
    notes = [_BODY_FIELD_NOTE]
    if any(body["clears"] for body in facts):
        notes.append(_BODY_FIELD_CLEAR_NOTE)
    if lateral:
        notes.append(_BODY_FIELD_LATERAL_NOTE)
    for body in facts:
        name, clearance, items = body["name"], body["clearance"], []
        for key, label in (("fineness", "fineness"), ("section", "section height / width")):
            low, high = limits[key]
            if not low * (1.0 - 1e-9) <= body[key] <= high * (1.0 + 1e-9):
                items.append(f"{label} {body[key]:.3g} (checked {low:g} to {high:g})")
        for junction in body["junctions"]:
            surface = f"'{junction['surface']}'"
            low, high = limits["aspect"]
            if junction["upright"]:
                # The ranges are those of a wing. The comparison has no vertical surface.
                items.append(f"the vertical surface {surface} beside the body axis")
            elif not low * (1.0 - 1e-9) <= junction["aspect"] <= high * (1.0 + 1e-9):
                items.append(f"aspect ratio {junction['aspect']:.3g} at {surface} (checked {low:g} to {high:g})")
            for key, label in (("radius", "body radius / semi-span"), ("height", "height / body radius")):
                if junction[key] > limits[key] * (1.0 + 1e-9) and not junction["upright"]:
                    items.append(f"{label} {junction[key]:.3g} at {surface} (checked up to {limits[key]:g})")
            if junction["partial"]:
                items.append(f"an end of the body inside the chord of {surface}")
            elif junction["main"] and junction["radius"] >= _BODY_FIELD_LONG_NOSE[1] and (
                    junction["nose"] >= _BODY_FIELD_LONG_NOSE[0] * junction["tail"]):
                items.append(f"a long nose and a short tail at {surface} with a large body radius")
            if clearance is None or not junction["main"]:
                continue
            gap = clearance / junction["chord"]
            if gap < limits["clearance"]:
                items.append(f"ground clearance {gap:.2g} chords (checked down to {limits['clearance']:g})")
            if junction["ahead"] > _BODY_FIELD_AHEAD[0] and gap <= _BODY_FIELD_AHEAD[1]:
                notes.append(
                    f"{_BODY_FIELD_PREFIX}: [{name}] is mostly ahead of {surface} at a ground clearance of {gap:.2g} "
                    "chords. There the pitching moment of this load can be about 40 % too small.")
        for key, label in (("beside", "a body beside the plane of symmetry, with roll or with yaw"),
                           ("shared", "more than one body on one surface"), ("blunt_nose", "a blunt nose"),
                           ("open_end", "an open end or a separation station")):
            if body[key]:
                items.append(label)
        if items:
            notes.append(f"{_BODY_FIELD_PREFIX}: [{name}] is outside the comparison: {'; '.join(items)}.")
    # Bodies with the same name can give the same note.
    return list(dict.fromkeys(notes))


#: Mesh-convergence notes and warnings.
#:
#: The notes and the warnings below state convergence limits that a mesh
#: study of the solvers measured. They do not change the score: they go to
#: the trust warnings with no penalty (see the "Envelope" sections of the
#: theory manual for the measured values). The lifting-line sweep limit
#: above the verified range is the exception. It limits the rating.
#:
#: Fold angle [deg] at a joined edge between two surfaces (away from the
#: symmetry plane) or between neighbouring strips of one surface, above
#: which the kink counts as a winglet-type kink: the junction note of the
#: vortex lattice and the kink warning of the lifting line.
WINGLET_KINK_NOTE_DEG = 30.0
#: Fold angle [deg] at a dihedral break above which the break gets a note:
#: at the root of a symmetric surface (twice the root dihedral) for the
#: lattice solvers, and between two spanwise intervals of one surface for
#: the 3D panel method.
DIHEDRAL_BREAK_NOTE_DEG = 5.0
#: Smallest tip chord over the largest chord of the main surface [-] that
#: counts as a finite tip chord for the lifting-line induced-drag note.
FINITE_TIP_CHORD_RATIO = 0.1
#: Fourier lifting line: aspect ratio [-] above which fewer than
#: ``FOURIER_MIN_TERMS`` series terms [-] give a warning.
FOURIER_TERMS_AR = 20.0
FOURIER_MIN_TERMS = 50
#: Low lift bias of the 3D panel method from the chordwise discretization:
#: about ``-(55 to 85) / n_chord`` percent of CL, for t/c from 6 to 24 %
#: [%, the coefficients multiply 1/n_chord].
PANEL3D_CHORD_BIAS_COEFFICIENTS = (55.0, 85.0)


def _fold_deg(u_a: np.ndarray, u_b: np.ndarray) -> float:
    """Return the fold angle [deg] of two strips whose directions from the common edge are *u_a* and *u_b*.

    A flat continuation (``u_b = -u_a``) has a fold of 0 deg; a right
    angle has a fold of 90 deg.
    """
    a = np.asarray(u_a, dtype=float)
    b = -np.asarray(u_b, dtype=float)
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), float(a @ b))))


def _fold_deg_rows(span: np.ndarray) -> np.ndarray | None:
    """Return the fold angles [deg] between neighbouring span directions, or None if one is not finite.

    Entry ``e - 1`` is the fold of edges ``e - 1`` and ``e``: the same
    formula and the same arguments as :func:`_fold_deg`, with one cross,
    norm and arctan2 for all edges of the surface. When every span direction
    is the same finite vector, every fold is exactly 0 deg
    (``arctan2(0, |v|^2)``) and no per-edge work is done.

    Parameters
    ----------
    span : np.ndarray
        Spanwise unit directions of the strips of one surface, shape (n, 3) [-].

    Returns
    -------
    np.ndarray or None
        The fold angles [deg], shape (n - 1,); None when a fold is not
        finite, so that the caller can use the scalar path (the Python max
        order of a NaN).
    """
    n = span.shape[0]
    if n < 2:
        return np.zeros(0)
    if np.all(np.isfinite(span)) and np.all(span == span[:1]):
        return np.zeros(n - 1)
    a = -span[:-1]
    b = -span[1:]
    cross = np.cross(a, b)
    ang = np.degrees(np.arctan2(np.linalg.norm(cross, axis=1), np.sum(a * b, axis=1)))
    if not np.all(np.isfinite(ang)):
        return None
    return ang


def lattice_fold_angles(lattice: VortexLattice | None) -> dict[str, float]:
    """Return the largest fold angles of a lattice at the symmetry plane, at junctions and inside surfaces.

    The fold of two neighbouring strips comes from the spanwise directions
    of the geometry definition (``SurfaceSlice.strip_span_def``): twist,
    taper and sweep do not change them, so only dihedral changes make a
    fold. Three groups:

    * ``"root"``: the root edge of a symmetric surface, and a joined edge
      of two surfaces on the plane ``y = 0`` (a half wing and its mirror
      image). The fold is twice the root dihedral.
    * ``"junction"``: a joined edge of two surfaces away from ``y = 0``
      (a winglet or a fin on the tip of a tail).
    * ``"interior"``: an edge between two strips of one surface that is
      not the root edge (a gull break or a winglet given as a section of
      the surface).

    Parameters
    ----------
    lattice : VortexLattice or None
        Vortex lattice geometry. Lengths in metres.

    Returns
    -------
    dict of str to float
        The largest fold angle of each group [deg]; 0.0 when the group has
        no edge, or when the lattice has no spanwise directions. The value
        is cached on the lattice.
    """
    out = {"root": 0.0, "junction": 0.0, "interior": 0.0}
    if lattice is None:
        return out
    cache = getattr(lattice, "geom_cache", None)
    if cache is not None and "convergence_fold_angles" in cache:
        return dict(cache["convergence_fold_angles"])
    ends = []  # (surface index, leading-edge node, trailing-edge node, direction into the strip, chord)
    for k, sf in enumerate(getattr(lattice, "surfaces", ()) or ()):
        span = getattr(sf, "strip_span_def", None)
        if span is None or len(span) == 0:
            continue
        span = np.asarray(span, dtype=float)
        n = span.shape[0]
        root_edge = n // 2 if (sf.is_symmetric and n % 2 == 0) else -1
        folds = _fold_deg_rows(span)
        for e in range(1, n):
            key = "root" if e == root_edge else "interior"
            fold = _fold_deg(-span[e - 1], span[e]) if folds is None else float(folds[e - 1])
            out[key] = max(out[key], fold)
        joined = getattr(sf, "edge_joined", None)
        if joined is None:
            continue
        le = np.asarray(sf.edge_le, dtype=float)
        te = np.asarray(sf.edge_te, dtype=float)
        chord = np.asarray(sf.edge_chord, dtype=float)
        for e, u in ((0, span[0]), (n, -span[-1])):
            if bool(joined[e]):
                ends.append((k, le[e], te[e], u, float(chord[e])))
    for i in range(len(ends)):
        for j in range(i + 1, len(ends)):
            k_a, le_a, te_a, u_a, c_a = ends[i]
            k_b, le_b, te_b, u_b, c_b = ends[j]
            if k_a == k_b:
                continue
            tol = 0.1 * min(c_a, c_b)
            if np.linalg.norm(le_a - le_b) > tol or np.linalg.norm(te_a - te_b) > tol:
                continue
            fold = _fold_deg(u_a, u_b)
            on_root = abs(0.5 * float(le_a[1] + le_b[1])) <= 1e-9 * max(c_a, c_b, 1.0)
            key = "root" if on_root else "junction"
            out[key] = max(out[key], fold)
    if cache is not None:
        cache["convergence_fold_angles"] = dict(out)
    return out


def lattice_tip_chord_ratio(lattice: VortexLattice | None, surface_index: int = 0) -> float | None:
    """Return the smallest free-end chord of a lattice surface divided by its largest edge chord.

    A free end is a boundary edge of the surface that is not joined to
    another surface (a tip, or the root of a half wing without a mirror
    image, which has the largest chord and does not set the minimum).

    Parameters
    ----------
    lattice : VortexLattice or None
        Vortex lattice geometry. Lengths in metres.
    surface_index : int
        Index of the surface in ``lattice.surfaces``.

    Returns
    -------
    float or None
        The ratio [-], or None when the surface has no free end or no
        chord data.
    """
    surfaces = getattr(lattice, "surfaces", None) or ()
    if not 0 <= int(surface_index) < len(surfaces):
        return None
    sf = surfaces[int(surface_index)]
    chord = np.asarray(getattr(sf, "edge_chord", ()), dtype=float)
    if chord.size < 2 or not np.all(np.isfinite(chord)) or float(np.max(chord)) <= 0.0:
        return None
    joined = getattr(sf, "edge_joined", None)
    ends = [e for e in (0, chord.size - 1) if joined is None or not bool(joined[e])]
    if not ends:
        return None
    return float(min(chord[e] for e in ends) / np.max(chord))


def surface_tip_chord_ratio(surface: LiftingSurface) -> float | None:
    """Return the tip chord of a surface divided by its largest section chord.

    Parameters
    ----------
    surface : LiftingSurface
        Surface definition. The tip is the section with the largest
        ``y_frac``.

    Returns
    -------
    float or None
        The ratio [-], or None when the surface has no section with a
        positive chord.
    """
    secs = sorted(getattr(surface, "sections", ()) or (), key=lambda s: s.y_frac)
    if not secs:
        return None
    chords = np.array([float(s.chord) for s in secs])
    if not np.all(np.isfinite(chords)) or float(np.max(chords)) <= 0.0:
        return None
    return float(chords[-1] / np.max(chords))


def surface_dihedral_break_deg(surface: LiftingSurface) -> float:
    """Return the largest dihedral break between two spanwise intervals of a surface [deg].

    The break is the angle between the directions of two neighbouring
    intervals of the leading-edge line between sections, in the y-z plane
    (sweep does not count). The root of a symmetric surface is not a break
    of this function.

    Parameters
    ----------
    surface : LiftingSurface
        Surface definition.

    Returns
    -------
    float
        The largest break [deg]; 0.0 with fewer than three sections.
    """
    from ventorum.geometry.lattice import _sorted_sections, surface_reference_line

    secs = _sorted_sections(surface)
    if len(secs) < 3:
        return 0.0
    fr = np.array([s.y_frac for s in secs], dtype=float)
    _, y, z = surface_reference_line(surface, fr)
    d = np.stack([np.diff(y), np.diff(z)], axis=1)
    length = np.linalg.norm(d, axis=1)
    d = d[length > 0.0] / length[length > 0.0, None]
    if d.shape[0] < 2:
        return 0.0
    cross = d[:-1, 0] * d[1:, 1] - d[:-1, 1] * d[1:, 0]
    dot = np.sum(d[:-1] * d[1:], axis=1)
    return float(np.max(np.degrees(np.abs(np.arctan2(cross, dot)))))


#: Trust warning of the lifting-line mesh limit (see ``LLT_MESH_SWEEP_DEG``).
LLT_MESH_SWEEP_NOTE = (
    "Lifting-line mesh with sweep on the quarter-chord line of the main surface. Without the Weissinger "
    "correction the numerical "
    "lifting line is not mesh convergent with sweep: lift and induced drag can drift as you add "
    "strips, also when the solve converges. The rating is at most LOW. "
    "Use the vortex-lattice solver (solver='vlm')."
)

_WEISSINGER_NOTE = (
    "Lifting line with Weissinger section points on the main surface. Check lift and induced drag with more "
    "strips. Compare with the vortex-lattice solver (solver='vlm'), especially at a crank."
)
_WEISSINGER_LIMIT = (
    "Lifting-line mesh outside the sweep range checked for the Weissinger correction. "
    "The rating is at most LOW. Compare with the vortex-lattice solver (solver='vlm')."
)


def _llt_weissinger_mask(lattice: VortexLattice) -> np.ndarray:
    """Select whole surfaces by the section rule and the quarter-chord segment sweep [deg]."""
    rule = lattice.geom_cache.get("llt_section_point", DEFAULT_LLT_SECTION_POINT)
    if rule != "auto":
        return np.full(lattice.n_strips, rule == "weissinger", dtype=bool)
    # A crank must have one collocation rule on both sides of the break.
    # Keep an independent straight surface on its original lifting line.
    dl = lattice.dl
    span = np.hypot(dl[:, 1], dl[:, 2])
    swept = (span > 0.0) & (np.abs(dl[:, 0]) > span * np.tan(
        np.radians(LLT_MESH_SWEEP_DEG + _SWEEP_ROUND_OFF_DEG)))
    return np.isin(lattice.strip_surface, lattice.strip_surface[swept])


def _llt_sweep_notes(lattice: VortexLattice, main_surface: int) -> list[str]:
    """Report the mesh limit for the method used on the main surface."""
    sweep = lattice_max_quarter_chord_sweep_deg(lattice, main_surface)
    if not np.any(_llt_weissinger_mask(lattice)[lattice.strip_surface == main_surface]):
        return [LLT_MESH_SWEEP_NOTE] if sweep > LLT_MESH_SWEEP_DEG + _SWEEP_ROUND_OFF_DEG else []
    if sweep > _LLT_VERIFIED_SWEEP_DEG + _SWEEP_ROUND_OFF_DEG:
        return [_WEISSINGER_LIMIT]
    return [_WEISSINGER_NOTE]


def _model_sweep(solver, sweep_deg, notes):
    """Use the fitted sweep factor only for the original lifting line."""
    if solver in ("linear", "nonlinear", "llt", "linear_llt") and notes and (
            _WEISSINGER_NOTE in notes or _WEISSINGER_LIMIT in notes):
        return 0.0
    return sweep_deg


def _segment_sweep_deg(dx: np.ndarray, dy: np.ndarray, dz: np.ndarray) -> float:
    """Return the largest abs(sweep) [deg] of line segments with the components dx, dy, dz [m].

    The sweep of a segment is its angle to the y-z plane. A segment
    with no length in the y-z plane is ignored.
    """
    span = np.hypot(dy, dz)
    keep = span > 0.0
    if not np.any(keep):
        return 0.0
    return float(np.max(np.degrees(np.arctan2(np.abs(dx[keep]), span[keep]))))


def lattice_max_quarter_chord_sweep_deg(lattice: VortexLattice, main_surface: int = 0) -> float:
    """Return the largest abs(sweep) of a bound-vortex segment of the main surface [deg].

    Parameters
    ----------
    lattice : VortexLattice
        Vortex lattice geometry. Lengths in m.
    main_surface : int, optional
        Index of the main surface in ``lattice.surfaces``. If this surface
        has no strips, the strips of all surfaces are used.

    Returns
    -------
    float
        Largest quarter-chord sweep of one strip [deg]. A crank with one
        swept segment gives the sweep of that segment, also when the
        area-weighted mean sweep is small.
    """
    dl = np.asarray(lattice.dl, dtype=float)
    on_main = np.asarray(lattice.strip_surface) == int(main_surface)
    if np.any(on_main):
        dl = dl[on_main]
    return _segment_sweep_deg(dl[:, 0], dl[:, 1], dl[:, 2])


def surface_max_quarter_chord_sweep_deg(surface: LiftingSurface) -> float:
    """Return the largest abs(sweep) of a quarter-chord segment between two sections [deg].

    The quarter-chord line is straight between two sections of the flat
    (untwisted) surface, so the sections give the sweep of each segment.

    Parameters
    ----------
    surface : LiftingSurface
        Lifting surface. Lengths in m.

    Returns
    -------
    float
        Largest quarter-chord sweep of one segment [deg].
    """
    from ventorum.geometry.lattice import surface_reference_line

    secs = sorted(surface.sections, key=lambda s: s.y_frac)
    if len(secs) < 2:
        return 0.0
    eta = np.array([s.y_frac for s in secs], dtype=float)
    chord = np.array([s.chord for s in secs], dtype=float)
    x_le, y, z = surface_reference_line(surface, eta)
    x_qc = np.asarray(x_le, dtype=float) + 0.25 * chord
    return _segment_sweep_deg(np.diff(x_qc), np.diff(y), np.diff(z))


def _main_surface_sweep_deg(surfaces) -> float | None:
    """Return the largest quarter-chord sweep [deg] of the main surface of *surfaces*, or None.

    The main surface is the one of :meth:`Aircraft.main_surface_index`
    among the lifting surfaces. None when *surfaces* has no lifting surface.
    """
    lifting = [s for s in (surfaces or ()) if isinstance(s, LiftingSurface)]
    if not lifting:
        return None
    main = lifting[0]
    if len(lifting) > 1:
        from ventorum.core.datatypes import Aircraft

        try:
            main = lifting[Aircraft(surfaces=lifting).main_surface_index()]
        except Exception:  # noqa: BLE001 - keep the first surface if the set is not a valid aircraft
            main = lifting[0]
    return surface_max_quarter_chord_sweep_deg(main)


def lattice_convergence_notes(
    lattice: VortexLattice | None,
    lifting_line: bool,
    main_surface: int = 0,
) -> tuple[list[str], list[str]]:
    """Return the mesh-convergence notes and warnings of a lattice geometry.

    The notes are measured limits of the vortex lattice and of the
    numerical lifting line. Only the lifting-line sweep note limits the
    rating.

    * Vortex lattice, a joined junction with a fold above
      ``WINGLET_KINK_NOTE_DEG`` (a winglet): the corner of the bound vortex
      makes the near-field lift and lateral loads change by about the same
      step at each halving of the strip width. More chordwise panels make
      the step smaller (docs/theory/forces_and_moments.md, "Loads at a
      fold").
    * Both solvers, a root fold above ``DIHEDRAL_BREAK_NOTE_DEG`` (a flat
      wing with root dihedral): the near-field CL drifts by a constant step
      per doubling of the spanwise panels.
    * Lifting line, a main-surface segment with a quarter-chord sweep
      above ``LLT_MESH_SWEEP_DEG``: record the Weissinger treatment.
      Limit the rating outside its checked range or without the correction.
    * Lifting line, a junction or an interior fold above
      ``WINGLET_KINK_NOTE_DEG``: a warning that the method is not verified
      at a winglet kink.
    * Lifting line, a main surface with a tip chord above
      ``FINITE_TIP_CHORD_RATIO`` times its largest chord: the induced drag
      is above the lifting-surface value.

    Parameters
    ----------
    lattice : VortexLattice or None
        Vortex lattice geometry. Lengths in metres.
    lifting_line : bool
        True for the numerical lifting line (one horseshoe per strip), False
        for the vortex lattice.
    main_surface : int
        Index of the main surface in ``lattice.surfaces``.

    Returns
    -------
    tuple of (list of str, list of str)
        The notes (trust notes only) and the warnings (trust warnings that
        the solver also issues as a ``RuntimeWarning``, as the sweep
        warning). Each list is empty when none applies.
    """
    if lattice is None:
        return [], []
    folds = lattice_fold_angles(lattice)
    notes: list[str] = []
    warns: list[str] = []
    if not lifting_line and folds["junction"] > WINGLET_KINK_NOTE_DEG:
        notes.append(
            f"Joined surfaces with a fold of {folds['junction']:.0f} deg (a winglet or a fin on a tip): the "
            "near-field lift and lateral loads do not converge with more strips. The bound vortex has a corner "
            "at the fold, so each halving of the strip width adds about the same step. More chordwise panels "
            "make the step smaller; narrower strips at the fold do not help. The Trefftz-plane CDi and "
            "CY_farfield converge: compare CY with CY_farfield before you use the lateral values."
        )
    if folds["root"] > DIHEDRAL_BREAK_NOTE_DEG:
        notes.append(
            f"Root dihedral (fold of {folds['root']:.0f} deg at the root): the near-field CL increases by "
            "about the same step at each doubling of the spanwise panel count (about 1e-4 at 10 deg "
            "dihedral) because of the bound-vortex force at the root apex. The Trefftz-plane CDi is "
            "converged."
        )
    if lifting_line:
        notes.extend(_llt_sweep_notes(lattice, main_surface))
        kink = max(folds["junction"], folds["interior"])
        if kink > WINGLET_KINK_NOTE_DEG:
            warns.append(
                f"Lifting line at a winglet kink (fold of {kink:.0f} deg): the lifting line is not verified "
                "at a kink of the lifting line. The Trefftz-plane CDi converges, but the near-field lift and "
                "lateral loads change by about the same step at each halving of the strip width. For a "
                "winglet use the VLM solver with several chordwise panels."
            )
        ratio = lattice_tip_chord_ratio(lattice, main_surface)
        if ratio is not None and ratio > FINITE_TIP_CHORD_RATIO:
            notes.append(finite_tip_note(ratio))
    return notes, warns


def finite_tip_note(ratio: float) -> str:
    """Return the lifting-line note of a finite tip chord.

    Parameters
    ----------
    ratio : float
        Tip chord divided by the largest chord of the main surface [-].

    Returns
    -------
    str
        The note.
    """
    return (
        f"Finite tip chord (tip chord {100.0 * float(ratio):.0f} % of the largest chord): the lifting-line "
        "induced drag of rectangular wings at equal CL exceeded the vortex-lattice (VLM) value by "
        "about 1 % at AR 2 and 5 % at AR 20 to 30. Elliptic "
        "wings show no difference. For the induced drag of a wing with blunt tips use the VLM solver."
    )


def body_rate_note() -> str:
    """Return the note of the near-field lateral values of a lattice solve with body rates.

    Returns
    -------
    str
        The note.
    """
    return (
        "Body rates: the near-field lateral values (CY, Cl, Cn) are sensitive to the spanwise mesh. In a "
        "measured case (a swept wing with a roll rate) Cn changed by about 0.8 % at each doubling of the "
        "spanwise panel count, and the cosine and the uniform spacing gave values 5 to 7 % apart. Compare "
        "two spanwise panel counts or spacings before you use the lateral rate derivatives."
    )


def tip_edge_suction_note() -> str:
    """Return the note of the tip edge suction in the lateral rate derivatives of the vortex lattice.

    In attached potential flow a flat rectangular wing gets its roll-rate
    side force ``CY_p`` only from the suction at the tip side edges. The
    edge-singularity method of J. E. Lamar (NASA TR R-428, 1974) gives this
    force. The free-edge leg rule of the vortex lattice gives the correct
    sign, but about 30 % less, and its value depends on the spanwise
    spacing. Measurement on an unswept wing (M. J. Queijo and T. A. Toll,
    NACA TN 1581, 1948) gives ``CY_p`` of about 0: real square tips lose
    the edge suction. The note adds no penalty.

    Returns
    -------
    str
        The note.
    """
    return (
        "Tip edge suction in the lateral rate derivatives: CY_p and the other in-plane edge-force terms of a "
        "roll or yaw rate include the attached-flow suction at the tip side edges. The free-edge leg rule of "
        "the vortex lattice gives about 30 % less than the edge-singularity method (Lamar, NASA TR R-428, "
        "1974), and its value depends on the spanwise spacing. Real square tips usually lose this suction: "
        "measurement on an unswept wing gave CY_p of about 0 (Toll and Queijo, NACA TN 1581, 1948)."
    )


def stepped_trust_minimum(results: Sequence, labels: Sequence[str]) -> dict | None:
    """Return the stepped case of a difference with the lowest trust, when it is lower than the base trust.

    A derivative tool reports the trust of its base case. A stepped case
    can have a lower trust than the base case, for example when the height
    step crosses a threshold of the ground proximity. This function finds
    the stepped case with the lowest rating (and, at equal rating, the
    lowest score) and compares it with the base case. The base trust does
    not change.

    Parameters
    ----------
    results : sequence of SolverResult
        The solved cases. The first one is the base case.
    labels : sequence of str
        The name of each case, in the order of *results*.

    Returns
    -------
    dict or None
        ``case`` (the name of the stepped case), ``rating`` and ``score``
        (its trust), and ``base_rating`` and ``base_score`` (the trust of
        the base case). None when no stepped case has a lower rating or a
        lower score than the base case, or when a trust is not known.
    """
    if len(results) < 2 or len(labels) != len(results):
        return None

    def _trust(r):
        t = getattr(getattr(r, "totals", None), "trust", None)
        if t is None or t.rating not in TRUST_RATING_ORDER or not _is_finite(t.score):
            return None
        return t

    base = _trust(results[0])
    if base is None:
        return None
    worst = None
    for r, lab in zip(results[1:], labels[1:]):
        t = _trust(r)
        if t is None:
            continue
        key = (TRUST_RATING_ORDER.index(t.rating), float(t.score))
        if worst is None or key < worst[0]:
            worst = (key, lab, t)
    if worst is None:
        return None
    base_key = (TRUST_RATING_ORDER.index(base.rating), float(base.score))
    if worst[0] >= base_key:
        return None
    t = worst[2]
    return {"case": str(worst[1]), "rating": t.rating, "score": float(t.score),
            "base_rating": base.rating, "base_score": float(base.score)}


def stepped_trust_note(info: dict) -> str:
    """Return the note of a stepped case with a lower trust than the base case.

    Parameters
    ----------
    info : dict
        The result of :func:`stepped_trust_minimum` (not None).

    Returns
    -------
    str
        The note.
    """
    return (
        f"The stepped case '{info['case']}' of the differences has a lower trust ({info['rating']}, score "
        f"{info['score']:.3f}) than the base case ({info['base_rating']}, score {info['base_score']:.3f}). "
        "The reported trust is that of the base case. The derivatives that use this case have the lower trust; "
        "see stepped_trust_min."
    )


#: First words of a note that rates single quantities of a result, and not the result.
_QUANTITY_RATING_START = "Trust rating UNRELIABLE for"

#: Quantities of the height stability that use the change of Cm with the height.
_HEIGHT_QUANTITIES = "x_h, the Irodov margin and Cm_h (in the wind axes with sideslip also Cl_h)"


def _lifting_line_height_note(solver: str, quantities: str = _HEIGHT_QUANTITIES) -> str | None:
    """Return the rating of the height stability of a numerical lifting line.

    A numerical lifting line keeps the lift of each section at its quarter
    chord (W. F. Phillips and D. O. Snyder, Journal of Aircraft 37(4), 2000,
    pp. 662-670). Near the ground, the lift of a wing moves aft. The change
    of the moment with the height does not include this shift, so each
    result that uses this change is unreliable. The rule applies at every
    height, and also to a wing with a tail: the tail moves the height
    centre, but the shift of the lift on each surface is still missing. The
    trust of the loads does not use the rule.

    Parameters
    ----------
    solver : str
        Canonical solver name.
    quantities : str, optional
        Names of the quantities of the result to which the rating applies.

    Returns
    -------
    str or None
        The note with the rating and its reason. None when *solver* is not a
        numerical lifting line.
    """
    if solver not in ("linear", "nonlinear"):
        return None
    return (
        f"{_QUANTITY_RATING_START} {quantities}: a lifting line keeps the lift of each section at its quarter "
        "chord. Near the ground, the lift of a wing moves aft. This shift is missing at every height, so the Irodov "
        "margin is usually too large (not on the safe side). A tail moves the height centre, but the shift on each "
        "surface is still missing. The ratings of CL and CDi do not change. Use the vortex lattice ('vlm')."
    )


def _quantity_rating_notes(notes: Sequence[str]) -> list[str]:
    """Return the notes that rate single quantities of a result UNRELIABLE.

    A printed table shows the values without the notes of the result. It must
    give these ratings, because a user can keep only the table.
    """
    return [str(note) for note in notes if str(note).startswith(_QUANTITY_RATING_START)]


def _height_moment_names(axes: str, beta: float) -> tuple[str, ...]:
    """Return the moment coefficients that hold the body-axis Cm.

    Parameters
    ----------
    axes : str
        Axes of the moments: ``"body"``, ``"stability"`` or ``"wind"``.
    beta : float
        Sideslip angle [rad].

    Returns
    -------
    tuple of str
        ``("Cm",)``, or ``("Cl", "Cm")`` in the wind axes with sideslip,
        where the turn about the z axis mixes the two.
    """
    return ("Cl", "Cm") if axes == "wind" and beta != 0.0 else ("Cm",)


def fourier_convergence_notes(surface: LiftingSurface | None, AR: float, n_terms: int) -> list[str]:
    """Return the notes and warnings of the Fourier lifting line.

    * A tip chord above ``FINITE_TIP_CHORD_RATIO`` times the largest chord:
      the induced drag is above the lifting-surface value (note).
    * Fewer than ``FOURIER_MIN_TERMS`` terms at an aspect ratio above
      ``FOURIER_TERMS_AR``: the series is probably not converged (warning).

    Parameters
    ----------
    surface : LiftingSurface or None
        The surface of the solve.
    AR : float
        Aspect ratio of the solve [-].
    n_terms : int
        Number of terms of the Fourier series [-].

    Returns
    -------
    list of str
        The notes and warnings (empty when none applies).
    """
    notes: list[str] = []
    ratio = None if surface is None else surface_tip_chord_ratio(surface)
    if ratio is not None and ratio > FINITE_TIP_CHORD_RATIO:
        notes.append(finite_tip_note(ratio))
    if _is_finite(AR) and float(AR) > FOURIER_TERMS_AR and int(n_terms) < FOURIER_MIN_TERMS:
        notes.append(
            f"Fourier lifting line with {int(n_terms)} terms at aspect ratio {float(AR):.1f} (above "
            f"{FOURIER_TERMS_AR:g}): at a large aspect ratio the series needs about {FOURIER_MIN_TERMS} terms "
            f"or more. Set n_panels to {FOURIER_MIN_TERMS} or more."
        )
    return notes


#: Trust note of a 3D panel surface with two adjacent deflected controls [-].
PANEL3D_ADJACENT_CONTROLS_NOTE = (
    "Adjacent deflected controls: the 3D panel mesh closes the side edge between two deflected controls "
    "with flat side panels (gap closure), not with the sealed transition. The flap increment of CL then "
    "does not converge with spanwise refinement: it falls at each refinement. Compare two spanwise panel "
    "counts, and compare the increment with the vortex lattice."
)

#: Tolerance on the span parameter [-] at which two controls touch (the
#: tolerance of the control stations of the 3D panel mesh).
_CONTROL_EDGE_TOL = 1e-9


def surface_has_adjacent_deflected_controls(surface: LiftingSurface) -> bool:
    """Return True when two deflected controls of a surface share a side edge.

    Two controls with a nonzero deflection [rad] touch when the end span
    parameter of one equals the start span parameter of the other (within
    ``_CONTROL_EDGE_TOL``) inside the surface (not at the root or the tip).
    The 3D panel mesh closes such an edge with side panels (gap closure),
    whatever the control edge option (see
    :func:`ventorum.panel3d.mesh.mesh_lifting_surface`).

    Parameters
    ----------
    surface : LiftingSurface
        The surface.

    Returns
    -------
    bool
        True if at least one such edge exists.
    """
    active = [c for c in getattr(surface, "controls", None) or () if float(getattr(c, "deflection", 0.0)) != 0.0]
    for a in active:
        edge = float(a.eta_end)
        if not (_CONTROL_EDGE_TOL < edge < 1.0 - _CONTROL_EDGE_TOL):
            continue
        if any(b is not a and abs(float(b.eta_start) - edge) <= _CONTROL_EDGE_TOL for b in active):
            return True
    return False


@functools.lru_cache(maxsize=64)
def _fitted_nose_radius(shape: tuple[int, ...], points: bytes) -> float:
    """Reuse the fitted radius [-] for equal float64 section coordinates [-]."""
    from ventorum.panel3d.mesh import section_nose_radius

    return section_nose_radius(np.frombuffer(points, dtype=float).reshape(shape))


def _panel3d_nose_radius(coords: np.ndarray) -> float:
    """Key the radius [-] by the input values so that edits invalidate the fit."""
    points = np.asarray(coords, dtype=float)
    return _fitted_nose_radius(points.shape, points.tobytes())


def panel3d_root_nose_offset(surface: LiftingSurface, mesh: PanelMesh, component: int,
                             coords: np.ndarray) -> float:
    """Return the leading-edge offset across half of the root strip in nose radii [-].

    The root strip is the surface strip next to the symmetry plane. The
    offset is half of the x change [m] of the leading edge across that
    strip. The radius [m] is :func:`ventorum.panel3d.mesh.section_nose_radius`
    of the root section times the root chord of the mesh.

    Parameters
    ----------
    surface : LiftingSurface
        The surface of the mesh component.
    mesh : PanelMesh
        Solver mesh with strip indices.
    component : int
        Mesh component index of the surface [-].
    coords : numpy.ndarray
        Root section coordinates in Selig order, chord units [-].

    Returns
    -------
    float
        The ratio [-]. It is 0 if the surface has no root on the symmetry
        plane, and infinite for a nose radius of zero.
    """
    if not getattr(surface, "is_symmetric", False) or mesh.strip is None:
        return 0.0
    surf = (np.asarray(mesh.component) == component) & (np.asarray(mesh.kind) == "surface")
    if not np.any(surf):
        return 0.0
    panels = np.asarray(mesh.panels)
    ids = np.flatnonzero(surf if mesh.chord_index is None else surf & (mesh.chord_index == 0))
    if not len(ids):
        return 0.0
    mid_y = np.array([np.mean(np.abs(mesh.nodes[c[c >= 0], 1])) for c in panels[ids]])
    root = surf & (np.asarray(mesh.strip) == mesh.strip[ids[np.argmin(mid_y)]])
    used = np.unique(panels[root].ravel())
    pts = mesh.nodes[used[used >= 0]]
    ay = np.abs(pts[:, 1])
    tol = 1e-9 * max(1.0, float(np.max(np.abs(mesh.nodes[:, :2]))))
    if ay.min() > tol:
        return 0.0
    inner = ay <= ay.min() + tol
    # The upper and lower nose panels share the leading edge. On a
    # tilted station the largest |y| can occur well aft of that edge.
    first = panels[root & (mesh.chord_index == 0)] if mesh.chord_index is not None else []
    nose = np.intersect1d(*first) if len(first) == 2 else []
    if len(nose) == 2:
        offset = 0.5 * abs(float(mesh.nodes[nose[1], 0] - mesh.nodes[nose[0], 0]))
    else:
        outer = ay >= ay.max() - tol
        offset = 0.5 * abs(float(pts[outer, 0].min() - pts[inner, 0].min()))
    if offset == 0.0:
        return 0.0
    radius = _panel3d_nose_radius(coords) * float(np.ptp(pts[inner, 0]))
    return offset / radius if radius > 0.0 else math.inf


def panel3d_swept_nose_notes(surfaces: Sequence[LiftingSurface], mesh: PanelMesh,
                             section_coords: Sequence[Sequence[np.ndarray]],
                             n_chord: int | None = None) -> list[str]:
    """Give local Cp guidance for thin sections and wide swept root strips.

    Katz and Plotkin (2001, chapter 11) use full cosine spacing. Maskew
    (1987, NASA CR-4023, figure 22) compares panel densities on a thin
    swept wing. Ventorum fits three complete intervals inside one nose
    radius. The third node is at x/c = sin(3 pi / (2 n_chord))**2.
    Give the starting count when it exceeds the chordwise count of the
    mesh (40 when the count is not given), also on an unswept wing.

    At a swept symmetry root, the panel centres on both sides of the plane
    lie aft of the nose nodes of the root strip. Extrapolation to these
    nodes can give a false suction peak. Directional differences on the
    first rows leave the pressure aft of those rows unchanged. Keep the
    note whenever :func:`panel3d_root_nose_offset` exceeds
    ``PANEL3D_ROOT_NOSE_OFFSET_RATIO``. Include the count in this note
    also for a thick section.

    Parameters
    ----------
    surfaces : sequence of LiftingSurface
        Surfaces in mesh component order.
    mesh : PanelMesh
        Solver mesh with strip indices.
    section_coords : sequence of sequence of numpy.ndarray
        Section coordinates of each surface in the order of its sections,
        chord units [-].
    n_chord : int or None, optional
        Chordwise panels per side of the mesh [-]. The count advice appears
        only when the needed count exceeds it. None means the default 40.

    Returns
    -------
    list of str
        The local pressure note, or an empty list.
    """
    from ventorum.panel3d.mesh import _NOSE_RADIUS_STEP

    worst = 0.0
    count = 0
    for i, surface in enumerate(surfaces):
        root = int(np.argmin([s.y_frac for s in surface.sections]))
        ratio = panel3d_root_nose_offset(surface, mesh, i, section_coords[i][root])
        worst = max(worst, ratio)
        for coords in section_coords[i]:
            radius = _panel3d_nose_radius(coords)
            # A sharp wedge also gives a small positive estimate. Do not
            # infer a count for a radius shorter than the sampling step.
            if radius >= _NOSE_RADIUS_STEP:
                angle = math.asin(math.sqrt(min(radius, 1.0)))
                count = max(count, math.ceil(1.5 * math.pi / angle))
    wide = worst > PANEL3D_ROOT_NOSE_OFFSET_RATIO
    used = 40 if n_chord is None else int(n_chord)
    if not wide and count <= used:
        return []
    note = ""
    if wide:
        note = (
            f"Swept leading edge at the root. Across half of the first strip the leading edge moves by "
            f"{worst:.3g} nose radii (limit {PANEL3D_ROOT_NOSE_OFFSET_RATIO:g}). The first resolved nose rows "
            "at the root use directional differences. Rows aft of them can still have large Cp errors. "
            "Use a narrower root strip, for example the default cosine span spacing. "
        )
    if count:
        note += (
            f"For nose Cp on rounded sections, start with cosine chord spacing and n_chord >= {count} "
            "per side to fit three panels within one nose radius. "
        )
    return [
        note + "The predicted error covers integrated loads only. "
        "Refine the mesh and compare Cp at the same position on the same side of the wing."
    ]


def panel3d_convergence_notes(surfaces: Sequence[LiftingSurface] | None, n_chord: int | None) -> list[str]:
    """Return the mesh-convergence notes of the 3D panel method.

    * Every result: the low lift bias of the chordwise discretization,
      about ``-(55 to 85) / n_chord`` percent of CL (constant-strength
      source and doublet panels at a trailing edge with a finite angle; the
      2D scheme has the same error, so it is a property of the method).
    * A dihedral break above ``DIHEDRAL_BREAK_NOTE_DEG`` inside a surface
      (a gull wing): the strip lift peak at the break grows with mesh
      refinement.
    * A surface with two adjacent deflected controls
      (:func:`surface_has_adjacent_deflected_controls`):
      :data:`PANEL3D_ADJACENT_CONTROLS_NOTE`. The edge between them is a
      gap closure, and the flap increment of CL does not converge with
      spanwise refinement.

    Parameters
    ----------
    surfaces : sequence of LiftingSurface or None
        The surfaces of the solve.
    n_chord : int or None
        Chordwise panels per surface [-].

    Returns
    -------
    list of str
        The notes.
    """
    notes: list[str] = []
    if surfaces and n_chord is not None and int(n_chord) > 0:
        lo, hi = (c / int(n_chord) for c in PANEL3D_CHORD_BIAS_COEFFICIENTS)
        notes.append(
            f"Chordwise bias of the panel method: with {int(n_chord)} chordwise panels the lift is probably "
            f"{lo:.1f} to {hi:.1f} % low (about -({PANEL3D_CHORD_BIAS_COEFFICIENTS[0]:g} to "
            f"{PANEL3D_CHORD_BIAS_COEFFICIENTS[1]:g})/n_chord % for t/c 6 to 24 %), a property of the "
            "constant-strength source and doublet panels at a trailing edge with a finite angle. Set "
            "panel_estimate_mesh_error=True for a Richardson estimate in n_chord."
        )
    breaks = [surface_dihedral_break_deg(s) for s in surfaces or ()]
    brk = max(breaks, default=0.0)
    if brk > DIHEDRAL_BREAK_NOTE_DEG:
        notes.append(
            f"Dihedral break of {brk:.0f} deg inside a surface (a gull wing): the strip lift peak at the break "
            "grows as the mesh is refined, so the strip loads next to the break are not converged. Use the "
            "integrated loads."
        )
    if any(surface_has_adjacent_deflected_controls(s) for s in surfaces or ()):
        notes.append(PANEL3D_ADJACENT_CONTROLS_NOTE)
    return notes


def isa_speed_of_sound(rho: float) -> float:
    """Return the ISA speed of sound [m/s] at the air density *rho* [kg/m^3].

    The ISA temperature follows from the density: in the troposphere
    ``T = T0 (rho/rho0)^(1/4.25588)``, and 216.65 K above 11 000 m. At the
    sea-level density the value is the sea-level speed of sound. The result
    is exact for the ISA atmosphere and approximate for a non-standard day.
    The function keeps the values of the last densities (a sweep has one
    density).
    """
    return _isa_speed_of_sound(float(rho))


@functools.lru_cache(maxsize=64)
def _isa_speed_of_sound(rho: float) -> float:
    """Return :func:`isa_speed_of_sound` of a float density *rho* [kg/m^3] (cached)."""
    if not math.isfinite(rho) or rho <= 0.0 or rho == RHO_SL:
        return A_SL
    if rho <= _ISA_RHO_TROPOPAUSE:
        T = _ISA_T_TROPOPAUSE
    else:
        T = _ISA_T0 * (rho / RHO_SL) ** (1.0 / _ISA_DENSITY_EXPONENT)
    return float(np.sqrt(_GAMMA_R_AIR * T))


def check_mach_scope(condition) -> None:
    """Refuse a stated Mach number at or above ``MACH_LIMIT_REFUSED``.

    The scope of the package is incompressible flow (Mach below
    ``MACH_LIMIT_INCOMPRESSIBLE``). Between that limit and
    ``MACH_LIMIT_REFUSED`` the Prandtl-Glauert correction (Glauert 1928) in
    the form of Goethert (1946) gives an estimate with the trust rating
    UNRELIABLE. At and above ``MACH_LIMIT_REFUSED`` the local flow can become
    supersonic near the critical Mach number, and the linear rule has no
    meaning.

    Parameters
    ----------
    condition : FlightCondition
        The flight condition. Its ``mach`` [-] can be None.

    Raises
    ------
    ValidityError
        If ``condition.mach >= MACH_LIMIT_REFUSED``.
    """
    mach = getattr(condition, "mach", None)
    if mach is not None and float(mach) >= MACH_LIMIT_REFUSED:
        from ventorum.core.errors import ValidityError

        raise ValidityError(
            f"mach={float(mach):g} is refused: the scope of Ventorum is incompressible flow (Mach below "
            f"{MACH_LIMIT_INCOMPRESSIBLE}). The Prandtl-Glauert correction of the vortex lattice gives an "
            f"estimate rated UNRELIABLE between Mach {MACH_LIMIT_INCOMPRESSIBLE} and {MACH_LIMIT_REFUSED}, "
            f"and is refused at Mach {MACH_LIMIT_REFUSED} and above."
        )


def mach_speed_mismatch(condition) -> str | None:
    """Return a note when the stated Mach number does not agree with the speed, else None.

    The check compares ``condition.mach`` with ``V_inf / a``. Here ``a``
    [m/s] is the ISA speed of sound at the density of the flight condition
    (:func:`isa_speed_of_sound`), the same value as in the incompressible
    envelope check of the speed, so the two checks cannot disagree. At the
    sea-level density it is ``A_SL`` (340.29 m/s). A difference above
    ``MACH_SPEED_TOLERANCE``
    gives the note. :func:`evaluate_aerodynamic_trust` then gives the
    compressibility penalty of the larger of the two Mach numbers. A Mach
    number of None or 0 means no compressibility
    correction and gives no note (the incompressible envelope check of the
    speed applies then).

    Parameters
    ----------
    condition : FlightCondition
        The flight condition: ``V_inf`` [m/s] and ``mach`` [-].

    Returns
    -------
    str or None
        The note, or None if the two agree or no Mach number is stated.
    """
    mach = getattr(condition, "mach", None)
    if mach is None or not float(mach) > 0.0:
        return None
    a_sound = isa_speed_of_sound(getattr(condition, "rho", RHO_SL))
    mach_v = float(condition.V_inf) / a_sound
    if abs(mach_v - float(mach)) <= MACH_SPEED_TOLERANCE:
        return None
    return (
        f"The stated Mach number {float(mach):.3f} does not agree with V_inf/a = {mach_v:.3f} "
        f"(V_inf={float(condition.V_inf):g} m/s, a={a_sound:.2f} m/s: ISA speed of sound at the "
        f"flight-condition density); the difference is more than {MACH_SPEED_TOLERANCE}. The "
        "compressibility correction uses the stated Mach number; the trust score rates the larger of the two "
        "Mach numbers."
    )


#: Code settings of the stall of a tabulated section polar
#: (:func:`_stall_point`), not calibrated. A lift maximum is a stall when the
#: lift falls below it by at least ``_STALL_FALL`` [-] of its value, does not
#: rise above it again within ``_STALL_SPAN`` [rad] of its angle and reaches at
#: least the share ``_STALL_LIFT_SHARE`` [-] of the largest lift of its side. A
#: shorter or smaller dip is the noise of digitised data or a step of a
#: Reynolds number table: the lift comes back past it. A table of wide angles
#: can reach a larger lift far past its stall (a flat plate near 45 deg), so the
#: largest lift of a table is not always its stall.
_STALL_SPAN = math.radians(2.0)
_STALL_FALL = 0.005
_STALL_LIFT_SHARE = 0.25


def _lift_curve_start(alpha: np.ndarray, cl: np.ndarray, near: float) -> int:
    """Return the index of the table point at which the lift curve of the attached flow starts.

    The curve runs from the zero lift next to the angle *near*. When the lift
    at *near* is positive, the start is the last point below *near* without
    positive lift. Otherwise it is the first point above *near* without
    negative lift. It is an end of the table when the table has no such point.
    A table with reverse flow has more than one zero lift.

    Parameters
    ----------
    alpha : numpy.ndarray
        Angles of the table, ascending [rad].
    cl : numpy.ndarray
        Lift coefficient at *alpha* [-].
    near : float
        Angle [rad] next to the zero lift of the curve.

    Returns
    -------
    int
        Index of the start point.
    """
    if np.interp(near, alpha, cl) > 0.0:
        points = np.flatnonzero((alpha < near) & (cl <= 0.0))
        return int(points[-1]) if points.size else 0
    points = np.flatnonzero((alpha > near) & (cl >= 0.0))
    return int(points[0]) if points.size else len(alpha) - 1


def _stall_point(alpha: np.ndarray, cl: np.ndarray, side: int) -> int:
    """Return the index of the table point of the stall on one side.

    Walk from the zero lift of the attached flow (:func:`_lift_curve_start`)
    to larger angles (*side* 1) or to smaller angles (*side* -1). The stall is
    the first lift maximum of this walk that is a stall by the settings
    ``_STALL_SPAN``, ``_STALL_FALL`` and ``_STALL_LIFT_SHARE``. For *side* -1,
    "maximum" means the largest negative lift. Without such a maximum, the
    stall is at the largest lift of the walk. The caller does not count a point
    at an end of the table: the table can stop before the stall.

    Parameters
    ----------
    alpha : numpy.ndarray
        Angles of the table, ascending [rad].
    cl : numpy.ndarray
        Lift coefficient at *alpha* [-].
    side : int
        1 for the positive stall, -1 for the negative stall.

    Returns
    -------
    int
        Index of the point in the table.
    """
    start = _lift_curve_start(alpha, cl, 0.0)
    walk = np.arange(start, len(cl)) if side > 0 else np.arange(start, -1, -1)
    lift, angle = side * cl[walk], alpha[walk]
    # The points with more lift than all points before them. The dip after a
    # maximum lies between two of these points. The first point of the walk is
    # not a maximum: the lift does not rise to it.
    rises = np.flatnonzero(lift > np.concatenate(([-np.inf], np.maximum.accumulate(lift)[:-1])))
    if rises.size > 2:
        peaks, back = rises[1:-1], rises[2:]
        peak = lift[peaks]
        fall = peak - np.minimum.reduceat(lift, rises)[1:-1]
        # The angle at which the lift comes back above the maximum, between two points of the table.
        step = (peak - lift[back - 1]) / (lift[back] - lift[back - 1])
        span = np.abs(angle[back - 1] + step * (angle[back] - angle[back - 1]) - angle[peaks])
        stall = ((peak > 0.0) & (peak >= _STALL_LIFT_SHARE * lift.max()) & (fall >= _STALL_FALL * peak)
                 & (span > _STALL_SPAN))
        if stall.any():
            return int(walk[peaks[np.argmax(stall)]])
    # No maximum is a stall: the largest lift of the walk, at the smallest angle on a tie.
    first, last = sorted((start, int(walk[-1])))
    return first + int(np.argmax(side * cl[first:last + 1]))


def _largest_lift_point(alpha: np.ndarray, cl: np.ndarray, side: int) -> int:
    """Return the index of the largest lift (*side* 1) or of the smallest lift (*side* -1) of a table."""
    return int(np.argmax(side * cl))


def polar_limits(airfoils: Sequence) -> dict[str, np.ndarray] | None:
    """Return the limits of the tabulated section data of each strip.

    Parameters
    ----------
    airfoils : sequence
        The airfoil of each strip (``VortexLattice.airfoils``).

    Returns
    -------
    dict of numpy.ndarray or None
        Arrays with one value per strip: ``alpha_lo`` and ``alpha_hi``
        [rad] (the alpha range of the table), ``cl_max`` and
        ``alpha_cl_max`` [rad] (the lift and the angle of the positive
        stall), ``cl_min`` and ``alpha_cl_min`` [rad] (the negative stall).
        :func:`_stall_point` gives the stall. It is the first real lift
        maximum from the zero lift of the attached flow, so it is not the
        larger maximum that a table of wide angles can reach past its stall.
        A maximum (or minimum) at an end of the table is not a stall: its
        values are NaN. A strip with a linear airfoil has NaN everywhere.
        With post-stall completion, ``input_lo`` and ``input_hi`` [rad] bound
        the original data, and the limits of Cl come from the input points
        only. A maximum (or minimum) at an input end then counts as the
        stall limit. None if no strip is tabulated.
    """
    return _limits_at(airfoils, _stall_point)


def _limits_at(airfoils: Sequence,
               point: Callable[[np.ndarray, np.ndarray, int], int]) -> dict[str, np.ndarray] | None:
    """Return the result of :func:`polar_limits` with the stall points of *point*.

    *point* takes the angles [rad], the lift [-] and the side of a table and
    returns the index of the point, as :func:`_stall_point`.
    """
    n = len(airfoils)
    keys = ("alpha_lo", "alpha_hi", "cl_max", "alpha_cl_max", "cl_min", "alpha_cl_min")
    out = {k: np.full(n, np.nan) for k in keys}
    seen: dict[int, tuple] = {}
    any_tab = False
    for i, af in enumerate(airfoils):
        if not isinstance(af, TabulatedAirfoil):
            continue
        any_tab = True
        row = seen.get(id(af))
        if row is None:
            a, cl = af._prepare_arrays()[:2]
            completed = getattr(af, "completed", None)
            if completed is None:
                k_max, k_min = point(a, cl, 1), point(a, cl, -1)
            else:
                # Find the stall limits on the input points only. A model
                # hump past the input data is never a stall limit. A
                # maximum at an input end inside the completed table
                # counts: the input must end near stall.
                use = np.flatnonzero(~completed)
                k_max, k_min = ((int(use[point(a[use], cl[use], 1)]), int(use[point(a[use], cl[use], -1)])) if use.size
                                else (0, 0))
            in_max = 0 < k_max < a.size - 1
            in_min = 0 < k_min < a.size - 1
            row = (float(a[0]), float(a[-1]),
                   float(cl[k_max]) if in_max else np.nan, float(a[k_max]) if in_max else np.nan,
                   float(cl[k_min]) if in_min else np.nan, float(a[k_min]) if in_min else np.nan)
            if completed is not None:
                if "input_lo" not in out:
                    out["input_lo"] = np.full(n, -np.inf)
                    out["input_hi"] = np.full(n, np.inf)
                original = a[~completed]
                # A blend can use model values over the full common range.
                row += ((original[0], original[-1]) if original.size else (np.inf, -np.inf))
            seen[id(af)] = row
        for key, v in zip(keys, row):
            out[key][i] = v
        if len(row) > len(keys):
            out["input_lo"][i], out["input_hi"][i] = row[-2:]
    return out if any_tab else None


def polar_stats(limits: dict[str, np.ndarray] | None, cl: np.ndarray, alpha_eff: np.ndarray) -> dict | None:
    """Compare the section results with the limits of their polars.

    Parameters
    ----------
    limits : dict or None
        The result of :func:`polar_limits`.
    cl : numpy.ndarray
        Section lift coefficient of each strip.
    alpha_eff : numpy.ndarray
        Effective angle of attack of each strip [rad].

    Returns
    -------
    dict or None
        ``n_strips``, ``n_tabulated``, ``n_out_of_table``,
        ``max_excess_deg`` (the largest angle outside a table [deg]),
        ``n_past_stall``, ``stall_ratio`` (the largest Cl/Cl_max of the
        strips whose polar has a stall, positive and negative side),
        ``peak_cl`` and ``cl_max_at_peak`` (the strip of that ratio), and
        ``all_with_stall`` (every strip has a polar stall limit for its
        lift sign). ``fallback_max_local_cl`` [-] and
        ``fallback_max_alpha_eff_deg`` [deg] are the largest absolute
        values on strips without that limit (zero if there are none).
        ``completion_mask`` marks the final reads of model values when
        at least one strip uses post-stall completion. None if *limits*
        is None or the arrays are not finite.
    """
    if limits is None:
        return None
    cl = np.asarray(cl, dtype=float)
    ae = np.asarray(alpha_eff, dtype=float)
    if cl.shape != limits["alpha_lo"].shape or ae.shape != cl.shape or cl.size == 0:
        return None
    if not (np.isfinite(cl).all() and np.isfinite(ae).all()):
        return None
    tab = np.isfinite(limits["alpha_lo"])
    excess = np.where(tab, np.maximum(limits["alpha_lo"] - ae, ae - limits["alpha_hi"]), -np.inf)
    out_mask = excess > 1e-9
    has_max = np.isfinite(limits["cl_max"]) & (limits["cl_max"] > 0.0)
    has_min = np.isfinite(limits["cl_min"]) & (limits["cl_min"] < 0.0)
    cl_max = np.where(has_max, limits["cl_max"], 1.0)
    cl_min = np.where(has_min, limits["cl_min"], -1.0)
    r_pos = np.where(has_max & (cl > 0.0), cl / cl_max, 0.0)
    r_neg = np.where(has_min & (cl < 0.0), cl / cl_min, 0.0)
    past = ((has_max & (ae > np.where(has_max, limits["alpha_cl_max"], np.inf)))
            | (has_min & (ae < np.where(has_min, limits["alpha_cl_min"], -np.inf)))
            | (r_pos > 1.0) | (r_neg > 1.0))
    ratio = np.maximum(r_pos, r_neg)
    k = int(np.argmax(ratio))
    limit_at_k = limits["cl_max"][k] if r_pos[k] >= r_neg[k] else limits["cl_min"][k]
    fallback = ~(tab & np.where(cl < 0.0, has_min, has_max))
    stats = {
        "n_strips": int(cl.size),
        "n_tabulated": int(tab.sum()),
        "n_out_of_table": int(out_mask.sum()),
        "max_excess_deg": float(np.degrees(excess[out_mask].max())) if out_mask.any() else 0.0,
        "n_past_stall": int(past.sum()),
        "stall_ratio": float(ratio[k]),
        "peak_cl": float(cl[k]),
        "cl_max_at_peak": float(limit_at_k),
        "all_with_stall": bool(not fallback.any()),
        "fallback_max_local_cl": float(np.abs(cl[fallback]).max(initial=0.0)),
        "fallback_max_alpha_eff_deg": float(np.degrees(np.abs(ae[fallback]).max(initial=0.0))),
    }
    if "input_lo" in limits:
        used = (ae < limits["input_lo"]) | (ae > limits["input_hi"])
        if used.any():
            stats["completion_mask"] = used
    return stats


def _line_section_lift(solver: str, lattice: VortexLattice, spanwise_list: Sequence) -> np.ndarray:
    """Return the section lift coefficient [-] of each strip of a lifting line on the speed |W_s| of its relation.

    The section relation of a lifting line is ``G = 1/2 c |W_s| Cl(alpha_s)``
    (:mod:`ventorum.aero.section_speed`). The strip ``Cl`` of the results is
    ``2 G / (c V)`` with the speed of the whole onset. In sideslip on a swept
    wing, |W_s| is much lower than V, so ``Cl`` is much lower than the lift of
    the section, and the stall rules would warn too late. They read this lift.

    The nonlinear line solves the relation with the polar. Its lift is the
    polar lift at the section angle ``alpha_eff`` (the circulation lift when
    the polar has it). The linear line takes the speed ``|U_s|`` of the onset
    in the section plane for |W_s|. Its section angle is
    ``alpha_L0 + 2 G / (a0 c |U_s|)``, so its lift is
    ``a0 (alpha_eff - alpha_L0)``.

    Parameters
    ----------
    solver : str
        ``"linear"`` or ``"nonlinear"``.
    lattice : VortexLattice
        Lifting-line lattice of the solve.
    spanwise_list : sequence of SpanwiseResult
        The spanwise results, one per surface of the lattice (``alpha_eff`` [rad]).

    Returns
    -------
    numpy.ndarray
        Lift coefficient of each strip [-].
    """
    alpha = np.empty(lattice.n_strips)
    for surface, sw in zip(lattice.surfaces, spanwise_list):
        alpha[surface.strips] = sw.alpha_eff
    if solver == "linear":
        return np.maximum(lattice.a0, 1e-9) * (alpha - lattice.alpha_L0)
    groups: dict[int, tuple] = {}
    for i, airfoil in enumerate(lattice.airfoils):
        groups.setdefault(id(airfoil), (airfoil, []))[1].append(i)
    cl = np.empty(lattice.n_strips)
    for airfoil, strips in groups.values():
        circulation = isinstance(airfoil, TabulatedAirfoil) and airfoil.has_circulation_lift
        cl[strips] = (airfoil.Cl_circulation if circulation else airfoil.Cl)(alpha[strips])
    return cl


def _line_spanwise_stats(stats: dict | None, lattice: VortexLattice, spanwise_list: Sequence,
                        line_cl: np.ndarray) -> dict | None:
    """Return the spanwise statistics of a lifting line with its section lift in ``max_local_cl``.

    *stats* is the result of :func:`lattice_spanwise_stats` (or of the GPU
    kernel), or None. *line_cl* [-] is the result of :func:`_line_section_lift`.
    Without *stats*, the other values come from the spanwise results. None when
    one of their arrays is not finite: the trust score then reads them.
    """
    if stats is None:
        arrays = {name: np.concatenate([getattr(sw, name) for sw in spanwise_list])[None, :]
                  for name in ("gamma", "Cl", "Cd_i", "alpha_eff", "alpha_i", "local_lift")}
        arrays["control_edge_step"] = lattice.control_edge_step
        stats = spanwise_stats_batch([surface.strips for surface in lattice.surfaces], arrays)[0]
    if stats is None:
        return None
    return {**stats, "max_local_cl": float(np.abs(line_cl).max())}


def _completion_shares(mask, spanwise_list, spanwise_stats):
    """Return the shares of span and absolute lift on completed points [-]."""
    width = None if spanwise_stats is None else spanwise_stats.get("strip_width")
    estimated = width is None
    if width is None:
        # Some result paths supply strip centres [m] only. Integrate on
        # each surface separately. A vertical surface has no y extent.
        parts = []
        for sw in spanwise_list or ():
            y = np.asarray(sw.y, dtype=float)
            if y.size > 1 and np.ptp(y) > 0:
                parts.append(np.abs(np.gradient(y)))
            else:
                parts.append(np.ones(len(sw.Cl)))
        width = np.concatenate(parts) if parts else np.ones(mask.size)
    span = float(width[mask].sum() / width.sum())
    if not spanwise_list:
        return span, 0., estimated
    lift = width * np.abs(np.concatenate([sw.local_lift for sw in spanwise_list]))
    total = lift.sum()
    return span, float(lift[mask].sum() / total) if total > 0 else 0., estimated


#: Section lift coefficient [-] and effective angle [deg] below which a section
#: without a polar stall limit is not near its stall.
_STALL_FREE_CL = 1.20
_STALL_FREE_ALPHA_DEG = 12.0


def _section_stall_outcome(
    max_local_cl: float,
    max_alpha_eff_deg: float,
    *,
    linear_model: bool,
    polar: dict | None,
    fourier: bool = False,
    viscous: bool = False,
) -> tuple[float, list[str], list[str]]:
    """Apply the steady section-stall rules to lift [-] and effective angle [deg].

    The optional polar statistics come from :func:`polar_stats`. These are
    the same empirical trust limits for steady cases and stored histories.
    """
    stall_pen = 0.0
    warnings: list[str] = []
    recommendations: list[str] = []
    use_fixed = not (polar is not None and polar["all_with_stall"])
    if polar is not None and use_fixed:
        # Apply fixed limits only where the polar has no stall limit for the lift sign.
        max_local_cl = polar.get("fallback_max_local_cl", max_local_cl)
        max_alpha_eff_deg = polar.get("fallback_max_alpha_eff_deg", max_alpha_eff_deg)
    if use_fixed and (max_local_cl > 1.55 or max_alpha_eff_deg > 16.0):
        stall_pen = 0.50 + 0.35 * min(1.0, max(0.0, (max_local_cl - 1.55) / 0.5))
        if viscous:
            # With only linear airfoils, polar_limits returns None.
            if polar is None:
                message = "The section polar has no stall. The viscous coupling over-predicts lift here."
            else:
                message = "The viscous coupling has no polar stall limit for some strips. Check the section data."
            warnings.append(
                f"Severe stall risk: peak section Cl={max_local_cl:.2f} (alpha_eff={max_alpha_eff_deg:.1f} deg). {message}"
            )
        elif linear_model:
            warnings.append(
                f"Severe stall risk: peak section Cl={max_local_cl:.2f} (alpha_eff={max_alpha_eff_deg:.1f} deg). "
                "The linear section model has no stall and over-predicts lift here."
            )
            recommendations.append("Use solver='nonlinear' with section polars (e.g. from XFOIL).")
        else:
            warnings.append(
                f"Post-stall sections: peak section Cl={max_local_cl:.2f} (alpha_eff={max_alpha_eff_deg:.1f} deg). "
                "The lifting-line solution past maximum lift is not unique and not validated."
            )
    elif use_fixed and (max_local_cl > _STALL_FREE_CL or max_alpha_eff_deg > _STALL_FREE_ALPHA_DEG):
        stall_pen = 0.25 * max(0.0, (max_local_cl - _STALL_FREE_CL) / 0.35)
        warnings.append(
            f"Approaching section stall: peak section Cl={max_local_cl:.2f} (alpha_eff={max_alpha_eff_deg:.1f} deg)."
        )
    if polar is not None and (polar["n_past_stall"] > 0 or polar["stall_ratio"] > 0.9):
        # Use the polar limit for the lift sign at the peak ratio.
        ratio = polar["stall_ratio"]
        limit = polar["cl_max_at_peak"]
        label = "Cl_min" if limit < 0.0 else "Cl_max"
        if polar["n_past_stall"] > 0:
            stall_pen = max(stall_pen, 0.50 + 0.35 * min(1.0, max(0.0, (ratio - 1.0) / 0.3)))
            # A restarted viscous state can count strips past a lift peak of a polar without a stall limit.
            peak = f"peak section Cl={polar['peak_cl']:.2f}"
            if math.isfinite(limit):
                peak += f", polar {label}={limit:.2f}"
            where = (f"{polar['n_past_stall']} of {polar['n_strips']} strips are past the stall of their "
                     f"polar ({peak})")
            if viscous:
                warnings.append(
                    f"Post-stall sections: {where}. The viscous coupling uses the section polars. "
                    "The solution can depend on the starting angles and is not validated past stall."
                )
            elif linear_model:
                model = ("The Fourier solver extrapolates the fitted linear lift law"
                         if fourier else "This solver uses the linear part of the polars")
                warnings.append(f"Severe stall risk: {where}. {model} and over-predicts lift here.")
                recommendations.append("Use solver='nonlinear' with the same section polars.")
            else:
                warnings.append(
                    f"Post-stall sections: {where}. The lifting-line solution past maximum lift is not "
                    "unique and not validated."
                )
        else:
            stall_pen = max(stall_pen, 0.25 * (ratio - 0.9) / 0.1)
            warnings.append(
                f"Approaching section stall: peak section Cl={polar['peak_cl']:.2f} is "
                f"{100.0 * ratio:.0f} % of the polar {label} ({limit:.2f})."
            )
    return stall_pen, warnings, recommendations


def _is_finite(value: object) -> bool:
    """Return True when *value* is a finite number."""
    if isinstance(value, float):
        return math.isfinite(value)  # The usual case: no conversion needed.
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _sign_change_run(g: np.ndarray, rel_tol: float = 1e-6, skip: np.ndarray | None = None,
                     case_scale: float | None = None) -> int:
    """Return the longest run of consecutive sign changes of the steps of a sequence.

    The steps are ``d[j] = g[j + 1] - g[j]``. A step is a sign change when it
    and the step before it have opposite signs. The function returns the
    largest number of such steps in a row. A step with
    ``|d| <= rel_tol * scale`` has no sign: it is not a sign change and it
    stops the run. The scale is *case_scale* (the largest ``|Gamma|`` of all
    surfaces of the case) when it is finite and positive, else ``max|g|``.
    A sequence with ``max|g| < rel_tol * case_scale`` (a surface without
    load, whose circulation is round-off) gives 0. A step marked in *skip*
    (a step near a side edge of a control) also has no sign. A smooth load
    with physical extrema gives runs of one or two; a saw-tooth (the strips
    alternate up and down) gives one long run.

    Parameters
    ----------
    g : array_like
        The sequence, for example the spanwise circulation of one surface
        [m^2/s].
    rel_tol : float
        Relative size of a step that has no sign [-].
    skip : array_like of bool, optional
        Shape (len(g) - 1,): True for each step that has no sign.
    case_scale : float or None, optional
        The largest ``|Gamma|`` of all surfaces of the case [m^2/s]. None,
        zero or a value that is not finite gives the scale ``max|g|``.

    Returns
    -------
    int
        The longest run (0 for fewer than four values).
    """
    g = np.asarray(g, dtype=float)
    if g.size < 4:
        return 0
    return int(_sign_change_run_rows(g[None, :], rel_tol, None if skip is None else np.asarray(skip)[None, :],
                                     None if case_scale is None else np.array([case_scale], dtype=float))[0])


def _sign_change_run_rows(G: np.ndarray, rel_tol: float = 1e-6, skip: np.ndarray | None = None,
                          case_scale: np.ndarray | None = None) -> np.ndarray:
    """Return :func:`_sign_change_run` of each row of *G* (shape (K, m)), with the same rules.

    *skip* has the shape (m - 1,) or (K, m - 1): True for each step that has
    no sign. *case_scale* has the shape (K,): the largest ``|Gamma|`` of all
    surfaces of each case [m^2/s] (see :func:`_sign_change_run`).
    """
    G = np.asarray(G, dtype=float)
    K, m = G.shape
    if m < 4:
        return np.zeros(K, dtype=int)
    d = G[:, 1:] - G[:, :-1]
    row_max = np.abs(G).max(axis=1)
    scale = np.maximum(row_max, 1e-300)
    quiet = np.zeros(K, dtype=bool)
    if case_scale is not None:
        # One scale for all surfaces of a case: a surface without load (round-off circulation) has
        # no step above the threshold of the loaded surfaces. With one surface the scale is max|g|.
        cs = np.broadcast_to(np.asarray(case_scale, dtype=float), (K,))
        use = np.isfinite(cs) & (cs > 0.0)
        scale = np.where(use, np.maximum(cs, 1e-300), scale)
        quiet = use & (row_max < rel_tol * cs)
    keep = np.abs(d) > rel_tol * scale[:, None]
    if skip is not None:
        keep &= ~np.broadcast_to(np.asarray(skip, dtype=bool), d.shape)
    s = np.where(keep, np.sign(d), 0.0)
    change = s[:, 1:] * s[:, :-1] < 0.0
    if not change.any():
        # No adjacent steps of opposite sign: every run is 0, and the quiet mask also gives 0.
        return np.zeros(K, dtype=int)
    # Length of the run that ends at each step: the distance to the last step that is not a change.
    j = np.arange(change.shape[1])
    last_break = np.maximum.accumulate(np.where(change, -1, j[None, :]), axis=1)
    run = np.where(change, j[None, :] - last_break, 0)
    return np.where(quiet, 0, run.max(axis=1)).astype(int)


def _case_gamma_scale(G: np.ndarray, surface_strips: Sequence) -> np.ndarray:
    """Return the largest ``|Gamma|`` of all surfaces of each case [m^2/s] (shape (K,))."""
    G = np.asarray(G, dtype=float)
    out = np.zeros(G.shape[0])
    for sl in surface_strips:
        g = G[:, sl]
        if g.shape[1]:
            # np.fmax would drop a NaN; np.maximum keeps it, so a case that is not finite keeps the old rule.
            out = np.maximum(out, np.abs(g).max(axis=1))
    return out


def spanwise_stats_batch(surface_strips: Sequence, arrays: dict[str, np.ndarray]) -> list[dict | None]:
    """Return the spanwise statistics of the trust score for K cases at once.

    Parameters
    ----------
    surface_strips : sequence of slices or index arrays
        The strips of each surface (the split of the spanwise results).
    arrays : dict of (K, n_strips) arrays
        ``gamma``, ``Cl``, ``Cd_i``, ``alpha_eff``, ``alpha_i``,
        ``local_lift`` and, if present, ``Cd_profile`` and ``Cm_section``
        (a value of None means "absent" for all cases). The optional entry
        ``control_edge_step`` is the (n_strips,) bool array of the lattice
        (``VortexLattice.control_edge_step``): the steps near a side edge
        of a control, which the saw-tooth measure does not count. The
        saw-tooth measure uses the largest ``|Gamma|`` of all surfaces of
        each case as its scale (see :func:`_sign_change_run`).

    Returns
    -------
    list of dict or None
        For each case the values that :func:`evaluate_aerodynamic_trust`
        computes from the spanwise results (``max_local_cl``,
        ``max_alpha_eff_deg``, ``sign_change_run``), or None when an array of the
        case is not finite (the caller then passes the spanwise results, so
        that the warning names the array).
    """
    names = [n for n in ("gamma", "Cl", "Cd_i", "alpha_eff", "alpha_i", "local_lift", "Cd_profile", "Cm_section")
             if arrays.get(n) is not None]
    K = arrays["gamma"].shape[0]
    finite = np.ones(K, dtype=bool)
    for n in names:
        finite &= np.isfinite(arrays[n]).all(axis=1)
    cl = np.abs(arrays["Cl"])
    ae = np.abs(arrays["alpha_eff"])
    max_cl = np.zeros(K)
    max_ae = np.zeros(K)
    n_run = np.zeros(K, dtype=int)
    edge = arrays.get("control_edge_step")
    case_scale = _case_gamma_scale(arrays["gamma"], surface_strips)
    for sl in surface_strips:
        g = arrays["gamma"][:, sl]
        if g.shape[1] == 0:
            continue
        max_cl = np.maximum(max_cl, cl[:, sl].max(axis=1))
        max_ae = np.maximum(max_ae, np.degrees(ae[:, sl].max(axis=1)))
        skip = None if edge is None else np.asarray(edge, dtype=bool)[sl][:-1]
        n_run = np.maximum(n_run, _sign_change_run_rows(g, skip=skip, case_scale=case_scale))
    return [{"max_local_cl": float(max_cl[k]), "max_alpha_eff_deg": float(max_ae[k]),
             "sign_change_run": int(n_run[k])}
            if finite[k] else None for k in range(K)]


def lattice_spanwise_stats(lattice: VortexLattice | None, spanwise_list: Sequence | None) -> dict | None:
    """Return the spanwise statistics for control edges and section polar reads.

    The saw-tooth measure needs the steps near the side edges of the
    controls (``VortexLattice.control_edge_step``), which the spanwise
    results do not carry. A solver gives this value to
    :func:`evaluate_aerodynamic_trust` as *spanwise_stats*.

    Parameters
    ----------
    lattice : VortexLattice or None
        The lattice of the solve.
    spanwise_list : sequence of SpanwiseResult or None
        The spanwise results, one per surface of the lattice.

    Returns
    -------
    dict or None
        The statistics of :func:`spanwise_stats_batch` for the case, with
        ``strip_width`` [m] for the section profile loads. None if neither
        control edges nor profile loads need the lattice, if the results
        do not match its surfaces or if a value is not finite.
    """
    edge = None if lattice is None else getattr(lattice, "control_edge_step", None)
    if lattice is None or not spanwise_list or len(spanwise_list) != len(lattice.surfaces):
        return None
    width = getattr(lattice, "width", None) if spanwise_list[0].Cd_profile is not None else None
    if edge is None and width is None:
        return None
    strips = [sf.strips for sf in lattice.surfaces]
    n_s = len(edge) if edge is not None else len(width)
    if any(np.size(sw.gamma) != len(range(*sl.indices(n_s))) for sw, sl in zip(spanwise_list, strips)):
        return None
    arrays: dict[str, np.ndarray | None] = {"control_edge_step": edge}
    for name in ("gamma", "Cl", "Cd_i", "alpha_eff", "alpha_i", "local_lift", "Cd_profile", "Cm_section"):
        parts = [getattr(sw, name) for sw in spanwise_list]
        if any(p is None for p in parts):
            # An absent optional field must not hide a bad value on another surface.
            if any(not np.isfinite(p).all() for p in parts if p is not None):
                return None
            arrays[name] = None
        else:
            arrays[name] = np.concatenate(parts)[None, :]
    stats = spanwise_stats_batch(strips, arrays)[0]
    if stats is not None and width is not None:
        stats["strip_width"] = width
    return stats


_ONSET_NAMES = ("u", "v", "w", "p", "q", "r")


def _without_round_off(score: float) -> float:
    """Return a score [-] for the comparison with a rating limit.

    A sum of penalties has round-off: 1 - (0.20 + 0.40) is 0.3999999999999999.
    This is the limit 0.40 of the rating LOW.
    """
    return round(score, 12)


def _lower_rating_one_step(score, penalties, name):
    """Lower a score by one rating band and record the change in *penalties* [name].

    The step is that of :func:`_lower_band_keep_order`. The rules of two
    solutions and of the pressure Kutta condition use it.
    """
    lower = _lower_band_keep_order(score)
    if lower < score:
        penalties[name] = score - lower
    return lower


def _lower_band_keep_order(score: float) -> float:
    """Return a score [-] one rating band lower that keeps the order of the scores.

    A HIGH score goes to the lower limit of MODERATE and a MODERATE score to
    the lower limit of LOW. A lower score is multiplied by the ratio of the
    LOW and MODERATE limits: a LOW score becomes UNRELIABLE, and an
    UNRELIABLE score stays UNRELIABLE. The step is monotone: a higher score
    never gives a lower result. (The lower limit of the next band would give
    0 to every LOW score, below the UNRELIABLE scores that the step lowers.)
    All rules that take one band use it, so a worse state never gets the
    better score: a larger body incidence, or an UNRELIABLE-level flag of
    two solutions in place of a lower-level one.
    """
    level = _without_round_off(score)
    if level >= RATING_SCORE_HIGH:
        return RATING_SCORE_MODERATE
    if level >= RATING_SCORE_MODERATE:
        return RATING_SCORE_LOW
    return score * (RATING_SCORE_LOW / RATING_SCORE_MODERATE)


def _rating_from_score(score: float) -> str:
    """Return the trust rating name of a score [-]. All results use this function.

    A score of exactly a limit gets the higher rating, also when the sum of
    the penalties has round-off (see :func:`_without_round_off`).
    """
    level = _without_round_off(score)
    if level >= RATING_SCORE_HIGH:
        return "HIGH"
    if level >= RATING_SCORE_MODERATE:
        return "MODERATE"
    if level >= RATING_SCORE_LOW:
        return "LOW"
    return "UNRELIABLE"


def _later_score(trust: TrustScore, factors: Mapping[str, float]) -> tuple[float, str]:
    """Return the score [-] and the rating of a finished trust after a later rule.

    *factors* [-] are the factors of *trust* with the penalty of the rule. A
    later rule never improves a result. The score is the lower of the old
    score and the cap, one minus the sum of the factors without the error
    model. The old score has the step of one rating band and the other rules
    that this sum cannot give. A lower old rating stays, because some rules
    set the rating without a change of the score.
    """
    cap = max(0.0, 1.0 - min(1.0, sum(value for name, value in factors.items() if name != "error_model")))
    score = min(trust.score, cap)
    return score, min(trust.rating, _rating_from_score(score), key=TRUST_RATING_ORDER.index)


def _grade_two_solutions(primary: dict, other: dict, keys: tuple[str, ...],
                        absolute_limits: dict[str, float],
                        relative_limit: float = _TWO_SOLUTION_RELATIVE_LIMIT) -> dict:
    """Return the graded comparison of two converged solutions.

    One rule compares the two roots for the two-solution check, the 2D
    hysteresis pair and the lifting-line hysteresis pair. For each key the
    spread is ``|other - primary|`` and the limit is
    ``max(relative_limit * |primary|, absolute_limits[key])``. A spread above
    a limit gives the rating UNRELIABLE; a smaller spread gives MODERATE (one
    rating band lower than HIGH) with the spread as the uncertainty.

    Parameters
    ----------
    primary : dict
        Coefficients of the primary solution, keys in *keys* [-].
    other : dict
        Coefficients of the other solution, keys in *keys* [-].
    keys : tuple of str
        Coefficient names to compare (for example ``("Cl", "Cd", "Cm")``).
    absolute_limits : dict
        Absolute floor of each key [-].
    relative_limit : float, optional
        Relative part of each limit [-]. Default
        :data:`_TWO_SOLUTION_RELATIVE_LIMIT`.

    Returns
    -------
    dict
        ``spread`` and ``limits`` (dicts by key), ``unreliable`` (bool) and
        ``rating`` (``"UNRELIABLE"`` or ``"MODERATE"``).
    """
    spread = {key: abs(float(other[key]) - float(primary[key])) for key in keys}
    limits = {key: max(relative_limit * abs(float(primary[key])), absolute_limits[key]) for key in keys}
    unreliable = any(spread[key] > limits[key] for key in keys)
    return {
        "spread": spread,
        "limits": limits,
        "unreliable": unreliable,
        "rating": "UNRELIABLE" if unreliable else "MODERATE",
    }


def _apply_post_stall_branch_trust(trust: TrustScore, CL: float, CDi: float, CD_total: float | None) -> TrustScore:
    """Apply the post-stall branch cap to an existing trust score.

    Add the penalty :data:`POST_STALL_BRANCH_PENALTY` to the factors when it is
    not present, and add its warning and recommendation. The new score and
    rating are those of :func:`_later_score`, never better than the old ones.
    A trust that already has a positive ``post_stall_branch`` factor is
    returned unchanged.

    Parameters
    ----------
    trust : TrustScore
        Trust of the result (modified copy returned).
    CL, CDi : float
        Lift and induced-drag coefficients of the uncertainty bands [-].
    CD_total : float or None
        Total drag coefficient [-], or None.

    Returns
    -------
    TrustScore
        The capped trust.
    """
    if trust is None or float(trust.factors.get("post_stall_branch", 0.0)) > 0.0:
        return trust
    factors = dict(trust.factors)
    factors["post_stall_branch"] = POST_STALL_BRANCH_PENALTY
    score, rating = _later_score(trust, factors)
    warnings = list(trust.warnings)
    message = ("Non-unique post-stall solution branches: section slope dCl/dalpha is at or below "
               "zero and multiple solutions exist.")
    if message not in warnings:
        warnings.append(message)
    recommendations = list(trust.recommendations)
    rec = "Treat post-stall aerodynamic forces with caution; compare both solution branches."
    if rec not in recommendations:
        recommendations.append(rec)
    unc_cl, unc_cdi, unc_ld = _rated_bands(CL, CDi, CD_total, score, trust._drag_limited, trust._lift_effect)
    return dataclasses.replace(
        trust, score=score, rating=rating, factors=factors,
        uncertainty_CL=unc_cl, uncertainty_CDi=unc_cdi, uncertainty_LD=unc_ld,
        warnings=warnings, recommendations=recommendations,
    )


def _coupled_ground_trust(trust: TrustScore, h_over_c: float, thick_wing: dict | None, uses_height: Sequence[bool],
                          CL: float, CDi: float, CD_total: float | None) -> TrustScore:
    """Return the trust of a steady lattice result with the ground rules of its viscous coupling.

    An unsteady run of the lattice with section polars starts from the trust of
    the steady solve without them. Polars at the strip height hold the 2D
    thickness and viscous effects of the gap. The ground text and the
    thick-wing rule are then those of the coupled steady state. All other
    rules stay.

    Parameters
    ----------
    trust : TrustScore
        Trust of the steady solve near the ground, without the polars.
    h_over_c : float
        Clearance ratio of the ground proximity rule [-].
    thick_wing : dict or None
        Result of :func:`ventorum.core._thick_wing.case` for the strips whose
        polar does not hold the height, or None.
    uses_height : sequence of bool
        True for each strip whose section polar is at the strip height.
    CL, CDi : float
        Lift and induced-drag coefficients of the steady solve [-].
    CD_total : float or None
        Total drag coefficient [-], or None.

    Returns
    -------
    TrustScore
        The changed copy.
    """
    thick = _thick_wing.outcome("viscous_vlm", h_over_c, thick_wing)
    # Keep the place of the penalty: the order of a float sum changes its last bit (Python 3.11).
    factors = dict(trust.factors)
    if thick is not None:
        factors["thick_wing_ground"] = max(0.0, thick[0] - factors["ground_proximity"])
    else:
        factors.pop("thick_wing_ground", None)
    # The score follows the factors again, so it rises when the thick-wing penalty goes away. A step of one
    # rating band cannot be among the factors: the steady solve of a lattice history reads no two-solution
    # flag of a polar, and it has no body and no pressure Kutta condition.
    warnings = []
    for text in trust.warnings:
        if text.startswith(("Strong ground effect", "Extreme ground proximity")):
            text = f"{text.partition(').')[0]}). {_thin_wing_ground_limit(uses_height, thick is not None)}"
        elif text.startswith(_thick_wing.LABEL):
            text = None if thick is None else thick[1]
        if text is not None:
            warnings.append(text)
    if "thick_wing_ground" not in trust.factors:
        return dataclasses.replace(trust, factors=factors, warnings=warnings, recommendations=list(trust.recommendations))
    cap = max(0.0, 1.0 - min(1.0, sum(value for name, value in factors.items() if name != "error_model")))
    score = min(1.0 - factors.get("error_model", 0.0), cap)
    rating = _rating_from_score(score)
    # The rules of the lattice that leave the score unchanged.
    if any("The VLM rating is UNRELIABLE" in text for text in warnings):
        rating = "UNRELIABLE"
    elif rating in ("HIGH", "MODERATE") and _INFLOW_EDGE_NOTE in warnings:
        rating = "LOW"
    elif rating == "HIGH" and any(note in warnings for note in (_WAKE_FOLD_NOTE, _CAMBER_JOINT_NOTE, _CAMBER_MISMATCH_NOTE)):
        rating = "MODERATE"
    effect = 0.0 if thick is None else thick[2]
    unc_cl, unc_cdi, unc_ld = _rated_bands(CL, CDi, CD_total, score, trust._drag_limited, effect)
    return dataclasses.replace(trust, score=score, rating=rating, factors=factors, warnings=warnings,
                               recommendations=list(trust.recommendations), uncertainty_CL=unc_cl,
                               uncertainty_CDi=unc_cdi, uncertainty_LD=unc_ld, _lift_effect=effect)


def _apply_two_solution_trust(trust: TrustScore, comparison: dict, CL: float, CDi: float,
                             CD_total: float | None) -> TrustScore:
    """Apply the graded two-solution rating to an existing trust score.

    An UNRELIABLE comparison gives score 0 and the rating UNRELIABLE. A
    comparison below the limits lowers the rating one band with
    :func:`_lower_rating_one_step` and keeps the old rating when it was already
    lower. The score change is recorded in the factor ``two_solution_pair``.

    Parameters
    ----------
    trust : TrustScore
        Trust of the result (modified copy returned).
    comparison : dict
        Result of :func:`_grade_two_solutions`.
    CL, CDi : float
        Lift and induced-drag coefficients of the uncertainty bands [-].
    CD_total : float or None
        Total drag coefficient [-], or None.

    Returns
    -------
    TrustScore
        The updated trust.
    """
    if trust is None:
        return trust
    factors = dict(trust.factors)
    if comparison["unreliable"]:
        score = 0.0
        rating = "UNRELIABLE"
        factors["two_solution_pair"] = float(trust.score)
    else:
        score = _lower_rating_one_step(float(trust.score), factors, "two_solution_pair")
        rating = _rating_from_score(score)
        if TRUST_RATING_ORDER.index(trust.rating) < TRUST_RATING_ORDER.index(rating):
            rating = trust.rating
    unc_cl, unc_cdi, unc_ld = _rated_bands(CL, CDi, CD_total, score, trust._drag_limited, trust._lift_effect)
    return dataclasses.replace(
        trust, score=score, rating=rating, factors=factors,
        uncertainty_CL=unc_cl, uncertainty_CDi=unc_cdi, uncertainty_LD=unc_ld,
        warnings=list(trust.warnings), recommendations=list(trust.recommendations),
    )


def _pressure_kutta_note_score(score, penalties):
    """Lower the rating one band for reverse flow from a panel solve.

    The step keeps the order of the scores [-] and keeps an UNRELIABLE
    rating. Count the warning once per condition.
    """
    return _lower_rating_one_step(score, penalties, "pressure_kutta_reverse_flow")


def morino_kutta_note(kutta_residual: float | None = None) -> str:
    """Return the trust note of a 3D panel result with the Morino Kutta condition.

    The Morino condition (Morino and Kuo 1974) sets the wake doublet equal
    to the jump of the surface doublets at the trailing edge. It is linear,
    so the panel solve has no Kutta iteration: ``kutta_converged`` is
    always True and ``kutta_iters`` is 0, and the convergence flag of the
    panel solve (``SolverResult.converged`` of the panel solver) refers
    only to the linear solve. The condition does not set the pressure jump
    at the trailing edge to zero; ``kutta_residual`` gives that jump.

    Parameters
    ----------
    kutta_residual : float or None, optional
        Largest pressure-coefficient jump between the upper and the lower
        trailing-edge panels [-] (``PanelResult.kutta_residual``). None
        when the result does not give it.

    Returns
    -------
    str
        The note.
    """
    text = ("Morino Kutta condition: the condition is linear, so the panel solve has no Kutta iteration "
            "(kutta_converged is always True, kutta_iters is 0) and the convergence flag of the panel solve "
            "refers only to the linear solve. The condition does not set the trailing-edge pressure jump to zero")
    if kutta_residual is not None and _is_finite(kutta_residual):
        return (f"{text}: the largest jump of Cp between the upper and the lower trailing-edge panels "
                f"(kutta_residual) is {float(kutta_residual):.3g}. Use panel_kutta=\"pressure\" to remove it.")
    return f"{text}. Use panel_kutta=\"pressure\" to remove it."


def float32_residual_warnings(residuals: dict | None) -> list[str]:
    """Return the trust warnings of the float64 residuals of a float32 GPU solve.

    Parameters
    ----------
    residuals : dict or None
        The float64 relative residual ``||b - A64 x|| / ||b||`` [-] of each
        unit solution of the float32 GPU 3D panel solve, with the unit onset
        index (0 to 5 for u, v, w, p, q, r) as the key
        (``details["dispatch"]["float64_relative_residuals"]``). None or an
        empty dict gives no warning.

    Returns
    -------
    list of str
        One warning when a value is above :data:`FLOAT32_RESIDUAL_WARNING`
        or is not finite, else an empty list.

    Notes
    -----
    The relative residual bounds the normwise backward error of the
    solution (N. J. Higham, Accuracy and Stability of Numerical
    Algorithms, 2nd ed., SIAM, 2002, chapter 7): the float32 solution is the
    exact solution of a system that differs from the float64 system by
    about this relative amount. The forward error can be larger by the
    condition number of the system.
    """
    if not residuals:
        return []
    bad = []
    for key, value in sorted(residuals.items(), key=lambda kv: int(kv[0])):
        v = float(value)
        if not math.isfinite(v) or v > FLOAT32_RESIDUAL_WARNING:
            k = int(key)
            name = _ONSET_NAMES[k] if 0 <= k < len(_ONSET_NAMES) else str(k)
            bad.append((name, v))
    if not bad:
        return []
    text = ", ".join(f"{name} {v:.2e}" for name, v in bad)
    return [
        f"Float32 GPU solve: the float64 relative residual ||b - A64 x|| / ||b|| of the unit solution "
        f"({text}) is above {FLOAT32_RESIDUAL_WARNING:.0e} or not finite. The float32 solution is then "
        "the exact solution of a system that differs from the float64 system by about that relative "
        "amount, and the loads can have a relative error of that order times the condition number. "
        "Normal values are 1e-7 to 2e-5. Check the mesh for thin or nearly coincident panels; a float64 "
        "solve of the same case gives a reference."
    ]


#: Warning and recommendation of a solve that did not converge (penalty:
#: :data:`NONCONVERGENCE_PENALTY`). The time histories apply the same values.
NONCONVERGENCE_WARNING = "Solver did not converge to the specified tolerance."
NONCONVERGENCE_RECOMMENDATION = "Increase max_iterations, or check for post-stall conditions."


#: Relative residual [-] of a refined float32 GPU solve of the viscous
#: coupling above which the result is UNRELIABLE. Between the floor of the
#: method and this value, the rating is at most MODERATE. The value is a
#: decision, not a calibration: at 1e-3 the solution can be wrong by about
#: 0.1 % times the condition number of the system.
REFINEMENT_RESIDUAL_UNRELIABLE = 1.0e-3


def cap_refinement_trust(trust: TrustScore, residual: float, floor: float, CL: float, CDi: float,
                         CD_total: float | None) -> TrustScore:
    """Cap the trust of a result whose float32 LU refinement missed its floor.

    A relative residual above *floor* gives at most MODERATE. A residual
    above :data:`REFINEMENT_RESIDUAL_UNRELIABLE` or a nonfinite residual
    gives UNRELIABLE. The score drops to the lower limit of the capped
    band, as for the reverse-flow cap of the pressure Kutta condition.
    The factor ``float32_refinement`` records the score change.

    Parameters
    ----------
    trust : TrustScore
        Trust of the result.
    residual : float
        Largest relative residual ``||b - A x|| / ||b||`` [-] after refinement.
    floor : float
        Floor of the relative residual of the method [-].
    CL, CDi : float
        Lift and induced-drag coefficients [-] of the uncertainty bands.
    CD_total : float or None
        Total drag coefficient [-], or None.

    Returns
    -------
    TrustScore
        The capped trust, or *trust* when the residual is at or below *floor*.
    """
    residual = float(residual)
    if math.isfinite(residual) and residual <= floor:
        return trust
    unreliable = not math.isfinite(residual) or residual > REFINEMENT_RESIDUAL_UNRELIABLE
    cap, limit = ("UNRELIABLE", 0.0) if unreliable else ("MODERATE", RATING_SCORE_MODERATE)
    if TRUST_RATING_ORDER.index(trust.rating) <= TRUST_RATING_ORDER.index(cap):
        return trust
    score = min(trust.score, limit)
    factors = {**trust.factors, "float32_refinement": trust.score - score}
    unc_cl, unc_cdi, unc_ld = _rated_bands(CL, CDi, CD_total, score, trust._drag_limited, trust._lift_effect)
    return dataclasses.replace(trust, score=score, rating=cap, factors=factors, uncertainty_CL=unc_cl,
                               uncertainty_CDi=unc_cdi, uncertainty_LD=unc_ld,
                               warnings=list(trust.warnings), recommendations=list(trust.recommendations))


def cap_nonconvergence_trust(trust: TrustScore, CL: float, CDi: float, CD_total: float | None) -> TrustScore:
    """Apply the non-convergence penalty of a steady solve to a derived result.

    Use this function when a later iteration, for example a step of a time
    history, does not converge. The function adds
    :data:`NONCONVERGENCE_PENALTY` to the ``numerical`` factor, as
    :func:`evaluate_aerodynamic_trust` does for ``converged=False``. The score
    and the rating are never better than the old ones (:func:`_later_score`).
    A trust that already has the non-convergence warning does not change,
    so the penalty applies once.

    Parameters
    ----------
    trust : TrustScore
        Trust of the result.
    CL, CDi : float
        Lift and induced-drag coefficients [-] of the uncertainty bands.
    CD_total : float or None
        Total drag coefficient [-], or None.

    Returns
    -------
    TrustScore
        The penalized trust, or *trust* when it already has the penalty.
    """
    if NONCONVERGENCE_WARNING in trust.warnings:
        return trust
    factors = dict(trust.factors)
    factors["numerical"] = factors.get("numerical", 0.0) + NONCONVERGENCE_PENALTY
    score, rating = _later_score(trust, factors)
    recommendations = list(trust.recommendations)
    if NONCONVERGENCE_RECOMMENDATION not in recommendations:
        recommendations.append(NONCONVERGENCE_RECOMMENDATION)
    unc_cl, unc_cdi, unc_ld = _rated_bands(CL, CDi, CD_total, score, trust._drag_limited, trust._lift_effect)
    return dataclasses.replace(trust, score=score, rating=rating, factors=factors, uncertainty_CL=unc_cl,
                               uncertainty_CDi=unc_cdi, uncertainty_LD=unc_ld,
                               warnings=[*trust.warnings, NONCONVERGENCE_WARNING],
                               recommendations=recommendations)


@functools.lru_cache(maxsize=512, typed=True)
def _error_model_outcome(
    solver: str,
    AR: float,
    sweep_deg: float,
    taper: float | None,
    n_chord: int | None,
    n_span: int | None,
    h_over_c: float | None,
    controls: tuple[tuple[float, float], ...],
) -> tuple[float, tuple[str, ...], tuple[str, ...]] | None:
    """Return the score, the warnings and the recommendations of the calibrated error model.

    The outcome depends only on the inputs of :func:`predicted_error`, and
    these are the same for all cases of a sweep. The cache keeps the
    outcome of each input set, so a sweep computes it once. The arguments
    are those of :func:`predicted_error` (sweep in deg, *h_over_c* [-]).

    Returns
    -------
    tuple of (float, tuple of str, tuple of str) or None
        The score of :func:`error_score` [-], the warnings and the
        recommendations (empty below the HIGH band), or None when the model
        does not apply.
    """
    model = predicted_error(
        solver, AR, sweep_qc_deg=sweep_deg, taper=taper, n_chord=n_chord,
        n_span=n_span, h_over_c=h_over_c, controls=controls,
    )
    if model is None:
        return None
    error, k, terms = model
    if k * error >= ERROR_BAND_HIGH:
        m_warn, m_rec = _error_model_messages(solver, k, error, terms, AR, sweep_deg)
    else:
        m_warn, m_rec = [], []
    return error_score(k * error), tuple(m_warn), tuple(m_rec)


_VISCOUS_BASE = {"viscous_llt": "linear", "viscous_vlm": "vlm", "viscous_panel3d": "panel3d"}


def _trust_geometry(surfaces, max_sweep_rad, solver_type, taper, controls) -> tuple:
    """Return the solver, sweep [deg], taper [-], control inputs [rad, -] and lifting-line sweep [deg].

    The last value is the sweep of the lifting-line mesh limit: the largest
    quarter-chord segment sweep of the main lifting surface when
    *surfaces* has one, else the given *max_sweep_rad* [deg]. It is 0.0
    for the other solvers.
    """
    solver = (solver_type or "linear").lower()
    solver = _VISCOUS_BASE.get(solver, solver)
    max_sweep = 0.0
    if max_sweep_rad is not None:
        max_sweep = float(abs(max_sweep_rad))
    elif surfaces:
        for s in surfaces:
            if hasattr(s, "sweep_le"):
                max_sweep = max(max_sweep, abs(float(getattr(s, "sweep_le", 0.0))))
    sweep_deg = float(np.degrees(max_sweep))
    if taper is None and surfaces and isinstance(surfaces[0], LiftingSurface):
        taper = surface_tip_chord_ratio(surfaces[0])
    is_llt = solver in LIFTING_LINE_SOLVERS
    llt_sweep = 0.0
    if is_llt and solver != "fourier":
        main_sweep = _main_surface_sweep_deg(surfaces)
        if main_sweep is not None:
            llt_sweep = main_sweep
        elif max_sweep_rad is not None:
            llt_sweep = float(np.degrees(abs(float(max_sweep_rad))))
    return solver, is_llt, sweep_deg, taper, tuple(map(tuple, controls)) if controls else (), llt_sweep


def _compressibility_penalty(mach: float) -> float:
    """Return the steady compressibility penalty [-] for a Mach number [-]."""
    if mach <= MACH_LIMIT_INCOMPRESSIBLE:
        return 0.0
    return 0.60 + 0.30 * min(1.0, (mach - MACH_LIMIT_INCOMPRESSIBLE) / 0.35)


def _compressibility_outcome(condition: FlightCondition | None, local_speed_max: float | None = None) -> tuple:
    """Return the Mach penalty [-], warnings and recommendations of one condition.

    *local_speed_max* [m/s] is the largest local onset speed with the body
    rates. When it is above ``V_inf``, the local Mach number (the rated Mach
    number times ``local_speed_max / V_inf``) also gets the envelope rule.
    """
    warnings: list[str] = []
    recommendations: list[str] = []
    mach_pen = 0.0
    if condition is not None:
        correction_applied = getattr(condition, "mach", None) is not None and condition.mach > 0.0
        a_sound = isa_speed_of_sound(getattr(condition, "rho", RHO_SL))
        mach_v = float(condition.V_inf) / a_sound
        mach = float(condition.mach) if correction_applied else mach_v
        mismatch = mach_speed_mismatch(condition)
        mach_rated = max(mach, mach_v) if mismatch is not None else mach

        if mach_rated > MACH_LIMIT_INCOMPRESSIBLE:
            mach_pen = _compressibility_penalty(mach_rated)
            if correction_applied and mach_rated > mach:
                warnings.append(
                    f"Out of the valid envelope: V_inf/a={mach_v:.2f} > {MACH_LIMIT_INCOMPRESSIBLE} (ISA speed "
                    f"of sound {a_sound:.1f} m/s at the air density). The stated Mach number {mach:.2f} does not "
                    "agree with it, so the rating uses the larger of the two. The Prandtl-Glauert correction "
                    "uses the stated Mach number."
                )
            elif correction_applied:
                warnings.append(
                    f"Out of the valid envelope: Mach={mach:.2f} > {MACH_LIMIT_INCOMPRESSIBLE}. "
                    "The Prandtl-Glauert correction is applied and is not validated above Mach 0.3."
                )
            else:
                warnings.append(
                    f"Out of the valid envelope: Mach={mach:.2f} > {MACH_LIMIT_INCOMPRESSIBLE} (ISA speed of "
                    f"sound {a_sound:.1f} m/s at the air density). The methods are incompressible and no "
                    "compressibility correction is applied."
                )
                recommendations.append("Reduce the speed, or use a compressible method.")
        speed = float(condition.V_inf)
        if (local_speed_max is not None and np.isfinite(local_speed_max) and speed > 0.0
                and local_speed_max > speed):
            mach_local = mach_rated * float(local_speed_max) / speed
            if mach_local > MACH_LIMIT_INCOMPRESSIBLE:
                mach_pen = max(mach_pen, _compressibility_penalty(mach_local))
                warnings.append(
                    f"Out of the valid envelope: the body rates raise the local onset speed to "
                    f"{float(local_speed_max):.1f} m/s (V_inf {speed:.1f} m/s), local Mach={mach_local:.2f} > "
                    f"{MACH_LIMIT_INCOMPRESSIBLE}. The methods are incompressible there and no local "
                    "compressibility correction is applied."
                )
                recommendations.append("Reduce the speed or the body rates, or use a compressible method.")
        if correction_applied and mach > 0.7:
            warnings.append(
                f"Mach={mach:.2f} > 0.7: linear theory loses validity near the critical Mach number."
            )
        if mismatch is not None:
            warnings.append(mismatch)
            recommendations.append("Give a Mach number that agrees with V_inf, or set V_inf from the Mach number.")
    return mach_pen, tuple(warnings), tuple(recommendations)


def uncertainty_bands(CL: float, CDi: float, CD_total: float | None, score: float) -> tuple[float, float, float]:
    """Return the heuristic uncertainty bands of a trust score (not calibrated).

    Parameters
    ----------
    CL, CDi : float
        Lift and induced-drag coefficients [-].
    CD_total : float or None
        Total drag coefficient [-], or None.
    score : float
        Trust score [-] from 0 to 1.

    Returns
    -------
    tuple of float
        Bands of CL, CDi and L/D [-].
    """
    return _rated_bands(CL, CDi, CD_total, score, False)


def _rated_bands(CL, CDi, CD_total, score, drag_limited, lift_effect=0.0):
    """Return the bands [-]. Use zero score for drag alone at the clearance limit.

    The lift band is not smaller than *lift_effect* [-], the estimate of the
    thickness effect of the thick-wing ground rule (:mod:`ventorum.core._thick_wing`).
    """
    fidelity_factor = 1.0 - score
    unc_cl = max(0.015, lift_effect, abs(CL) * (0.03 + 0.20 * fidelity_factor) + 0.01 * fidelity_factor)
    if drag_limited:
        fidelity_factor = 1.0
    unc_cdi = max(0.0004, CDi * (0.05 + 0.35 * fidelity_factor) + 0.0003 * fidelity_factor)
    cd_tot = CD_total if CD_total is not None and CD_total > 0 else (CDi if CDi > 1e-6 else 0.02)
    ld_ratio = CL / cd_tot if cd_tot > 0 else 0.0
    unc_ld = max(0.2, abs(ld_ratio) * (0.05 + 0.30 * fidelity_factor))
    return unc_cl, unc_cdi, unc_ld


def _batch_uncertainties(cases: Sequence[dict], results: Sequence[TrustScore], indices: list[int]) -> None:
    """Set the heuristic bands [-] of native float inputs with the scalar operation order."""
    if not indices:
        return
    cl = np.array([cases[k].get("CL", 0.0) for k in indices])
    cdi = np.array([cases[k].get("CDi", 0.0) for k in indices])
    cd_total = np.array([cases[k].get("CD_total") or 0.0 for k in indices])
    fidelity = 1.0 - np.array([results[k].score for k in indices])
    floor = np.array([max(0.015, results[k]._lift_effect) for k in indices])
    # Separate ufuncs keep the scalar order. np.where keeps the first
    # argument of max(floor, value) when value is NaN, as Python does.
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        unc_cl = np.abs(cl) * (0.03 + 0.20 * fidelity) + 0.01 * fidelity
        fidelity[[results[k]._drag_limited for k in indices]] = 1.0
        unc_cdi = cdi * (0.05 + 0.35 * fidelity) + 0.0003 * fidelity
        cd_tot = np.where(cd_total > 0.0, cd_total, np.where(cdi > 1e-6, cdi, 0.02))
        ld_ratio = cl / cd_tot
        unc_ld = np.abs(ld_ratio) * (0.05 + 0.30 * fidelity)
    bands = np.stack((np.where(unc_cl > floor, unc_cl, floor),
                      np.where(unc_cdi > 0.0004, unc_cdi, 0.0004),
                      np.where(unc_ld > 0.2, unc_ld, 0.2)), axis=1).tolist()
    for k, (u_cl, u_cdi, u_ld) in zip(indices, bands):
        results[k].uncertainty_CL = u_cl
        results[k].uncertainty_CDi = u_cdi
        results[k].uncertainty_LD = u_ld


def _evaluate_aerodynamic_trust_batch(cases: Sequence[dict]) -> list[TrustScore]:
    """Evaluate several cases with the exact per-case trust rules.

    Parameters
    ----------
    cases : sequence of dict
        One keyword-argument mapping of :func:`evaluate_aerodynamic_trust`
        per case. Angles are in rad, speeds in m/s and lengths in m.
        Coefficients and ratios are dimensionless.

    Returns
    -------
    list of TrustScore
        Independent trust objects in input order. Geometry and Mach
        outcomes are computed once per distinct set of inputs. The finite
        test and native float uncertainty bands use numpy across cases.
        Scalar rules keep their penalty, warning and recommendation order.
        Numpy float32 inputs keep the scalar uncertainty arithmetic.
    """
    if not cases:
        return []
    total_names = ("CL", "CY", "Cl", "Cm", "Cn", "Cn_stability", "CDi", "CDp", "CD_total")
    try:
        # None has no scalar check. Replace only absent values, so a
        # real NaN still selects the scalar diagnostic for its case.
        values = np.array([[0.0 if (v := case.get(name)) is None else v for name in total_names]
                           for case in cases], dtype=float)
        finite = np.isfinite(values).all(axis=1)
    except (TypeError, ValueError, OverflowError):
        finite = np.zeros(len(cases), dtype=bool)
    geometry_cache: dict = {}
    mach_cache: dict = {}
    # Local caches last only for this call. The existing typed error-model
    # cache still controls scalar arithmetic and remains available to callers.
    model_for = functools.lru_cache(maxsize=None, typed=True)(_error_model_outcome)
    results = []
    vector_indices = []
    for k, case in enumerate(cases):
        surfaces = case.get("surfaces")
        controls = case.get("controls")
        control_values = tuple(map(tuple, controls)) if controls else ()
        geometry_key = (id(surfaces), case.get("max_sweep_rad"), case.get("solver_type"),
                        case.get("taper"), control_values)
        if geometry_key not in geometry_cache:
            geometry_cache[geometry_key] = _trust_geometry(
                surfaces, case.get("max_sweep_rad"), case.get("solver_type"), case.get("taper"), controls)
        geometry = geometry_cache[geometry_key]
        solver, _, sweep_deg, taper, control_values, _ = geometry
        condition = case.get("condition")
        local_speed = case.get("local_speed_max")
        mach_key = ()
        if condition is not None:
            speed = condition.V_inf
            rho = getattr(condition, "rho", RHO_SL)
            mach = getattr(condition, "mach", None)
            mach_key = (type(speed), speed, type(rho), rho, type(mach), mach, type(local_speed), local_speed)
        if mach_key not in mach_cache:
            mach_cache[mach_key] = _compressibility_outcome(condition, local_speed)
        hc = case.get("h_over_c")
        mesh_stats = case.get("mesh_stats")
        body_only = (
            bool(mesh_stats and mesh_stats.get("body_only"))
            and case.get("solver_type") is not None
            and str(case.get("solver_type")).lower() in ("panel3d", "3dp")
        )
        model = None if body_only else model_for(
            solver, case["AR"], _model_sweep(solver, sweep_deg, case.get("notes")), taper, case.get("n_chord"),
            case.get("n_panels", 80) if case.get("n_span") is None else case["n_span"],
            None if hc is None or not _is_finite(hc) else float(hc), control_values,
        )
        # Keep numpy scalar promotion rules for non-native inputs.
        cl, cdi, cd_total = case.get("CL"), case.get("CDi"), case.get("CD_total")
        vector_bands = ((type(cl) is float or cl is None) and (type(cdi) is float or cdi is None)
                        and (type(cd_total) is float or cd_total is None))
        context = {"geometry": geometry, "mach": mach_cache[mach_key], "model": model,
                   "finite_totals": bool(finite[k]), "defer_uncertainty": vector_bands}
        results.append(_evaluate_aerodynamic_trust_case(**case, _batch_context=context))
        if vector_bands and type(results[-1].score) is float:
            vector_indices.append(k)
    _batch_uncertainties(cases, results, vector_indices)
    return results


def evaluate_aerodynamic_trust(
    AR: float,
    surfaces: Sequence[DiscretizedSurface | LiftingSurface] | None = None,
    condition: FlightCondition | None = None,
    spanwise_list: Sequence[SpanwiseResult] | None = None,
    CL: float = 0.0,
    CDi: float = 0.0,
    CD_total: float | None = None,
    converged: bool = True,
    n_panels: int = 80,
    max_sweep_rad: float | None = None,
    *,
    solver_type: str | None = None,
    h_over_c: float | None = None,
    n_chord: int | None = None,
    notes: Sequence[str] | None = None,
    max_chord_over_c: float = 1.0,
    spanwise_stats: dict | None = None,
    polar: dict | None = None,
    CY: float | None = None,
    CY_farfield: float | None = None,
    Cn_stability: float | None = None,
    Cn_trefftz: float | None = None,
    mesh_stats: dict | None = None,
    CD_nearfield: float | None = None,
    post_stall_branch: bool = False,
    te_clearance: float | None = None,
    mean_line_jump: float | None = None,
    taper: float | None = None,
    n_span: int | None = None,
    controls: Sequence[tuple[float, float]] | None = None,
    condition_number: float | None = None,
    float32_residuals: dict | None = None,
    CDp: float | None = None,
    Cl: float | None = None,
    Cm: float | None = None,
    Cn: float | None = None,
    kutta: str | None = None,
    kutta_residual: float | None = None,
    reverse_flow_strips: Sequence[int] | None = None,
    local_speed_max: float | None = None,
    section_feedback_margin: float | None = None,
) -> TrustScore:
    """Evaluate the validity of a solution.

    The rating of the lifting line, the vortex lattice and the 3D panel
    method comes from the calibrated error model (:func:`predicted_error`):
    the score is :func:`error_score` of the predicted error ``k * E``. The
    envelope rules that the model does not cover (stall, Mach number, side
    edges, polar range, non-finite results, non-convergence, saw-tooth,
    thickness and viscous effects at small h/c, panel validity of the 3D
    panel method, post-stall branches) are caps: their penalties give a
    second score ``1 - min(1, sum of the penalties)``, and the score is the
    smaller of the two. The cap rules are not calibrated.

    Parameters
    ----------
    AR : float
        Aspect ratio of the projected main wing, ``b^2 / S`` [-].
    surfaces : optional
        Used only to find the sweep when *max_sweep_rad* is not given.
    condition : FlightCondition, optional
        Speed (for the Mach number check).
    spanwise_list : optional
        Spanwise results (section lift and circulation checks).
    CL, CDi, CD_total : float
        Integrated coefficients.
    converged : bool
        Whether the solver met its tolerance.
    n_panels : int
        Spanwise panels per semi-span of the main surface.
    max_sweep_rad : float, optional
        Representative quarter-chord sweep [rad] (the sweep of the error
        model).
    solver_type : str, optional
        ``"vlm"``, ``"linear"``, ``"nonlinear"``, ``"fourier"`` or
        ``"panel3d"``. The viscous coupling passes ``"viscous_vlm"``,
        ``"viscous_llt"`` or ``"viscous_panel3d"`` for its stall messages.
        Each uses the error model of its base solver. If not given, the
        lifting-line rules are used.
    h_over_c : float, optional
        Smallest ground clearance divided by the largest physical chord [-].
    n_chord : int, optional
        Chordwise panels of the vortex lattice (None is 1 in the error
        model), or chordwise panels per surface of the 3D panel method.
    notes : list of str, optional
        Extra warnings from the solver.
    max_chord_over_c : float
        Largest chord divided by the chord used for h_over_c [-]. The
        solvers use the largest physical chord for both lengths.
    spanwise_stats : dict or None
        The statistics of the spanwise results from
        :func:`spanwise_stats_batch` (all arrays finite). A batch computes
        them for all its cases at once; the result is the same as from
        *spanwise_list*. On a lattice with control edges they also leave
        out the steps near the edges from the saw-tooth measure
        (:func:`lattice_spanwise_stats`); *spanwise_list* alone cannot do
        this.
    polar : dict or None
        The comparison of the section results with their tabulated polars
        (:func:`polar_stats`), or None if no strip has a tabulated polar.
        With it, a section angle outside a table gives the penalty
        ``polar_range``, and the stall rule also uses the lift and the angle
        of the stall of each polar (:func:`polar_limits`). When every strip
        has a polar with a stall, the fixed limits of linear sections (Cl
        1.55 and 16 deg) are not used.
    CY, CY_farfield : float or None
        Near-field side-force coefficient and the far-field value of the
        Trefftz plane, both in wind axes [-].
    Cn_stability, Cn_trefftz : float or None
        Near-field yawing-moment coefficient in stability axes and the
        yawing moment of the Trefftz-plane induced drag (stability axes)
        [-]. When the near field and the far field do not agree
        (:func:`near_far_lateral_warnings`), the result gets a warning. The
        comparison is a diagnostic: it does not change the score.
    mesh_stats : dict or None, optional
        3D panel method only: the mesh statistics of
        :func:`ventorum.panel3d.mesh.check_mesh` (see
        :func:`panel3d_mesh_checks`).
    CD_nearfield : float or None, optional
        3D panel method only: the near-field pressure drag coefficient [-],
        compared with the far-field *CDi* (see :func:`panel3d_mesh_checks`).
    post_stall_branch : bool, optional
        True if multiple post-stall equilibrium solution branches exist.
    te_clearance : float or None, optional
        Smallest trailing-edge height above the ground divided by the local
        chord [-]. None in free air or when not evaluated. At or below 0.15
        the solver warns about wake height. If this ratio or *h_over_c* is
        at most 0.10, the drag rating is UNRELIABLE. The CDi and L/D bands
        then use a score of zero. The overall score and CL band do not change.
    mean_line_jump : float or None, optional
        Largest change of the strip lift coefficient between neighbouring
        strips of a mean-line lattice [-] (see :func:`mean_line_strip_jump`).
        A jump above twice the warning limit gives an UNRELIABLE VLM
        rating even without a condition estimate.
        None when no surface lies on a cambered mean line.
    taper : float or None, optional
        Tip chord divided by the root chord of the main surface [-], for
        the error model of the lifting line. None takes it from the first
        of *surfaces* when that is a ``LiftingSurface``, else 1.
    n_span : int or None, optional
        Spanwise strip count per semi-span for the error model [-]: the
        smallest of the lifting surfaces (vortex lattice), or the spanwise
        panel count (3D panel method). None is *n_panels*.
    controls : sequence of (float, float) or None, optional
        Absolute deflection [rad] and hinge ``x/c`` [-] of each deflected
        chordwise control, for the error model of the vortex lattice
        (:func:`lattice_error_inputs`).
    local_speed_max : float or None, optional
        Largest local onset speed [m/s] on the lifting surfaces: the free
        stream and the body rates, without the induced velocity. With body
        rates it is above ``V_inf``, and the Mach number of the
        compressibility rule then uses it. None uses ``V_inf`` only.
    condition_number : float or None, optional
        Estimate of the 1-norm condition number of the system matrix [-]
        (``SolveInfo.condition_number``, given only with
        ``SolverSettings.report_condition``). Above
        :data:`CONDITION_NUMBER_WARNING` (1e10), or when it is not finite,
        the result gets a warning. The VLM rating becomes UNRELIABLE.
        The numeric score and factors do not change. The relative error of the
        circulation can be up to about ``kappa * 1.1e-16``, so about
        ``log10(kappa)`` of the 16 significant float64 digits can be lost
        (about 6 remain at 1e10). None gives no check.
    float32_residuals : dict or None, optional
        3D panel method on the GPU in float32 only: the float64 relative
        residual ``||b - A64 x|| / ||b||`` [-] of each unit solution, with
        the unit onset index as the key
        (``details["dispatch"]["float64_relative_residuals"]``). A value
        above :data:`FLOAT32_RESIDUAL_WARNING` (1e-4), or a value that is
        not finite, gives a warning (no penalty): the float32 solution is
        then the solution of a system that differs from the float64 system
        by more than that relative amount, so the loads can have a
        relative error of that order times the condition number. None or
        an empty dict gives no check.
    CDp : float or None, optional
        Total profile drag coefficient [-]. None when the result has no
        profile drag.
    Cl, Cm, Cn : float or None, optional
        Total rolling, pitching and yawing moment coefficients [-], for the
        check of non-finite results. None gives no check of that value.
    kutta : str or None, optional
        3D panel method only: the Kutta condition (``"morino"`` or
        ``"pressure"``). With ``"morino"`` the result gets the note of
        :func:`morino_kutta_note` (no penalty).
    kutta_residual : float or None, optional
        3D panel method only: the largest jump of Cp between the upper and
        the lower trailing-edge panels [-] (``PanelResult.kutta_residual``),
        given in the Morino note.
    reverse_flow_strips : sequence of int or None, optional
        Full-wake strip indices with reverse flow or stagnation in a
        pressure Kutta result. An empty sequence means outflow on both
        sides. None gives no pressure penalty.
    section_feedback_margin : float or None, optional
        Vortex lattice with fixed control points in ground effect only: the
        smallest ``|1 + mu|`` of the strip incidence feedback [-] (see
        :func:`ventorum.aero.section_slope.check_feedback`). Below
        ``WARN_MARGIN`` (0.5) of that module, the result gets the penalty
        ``section_slope_feedback`` (:data:`SECTION_FEEDBACK_PENALTY`, a
        cap rule that is not calibrated) and a warning that gives the
        amplification ``1 / margin``. None gives no check.

    Notes
    -----
    A result with a non-finite total coefficient (``CL``, ``CY``, ``Cl``,
    ``Cm``, ``Cn``, ``CDi``, ``CDp``, ``CD_total``, or the yawing moment
    in stability axes) or a non-finite value of a section result is
    UNRELIABLE: it gets the penalty ``non_finite_result`` (1.0) and the
    warning "non-finite result". A result with a negative drag is also
    UNRELIABLE: a total drag (``CD_total``, or ``CDi`` when ``CD_total``
    is None) or a total profile drag ``CDp`` below
    ``-NEGATIVE_DRAG_TOLERANCE``, or a negative section profile drag
    (``Cd_profile`` of *spanwise_list*, the polar drag in use), gets the
    penalty ``negative_drag`` (1.0) and a warning. These are second safety
    lines; the input checks must stop the known cases first (they refuse
    non-finite inputs and a negative section drag).
    """
    return _evaluate_aerodynamic_trust_case(
        AR=AR,
        surfaces=surfaces,
        condition=condition,
        spanwise_list=spanwise_list,
        CL=CL,
        CDi=CDi,
        CD_total=CD_total,
        converged=converged,
        n_panels=n_panels,
        max_sweep_rad=max_sweep_rad,
        solver_type=solver_type,
        h_over_c=h_over_c,
        n_chord=n_chord,
        notes=notes,
        max_chord_over_c=max_chord_over_c,
        spanwise_stats=spanwise_stats,
        polar=polar,
        CY=CY,
        CY_farfield=CY_farfield,
        Cn_stability=Cn_stability,
        Cn_trefftz=Cn_trefftz,
        mesh_stats=mesh_stats,
        CD_nearfield=CD_nearfield,
        post_stall_branch=post_stall_branch,
        te_clearance=te_clearance,
        mean_line_jump=mean_line_jump,
        taper=taper,
        n_span=n_span,
        controls=controls,
        condition_number=condition_number,
        float32_residuals=float32_residuals,
        CDp=CDp,
        Cl=Cl,
        Cm=Cm,
        Cn=Cn,
        kutta=kutta,
        kutta_residual=kutta_residual,
        reverse_flow_strips=reverse_flow_strips,
        local_speed_max=local_speed_max,
        section_feedback_margin=section_feedback_margin,
    )


def _evaluate_aerodynamic_trust_case(
    AR: float,
    surfaces: Sequence[DiscretizedSurface | LiftingSurface] | None = None,
    condition: FlightCondition | None = None,
    spanwise_list: Sequence[SpanwiseResult] | None = None,
    CL: float = 0.0,
    CDi: float = 0.0,
    CD_total: float | None = None,
    converged: bool = True,
    n_panels: int = 80,
    max_sweep_rad: float | None = None,
    *,
    solver_type: str | None = None,
    h_over_c: float | None = None,
    n_chord: int | None = None,
    notes: Sequence[str] | None = None,
    max_chord_over_c: float = 1.0,
    spanwise_stats: dict | None = None,
    polar: dict | None = None,
    CY: float | None = None,
    CY_farfield: float | None = None,
    Cn_stability: float | None = None,
    Cn_trefftz: float | None = None,
    mesh_stats: dict | None = None,
    CD_nearfield: float | None = None,
    post_stall_branch: bool = False,
    te_clearance: float | None = None,
    mean_line_jump: float | None = None,
    taper: float | None = None,
    n_span: int | None = None,
    controls: Sequence[tuple[float, float]] | None = None,
    condition_number: float | None = None,
    float32_residuals: dict | None = None,
    CDp: float | None = None,
    Cl: float | None = None,
    Cm: float | None = None,
    Cn: float | None = None,
    kutta: str | None = None,
    kutta_residual: float | None = None,
    reverse_flow_strips: Sequence[int] | None = None,
    local_speed_max: float | None = None,
    section_feedback_margin: float | None = None,
    strip_spike_strips: Sequence[int] | None = None,
    uses_height: Sequence[bool] | None = None,
    thick_wing: dict | None = None,
    short_table: bool = False,
    inflow_wake: dict | None = None,
    joint_slit: float = 0.0,
    near_field: tuple[float, float] | None = None,
    _batch_context: dict | None = None,
) -> TrustScore:
    """Evaluate one case with optional values from the batch preparation.

    The solvers give seven inputs that the public entry does not take. The
    viscous coupling gives *strip_spike_strips* (the strip indices of a strip
    spike) and *uses_height* (one flag [-] per strip: the section polar or the
    boundary layer is at the height of the strip). The second one selects only
    the text of the ground proximity warning. *thick_wing* is the result of
    :func:`ventorum.core._thick_wing.case` for a thick main wing near the
    ground (:mod:`ventorum.core._thick_wing` gives the rule). *short_table* is
    True for a viscous coupling whose polar table is too short: held tip strips
    need a correction of 90 deg or more, or the held strips make the lift wrong.
    *inflow_wake* is the result of :func:`_inflow_wake_load` for a lattice with a
    wake over one of its surfaces. *joint_slit*
    is the result of :func:`_joint_slit_error` [-]. *near_field* is the result of
    :func:`ventorum.aero.loads.near_field_shares` [-].
    """
    body_only = (
        bool(mesh_stats and mesh_stats.get("body_only"))
        and solver_type is not None
        and str(solver_type).lower() in ("panel3d", "3dp")
    )
    # Non-finite result guard: any total coefficient that is not a finite
    # number makes the result UNRELIABLE.
    bad_totals: list[str] = []
    totals = (CL, CY, Cl, Cm, Cn, Cn_stability, CDi, CDp, CD_total)
    if _batch_context is None or not _batch_context["finite_totals"]:
        for value in totals:
            # The usual case, a finite float, without the call of _is_finite.
            if value is not None and not (math.isfinite(value) if isinstance(value, float) else _is_finite(value)):
                # A value that is not finite: name each of them.
                for label, v in zip(("CL", "CY", "Cl", "Cm", "Cn", "Cn (stability axes)", "CDi", "CDp", "CD_total"),
                                    totals):
                    if v is not None and not _is_finite(v):
                        bad_totals.append(f"{label}={v}")
                break
    for sw in (spanwise_list or ()) if spanwise_stats is None else ():
        arrays = [
            ("gamma", sw.gamma), ("Cl", sw.Cl), ("Cd_i", sw.Cd_i),
            ("alpha_eff", sw.alpha_eff), ("alpha_i", sw.alpha_i),
            ("local_lift", sw.local_lift),
        ]
        if sw.Cd_profile is not None:
            arrays.append(("Cd_profile", sw.Cd_profile))
        if sw.Cm_section is not None:
            arrays.append(("Cm_section", sw.Cm_section))
        # One test for all arrays first (the usual case: all finite); the
        # array-by-array test below only finds the label of the first bad one.
        try:
            all_finite = bool(np.isfinite(np.concatenate(
                [np.asarray(arr, dtype=float).ravel() for _, arr in arrays])).all())
        except ValueError:
            all_finite = False
        if all_finite:
            continue
        for label, arr in arrays:
            values = np.asarray(arr, dtype=float)
            if values.size and not bool(np.all(np.isfinite(values))):
                bad_totals.append(f"{sw.surface_name}.{label}")
                break
    non_finite_result = bool(bad_totals)
    penalties: dict[str, float] = {}
    warnings: list[str] = []
    recommendations: list[str] = []
    if non_finite_result:
        penalties["non_finite_result"] = 1.0
        warnings.append(
            "Non-finite result (non-finite result coefficients: "
            + ", ".join(bad_totals)
            + "): the coefficients are not valid numbers; check the inputs."
        )

    # Negative drag guard: a negative total drag or profile drag is not physical.
    negative: list[str] = []
    cd_label, cd_value = ("CD_total", CD_total) if CD_total is not None else ("CDi", CDi)
    if cd_value is not None and _is_finite(cd_value) and float(cd_value) < -NEGATIVE_DRAG_TOLERANCE:
        negative.append(f"{cd_label}={float(cd_value):.6g}")
    if CDp is not None and _is_finite(CDp) and float(CDp) < -NEGATIVE_DRAG_TOLERANCE:
        negative.append(f"CDp={float(CDp):.6g}")
    for sw in spanwise_list or ():
        cdp_strips = getattr(sw, "Cd_profile", None)
        if cdp_strips is None:
            continue
        values = np.asarray(cdp_strips, dtype=float)
        if (values < 0.0).any():
            negative.append(f"{sw.surface_name}.Cd_profile (min {float(np.nanmin(values)):.6g})")
    negative_drag = bool(negative)
    if negative_drag:
        penalties["negative_drag"] = 1.0
        warnings.append(
            "Negative drag (" + ", ".join(negative) + "): a negative total or profile drag is not physical. "
            "Check the section drag inputs (Cd0, Cd_data) and the polars."
        )
    geometry = (_trust_geometry(surfaces, max_sweep_rad, solver_type, taper, controls)
                if _batch_context is None else _batch_context["geometry"])
    solver, is_llt, sweep_deg, taper, control_values, llt_sweep_deg = geometry

    # 1. Aspect ratio (a cap: an undefined geometry).
    ar_pen = 0.0
    if not (math.isfinite(float(AR)) and AR > 0):
        ar_pen = 1.0
        warnings.append("Aspect ratio is non-positive or undefined.")
    penalties["aspect_ratio"] = ar_pen

    # 3. Section lift and stall ---------------------------------------------------
    stall_pen = 0.0
    max_local_cl = 0.0
    max_alpha_eff_deg = 0.0
    if spanwise_stats is not None:
        max_local_cl = spanwise_stats["max_local_cl"]
        max_alpha_eff_deg = spanwise_stats["max_alpha_eff_deg"]
    elif spanwise_list:
        for sw in spanwise_list:
            if len(sw.Cl) > 0:
                max_local_cl = max(max_local_cl, float(np.abs(sw.Cl).max()))
            if len(sw.alpha_eff) > 0:
                # degrees(max |a|) equals max |degrees(a)|: the scaling is monotonic.
                max_alpha_eff_deg = max(max_alpha_eff_deg, float(np.degrees(np.abs(sw.alpha_eff).max())))
    # The total lift of a body alone is not the load of a wing section.
    if max_local_cl == 0.0 and abs(CL) > 0 and not body_only:
        max_local_cl = abs(CL) * 1.25
    linear_model = solver != "nonlinear"
    # Without a polar, a case below both limits gets no penalty and no text.
    if polar is not None or not (max_local_cl <= _STALL_FREE_CL and max_alpha_eff_deg <= _STALL_FREE_ALPHA_DEG):
        stall_pen, stall_warnings, stall_recommendations = _section_stall_outcome(
            max_local_cl, max_alpha_eff_deg, linear_model=linear_model, polar=polar,
            fourier=solver == "fourier", viscous=(solver_type or "").lower() in _VISCOUS_BASE,
        )
        warnings.extend(stall_warnings)
        recommendations.extend(stall_recommendations)
    penalties["stall_proximity"] = stall_pen

    # 3b. Section angles outside the polar tables --------------------------------------
    # Any held end value gives the full penalty: a small held fraction at a
    # free tip can change the circulation and the induced drag of the whole
    # wing. Only reads inside failed intervals (interpolated across a
    # dropped angle) scale with the larger fraction of span or absolute lift.
    range_pen = 0.0
    coverage = None if polar is None else polar.get("coverage")
    held = coverage is not None and (coverage["held_span"] > 0.0 or coverage["held_lift"] > 0.0)
    use = ("The Fourier solver extrapolates the fitted linear lift law. "
           "It uses drag and moment at the fitted zero-lift angle."
           if solver == "fourier" else "The end values of the table (Cl, Cd, Cm) are used there.")
    if polar is not None and polar["n_out_of_table"] > 0:
        range_pen = 0.30
        warnings.append(
            f"Outside the polar data: {polar['n_out_of_table']} of {polar['n_strips']} strips have an "
            f"effective angle up to {polar['max_excess_deg']:.1f} deg outside their polar table. {use}"
        )
        recommendations.append("Extend the section polars over the range of alpha_eff.")
    elif held:
        range_pen = 0.30
        warnings.append(
            f"Outside the polar data: strips on {coverage['held_span']:.3%} of span read a held end "
            f"value of their polar table. {use}"
        )
        recommendations.append("Extend the section polars over the range of alpha_eff.")
    elif coverage is not None:
        range_pen = 0.30 * min(1.0, max(coverage["gap_span"], coverage["gap_lift"]))
    penalties["polar_range"] = range_pen
    if short_table:
        # Together with the held end values above, this gives UNRELIABLE.
        penalties["short_polar_table"] = _SHORT_TABLE_PENALTY

    # 3b2. Two converged solutions at a closed sharp edge of a section polar -----------------
    # Any strip that reads a flagged interval lowers the rating one band (see the
    # composite score below). An UNRELIABLE-level read also adds the strength of a
    # gap read of the rule above: the fraction of span or of absolute lift that
    # reads a load which depends on the start route of its source. The polar
    # entry is set by the viscous coupling (see _StripPolars.two_solution_note).
    two = None if polar is None else polar.get("two_solution")
    if two is not None:
        two_pen = 0.30 * min(1.0, max(float(two.get("hard_span", 0.0)), float(two.get("hard_lift", 0.0))))
        if two_pen > 0.0:
            penalties["polar_two_solution"] = two_pen
        if two.get("note"):
            warnings.append(str(two["note"]))

    # A model point can be inside the table and outside the source data.
    # Fourier reads drag and moment at zero lift, not at the strip angle.
    if polar is not None and "completion_mask" in polar and solver != "fourier":
        span, lift, estimated = _completion_shares(polar["completion_mask"], spanwise_list, spanwise_stats)
        penalties["polar_completion"] = 0.30 * min(1.0, max(span, lift))
        warnings.append(
            f"Post-stall polar completion (a blend shaped by the Kirchhoff relation into the "
            f"Viterna-Corrigan branch) on {span:.3%} of span "
            f"and {lift:.3%} of absolute lift. These section values are model estimates."
            + (" The shares use estimated strip widths." if estimated else "")
        )

    # 3c. Vortex lift of low-aspect-ratio wings (vortex lattice) ---------------------
    side_pen = 0.0
    if (not is_llt and not body_only and condition is not None and 0.0 < AR < LOW_AR_SIDE_EDGE_AR
            and abs(np.degrees(condition.alpha)) > LOW_AR_SIDE_EDGE_ALPHA_DEG):
        side_pen = 0.25
        # Sweep changes the message only.
        source = "leading-edge vortex lift" if sweep_deg > 55.0 else "the vortex lift of the side edges"
        warnings.append(
            f"Low aspect ratio (AR={AR:.2f} < {LOW_AR_SIDE_EDGE_AR:g}) at alpha="
            f"{np.degrees(condition.alpha):.1f} deg: {source} is not modelled, "
            "so CL is under-predicted (Polhamus 1966; Lamar 1974)."
        )
    penalties["side_edge_vortex"] = side_pen

    # 3d. Open slit of a deflected control at a joint of two surfaces ---------------------
    if joint_slit:
        penalties["joint_slit"], slit_warnings, slit_advice = _joint_slit_outcome(joint_slit)
        warnings.extend(slit_warnings)
        recommendations.extend(slit_advice)

    # 3e. Near field off the circulation --------------------------------------------------
    if near_field is not None:
        penalty, near_warnings, near_advice = _near_field_outcome(near_field, AR, h_over_c)
        if penalty:
            penalties["near_field"] = penalty
            warnings.extend(near_warnings)
            recommendations.extend(near_advice)

    # 4. Compressibility (outside the valid envelope) ---------------------------------
    # A stated Mach number that does not agree with V_inf/a gets the penalty of
    # the larger of the two Mach numbers (a cap rule). The correction itself
    # uses the stated Mach number.
    mach_pen, mach_warnings, mach_recommendations = (
        _compressibility_outcome(condition, local_speed_max) if _batch_context is None
        else _batch_context["mach"]
    )
    warnings.extend(mach_warnings)
    recommendations.extend(mach_recommendations)
    penalties["compressibility"] = mach_pen

    # 5. Ground proximity (stated in h/c): thickness and viscous effects (a cap) ----------
    # The discretization error of the gap is in the error model of the vortex lattice.
    # A 3D panel result of a body alone in ground effect is at most MODERATE: the measured
    # ground suction force of the default body mesh is low (owner rule). A wing with
    # bodies in ground effect gets the ground note without the cap.
    ground_pen = 0.0
    body_in_ground = (
        h_over_c is not None and solver in ("panel3d", "3dp")
        and bool(mesh_stats and mesh_stats.get("body_meshes"))
    )
    thick = None if thick_wing is None else _thick_wing.outcome(solver_type, h_over_c, thick_wing)
    if h_over_c is not None:
        hc = float(h_over_c)
        size_label = "h_min/D" if body_only else "h_min/c_max"
        if hc < 0.1:
            ground_pen = 0.45
            proximity = f"Extreme ground proximity ({size_label}={hc:.3f} < 0.1)."
        elif hc < 0.3:
            ground_pen = 0.20
            proximity = f"Strong ground effect ({size_label}={hc:.3f} < 0.3)."
        if ground_pen:
            limit = (_panel_ground_limit(uses_height, hc < 0.1, thick is not None) if solver in ("panel3d", "3dp")
                     else _thin_wing_ground_limit(uses_height, thick is not None))
            warnings.append(f"{proximity} {limit}")
        if (not body_only and hc < 0.3 and solver in ("vlm", "panel3d", "3dp") and 0.0 < AR <= _GROUND_PITCH_MAX_AR
                and condition is not None and np.degrees(condition.alpha) > LOW_AR_SIDE_EDGE_ALPHA_DEG):
            warnings.append(
                "At high incidence near the ground, the predicted change in Cm with height can have "
                "the wrong sign. Check measured pitch trends before you use this result for stability "
                "analysis (Fink and Lastinger, 1961)."
            )
        if (not body_only and not is_llt and n_chord is not None and n_chord > 0
                and (max_chord_over_c / n_chord) > hc):
            warnings.append(
                f"Chordwise panels ({n_chord} on the largest chord) are longer "
                f"than the ground gap (h_min/c_max={hc:.3f})."
            )
            recommendations.append("Increase n_chord so that c/n_chord < h_min.")
    if body_in_ground and body_only:
        ground_pen = max(ground_pen, _PANEL3D_PENALTY_BODY_GROUND)
        warnings.append(_PANEL3D_BODY_GROUND_NOTE + _PANEL3D_BODY_GROUND_CAP_NOTE)
    elif body_in_ground:
        warnings.append(_PANEL3D_BODY_GROUND_NOTE)
    penalties["ground_proximity"] = ground_pen
    if thick is not None:
        # The larger of the two ground penalties counts. This factor is its rest above the first one.
        penalties["thick_wing_ground"] = max(0.0, thick[0] - ground_pen)
        warnings.append(thick[1])

    # 5b. Trailing-edge ground clearance (Trefftz CDi far-wake height dependence)
    limits = []
    if not body_only and te_clearance is not None and _is_finite(te_clearance) and float(te_clearance) <= _CDI_TE_CLEARANCE:
        warnings.append(
            f"Small trailing-edge clearance (h_te/c={float(te_clearance):.3f} <= {_CDI_TE_CLEARANCE:g}): "
            "Trefftz CDi (and drag-derived outputs) depends on the height of the far wake."
        )
        if float(te_clearance) <= _DRAG_CLEARANCE_LIMIT:
            limits.append(f"local trailing-edge gap h_te/c={float(te_clearance):.3f}")
    if not body_only and h_over_c is not None and _is_finite(h_over_c) and hc <= _DRAG_CLEARANCE_LIMIT:
        limits.append(f"minimum ground clearance h_min/c_max={hc:.3f}")
    if limits:
        warnings.append(
            f"Drag rating UNRELIABLE ({', '.join(limits)}). At or below {_DRAG_CLEARANCE_LIMIT:.2f}, "
            "the prescribed wake height can make CDi, total drag, L/D and other drag estimates unreliable. "
            "This rule does not affect the lift or moment ratings."
        )

    # 5c. Mean-line lattice conditioning (oscillating strip loads on the mean surface)
    strip_jump = (mean_line_jump is not None and _is_finite(mean_line_jump)
                  and float(mean_line_jump) > _MEAN_LINE_STRIP_JUMP)
    if strip_jump:
        warnings.append(
            f"Cambered mean-line lattice: the strip lift changes by up to {float(mean_line_jump):.3g} between "
            "neighbouring strips. The solve on the curved mean surface can be ill-conditioned, so the loads "
            "(also the totals) can be wrong. Use fewer, wider spanwise panels or a larger n_chord, and compare."
        )

    # 6. Numerical health -------------------------------------------------------------------
    num_pen = 0.0
    # Apply the convergence penalty once. A small equation residual
    # cannot establish convergence with the number of strips. The lattice
    # solvers give the segment sweep as a note; a direct call gives the
    # surfaces or the sweep.
    # A direct trust call without a method record cannot establish that
    # the swept surface used the corrected section equations.
    corrected = bool(notes and _WEISSINGER_NOTE in notes)
    outside = bool(notes and _WEISSINGER_LIMIT in notes)
    mesh_limit = is_llt and solver != "fourier" and (
        outside or bool(notes and LLT_MESH_SWEEP_NOTE in notes)
        or (not corrected and llt_sweep_deg > LLT_MESH_SWEEP_DEG + _SWEEP_ROUND_OFF_DEG))
    if mesh_limit or not converged:
        num_pen += NONCONVERGENCE_PENALTY
    if mesh_limit and not outside and LLT_MESH_SWEEP_NOTE not in warnings:
        warnings.append(LLT_MESH_SWEEP_NOTE)
    if not converged:
        warnings.append(NONCONVERGENCE_WARNING)
        recommendations.append(NONCONVERGENCE_RECOMMENDATION)
    if n_panels < 8 and not body_only:
        # A warning only: the error model has the spanwise count.
        warnings.append(f"Coarse spanwise mesh (n_panels={n_panels} < 8).")
    if spanwise_list or spanwise_stats is not None:
        # Saw-tooth check: a long run of consecutive sign changes of the strip-to-strip step of
        # the circulation (strips that alternate up and down). The physical extrema of a smooth
        # load are isolated and do not count. The steps near a side edge of a control are left
        # out in spanwise_stats (lattice_spanwise_stats, spanwise_stats_batch, GPU kernel). The
        # steps of all surfaces are measured against the largest |Gamma| of the case, so that a
        # surface without load (round-off circulation) does not trigger the rule.
        if spanwise_stats is not None:
            n_run = spanwise_stats["sign_change_run"]
        else:
            gammas = [np.asarray(sw.gamma, dtype=float) for sw in spanwise_list]
            sizes = [g.size for g in gammas if g.size]
            case_scale = float(np.abs(np.concatenate(gammas)).max()) if sizes else None
            n_run = max((_sign_change_run(g, case_scale=case_scale) for g in gammas), default=0)
        if n_run >= _SAW_TOOTH_RUN:
            num_pen += _SAW_TOOTH_PENALTY
            warnings.append(
                f"Spanwise circulation oscillates ({n_run} consecutive sign changes of the strip-to-strip "
                "step): probable numerical problem."
            )
    spike_strips = () if strip_spike_strips is None else tuple(int(s) for s in strip_spike_strips)
    if spike_strips:
        num_pen += _STRIP_SPIKE_PENALTY
        warnings.append(_strip_spike_note(spike_strips))
    penalties["numerical"] = num_pen

    # 6b. Condition number of the system matrix ----------------------------------------------
    unreliable_vlm = False
    if condition_number is not None:
        kappa = float(condition_number)
        unreliable_vlm = solver == "vlm" and (not math.isfinite(kappa) or kappa > CONDITION_NUMBER_WARNING)
        if not math.isfinite(kappa):
            warnings.append(
                "Singular system matrix: the condition number estimate of the circulation solve is not "
                "finite, so the circulation and the loads are not reliable."
            )
        elif kappa > CONDITION_NUMBER_WARNING:
            lost = math.log10(kappa)
            warnings.append(
                f"Ill-conditioned system matrix: the condition number estimate (1-norm) is {kappa:.2e}, "
                f"above {CONDITION_NUMBER_WARNING:.0e}. The relative error of the circulation can be up to "
                f"about kappa * 1.1e-16 = {kappa * 1.1e-16:.1e}: about {lost:.0f} of the 16 significant "
                f"float64 digits can be lost (about {max(0.0, 16.0 - lost):.0f} remain). Check the geometry "
                "for coincident or nearly coincident panels and control points."
            )
        if unreliable_vlm:
            warnings[-1] += " The VLM rating is UNRELIABLE even if the solve residual is small."
    if solver == "vlm" and strip_jump and float(mean_line_jump) > _UNRELIABLE_STRIP_JUMP:
        unreliable_vlm = True
        warnings.append(
            f"The strip lift jump exceeds {_UNRELIABLE_STRIP_JUMP:g}. The VLM rating is "
            "UNRELIABLE regardless of the condition number. Check the loads on a second mesh."
        )

    # 6b2. A free-stream wake over the surface that sheds it ---------------------------------
    if inflow_wake is not None and inflow_wake["rating"] == "UNRELIABLE":
        penalties["inflow_wake"] = _INFLOW_WAKE_PENALTY
        warnings.append(
            f"Wake over the surface: the stream enters {inflow_wake['surface']!r} through the trailing edge of "
            f"{inflow_wake['strips']} strips ({100 * inflow_wake['span']:.3g} % of the span), and their free-stream "
            f"wake lies over the surface. The largest circulation of these strips is {inflow_wake['ratio']:.2f} of the "
            f"largest one of the other strips (limit {inflow_wake['limit']:.2f}), and their wake has "
            f"{inflow_wake['lift']:.2f} of the lift of the other strips (limit {_INFLOW_LIFT_LIMIT:.2f}). The flow "
            "equations do not determine the circulation of such strips. All loads can be wrong by any amount, and "
            "the rating is UNRELIABLE."
        )
        recommendations.append(
            "In free air, compare with wake_alignment='body'. This wake does not lie over the surface, but it gives "
            "an unswept wing too much rolling moment in sideslip. The 3D panel method sheds the same wake in free air, "
            "so it is not a second check there. Near the ground, compare with the 3D panel method."
        )

    # 6c. Float64 residual of the float32 GPU solve (a warning only, no penalty) ----------------
    warnings.extend(float32_residual_warnings(float32_residuals))

    # 6d. Morino Kutta condition of the 3D panel method (a note only, no penalty) ---------------
    if solver in ("panel3d", "3dp") and not body_only and kutta is not None and str(kutta).lower() == "morino":
        warnings.append(morino_kutta_note(kutta_residual))

    # 7. Near-field and far-field lateral values (a warning only, no penalty) -------------------
    beta = getattr(condition, "beta", None)
    # The usual case, both differences within their floors, gives no warning.
    if not body_only and not (_within_floor(CY, CY_farfield, NEAR_FAR_FLOOR_CY)
                              and _within_floor(Cn_stability, Cn_trefftz, NEAR_FAR_FLOOR_CN)):
        warnings.extend(near_far_lateral_warnings(
            CY, CY_farfield, Cn_stability, Cn_trefftz, beta=beta,
        ))

    # 8. 3D panel method: mesh adequacy and discretization-error indicators -------------------
    if solver in ("panel3d", "3dp"):
        if body_only:
            from ventorum.aero.system import has_rates

            # The pressure force of a turning body is physical: the check gets no force.
            turning = condition is not None and has_rates(condition)
            p3_pen, p3_warn, p3_rec = panel3d_mesh_checks(
                mesh_stats, CDi, CDi if turning else CD_nearfield, None, error_model=True,
            )
        else:
            p3_pen, p3_warn, p3_rec = panel3d_mesh_checks(mesh_stats, CDi, CD_nearfield, n_chord, error_model=True)
        penalties.update(p3_pen)
        warnings.extend(p3_warn)
        recommendations.extend(r for r in p3_rec if r not in recommendations)

    # 8b. Viscous coupling post-stall non-unique branches --------------------------------------
    branch_pen = 0.0
    if post_stall_branch:
        branch_pen = POST_STALL_BRANCH_PENALTY
        warnings.append(
            "Non-unique post-stall solution branches: section slope dCl/dalpha is at or below "
            "zero and multiple solutions exist."
        )
        recommendations.append("Treat post-stall aerodynamic forces with caution; compare both solution branches.")
    penalties["post_stall_branch"] = branch_pen

    # 8c. Fixed control points near the ground pole of the section feedback -------------------
    if section_feedback_margin is not None:
        from ventorum.aero.section_slope import WARN_MARGIN, feedback_warning

        if float(section_feedback_margin) < WARN_MARGIN:
            penalties["section_slope_feedback"] = SECTION_FEEDBACK_PENALTY
            warnings.append(feedback_warning(float(section_feedback_margin)))

    # The sideslip limit also applies when both lateral loads are below the comparison floors.
    # A body alone has no wing sideslip rule: the body incidence rule below rates the angle
    # between its axis and the free stream, with alpha, beta and the body attitude, so an
    # axisymmetric body gets the same rating in sideslip as at the same angle of attack.
    if beta is not None and beta != 0.0 and _is_finite(beta) and solver != "fourier" and not body_only:
        ground = h_over_c is not None or getattr(condition, "h", None) is not None
        penalties["sideslip"], message = _sideslip_outcome(float(beta), solver, ground)
        warnings.append(message)

    # 9. Calibrated error model -------------------------------------------------------------
    cap_penalty = min(1.0, sum(penalties.values()))
    cap_score = max(0.0, 1.0 - cap_penalty)
    model = None if body_only else (_error_model_outcome(
        solver, AR, _model_sweep(solver, sweep_deg, notes), taper, n_chord,
        n_panels if n_span is None else n_span,
        None if h_over_c is None or not _is_finite(h_over_c) else float(h_over_c),
        control_values,
    ) if _batch_context is None else _batch_context["model"])
    model_score = 1.0
    if model is not None:
        model_score, m_warn, m_rec = model
        penalties["error_model"] = 1.0 - model_score
        if m_warn:
            warnings.extend(m_warn)
        if m_rec:
            recommendations.extend(r for r in m_rec if r not in recommendations)

    if notes:
        for msg in notes:
            if msg.startswith(_WAKE_CORE_PREFIX) and not unreliable_vlm:
                continue
            if msg not in warnings:
                warnings.append(msg)

    # Composite score: the error-model score with the envelope rules as caps ------------------
    score = min(model_score, cap_score)
    if two is not None and (int(two.get("flagged_reads", two.get("soft_reads", 0))) > 0
                            or float(two.get("hard_span", 0.0)) > 0.0
                            or float(two.get("hard_lift", 0.0)) > 0.0):
        # Any strip that reads a flagged interval lowers the rating one band. The
        # step keeps the order of the scores, so the penalty of an UNRELIABLE-level
        # flag never gives a higher score than a lower-level flag on the same strips.
        score = _lower_rating_one_step(score, penalties, "two_solution_rating")
    if solver in ("panel3d", "3dp") and reverse_flow_strips is not None and len(reverse_flow_strips):
        score = _pressure_kutta_note_score(score, penalties)
    # Body incidence (owner rule; no viscous cross-flow force, Allen and Perkins 1951).
    incidences = _body_incidences(mesh_stats, condition) if solver in ("panel3d", "3dp") else []
    inclined = []
    if incidences:
        # An incidence within the round-off allowance below a limit counts as at the limit.
        warn_deg, lower_deg, low_deg = (limit - _PANEL3D_BODY_INCIDENCE_TOL_DEG for limit in _PANEL3D_BODY_INCIDENCE_DEG)
        inclined = [(name, angle) for name, angle in incidences if angle >= warn_deg]
    if inclined:
        parts = ", ".join(f"body {name!r} is at {angle:.1f} deg" for name, angle in inclined)
        warnings.append(_PANEL3D_BODY_INCIDENCE_WARNING.format(parts=parts))
        largest = max(angle for _, angle in inclined)
        start = score
        if largest >= lower_deg:
            score = _lower_band_keep_order(score)
        if largest >= low_deg:
            score = min(score, RATING_SCORE_LOW)
        if score < start:
            penalties["body_incidence"] = start - score
    rating = _rating_from_score(score)
    if non_finite_result or negative_drag:
        rating = "UNRELIABLE"  # the penalty 1.0 gives score 0; kept explicit
    if unreliable_vlm:
        rating = "UNRELIABLE"
    if solver == "vlm" and rating == "HIGH" and notes and any(
        note in notes for note in (_WAKE_FOLD_NOTE, _CAMBER_JOINT_NOTE, _CAMBER_MISMATCH_NOTE)
    ):
        # These model limits leave the score and factors unchanged.
        rating = "MODERATE"
    if rating in ("HIGH", "MODERATE") and notes and _INFLOW_EDGE_NOTE in notes:
        rating = "LOW"

    # Heuristic bands (not calibrated against data).
    lift_effect = 0.0 if thick is None else thick[2]
    unc_cl = unc_cdi = unc_ld = 0.0
    if _batch_context is None or not _batch_context["defer_uncertainty"] or type(score) is not float:
        unc_cl, unc_cdi, unc_ld = _rated_bands(CL, CDi, CD_total, score, bool(limits), lift_effect)

    return TrustScore(
        score=score,
        rating=rating,
        _drag_limited=bool(limits),
        _lift_effect=lift_effect,
        uncertainty_CL=unc_cl,
        uncertainty_CDi=unc_cdi,
        uncertainty_LD=unc_ld,
        factors=penalties,
        warnings=warnings,
        recommendations=recommendations,
    )
