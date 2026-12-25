# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""
Strict input schemas and parsers for the agent tools.

Rules:

* Every key with a unit has the unit in its name (``span_m``, ``alpha_deg``).
* Unknown keys are refused. The error message gives the allowed keys.
* Only the schema keys are accepted. There are no aliases: ``span`` or
  ``chord`` (no unit) are refused with a hint to ``span_m`` or ``chord_m``.
  Keys without a clear unit or meaning (``alpha``, ``aoa``, ``washout``,
  ``aspect_ratio``) are also refused with a hint.
* The mesh has at most :data:`MAX_TOTAL_PANELS` vortex-lattice panels
  (spanwise strips of all surfaces x chordwise panels). A larger mesh with
  counts of the caller is refused, and an automatic ``n_chord`` is reduced
  to stay at the limit. When the spanwise count is automatic, the tools
  reduce the spanwise strips first and keep the chordwise count
  (``_fit_span`` in :mod:`ventorum.agent.tools`).
* Numbers must be JSON numbers (int or float). Strings such as ``"60 m/s"``
  are refused. Booleans must be JSON booleans.

The JSON schemas that :func:`get_tool_schemas` exports come from the same
key tables that the parsers use.
"""

from __future__ import annotations

import contextlib
import contextvars
import copy
import math
import re
from typing import Any, Literal

import numpy as np

from ventorum.core.datatypes import (
    Aircraft,
    ControlSurface,
    FlightCondition,
    LinearAirfoil,
    LiftingSurface,
    NodeDisplacements,
    SolverSettings,
    TabulatedAirfoil,
    WingSection,
)
from ventorum.core.constants import MACH_LIMIT_INCOMPRESSIBLE, MACH_LIMIT_REFUSED, RHO_SL
# The tool input does not agree with the schema: the package input error,
# re-exported here so that the agent name stays valid.
from ventorum.core.errors import InputError  # noqa: F401
from ventorum.utils.validation import MIN_AREA_M2, MIN_CHORD_M, MIN_SPAN_M, MIN_SPEED_M_S, validate_airfoil


# Largest mesh that a tool solves: spanwise strips of all surfaces (both halves) x chordwise panels.
# A dense vortex-lattice solve of this size takes up to some tens of seconds and a few hundred MB.
MAX_TOTAL_PANELS = 4000

# Largest half-mesh panel count that the 3D panel tool solves [-].
MAX_PANEL_PANELS = 15000

# Largest total work of one tool call, in work units. One unit is one
# evaluation of an influence kernel for one target and one source
# element, so one solve of a lattice with N panels costs N^2 units. The
# unsteady tools also count their wake kernel evaluations and LU
# factorisations. The work of a call is the sum
# over all solves that the call will run (sweep points, heights, mesh
# levels, batch cases, derivative steps). This is about 12 solves of
# 4000 panels. A call above this budget is refused before any solve.
MAX_CALL_WORK = 2.0e8

# Largest total work of one 3D panel tool call, in operations. The dense
# factorization costs N^3 / 3 operations for N solved panels per configuration (the half
# mesh when the solver folds the symmetry, else the full mesh).
MAX_PANEL_CALL_WORK = 2.0e12

# Smallest step of a polar sweep [deg].
MIN_ALPHA_STEP_DEG = 0.01

# Smallest angle [deg] between the dihedral of a symmetric surface and +-90
# deg. At +-90 deg both halves of a symmetric surface lie on the plane y = 0,
# one on the other, and the lattice has no valid solution.
MIN_SYMMETRIC_DIHEDRAL_MARGIN_DEG = 1.0

_MESH_LIMIT_TXT = (f"The total mesh (spanwise strips of all surfaces, both halves, x chordwise panels) "
                   f"must be at most {MAX_TOTAL_PANELS} panels; a larger mesh is refused. Without "
                   "n_panels (in settings or on a surface) the tools reduce the spanwise count first "
                   "when the mesh or the work budget needs it, and settings_used.mesh_note says so.")


# ═══════════════════════════════════════════════════════════════════════════════
# Key tables (one source for the parsers and the exported JSON schemas)
# ═══════════════════════════════════════════════════════════════════════════════

def _num(desc: str, **extra: Any) -> dict[str, Any]:
    return {"type": "number", "description": desc, **extra}


def _int(desc: str, **extra: Any) -> dict[str, Any]:
    return {"type": "integer", "description": desc, **extra}


def _vec3(desc: str) -> dict[str, Any]:
    return {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3, "description": desc}


AIRFOIL_PROPS: dict[str, dict[str, Any]] = {
    "a0_per_rad": _num("Section lift-curve slope [1/rad]. Default 2*pi.", exclusiveMinimum=0, maximum=15),
    "alpha_L0_deg": _num("Section zero-lift angle [deg]. Negative for positive camber. Default 0.",
                         minimum=-20, maximum=20),
    "cd0": _num("Section profile drag coefficient (constant). Default 0 (no profile drag).",
                minimum=0, maximum=1),
    "cm0": _num("Section pitching moment coefficient about the quarter chord. Default 0.",
                minimum=-1, maximum=1),
}

# Limits of the 2D airfoil tools. One source for the schemas, the tools
# and the agent guide.
#: Largest panel count of one airfoil solve [-].
MAX_AIRFOIL_PANELS = 1000
#: Largest number of 2D solves (angles x flaps x heights) of one polar call.
MAX_AIRFOIL_SOLVES = 61
#: Dense LU work units for 61 angles at 160 panels with the default
#: iteration limits and continuation across the full angle range.
MAX_AIRFOIL_CALL_WORK = 5.0e12
#: Iterations per Newton solve for Ventorum-2D or per angle for XFOIL [-].
MAX_AIRFOIL_ITER = 200
#: Smallest and largest height above the ground in chords [-].
MIN_AIRFOIL_H_C = 0.05
MAX_AIRFOIL_H_C = 500.0
#: Largest number of points of an input coordinate text [-].
MAX_AIRFOIL_INPUT_POINTS = 2000
#: Largest length of the section text [characters].
MAX_AIRFOIL_TEXT_CHARS = 200_000
#: Run-time limit of each XFOIL start of the polar tool [s]. Fixed by the server.
AIRFOIL_XFOIL_TIMEOUT_S = 120.0
#: Smallest and largest reference chord of the polar tool, in chords of the section [-].
MIN_AIRFOIL_CHORD_REF = 0.1
MAX_AIRFOIL_CHORD_REF = 10.0
#: Largest absolute coordinate of the moment reference point of the polar tool, in chords [-].
MAX_AIRFOIL_MOMENT_REF = 10.0

_SECTION_PROP = {
    "type": "string",
    "maxLength": MAX_AIRFOIL_TEXT_CHARS,
    "description": "NACA designation (for example 'NACA 2412') or coordinate text in Selig or "
                   f"Lednicer format (at most {MAX_AIRFOIL_INPUT_POINTS} points).",
}

#: Keys of the plain-flap object of the airfoil tools.
AIRFOIL_FLAP_PROPS: dict[str, dict[str, Any]] = {
    "x_hinge": _num("Hinge position, fraction of the chord [-].", minimum=0.05, maximum=0.98),
    "y_hinge": _num("Hinge height, fraction of the local thickness [-]: 0 lower surface, "
                    "1 upper surface. Default 0.5.", minimum=0.0, maximum=1.0),
    "deflection_deg": _num("Flap deflection [deg], positive trailing edge down.",
                           minimum=-60.0, maximum=60.0),
}

_FLAP_PROP = {
    "type": "object",
    "description": "Optional plain flap: x_hinge [-], y_hinge [-] (fraction of the local thickness) "
                   "and deflection_deg [deg].",
    "properties": AIRFOIL_FLAP_PROPS,
    "required": ["x_hinge", "deflection_deg"],
    "additionalProperties": False,
}

AIRFOIL_GEOMETRY_PROPS: dict[str, dict[str, Any]] = {
    "section": _SECTION_PROP,
    "n_panels": _int("Optional panel count for repaneling [-].", minimum=10, maximum=MAX_AIRFOIL_PANELS),
    "flap": _FLAP_PROP,
}

AIRFOIL_POLAR_PROPS: dict[str, dict[str, Any]] = {
    "section": _SECTION_PROP,
    "Re": _num("Reynolds number [-].", minimum=1.0, maximum=1.0e9),
    "alphas_deg": {
        "type": "array",
        "items": {"type": "number", "minimum": -30.0, "maximum": 30.0},
        "minItems": 1,
        "maxItems": MAX_AIRFOIL_SOLVES,
        "description": "List of angles of attack [deg]. Give this list or the three range keys.",
    },
    "alpha_start_deg": _num("First angle of attack [deg].", minimum=-30.0, maximum=30.0),
    "alpha_end_deg": _num("Last angle of attack [deg].", minimum=-30.0, maximum=30.0),
    "alpha_step_deg": _num(f"Step [deg], at least {MIN_ALPHA_STEP_DEG}.", minimum=MIN_ALPHA_STEP_DEG, maximum=30.0),
    "flap": _FLAP_PROP,
    "h_c": _num("Height of the quarter chord above the ground, in chords [-]. Omit for free air. "
                "Only source 'ventorum2d'.", minimum=MIN_AIRFOIL_H_C, maximum=MAX_AIRFOIL_H_C),
    "base_drag": {
        "type": "boolean",
        "default": False,
        "description": "Add the base pressure loss of a blunt trailing edge to Cd and transfer the "
                       "force to the moment reference point. Only source 'ventorum2d'.",
    },
    "check_two_solutions": {
        "type": "boolean",
        "default": True,
        "description": "Check each converged angle of a closed sharp trailing edge for a second "
                       "converged solution (default true). When it finds one, the values are those of "
                       "the solution with the higher lift (magnitude of Cl, provisional) and 'warnings' "
                       "names both. With hysteresis they stay those of the first pass. The check solves "
                       "at tolerance 1e-6 instead of 1e-4. False saves that work; the result then "
                       "says that it was not checked. Only source 'ventorum2d'.",
    },
    "hysteresis": {
        "type": "boolean",
        "default": False,
        "description": "Run the descending hysteresis pass from the highest angle downward and report "
                       "the down branch in each result. The returned loads stay those of the first "
                       "pass. Only source 'ventorum2d'.",
    },
    "source": {
        "type": "string",
        "enum": ["ventorum2d", "xfoil"],
        "default": "ventorum2d",
        "description": "Polar solver: 'ventorum2d' (default) or 'xfoil' (the XFOIL of the server).",
    },
    "n_panels": _int("Panel count [-]. Default 160.", minimum=10, maximum=MAX_AIRFOIL_PANELS),
    "ncrit": _num("Critical amplification exponent of free transition [-]. Default 9.", minimum=1.0, maximum=20.0),
    "xtr_top": _num("Upper trip x/c [-] as a fraction of the section chord, independent of chord_ref. Default 1 (free).",
                    minimum=0.0, maximum=1.0),
    "xtr_bottom": _num("Lower trip x/c [-] as a fraction of the section chord, independent of chord_ref. Default 1 (free).",
                       minimum=0.0, maximum=1.0),
    "max_iter": _int("Iterations per Newton solve [-] for ventorum2d (default 50). One angle can require several "
                     "solves. For xfoil, viscous iterations per angle (default 100).",
                     minimum=1, maximum=MAX_AIRFOIL_ITER),
    "chord_ref": _num("Reference chord of the coefficients and of the Reynolds number, in chords of the "
                      "section [-]. Default: the chord of the section (with a flap, the chord before the "
                      "deflection). The wake stays one section chord long. Input and output transition positions "
                      "use the section chord. Only source 'ventorum2d'.",
                      minimum=MIN_AIRFOIL_CHORD_REF, maximum=MAX_AIRFOIL_CHORD_REF),
    "moment_ref": {
        "type": "array",
        "items": {"type": "number", "minimum": -MAX_AIRFOIL_MOMENT_REF, "maximum": MAX_AIRFOIL_MOMENT_REF},
        "minItems": 2,
        "maxItems": 2,
        "description": "Moment reference point [x, y] in chords [-], in the frame of the normalized section "
                       "(leading edge at the origin, trailing-edge midpoint at (1, 0)). Default: the "
                       "quarter-chord point on the chord line (with a flap, of the section before the "
                       "deflection). Only source 'ventorum2d'.",
    },
}


_SHAPE_DESCRIPTION = (
    "Give a NACA designation (for example '2412'), coordinate text in Selig or Lednicer format "
    f"(up to {MAX_AIRFOIL_INPUT_POINTS} points), or a file path with an extension (for example 'wing.dat'). "
)

SECTION_PROPS: dict[str, dict[str, Any]] = {
    "y_frac": _num("Span station as a fraction of the semi-span: 0 = root, 1 = tip.", minimum=0, maximum=1),
    "chord_m": _num("Local chord [m].", exclusiveMinimum=0),
    "twist_deg": _num("Local geometric twist [deg]. Positive = leading edge up. Default 0.",
                      minimum=-30, maximum=30),
    "x_le_m": _num("Leading-edge x offset from the root leading edge [m], x aft. "
                   "Default: from sweep_le_deg."),
    "z_le_m": _num("Leading-edge z offset from the root leading edge [m], z up. "
                   "Default: from dihedral_deg. If set, the semi-span is the projected (y) span."),
    "airfoil": {"type": "object", "properties": AIRFOIL_PROPS, "additionalProperties": False,
                "description": "Linear airfoil model of this section. Default: the surface airfoil."},
    "shape": {**_SECTION_PROP, "description": _SHAPE_DESCRIPTION + "Default is the surface shape."},
}

CONTROL_PROPS: dict[str, dict[str, Any]] = {
    "name": {"type": "string",
             "description": "Control name (string, no unit). Required. Must be unique on the surface. "
                            "Controls on different surfaces with the same name move together."},
    "eta_start": _num("Start of the control as a fraction of the semi-span [-]: 0 = root, 1 = tip. "
                      "Default 0.", minimum=0, maximum=1),
    "eta_end": _num("End of the control as a fraction of the semi-span [-]: 0 = root, 1 = tip. "
                    "Default 1.", minimum=0, maximum=1),
    "hinge_x_c": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1,
                  "description": "Hinge position as a fraction of the local chord from the leading edge [-]. "
                                 "Default 0.75. Must be larger than 0 and smaller than 1."},
    "deflection_deg": _num("Deflection [deg]. Positive = right-hand rotation about the hinge axis "
                           "(trailing edge down on a horizontal surface, trailing edge to +y on a fin). "
                           "Range -30 to 30. Default 0.", minimum=-30, maximum=30),
    "symmetric": {"type": "boolean",
                  "description": "True (default, boolean): the same deflection on both halves (flap, "
                                 "elevator). False: the opposite deflection on the left copy (aileron)."},
}

_DISP_VECTOR = {
    "type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3,
    "description": "One displacement [dx, dy, dz] in metres [m], geometry axes (x aft, y right, z up).",
}

NODE_DISPLACEMENT_PROPS: dict[str, dict[str, Any]] = {
    "le_m": {"type": "array", "minItems": 2, "maxItems": 401, "items": _DISP_VECTOR,
             "description": "Leading-edge node displacements in metres [m]: one [dx, dy, dz] triple per "
                            "strip edge of the defining half, from the root to the tip. Must have the same "
                            "length as te_m. The number of items must equal the number of strip edges of the "
                            "defining half for the solver and settings of the call; use "
                            "ventorum_undeformed_nodes to get them."},
    "te_m": {"type": "array", "minItems": 2, "maxItems": 401, "items": _DISP_VECTOR,
             "description": "Trailing-edge node displacements in metres [m]: one [dx, dy, dz] triple per "
                            "strip edge of the defining half, from the root to the tip. Must have the same "
                            "length as le_m. The number of items must equal the number of strip edges of the "
                            "defining half for the solver and settings of the call; use "
                            "ventorum_undeformed_nodes to get them."},
    "eta": {"type": "array", "minItems": 2, "maxItems": 401, "items": {"type": "number"},
            "description": "Spanwise stations [-] as fractions of the semi-span, from "
                           "ventorum_undeformed_nodes. Optional. When given, the solver checks that the mesh "
                           "has the same stations."},
}

SURFACE_PROPS: dict[str, dict[str, Any]] = {
    "name": {"type": "string", "description": "Surface name."},
    "span_m": _num("Tip-to-tip span [m] of a symmetric surface, measured along the dihedral line. "
                   "Give span_m or semi_span_m, not both. Not allowed when symmetric is false.",
                   exclusiveMinimum=0),
    "semi_span_m": _num("Root-to-tip length [m] of one half, measured along the dihedral line.",
                        exclusiveMinimum=0),
    "chord_m": _num("Constant chord [m] (rectangular planform). Do not combine with "
                    "root_chord_m, tip_chord_m or sections.", exclusiveMinimum=0),
    "root_chord_m": _num("Root chord [m]. Give it with tip_chord_m.", exclusiveMinimum=0),
    "tip_chord_m": _num("Tip chord [m]. Give it with root_chord_m.", exclusiveMinimum=0),
    "sections": {
        "type": "array", "minItems": 2, "maxItems": 50,
        "items": {"type": "object", "properties": SECTION_PROPS,
                  "required": ["y_frac", "chord_m"], "additionalProperties": False},
        "description": "Explicit sections from root (y_frac 0) to tip (y_frac 1). Replaces chord_m, "
                       "root_chord_m, tip_chord_m and tip_twist_deg.",
    },
    "sweep_le_deg": _num("Leading-edge sweep [deg]. Default 0.", minimum=-75, maximum=75),
    "dihedral_deg": _num("Dihedral [deg], positive = tip up. Default 0. 90 with symmetric false is a fin. "
                         "A symmetric surface needs |dihedral_deg| at most "
                         f"{90.0 - MIN_SYMMETRIC_DIHEDRAL_MARGIN_DEG:g}: nearer to 90 its two halves lie "
                         "on the plane y = 0.",
                         minimum=-90, maximum=90),
    "tip_twist_deg": _num("Tip twist relative to the root [deg], linear along the span. Positive = leading "
                          "edge up (wash-in). Washout is a NEGATIVE value. Default 0.",
                          minimum=-30, maximum=30),
    "incidence_deg": _num("Surface incidence [deg], positive = leading edge up. Default 0.",
                          minimum=-30, maximum=30),
    "position_m": _vec3("Root leading-edge position [x, y, z] in metres, geometry axes (x aft, y right, "
                        "z up). Default [0, 0, 0]. A symmetric surface must have y = 0."),
    "symmetric": {"type": "boolean",
                  "description": "True (default): the surface has a left and a right half. False: one "
                                 "half only (for example a fin)."},
    "mirror": {"type": "boolean",
               "description": "True: also add the mirror image (y -> -y) of this surface. Needs "
                              "symmetric false. Default false."},
    "n_panels": _int("Spanwise panels per semi-span for this surface. Default: the settings value. "
                     + _MESH_LIMIT_TXT, minimum=4, maximum=400),
    "airfoil": {"type": "object", "properties": AIRFOIL_PROPS, "additionalProperties": False,
                "description": "Linear airfoil model for all sections. Default: thin airfoil "
                               "(a0 = 2*pi, no camber, no profile drag)."},
    "controls": {
        "type": "array", "minItems": 1, "maxItems": 10,
        "items": {"type": "object", "properties": CONTROL_PROPS,
                  "required": ["name"], "additionalProperties": False},
        "description": "Hinged control surfaces (flaps, ailerons, elevators, rudders), 1 to 10. "
                       "Deflections are given in degrees [deg]; span limits are fractions [-] of the "
                       "semi-span. A surface with 'mirror': true gives the controls to both copies.",
    },
    "node_displacements": {
        "type": "object", "properties": NODE_DISPLACEMENT_PROPS,
        "required": ["le_m", "te_m"], "additionalProperties": False,
        "description": "Deformed shape of the surface in metres [m]: displacements of the leading-edge "
                       "and trailing-edge lattice nodes of the defining half. The number of items must "
                       "equal the number of strip edges of the defining half for the solver and settings "
                       "of the call; use ventorum_undeformed_nodes to get them.",
    },
    "shape": {**_SECTION_PROP,
              "description": _SHAPE_DESCRIPTION + "Applies to all sections unless overridden. "
                             "The panel solver defaults to NACA 0012."},
}

def _body_stations(desc: str, *, dimension: bool = False) -> dict[str, Any]:
    """Use the section table limits for the body station arrays [m]."""
    sections = SURFACE_PROPS["sections"]
    return {"type": "array", "minItems": sections["minItems"], "maxItems": sections["maxItems"],
            "items": {"type": "number", **({"minimum": 0} if dimension else {})}, "description": desc}


BODY_PROPS: dict[str, dict[str, Any]] = {
    "name": {"type": "string", "description": "Body name. Default Body."},
    "x_m": _body_stations("Strictly increasing local stations from nose to tail [m]."),
    "width_m": _body_stations("Full width along local y at each station [m].", dimension=True),
    "height_m": _body_stations("Full height along local z at each station [m].", dimension=True),
    "z_center_m": _body_stations("Vertical offset of each section centre [m]. Default zero."),
    "position_m": _vec3("Local origin in geometry axes [m]. Default [0, 0, 0]."),
    "roll_deg": _num("Body roll [deg]. Default zero."),
    "pitch_deg": _num("Body pitch [deg]. Default zero."),
    "yaw_deg": _num("Body yaw [deg]. Default zero."),
    "mirror_y": {"type": "boolean", "description": "Reflect this body across y = 0. Default false."},
    "separation_x_m": _num("Last local station of the load integral [m]. Default tail."),
    "profile": {"type": "string", "enum": ["linear", "spheroid"],
                "description": "Linear dimensions (default) or a spheroid with tips and a circular middle section."},
}
_BODY_REQUIRED = ["x_m", "width_m", "height_m"]

AIRCRAFT_PROPS: dict[str, dict[str, Any]] = {
    "name": {"type": "string", "description": "Configuration name."},
    "surfaces": {"type": "array", "minItems": 1, "maxItems": 20,
                 "items": {"type": "object", "properties": SURFACE_PROPS, "additionalProperties": False},
                 "description": "Lifting surfaces. The surface with the largest projected planform area "
                                "is the main wing (reference values)."},
    "bodies": {"type": "array", "maxItems": 20,
               "items": {"type": "object", "properties": BODY_PROPS, "additionalProperties": False,
                         "required": _BODY_REQUIRED},
               "description": "Slender bodies for steady lattice solves in free air or above flat ground. "
                              "Use equal station counts for all arrays and at least one section with "
                              "positive width and height."},
    "ref_point_m": _vec3("Moment reference point [x, y, z] in metres, geometry axes. Default [0, 0, 0]."),
    "S_ref_m2": _num("Reference area [m^2]. Default: from the main wing.", minimum=MIN_AREA_M2),
    "b_ref_m": _num("Reference span [m]. Default: from the main wing.", minimum=MIN_SPAN_M),
    "c_ref_m": _num("Reference chord [m]. Default: mean aerodynamic chord of the main wing.",
                    minimum=MIN_CHORD_M),
}

CONDITION_PROPS: dict[str, dict[str, Any]] = {
    "V_inf_m_s": _num("Free-stream speed [m/s]. Default 50.", minimum=MIN_SPEED_M_S, maximum=340),
    "mach": _num("Optional Mach number [-]. Omit for incompressible flow. Free-air VLM applies the "
                 "Prandtl-Glauert compressibility correction. Trust is UNRELIABLE above Mach "
                 f"{MACH_LIMIT_INCOMPRESSIBLE}; refused from {MACH_LIMIT_REFUSED}. "
                 "Other methods keep their Python limits.", minimum=0, exclusiveMaximum=1),
    "alpha_deg": _num("Angle of attack [deg]. Default 5.", minimum=-30, maximum=30),
    "beta_deg": _num("Sideslip [deg], positive = wind from the right. Default 0.", minimum=-30, maximum=30),
    "rho_kg_m3": _num("Air density [kg/m^3]. Default 1.225 (RHO_SL). Do not combine with altitude_m.",
                      exclusiveMinimum=0, maximum=2),
    "altitude_m": _num("Pressure altitude [m] for the ISA density (troposphere). Do not combine with "
                       "rho_kg_m3.", minimum=-500, maximum=11000),
    "h_m": _num("Height [m] of the moment reference point above flat ground. Omit for free air.",
                exclusiveMinimum=0),
}

SETTINGS_PROPS: dict[str, dict[str, Any]] = {
    "solver": {"type": "string", "enum": ["auto", "vlm", "linear", "nonlinear", "fourier"],
               "description": "Solver. 'auto' (default) = vortex-lattice method (vlm). 'linear' and "
                              "'nonlinear' are lifting-line methods; 'fourier' is the classical series "
                              "(unswept planar wing, no ground effect). Use ventorum_panel_analysis "
                              "for the 3D panel method."},
    "spacing": {
        "type": "string", "default": "auto",
        "enum": ["auto", "cosine", "full-cosine", "full_cosine", "both",
                 "half-cosine", "half_cosine", "tip", "tip-clustered",
                 "root", "root-cosine", "root_cosine", "root-clustered",
                 "uniform", "power", "stretched"],
        "description": "Spanwise panel spacing. 'auto' selects the spacing for the method and surface. "
                       "The 'fourier' solver has no spanwise panels and ignores this value.",
    },
    "n_panels": _int("Spanwise panels per semi-span. Default 80. " + _MESH_LIMIT_TXT, minimum=4, maximum=400),
    "n_chord": _int("Chordwise panels of the vortex-lattice method. Default: automatic (4 in free air, "
                    "more near the ground; the tool reduces the automatic value if the mesh is larger "
                    "than the limit). " + _MESH_LIMIT_TXT, minimum=1, maximum=64),
    "wake_alignment": {"type": "string", "enum": ["freestream", "body"],
                       "description": "Wake direction. 'freestream' (default) or 'body' (as in AVL; not "
                                      "allowed in ground effect)."},
    "fixed_control_points": {"type": "boolean", "default": False,
                             "description": "Use a strip incidence correction for the section lift slope "
                                            "in multi-row VLM. Keep the control points at three quarters "
                                            "of each panel. Ground images can make this model singular."},
    "section_point": {"type": "string", "enum": ["weissinger", "quarter_chord", "auto"],
                      "default": "weissinger",
                      "description": "Section point of the numerical lifting lines. Give it only with "
                                     "solver 'linear' or 'nonlinear'. 'weissinger' (default) uses the "
                                     "three-quarter chord on every surface. 'quarter_chord' uses the "
                                     "classical Phillips and Snyder line, which drifts with the strip "
                                     "count on a swept wing. 'auto' uses Weissinger points only on a "
                                     "surface with more than 1 deg of quarter-chord sweep; the result can "
                                     "step at 1 deg."},
    "report_condition": {"type": "boolean", "default": False,
                         "description": "Estimate the 1-norm condition number of the system matrix (LAPACK "
                                        "estimate, a lower bound within about 3x). Default false. Only the "
                                        "vortex-lattice and linear lifting-line solves on the CPU give it; "
                                        "other solvers and the GPU give null with condition_number_reason. "
                                        "Above 1e10 the trust gets a "
                                        "warning (about 10 of the 16 float64 digits can be lost). "
                                        "ventorum_wing_analysis gives it in metrics.condition_number, "
                                        "ventorum_polar_sweep in each row of polar_table and as "
                                        "polar_summary.condition_number_max, ventorum_trim as "
                                        "condition_number of the reported trim point, "
                                        "ventorum_ground_effect in each row (each height), in free_air and "
                                        "as summary.condition_number_max."},
    "asymmetric_seed": {
        "type": "number", "minimum": 0.0, "exclusiveMaximum": 1.0, "default": 0.0,
        "description": "Left-right part of the start state, in [0, 1), default 0 (off). Nonlinear "
                       "lifting line: relative part of the start circulation [-]. V1 lattice coupling: "
                       "absolute antisymmetric offset of the start correction angle [deg]. A non-zero "
                       "seed turns the symmetry fold off. Supported only by the nonlinear lifting line "
                       "and the V1 lattice coupling.",
    },
}

DETAIL_LEVEL = {"type": "string", "enum": ["summary", "standard", "full"],
                "description": "summary: key numbers only. standard: also geometry and tables. "
                               "full: also arrays."}

AXES_VALUES = ("body", "stability", "wind", "all")

AXES_SCHEMA = {
    "type": "string",
    "enum": ["body", "stability", "wind", "all"],
    "description": "Moment axes: 'body' (default, fixed to the aircraft), 'stability' (turned by "
                   "alpha about y) or 'wind' (turned by beta about z, x along the free stream). "
                   "'all' returns the three sets. CL, CD and CY are relative to the free stream "
                   "in every set.",
}

# Keys that are refused with a specific hint.
_HINTS = {
    "span": "use span_m (metres, tip to tip)",
    "semi_span": "use semi_span_m (metres, root to tip)",
    "chord": "use chord_m (metres)",
    "root_chord": "use root_chord_m (metres)",
    "tip_chord": "use tip_chord_m (metres)",
    "sweep_deg": "use sweep_le_deg (leading-edge sweep, degrees)",
    "v_inf": "use V_inf_m_s (m/s)",
    "rho": "use rho_kg_m3 (kg/m^3)",
    "alpha": "use alpha_deg (degrees)",
    "aoa": "use alpha_deg (degrees)",
    "alpha_rad": "use alpha_deg (degrees)",
    "beta": "use beta_deg (degrees)",
    "washout": "use tip_twist_deg; washout is a negative tip_twist_deg",
    "washout_deg": "use tip_twist_deg; washout is a negative tip_twist_deg",
    "twist": "use tip_twist_deg (positive = leading edge up)",
    "twist_deg": "use tip_twist_deg (positive = leading edge up) or sections[].twist_deg",
    "mean_chord": "use chord_m for a constant chord, or root_chord_m and tip_chord_m",
    "aspect_ratio": "aspect ratio is a result; give span_m and the chords",
    "area": "area is a result; give span_m and the chords (or set S_ref_m2 in an aircraft spec)",
    "taper_ratio": "give root_chord_m and tip_chord_m",
    "sweep": "use sweep_le_deg (degrees)",
    "dihedral": "use dihedral_deg (degrees)",
    "incidence": "use incidence_deg (degrees)",
    "is_symmetric": "use symmetric (boolean)",
    "velocity": "use V_inf_m_s (m/s)",
    "speed": "use V_inf_m_s (m/s)",
    "airspeed": "use V_inf_m_s (m/s)",
    "density": "use rho_kg_m3 (kg/m^3)",
    "altitude": "use altitude_m (ISA density) or h_m (height above the ground)",
    "h": "use h_m (height of the moment reference point above the ground, metres)",
    "height": "use h_m (height of the moment reference point above the ground, metres)",
    "panels": "use n_panels",
    "wingspan": "use span_m",
    "deflection": "use deflection_deg (degrees)",
    "hinge": "use hinge_x_c (fraction of the chord)",
    "flaps": "use controls",
    "x_cg": "use x_cg_m",
    "heights": "use heights_m",
    "chord_root": "use root_chord_m",
    "chord_tip": "use tip_chord_m",
    "n_workers": "use n_jobs",
    "x_start": "use position_m ([x, y, z] of the root leading edge, metres)",
    "y_start": "use position_m ([x, y, z] of the root leading edge, metres)",
    "z_start": "use position_m ([x, y, z] of the root leading edge, metres)",
    "position": "use position_m ([x, y, z] of the root leading edge, metres)",
    "x_le": "use position_m ([x, y, z] of the root leading edge, metres)",
    "offset": "use position_m ([x, y, z] of the root leading edge, metres)",
    "location": "use position_m ([x, y, z] of the root leading edge, metres)",
    "root_le": "use position_m",
    "solver_type": "use solver in settings",
    "method": "use solver in settings",
    "cg": "use x_cg_m (stability tool) or aircraft.ref_point_m",
    "cg_m": "use x_cg_m (stability tool) or aircraft.ref_point_m",
    "wings": "use the 'aircraft' argument with 'surfaces'",
    "components": "use the 'aircraft' argument with 'surfaces'",
    "parts": "use the 'aircraft' argument with 'surfaces'",
    "tail": "add it as a surface in aircraft.surfaces",
    "stabilizer": "add it as a surface in aircraft.surfaces",
    "htail": "add it as a surface in aircraft.surfaces",
    "vtail": "add it as a surface in aircraft.surfaces",
    "fin": "add it as a surface in aircraft.surfaces",
    "surfaces": "use the 'aircraft' argument for several surfaces or for reference values",
    "S_ref_m2": "use the 'aircraft' argument for several surfaces or for reference values",
    "b_ref_m": "use the 'aircraft' argument for several surfaces or for reference values",
    "c_ref_m": "use the 'aircraft' argument for several surfaces or for reference values",
    "ref_point_m": "use the 'aircraft' argument for several surfaces or for reference values",
}

_ACTIVE_TOOL: contextvars.ContextVar[str | None] = contextvars.ContextVar("_ACTIVE_TOOL", default=None)


@contextlib.contextmanager
def active_tool_context(tool_name: str):
    """Set the active tool context for key placement hints.

    Parameters
    ----------
    tool_name : str
        Name of the tool being executed or validated.
    """
    token = _ACTIVE_TOOL.set(tool_name)
    try:
        yield
    finally:
        _ACTIVE_TOOL.reset(token)


def _extract_container_keys(schema: dict[str, Any], container_name: str, result: dict[str, set[str]]) -> None:
    if not isinstance(schema, dict):
        return
    props = schema.get("properties")
    if isinstance(props, dict):
        for k, v in props.items():
            result.setdefault(k, set()).add(container_name)
            if isinstance(v, dict):
                if v.get("type") == "object":
                    _extract_container_keys(v, k, result)
                elif v.get("type") == "array" and isinstance(v.get("items"), dict):
                    if v["items"].get("type") == "object":
                        _extract_container_keys(v["items"], k, result)


def _get_tool_key_map(tool_name: str | None) -> dict[str, set[str]]:
    if not tool_name:
        return {}
    for tool_def in AGENT_TOOL_DEFINITIONS:
        if tool_def["name"] == tool_name:
            result: dict[str, set[str]] = {}
            params = tool_def.get("parameters", {})
            props = params.get("properties", {})
            for top_k, top_v in props.items():
                result.setdefault(top_k, set()).add("top level")
                if isinstance(top_v, dict):
                    if top_v.get("type") == "object":
                        _extract_container_keys(top_v, top_k, result)
                    elif top_v.get("type") == "array" and isinstance(top_v.get("items"), dict):
                        if top_v["items"].get("type") == "object":
                            _extract_container_keys(top_v["items"], top_k, result)
            return result
    return {}


def _container_from_where(where: str) -> str:
    if not where or where.endswith("arguments"):
        return "top level"
    cleaned = re.sub(r"\[\d+\]", "", where)
    parts = cleaned.split(".")
    last = parts[-1].strip()
    return last if last else "top level"


def _get_placement_hint(key: str, where: str, tool: str | None = None) -> str | None:
    tool_name = tool or _ACTIVE_TOOL.get()
    if key == "mach" and tool_name == "ventorum_ground_effect":
        return "analyze_ground_effect has no Mach input; this tool models incompressible ground effect"
    key_map = _get_tool_key_map(tool_name)
    if not key_map or key not in key_map:
        return None
    containers = key_map[key]
    current = _container_from_where(where)
    other = [c for c in sorted(containers) if c != current]
    if not other:
        return None

    parts: list[str] = []
    if "top level" in other:
        parts.append("at the top level")
    named = [f"'{c}'" for c in other if c != "top level"]
    if named:
        parts.append(f"in {' or '.join(named)}")
    return f"'{key}' belongs {' or '.join(parts)}"


# ═══════════════════════════════════════════════════════════════════════════════
# Primitive checks
# ═══════════════════════════════════════════════════════════════════════════════

def check_keys(obj: Any, allowed: dict[str, Any] | set[str] | list[str], where: str,
               *, tool: str | None = None) -> dict[str, Any]:
    """Check that *obj* is a dict with known keys only; return a copy of it.

    A key with the value None (JSON null) is refused: omit the key to get
    its default. This applies to the tool arguments (through the
    dispatcher) and to every nested object.
    """
    if not isinstance(obj, dict):
        raise InputError(f"{where} must be a JSON object, got {type(obj).__name__}.")
    allowed_set = set(allowed)
    out: dict[str, Any] = {}
    for key, val in obj.items():
        if not isinstance(key, str):
            raise InputError(f"{where}: keys must be strings, got {key!r}.")
        if key not in allowed_set:
            hints: list[str] = []
            placement_hint = _get_placement_hint(key, where, tool)
            if placement_hint:
                hints.append(placement_hint)
            unit_hint = _HINTS.get(key) or _HINTS.get(key.lower())
            if unit_hint:
                hints.append(unit_hint)

            msg = f"{where}: unknown key '{key}'."
            if hints:
                msg += f" Hint: {'; '.join(hints)}."
            msg += f" Allowed keys: {', '.join(sorted(allowed_set))}."
            raise InputError(msg)
        if val is None:
            raise InputError(f"{where}: '{key}' is null. Omit the key to use the default; "
                             "explicit null is refused.")
        out[key] = val
    return out


def _show_value(val: Any) -> str:
    """Return the repr of *val* for an error message; a very large integer is not written out."""
    if isinstance(val, (int, np.integer)) and not isinstance(val, bool) and abs(int(val)).bit_length() > 128:
        digits = int(abs(int(val)).bit_length() * math.log10(2.0)) + 1
        sign = "-" if int(val) < 0 else ""
        return f"{sign}<an integer of about {digits} digits>"
    return repr(val)


def number(val: Any, name: str, *, minimum: float | None = None, maximum: float | None = None,
           exclusive_min: float | None = None) -> float:
    """Return *val* as a float. Refuse strings, booleans, NaN, infinity and values out of range.

    An integer too large for a float is refused as not finite.
    """
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise InputError(f"'{name}' must be a number (JSON number, no unit text), got {_show_value(val)}.")
    try:
        v = float(val)
    except OverflowError:
        raise InputError(
            f"'{name}' must be finite, got {_show_value(val)} (too large for a float)."
        ) from None
    if not math.isfinite(v):
        raise InputError(f"'{name}' must be finite, got {val!r}.")
    if exclusive_min is not None and v <= exclusive_min:
        raise InputError(f"'{name}' must be > {exclusive_min}, got {v}.")
    if minimum is not None and v < minimum:
        raise InputError(f"'{name}' must be >= {minimum}, got {v}.")
    if maximum is not None and v > maximum:
        raise InputError(f"'{name}' must be <= {maximum}, got {v}.")
    return v


def integer(val: Any, name: str, *, minimum: int | None = None, maximum: int | None = None) -> int:
    """Return *val* as an int. A float is accepted only if it has no fraction (16.0)."""
    if isinstance(val, bool):
        raise InputError(f"'{name}' must be an integer, got {val!r}.")
    if isinstance(val, (float, np.floating)) and math.isfinite(float(val)) and float(val).is_integer():
        val = int(val)
    if not isinstance(val, (int, np.integer)):
        raise InputError(f"'{name}' must be an integer, got {_show_value(val)}.")
    v = int(val)
    if minimum is not None and v < minimum:
        raise InputError(f"'{name}' must be >= {minimum}, got {_show_value(v)}.")
    if maximum is not None and v > maximum:
        raise InputError(f"'{name}' must be <= {maximum}, got {_show_value(v)}.")
    return v


def boolean(val: Any, name: str) -> bool:
    """Return *val* if it is a JSON boolean. Strings such as "false" are refused."""
    if not isinstance(val, (bool, np.bool_)):
        raise InputError(f"'{name}' must be a boolean (true or false, not a string), got {val!r}.")
    return bool(val)


def string(val: Any, name: str, choices: list[str] | tuple[str, ...] | None = None) -> str:
    """Return *val* if it is a string (and one of *choices* if given)."""
    if not isinstance(val, str):
        raise InputError(f"'{name}' must be a string, got {val!r}.")
    if choices is not None and val not in choices:
        raise InputError(f"'{name}' must be one of {list(choices)}, got {val!r}.")
    return val


def vector3(val: Any, name: str) -> np.ndarray:
    """Return a 3-component vector of numbers. A 1-D numpy array is accepted."""
    if isinstance(val, np.ndarray):
        if val.ndim != 1:
            raise InputError(f"'{name}' must be a list of 3 numbers [x, y, z] in metres, got {val!r}.")
        val = val.tolist()
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        raise InputError(f"'{name}' must be a list of 3 numbers [x, y, z] in metres, got {val!r}.")
    return np.array([number(v, f"{name}[{i}]") for i, v in enumerate(val)], dtype=float)


def number_list(val: Any, name: str, *, min_len: int = 1, max_len: int = 100, **limits: Any) -> list[float]:
    """Return a list of numbers. A 1-D numpy array is accepted."""
    if isinstance(val, np.ndarray):
        if val.ndim != 1:
            raise InputError(f"'{name}' must be a list of numbers, got {val!r}.")
        val = val.tolist()
    if not isinstance(val, (list, tuple)):
        raise InputError(f"'{name}' must be a list of numbers, got {val!r}.")
    if not (min_len <= len(val) <= max_len):
        raise InputError(f"'{name}' must have {min_len} to {max_len} items, got {len(val)}.")
    return [number(v, f"{name}[{i}]", **limits) for i, v in enumerate(val)]


def _limits(prop: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if "minimum" in prop:
        out["minimum"] = prop["minimum"]
    if "maximum" in prop:
        out["maximum"] = prop["maximum"]
    if "exclusiveMinimum" in prop:
        out["exclusive_min"] = prop["exclusiveMinimum"]
    return out


def _num_key(d: dict[str, Any], key: str, props: dict[str, dict[str, Any]], where: str,
             default: float | None = None) -> float | None:
    if key not in d:
        return default
    if d[key] is None:
        raise InputError(f"'{where}.{key}' is null. Omit the key to use the default; "
                         "explicit null is refused.")
    return number(d[key], f"{where}.{key}", **_limits(props[key]))


# ═══════════════════════════════════════════════════════════════════════════════
# Geometry parsers
# ═══════════════════════════════════════════════════════════════════════════════

def parse_airfoil(spec: Any, where: str) -> LinearAirfoil:
    """Build a :class:`LinearAirfoil` from a strict airfoil object."""
    d = check_keys(spec, AIRFOIL_PROPS, where)
    return LinearAirfoil(
        a0=_num_key(d, "a0_per_rad", AIRFOIL_PROPS, where, 2.0 * np.pi),
        alpha_L0=float(np.radians(_num_key(d, "alpha_L0_deg", AIRFOIL_PROPS, where, 0.0))),
        Cd0=_num_key(d, "cd0", AIRFOIL_PROPS, where, 0.0),
        Cm0=_num_key(d, "cm0", AIRFOIL_PROPS, where, 0.0),
    )


def _parse_controls(val: Any, where: str) -> list[ControlSurface]:
    """Build control surfaces from a strict controls list. Deflections are stored in rad."""
    if not isinstance(val, list) or not (1 <= len(val) <= 10):
        raise InputError(f"'{where}' must be a list of 1 to 10 control objects.")
    out: list[ControlSurface] = []
    seen: set[str] = set()
    for i, item in enumerate(val):
        w = f"{where}[{i}]"
        d = check_keys(item, CONTROL_PROPS, w)
        if "name" not in d:
            raise InputError(f"{w}: 'name' is required.")
        name = string(d["name"], f"{w}.name")
        if name in seen:
            raise InputError(f"{w}: duplicate control name {name!r}. 'name' must be unique on the surface.")
        seen.add(name)
        eta_start = _num_key(d, "eta_start", CONTROL_PROPS, w, 0.0)
        eta_end = _num_key(d, "eta_end", CONTROL_PROPS, w, 1.0)
        hinge = _num_key(d, "hinge_x_c", CONTROL_PROPS, w, 0.75)
        if hinge >= 1.0:
            raise InputError(f"'{w}.hinge_x_c' must be < 1, got {hinge}.")
        deflection_deg = _num_key(d, "deflection_deg", CONTROL_PROPS, w, 0.0)
        symmetric = boolean(d["symmetric"], f"{w}.symmetric") if "symmetric" in d else True
        out.append(ControlSurface(
            name=name,
            eta_start=float(eta_start),
            eta_end=float(eta_end),
            hinge_x_c=float(hinge),
            deflection=float(np.radians(deflection_deg)),
            symmetric=symmetric,
        ))
    return out


def _parse_disp_array(val: Any, where: str) -> list[list[float]]:
    """Return a displacement array as a list of [dx, dy, dz] triples in metres."""
    if isinstance(val, np.ndarray):
        if val.ndim != 2:
            raise InputError(f"'{where}' must be a list of 2 to 401 [dx, dy, dz] triples in metres, "
                             f"got an array of shape {val.shape}.")
        val = val.tolist()
    if not isinstance(val, (list, tuple)) or not (2 <= len(val) <= 401):
        n = len(val) if isinstance(val, (list, tuple)) else val
        raise InputError(f"'{where}' must be a list of 2 to 401 [dx, dy, dz] triples in metres, got {n}.")
    out: list[list[float]] = []
    for i, item in enumerate(val):
        w = f"{where}[{i}]"
        if isinstance(item, np.ndarray):
            item = item.tolist() if item.ndim == 1 else item
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            got = len(item) if isinstance(item, (list, tuple)) else repr(item)
            raise InputError(f"'{w}' must be a list of exactly 3 numbers [dx, dy, dz] in metres, "
                             f"got {got}.")
        out.append([number(v, f"{w}[{k}]") for k, v in enumerate(item)])
    return out


def _parse_node_displacements(val: Any, where: str) -> NodeDisplacements:
    """Build node displacements in metres from a strict node_displacements object."""
    d = check_keys(val, NODE_DISPLACEMENT_PROPS, where)
    for req in ("le_m", "te_m"):
        if req not in d:
            raise InputError(f"{where}: '{req}' is required.")
    le = _parse_disp_array(d["le_m"], f"{where}.le_m")
    te = _parse_disp_array(d["te_m"], f"{where}.te_m")
    if len(le) != len(te):
        raise InputError(f"{where}: 'le_m' and 'te_m' must have the same length, got {len(le)} and "
                         f"{len(te)}.")
    eta = None
    if "eta" in d:
        stations = number_list(d["eta"], f"{where}.eta", min_len=2, max_len=401)
        if len(stations) != len(le):
            raise InputError(f"{where}: 'eta' must have the same length as 'le_m' and 'te_m', got "
                             f"{len(stations)} stations for {len(le)} edges.")
        eta = np.array(stations, dtype=float)
    return NodeDisplacements(le=np.array(le, dtype=float), te=np.array(te, dtype=float), eta=eta)


def _parse_shape(value: Any, where: str) -> Any:
    """Parse and check coordinate text [chord units].

    Keep designations and file paths for the solver. Check the outline of
    coordinate text here, so that each solver refuses a bad outline with
    the same message, which names the field.
    """
    text = string(value, where)
    if len(text) > MAX_AIRFOIL_TEXT_CHARS:
        raise InputError(f"'{where}' exceeds the limit of {MAX_AIRFOIL_TEXT_CHARS} characters.")
    if "\n" not in text and "\r" not in text:
        return text
    from ventorum.agent.tools import _parse_section

    try:
        shape = _parse_section(text)
        shape.validate()
    except ValueError as exc:
        raise InputError(f"'{where}': {exc}") from exc
    return shape


def parse_surface(spec: Any, where: str = "wing", index: int = 0) -> list[LiftingSurface]:
    """Build one surface (two if ``mirror`` is true) from a strict surface object.

    A symmetric surface with ``|dihedral_deg|`` above ``90 -
    MIN_SYMMETRIC_DIHEDRAL_MARGIN_DEG`` (89 deg) is refused with an
    :class:`InputError`: near 90 deg its two halves lie on the plane
    y = 0. A fin is a surface with ``symmetric`` false.
    """
    d = check_keys(spec, SURFACE_PROPS, where)
    name = string(d["name"], f"{where}.name") if "name" in d else ("Wing" if index == 0 else f"Surface_{index + 1}")
    symmetric = boolean(d["symmetric"], f"{where}.symmetric") if "symmetric" in d else True
    mirror = boolean(d["mirror"], f"{where}.mirror") if "mirror" in d else False
    if mirror and symmetric:
        raise InputError(f"{where}: 'mirror': true needs 'symmetric': false (a symmetric surface already "
                         "has both halves).")

    # Span
    if ("span_m" in d) == ("semi_span_m" in d):
        raise InputError(f"{where}: give exactly one of 'span_m' (tip to tip) or 'semi_span_m' (root to tip).")
    if "span_m" in d:
        if not symmetric:
            raise InputError(f"{where}: 'span_m' is for a symmetric surface. For 'symmetric': false give "
                             "'semi_span_m' (root-to-tip length).")
        semi_span = _num_key(d, "span_m", SURFACE_PROPS, where) / 2.0
    else:
        semi_span = _num_key(d, "semi_span_m", SURFACE_PROPS, where)

    default_af = parse_airfoil(d["airfoil"], f"{where}.airfoil") if "airfoil" in d else LinearAirfoil()
    default_shape = _parse_shape(d["shape"], f"{where}.shape") if "shape" in d else None

    # Chords and twist
    has_const = "chord_m" in d
    has_rt = "root_chord_m" in d or "tip_chord_m" in d
    has_sec = "sections" in d
    if has_const + has_rt + has_sec != 1:
        raise InputError(f"{where}: give exactly one chord definition: 'chord_m' (constant chord), or "
                         "'root_chord_m' with 'tip_chord_m', or 'sections'.")
    if has_sec:
        if "tip_twist_deg" in d:
            raise InputError(f"{where}: with 'sections', give the twist in each section ('twist_deg'), "
                             "not 'tip_twist_deg'.")
        sections = _parse_sections(d["sections"], f"{where}.sections", default_af, default_shape)
    else:
        if has_const:
            c_root = c_tip = _num_key(d, "chord_m", SURFACE_PROPS, where)
        else:
            if "root_chord_m" not in d or "tip_chord_m" not in d:
                raise InputError(f"{where}: give both 'root_chord_m' and 'tip_chord_m' (or 'chord_m' for a "
                                 "constant chord).")
            c_root = _num_key(d, "root_chord_m", SURFACE_PROPS, where)
            c_tip = _num_key(d, "tip_chord_m", SURFACE_PROPS, where)
        tip_twist = float(np.radians(_num_key(d, "tip_twist_deg", SURFACE_PROPS, where, 0.0)))
        sections = [
            WingSection(y_frac=0.0, chord=c_root, twist=0.0, airfoil=default_af.clone(), shape=default_shape),
            WingSection(y_frac=1.0, chord=c_tip, twist=tip_twist, airfoil=default_af.clone(), shape=default_shape),
        ]

    position = vector3(d["position_m"], f"{where}.position_m") if "position_m" in d else np.zeros(3)
    if symmetric and abs(position[1]) > 1e-12:
        raise InputError(f"{where}: a symmetric surface must have its root on y = 0 (position_m[1] = 0). "
                         "For an off-centre surface use 'symmetric': false with 'mirror': true.")
    n_panels = (integer(d["n_panels"], f"{where}.n_panels", minimum=4, maximum=400)
                if "n_panels" in d else None)
    incidence_deg = _num_key(d, "incidence_deg", SURFACE_PROPS, where, 0.0)
    sweep_le_deg = _num_key(d, "sweep_le_deg", SURFACE_PROPS, where, 0.0)
    dihedral_deg = _num_key(d, "dihedral_deg", SURFACE_PROPS, where, 0.0)
    max_dihedral = 90.0 - MIN_SYMMETRIC_DIHEDRAL_MARGIN_DEG
    if symmetric and abs(dihedral_deg) > max_dihedral:
        raise InputError(f"{where}: a symmetric surface with dihedral_deg {dihedral_deg:g} has its two halves "
                         f"on the plane y = 0 (|dihedral_deg| must be at most {max_dihedral:g} for a symmetric "
                         "surface). For a fin, set 'symmetric': false.")

    surf = LiftingSurface(
        name=name,
        semi_span=float(semi_span),
        sections=sections,
        is_symmetric=symmetric,
        position=position,
        incidence=float(np.radians(incidence_deg)),
        sweep_le=float(np.radians(sweep_le_deg)),
        dihedral=float(np.radians(dihedral_deg)),
        n_panels=n_panels,
    )
    if "controls" in d:
        surf.controls = _parse_controls(d["controls"], f"{where}.controls")
    if "node_displacements" in d:
        surf.node_displacements = _parse_node_displacements(d["node_displacements"], f"{where}.node_displacements")
    if surf.controls:
        from ventorum.geometry.controls import validate_controls

        try:
            validate_controls(surf)
        except InputError:
            raise
        except ValueError as exc:
            raise InputError(f"{where}: {exc}") from exc
    out = [surf]
    if mirror:
        out.append(surf.mirrored())
    return out


def _parse_sections(val: Any, where: str, default_af: LinearAirfoil, default_shape: Any = None) -> list[WingSection]:
    if not isinstance(val, list) or not (2 <= len(val) <= 50):
        raise InputError(f"'{where}' must be a list of 2 to 50 section objects.")
    out: list[WingSection] = []
    for i, item in enumerate(val):
        w = f"{where}[{i}]"
        d = check_keys(item, SECTION_PROPS, w)
        for req in ("y_frac", "chord_m"):
            if req not in d:
                raise InputError(f"{w}: '{req}' is required.")
        x_le = _num_key(d, "x_le_m", SECTION_PROPS, w)
        z_le = _num_key(d, "z_le_m", SECTION_PROPS, w)
        shape = _parse_shape(d["shape"], f"{w}.shape") if "shape" in d else default_shape
        out.append(WingSection(
            y_frac=_num_key(d, "y_frac", SECTION_PROPS, w),
            chord=_num_key(d, "chord_m", SECTION_PROPS, w),
            twist=float(np.radians(_num_key(d, "twist_deg", SECTION_PROPS, w, 0.0))),
            x_le=x_le,
            z_le=z_le,
            airfoil=parse_airfoil(d["airfoil"], f"{w}.airfoil") if "airfoil" in d else default_af.clone(),
            shape=shape,
        ))
    fr = [s.y_frac for s in out]
    if fr[0] != 0.0 or fr[-1] != 1.0 or any(b <= a for a, b in zip(fr[:-1], fr[1:])):
        raise InputError(f"'{where}': y_frac must start at 0, end at 1 and increase strictly. Got {fr}.")
    return out


def _parse_bodies(value: Any, where: str) -> list:
    """Read the body station tables [m] and convert the attitudes from deg to rad."""
    from ventorum.bodies import SlenderBody

    limit = AIRCRAFT_PROPS["bodies"]["maxItems"]
    if not isinstance(value, list) or len(value) > limit:
        raise InputError(f"'{where}' must be a list of at most {limit} body objects.")
    bodies = []
    for i, item in enumerate(value):
        path = f"{where}[{i}]"
        d = check_keys(item, BODY_PROPS, path)
        for key in _BODY_REQUIRED:
            if key not in d:
                raise InputError(f"{path} requires '{key}'.")
        arrays = {}
        for key in (*_BODY_REQUIRED, "z_center_m"):
            if key in d:
                spec = BODY_PROPS[key]
                arrays[key] = number_list(d[key], f"{path}.{key}", min_len=spec["minItems"],
                                          max_len=spec["maxItems"], **_limits(spec["items"]))
        angles = {axis: math.radians(_num_key(d, f"{axis}_deg", BODY_PROPS, path, 0.))
                  for axis in ("roll", "pitch", "yaw")}
        try:
            bodies.append(SlenderBody(
                x=arrays["x_m"], width=arrays["width_m"], height=arrays["height_m"],
                centerline_z=arrays.get("z_center_m"), name=string(d.get("name", "Body"), f"{path}.name"),
                position=vector3(d.get("position_m", [0., 0., 0.]), f"{path}.position_m"),
                mirror_y=boolean(d.get("mirror_y", False), f"{path}.mirror_y"),
                separation_x=_num_key(d, "separation_x_m", BODY_PROPS, path),
                profile=string(d.get("profile", "linear"), f"{path}.profile", BODY_PROPS["profile"]["enum"]),
                **angles,
            ))
        except InputError as exc:
            raise InputError(f"{path} is invalid. {exc}") from exc
    return bodies


def build_aircraft_from_spec(
    wing: Any = None,
    aircraft: Any = None,
    where: str | None = None,
    allow_bodies_only: bool = False,
) -> Aircraft:
    """Build an :class:`Aircraft` from a strict wing or aircraft spec.

    Give exactly one of *wing* (one surface) or *aircraft* (several surfaces,
    with ``surfaces``). An :class:`Aircraft` or :class:`LiftingSurface` instance
    is also accepted from Python callers under either name. Two surfaces
    with the same name are refused with an :class:`InputError`: the
    inputs and outputs that name a surface would be ambiguous.

    Parameters
    ----------
    wing, aircraft : dict, LiftingSurface, Aircraft or None
        One wing or an aircraft specification.
    where : str or None, optional
        Name of the tool argument for error messages.
    allow_bodies_only : bool, optional
        Accept an empty or omitted ``surfaces`` list when ``bodies`` is not
        empty. The 3D panel tools set this. For a body alone, the reference
        values come from the largest-volume body.
    """
    if (wing is None) == (aircraft is None):
        msg = "Give exactly one of 'wing' (one surface) or 'aircraft' (several surfaces, with 'surfaces')."
        prefix = f"{where}: " if where else ""
        raise InputError(f"{prefix}{msg}")

    active = _ACTIVE_TOOL.get()
    panel_context = bool(allow_bodies_only) or active == "ventorum_panel_analysis" or active is None

    if aircraft is not None:
        spec = aircraft
        w_name = where or "aircraft"
        if isinstance(spec, Aircraft):
            ac = spec.clone()
            if not ac.surfaces and not panel_context:
                raise InputError(f"'{w_name}' needs at least one surface.")
        elif isinstance(spec, LiftingSurface):
            ac = Aircraft(name=spec.name, surfaces=[spec.clone()])
        elif isinstance(spec, dict):
            d = check_keys(spec, AIRCRAFT_PROPS, w_name)
            if panel_context:
                if "surfaces" in d:
                    surfs_in = d["surfaces"]
                    if not isinstance(surfs_in, list) or len(surfs_in) > 20:
                        raise InputError(f"'{w_name}.surfaces' must be a list of 0 to 20 surface objects.")
                else:
                    surfs_in = []
                bodies_list = _parse_bodies(d["bodies"], f"{w_name}.bodies") if "bodies" in d else []
                if not surfs_in and not bodies_list:
                    raise InputError(
                        f"'{w_name}' needs at least one surface or at least one body: give 'surfaces' "
                        "with one or more surface objects, or 'bodies' with one or more body objects."
                    )
            else:
                if "surfaces" not in d:
                    raise InputError(f"'{w_name}': 'surfaces' is required.")
                surfs_in = d["surfaces"]
                if not isinstance(surfs_in, list) or not (1 <= len(surfs_in) <= 20):
                    raise InputError(f"'{w_name}.surfaces' must be a list of 1 to 20 surface objects.")
                bodies_list = _parse_bodies(d["bodies"], f"{w_name}.bodies") if "bodies" in d else []
            surfaces: list[LiftingSurface] = []
            for i, s in enumerate(surfs_in):
                surfaces.extend(parse_surface(s, f"{w_name}.surfaces[{i}]", i))
            ac = Aircraft(
                name=string(d["name"], f"{w_name}.name") if "name" in d else "Aircraft",
                surfaces=surfaces,
                bodies=bodies_list,
                S_ref=_num_key(d, "S_ref_m2", AIRCRAFT_PROPS, w_name),
                b_ref=_num_key(d, "b_ref_m", AIRCRAFT_PROPS, w_name),
                c_ref=_num_key(d, "c_ref_m", AIRCRAFT_PROPS, w_name),
                ref_point=vector3(d["ref_point_m"], f"{w_name}.ref_point_m") if "ref_point_m" in d else None,
            )
        else:
            raise InputError(f"'{w_name}' must be a JSON object, got {type(spec).__name__}.")
    else:
        spec = wing
        w_name = where or "wing"
        if isinstance(spec, Aircraft):
            ac = spec.clone()
        elif isinstance(spec, LiftingSurface):
            ac = Aircraft(name=spec.name, surfaces=[spec.clone()])
        elif isinstance(spec, dict):
            surfaces = parse_surface(spec, w_name, 0)
            ac = Aircraft(name=surfaces[0].name, surfaces=surfaces)
        else:
            raise InputError(f"'{w_name}' must be a JSON object, got {type(spec).__name__}.")
    from ventorum.utils.validation import validate_surface

    for surf in ac.surfaces:
        try:
            validate_surface(surf)
        except ValueError as exc:
            # The package checks raise InputError too: the message gets the
            # name of the tool argument in front, as for every check here.
            raise InputError(f"{w_name}: {exc}") from exc
    names = [surf.name for surf in ac.surfaces]
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        raise InputError(f"{w_name}: surface names must be unique; these names are used more than once: "
                         f"{repeated}. Give each surface its own 'name'.")
    if ac.surfaces:
        ac.compute_reference_values()
    else:
        from ventorum.solvers.panel3d import _body_auto_reference_values

        ac.compute_reference_values(auto=_body_auto_reference_values(ac.bodies))
    return ac


# ═══════════════════════════════════════════════════════════════════════════════
# Flight condition and settings
# ═══════════════════════════════════════════════════════════════════════════════

def isa_density(altitude_m: float) -> float:
    """ISA density [kg/m^3] in the troposphere (altitude below 11 000 m)."""
    return RHO_SL * (1.0 - 2.25577e-5 * altitude_m) ** 4.25588


def parse_condition(spec: Any, *, allow: tuple[str, ...] | None = None, allow_mach: bool = True,
                    where: str = "flight_condition") -> dict[str, Any]:
    """Parse a strict flight-condition object.

    Returns a dict with ``V_inf_m_s``, ``alpha_deg``, ``beta_deg``,
    ``rho_kg_m3``, ``density_source``, ``mach`` and ``h_m`` (None in free air).
    *allow* limits the keys (for example a polar sweep does not take
    ``alpha_deg``).
    Set *allow_mach* to False for the 3D panel tools, which have no
    compressibility correction.
    """
    props = CONDITION_PROPS if allow is None else {k: v for k, v in CONDITION_PROPS.items() if k in allow}
    if not allow_mach:
        props = {k: v for k, v in props.items() if k != "mach"}
        if isinstance(spec, dict) and "mach" in spec:
            raise InputError(f"{where}.mach is not an input for the 3D panel tools: "
                             "the Python 3D panel method has no Prandtl-Glauert correction.")
    d = check_keys({} if spec is None else spec, props, where)
    if "rho_kg_m3" in d and "altitude_m" in d:
        raise InputError(f"{where}: give 'rho_kg_m3' or 'altitude_m', not both.")
    out = {
        "V_inf_m_s": _num_key(d, "V_inf_m_s", CONDITION_PROPS, where, 50.0),
        "alpha_deg": _num_key(d, "alpha_deg", CONDITION_PROPS, where, 5.0),
        "beta_deg": _num_key(d, "beta_deg", CONDITION_PROPS, where, 0.0),
        "h_m": _num_key(d, "h_m", CONDITION_PROPS, where, None),
        "mach": number(d["mach"], f"{where}.mach") if "mach" in d else None,
    }
    if "altitude_m" in d:
        alt = _num_key(d, "altitude_m", CONDITION_PROPS, where)
        out["rho_kg_m3"] = isa_density(alt)
        out["density_source"] = f"ISA at altitude {alt:g} m"
    else:
        out["rho_kg_m3"] = _num_key(d, "rho_kg_m3", CONDITION_PROPS, where, RHO_SL)
        out["density_source"] = "given" if "rho_kg_m3" in d else "default (sea level)"
    return out


def make_flight_condition(c: dict[str, Any], alpha_deg: float | None = None,
                          beta_deg: float | None = None) -> FlightCondition:
    """Build a :class:`FlightCondition` from a parsed condition dict."""
    a = c["alpha_deg"] if alpha_deg is None else alpha_deg
    b = c["beta_deg"] if beta_deg is None else beta_deg
    return FlightCondition(V_inf=c["V_inf_m_s"], alpha=float(np.radians(a)), beta=float(np.radians(b)),
                           rho=c["rho_kg_m3"], h=c["h_m"], mach=c.get("mach"))


def build_flight_condition_from_spec(spec: Any) -> FlightCondition:
    """Build a :class:`FlightCondition` from a strict flight-condition object."""
    return make_flight_condition(parse_condition(spec))


def parse_spacing(value: Any, where: str = "settings") -> str:
    """Check the spanwise spacing name and its aliases as in the Python solver."""
    key = f"{where}.spacing"
    return string(value.lower() if isinstance(value, str) else value, key, SETTINGS_PROPS["spacing"]["enum"])


def parse_settings(spec: Any, where: str = "settings") -> SolverSettings:
    """Parse a strict settings object into :class:`SolverSettings`."""
    d = check_keys({} if spec is None else spec, SETTINGS_PROPS, where)
    if "section_point" in d:
        from ventorum.solvers.linear import LLTSettings

        # The rule applies only to the numerical lifting lines. Refuse it
        # for other solvers instead of ignoring it.
        solver = d.get("solver")
        if solver not in ("linear", "nonlinear"):
            raise InputError(f"'{where}.section_point' applies only to solver 'linear' or 'nonlinear'. "
                             f"Set '{where}.solver' to one of them, or omit section_point.")
        if "fixed_control_points" in d:
            raise InputError(f"'{where}.fixed_control_points' applies only to the vortex lattice. "
                             f"Do not give it with '{where}.section_point'.")
        s = LLTSettings(section_point=string(d["section_point"], f"{where}.section_point",
                                             SETTINGS_PROPS["section_point"]["enum"]))
    elif "fixed_control_points" in d:
        from ventorum.solvers.vlm_settings import VLMSettings

        s = VLMSettings(fixed_control_points=boolean(d["fixed_control_points"], f"{where}.fixed_control_points"))
    else:
        s = SolverSettings()
    if "solver" in d:
        s.solver_type = string(d["solver"], f"{where}.solver", SETTINGS_PROPS["solver"]["enum"])
    if "n_panels" in d:
        s.n_panels = integer(d["n_panels"], f"{where}.n_panels", minimum=4, maximum=400)
    if "spacing" in d:
        s.spacing = parse_spacing(d["spacing"], where)
    if "n_chord" in d:
        if d["n_chord"] is None:
            raise InputError(f"'{where}.n_chord' is null. Omit the key for the automatic value; "
                             "explicit null is refused.")
        s.n_chord = integer(d["n_chord"], f"{where}.n_chord", minimum=1, maximum=64)
    if "wake_alignment" in d:
        s.wake_alignment = string(d["wake_alignment"], f"{where}.wake_alignment",
                                  SETTINGS_PROPS["wake_alignment"]["enum"])
    if "report_condition" in d:
        s.report_condition = boolean(d["report_condition"], f"{where}.report_condition")
    if "asymmetric_seed" in d:
        seed = number(d["asymmetric_seed"], f"{where}.asymmetric_seed", minimum=0.0)
        if seed >= 1.0:
            raise InputError(f"'{where}.asymmetric_seed' must be < 1, got {seed}.")
        if seed != 0.0 and s.solver_type not in ("nonlinear", "vlm", "linear", "auto"):
            raise InputError(
                "asymmetric_seed is supported only by the nonlinear lifting line (solver='nonlinear') "
                "and the V1 lattice coupling (model 'vlm' or 'llt')."
            )
        s.asymmetric_seed = seed
    return s


def parse_detail_level(val: Any) -> str:
    """Check the detail level."""
    return string(val, "detail_level", DETAIL_LEVEL["enum"])


def parse_axes(val: Any) -> str:
    """Check the moment axes. None (omitted) gives the default ``"body"``."""
    if val is None:
        return "body"
    return string(val, "axes", list(AXES_VALUES))


# ═══════════════════════════════════════════════════════════════════════════════
# Tool definitions (JSON schema)
# ═══════════════════════════════════════════════════════════════════════════════

_SURFACE_SCHEMA = {
    "type": "object",
    "properties": SURFACE_PROPS,
    "additionalProperties": False,
    "description": "Give exactly one of 'wing' (one surface) or 'aircraft' (several surfaces, with 'surfaces'). "
                   "One lifting surface. Give span_m or semi_span_m, and chord_m, or root_chord_m with "
                   "tip_chord_m, or sections.",
}
_AIRCRAFT_SCHEMA = {
    "type": "object",
    "properties": AIRCRAFT_PROPS,
    "required": ["surfaces"],
    "additionalProperties": False,
    "description": "Give exactly one of 'wing' (one surface) or 'aircraft' (several surfaces, with 'surfaces'). "
                   "Several lifting surfaces with reference values and a moment reference point.",
}
_PANEL_AIRCRAFT_SCHEMA = {
    "type": "object",
    "properties": {
        **AIRCRAFT_PROPS,
        "surfaces": {
            **AIRCRAFT_PROPS["surfaces"],
            "minItems": 0,
            "description": "Lifting surfaces. The surface with the largest projected planform area is the "
                           "main wing (reference values). Give an empty list (or omit it) when bodies are "
                           "given: a body alone is solved.",
        },
        "bodies": {
            **AIRCRAFT_PROPS["bodies"],
            "description": "Slender bodies for the 3D panel method in free air or above flat ground. A body "
                           "alone (with an empty surfaces list) or clear of every lifting surface is solved. "
                           "Without sideslip, one symmetric mid wing that crosses one body of revolution with "
                           "pointed ends (a wing-body junction) is solved too, up to a body radius of 0.2 of "
                           "the semi-span; each other body that touches or enters a lifting surface is "
                           "refused with the reasons. The body panels count in the mesh and work "
                           "estimates and in the reported component loads.",
        },
    },
    "additionalProperties": False,
    "description": "Give exactly one of 'wing' (one surface) or 'aircraft' (several surfaces, with 'surfaces'). "
                   "Several lifting surfaces with reference values and a moment reference point, with optional "
                   "slender bodies (see 'bodies'). For the 3D panel method, aircraft.surfaces "
                   "may be an empty list (or omitted) when aircraft.bodies is not empty; an aircraft with "
                   "neither surfaces nor bodies is refused.",
}


_ERROR_BARS_AIRCRAFT_SCHEMA = {
    "type": "object",
    "properties": {
        **AIRCRAFT_PROPS,
        "bodies": {
            **AIRCRAFT_PROPS["bodies"],
            "description": "Slender bodies for steady lattice solves in free air or above flat ground. "
                           "Use equal station counts for all arrays and at least one section with "
                           "positive width and height. With method 'panel3d', slender bodies are "
                           "accepted under the 3D panel release rule (clear of every lifting surface, or "
                           "without sideslip one mid wing that crosses one body of revolution, up to "
                           "a body radius of 0.2 of the semi-span), and the body panels of the default "
                           "body mesh are counted per mesh in the study's solved panel counts, mesh "
                           "limit and work estimate.",
        },
    },
    "required": ["surfaces"],
    "additionalProperties": False,
    "description": "Several lifting surfaces with reference values and a moment reference point, with "
                   "optional slender bodies.",
}


def _obj(props: dict[str, Any], desc: str) -> dict[str, Any]:
    return {"type": "object", "properties": props, "additionalProperties": False, "description": desc}


CONDITION_SCHEMA = _obj(CONDITION_PROPS, "Flight condition. All keys are optional.")
_PANEL_CONDITION_SCHEMA = _obj({k: v for k, v in CONDITION_PROPS.items() if k != "mach"},
                             "Flight condition. No Mach input: the Python 3D panel method has no "
                             "Prandtl-Glauert correction.")
_UNSTEADY_CONDITION_SCHEMA = _obj({
    **CONDITION_PROPS,
    "mach": _num("Optional Mach number [-]. Incompressible by default. The Python unsteady solver "
                 f"accepts Mach through {MACH_LIMIT_INCOMPRESSIBLE} and refuses larger values. "
                 "The unsteady model has no compressibility correction.",
                 minimum=0, maximum=MACH_LIMIT_INCOMPRESSIBLE),
}, "Mean flight condition. All keys are optional. The Python unsteady limits apply.")
SETTINGS_SCHEMA = _obj(SETTINGS_PROPS, "Solver settings. All keys are optional.")
_POLAR_CONDITION_SCHEMA = _obj({k: v for k, v in CONDITION_PROPS.items() if k != "alpha_deg"},
                               "Flight condition without alpha_deg (the sweep sets alpha).")

_CANDIDATE_SCHEMA = {
    "type": "object",
    "properties": {
        "wing": _SURFACE_SCHEMA,
        "aircraft": _AIRCRAFT_SCHEMA,
    },
    "additionalProperties": False,
    "description": "Give exactly one of 'wing' (one surface) or 'aircraft' (several surfaces, with 'surfaces').",
}

_AXES_NO_ALL_SCHEMA = {
    "type": "string",
    "enum": ["body", "stability", "wind"],
    "description": "Moment axes: 'body' (default, fixed to the aircraft), 'stability' (turned by "
                   "alpha about y) or 'wind' (turned by beta about z, x along the free stream). "
                   "'all' is refused. CL, CD and CY are relative to the free stream in every set.",
}

#: Section properties of the layer-2 input uncertainties (agent units).
INPUT_UNCERTAINTY_SECTION_PROPS: dict[str, dict[str, Any]] = {
    "a0_per_rad": _num("Standard uncertainty of the section lift-curve slope [1/rad].", minimum=0),
    "alpha_L0_deg": _num("Standard uncertainty of the section zero-lift angle [deg].", minimum=0),
    "Cd0": _num("Standard uncertainty of the section profile drag coefficient [-].", minimum=0),
    "Cm0": _num("Standard uncertainty of the section pitching moment coefficient [-].", minimum=0),
}

#: Flow inputs of the layer-2 input uncertainties (agent units).
INPUT_UNCERTAINTY_FLOW_PROPS: dict[str, dict[str, Any]] = {
    "alpha_deg": _num("Standard uncertainty of the angle of attack [deg].", minimum=0),
    "beta_deg": _num("Standard uncertainty of the sideslip angle [deg].", minimum=0),
    "phi_deg": _num("Standard uncertainty of the bank angle [deg].", minimum=0),
    "V_inf_m_s": _num("Standard uncertainty of the free-stream speed [m/s].", minimum=0),
    "rho_kg_m3": _num("Standard uncertainty of the air density [kg/m^3].", minimum=0),
    "h_m": _num("Standard uncertainty of the height above the ground [m]. Ground effect only.", minimum=0),
}

INPUT_UNCERTAINTIES_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": "Layer-2 standard uncertainties (one standard deviation, never negative). Flow inputs "
                   "and, in 'sections', the linear section data per surface name (fully correlated along "
                   "the span). The layer-2 bars are combined with the numerical bars by root sum of squares.",
    "properties": {
        **INPUT_UNCERTAINTY_FLOW_PROPS,
        "sections": {
            "type": "object",
            "description": "Section uncertainties keyed by surface name.",
            "additionalProperties": {
                "type": "object",
                "properties": INPUT_UNCERTAINTY_SECTION_PROPS,
                "additionalProperties": False,
            },
        },
    },
    "additionalProperties": False,
}

PANEL_SETTINGS_PROPS: dict[str, dict[str, Any]] = {
    "n_chord": _int("Chordwise panels per surface [-]. Default 40.", minimum=4, maximum=200),
    "n_panels": _int("Spanwise panels per semi-span [-]. Default 80.", minimum=4, maximum=400),
    "spacing": SETTINGS_PROPS["spacing"],
    "panel_kutta": {
        "type": "string",
        "enum": ["morino", "pressure"],
        "description": "Kutta condition. Use 'morino' (default) or 'pressure' for the iterative pressure condition.",
    },
    "panel_backend": {
        "type": "string",
        "enum": ["auto", "numpy", "numba", "tenuon", "gpu"],
        "description": "Kernel backend. Default 'auto'.",
    },
    "panel_ground_solver": {
        "type": "string",
        "enum": ["auto", "direct", "krylov"],
        "description": "Ground linear solver: 'auto' (default), 'direct' or 'krylov'.",
    },
    "panel_cache": {
        "type": "boolean",
        "description": "True (default) to cache factorized systems and meshes.",
    },
    "panel_body_n_rings": _int("Axial panel intervals of the mesh of each body [-]. Default 32. One body mesh has at "
                               "most 2000 panels. Not used without bodies.", minimum=4, maximum=200),
    "panel_body_n_circ": _int("Panels around each body [-]. Default 32. Give an even number, and a multiple of 4 for a "
                              "wing on a body. Not used without bodies.", minimum=16, maximum=200),
}

PANEL_SETTINGS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": "Solver settings for the 3D panel method.",
    "properties": PANEL_SETTINGS_PROPS,
    "additionalProperties": False,
}

_PANEL_MARCH_PROPS = {
    "panel_backend": {**PANEL_SETTINGS_PROPS["panel_backend"],
                      "description": "Use 'auto' (default) to select the CPU or GPU. Choose 'numpy' or 'numba' "
                                     "for the CPU or 'gpu' for CUDA. The notes explain any CPU fallback."},
    "panel_kutta": PANEL_SETTINGS_PROPS["panel_kutta"],
    "panel_chord_spacing": {"type": "string", "enum": ["cosine", "uniform"],
                            "description": "Chordwise panel spacing. Default 'cosine'."},
    "panel_wake_length_m": _num("Length of the steady panel wake [m].", exclusiveMinimum=0),
    "panel_gust_froude_krylov": {
        "type": "boolean",
        "description": "True adds the Froude-Krylov load of a uniform gust to the panel march. "
                       "False (default) keeps the previous results.",
    },
}
_MARCH_SETTINGS_SCHEMA = _obj({
    **{key: prop for key, prop in SETTINGS_PROPS.items() if key != "section_point"},
    **_PANEL_MARCH_PROPS,
    "solver": {"type": "string", "enum": ["auto", "vlm", "panel3d"],
               "description": "Use 'vlm' (default with 'auto') or 'panel3d'. Both support the CPU and GPU."},
    "n_chord": _int("Chordwise count before scaling. Use 1 to 64 for VLM or 4 to 200 for panel3d (default 20).",
                    minimum=1, maximum=200),
}, "Time march settings. Only panel3d accepts panel_* keys. Only VLM accepts fixed_control_points "
   "and report_condition. Use shape for the panel airfoil. Panel runs are inviscid. Omit mach, profile_drag, "
   "polars and dynamic_stall. For pressure Kutta, check trust_notes for convergence and the edge pressure jump.")
_MARCH_RESOLUTION = _num("Positive factor for the panel chord count [-]. The default step scales inversely.",
                         exclusiveMinimum=0, default=1.0)
_MARCH_DT = _num("Time step [s]. Divide the mean trailing-edge panel length (VLM) or mean chordwise "
                 "panel length (panel3d) [m] by the speed [m/s] for the default.", exclusiveMinimum=0)


def parse_march_settings(spec: Any) -> SolverSettings:
    """Parse the solver settings of the time-domain tools only."""
    if not isinstance(spec, dict) or spec.get("solver") != "panel3d":
        s = parse_settings(spec)
        if s.solver_type not in ("vlm", "auto"):
            raise InputError("Use solver 'vlm', 'auto' or 'panel3d' for a time march.")
        return s
    shared = ("spacing", "n_panels", "wake_alignment")
    d = check_keys(spec, ["solver", "n_chord", *shared, *_PANEL_MARCH_PROPS], "settings")
    s = parse_settings({key: d[key] for key in shared if key in d})
    s.solver_type = "panel3d"
    if "n_chord" in d:
        s.n_chord = integer(d["n_chord"], "settings.n_chord", minimum=4, maximum=200)
    for key in ("panel_backend", "panel_kutta", "panel_chord_spacing"):
        if key in d:
            setattr(s, key, string(d[key], f"settings.{key}", _PANEL_MARCH_PROPS[key]["enum"]))
    if "panel_wake_length_m" in d:
        s.panel_wake_length = number(d["panel_wake_length_m"], "settings.panel_wake_length_m", exclusive_min=0)
    if "panel_gust_froude_krylov" in d:
        s.panel_gust_froude_krylov = boolean(d["panel_gust_froude_krylov"], "settings.panel_gust_froude_krylov")
    return s


# The error-bar study has a separate panel_settings argument. It uses the automatic spacing.
PANEL_BAR_SETTINGS_PROPS = {
    **{key: prop for key, prop in PANEL_SETTINGS_PROPS.items() if key != "spacing"},
    "panel_kutta": {"type": "string", "enum": ["morino"], "description": "The study uses the Morino Kutta condition."},
}

_WAVEFORM_OBJECT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": (
        "Time waveform in the unit of the axis: 'harmonic' (amplitude, frequency_hz, optional "
        "phase_deg, offset), 'step' (amplitude, optional t_start_s, offset), 'ramp' (amplitude, "
        "duration_s, optional t_start_s, offset), or 'samples' (values: explicit array of length "
        "n_steps + 1). The parser also accepts a bare array of n_steps + 1 numbers in the same unit."
    ),
    "properties": {
        "kind": {
            "type": "string",
            "enum": ["harmonic", "step", "ramp", "samples"],
            "description": "Waveform kind.",
        },
        "values": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 2,
            "description": "Explicit samples of length n_steps + 1 for kind='samples'.",
        },
        "amplitude": _num("Waveform amplitude in the unit of the axis (m for translations, deg for angles)."),
        "frequency_hz": _num("Oscillation frequency [Hz] for kind='harmonic'.", exclusiveMinimum=0),
        "phase_deg": _num("Phase angle [deg] for kind='harmonic'. Default 0."),
        "t_start_s": _num("Start time [s] for kind='step' or 'ramp'. Default 0.", minimum=0),
        "duration_s": _num("Ramp duration [s] for kind='ramp'.", exclusiveMinimum=0),
        "offset": _num("Constant offset in the unit of the axis. Default 0."),
    },
    "required": ["kind"],
    "additionalProperties": False,
}

# One object schema (no anyOf with an object option): some agent clients cannot read an anyOf
# that mixes an array and an object, so explicit samples use kind='samples' with 'values'.
_WAVEFORM_SCHEMA: dict[str, Any] = _WAVEFORM_OBJECT_SCHEMA

_MOTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": (
        "Prescribed six-axis rigid-body motion of ref_point: translations x_m, y_m, z_m [m] "
        "along mean-flight axes and rotations roll_deg, pitch_deg, yaw_deg [deg] (3-2-1 sequence, "
        "AVL signs). Each axis takes a waveform object or a bare array of n_steps + 1 samples."
    ),
    "properties": {
        "x_m": _WAVEFORM_SCHEMA,
        "y_m": _WAVEFORM_SCHEMA,
        "z_m": _WAVEFORM_SCHEMA,
        "roll_deg": _WAVEFORM_SCHEMA,
        "pitch_deg": _WAVEFORM_SCHEMA,
        "yaw_deg": _WAVEFORM_SCHEMA,
    },
    "additionalProperties": False,
}

_TIME_CONTROLS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": (
        "Prescribed control-surface deflections [deg], mapping ControlSurface name to a "
        "waveform object or a bare array of n_steps + 1 samples [deg]. "
        "Output histories use controls_rad [rad] and controls_dot_rad_s [rad/s]."
    ),
    "additionalProperties": _WAVEFORM_SCHEMA,
}

_GUST_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": (
        "Named gust or wind-shear field: 'sharp_edged' (amplitude_m_s, optional direction, x_front_m), "
        "'one_minus_cosine' (amplitude_m_s, length_m, optional direction, x_front_m), or "
        "'wind_shear' (profile 'linear' with du_dz_per_s and optional u0_m_s, z_ref_m; or "
        "profile 'logarithmic' with u_ref_m_s, z_ref_m, z0_m; optional horizontal direction)."
    ),
    "properties": {
        "kind": {
            "type": "string",
            "enum": ["sharp_edged", "one_minus_cosine", "wind_shear"],
            "description": "Gust field kind.",
        },
        "direction": {
            "anyOf": [
                {
                    "type": "string",
                    "enum": ["vertical", "head", "side"],
                    "description": "Named gust direction ('vertical', 'head', 'side').",
                },
                _vec3("Unit 3-vector in geometry axes [-]."),
            ],
            "description": "Gust direction ('vertical', 'head', 'side', or a unit 3-vector). "
                           "Default 'vertical' for convected gusts and 'head' for wind_shear.",
        },
        "amplitude_m_s": _num("Gust velocity amplitude [m/s] for sharp_edged or one_minus_cosine."),
        "length_m": _num("Total gust wavelength [m] for one_minus_cosine.", exclusiveMinimum=0),
        "x_front_m": _num("Initial streamwise front position [m] at t = 0. Default 0."),
        "profile": {
            "type": "string",
            "enum": ["linear", "logarithmic"],
            "description": "Height profile kind for wind_shear.",
        },
        "u0_m_s": _num("Wind speed at z_ref_m [m/s] for linear wind_shear. Default 0."),
        "du_dz_per_s": _num("Vertical wind-speed gradient [1/s] for linear wind_shear."),
        "u_ref_m_s": _num("Reference wind speed at z_ref_m [m/s] for logarithmic wind_shear."),
        "z_ref_m": _num("Reference height [m] for wind_shear (default 0 for linear; > z0_m for logarithmic)."),
        "z0_m": _num("Aerodynamic roughness length [m] for logarithmic wind_shear.", exclusiveMinimum=0),
    },
    "required": ["kind"],
    "additionalProperties": False,
}

_MARCH_STORE_SCHEMA = {
    "type": "string",
    "enum": ["loads", "strengths"],
    "default": "loads",
    "description": "Use 'strengths' to add final wake_corners and gamma_bound and gamma_wake (VLM) "
                   "or mu_body, sigma_body, cp and mu_wake (panel3d).",
}

_PROFILE_DRAG_SCHEMA: dict[str, Any] = {
    "type": "boolean",
    "default": False,
    "description": (
        "VLM only. Include section profile drag from airfoil.cd0 and its moment in the march. "
        "In free flight this also applies to the steady imbalance. Default false. "
        "With polars the march always includes their profile drag."
    ),
}

_GOMAN_PARAMS = {
    "tau1": _num("Relaxation time in units of c/(2 V) [-].", minimum=0),
    "tau2": _num("Delay time in units of c/(2 V) [-].", minimum=0),
}

_SHENG_PARAMS = {
    "alpha_ss_deg": _num("Static stall angle from zero lift [deg].", exclusiveMinimum=0),
    "alpha_ds0_deg": _num("Fast ramp intercept from zero lift [deg]. At least alpha_ss_deg.", exclusiveMinimum=0),
    "r0": _num("Reduced pitch rate at the break in the onset fit [rad per semichord travel time].",
               exclusiveMinimum=0),
    "t_alpha": _num("Angle lag in units of c/(2 V) [-].", exclusiveMinimum=0),
    "t_f": _num("Separation lag before onset in units of c/(2 V) [-].", exclusiveMinimum=0),
    "t_v": _num("Time to peak vortex pulse and time scale for loss of attachment in units of c/(2 V) [-].",
                exclusiveMinimum=0),
    "t_vl": _num("Scale of the squared cosine decay in units of c/(2 V) [-]. The decay lasts t_vl / 2.",
                 exclusiveMinimum=0),
    "t_r": _num("Recovery lag in units of c/(2 V) [-].", exclusiveMinimum=0),
    "b1": _num("Vortex normal force gain [-].", minimum=0),
    "b2": _num("Signed moment arm factor [-]. A negative value gives nose-down pitch at positive incidence."),
}

_STALL_PARAMS = {"goman_khrabrov": _GOMAN_PARAMS, "sheng_galbraith_coton": _SHENG_PARAMS}

_MARCH_VISCOUS = {
    "polars": {
        "type": "object",
        "description": (
            "VLM only. One section polar for all strips and cases. Give arrays of equal length "
            "with at least two distinct angles. The march uses the static polar unless you add dynamic_stall."
        ),
        "properties": {
            name: {"type": "array", "items": item, "minItems": 2, "maxItems": MAX_AIRFOIL_INPUT_POINTS}
            for name, item in {
                "alpha_deg": _num("Angle of attack [deg]."),
                "Cl": _num("Lift coefficient [-]."),
                "Cd": _num("Profile drag coefficient [-].", minimum=0),
                "Cm": _num("Pitching moment coefficient about the quarter chord [-]."),
                "Cl_circulation": _num("Circulation lift coefficient [-]. VLM uses it when available."),
            }.items()
        },
        "required": ["alpha_deg", "Cl", "Cd"],
        "additionalProperties": False,
    },
    "dynamic_stall": {
        "type": "object",
        "description": (
            "VLM only. Requires polars. Give {} for Goman-Khrabrov or set model to sheng_galbraith_coton "
            "for a leading-edge vortex. Only Goman-Khrabrov accepts tau1 and tau2. All other constants "
            "require Sheng-Galbraith-Coton. Share the model and constants across all cases."
        ),
        "properties": {
            "model": {"type": "string", "enum": list(_STALL_PARAMS), "default": "goman_khrabrov"},
            **_GOMAN_PARAMS,
            **_SHENG_PARAMS,
        },
        # JSON Schema does not insert defaults. An absent model must
        # take the Goman-Khrabrov branch even when no keys are present.
        "if": {"required": ["model"], "properties": {"model": {"const": "sheng_galbraith_coton"}}},
        "then": {"properties": dict.fromkeys(_GOMAN_PARAMS, False)},
        "else": {"properties": dict.fromkeys(_SHENG_PARAMS, False)},
        "additionalProperties": False,
    },
}


def parse_march_polars(polars: Any, dynamic_stall: Any) -> dict[str, Any]:
    """Convert the shared section data from deg to rad and parse the optional time constants [-]."""
    if polars is None:
        if dynamic_stall is not None:
            raise InputError("'dynamic_stall' requires 'polars'.")
        return {}
    schema = _MARCH_VISCOUS["polars"]
    data = check_keys(polars, schema["properties"], "polars")
    for key in schema["required"]:
        if key not in data:
            raise InputError(f"'polars.{key}' is required.")
    for key, values in data.items():
        prop = schema["properties"][key]
        data[key] = np.asarray(number_list(values, f"polars.{key}", min_len=prop["minItems"],
                                           max_len=prop["maxItems"], **_limits(prop["items"])))
    polar = TabulatedAirfoil(
        alpha=np.radians(data["alpha_deg"]), Cl_data=data["Cl"], Cd_data=data["Cd"],
        Cm_data=data.get("Cm"), Cl_circulation_data=data.get("Cl_circulation"),
    )
    validate_airfoil(polar, "polars")
    options: dict[str, Any] = {"polars": polar}
    if dynamic_stall is not None:
        from ventorum.unsteady.dynamic_stall import GomanKhrabrov, ShengGalbraithCoton

        props = _MARCH_VISCOUS["dynamic_stall"]["properties"]
        params = check_keys(dynamic_stall, props, "dynamic_stall")
        selector = props["model"]
        model = string(params.pop("model", selector["default"]), "dynamic_stall.model", selector["enum"])
        fields = _STALL_PARAMS[model]
        values = {}
        for key, value in params.items():
            if key not in fields:
                required = next(name for name, group in _STALL_PARAMS.items() if key in group)
                raise InputError(f"'dynamic_stall.{key}' requires dynamic_stall.model='{required}'.")
            v = number(value, f"dynamic_stall.{key}", **_limits(fields[key]))
            values[key.removesuffix("_deg")] = math.radians(v) if key.endswith("_deg") else v
        if model == "sheng_galbraith_coton":
            defaults = ShengGalbraithCoton()
            if values.get("alpha_ds0", defaults.alpha_ds0) < values.get("alpha_ss", defaults.alpha_ss):
                raise InputError("dynamic_stall.alpha_ds0_deg must be at least dynamic_stall.alpha_ss_deg [deg].")
            options["dynamic_stall"] = ShengGalbraithCoton(**values)
        else:
            options["dynamic_stall"] = GomanKhrabrov(**values)
    return options


_INITIAL_WAKE_SCHEMA: dict[str, Any] = {
    "type": "string",
    "enum": ["impulsive", "steady"],
    "default": "impulsive",
    "description": (
        "Use 'impulsive' to start with zero wake rows or 'steady' for the mean flow. "
        "VLM uses ceil(L0 / dx_w) rows. The panel method uses one long row."
    ),
}

_INITIAL_WAKE_LENGTH_SCHEMA: dict[str, Any] = _num(
    "Length L0 [m] for initial_wake='steady'. VLM uses max(20 * c_ref, 5 * b_ref) by default. "
    "The panel method uses panel_wake_length_m or 50 times the largest streamwise chord.",
    exclusiveMinimum=0,
)

_FREE_FLIGHT_INERTIA_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": (
        "Inertia tensor about the CG in geometry axes [kg m^2]: diagonal entries xx, yy, "
        "zz (required) and off-diagonal matrix entries xy, xz, yz (default 0). The "
        "tensor must be positive definite."
    ),
    "properties": {
        "xx": _num("Tensor entry I_xx [kg m^2].", exclusiveMinimum=0),
        "yy": _num("Tensor entry I_yy [kg m^2].", exclusiveMinimum=0),
        "zz": _num("Tensor entry I_zz [kg m^2].", exclusiveMinimum=0),
        "xy": _num("Tensor entry I_xy [kg m^2]. Default 0."),
        "xz": _num("Tensor entry I_xz [kg m^2]. Default 0."),
        "yz": _num("Tensor entry I_yz [kg m^2]. Default 0."),
    },
    "required": ["xx", "yy", "zz"],
    "additionalProperties": False,
}

_FREE_FLIGHT_DOFS_SCHEMA: dict[str, Any] = {
    "type": "array",
    "items": {"type": "string", "enum": ["x", "y", "z", "roll", "pitch", "yaw"]},
    "maxItems": 6,
    "description": "Free degrees of freedom. Default: all six.",
}

_FREE_FLIGHT_INITIAL_STATE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": (
        "Initial displacements and rates of the free DOFs (missing entries are zero): "
        "x_m, y_m, z_m [m], roll_deg, pitch_deg, yaw_deg [deg], x_dot_m_s, y_dot_m_s, "
        "z_dot_m_s [m/s], roll_dot_deg_s, pitch_dot_deg_s, yaw_dot_deg_s [deg/s]."
    ),
    "properties": {
        key: _num(f"Initial value of {key}.")
        for key in (
            "x_m", "y_m", "z_m", "roll_deg", "pitch_deg", "yaw_deg",
            "x_dot_m_s", "y_dot_m_s", "z_dot_m_s",
            "roll_dot_deg_s", "pitch_dot_deg_s", "yaw_dot_deg_s",
        )
    },
    "additionalProperties": False,
}

_FREE_FLIGHT_THRUST_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": (
        "Constant thrust in body axes (geometry axes that turn with the body): force_N "
        "[N] and moment_Nm [N m] (default zero), applied at point_m [m] in geometry axes "
        "(default the CG). Minus the body-axes initial imbalance of a first run with "
        "n_steps=1 cancels the load at t = 0 only; it does not trim the steady state."
    ),
    "properties": {
        "force_N": _vec3("Thrust force in body axes [N]."),
        "moment_Nm": _vec3("Thrust moment in body axes [N m]."),
        "point_m": _vec3("Point of the thrust force in geometry axes [m]."),
    },
    "additionalProperties": False,
}

_TIME_RESPONSE_CASE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": (
        "Each time response case can specify motion, controls, gust, profile_drag, "
        "initial_wake and initial_wake_length_m. Shared inputs belong at the top level."
    ),
    "properties": {
        "motion": _MOTION_SCHEMA,
        "controls": _TIME_CONTROLS_SCHEMA,
        "gust": _GUST_SCHEMA,
        "profile_drag": _PROFILE_DRAG_SCHEMA,
        "initial_wake": _INITIAL_WAKE_SCHEMA,
        "initial_wake_length_m": _INITIAL_WAKE_LENGTH_SCHEMA,
    },
    "additionalProperties": False,
}

_FREE_FLIGHT_CASE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": (
        "Each free-flight case can specify dofs, initial_state, motion, controls, "
        "thrust, gust, profile_drag, initial_wake and initial_wake_length_m. Shared inputs "
        "belong at the top level."
    ),
    "properties": {
        "dofs": _FREE_FLIGHT_DOFS_SCHEMA,
        "initial_state": _FREE_FLIGHT_INITIAL_STATE_SCHEMA,
        "motion": {
            **_MOTION_SCHEMA,
            "description": "Prescribed waveforms of the frozen DOFs only. " + _MOTION_SCHEMA["description"],
        },
        "controls": _TIME_CONTROLS_SCHEMA,
        "thrust": _FREE_FLIGHT_THRUST_SCHEMA,
        "gust": _GUST_SCHEMA,
        "profile_drag": _PROFILE_DRAG_SCHEMA,
        "initial_wake": _INITIAL_WAKE_SCHEMA,
        "initial_wake_length_m": _INITIAL_WAKE_LENGTH_SCHEMA,
    },
    "additionalProperties": False,
}

_N_JOBS_SCHEMA: dict[str, Any] = {
    "anyOf": [
        {"type": "integer", "minimum": 1, "maximum": 64},
        {"type": "string", "enum": ["auto"]},
    ],
    "description": "Parallel worker threads on the CPU (ignored on the GPU). Default 'auto'.",
}

AGENT_TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "ventorum_wing_analysis",
        "description": "Aerodynamic coefficients of a wing or a set of surfaces at one flight condition "
                       "(vortex-lattice method by default). Check trust.drag_rating for CDi, CD and L/D. "
                       "Moments are about the moment reference point: "
                       "Cl > 0 right wing down, Cm > 0 nose up, Cn > 0 nose right.",
        "parameters": {
            "type": "object",
            "properties": {
                "wing": _SURFACE_SCHEMA,
                "aircraft": _AIRCRAFT_SCHEMA,
                "flight_condition": CONDITION_SCHEMA,
                "settings": SETTINGS_SCHEMA,
                "detail_level": {**DETAIL_LEVEL, "default": "standard"},
                "axes": {**AXES_SCHEMA, "default": "body"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "ventorum_polar_sweep",
        "description": "Sweep of the angle of attack: CL, CDi, CD, Cm and L/D per angle, the lift slope "
                       "from a linear fit and the maximum L/D. Each row gives trust_score, trust_rating, drag_rating and "
                       "the short labels of its warnings; polar_summary gives the lowest rating "
                       "(trust_rating_lowest), drag_rating_lowest and the warnings of the sweep, each once with the angles "
                       "that have it (at most 6, the rest counted in warnings_not_shown). When every "
                       "angle fails, the top-level error copies the first row's error.",
        "parameters": {
            "type": "object",
            "properties": {
                "wing": _SURFACE_SCHEMA,
                "aircraft": _AIRCRAFT_SCHEMA,
                "alpha_start_deg": _num("First angle of attack [deg].", minimum=-30, maximum=30),
                "alpha_end_deg": _num("Last angle of attack [deg] (>= alpha_start_deg).", minimum=-30, maximum=30),
                "alpha_step_deg": _num(f"Step [deg], at least {MIN_ALPHA_STEP_DEG}. At most 61 angles.",
                                       minimum=MIN_ALPHA_STEP_DEG, maximum=30),
                "flight_condition": _POLAR_CONDITION_SCHEMA,
                "settings": SETTINGS_SCHEMA,
                "detail_level": {**DETAIL_LEVEL, "default": "standard"},
                "axes": {**AXES_SCHEMA, "default": "body"},
                "hysteresis": {
                    "type": "boolean", "default": False,
                    "description": "Run the nonlinear lifting-line hysteresis sweep and report the down "
                                   "branch in each row (hysteresis: other_CL, differ, differing_deg). "
                                   "Only solver 'nonlinear' supports it.",
                },
            },
            "required": ["alpha_start_deg", "alpha_end_deg", "alpha_step_deg"],
            "additionalProperties": False,
        },
    },
    {
        "name": "ventorum_ground_effect",
        "description": "Ground effect at a list of heights compared with free air, with the same "
                       "chordwise mesh for all cases. Reports ground strikes per height, the bank angle "
                       "for a wingtip strike and the Irodov height-pitch stability margin at each valid "
                       "height (valid when ref_point_m is the centre of gravity). The margin uses local "
                       "derivatives with a small step (height_derivatives, 9 solves per height), so the "
                       "spacing of heights_m does not change it; when the work budget is short, only the "
                       "lowest valid height gets a margin (irodov.computed_at). Each row carries "
                       "trust_score, trust_rating, drag_rating, warnings and converged. The summary gives "
                       "drag_rating_lowest for the aerodynamic rows and the lowest overall rating "
                       "including the Irodov cases. Each Irodov row gives trust_score, trust_rating "
                       "and stepped_trust_min (null when no stepped case has lower trust than its base); "
                       "irodov.trust_rating is the rating of the margin at irodov.headline_h_m; "
                       "irodov.notes names each lower-trust step. The solvers 'linear' and 'nonlinear' do "
                       "not model the shift of the lift with the height: their Irodov rows are rated "
                       "UNRELIABLE, and the summary does not include this rating. Use 'vlm' for the margin. "
                       "Two heights closer than "
                       "1e-6 * c_ref are refused. Fourier solver and wake_alignment 'body' are not allowed.",
        "parameters": {
            "type": "object",
            "properties": {
                "wing": _SURFACE_SCHEMA,
                "aircraft": _AIRCRAFT_SCHEMA,
                "heights_m": {"type": "array", "items": {"type": "number", "exclusiveMinimum": 0},
                              "minItems": 1, "maxItems": 20,
                              "description": "Heights above the ground [m] of the point that height_ref "
                                             "selects. Metres, not h/b or h/c."},
                "alpha_deg": _num("Angle of attack = pitch attitude to the ground [deg]. Default 5.",
                                  minimum=-30, maximum=30),
                "phi_deg": _num("Bank angle [deg], positive = right wing down. Default 0.",
                                minimum=-60, maximum=60),
                "beta_deg": _num("Sideslip [deg]. Default 0.", minimum=-30, maximum=30),
                "height_ref": {"type": "string", "enum": ["ref", "min", "qc", "te"],
                               "description": "Point whose height is heights_m: 'ref' (default) the moment "
                                              "reference point, 'min' the lowest point of the geometry, "
                                              "'qc' / 'te' the root quarter chord / trailing edge of the "
                                              "main wing."},
                "V_inf_m_s": _num("Free-stream speed [m/s]. Default 50.", minimum=MIN_SPEED_M_S, maximum=340),
                "rho_kg_m3": _num("Air density [kg/m^3]. Default 1.225 (RHO_SL).", exclusiveMinimum=0, maximum=2),
                "ref_point_m": _vec3("Moment reference point [x, y, z] in metres. Default: the aircraft "
                                     "ref_point_m, else [0, 0, 0]."),
                "settings": SETTINGS_SCHEMA,
                "detail_level": {**DETAIL_LEVEL, "default": "standard"},
                "axes": {**AXES_SCHEMA, "default": "body"},
            },
            "required": ["heights_m"],
            "additionalProperties": False,
        },
    },
    {
        "name": "ventorum_stability_derivatives",
        "description": "Static stability derivatives by central differences (alpha +/- 0.5 deg, beta "
                       "+/- 1 deg) about the centre of gravity: CL_alpha, Cm_alpha, neutral point, static "
                       "margin, Cl_beta, Cn_beta, CY_beta. With flight_condition.h_m the derivatives are "
                       "in ground effect at constant height, and the tool also computes the Irodov "
                       "height-pitch margin (irodov, 9 more solves): near the ground the pitch verdict is "
                       "the Irodov margin, because the static margin alone is not the static stability "
                       "criterion. irodov.trust_rating is the trust rating of the margin. The solvers "
                       "'linear' and 'nonlinear' do not model the shift of the lift with the height: their "
                       "Irodov margin is rated UNRELIABLE. Use 'vlm' for it. "
                       "Every detail level gives the trust rating and the warnings.",
        "parameters": {
            "type": "object",
            "properties": {
                "wing": _SURFACE_SCHEMA,
                "aircraft": _AIRCRAFT_SCHEMA,
                "flight_condition": CONDITION_SCHEMA,
                "x_cg_m": _num("Centre of gravity x position [m], geometry axes (x aft). The moment "
                               "reference is [x_cg_m, y_ref, z_ref], with y_ref and z_ref from the aircraft "
                               "ref_point_m. Default: the aircraft ref_point_m x, else 0."),
                "settings": SETTINGS_SCHEMA,
                "detail_level": {**DETAIL_LEVEL, "default": "standard"},
                "axes": {**AXES_SCHEMA, "default": "body",
                         "description": "Moment axes: 'body' (default, fixed to the aircraft), 'stability' "
                                        "(turned by alpha about y) or 'wind' (turned by beta about z, x along "
                                        "the free stream). 'all' returns the three sets. The point moments "
                                        "and the moment derivatives (Cm_alpha, Cl_beta, Cn_beta) use the "
                                        "selected axes; the derivatives are taken in the axes of the "
                                        "reference condition, held fixed while alpha and beta change. CL, "
                                        "CD and CY are relative to the free stream in every set. The static "
                                        "margin and the neutral point use the body-axis Cm_alpha."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "ventorum_batch_evaluate",
        "description": "Analyse several candidate geometries at one flight condition and rank them. "
                       "Each ranking gives drag_rating for CDi, CD and L/D. "
                       "Candidates with invalid input are listed with their error.",
        "parameters": {
            "type": "object",
            "properties": {
                "candidates": {"type": "array", "items": _CANDIDATE_SCHEMA, "minItems": 1, "maxItems": 50,
                               "description": "Candidate geometries: array of objects, each with exactly one "
                                              "of 'wing' or 'aircraft'. Use 'name' to label them."},
                "flight_condition": CONDITION_SCHEMA,
                "objective": {"type": "string", "enum": ["max_L_over_D", "min_CDi", "max_CL"],
                              "description": "Ranking objective. Default max_L_over_D (uses CD with "
                                             "profile drag when the airfoils give cd0, else CDi)."},
                "settings": SETTINGS_SCHEMA,
                "n_jobs": {"anyOf": [{"type": "integer", "minimum": 1, "maximum": 64},
                                        {"type": "string", "enum": ["auto"]}],
                              "description": "Parallel threads. Default 'auto'."},
                "axes": {**AXES_SCHEMA, "default": "body"},
            },
            "required": ["candidates"],
            "additionalProperties": False,
        },
    },
    {
        "name": "ventorum_mesh_convergence",
        "description": "Spanwise mesh convergence study against a fine reference mesh. Gives the "
                       "smallest mesh within the tolerance and a recommended mesh. When no level meets "
                       "the tolerance it reports converged false with no recommended mesh and no "
                       "scaling guideline. Each level "
                       "reports n_panels and panels_solved. alpha_tested_deg lists the angles that "
                       "were really solved: exactly the requested alpha_sweep_deg angles, plus the "
                       "condition alpha when a single requested angle differs from it.",
        "parameters": {
            "type": "object",
            "properties": {
                "wing": _SURFACE_SCHEMA,
                "aircraft": _AIRCRAFT_SCHEMA,
                "flight_condition": CONDITION_SCHEMA,
                "tolerance_pct": _num("Allowed error against the reference [%]. Default 0.5.",
                                      exclusiveMinimum=0, maximum=50),
                "target_metric": {"type": "string", "enum": ["both", "CL", "CDi", "circulation"],
                                  "description": "Quantity for convergence. Default 'both' (CL and CDi)."},
                "panel_counts": {"type": "array", "items": {"type": "integer", "minimum": 4, "maximum": 400},
                                 "minItems": 2, "maxItems": 12,
                                 "description": "Spanwise panels per semi-span to test. Default "
                                                "10, 15, 20, 30, 40, 60, 80."},
                "spacing_schemes": {"type": "array", "minItems": 1, "maxItems": 5,
                                    "items": {"type": "string",
                                              "enum": ["auto", "half-cosine", "cosine", "uniform", "root"]},
                                    "description": "Spanwise spacings to test. Default auto, half-cosine, "
                                                   "cosine, uniform."},
                "alpha_sweep_deg": {"type": "array", "items": {"type": "number", "minimum": -30, "maximum": 30},
                                    "minItems": 1, "maxItems": 15,
                                    "description": "Optional angles of attack [deg] at which the mesh "
                                                   "must also converge."},
                "ref_n_panels": _int("Panels per semi-span of the reference mesh. Default 160. Must be "
                                     "larger than all panel_counts.", minimum=20, maximum=400),
                "solver": SETTINGS_PROPS["solver"],
                "detail_level": {**DETAIL_LEVEL, "default": "standard"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "ventorum_undeformed_nodes",
        "description": "Strip-edge stations and undeformed lattice nodes of each surface: the eta stations "
                       "[-] and the leading-edge and trailing-edge node coordinates [m] of the mesh that "
                       "the solver builds with these settings. Use them to build node_displacements. "
                       "The Fourier solver has no lattice nodes and is refused with invalid_method. "
                       "No solve runs, so the work budget does not apply.",
        "parameters": {
            "type": "object",
            "properties": {
                "wing": _SURFACE_SCHEMA,
                "aircraft": _AIRCRAFT_SCHEMA,
                "settings": SETTINGS_SCHEMA,
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "ventorum_trim",
        "description": "Trim an aircraft with Newton's method (Etkin and Reid; Dennis and Schnabel): the "
                       "angle of attack [deg] and the control deflections [deg] for a target lift "
                       "coefficient [-] with zero aerodynamic moments. A target that is not reached is "
                       "not an error: the payload gives trim_status and trimmed false. The solves run on "
                       "the selected device; the payload states the device and the precision. "
                       "deflections_deg gives shared settings by name. For different settings of one "
                       "name, surface_deflections gives the surface, control_index (zero-based index "
                       "in the controls of that surface), control and deflection_deg.",
        "parameters": {
            "type": "object",
            "properties": {
                "wing": _SURFACE_SCHEMA,
                "aircraft": _AIRCRAFT_SCHEMA,
                "CL_target": _num("Target lift coefficient [-]. Range -3 to 5.", minimum=-3, maximum=5),
                "pitch_control": {"type": "string",
                                  "description": "Name of the pitch control (string, must match a name of "
                                                 "the controls of the wing)."},
                "roll_control": {"type": "string",
                                 "description": "Name of the roll control (string, must match a name of "
                                                "the controls). Optional. Give both roll_control and "
                                                "yaw_control, or neither (lateral trim)."},
                "yaw_control": {"type": "string",
                                "description": "Name of the yaw control (string, must match a name of "
                                               "the controls). Optional. Give both roll_control and "
                                               "yaw_control, or neither (lateral trim)."},
                "flight_condition": CONDITION_SCHEMA,
                "alpha_bounds_deg": {"type": "array",
                                     "items": {"type": "number", "minimum": -30, "maximum": 30},
                                     "minItems": 2, "maxItems": 2,
                                     "description": "Lower and upper bounds of the angle of attack [deg]. "
                                                    "Must increase. Default [-10, 20]."},
                "max_iterations": _int("Maximum Newton iterations [-] (integer), the total over all "
                                       "passes (a trim in ground effect with the automatic n_chord "
                                       "can do up to 3 passes). Range 1 to 50. Default 20.",
                                       minimum=1, maximum=50),
                "settings": SETTINGS_SCHEMA,
                "detail_level": {**DETAIL_LEVEL, "default": "standard"},
                "axes": {**AXES_SCHEMA, "default": "body"},
            },
            "required": ["CL_target", "pitch_control"],
            "additionalProperties": False,
        },
    },
    {
        "name": "ventorum_error_bars",
        "description": "Layer-1 numerical error bars of the six force and moment coefficients from three "
                       "spanwise mesh levels (Grid Convergence Index, Roache; observed order, Celik et al.). "
                       "The user mesh is the fine level. With input_uncertainties, layer-2 input uncertainty "
                       "is combined by root sum of squares. n_panels below 16 is refused. With method "
                       "'panel3d', the 3D panel method gives the mesh error estimate of the user mesh (the "
                       "coarsest level) from a chordwise and a spanwise refinement (3 levels each, ratio 1.5, "
                       "5 solved meshes); CD is the Trefftz-plane CDi. Only the mesh part is given: the "
                       "model-form error is not implemented. The panel study counts N^3 / 3 operations per "
                       f"mesh against the budget {int(MAX_PANEL_CALL_WORK):.0e} operations, and each mesh "
                       f"against the limit {MAX_PANEL_PANELS} half-mesh panels. With method 'panel3d', "
                       "slender bodies in aircraft.bodies are accepted under the 3D panel release rule "
                       "and their body panels are counted per mesh in the study. The study does not refine the "
                       "body mesh, so the bars do not include its error.",
        "parameters": {
            "type": "object",
            "properties": {
                "wing": _SURFACE_SCHEMA,
                "aircraft": _ERROR_BARS_AIRCRAFT_SCHEMA,
                "flight_condition": CONDITION_SCHEMA,
                "settings": SETTINGS_SCHEMA,
                "axes": {**_AXES_NO_ALL_SCHEMA, "default": "body"},
                "detail_level": {**DETAIL_LEVEL, "default": "standard"},
                "input_uncertainties": INPUT_UNCERTAINTIES_SCHEMA,
                "method": {
                    "type": "string",
                    "enum": ["lattice", "panel3d"],
                    "default": "lattice",
                    "description": "Solver family. 'lattice' (default): the lattice solvers with 'settings'. "
                                   "'panel3d': the 3D panel method with 'panel_settings'; 'settings' and "
                                   "'input_uncertainties' are refused.",
                },
                "panel_settings": {
                    **PANEL_SETTINGS_SCHEMA,
                    "properties": PANEL_BAR_SETTINGS_PROPS,
                    "description": "Solver settings for the 3D panel method (only with method 'panel3d'). "
                                   "n_chord and n_panels give the user mesh, the coarsest level of the study.",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "ventorum_derivative_matrix",
        "description": "Full aerodynamic derivative matrix of one flight state: sensitivity of the six "
                       "force and moment coefficients (CL, CD, CY, Cl, Cm, Cn) to static variables (alpha, "
                       "beta, and in ground effect phi and h/c), control deflections, and body rates "
                       "(p_hat, q_hat, r_hat). With the height group, diagnostics.irodov gives the Irodov "
                       "height-pitch margin and its trust_rating.",
        "parameters": {
            "type": "object",
            "properties": {
                "wing": _SURFACE_SCHEMA,
                "aircraft": _AIRCRAFT_SCHEMA,
                "flight_condition": CONDITION_SCHEMA,
                "settings": SETTINGS_SCHEMA,
                "groups": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["static", "control", "rate", "height"]},
                    "description": "Derivative groups to include. Default ['static', 'control', 'rate']. "
                                   "In ground effect, 'height' is added by default.",
                },
                "controls": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of control names to differentiate. Default: all controls.",
                },
                "axes": {**AXES_SCHEMA, "default": "body"},
                "x_cg_m": _num("Centre of gravity x position [m], geometry axes (x aft). The moment "
                               "reference is [x_cg_m, y_ref, z_ref], with y_ref and z_ref from the aircraft "
                               "ref_point_m. Default: the aircraft ref_point_m x, else 0."),
                "detail_level": {**DETAIL_LEVEL, "default": "standard"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "ventorum_machine_capabilities",
        "description": "Hardware capabilities of this machine: public hardware data (never a machine "
                       "identifier or a fingerprint), available kernel backends, Cython thread mode, "
                       "torch device, detected GPUs, GPU pipeline availability, reason, device and precision. "
                       "Reports the active profile status and Ventorum version and warns of a newer file. "
                       "Takes no input.",
        "parameters": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "ventorum_tune_machine",
        "description": "Measure this machine and write its tuning profile (same result as ventorum-tune). "
                       "The tool is outside the work budget. Tuning blocks the agent server. A full run "
                       "takes many minutes (more than ten on the reference machine). A quick run is shorter. "
                       "Unset VENTORUM_DISABLE_AUTOTUNE before tuning. Tuning changes the speed. With float32, "
                       "the GPU results agree with the float64 results of the CPU within the parity tolerance of "
                       "the GPU tests, 2e-5 relative.",
        "parameters": {
            "type": "object",
            "properties": {
                "quick": {"type": "boolean", "default": True,
                          "description": "Skip the large cases. Default true."},
                "save": {"type": "boolean", "default": True,
                         "description": "Write the profile to the user configuration folder. "
                                        "Return only the file name in profile_path. Default true."},
                "max_threads": {"type": "integer", "minimum": 1,
                                "description": "Limit tuning to this many CPU threads. Omit it to use the "
                                               "CPU budget of the process. The limit applies only to the "
                                               "tuning run."},
                "no_gpu": {"type": "boolean", "default": False,
                           "description": "Run only CPU workloads. The GPU name stays in the machine "
                                          "fingerprint. Default false."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "ventorum_airfoil_geometry",
        "description": "Normalized geometry, thickness, camber, trailing-edge gap and defects of an "
                       "airfoil section (NACA designation or coordinate text in Selig or Lednicer format). "
                       "max_camber is signed: a peak below the chord line gives a negative value.",
        "parameters": {
            "type": "object",
            "properties": AIRFOIL_GEOMETRY_PROPS,
            "required": ["section"],
            "additionalProperties": False,
        },
    },
    {
        "name": "ventorum_airfoil_polar",
        "description": "Lift, drag and pitching moment polar of an airfoil section (ventorum2d viscous "
                       "panel solver, also in ground effect, or the XFOIL of the server), with transition "
                       f"positions and convergence status. At most {MAX_AIRFOIL_SOLVES} angles. "
                       f"Ventorum-2D allows {int(MAX_AIRFOIL_CALL_WORK)} dense LU work units per call "
                       "including retries and continuation. XFOIL allows angles x max_iter x n_panels^2 "
                       f"up to {int(MAX_CALL_WORK)} work units per call.",
        "parameters": {
            "type": "object",
            "properties": AIRFOIL_POLAR_PROPS,
            "required": ["section", "Re"],
            "additionalProperties": False,
        },
    },
    {
        "name": "ventorum_panel_analysis",
        "description": "Aerodynamic analysis with the 3D source-doublet potential-flow panel method "
                       "(Ventorum-3DP, Morino or pressure Kutta condition). Computes CL, CD (the Trefftz-plane CDi, "
                       "no profile drag), CD_pressure (the surface pressure integral), L_over_D = CL/CD, "
                       "CY, Cl, Cm and Cn, the trust score, and the execution dispatch record. "
                       "Check trust.drag_rating for CDi, CD and L/D. Ground effect "
                       "is supported through flight_condition.h_m. Slender bodies are accepted in "
                       "aircraft.bodies alone or clear of every lifting surface; give aircraft.surfaces as an "
                       "empty list (or omit it) for a body alone. Without sideslip, one mid wing that crosses "
                       "one body of revolution (a wing-body junction) is solved in free air and in ground "
                       "effect, up to a body radius of 0.2 of the semi-span; each other contact is refused "
                       "with the reasons. An "
                       "aircraft with neither surfaces nor bodies is refused. When the default mesh of a body has "
                       "more than 2000 panels and settings gives no body counts, the call uses counts that fit, and "
                       "a note gives them. The body panels count in the "
                       "N^3 / 3 work estimate and the mesh limit, and component_loads gives the force, the "
                       "moment and the coefficients of each surface and body. Factorization work is N^3 / 3 operations "
                       f"for N solved panels (the full mesh with sideslip or an asymmetric surface). Refuses "
                       f"meshes above {MAX_PANEL_PANELS} half-mesh panels "
                       f"and calls above {int(MAX_PANEL_CALL_WORK):.0e} operations. Control surfaces are refused.",
        "parameters": {
            "type": "object",
            "properties": {
                "wing": _SURFACE_SCHEMA,
                "aircraft": _PANEL_AIRCRAFT_SCHEMA,
                "flight_condition": _PANEL_CONDITION_SCHEMA,
                "n_chord": _int("Chordwise panel count per surface [-]. Default 40.", minimum=4, maximum=200),
                "n_span": _int("Spanwise panels per semi-span [-]. Default 80.", minimum=4, maximum=400),
                "cp": {
                    "type": "boolean",
                    "description": "True to include the panel pressure coefficients Cp and centroids in the result. Default false.",
                },
                "return_mesh": {
                    "type": "boolean", "default": False,
                    "description": "Return mesh.nodes_m [x, y, z] in metres and mesh.panels with four "
                                   "zero-based node indices per solved panel, in Cp order.",
                },
                "settings": PANEL_SETTINGS_SCHEMA,
                "detail_level": {**DETAIL_LEVEL, "default": "standard"},
                "axes": {**AXES_SCHEMA, "default": "body"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "ventorum_dynamic_derivatives",
        "description": (
            "Unsteady (frequency-dependent) longitudinal dynamic derivatives from the harmonic "
            "vortex-ring lattice solver, in free air or in flat-ground effect. Returns k -> 0 limits "
            "and per-k equivalent derivatives (C_alpha, C_q, C_alpha_dot, C_h, C_h_dot and the "
            "ground part C_h_dot_ground = C_h_dot + C_alpha) for CL, CD, CY, Cl, Cm and Cn, "
            "complex responses H_theta, H_z and H_pureq, mean state (CL0, Cm0), mesh sizes and "
            "trust notes. With 'controls', also the harmonic control-surface mode: C_delta_<name> "
            "and C_delta_dot_<name> per control and the complex responses H_delta. "
            "Vortex-lattice solver only; incompressible by default. Optional mach follows the Python "
            f"unsteady limit (Mach <= {MACH_LIMIT_INCOMPRESSIBLE}), with no unsteady compressibility correction."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "wing": _SURFACE_SCHEMA,
                "aircraft": _AIRCRAFT_SCHEMA,
                "flight_condition": _UNSTEADY_CONDITION_SCHEMA,
                "x_cg_m": {
                    "type": "number",
                    "description": (
                        "Centre of gravity x position [m], geometry axes (x aft). The moment "
                        "reference is [x_cg_m, y_ref, z_ref], with y_ref and z_ref from the aircraft "
                        "ref_point_m. Default: the aircraft ref_point_m x, else 0."
                    ),
                },
                "k": {
                    "type": "array",
                    "items": {"type": "number", "minimum": 0.0},
                    "minItems": 1,
                    "maxItems": 50,
                    "description": (
                        "Reduced frequencies k = omega c_ref / (2 V_inf) [-], all finite and >= 0. "
                        "Default [0.0]."
                    ),
                },
                "wake_chords": {
                    "type": "number",
                    "exclusiveMinimum": 0.0,
                    "maximum": 100.0,
                    "description": "Discrete wake length in reference chords [-]. Default 5.0.",
                },
                "controls": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 20,
                    "description": (
                        "Control-surface names for the harmonic control mode: the flap rings rotate "
                        "about the hinge line. Gives C_delta_<name> [1/rad] and C_delta_dot_<name> "
                        "[1/rad] per unit delta_dot c_ref / (2 V_inf). Default: none."
                    ),
                },
                "settings": SETTINGS_SCHEMA,
                "detail_level": {**DETAIL_LEVEL, "default": "standard"},
                "axes": {
                    "type": "string",
                    "enum": ["body", "stability"],
                    "default": "body",
                    "description": (
                        "Moment axes of the mean state: 'body' (default) or 'stability'. Forces "
                        "CL, CD and CY are relative to the free stream."
                    ),
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "ventorum_time_response",
        "description": (
            "Time-domain aerodynamic response from the prescribed-wake lattice or panel method, "
            "in free air or flat-ground effect. Returns gust_velocity_m_s [m/s] and peak_local_mach_time_s [s]. "
            "Supports six-axis rigid-body motion, moving control "
            "surfaces and convected gusts or horizontal wind shear. Give exactly one of t_end_s or "
            "n_steps. Use initial_wake='steady' to start from the mean flow. "
            "The work budget counts wake and body influences and dense solves. "
            "Choose settings.solver='panel3d' for the panel method. Both methods run on the CPU or GPU."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "wing": _SURFACE_SCHEMA,
                "aircraft": _AIRCRAFT_SCHEMA,
                "flight_condition": _UNSTEADY_CONDITION_SCHEMA,
                "x_cg_m": {
                    "type": "number",
                    "description": (
                        "Centre of gravity x position [m], geometry axes (x aft). The moment "
                        "reference is [x_cg_m, y_ref, z_ref], with y_ref and z_ref from the aircraft "
                        "ref_point_m. Default: the aircraft ref_point_m x, else 0."
                    ),
                },
                "t_end_s": _num("End time [s]. Give exactly one of t_end_s or n_steps.", exclusiveMinimum=0),
                "n_steps": _int("Number of time steps to march [-]. Give exactly one of t_end_s or n_steps.", minimum=1),
                "dt_s": _MARCH_DT,
                "motion": _MOTION_SCHEMA,
                "controls": _TIME_CONTROLS_SCHEMA,
                "gust": _GUST_SCHEMA,
                "profile_drag": _PROFILE_DRAG_SCHEMA,
                "store": _MARCH_STORE_SCHEMA,
                "initial_wake": _INITIAL_WAKE_SCHEMA,
                "initial_wake_length_m": _INITIAL_WAKE_LENGTH_SCHEMA,
                "settings": _MARCH_SETTINGS_SCHEMA,
                "resolution": _MARCH_RESOLUTION,
                **_MARCH_VISCOUS,
                "detail_level": {**DETAIL_LEVEL, "default": "standard"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "ventorum_free_flight",
        "description": (
            "Free-body flight response with the prescribed-wake lattice or panel method coupled "
            "to the rigid-body equations of motion, in free air or flat-ground effect. The aircraft "
            "moves freely in the selected DOFs under the aerodynamic loads, gravity, a constant "
            "body-axes thrust and the control waveforms; frozen DOFs follow 'motion'. Returns the "
            "pose and rate histories, coefficients, loads at the CG, energy and work, the initial "
            "force and moment imbalance at t = 0 (initial_imbalance), the steady imbalance of the "
            "mean state (steady_imbalance; minus it as thrust trims the mean state) and the coupling "
            "statistics. Histories include gust_velocity_m_s [m/s] and peak_local_mach_time_s [s]. "
            "By default initial_wake is 'impulsive' (no wake at t = 0, so loads change "
            "while the starting wake forms); set initial_wake='steady' to start from the steady flow "
            "of the mean state so a trimmed body stays at rest from t = 0. A run that reaches the "
            "ground stops with a note. Give exactly one of t_end_s or n_steps. Work estimate is "
            "max_subiterations (default 20, the worst-case coupling sub-iterations) times the time-march "
            "estimate of ventorum_time_response. Choose settings.solver='panel3d' for the panel method. "
            "Both methods run on the CPU or GPU."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "wing": _SURFACE_SCHEMA,
                "aircraft": _AIRCRAFT_SCHEMA,
                "flight_condition": _UNSTEADY_CONDITION_SCHEMA,
                "x_cg_m": {
                    "type": "number",
                    "description": (
                        "Centre of gravity x position [m], geometry axes (x aft). The CG, the moment "
                        "reference and the rotation point are [x_cg_m, y_ref, z_ref], with y_ref and "
                        "z_ref from the aircraft ref_point_m. Default: the "
                        "aircraft ref_point_m x, else 0."
                    ),
                },
                "mass_kg": _num("Mass [kg].", exclusiveMinimum=0),
                "inertia_kg_m2": {
                    "type": "object",
                    "description": (
                        "Inertia tensor about the CG in geometry axes [kg m^2]: diagonal entries xx, yy, "
                        "zz (required) and off-diagonal matrix entries xy, xz, yz (default 0). The "
                        "tensor must be positive definite."
                    ),
                    "properties": {
                        "xx": _num("Tensor entry I_xx [kg m^2].", exclusiveMinimum=0),
                        "yy": _num("Tensor entry I_yy [kg m^2].", exclusiveMinimum=0),
                        "zz": _num("Tensor entry I_zz [kg m^2].", exclusiveMinimum=0),
                        "xy": _num("Tensor entry I_xy [kg m^2]. Default 0."),
                        "xz": _num("Tensor entry I_xz [kg m^2]. Default 0."),
                        "yz": _num("Tensor entry I_yz [kg m^2]. Default 0."),
                    },
                    "required": ["xx", "yy", "zz"],
                    "additionalProperties": False,
                },
                "dofs": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["x", "y", "z", "roll", "pitch", "yaw"]},
                    "maxItems": 6,
                    "description": "Free degrees of freedom. Default: all six.",
                },
                "t_end_s": _num("End time [s]. Give exactly one of t_end_s or n_steps.", exclusiveMinimum=0),
                "n_steps": _int("Number of time steps to march [-]. Give exactly one of t_end_s or n_steps.", minimum=1),
                "dt_s": _MARCH_DT,
                "initial_state": {
                    "type": "object",
                    "description": (
                        "Initial displacements and rates of the free DOFs (missing entries are zero): "
                        "x_m, y_m, z_m [m], roll_deg, pitch_deg, yaw_deg [deg], x_dot_m_s, y_dot_m_s, "
                        "z_dot_m_s [m/s], roll_dot_deg_s, pitch_dot_deg_s, yaw_dot_deg_s [deg/s]."
                    ),
                    "properties": {
                        key: _num(f"Initial value of {key}.")
                        for key in (
                            "x_m", "y_m", "z_m", "roll_deg", "pitch_deg", "yaw_deg",
                            "x_dot_m_s", "y_dot_m_s", "z_dot_m_s",
                            "roll_dot_deg_s", "pitch_dot_deg_s", "yaw_dot_deg_s",
                        )
                    },
                    "additionalProperties": False,
                },
                "motion": {
                    **_MOTION_SCHEMA,
                    "description": "Prescribed waveforms of the frozen DOFs only. " + _MOTION_SCHEMA["description"],
                },
                "controls": _TIME_CONTROLS_SCHEMA,
                "thrust": {
                    "type": "object",
                    "description": (
                        "Constant thrust in body axes (geometry axes that turn with the body): force_N "
                        "[N] and moment_Nm [N m] (default zero), applied at point_m [m] in geometry axes "
                        "(default the CG). Minus the body-axes initial imbalance of a first run with "
                        "n_steps=1 cancels the load at t = 0 only; it does not trim the steady state."
                    ),
                    "properties": {
                        "force_N": _vec3("Thrust force in body axes [N]."),
                        "moment_Nm": _vec3("Thrust moment in body axes [N m]."),
                        "point_m": _vec3("Point of the thrust force in geometry axes [m]."),
                    },
                    "additionalProperties": False,
                },
                "gust": _GUST_SCHEMA,
                "profile_drag": _PROFILE_DRAG_SCHEMA,
                "gravity_m_s2": _num("Gravitational acceleration [m/s^2]. Default 9.80665.", minimum=0),
                "store": _MARCH_STORE_SCHEMA,
                "max_subiterations": _int(
                    "Maximum coupling sub-iterations per step. Default 20. Light bodies can need more; "
                    "a step that does not converge gets a note. The work estimate scales with it.",
                    minimum=1,
                    maximum=100,
                ),
                "coupling_tol": _num(
                    "Relative state tolerance of the coupling sub-iterations [-]. Default 1e-10.",
                    minimum=1e-14,
                    maximum=1e-3,
                ),
                "initial_wake": _INITIAL_WAKE_SCHEMA,
                "initial_wake_length_m": _INITIAL_WAKE_LENGTH_SCHEMA,
                "settings": _MARCH_SETTINGS_SCHEMA,
                "resolution": _MARCH_RESOLUTION,
                **_MARCH_VISCOUS,
                "detail_level": {**DETAIL_LEVEL, "default": "standard"},
            },
            "required": ["mass_kg", "inertia_kg_m2"],
            "additionalProperties": False,
        },
    },
    {
        "name": "ventorum_indicial_response",
        "description": (
            "Unit-step indicial aerodynamic response as a function of semichords s = 2 V_inf t / c_ref: "
            "'alpha' (Wagner incidence step), 'gust' (Kussner sharp-edged vertical gust at the leading edge), "
            "or 'control' (named control-surface step). Runs in free air or flat-ground effect. "
            "Returns peak_local_mach_time_s [s] for the time of the peak local Mach number. "
            "Choose settings.solver='panel3d' for the panel method. Both methods run on the CPU or GPU."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "wing": _SURFACE_SCHEMA,
                "aircraft": _AIRCRAFT_SCHEMA,
                "flight_condition": _UNSTEADY_CONDITION_SCHEMA,
                "x_cg_m": {
                    "type": "number",
                    "description": (
                        "Centre of gravity x position [m], geometry axes (x aft). The moment "
                        "reference is [x_cg_m, y_ref, z_ref], with y_ref and z_ref from the aircraft "
                        "ref_point_m. Default: the aircraft ref_point_m x, else 0."
                    ),
                },
                "kind": {
                    "type": "string",
                    "enum": ["alpha", "gust", "control"],
                    "description": "Indicial response kind: 'alpha' (Wagner), 'gust' (Kussner) or 'control'.",
                },
                "s_end": _num("Final distance in semichords 2 V_inf t / c_ref [-]. Default 20.0.",
                              exclusiveMinimum=0, maximum=200.0),
                "amplitude": _num("Step amplitude [rad] (or w_g / V_inf [-] for 'gust'). Default 1e-4.",
                                  exclusiveMinimum=0, maximum=1.0),
                "control": {
                    "type": "string",
                    "description": "Control surface name. Required when kind='control'; refused otherwise.",
                },
                "profile_drag": _PROFILE_DRAG_SCHEMA,
                "settings": _MARCH_SETTINGS_SCHEMA,
                "resolution": _MARCH_RESOLUTION,
                **_MARCH_VISCOUS,
                "detail_level": {**DETAIL_LEVEL, "default": "standard"},
            },
            "required": ["kind"],
            "additionalProperties": False,
        },
    },
    {
        "name": "ventorum_time_response_batch",
        "description": (
            "Run many time-domain aerodynamic response cases of one aircraft in one call, "
            "in parallel on the CPU or sequentially on the GPU with panel3d or VLM. Return the outputs "
            "in case order plus a short executive summary. Each result includes gust_velocity_m_s [m/s] "
            "and peak_local_mach_time_s [s]. Each item in 'cases' holds only "
            "per-case keys (motion, controls, gust, profile_drag, initial_wake, initial_wake_length_m). "
            "Geometry, condition, settings, t_end_s/n_steps, dt_s and store are shared. "
            "Work estimate is the sum of the single-case estimates; the work budget applies to the sum."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "wing": _SURFACE_SCHEMA,
                "aircraft": _AIRCRAFT_SCHEMA,
                "flight_condition": _UNSTEADY_CONDITION_SCHEMA,
                "x_cg_m": {
                    "type": "number",
                    "description": (
                        "Centre of gravity x position [m], geometry axes (x aft). The moment "
                        "reference is [x_cg_m, y_ref, z_ref], with y_ref and z_ref from the aircraft "
                        "ref_point_m. Default: the aircraft ref_point_m x, else 0."
                    ),
                },
                "t_end_s": _num("Shared end time [s]. Give exactly one of t_end_s or n_steps.", exclusiveMinimum=0),
                "n_steps": _int("Shared number of time steps to march [-]. Give exactly one of t_end_s or n_steps.", minimum=1),
                "dt_s": _MARCH_DT,
                "cases": {
                    "type": "array",
                    "items": _TIME_RESPONSE_CASE_SCHEMA,
                    "minItems": 1,
                    "description": (
                        "Non-empty array of per-case input objects (motion, controls, gust, "
                        "profile_drag, initial_wake, initial_wake_length_m)."
                    ),
                },
                "store": _MARCH_STORE_SCHEMA,
                "n_jobs": _N_JOBS_SCHEMA,
                "settings": _MARCH_SETTINGS_SCHEMA,
                "resolution": _MARCH_RESOLUTION,
                **_MARCH_VISCOUS,
                "detail_level": {**DETAIL_LEVEL, "default": "standard"},
            },
            "required": ["cases"],
            "additionalProperties": False,
        },
    },
    {
        "name": "ventorum_free_flight_batch",
        "description": (
            "Run many free-body flight cases of one aircraft in one call, in parallel on the CPU "
            "or sequentially on the GPU with panel3d or VLM. Return the per-case outputs in case order plus a "
            "short executive summary. Each result includes gust_velocity_m_s [m/s] and peak_local_mach_time_s [s]. "
            "Each item in 'cases' holds only per-case keys (dofs, "
            "initial_state, motion, controls, thrust, gust, profile_drag, initial_wake, initial_wake_length_m). "
            "Geometry, condition, mass_kg, inertia_kg_m2, settings, t_end_s/n_steps, dt_s, "
            "gravity_m_s2, store and coupling options are shared. Work estimate is the sum of "
            "the single-case estimates; the work budget applies to the sum."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "wing": _SURFACE_SCHEMA,
                "aircraft": _AIRCRAFT_SCHEMA,
                "flight_condition": _UNSTEADY_CONDITION_SCHEMA,
                "x_cg_m": {
                    "type": "number",
                    "description": (
                        "Centre of gravity x position [m], geometry axes (x aft). The CG, the moment "
                        "reference and the rotation point are [x_cg_m, y_ref, z_ref], with y_ref and "
                        "z_ref from the aircraft ref_point_m. Default: the aircraft ref_point_m x, else 0."
                    ),
                },
                "mass_kg": _num("Shared mass [kg].", exclusiveMinimum=0),
                "inertia_kg_m2": _FREE_FLIGHT_INERTIA_SCHEMA,
                "t_end_s": _num("Shared end time [s]. Give exactly one of t_end_s or n_steps.", exclusiveMinimum=0),
                "n_steps": _int("Shared number of time steps to march [-]. Give exactly one of t_end_s or n_steps.", minimum=1),
                "dt_s": _MARCH_DT,
                "cases": {
                    "type": "array",
                    "items": _FREE_FLIGHT_CASE_SCHEMA,
                    "minItems": 1,
                    "description": (
                        "Non-empty array of per-case input objects (dofs, initial_state, motion, "
                        "controls, thrust, gust, profile_drag, initial_wake, initial_wake_length_m)."
                    ),
                },
                "gravity_m_s2": _num("Shared gravitational acceleration [m/s^2]. Default 9.80665.", minimum=0),
                "store": _MARCH_STORE_SCHEMA,
                "max_subiterations": _int(
                    "Shared maximum coupling sub-iterations per step. Default 20. The work estimate scales with it.",
                    minimum=1,
                    maximum=100,
                ),
                "coupling_tol": _num(
                    "Shared relative state tolerance of the coupling sub-iterations [-]. Default 1e-10.",
                    minimum=1e-14,
                    maximum=1e-3,
                ),
                "n_jobs": _N_JOBS_SCHEMA,
                "settings": _MARCH_SETTINGS_SCHEMA,
                "resolution": _MARCH_RESOLUTION,
                **_MARCH_VISCOUS,
                "detail_level": {**DETAIL_LEVEL, "default": "standard"},
            },
            "required": ["mass_kg", "inertia_kg_m2", "cases"],
            "additionalProperties": False,
        },
    },
]

TOOL_NAMES = [t["name"] for t in AGENT_TOOL_DEFINITIONS]


# Schema keywords of the OpenAPI 3.0 subset that Gemini function declarations accept.
GEMINI_SCHEMA_KEYS = ("type", "format", "description", "nullable", "enum", "properties", "required",
                      "items", "minimum", "maximum", "minItems", "maxItems")


def _merge_any_of(options: list[dict[str, Any]], desc: str | None) -> dict[str, Any]:
    """Make one schema from the options of an ``anyOf`` (Gemini does not accept ``anyOf``)."""
    if all(o.get("type") == "object" for o in options):
        props: dict[str, Any] = {}
        for o in options:
            props.update(o.get("properties", {}))
        alt = " Alternatives: " + " OR ".join(o.get("description", "") for o in options)
        return {"type": "object", "properties": props, "description": (desc or "") + alt}
    # Different types: keep the first option and name the others in the description.
    first = dict(options[0])
    others = [", ".join(repr(v) for v in o["enum"]) if "enum" in o else f"a {o.get('type')}" for o in options[1:]]
    first["description"] = f"{desc or ''} Also accepted: {'; '.join(others)}.".strip()
    return first


def is_json_text_object(schema: Any) -> bool:
    """Return True for an object schema without named properties (for example a map of names).

    Gemini refuses an OBJECT schema with no properties. The Gemini form
    gives such an object as JSON text (a string), and the dispatcher
    decodes the text back into the object.
    """
    return isinstance(schema, dict) and schema.get("type") == "object" and not schema.get("properties")


def _json_text_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Return the Gemini form (a string of JSON text) of an object schema without named properties."""
    text = schema.get("description", "").strip()
    text += " Give this object as JSON text (a string), for example '{\"name\": {...}}'."
    values = schema.get("additionalProperties")
    if isinstance(values, dict) and values.get("properties"):
        required = [key for key in values.get("required", []) if key in values["properties"]]
        keys = "; ".join(
            f"{key}{' (required)' if key in required else ''}: {sub.get('description', '')}".strip()
            for key, sub in values["properties"].items()
        )
        if required:
            text += (f" Each value is an object with these keys ({', '.join(required)} required, "
                     f"the others optional): {keys}")
        else:
            text += f" Each value is an object with these keys (all optional): {keys}"
    return {"type": "string", "description": text.strip()}


def _to_gemini(schema: Any) -> Any:
    """Translate a JSON schema to the OpenAPI 3.0 subset of Gemini (:data:`GEMINI_SCHEMA_KEYS`).

    ``anyOf`` is merged into one schema. An exclusive bound becomes
    an inclusive bound plus a sentence in the description. Other keywords
    (``additionalProperties``, ``default``) are removed. An object without
    named properties (a map such as ``input_uncertainties.sections``)
    becomes a string of JSON text, because Gemini refuses an object with
    no properties; the dispatcher decodes the text. The tools still check
    the full rules.
    """
    if isinstance(schema, list):
        return [_to_gemini(v) for v in schema]
    if not isinstance(schema, dict):
        return schema
    if "anyOf" in schema:
        schema = _merge_any_of(schema["anyOf"], schema.get("description"))
    if is_json_text_object(schema):
        return _json_text_schema(schema)
    out: dict[str, Any] = {}
    for key, val in schema.items():
        if key == "properties":
            out[key] = {name: _to_gemini(sub) for name, sub in val.items()}
        elif key == "items":
            out[key] = _to_gemini(val)
        elif key in GEMINI_SCHEMA_KEYS:
            out[key] = copy.deepcopy(val)
    for exclusive, bound, comparison in (("exclusiveMinimum", "minimum", "larger"),
                                         ("exclusiveMaximum", "maximum", "smaller")):
        if exclusive in schema:
            lim = schema[exclusive]
            out.setdefault(bound, lim)
            out["description"] = f"{out.get('description', '')} Must be {comparison} than {lim}.".strip()
    return out


def _compact_parameters(parameters: dict[str, Any], *, references: bool) -> dict[str, Any]:
    """Copy the input rules and share repeated objects within one tool schema."""
    definitions: dict[str, Any] = {}
    shared = {
        id(SURFACE_PROPS): "surface",
        id(AIRFOIL_PROPS): "airfoil",
        id(_WAVEFORM_SCHEMA["properties"]): "waveform",
    }

    def visit(node: Any) -> Any:
        if isinstance(node, list):
            return [visit(item) for item in node]
        if not isinstance(node, dict):
            return node
        name = shared.get(id(node.get("properties"))) if references else None
        if name is not None:
            if name not in definitions:
                definitions[name] = {k: visit(v) for k, v in node.items() if k != "description"}
            return {"$ref": f"#/$defs/{name}"}
        return {k: visit(v) for k, v in node.items() if k != "description"}

    result = visit(parameters)
    if definitions:
        result["$defs"] = definitions
    return result


def get_tool_schemas(format: Literal["openai", "anthropic", "gemini", "mcp"] = "openai",
                     *, compact: bool = False) -> list[dict[str, Any]]:
    """Tool schemas for an LLM framework.

    Parameters
    ----------
    format : {'openai', 'anthropic', 'gemini', 'mcp'}
        OpenAI functions, Anthropic tools with ``input_schema``, Gemini
        declarations or MCP tools with ``inputSchema``. A Gemini declaration
        without arguments has no ``parameters``.
    compact : bool, default=False
        Keep the first sentence of each tool description. Omit parameter
        descriptions and share common definitions through local references.
        Gemini keeps objects inline and adds its compatibility hints.

    Returns
    -------
    list of dict
        Independent declarations. Both forms use the same input checks.
    """
    compact = boolean(compact, "compact")
    out: list[dict[str, Any]] = []
    for tool in AGENT_TOOL_DEFINITIONS:
        description = tool["description"]
        if compact:
            description = description.split(". ", 1)[0].rstrip(".") + "."
            params = _compact_parameters(tool["parameters"], references=format != "gemini")
        else:
            params = copy.deepcopy(tool["parameters"])
        if format == "openai":
            out.append({"type": "function", "function": {
                "name": tool["name"], "description": description, "parameters": params}})
        elif format == "anthropic":
            out.append({"name": tool["name"], "description": description, "input_schema": params})
        elif format == "gemini":
            decl = {"name": tool["name"], "description": description}
            if params.get("properties"):
                # Gemini cannot express the conditional model rules.
                if compact and "dynamic_stall" in params["properties"]:
                    params["properties"]["dynamic_stall"]["description"] = _MARCH_VISCOUS["dynamic_stall"]["description"]
                # Gemini refuses an OBJECT parameter schema with no properties.
                decl["parameters"] = _to_gemini(params)
            out.append(decl)
        elif format == "mcp":
            out.append({"name": tool["name"], "description": description, "inputSchema": params})
        else:
            raise InputError(f"format must be 'openai', 'anthropic', 'gemini' or 'mcp', got {format!r}.")
    return out
