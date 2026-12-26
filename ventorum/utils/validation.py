# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""
Input-validation helpers.

Each function raises :class:`~ventorum.core.errors.InputError` (a
``ValueError``) with a descriptive message if the input is malformed.
"""

from __future__ import annotations

import bisect
import contextlib
import contextvars
import dataclasses
import math
import numbers
import threading
from collections.abc import Iterator, Sequence

import numpy as np

from ventorum.core.datatypes import (
    Aircraft,
    FlightCondition,
    LiftingSurface,
    LinearAirfoil,
    SolverSettings,
    TabulatedAirfoil,
    WingSection,
    _reject_boolean_numbers,
)
from ventorum.core.errors import InputError

#: Largest absolute value of a length or a position [m]. Only absurd values
#: are refused; this is not a flight envelope.
LENGTH_LIMIT_M = 1.0e5
#: Smallest semi-span and section chord [m] accepted. Smaller positive
#: values underflow to zero in products of lengths (area, q*S*b) and give
#: a division by zero in the loads. A wing below one micrometre is absurd.
MIN_SPAN_M = 1.0e-6
MIN_CHORD_M = 1.0e-6
#: Smallest planform area [m^2] accepted (unprojected, both halves).
MIN_AREA_M2 = 1.0e-12
#: Largest ratio [-] between a user S_ref and the total planform area of the
#: surfaces (unprojected, both halves), in both directions. The coefficients
#: scale with 1/S_ref: a reference area far from the planform area (a typing
#: error of the unit, for example mm^2 for m^2) gives coefficients that
#: look like results but are not useful, with a high trust. A tail or a fin
#: analysed with the reference area of its aircraft stays far inside this
#: range.
MAX_S_REF_AREA_RATIO = 100.0
#: Largest absolute value of an angle [rad].
ANGLE_LIMIT_RAD = math.pi
#: Margin from a vertical leading edge [rad]. tan(sweep_le) is singular there.
SWEEP_MARGIN_RAD = 1.0e-6
#: Limit [bytes] of one dense float64 influence matrix when the physical
#: memory of the machine is not known (16 GiB). With a known memory, the
#: limit is the physical memory: a larger matrix cannot be solved here.
MAX_DENSE_MATRIX_BYTES = 16 * 1024**3
#: Largest free-stream speed [m/s].
SPEED_LIMIT_M_S = 1.0e4
#: Smallest free-stream speed [m/s] accepted. A smaller speed makes the
#: dynamic pressure underflow and gives a division by zero in the loads.
MIN_SPEED_M_S = 0.1


def _is_finite_number(value: object) -> bool:
    """Return True when *value* is a finite number."""
    if isinstance(value, (bool, np.bool_, str, bytes)):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _finite_value(label: str, value: float) -> float:
    """Return ``float(value)``; raise ``InputError`` naming *label* when it is not finite."""
    if type(value) is float and math.isfinite(value):
        return value   # the usual case
    _reject_boolean_numbers(value, label)
    if not _is_finite_number(value):
        raise InputError(f"{label}: value={value!r} is not a finite number.")
    return float(value)


def _check_length(label: str, value: float) -> float:
    """Return ``float(value)`` [m]; refuse non-finite and absurd lengths, naming *label*."""
    number = _finite_value(label + " [m]", value)
    if abs(number) > LENGTH_LIMIT_M:
        raise InputError(
            f"{label}: |value|={abs(number)!r} m is above the size limit {LENGTH_LIMIT_M:g} m."
        )
    return number


def _check_angle(label: str, value: float) -> float:
    """Return ``float(value)`` [rad]; refuse non-finite and absurd angles, naming *label*."""
    if type(value) is float and abs(value) <= ANGLE_LIMIT_RAD:
        return value   # the usual case (a NaN does not pass the comparison)
    number = _finite_value(label + " [rad]", value)
    if abs(number) > ANGLE_LIMIT_RAD:
        raise InputError(
            f"{label}: |value|={abs(number)!r} rad is above the size limit pi rad."
        )
    return number


def _check_int(label: str, value: int) -> int:
    """Return ``int(value)``; refuse ``bool`` and non-integers, naming *label*."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise InputError(f"{label}: value={value!r} must be an integer (bool is refused).")
    return int(value)


def _finite_table(label: str, value: object) -> np.ndarray:
    """Return *value* as a float array; refuse non-numbers and non-finite values, naming *label*."""
    _reject_boolean_numbers(value, label)
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise InputError(f"{label}: value is not a number array.") from exc
    bad = ~np.isfinite(arr)
    if np.any(bad):
        first = np.ravel(arr)[np.flatnonzero(np.ravel(bad))[0]]
        raise InputError(
            f"{label}: {int(np.count_nonzero(bad))} value(s) are not finite (first: {first!r})."
        )
    return arr


def _check_boolean(label: str, value: object) -> None:
    """Require a Python or numpy boolean, naming *label*."""
    if not isinstance(value, (bool, np.bool_)):
        raise InputError(f"{label}: value={value!r} must be a boolean (True or False).")


def _check_mach_value(value: object) -> None:
    """Check a stated Mach number [-], including one changed after construction."""
    if value is None:
        return
    _finite_value("mach", value)
    try:
        valid = 0.0 <= value < 1.0
    except TypeError:
        valid = False
    if not valid:
        raise InputError(f"mach={value!r} must be a finite number with 0 <= mach < 1 (subsonic).")


def _check_type(label: str, value: object, expected: type | tuple[type, ...]) -> None:
    """Refuse an object of the wrong type, naming the public parameter."""
    if not isinstance(value, expected):
        raise InputError(f"{label} must have type {expected!r}; got {type(value).__name__}.")


def _check_array(
    label: str, value: object, shape: tuple[int | None, ...], *, finite: bool = True,
) -> np.ndarray:
    """Return numeric data with the required shape and named unit.

    Computed circulation can be non-finite. The trust score must grade it.
    """
    if finite:
        arr = _finite_table(label, value)
    else:
        _reject_boolean_numbers(value, label)
        try:
            arr = np.asarray(value, dtype=float)
        except (TypeError, ValueError) as exc:
            raise InputError(f"{label}: value is not a number array.") from exc
    if arr.ndim != len(shape) or any(n is not None and n != s for n, s in zip(shape, arr.shape)):
        raise InputError(f"{label} must have shape {shape}; got {arr.shape}.")
    return arr


def _check_positive_length(label: str, value: float, floor: float) -> None:
    """Require a finite length [m] within the existing length limits."""
    _check_length(label, value)
    if value < floor:
        raise InputError(f"{label}={value!r} m must be >= {floor:g} m.")


def _check_reference_values(S_ref: float, b_ref: float, c_ref: float) -> None:
    """Check an area [m^2] and the reference lengths [m] before loads."""
    _finite_value("S_ref [m^2]", S_ref)
    if S_ref < MIN_AREA_M2:
        raise InputError(f"S_ref={S_ref!r} m^2 must be >= {MIN_AREA_M2:g} m^2.")
    _check_positive_length("b_ref", b_ref, MIN_SPAN_M)
    _check_positive_length("c_ref", c_ref, MIN_CHORD_M)


def validate_airfoil(airfoil: object, label: str) -> None:
    """Check the values of a section airfoil model.

    Parameters
    ----------
    airfoil : LinearAirfoil or TabulatedAirfoil
        Airfoil model of a section.
    label : str
        Text that names the section in the error message.

    Raises
    ------
    ventorum.core.errors.InputError
        If a value is not finite, if the lift-curve slope ``a0``
        [1/rad] of a linear airfoil is not positive, or if a profile drag
        coefficient (``Cd0`` of a linear airfoil, a value of ``Cd_data``
        of a tabulated airfoil) is negative, or if a tabulated airfoil has
        fewer than two distinct angles [rad]. A negative profile drag has
        no physical meaning: it gives a negative total drag and a thrust
        from the viscous layer. The finite-difference check of the
        gradients (``check_gradients``) steps ``Cd0`` one-sided (forward)
        near 0, so it never makes a negative value.
    """
    _check_type(label + ": airfoil", airfoil, (LinearAirfoil, TabulatedAirfoil))
    if isinstance(airfoil, LinearAirfoil):
        tag = f"{label}: linear airfoil {airfoil.name!r}"
        for name in ("a0", "alpha_L0", "Cd0", "Cm0"):
            _finite_value(f"{tag}: {name}", getattr(airfoil, name))
        if float(airfoil.a0) <= 0.0:
            raise InputError(f"{tag}: a0={airfoil.a0!r} 1/rad must be > 0.")
        if float(airfoil.Cd0) < 0.0:
            raise InputError(
                f"{tag}: Cd0={airfoil.Cd0!r} must be >= 0 (a negative profile drag is not physical)."
            )
    elif isinstance(airfoil, TabulatedAirfoil):
        _validate_polar_data(airfoil, label, min_points=2)


def check_polar_height(h_over_c: float, tag: str) -> None:
    """Refuse a ground height of a section polar [chord] that is not positive and finite. *tag* names the polar."""
    _finite_value(f"{tag}: h_over_c", h_over_c)
    if float(h_over_c) <= 0.0:
        raise InputError(f"{tag}: h_over_c={h_over_c!r} must be > 0, or None for free air.")


def _validate_polar_data(airfoil: TabulatedAirfoil, label: str, *, min_points: int = 1) -> None:
    """Check source polar values; section interpolation needs two angles [rad]."""
    tag = f"{label}: tabulated airfoil {airfoil.name!r}"
    _reject_boolean_numbers(airfoil.Re, f"{tag}: Re")
    if airfoil.h_over_c is not None:
        check_polar_height(airfoil.h_over_c, tag)
    alpha = _check_array(f"{tag}: alpha [rad]", airfoil.alpha, (None,))
    if np.unique(alpha).size < min_points:
        raise InputError(f"{tag}: alpha [rad] needs at least {min_points} distinct data points.")
    for name in ("alpha", "Cl_data", "Cd_data", "Cm_data", "Cl_circulation_data"):
        value = getattr(airfoil, name)
        if value is None and name in ("Cl_data", "Cd_data"):
            raise InputError(f"{tag}: {name} [-] is required.")
        if value is not None:
            arr = _finite_table(f"{tag}: {name}", value)
            # A scalar moment is an existing supported input.
            if not (name == "Cm_data" and arr.ndim == 0):
                unit = "rad" if name == "alpha" else "-"
                _check_array(f"{tag}: {name} [{unit}]", value, (alpha.size,))
            if name == "Cd_data" and np.any(arr < 0.0):
                neg = np.ravel(arr)[np.ravel(arr) < 0.0]
                raise InputError(
                    f"{tag}: Cd_data: {neg.size} value(s) are negative (first: {float(neg[0])!r}); "
                    "a negative profile drag is not physical."
                )


def validate_section(sec: WingSection, idx: int, surface_name: str) -> None:
    """Check a single :class:`WingSection` for obvious errors."""
    tag = f"[{surface_name}] Section {idx}"
    _check_type(tag, sec, WingSection)
    validate_airfoil(sec.airfoil, tag)
    _finite_value(f"{tag}: y_frac", sec.y_frac)
    if not (0.0 <= sec.y_frac <= 1.0):
        raise InputError(
            f"[{surface_name}] Section {idx}: y_frac={sec.y_frac} "
            f"must be in [0, 1]."
        )
    _check_length(f"{tag}: chord", sec.chord)
    if sec.chord < MIN_CHORD_M:
        raise InputError(
            f"[{surface_name}] Section {idx}: chord={sec.chord} m must be >= {MIN_CHORD_M:g} m."
        )
    _check_angle(f"{tag}: twist", sec.twist)
    if sec.x_le is not None:
        _check_length(f"{tag}: x_le", sec.x_le)
    if sec.z_le is not None:
        _check_length(f"{tag}: z_le", sec.z_le)
    if isinstance(sec.airfoil, TabulatedAirfoil):
        n = len(sec.airfoil.alpha)
        if n < 2:
            raise InputError(
                f"[{surface_name}] Section {idx}: tabulated airfoil "
                f"'{sec.airfoil.name}' needs at least 2 data points."
            )
        if len(sec.airfoil.Cl_data) != n or len(sec.airfoil.Cd_data) != n:
            raise InputError(
                f"[{surface_name}] Section {idx}: tabulated airfoil "
                f"'{sec.airfoil.name}' has mismatched array lengths."
            )


def _validate_mesh_surface(surf: LiftingSurface) -> None:
    """Check geometry needed for a finite, positive mesh.

    Geometry builders also serve small metadata and unsteady meshes.
    Solver panel minima and section-height conventions do not apply here.
    """
    _check_type("surface", surf, LiftingSurface)
    tag = f"[{surf.name}]"
    _finite_value(f"{tag} semi_span [m]", surf.semi_span)
    if surf.semi_span <= 0.0:
        raise InputError(f"{tag} semi_span [m] must be > 0.")
    _check_array(f"{tag} position [m]", surf.position, (3,))
    for name in ("incidence", "sweep_le", "dihedral"):
        _finite_value(f"{tag} {name} [rad]", getattr(surf, name))
    _check_sweep(surf)
    if len(surf.sections) < 2:
        raise InputError(f"{tag} sections must contain root and tip.")
    for idx, sec in enumerate(surf.sections):
        _check_type(f"{tag} section {idx}", sec, WingSection)
        _finite_value(f"{tag} section {idx} y_frac [-]", sec.y_frac)
        _finite_value(f"{tag} section {idx} chord [m]", sec.chord)
        if sec.chord <= 0.0:
            raise InputError(f"{tag} section {idx} chord [m] must be > 0.")
        _finite_value(f"{tag} section {idx} twist [rad]", sec.twist)
        for name in ("x_le", "z_le"):
            if getattr(sec, name) is not None:
                _finite_value(f"{tag} section {idx} {name} [m]", getattr(sec, name))
    fracs = np.array([sec.y_frac for sec in surf.sections])
    if fracs[0] != 0.0 or fracs[-1] != 1.0 or not np.all(np.diff(fracs) > 0.0):
        raise InputError(f"{tag} section y_frac [-] must increase from 0 to 1.")
    if surf.n_panels is not None:
        _check_int(f"{tag} n_panels", surf.n_panels)
        if surf.n_panels < 1:
            raise InputError(f"{tag} n_panels must be > 0.")


def validate_surface(surf: LiftingSurface) -> None:
    """Check a :class:`LiftingSurface` for completeness and consistency."""
    _check_type("surface", surf, LiftingSurface)
    for name in ("is_symmetric", "mirror_y"):
        _check_boolean(f"[{surf.name}] {name}", getattr(surf, name))
    for control in surf.controls:
        tag = f"[{surf.name}] control {control.name!r}"
        _check_boolean(f"{tag}: symmetric", control.symmetric)
        for name in ("eta_start", "eta_end", "hinge_x_c", "deflection"):
            unit = "rad" if name == "deflection" else "-"
            _finite_value(f"{tag}: {name} [{unit}]", getattr(control, name))
    if surf.node_displacements is not None:
        for name in ("le", "te", "eta"):
            _reject_boolean_numbers(
                getattr(surf.node_displacements, name), f"[{surf.name}] node_displacements.{name}"
            )
    _check_length(f"[{surf.name}] semi_span", surf.semi_span)
    if surf.semi_span < MIN_SPAN_M:
        raise InputError(
            f"[{surf.name}] semi_span={surf.semi_span} m must be >= {MIN_SPAN_M:g} m."
        )
    _reject_boolean_numbers(surf.position, f"[{surf.name}] position")
    try:
        position = np.asarray(surf.position, dtype=float).reshape(3)
    except (TypeError, ValueError) as exc:
        raise InputError(
            f"[{surf.name}] position={surf.position!r} must be 3 finite numbers [m]."
        ) from exc
    for k, comp in enumerate(np.ravel(position)):
        _check_length(f"[{surf.name}] position[{k}]", float(comp))
    _check_angle(f"[{surf.name}] incidence", surf.incidence)
    _check_angle(f"[{surf.name}] sweep_le", surf.sweep_le)
    _check_sweep(surf)
    _check_angle(f"[{surf.name}] dihedral", surf.dihedral)
    if len(surf.sections) < 2:
        raise InputError(
            f"[{surf.name}] At least 2 sections (root + tip) are required. "
            f"Got {len(surf.sections)}."
        )
    # Sections must be sorted by y_frac
    fracs = [s.y_frac for s in surf.sections]
    if fracs != sorted(fracs):
        raise InputError(
            f"[{surf.name}] Sections must be ordered by y_frac. "
            f"Got: {fracs}."
        )
    # Root at 0, tip at 1
    if surf.sections[0].y_frac != 0.0:
        raise InputError(
            f"[{surf.name}] First section y_frac must be 0.0 (root). "
            f"Got {surf.sections[0].y_frac}."
        )
    if surf.sections[-1].y_frac != 1.0:
        raise InputError(
            f"[{surf.name}] Last section y_frac must be 1.0 (tip). "
            f"Got {surf.sections[-1].y_frac}."
        )
    for i, sec in enumerate(surf.sections):
        validate_section(sec, i, surf.name)

    # Explicit z_le changes the meaning of semi_span (projected span instead
    # of the length along the dihedral line), so it must be given for every
    # section or for none.
    n_z = sum(sec.z_le is not None for sec in surf.sections)
    if 0 < n_z < len(surf.sections):
        raise InputError(
            f"[{surf.name}] z_le is given for {n_z} of {len(surf.sections)} sections. Give z_le for every "
            "section (semi_span is then the projected span) or for none (semi_span is then the length "
            "along the dihedral line)."
        )
    if n_z and abs(surf.dihedral) > 0.0:
        raise InputError(
            f"[{surf.name}] z_le is given for the sections and dihedral={surf.dihedral} is also set; "
            "use one of them."
        )
    if getattr(surf, "mirror_y", False) and surf.is_symmetric:
        raise InputError(f"[{surf.name}] mirror_y=True needs is_symmetric=False.")

    if surf.n_panels is not None:
        surf.n_panels = _check_int(f"[{surf.name}] n_panels", surf.n_panels)
        if surf.n_panels < 4:
            raise InputError(f"[{surf.name}] n_panels={surf.n_panels} must be an integer >= 4.")
    if surf.spacing is not None:
        _check_type(f"[{surf.name}] spacing", surf.spacing, str)
        valid_spacings = (
            "auto", "cosine", "full-cosine", "full_cosine", "both",
            "half-cosine", "half_cosine", "tip", "tip-clustered",
            "root", "root-cosine", "root_cosine", "root-clustered",
            "uniform", "power", "stretched",
        )
        if surf.spacing.lower() not in valid_spacings:
            raise InputError(
                f"[{surf.name}] Unknown spacing={surf.spacing!r}. Options: 'auto', 'cosine', 'half-cosine', 'root', 'uniform', 'power'."
            )
    # Planform area (unprojected: semi_span is the length along the
    # dihedral line unless z_le is given). The unprojected area is used
    # so that a vertical fin (no projected area) still passes.
    area = _planform_area(surf)
    if area < MIN_AREA_M2:
        raise InputError(
            f"[{surf.name}] planform area={area} m^2 must be >= {MIN_AREA_M2:g} m^2."
        )


def _planform_area(surf: LiftingSurface) -> float:
    """Return the unprojected planform area [m^2] of a surface (both halves of a symmetric surface)."""
    fracs = [s.y_frac for s in surf.sections]
    chords = [s.chord for s in surf.sections]
    area = surf.semi_span * sum(
        0.5 * (a + b) * (g - f)
        for a, b, f, g in zip(chords[:-1], chords[1:], fracs[:-1], fracs[1:])
    )
    return 2.0 * area if surf.is_symmetric else area


def validate_aircraft(ac: Aircraft) -> None:
    """Validate all surfaces in an :class:`Aircraft`.

    A reference area ``S_ref`` [m^2] that the user gives must be within a
    factor ``MAX_S_REF_AREA_RATIO`` (100) of the total unprojected planform
    area of the surfaces, in both directions.
    """
    _check_type("geometry (Aircraft)", ac, Aircraft)
    if not ac.surfaces:
        raise InputError("Aircraft must have at least one LiftingSurface.")
    for surf in ac.surfaces:
        validate_surface(surf)
    # Lower limits on the reference values. A smaller positive value
    # underflows or overflows in the coefficients (q*S, q*S*b, q*S*c).
    for key, floor, unit in (("S_ref", MIN_AREA_M2, "m^2"), ("b_ref", MIN_SPAN_M, "m"),
                             ("c_ref", MIN_CHORD_M, "m")):
        value = getattr(ac, key)
        if value is not None:
            _finite_value(f"Aircraft '{ac.name}': {key} [{unit}]", value)
            if key in ("b_ref", "c_ref"):
                _check_length(f"Aircraft '{ac.name}': {key}", value)
            if value < floor:
                raise InputError(
                    f"Aircraft '{ac.name}': {key}={value} {unit} must be >= {floor:g} {unit}."
                )
    if ac.S_ref is not None and "S_ref" not in getattr(ac, "_auto_ref", ()):
        total = sum(_planform_area(surf) for surf in ac.surfaces)
        ratio = float(ac.S_ref) / total
        if not (1.0 / MAX_S_REF_AREA_RATIO <= ratio <= MAX_S_REF_AREA_RATIO):
            raise InputError(
                f"Aircraft '{ac.name}': S_ref={ac.S_ref:g} m^2 is {ratio:.3g} times the total planform area "
                f"of the surfaces ({total:.4g} m^2). The limit is a factor of {MAX_S_REF_AREA_RATIO:g} in both "
                "directions: the coefficients scale with 1/S_ref. Check the unit of S_ref (m^2)."
            )
    if ac.ref_point is not None:
        _reject_boolean_numbers(ac.ref_point, f"Aircraft '{ac.name}': ref_point")
        try:
            ref = np.asarray(ac.ref_point, dtype=float).reshape(3)
        except (TypeError, ValueError) as exc:
            raise InputError(
                f"Aircraft '{ac.name}': ref_point={ac.ref_point!r} must be 3 numbers [m]."
            ) from exc
        for k, comp in enumerate(ref):
            _check_length(f"Aircraft '{ac.name}': ref_point[{k}]", float(comp))


def check_flight_condition_values(fc: FlightCondition) -> None:
    """Refuse :class:`FlightCondition` values that cannot be solved; give no warning.

    This is the error part of :func:`validate_flight_condition`, with the
    same checks and the same messages. The solvers call it for each case
    (the shared lower entry point of every solve path), so a direct call of
    a solver method refuses the same input as :func:`ventorum.analyze`. It
    gives no warning, so a case that an entry point has checked already
    does not get the warnings again.

    Parameters
    ----------
    fc : FlightCondition
        The flight condition. Speed in m/s, angles in rad, density in
        kg/m^3, height in m.

    Raises
    ------
    ventorum.core.errors.InputError
        A value is not finite or is out of range: ``V_inf`` below
        ``MIN_SPEED_M_S`` (also zero and negative speeds) or above
        ``SPEED_LIMIT_M_S``, an angle above pi rad, ``rho`` not positive,
        ``h`` not positive.
    ventorum.core.errors.ValidityError
        A stated Mach number at or above ``MACH_LIMIT_REFUSED`` (0.7).
    """
    _check_type("condition", fc, FlightCondition)
    _finite_value("V_inf [m/s]", fc.V_inf)
    if fc.V_inf < MIN_SPEED_M_S:
        raise InputError(f"V_inf={fc.V_inf} m/s must be >= {MIN_SPEED_M_S:g} m/s.")
    if fc.V_inf > SPEED_LIMIT_M_S:
        raise InputError(
            f"V_inf={fc.V_inf} m/s is above the size limit {SPEED_LIMIT_M_S:g} m/s."
        )
    _check_angle("alpha", fc.alpha)
    _check_angle("beta", fc.beta)
    _check_angle("phi", fc.phi)
    for rate in ("p", "q", "r"):
        value = getattr(fc, rate, None)
        if value is not None:
            _finite_value(rate + " [rad/s]", value)
    _finite_value("rho [kg/m^3]", fc.rho)
    if fc.rho <= 0:
        raise InputError(f"rho={fc.rho} kg/m^3 must be > 0.")
    if fc.h is not None:
        _finite_value("h [m]", fc.h)
        _reject_boolean_numbers(fc.h, "h")
        if not _is_finite_number(fc.h):
            raise InputError(f"Height h={fc.h} is not a finite number.")
        if fc.h <= 0:
            raise InputError(f"Height h={fc.h} must be > 0 (distance above the ground plane).")
        if abs(float(fc.h)) > LENGTH_LIMIT_M:
            raise InputError(
                f"Height h={fc.h} m is above the size limit {LENGTH_LIMIT_M:g} m."
            )
    _check_mach_value(fc.mach)
    from ventorum.core.trust import check_mach_scope
    check_mach_scope(fc)


def check_alpha_sweep_values(condition: FlightCondition, alphas: Sequence[float] | np.ndarray) -> None:
    """Apply :func:`check_flight_condition_values` to each case of an angle-of-attack sweep.

    The cases are *condition* with ``alpha`` replaced by each value of
    *alphas*. They differ only in ``alpha``, so the first case gets all
    checks and the other cases get only the check of ``alpha``. The error
    and its message are the same as a call of
    :func:`check_flight_condition_values` for each case in order.

    Parameters
    ----------
    condition : FlightCondition
        Base condition of the sweep. Speed in m/s, angles in rad, density
        in kg/m^3, height in m.
    alphas : sequence of float or numpy.ndarray
        Angles of attack of the cases [rad].

    Raises
    ------
    ventorum.core.errors.InputError
        As :func:`check_flight_condition_values`.
    ventorum.core.errors.ValidityError
        As :func:`check_flight_condition_values`.
    """
    values = np.asarray(alphas, dtype=float).ravel()
    if values.size == 0:
        return
    check_flight_condition_values(dataclasses.replace(condition, alpha=float(values[0])))
    for a in values[1:]:
        _check_angle("alpha", float(a))


_checked_conditions: contextvars.ContextVar[frozenset[int] | None] = contextvars.ContextVar(
    "ventorum_checked_conditions", default=None)


@contextlib.contextmanager
def checked_conditions(conditions: Sequence[FlightCondition]) -> Iterator[None]:
    """Mark *conditions* as checked by :func:`check_flight_condition_values` while the block runs.

    A sweep checks its cases before it solves them (see
    :func:`check_alpha_sweep_values`). In the block,
    :func:`condition_is_checked` is True for these objects, so the solver
    does not check them again for each case. The mark holds only for these
    objects, only in this thread (context), and only while the block runs.
    The caller must keep the objects alive and must not change them in the
    block.

    Parameters
    ----------
    conditions : sequence of FlightCondition
        The checked conditions.
    """
    outer = _checked_conditions.get()
    ids = frozenset(id(c) for c in conditions)
    token = _checked_conditions.set(ids if outer is None else outer | ids)
    try:
        yield
    finally:
        _checked_conditions.reset(token)


def condition_is_checked(fc: FlightCondition) -> bool:
    """Return True if *fc* is in an active :func:`checked_conditions` block."""
    ids = _checked_conditions.get()
    return ids is not None and id(fc) in ids


def validate_flight_condition(fc: FlightCondition) -> None:
    """Check :class:`FlightCondition` values.

    The errors are those of :func:`check_flight_condition_values`. A
    stated Mach number at or above ``MACH_LIMIT_REFUSED`` (0.7) raises
    :class:`~ventorum.core.errors.ValidityError`. A speed above Mach 0.3, or
    a stated Mach number that does not agree with ``V_inf / a``, gives a
    ``RuntimeWarning``.
    """
    check_flight_condition_values(fc)
    from ventorum.core.constants import MACH_LIMIT_INCOMPRESSIBLE
    from ventorum.core.trust import isa_speed_of_sound, mach_speed_mismatch
    a_sound = isa_speed_of_sound(fc.rho)
    mach = fc.V_inf / a_sound
    if mach > MACH_LIMIT_INCOMPRESSIBLE:
        import warnings
        warnings.warn(
            f"Mach {mach:.2f} (V_inf={fc.V_inf} m/s, ISA speed of sound {a_sound:.1f} m/s at the air "
            f"density) is above the incompressible limit {MACH_LIMIT_INCOMPRESSIBLE}: the case is out of "
            "the valid envelope.",
            RuntimeWarning, stacklevel=3,
        )
    mismatch = mach_speed_mismatch(fc)
    if mismatch is not None:
        import warnings
        warnings.warn(mismatch, RuntimeWarning, stacklevel=3)


def _check_sweep(surf: LiftingSurface) -> None:
    """Refuse leading-edge sweep within SWEEP_MARGIN_RAD of pi/2 [rad]."""
    if abs(surf.sweep_le) >= math.pi / 2 - SWEEP_MARGIN_RAD:
        raise InputError(f"[{surf.name}] sweep_le must satisfy |sweep_le| < "
                         f"pi/2 - {SWEEP_MARGIN_RAD:g} rad.")


def _dense_matrix_limit() -> int:
    """Return the limit [bytes] of one dense float64 influence matrix.

    The limit is the physical memory of the machine, or
    MAX_DENSE_MATRIX_BYTES when the memory is not known.
    """
    try:
        from ventorum.hardware.detector import _get_total_ram_gb

        ram_gb = float(_get_total_ram_gb())
    except Exception:
        ram_gb = 0.0
    return int(ram_gb * 1024**3) if math.isfinite(ram_gb) and ram_gb > 0.0 else MAX_DENSE_MATRIX_BYTES


def _check_dense_matrix_size(n_panels: int, *, fold: bool = False) -> None:
    """Warn when the smallest dense work space of a mesh is larger than the physical memory.

    This is the early check, before a mesh or a lattice is solved. It counts
    the smallest dense work space that the geometry allows: the smallest
    per-solver number of dense float64 work matrices
    (:data:`DENSE_WORK_MATRICES`) on the unknown count, with the count
    folded by the symmetry plane when every surface is symmetric (*fold*).
    It never warns before the real work space of a solve passes the limit: a
    warning here means that even the smallest solve of this mesh passes the
    physical memory. The solve checks its exact work space with
    :func:`check_solve_memory` when the unknown count is known.

    The owner decided (decision of 2026-12-19: warn and solve when memory is
    short) that the solve is not refused.

    Parameters
    ----------
    n_panels : int
        Panel count of the mesh (both halves of a symmetric surface).
    fold : bool, optional
        True when every surface is symmetric, so the solve can fold the
        panels by the symmetry plane. Default False.
    """
    n = int(n_panels)
    if fold and n % 2 == 0:
        n //= 2
    memory = 8 * n**2 * min(DENSE_WORK_MATRICES.values())
    limit = _host_memory_limit()
    if memory > limit:
        from ventorum.utils.memory import warn_memory_short

        warn_memory_short(f"The dense work space of {int(n_panels)} panels (at least {n} unknowns)",
                          memory, limit, "the physical memory of this machine")


#: Dense float64 work arrays of the size (n_unknowns, n_unknowns) that one
#: solve of each solver holds at its peak [count]. The counts come from the
#: code (the arrays that are alive together at the peak), not from a fit. The
#: slow test ``test_estimate_is_at_least_the_measured_slope`` checks each count
#: against the measured slope of the peak between two sizes.
#:
#: * ``vlm``: the influence matrix of :func:`ventorum.solvers.core.assemble_vlm`
#:   and the LU copy of the dense solve in :func:`ventorum.solvers.core.solve_vlm`.
#: * ``linear``: the velocity tensor (n, n, 3) of
#:   :func:`ventorum.solvers.core._assemble_llt_linear` (3 arrays) and the
#:   system matrix of :func:`ventorum.solvers.core._linear_llt_matrix`. One
#:   single solve peaks at 4 (the dense solve reuses the memory of the
#:   assembly temporaries); the batch path peaks at 7 per case (the
#:   56 bytes per unknown squared of
#:   :func:`ventorum.solvers.core._llt_batch_case_bytes`, which stacks the
#:   matrices of the cases and their LU copy). The single count is the entry
#:   of ``DENSE_WORK_MATRICES``; ``DENSE_WORK_MATRICES_BATCH`` adds the batch
#:   count.
#: * ``nonlinear``: the velocity tensor (3), the Jacobian and its LU copy (or
#:   the matrix of the linear start and its LU copy, or the Jacobians of two
#:   iterations) (2) in :func:`ventorum.solvers.core.solve_llt_nonlinear`. The
#:   code count is 5; one more matrix is a margin that keeps the estimate an
#:   upper bound of the measured slope. With
#:   ``SolverSettings.nonlinear_low_memory=True`` the
#:   blockwise solve keeps only the Jacobian and its LU copy
#:   (:data:`NONLINEAR_LOW_MEMORY_MATRICES` = 2, 16 bytes per unknown
#:   squared) as n-by-n arrays; its estimate adds the block term and the
#:   state term (see :func:`dense_work_bytes`).
#: * ``panel3d``: at the peak, the Trefftz strip terms of
#:   :func:`ventorum.panel3d.post._trefftz_strip_terms` hold the distance
#:   matrix, its denominator and the two returned arrays, next to the
#:   retained body system, its work copy (the LU factors), the wake strip
#:   matrix and the ground image of
#:   :meth:`ventorum.panel3d.solver.PanelSolver._ensure_direct` (the half mesh
#:   keeps one parity of the condition, or two body systems when the flow has
#:   asymmetric columns). The slow slope test checks that 4 is an upper bound
#:   of the measured slope.
DENSE_WORK_MATRICES = {
    "vlm": 2,
    "linear": 4,
    "nonlinear": 6,
    "panel3d": 4,
}

#: Dense float64 work arrays of the size (n_unknowns, n_unknowns) [count] of
#: the nonlinear lifting-line low-memory path
#: (``SolverSettings.nonlinear_low_memory=True``): the Jacobian and the LU
#: copy of the dense solve of a Newton step (or the matrix of the linear
#: start and its LU copy), 2 arrays, 16 bytes per unknown squared. This
#: count is the coefficient of n squared of the low-memory estimate.
NONLINEAR_LOW_MEMORY_MATRICES = 2

#: Float64 arrays of the size (rows, n_unknowns) [count] that are alive with
#: one block of the low-memory path, with *rows* the block size
#: (``ventorum.solvers.core._LLT_BLOCK_ROWS``, at most the unknown count).
#: The code count is 4: the block of the velocity tensor (rows, n, 3) is 3
#: arrays, and the Jacobian rows (``jacobian_block`` in
#: :func:`ventorum.solvers.core.solve_llt_nonlinear`) or the rows of the linear
#: start are one contraction of the block. The count is that of the compiled
#: tensor kernels (Numba, Cython), which write the block directly. With the
#: numpy reference kernels the loads set the peak: the
#: Trefftz-plane kernel keeps full arrays of points by vortices, so the option
#: does not lower it. The PyTorch and Tenuon kernels build the tensor per source
#: of a block (up to 4 sources per unknown). This count does not include these
#: arrays.
NONLINEAR_LOW_MEMORY_BLOCK_ARRAYS = 4

#: Float64 values per unknown [count] of the arrays of the size n_unknowns
#: (the state term) of the low-memory path, counted from the code as an
#: upper bound. The Newton states: the current state and up to four trial
#: states of a line-search batch (``_LLT_TRIAL_BATCH``), 10 values each (W 3,
#: W.n, W.a_s, ``|W_s|``, alpha, Cl, the residual and dCl/dalpha): 50.
#: The Newton and line-search vectors: the iterate, the step, the trial
#: iterate, the fixed-point iterate and its difference, and up to 15 trial
#: vectors (10 damping factors and 5 fixed-point factors): 20. The strip
#: data of the unknowns (strip index, dl, area, normal, chord direction, chord,
#: a0, alpha_L0, chord axis and zero-lift direction of the section relation,
#: section point and self correction: 26) and the onset terms (onset rows,
#: scale, slopes, onset: 8): 34. The influence: the
#: evaluation points (3) and the target cores (2), the sources of
#: :func:`ventorum.aero.system.build_sources` (up to 4 horseshoes per
#: unknown, both halves of a symmetric lattice and their ground images, 26
#: values each: 104) and the arrays that each compiled-kernel call packs (up
#: to 9 values per horseshoe: the squared core radius, the leg ends of
#: chained legs, the group and the chain flags: 36): 145. The restart of
#: :meth:`ventorum.solvers.nonlinear.NonlinearLLTSolver.solve_circulation`
#: (the linear start, 4 scaled starts, the best circulation and angles and
#: the panel circulation): 8. The state of the solves with the onset-speed
#: rule that stays while the full relation runs, with its start (circulation
#: and angles of the panels and strips, velocities of the panels and of the
#: section points): 15. The sum is 272; the constant is 320, which keeps a
#: margin for the small index arrays and temporaries that the list does not
#: name.
NONLINEAR_LOW_MEMORY_STATE_VALUES = 320

#: Dense float64 work arrays of the batch path [count]. The count is the
#: same as :data:`DENSE_WORK_MATRICES` except for the linear lifting line:
#: its batch stacks the matrices of the cases and their LU copy (7 per case,
#: the 56 bytes per unknown squared of
#: :func:`ventorum.solvers.core._llt_batch_case_bytes`), against 4 for one
#: single solve.
DENSE_WORK_MATRICES_BATCH = {
    **DENSE_WORK_MATRICES,
    "linear": 7,
}

#: Element size [B] of one value of the dense work arrays on the GPU path, by
#: precision name [-]. float32 stores 4 bytes and float64 stores 8 bytes.
GPU_PRECISION_ITEMSIZE = {"float32": 4, "float64": 8}

#: Solvers whose GPU device term comes from measured device peaks
#: (:mod:`ventorum.utils.gpu_peak_records`, see :func:`gpu_dense_work_bytes`).
#: The GPU lattice paths hold more device arrays than the CPU counts of
#: :data:`DENSE_WORK_MATRICES` (the device lattice caches among them). The
#: 3D panel solver uses the CPU counts with the element size of the GPU
#: precision.
GPU_MEASURED_SOLVERS = ("vlm", "linear", "nonlinear")

#: Margin of the GPU device term of the lattice solvers over their largest
#: measured device peaks [-]: 5 %. The owner decided that this term is
#: set from the measured device peaks over the size range plus a small
#: margin. The term is rounded up to a whole byte per unknown squared.
GPU_LLT_PEAK_MARGIN = 0.05

#: Constant host memory of one GPU solve process [B]: the one-time runtime
#: buffers of PyTorch, CUDA, cuSOLVER and NVIDIA Warp (their first calls, the
#: CUDA context and the loaded modules). This term is the largest measured
#: cold host peak of one process over the GPU cases, rounded up to the next
#: MiB (281 MiB). The largest peak is a sweep case that imported matplotlib
#: through analyze_sweep; a sweep that does not plot no longer imports
#: matplotlib, so this term is an upper bound for a process that does not plot
#: and covers a process that plots. The O(n) host arrays of a lattice and the transient
#: leg join arrays are not in this term.
GPU_HOST_FIXED_BYTES = 281 * 1024 ** 2

#: Bytes per unknown squared [B] of the cached float64 fixed-points tensor of
#: the VLM GPU path (:func:`ventorum.gpu.engine._fixed_points`) for one point
#: set: three velocity components and 8 bytes per unknown column. A lattice
#: without hinge nodes has three point sets (the force points and the two leg
#: midpoints); a lattice with hinge nodes has five point sets (the force
#: points and the four leg midpoints).
VLM_FIXED_POINTS_BYTES_PER_POINT_SET = 24
#: Bytes per unknown squared [B] of the cached float64 fixed-points tensor
#: without hinge nodes: three point sets of
#: :data:`VLM_FIXED_POINTS_BYTES_PER_POINT_SET` bytes (72 bytes). With hinge
#: nodes the tensor has five point sets and 120 bytes per unknown squared
#: (:func:`vlm_fixed_points_bytes`).
VLM_FIXED_POINTS_BYTES_PER_UNKNOWN2 = 3 * VLM_FIXED_POINTS_BYTES_PER_POINT_SET
#: Largest size [B] of the cached float64 VLM fixed-points tensor on the
#: device. Above it the GPU path keeps no cache
#: (:data:`ventorum.gpu.engine.FIXED_POINTS_BYTES`).
VLM_FIXED_POINTS_CACHE_LIMIT_BYTES = 768 * 1024 ** 2


def dense_work_bytes(n_unknowns: int, solver: str, *, itemsize: int = 8, batch: bool = False,
                     low_memory: bool = False) -> int:
    """Return the estimated peak dense work space of one solve [bytes].

    Parameters
    ----------
    n_unknowns : int
        Number of unknowns of the solve after symmetry [-]. For the 3D panel
        method this is the number of solved panels of the mesh (the half
        mesh when the flow and the geometry are symmetric).
    solver : str
        Solver name: ``"vlm"``, ``"linear"``, ``"nonlinear"`` or
        ``"panel3d"`` (the keys of :data:`DENSE_WORK_MATRICES`).
    itemsize : int, optional
        Bytes of one element of the dense arrays [B]: 8 (default) for the
        float64 CPU arrays, 4 for a float32 GPU solve.
    batch : bool, optional
        False (default) for one single solve, True for the batch path (see
        :data:`DENSE_WORK_MATRICES_BATCH`).
    low_memory : bool, optional
        False (default). True selects the low-memory estimate of the
        nonlinear lifting line (see Returns). The other solvers ignore it.

    Returns
    -------
    int
        ``itemsize * n_unknowns**2 * count`` [bytes], with *count* the entry
        of :data:`DENSE_WORK_MATRICES` (or :data:`DENSE_WORK_MATRICES_BATCH`
        with *batch* True) for *solver*. The low-memory estimate of the
        nonlinear lifting line is ``itemsize * (2 n^2 + 4 r n + 320 n)``
        with *n* the unknown count and *r* the block rows (the block size of
        :mod:`ventorum.solvers.core`, at most *n*): the n-by-n arrays
        (:data:`NONLINEAR_LOW_MEMORY_MATRICES`), the block term
        (:data:`NONLINEAR_LOW_MEMORY_BLOCK_ARRAYS`) and the state term
        (:data:`NONLINEAR_LOW_MEMORY_STATE_VALUES`). The sum of the three
        terms is an upper bound of the peak of one case with the compiled
        kernels, because the block arrays and the LU copy are not alive at
        the same time. It does not include the loads of the other cases of a
        batch.

    Raises
    ------
    ValueError
        If *solver* is not a key of :data:`DENSE_WORK_MATRICES`.
    """
    table = DENSE_WORK_MATRICES_BATCH if batch else DENSE_WORK_MATRICES
    try:
        n_matrices = table[solver]
    except KeyError:
        raise ValueError(
            f"Unknown solver {solver!r} for a memory estimate; "
            f"use one of {tuple(DENSE_WORK_MATRICES)}."
        ) from None
    if low_memory and solver == "nonlinear":
        return int(itemsize) * _low_memory_values(int(n_unknowns))
    return int(itemsize) * int(n_unknowns) ** 2 * int(n_matrices)


def _low_memory_values(n: int) -> int:
    """Return the values [count] of the low-memory nonlinear estimate for *n* unknowns.

    The sum of the n-by-n arrays, the block term and the state term (see
    :func:`dense_work_bytes`). The block size is read from
    :mod:`ventorum.solvers.core` at each call.
    """
    from ventorum.solvers.core import _LLT_BLOCK_ROWS

    rows = min(max(1, int(_LLT_BLOCK_ROWS)), n)
    return (NONLINEAR_LOW_MEMORY_MATRICES * n * n + NONLINEAR_LOW_MEMORY_BLOCK_ARRAYS * rows * n
            + NONLINEAR_LOW_MEMORY_STATE_VALUES * n)


#: Values per unknown squared [count] of one set of fixed velocity tensors on the GPU: the tensor (n, n, 3)
#: and its normal part (n, n) (see :meth:`ventorum.gpu.engine.DeviceLattice.fixed`).
_FIXED_SET_VALUES = 4


def _record_kind(solver: str, section_points: bool = True, section_check: bool = False) -> str:
    """Return the kind of a solve in the keys of :mod:`ventorum.utils.gpu_peak_records`."""
    if solver == "vlm":
        return "section_check" if section_check else "lattice"
    return "weissinger" if section_points else "quarter_chord"


def _gpu_peak_records(solver: str, itemsize: int, kernels: str | None, kind: str) -> tuple[float, float, float]:
    """Return the records of one case per unknown squared [B]: solve peak, device lattice caches and warm peak.

    The first parameters are those of :func:`gpu_bytes_per_unknown2`, and
    *kind* is the result of :func:`_record_kind`. The values have no margin.
    The warm peak is the memory above the device data that the lattice keeps:
    each further case of a batch adds it. A kernel backend without a record
    gets the largest values.
    """
    if solver not in GPU_MEASURED_SOLVERS:
        raise ValueError(f"No measured GPU device term for the solver {solver!r}; "
                         f"use one of {GPU_MEASURED_SOLVERS}.")
    from ventorum.utils.gpu_peak_records import (
        CACHE_BYTES_PER_UNKNOWN2,
        PEAK_BYTES_PER_UNKNOWN2,
        WARM_BYTES_PER_UNKNOWN2,
    )

    precision = "float32" if int(itemsize) <= GPU_PRECISION_ITEMSIZE["float32"] else "float64"
    if kernels is None:
        from ventorum import gpu

        kernels = gpu.kernel_backend("lattice")
    values = {}
    for name in ("warp", "torch"):
        key = (solver, precision, name, kind)
        peak = float(PEAK_BYTES_PER_UNKNOWN2[key])
        if name == "torch" and kind == "quarter_chord":
            # The margin is not on the fixed set (see gpu_bytes_per_unknown2).
            full = float(PEAK_BYTES_PER_UNKNOWN2[(solver, precision, name, "weissinger")])
            peak = max(peak, full - _FIXED_SET_VALUES * int(itemsize) / (1.0 + GPU_LLT_PEAK_MARGIN))
        values[name] = (peak, float(CACHE_BYTES_PER_UNKNOWN2[key]), float(WARM_BYTES_PER_UNKNOWN2[key]))
    return values.get(kernels, tuple(max(column) for column in zip(*values.values())))


def gpu_bytes_per_unknown2(solver: str, itemsize: int, kernels: str | None = None, *,
                           section_points: bool = True, section_check: bool = False) -> int:
    """Return the GPU device term per unknown squared [B] of the solve of one lattice case, without the polar tables.

    The term is the largest measured device solve peak per unknown squared
    of :data:`ventorum.utils.gpu_peak_records.PEAK_BYTES_PER_UNKNOWN2` for
    the solver, the precision, the kernel backend and the kind of section
    points, times ``1 + GPU_LLT_PEAK_MARGIN``, rounded up to a whole byte.
    ``validation/gpu_memory_peaks.py`` measures the peaks
    (``torch.cuda.max_memory_allocated``, one solve per process, over the
    size range and the cases of the script) and writes that module. The
    solve peak is the device memory of a solve of a lattice without device
    data, so it includes the device lattice caches (the fixed velocity
    tensor and its normal part in the solve precision). The section polar
    tables do not grow with the square of the unknown count: the record
    leaves them out, and :func:`gpu_dense_work_bytes` adds those of the
    lattice. The value of the vortex lattice also leaves out the fixed
    velocities at the load points (:func:`vlm_fixed_points_bytes`): its loads
    make them after the solve has freed its matrices
    (see :func:`gpu_dense_work_bytes`). The PyTorch kernels need the memory
    of the Warp kernels or more.

    Parameters
    ----------
    solver : str
        ``"vlm"``, ``"linear"`` or ``"nonlinear"`` (:data:`GPU_MEASURED_SOLVERS`).
    itemsize : int
        Bytes of one element of the dense device arrays [B]: 4 or less
        selects the float32 record, a larger value the float64 record.
    kernels : str or None, optional
        GPU kernel backend, ``"warp"`` or ``"torch"``. None (default) uses the
        lattice backend that is selected now
        (:func:`ventorum.gpu.kernel_backend`). A backend without a record
        (Tenuon, or no GPU) uses the largest record of the solver and the
        precision.
    section_points : bool, optional
        For the lifting line. True (default) when a strip uses the
        three-quarter-chord points of Weissinger in its section equation, the
        default rule. False for a lattice whose strips all use the
        quarter-chord points
        (:func:`ventorum.gpu.memory.uses_section_points`): it has one set of
        fixed velocity tensors less, and its own records. With the PyTorch
        kernels its term is not below the term with section points less one
        fixed set. These kernels make float64 copies of the velocity tensor,
        and the allocator gives parts of the freed copy to the Jacobian and
        its factors. The next copy then needs new memory from the driver,
        which the peak of the tensors does not show.
    section_check : bool, optional
        For the vortex lattice. True for a solve with fixed control points in
        ground effect (:class:`ventorum.solvers.vlm_settings.VLMSettings`),
        which also solves the full system of both halves in float64
        (:func:`ventorum.gpu.engine.check_section_ground`). The unknowns are
        then all panels of the lattice. Default False.

    Returns
    -------
    int
        Device bytes per unknown squared [B].

    Raises
    ------
    ValueError
        If *solver* is not in :data:`GPU_MEASURED_SOLVERS`.
    """
    peak = _gpu_peak_records(solver, itemsize, kernels, _record_kind(solver, section_points, section_check))[0]
    return int(math.ceil(peak * (1.0 + GPU_LLT_PEAK_MARGIN)))


def gpu_cases_together(cases: int, n_unknowns: int, solver: str, itemsize: int) -> int:
    """Return how many cases of a lattice GPU batch have their matrices on the GPU at the same time [-].

    The nonlinear lifting line computes all cases of a batch together. The
    linear lifting line and the vortex lattice work in chunks
    (:func:`ventorum.gpu.engine.linear_chunks`,
    :func:`ventorum.gpu.engine.vlm_chunks`), and each chunk uses the memory
    of the chunk before it.

    Parameters
    ----------
    cases : int
        Number of cases of the batch [-].
    n_unknowns : int
        Number of unknowns of each case after symmetry [-].
    solver : str
        ``"vlm"``, ``"linear"`` or ``"nonlinear"``.
    itemsize : int
        Bytes of one element of the dense device arrays [B].

    Returns
    -------
    int
        Number of cases of the largest chunk.
    """
    if cases <= 1 or solver == "nonlinear":
        return max(int(cases), 1)
    from ventorum.gpu import engine

    chunks = engine.vlm_chunks if solver == "vlm" else engine.linear_chunks
    first, last = next(iter(chunks(int(cases), int(n_unknowns), int(itemsize))))
    return last - first


@dataclasses.dataclass(frozen=True)
class _DeviceNeed:
    """Device memory of a GPU solve with measured peaks as a function of its number of cases.

    The lattice, the kernel backend and the records are read once, when the
    object is made (:func:`_device_need`). A solve has two steps: the systems
    with their factors, and then the loads. The step with the larger need
    gives the device term.

    Attributes
    ----------
    one : float
        Measured solve peak of one case per unknown squared [B], without margin.
    further : float
        Measured memory of each further case on the GPU at the same time, per unknown squared [B].
    together : int
        Largest number of cases on the GPU at the same time [-].
    unknowns2 : int
        Square of the number of unknowns [-].
    tables : int
        Bytes that do not depend on the number of cases (the section polar tables) [B].
    loads : int
        Bytes of the second step [B]. The loads of the vortex lattice keep their fixed velocities on the GPU.
        The loads of the lifting line need less than its solve: 0.
    held : int
        Bytes of both steps that are on the GPU already [B].
    held_points : int
        Bytes of the second step alone that are on the GPU already [B].
    """

    one: float
    further: float
    together: int
    unknowns2: int
    tables: int
    loads: int = 0
    held: int = 0
    held_points: int = 0

    def bytes(self, cases: int) -> int:
        """Return the device memory that a batch of *cases* cases needs in addition to the held data [B]."""
        count = min(max(int(cases), 1), self.together)
        per = (self.one + (count - 1) * self.further) * (1.0 + GPU_LLT_PEAK_MARGIN)
        solve = int(math.ceil(per)) * self.unknowns2 + self.tables
        return max(solve, self.loads - self.held_points) - self.held

    def largest(self, cases: int, room: float) -> int:
        """Return the largest number of cases, at most *cases*, with a device term of at most *room* [B] [-]."""
        if self.bytes(cases) <= room:
            return int(cases)
        return bisect.bisect_right(range(1, min(int(cases), self.together)), room, key=self.bytes)


def _device_need(n_unknowns: int, solver: str, itemsize: int, *, kernels: str | None = None, lattice=None,
                 cases: int = 1, condition=None, ground=None, held: bool = False) -> _DeviceNeed:
    """Return the device memory of a lattice GPU solve (the parameters of :func:`gpu_dense_work_bytes`)."""
    if kernels is None:
        from ventorum import gpu

        kernels = gpu.kernel_backend("lattice")
    n = int(n_unknowns)
    n2 = n ** 2
    together = gpu_cases_together(int(cases), n, solver, itemsize)
    tables = kept = 0
    precision, stretched = _precision_name(itemsize), bool(getattr(condition, "mach", None))
    if lattice is not None:
        from ventorum.gpu import memory

        tables = memory.polar_table_bytes(lattice, solver, n)
        if held:
            kept = memory.held_bytes(lattice, precision, solver, n, stretched)
    if solver != "vlm":
        kind = _record_kind(solver, lattice is None or memory.uses_section_points(lattice))
        peak, _, warm = _gpu_peak_records(solver, itemsize, kernels, kind)
        return _DeviceNeed(peak, warm, together, n2, int(tables), held=kept)
    peak, caches, warm = _gpu_peak_records(solver, itemsize, kernels, _record_kind(solver))
    panels, sets, kept_points = n, 3, 0
    if lattice is not None:
        panels = memory.load_panels(lattice, n, condition, ground)
        sets = 3 if lattice.a_kink is None else 5
        if held:
            kept_points = memory.held_point_bytes(lattice, precision, panels, stretched)
        if lattice.fixed_control_points and ground is not None:
            # The check of the section slope solves the system of all panels, one case at a time.
            peak, caches, _ = _gpu_peak_records(solver, itemsize, kernels, _record_kind(solver, section_check=True))
            full = int(lattice.n_panels)
            peak, caches = peak * full ** 2 / max(n2, 1), caches * full ** 2 / max(n2, 1)
            if held and full != n:
                kept += memory.fixed_tensor_bytes(lattice, precision, full, stretched)
    points = 0 if _tenuon_loads(kernels, precision, lattice) else vlm_fixed_points_bytes(panels, point_sets=sets)
    loads = _load_term(caches, points / max(n2, 1)) * n2 + int(tables)
    return _DeviceNeed(peak, warm, together, n2, int(tables), loads, kept, kept_points)


def _load_term(caches: float, points: float) -> int:
    """Return the device term of the vortex-lattice loads per unknown squared [B]: caches and fixed velocities."""
    return int(math.ceil((caches + points) * (1.0 + GPU_LLT_PEAK_MARGIN)))


def _tenuon_loads(kernels: str | None, precision: str, lattice) -> bool:
    """Return True if the Tenuon kernels compute the velocities of the loads: they keep no fixed velocities."""
    if kernels != "tenuon":
        return False
    from ventorum.gpu.engine import step_backend

    chains = getattr(lattice, "leg_next", None) is not None
    return step_backend("induced", precision, chains=chains) == "tenuon"


def gpu_dense_work_bytes(n_unknowns: int, solver: str, *, itemsize: int, batch: bool = False,
                         kernels: str | None = None, lattice=None, cases: int = 1, condition=None, ground=None,
                         held: bool = False) -> int:
    """Return the device term of one GPU solve [bytes]: the dense device work space of one case or of a batch.

    For the lattice solvers (:data:`GPU_MEASURED_SOLVERS`) the term is
    :func:`gpu_bytes_per_unknown2` times ``n_unknowns**2``: the measured
    device solve peak with its margin, which includes the device lattice
    caches of a first solve (see the user guide). With *lattice*, the term
    of a lifting line is that of its section points
    (:func:`ventorum.gpu.memory.uses_section_points`), and it adds the section
    polar tables of the lattice
    (:func:`ventorum.gpu.memory.polar_table_bytes`): they are small for a
    wing with one polar, and large for a wing with other polars at two
    sections, which has a blended polar on each strip.

    A batch (*cases* above 1) needs more. Each case that the GPU computes
    together with the first one adds the measured warm peak
    (:data:`ventorum.utils.gpu_peak_records.WARM_BYTES_PER_UNKNOWN2`). The
    nonlinear batch holds all its cases together, and the other batches the
    cases of one chunk (:func:`gpu_cases_together`). The margin applies to
    the sum. A chunk of four or more cases shares one factorisation, so it
    can need less than this count.

    The vortex lattice frees its matrices before the loads. The loads keep
    the fixed velocities at the load points
    (:func:`vlm_fixed_points_bytes`), up to a limit. The term is the larger
    need of the two steps: the solve, or the device lattice caches with these
    velocities.

    The 3D panel solver uses :func:`dense_work_bytes` with *itemsize* (the
    CPU counts with the element size of the GPU precision) for one case.

    Parameters
    ----------
    n_unknowns : int
        Number of unknowns of the solve after symmetry [-].
    solver : str
        Solver name (see :func:`dense_work_bytes`).
    itemsize : int
        Bytes of one element of the dense device arrays [B]: 4 for float32,
        8 for float64.
    batch : bool, optional
        False (default) for one single solve, True for the batch path.
    kernels : str or None, optional
        GPU kernel backend of a lattice solve (see
        :func:`gpu_bytes_per_unknown2`). None (default) uses the backend that
        is selected now.
    lattice : VortexLattice or None, optional
        The lattice of the solve, for its section points, hinge nodes and
        polar tables. None (default) takes the default section points, no
        hinge nodes and no tables. The 3D panel solver does not use it.
    cases : int, optional
        Number of cases of a lattice GPU batch [-]. Default 1. The 3D panel
        solver does not use it.
    condition : FlightCondition or None, optional
        The flight condition of the solve, or one of a batch. The loads of a
        symmetric vortex lattice need the velocities of one half only. None
        (default) takes the half when the unknowns are folded.
    ground : GroundPlane or None, optional
        The ground plane of *condition*. In ground effect a vortex lattice
        with fixed control points needs more
        (:func:`gpu_bytes_per_unknown2`, *section_check*). Default None.
    held : bool, optional
        False (default). True leaves out the device data that *lattice*
        already holds on the GPU for this solve
        (:func:`ventorum.gpu.memory.held_bytes`,
        :func:`ventorum.gpu.memory.held_point_bytes`).

    Returns
    -------
    int
        Device term [bytes].

    Raises
    ------
    ValueError
        If *solver* is not a key of :data:`DENSE_WORK_MATRICES`.
    """
    if solver not in GPU_MEASURED_SOLVERS:
        return dense_work_bytes(n_unknowns, solver, itemsize=itemsize, batch=batch)
    return _device_need(n_unknowns, solver, itemsize, kernels=kernels, lattice=lattice, cases=cases,
                        condition=condition, ground=ground, held=held).bytes(cases)


#: Part of the free device memory that one part of a divided GPU batch can take [-] (:func:`gpu_part_cases`).
#: A smaller part costs little time. The rest is for the unused parts of the allocator segments, for the
#: arrays that grow with the number of unknowns only, and for other processes on the GPU.
GPU_PART_FRACTION = 0.8


def gpu_part_cases(n_unknowns: int, solver: str, *, dtype, lattice, cases: int, condition=None, ground=None) -> int:
    """Return how many of the next *cases* cases of a GPU batch the GPU solves as one part, at least one [-].

    The GPU pipeline calls this function for a batch that does not fit in
    the free device memory as a whole. The device term of the part
    (:func:`gpu_dense_work_bytes`), without the device data that the lattice
    already holds, is at most :data:`GPU_PART_FRACTION` of the free device
    memory. The result is 1 when only one case or no case fits: the memory
    check of the part decides then (:func:`check_solve_memory`).

    Parameters
    ----------
    n_unknowns : int
        Number of unknowns of each case after symmetry [-].
    solver : str
        ``"vlm"``, ``"linear"`` or ``"nonlinear"`` (:data:`GPU_MEASURED_SOLVERS`).
    dtype : optional
        Precision of the solve (see :func:`check_solve_memory`).
    lattice : VortexLattice
        The lattice of the solve.
    cases : int
        Number of cases that are not solved yet [-].
    condition, ground : optional
        One flight condition of these cases and its ground plane (see
        :func:`gpu_dense_work_bytes`).

    Returns
    -------
    int
        Number of cases of the part.
    """
    need = _device_need(n_unknowns, solver, _precision_itemsize(dtype), lattice=lattice, cases=cases,
                        condition=condition, ground=ground, held=True)
    return max(need.largest(cases, GPU_PART_FRACTION * _free_device_memory()), 1)


#: Thread-local memory values of one solve or sweep (see :func:`_memory_query_scope`).
_memory_query = threading.local()


@contextlib.contextmanager
def _memory_query_scope() -> Iterator[None]:
    """Reuse the memory values of the machine in all checks of one solve or sweep.

    A solve can make several device checks, for example one per group of
    cases in the GPU pipeline. The first check in the block queries the free
    device memory and the other checks reuse that value. (The checks before
    the GPU path compare only the host memory and make no query.) The
    physical memory of the machine is read once in the same way. A nested
    block shares the value of the outer block. Outside
    the block every check reads the current memory state. A release of the
    cached GPU data (:func:`ventorum.gpu.memory.release`) inside the block
    makes the next check read the memory again
    (:func:`_forget_free_device_memory`).

    Yields
    ------
    None
    """
    depth = getattr(_memory_query, "depth", 0)
    if depth:
        _memory_query.depth = depth + 1
        try:
            yield
        finally:
            _memory_query.depth = depth
        return
    _memory_query.depth = 1
    _memory_query.free_bytes = _memory_query.host_bytes = None
    try:
        yield
    finally:
        _memory_query.depth = 0
        _memory_query.free_bytes = _memory_query.host_bytes = None


def _forget_free_device_memory() -> None:
    """Make the next device check of the current memory query block read the free memory again.

    :func:`ventorum.gpu.memory.release` calls it, because a release changes
    the free device memory: the second try of a GPU path after a short device
    memory then sees the memory that the release freed. The GPU pipeline
    calls it after each group of cases, because the device data of the group
    stay on the GPU. Outside a block it does nothing.
    """
    if getattr(_memory_query, "depth", 0):
        _memory_query.free_bytes = None


def _host_memory_limit() -> int:
    """Return :func:`_dense_matrix_limit` [B], reused inside :func:`_memory_query_scope`."""
    if not getattr(_memory_query, "depth", 0):
        return _dense_matrix_limit()
    if _memory_query.host_bytes is None:
        _memory_query.host_bytes = _dense_matrix_limit()
    return _memory_query.host_bytes


def _free_device_memory() -> int:
    """Return the free device memory [B], reused inside :func:`_memory_query_scope`."""
    from ventorum.gpu import memory as gpu_memory

    if not getattr(_memory_query, "depth", 0):
        return int(gpu_memory.free_device_bytes())
    value = getattr(_memory_query, "free_bytes", None)
    if value is None:
        value = int(gpu_memory.free_device_bytes())
        _memory_query.free_bytes = value
    return int(value)


def gpu_host_bytes(n_unknowns: int, solver: str, *, batch: bool = False,
                   low_memory: bool = False) -> int:
    """Return the estimated host memory of one GPU solve [bytes].

    The estimate is :data:`GPU_HOST_FIXED_BYTES`, the measured one-time
    runtime buffers of a GPU solve process, plus one CPU dense case for the
    nonlinear lifting line (:func:`dense_work_bytes` with float64 arrays):
    the GPU Newton solve can hand an unsettled case to the CPU, and the CPU
    then solves that case on the host.

    Parameters
    ----------
    n_unknowns : int
        Number of unknowns of the solve after symmetry [-].
    solver : str
        Solver name (see :func:`dense_work_bytes`).
    batch : bool, optional
        False (default) for one single solve, True for the batch path (the
        nonlinear solver has the same count on both paths).
    low_memory : bool, optional
        False (default). True uses the low-memory nonlinear estimate for the
        CPU fallback case (2 dense matrices plus the block and state terms,
        see :func:`dense_work_bytes`).

    Returns
    -------
    int
        Host memory estimate [bytes].

    Raises
    ------
    ValueError
        If *solver* is not a key of :data:`DENSE_WORK_MATRICES`.
    """
    if solver not in DENSE_WORK_MATRICES:
        raise ValueError(
            f"Unknown solver {solver!r} for a memory estimate; "
            f"use one of {tuple(DENSE_WORK_MATRICES)}."
        )
    host = GPU_HOST_FIXED_BYTES
    if solver == "nonlinear":
        host += dense_work_bytes(n_unknowns, solver, itemsize=8, batch=batch, low_memory=low_memory)
    return int(host)


def vlm_fixed_points_bytes(n_unknowns: int, *, point_sets: int = 3) -> int:
    """Return the device bytes [B] of the cached VLM fixed-points tensor.

    The float64 cache has ``point_sets * 24 * n**2`` bytes, with *n* the
    unknown count after symmetry. A lattice without hinge nodes has three
    point sets (the force points and the two leg midpoints), 72 bytes per
    unknown squared; a lattice with hinge nodes has five point sets, 120
    bytes per unknown squared. The GPU path keeps the cache only when its
    size is at most :data:`VLM_FIXED_POINTS_CACHE_LIMIT_BYTES`; above that
    limit (n = 3344 without hinge nodes, n = 2590 with them) the result is 0
    (no cache).

    Parameters
    ----------
    n_unknowns : int
        Number of unknowns of the VLM solve after symmetry [-].
    point_sets : int, optional
        Number of point sets per panel [-]: 3 (default) without hinge
        nodes, 5 with hinge nodes.

    Returns
    -------
    int
        Device bytes of the cache [bytes], or 0 when the cache is not kept.
    """
    size = int(point_sets) * VLM_FIXED_POINTS_BYTES_PER_POINT_SET * int(n_unknowns) ** 2
    return size if size <= VLM_FIXED_POINTS_CACHE_LIMIT_BYTES else 0


def _precision_itemsize(dtype) -> int:
    """Return the element size [B] of a GPU precision (a name or a dtype)."""
    if isinstance(dtype, str):
        name = dtype.strip().lower()
        for precision, itemsize in GPU_PRECISION_ITEMSIZE.items():
            if name == precision or name.endswith(precision):
                return int(itemsize)
        if name in ("32", "single"):
            return int(GPU_PRECISION_ITEMSIZE["float32"])
        if name in ("64", "double"):
            return int(GPU_PRECISION_ITEMSIZE["float64"])
        try:
            return int(np.dtype(dtype).itemsize)
        except TypeError:
            return int(GPU_PRECISION_ITEMSIZE["float64"])
    itemsize = getattr(dtype, "itemsize", None)
    if isinstance(itemsize, int) and not isinstance(itemsize, bool):
        return int(itemsize)
    if not isinstance(dtype, (int, np.integer)):
        # A numpy scalar type (np.float32) has an itemsize descriptor, not an
        # int; its dtype gives the element size.
        try:
            return int(np.dtype(dtype).itemsize)
        except TypeError:
            pass
    return _precision_itemsize(str(dtype))


def _precision_name(itemsize: int) -> str:
    """Return the precision name of an element size [B]."""
    return "float32" if itemsize == GPU_PRECISION_ITEMSIZE["float32"] else "float64"


def _solve_memory_device(device: str | None, dtype, host_only: bool = False) -> tuple[str, int, str, int]:
    """Return (device, limit [B], limit source, element size [B]) of the memory check.

    The solve device is *device*, or the Ventorum device setting: a forced
    ``"gpu"`` setting checks the free device memory with the element size of
    the selected precision. The ``"auto"`` setting and every CPU solve use
    the physical memory with float64 arrays, because the device is not known
    before the GPU dispatch decision: the early checks do not import PyTorch
    or ask the GPU. The GPU pipeline checks the device memory after its
    dispatch decision (see :func:`ventorum.gpu.pipeline.solve_batch`).

    With *host_only* the check of a GPU solve does not read the free device
    memory (the limit is then 0 and has no use, and neither has the element
    size), and a forced ``"gpu"`` setting without a usable GPU gives the check
    of the CPU solve.
    """
    if device is None:
        from ventorum import gpu

        device = "gpu" if gpu.get_device() == "gpu" and (not host_only or gpu.available()) else "cpu"
    if str(device).strip().lower() != "gpu":
        return "cpu", _host_memory_limit(), "the physical memory of this machine", 8
    if host_only:
        return "gpu", 0, "the free device memory of this GPU", 8
    if dtype is None:
        from ventorum import gpu

        dtype = gpu.get_precision()
    itemsize = _precision_itemsize(dtype)
    return "gpu", _free_device_memory(), "the free device memory of this GPU", int(itemsize)


def check_solve_memory(n_unknowns: int, solver: str, *, device: str | None = None, dtype=None,
                       batch: bool = False, low_memory: bool = False, full_tensor: bool = False,
                       raise_short: bool = False, lattice=None, host_only: bool = False,
                       cases: int = 1, condition=None, ground=None) -> None:
    """Warn when the dense work space of one solve is larger than the memory.

    The dense estimate is :func:`dense_work_bytes`: the dense arrays that the
    solver holds at its peak, on the unknown count after symmetry. *device*
    and *dtype* select the memory and the element size: a solve that runs on
    the GPU is checked against the free device memory with the element size
    of the selected precision (float32 or float64), because its dense
    matrices live in device memory (:func:`gpu_dense_work_bytes`: the GPU
    lattice solvers use their measured device peaks with a margin). The
    other dense solves are checked
    against the physical memory with float64 arrays. A GPU solve also has a
    host term (:func:`gpu_host_bytes`): the constant one-time runtime
    buffers and, for the nonlinear lifting line, one CPU dense case for a
    case that the solve can hand to the CPU. The host term is checked
    against the physical memory of the machine. The warning gives the
    estimate, the limit and the memory; the owner decided (decision of
    2026-12-19: warn and solve when memory is short) that the solve is not
    refused. With *low_memory* True the CPU dense estimate and the GPU host
    fallback term use the low-memory nonlinear count; the GPU device term
    (the measured device peak) does not change with the option, because the
    GPU nonlinear pipeline keeps its full tensors. For the default nonlinear lifting-line estimate, the warning
    adds one sentence that names the low-memory option only where the option
    lowers the estimate: the dense warning of a host solve and the host-term
    warning of a GPU solve (its CPU fallback case). The device warning of a
    GPU solve does not name the option. A nonlinear solve that builds the
    full velocity tensor whatever the option (*full_tensor* True: a body
    with a washed tail in ground effect) uses the default count, and its
    warnings do not name the option.

    Parameters
    ----------
    n_unknowns : int
        Number of unknowns of the solve after symmetry [-].
    solver : str
        Solver name (see :func:`dense_work_bytes`).
    device : str or None, optional
        ``"gpu"`` for a solve on the GPU, ``"cpu"`` for a host solve. None
        (default) reads the Ventorum device setting: a forced ``"gpu"``
        setting checks the device memory. With the ``"auto"`` setting the
        check uses the physical memory and float64 arrays, without asking
        the GPU: the GPU pipeline checks the device memory after its
        dispatch decision.
    dtype : optional
        Arithmetic of the solve: a torch or numpy dtype, or a name with
        float32 or float64. None reads :func:`ventorum.gpu.get_precision` for
        a GPU solve.
    batch : bool, optional
        False (default) for one single solve, True for the batch path (see
        :func:`dense_work_bytes`).
    low_memory : bool, optional
        False (default). True uses the low-memory nonlinear lifting-line
        estimate (see :func:`dense_work_bytes`).
    full_tensor : bool, optional
        False (default). True when the nonlinear solve builds the full
        velocity tensor whatever *low_memory*: a body with a washed tail in
        ground effect (see :func:`ventorum.bodies.coupling.ground_circulation`),
        or a case whose path is not known yet. The estimate then uses the
        default count, and the warnings do not name the low-memory option.
    raise_short : bool, optional
        False (default): a device term larger than the free device memory
        gives the warning and the solve continues (warn and solve). True:
        the device check raises
        :class:`ventorum.gpu.memory.DeviceMemoryShort` with the estimate,
        the free memory and the device instead of the warning, so the GPU
        pipeline releases its GPU data, tries once more, and then falls
        back to the CPU with one warning. The host term still warns and
        continues. The GPU pipelines pass True after the dispatch decision,
        before they allocate their device arrays.
    lattice : VortexLattice or None, optional
        The lattice of the solve. The device term of the lattice solvers
        counts its fixed velocity tensors and its section polar tables, and
        it depends on the section points of a lifting line. When *lattice*
        already holds such data on the GPU, the solve does not allocate them
        again, and the check counts only the rest of the term (*held* of
        :func:`gpu_dense_work_bytes`). None (default) counts the full term of
        the default lattice without polar tables. The 3D panel solver does
        not use it.
    host_only : bool, optional
        False (default). True leaves out the device term of a GPU solve: the
        check compares only its host term with the physical memory and does
        not read the device memory. The solvers use it for the checks before
        the GPU path runs. The GPU paths check the device memory themselves,
        before they allocate, and a short device memory sends the case to
        the CPU with one warning. An early warning that the solve continues
        would be false for such a case. A CPU solve has the full check.
    cases : int, optional
        Number of cases that the GPU path solves in one batch [-]. Default 1.
        The device term of the lattice solvers counts them (see
        :func:`gpu_dense_work_bytes`). The device term of the 3D panel solver
        and the host terms are for one case.
    condition, ground : optional
        One flight condition of the batch and its ground plane, for the
        device term of the vortex lattice (see :func:`gpu_dense_work_bytes`).

    Raises
    ------
    ventorum.gpu.memory.DeviceMemoryShort
        If *raise_short* is True, the device is the GPU, and the device term
        is larger than the free device memory.
    """
    dev, limit, source, itemsize = _solve_memory_device(device, dtype, host_only)
    # A path that builds the full velocity tensor gets no help from the
    # option: count the default estimate and do not name the option.
    host_low_memory = bool(low_memory) and not full_tensor
    hint_low_memory = bool(low_memory) or bool(full_tensor)
    tables = 0
    full = None
    if dev == "gpu" and host_only:
        memory = 0
    elif dev == "gpu":
        # The GPU nonlinear pipeline keeps its full tensors: the low-memory
        # option changes only the CPU solve and the CPU fallback host term.
        case = dict(itemsize=itemsize, batch=batch, lattice=lattice, cases=cases, condition=condition, ground=ground)
        memory = gpu_dense_work_bytes(n_unknowns, solver, **case)
        if memory > limit and lattice is not None and solver in GPU_MEASURED_SOLVERS:
            # Read the data that the lattice holds only when the full term does not fit.
            from ventorum.gpu.memory import held_polar_bytes, polar_table_bytes

            full = memory
            tables = (polar_table_bytes(lattice, solver, n_unknowns)
                      - held_polar_bytes(lattice, _precision_name(itemsize), solver, n_unknowns,
                                         bool(getattr(condition, "mach", None))))
            memory = gpu_dense_work_bytes(n_unknowns, solver, **case, held=True)
    else:
        memory = dense_work_bytes(n_unknowns, solver, itemsize=itemsize, batch=batch, low_memory=host_low_memory)
    if memory > limit:
        precision = _precision_name(itemsize)
        hint = None
        if dev == "gpu" and solver in GPU_MEASURED_SOLVERS:
            count = (memory - tables) / (int(itemsize) * max(int(n_unknowns), 1) ** 2)
            arrays = f"{count:.3g} dense {precision} arrays in device memory, from the measured GPU peak"
            if tables >= 2**20:
                # The tables of a wing with one polar are a few KiB: do not name them.
                arrays += f", and {tables / 2**20:.1f} MiB of section polar tables"
        else:
            table = DENSE_WORK_MATRICES_BATCH if batch else DENSE_WORK_MATRICES
            where = "device" if dev == "gpu" else "host"
            low_count = host_low_memory and dev != "gpu" and solver == "nonlinear"
            count = NONLINEAR_LOW_MEMORY_MATRICES if low_count else table[solver]
            arrays = f"{count} dense {precision} arrays"
            if low_count:
                # The low-memory estimate adds the block and state terms.
                arrays += " plus the block and state arrays"
            arrays += f" in {where} memory"
            # The option does not change the GPU device term.
            hint = _low_memory_hint(solver, hint_low_memory) if dev != "gpu" else None
        what = f"The {solver} solve with {int(n_unknowns)} unknowns ({arrays})"
        if dev == "gpu" and cases > 1 and solver in GPU_MEASURED_SOLVERS:
            chunk = gpu_cases_together(int(cases), n_unknowns, solver, itemsize)
            together = f"in chunks of {chunk}" if chunk < cases else "together"
            what = f"The {solver} solve of {int(cases)} cases {together} with {int(n_unknowns)} unknowns ({arrays})"
        if dev == "gpu" and raise_short:
            from ventorum.gpu.memory import DeviceMemoryShort

            smaller = "a smaller case" if cases <= 1 else "fewer cases in one batch, a smaller case"
            raise DeviceMemoryShort(
                what, memory, limit, "cuda:0",
                hint=f"Use {smaller} or a GPU with more memory.",
                full_bytes=full,
            )
        from ventorum.utils.memory import warn_memory_short

        warn_memory_short(what, memory, limit, source, hint=hint)
    if dev == "gpu":
        host = gpu_host_bytes(n_unknowns, solver, batch=batch, low_memory=host_low_memory)
        host_limit = _host_memory_limit()
        if host > host_limit:
            from ventorum.utils.memory import warn_memory_short

            fallback = ""
            if solver == "nonlinear":
                cpu_case = dense_work_bytes(n_unknowns, solver, itemsize=8, batch=batch,
                                            low_memory=host_low_memory)
                fallback = (
                    f", plus {cpu_case} bytes "
                    "of one CPU dense case if the nonlinear solve hands a case to the CPU"
                )
            what = (
                f"The GPU {solver} solve with {int(n_unknowns)} unknowns (host memory: "
                f"{GPU_HOST_FIXED_BYTES} bytes of one-time GPU runtime buffers{fallback})"
            )
            # The option lowers the CPU fallback case of the host term.
            warn_memory_short(what, host, host_limit, "the physical memory of this machine",
                              hint=_low_memory_hint(solver, hint_low_memory))


def _low_memory_hint(solver: str, low_memory: bool) -> str | None:
    """Return the warning sentence that names the low-memory option, or None.

    The sentence is for the default nonlinear lifting-line estimate only:
    the option changes only the nonlinear lifting line, and with the option
    on there is nothing to suggest.
    """
    if solver != "nonlinear" or low_memory:
        return None
    return (
        "The option nonlinear_low_memory=True needs about "
        f"{8 * NONLINEAR_LOW_MEMORY_MATRICES} bytes per unknown squared and is slower."
    )


def _check_fourier_size(n_terms: int) -> None:
    """Warn when the float64 quadrature work matrices and sine tables are too large.

    The owner decided (decision of 2026-12-19: warn and solve when memory is
    short) that the set-up is not refused.
    """
    n = int(n_terms)
    q = 8 * n
    # Gauss-Legendre companion matrix and two eigenvalue work matrices. The
    # Fourier basis has sine tables at the quadrature and collocation points.
    memory = 8 * (3 * q**2 + q * n + n**2)
    limit = _dense_matrix_limit()
    if memory > limit:
        from ventorum.utils.memory import warn_memory_short

        warn_memory_short(f"The Fourier set-up with n_panels={n}", memory, limit,
                          "the physical memory of this machine")


def validate_solver_settings(ss: SolverSettings) -> None:
    """Check :class:`SolverSettings` values.

    Each solver checks the matrix size after it resolves the surface
    counts. The settings alone can give an unused default panel count.
    """
    _validate_solver_settings(ss)


def _validate_solver_settings(ss: SolverSettings, *, panel_surfaces: Sequence[LiftingSurface] | None = None,
                              direct_fourier: bool = False) -> None:
    """Apply the shared checks to settings or to a direct panel or Fourier call."""
    _check_type("settings", ss, SolverSettings)
    for name in ("use_symmetry", "proportional_panels", "panel_estimate_mesh_error",
                 "panel_scale_root_thickness", "panel_cache", "report_condition",
                 "nonlinear_low_memory"):
        _check_boolean(name, getattr(ss, name))
    from ventorum.solvers.factory import VALID_SOLVER_NAMES as valid_solvers, resolve_solver_type
    if str(ss.solver_type).lower() not in valid_solvers:
        raise InputError(
            f"solver_type='{ss.solver_type}' must be one of {valid_solvers}."
        )
    # The direct panel solver accepts a single spanwise strip. The lattice
    # minimum still applies at the common analysis entry point.
    direct_panel = panel_surfaces is not None
    solver = resolve_solver_type(ss.solver_type)
    if direct_panel:
        solver = "panel3d"
    elif direct_fourier:
        solver = "fourier"
    seed = _finite_value("asymmetric_seed", getattr(ss, "asymmetric_seed", 0.0))
    if not (0.0 <= seed < 1.0):
        raise InputError(f"asymmetric_seed={seed!r} must be a finite number with 0 <= asymmetric_seed < 1.")
    if seed != 0.0 and solver != "nonlinear":
        raise InputError(
            "asymmetric_seed is supported only by the nonlinear lifting line (solver_type='nonlinear') "
            "and the V1 lattice coupling (solve_viscous with model 'vlm' or 'llt')."
        )
    minimum = 1 if direct_panel else 4
    if ss.n_panels is None:
        if panel_surfaces is None or any(s.n_panels is None for s in panel_surfaces):
            raise InputError(f"n_panels=None is not valid; give an integer >= {minimum}.")
    else:
        ss.n_panels = _check_int("n_panels", ss.n_panels)
        if ss.n_panels < minimum:
            raise InputError(f"n_panels={ss.n_panels} must be >= {minimum}.")
    ss.max_iterations = _check_int("max_iterations", ss.max_iterations)
    if ss.max_iterations < 1:
        raise InputError(f"max_iterations={ss.max_iterations} must be a positive integer.")
    _reject_boolean_numbers(ss.panel_wake_length, "panel_wake_length")
    n_chord = getattr(ss, "n_chord", None)
    if n_chord is not None:
        ss.n_chord = _check_int("n_chord", n_chord)
        if ss.n_chord < 1:
            raise InputError(f"n_chord={ss.n_chord} must be a positive integer or None (automatic).")
    if solver == "panel3d":
        if ss.n_chord is not None and ss.n_chord < 2:
            raise InputError(f"n_chord={ss.n_chord} must be >= 2 for the 3D panel method.")
    min_panels = getattr(ss, "min_panels", None)
    if min_panels is not None:
        ss.min_panels = _check_int("min_panels", min_panels)
        if ss.min_panels < 1:
            raise InputError(f"min_panels={ss.min_panels} must be a positive integer.")
    for name in ("panel_body_n_rings", "panel_body_n_circ"):
        value = getattr(ss, name, None)
        if value is not None:
            # Import only for a set count: the other solvers do not need the body mesh module.
            from ventorum.panel3d.body_mesh import BODY_MIN_N_CIRC, BODY_MIN_N_RINGS

            minimum = BODY_MIN_N_RINGS if name == "panel_body_n_rings" else BODY_MIN_N_CIRC
            count = _check_int(name, value)
            if count < minimum:
                raise InputError(
                    f"{name}={count} must be an integer >= {minimum}: a coarser body mesh is not "
                    "accepted (its Munk moment error can be above 5 %)."
                )
            setattr(ss, name, count)
    if getattr(ss, "chord_spacing", "uniform") not in ("uniform", "cosine"):
        raise InputError(f"chord_spacing={ss.chord_spacing!r} must be 'uniform' or 'cosine'.")
    if getattr(ss, "wake_alignment", "freestream") not in ("freestream", "body"):
        raise InputError(f"wake_alignment={ss.wake_alignment!r} must be 'freestream' or 'body'.")
    valid_spacings = (
        "auto", "cosine", "full-cosine", "full_cosine", "both",
        "half-cosine", "half_cosine", "tip", "tip-clustered",
        "root", "root-cosine", "root_cosine", "root-clustered",
        "uniform", "power", "stretched",
    )
    spacing = ss.spacing
    if spacing is None and direct_panel and all(s.spacing is not None for s in panel_surfaces):
        # A direct call can specify the spacing on each surface.
        spacing = "auto"
    if not isinstance(spacing, str):
        raise InputError(
            f"spacing={ss.spacing!r} is invalid; give a string, for example 'auto' or 'cosine'."
        )
    if spacing.lower() not in valid_spacings:
        raise InputError(
            f"spacing='{ss.spacing}' is invalid. Options: 'auto', 'cosine', 'half-cosine', 'root', 'uniform', 'power'."
        )
    if ss.tolerance is None:
        raise InputError("tolerance=None is not valid; give a finite number > 0.")
    _finite_value("tolerance", ss.tolerance)
    if ss.tolerance <= 0:
        raise InputError(f"tolerance={ss.tolerance} must be > 0.")


def validate_fourier_applicability(ac: Aircraft) -> None:
    """Warn / raise if the Fourier solver is used on incompatible geometry.

    The Fourier solver requires a single, symmetric, unswept, planar surface.
    This function does not check the sweep. The solver checks the sweep of
    the quarter-chord line (see ``_check_geometry_in_model`` in
    :mod:`ventorum.solvers.fourier`), because the lifting line lies on the
    quarter-chord line. A tapered wing with a swept leading edge and an
    unswept quarter-chord line is therefore in the model.
    """
    if len(ac.surfaces) > 1:
        raise InputError(
            "The Fourier solver supports only a single lifting surface. "
            f"Got {len(ac.surfaces)} surfaces. Use 'vlm' instead."
        )
    surf = ac.surfaces[0]
    if not surf.is_symmetric:
        raise InputError(
            "The Fourier solver requires a symmetric surface "
            f"(is_symmetric=True). Surface '{surf.name}' is not symmetric."
        )
    if abs(surf.dihedral) > np.radians(0.5):
        raise InputError(
            "The Fourier solver does not support dihedral "
            f"(dihedral={np.degrees(surf.dihedral):.1f}°). "
            "Use 'vlm' instead."
        )


def check_symmetric_root_on_plane(surf) -> None:
    """Refuse a symmetric surface whose root is not on the plane y = 0.

    A symmetric surface is mirrored about y = 0, so its root must lie on
    that plane (the rule of the vortex lattice). The root position is
    ``surf.position[1]`` [m].

    Raises
    ------
    ValueError
        If ``surf.is_symmetric`` is True and the root is off the plane.
    """
    if not getattr(surf, "is_symmetric", False):
        return
    y_root = float(np.asarray(surf.position, dtype=float).reshape(3)[1])
    if abs(y_root) > 1e-9 * max(1.0, float(surf.semi_span)):
        raise ValueError(
            f"[{surf.name}] is symmetric, but its root is at y = {y_root:.4g} m, not on the plane "
            "y = 0. A symmetric surface is mirrored about y = 0 and must start there. For a surface "
            "off the plane (for example twin fins), set is_symmetric=False and add surf.mirrored() "
            "to the aircraft as the left copy."
        )


def validate_iteration_settings(ss: SolverSettings) -> None:
    """Check the iteration fields of *ss* that every solver uses.

    ``max_iterations`` must be a positive integer and ``tolerance`` a
    finite number > 0. The mesh fields are not checked here (the 3D panel
    method has its own mesh rules).

    Raises
    ------
    InputError
        If a field is not valid; the message names the field.
    """
    _check_int("max_iterations", ss.max_iterations)
    if ss.max_iterations < 1:
        raise InputError(f"max_iterations={ss.max_iterations} must be a positive integer.")
    if ss.tolerance is None:
        raise InputError("tolerance=None is not valid; give a finite number > 0.")
    _finite_value("tolerance", ss.tolerance)
    if ss.tolerance <= 0:
        raise InputError(f"tolerance={ss.tolerance} must be > 0.")
