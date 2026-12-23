# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Height derivatives: the static derivatives of one flight state in ground effect.

:func:`height_derivatives` solves the base condition (``FlightCondition.h``
set) and, for each of the four variables alpha, beta, bank angle phi and
height h/c, two conditions with the variable changed by plus and minus a
step. Central differences give the derivatives of CL, CD, CY, Cl, Cm and Cn.
All the cases are solved as one batch on one lattice, so the differences
contain no mesh change.

Every derivative is about the moment reference point (the pivot), with the
height of that point held fixed: a change of alpha or phi turns the ground
about the pivot, and a change of h moves the ground along its normal. Near
the ground the lift depends on the attitude and on the height, and each has
its own aerodynamic centre, measured aft of the pivot [m]::

    x_alpha = -c * Cm_alpha / CL_alpha,    x_h = -c * Cm_h / CL_h

Longitudinal static stability at constant speed needs the height centre
ahead of the pitch centre (Irodov criterion)::

    irodov_margin = (x_alpha - x_h) / c > 0.

The criterion applies when the pivot is the centre of gravity.

References
----------
* R. D. Irodov, "Criteria of longitudinal stability of ekranoplan",
  Uchenye Zapiski TsAGI 1(4), 1970, pp. 63-72 (in Russian); English machine
  translation, Foreign Technology Division, 1974, DTIC AD-A002918.
* K. V. Rozhdestvensky, "Wing-in-ground effect vehicles", Progress in
  Aerospace Sciences 42, 2006, pp. 211-283: the pitch and height
  aerodynamic centres about the centre of gravity at a constant height of
  that point.
* B. Etkin and L. D. Reid, Dynamics of Flight: Stability and Control,
  3rd ed., Wiley, 1996: the static derivatives and their axes.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

from ventorum.core.constants import MIN_CENTRE_SLOPE
from ventorum.core.datatypes import Aircraft, FlightCondition, LiftingSurface, SolverResult, SolverSettings
from ventorum.core.errors import GroundStrikeError
from ventorum.core.trust import _lifting_line_height_note, stepped_trust_minimum, stepped_trust_note

__all__ = ["HeightDerivativesResult", "height_derivatives"]

_VARIABLES = ("alpha", "beta", "phi", "h")
_COEFFS = ("CL", "CD", "CY", "Cl", "Cm", "Cn")
# A slope below this value [per rad or per unit h/c] gives no aerodynamic centre.
_MIN_SLOPE = MIN_CENTRE_SLOPE
# Factor of the round-off noise bound of the height slope [-] (see _irodov).
# Measured on a rectangular wing of aspect ratio 6 (alpha 4 deg, 12 x 8
# panels) with float32 solves: |CL_h| is 3.7e3 times the bound
# eps |C| c / (2 d_h) at h/c 10, 1.5e2 times at h/c 50 (margin 11 % from the
# float64 value) and 37 times at h/c 100, where the float32 margin is
# 0.00013 and the float64 margin about 0.0012. At h/c 200 the float32
# margin had the wrong sign.
IRODOV_NOISE_FACTOR = 100.0


def _json_float(value: float | None) -> float | None:
    """Return ``float(value)``, or None when the value is None or not finite (strict JSON)."""
    if value is None:
        return None
    v = float(value)
    return v if math.isfinite(v) else None


@dataclass
class HeightDerivativesResult:
    """Result of :func:`height_derivatives`.

    Attributes
    ----------
    derivatives : dict[str, float]
        Derivative of each coefficient, keyed ``"<coefficient>_<variable>"``,
        for example ``"CL_alpha"`` = dCL/dalpha [1/rad], ``"Cl_phi"`` =
        dCl/dphi [1/rad], ``"Cm_h"`` = dCm/d(h/c_ref) [-]. Six coefficients
        (CL, CD, CY, Cl, Cm, Cn) times four variables (alpha, beta, phi, h).
    matrix : numpy.ndarray
        The same values as a (6, 4) array: rows CL, CD, CY, Cl, Cm, Cn;
        columns alpha [1/rad], beta [1/rad], phi [1/rad], h/c_ref [-].
    irodov : dict[str, Any]
        ``x_alpha_m`` and ``x_h_m``: pitch and height aerodynamic centres
        [m] aft of the pivot (None when the lift slope is near zero);
        ``margin``: (x_alpha - x_h)/c_ref [-], > 0 for static stability;
        ``verdict``: ``"stable"``, ``"unstable"`` or ``"not available"``.
        The verdict is ``"not available"`` also when ``|CL_h|`` is below
        the round-off noise bound of the solve precision (far from the
        ground, see ``_irodov``).
        ``trust_rating``: the trust rating of the margin. It is the lowest
        rating of the solved cases, and ``"UNRELIABLE"`` for a lifting line
        (see *notes*). None without a margin.
    axes : str
        Axes of the moments: ``"body"``, ``"stability"`` or ``"wind"`` of
        the base condition, held fixed.
    steps : dict[str, float]
        Steps of the differences: ``alpha_deg``, ``beta_deg``, ``phi_deg``
        [deg] and ``h_m`` [m].
    drag_basis : str
        ``"CD_total"`` if the base or any stepped case has profile drag, else ``"CDi"``.
    h_m : float
        Height of the pivot above the ground in the base state [m].
    h_min_m : float
        Smallest clearance of the geometry in the base state [m], on the
        clearance probe lattice (see
        :func:`ventorum.solvers.lattice_base.ground_probe_count`). It sets
        the height step and the automatic chordwise count. A note gives
        the clearance of the solve lattice when it differs by more than
        1 %.
    b_ref : float
        Reference span [m].
    c_ref : float
        Reference chord [m]; the height variable is h/c_ref.
    ref_point : numpy.ndarray
        Moment reference point, the pivot [m], shape (3,).
    n_chord : int
        Number of chordwise panels of all the cases.
    base : SolverResult
        Result of the base condition.
    device : str
        Device of the solves (``"cpu"``, ``"gpu"`` or ``"mixed"``).
    precision : str
        Precision of the solves (``"float64"``, ``"float32"`` or ``"mixed"``).
    n_solves : int
        Number of solves done.
    notes : list[str]
        Notes on the method and its limits. For the lifting lines
        (``"linear"`` and ``"nonlinear"``) a note rates ``Cm_h``, ``x_h_m``
        and the margin UNRELIABLE (see
        :func:`ventorum.core.trust._lifting_line_height_note`). The trust of
        the base case is that of its loads and does not include this rating.
    case_converged : list[bool]
        Converged flag of each solved case, in the order base, alpha +,
        alpha -, beta +, beta -, phi +, phi -, h +, h -. A note of the
        result names the cases with False.
    stepped_trust_min : dict or None
        The stepped case with the lowest trust, when its trust rating or
        score is lower than that of the base case: ``case`` (its name),
        ``rating``, ``score``, ``base_rating`` and ``base_score`` (see
        :func:`ventorum.core.trust.stepped_trust_minimum`). A note of the
        result names the case. None when no stepped case is lower. The
        trust of the result stays the trust of the base case
        (``base.totals.trust``).
    """

    derivatives: dict[str, float]
    matrix: np.ndarray
    irodov: dict[str, Any]
    axes: str
    steps: dict[str, float]
    drag_basis: str
    h_m: float
    h_min_m: float
    b_ref: float
    c_ref: float
    ref_point: np.ndarray
    n_chord: int
    base: SolverResult
    device: str
    precision: str
    n_solves: int
    notes: list[str] = field(default_factory=list)
    case_converged: list[bool] = field(default_factory=list)
    stepped_trust_min: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dictionary without the result object."""
        return {
            "derivatives": {k: _json_float(v) for k, v in self.derivatives.items()},
            "irodov": {k: (v if isinstance(v, str) else _json_float(v)) for k, v in self.irodov.items()},
            "axes": self.axes,
            "steps": {k: float(v) for k, v in self.steps.items()},
            "drag_basis": self.drag_basis,
            "h_m": float(self.h_m),
            "h_min_m": float(self.h_min_m),
            "b_ref_m": float(self.b_ref),
            "c_ref_m": float(self.c_ref),
            "ref_point_m": [float(x) for x in self.ref_point],
            "n_chord": int(self.n_chord),
            "device": self.device,
            "precision": self.precision,
            "n_solves": int(self.n_solves),
            "notes": list(self.notes),
            "case_converged": [bool(v) for v in self.case_converged],
            "stepped_trust_min": None if self.stepped_trust_min is None else dict(self.stepped_trust_min),
        }


def _coefficients(res: SolverResult, use_cd_total: bool) -> np.ndarray:
    """Return ``[CL, CD, CY, Cl, Cm, Cn]`` (body-axis moments) of a result.

    All cases together set *use_cd_total* for the matrix. A case has
    no ``CD_total`` only when its profile drag is exactly zero, so then
    ``CD_total = CDi + 0`` and the value ``CDi`` keeps the same drag basis.
    """
    t = res.totals
    cd = t.CD_total if (use_cd_total and t.CD_total is not None) else t.CDi
    return np.array([t.CL, cd, t.CY, t.Cl, t.Cm, t.Cn], dtype=float)


def _check_step(name: str, value: float, upper: float) -> float:
    from ventorum.utils.validation import _finite_value

    _finite_value(name + (" [m]" if name == "h_step" else " [deg]"), value)
    v = float(value)
    if not (math.isfinite(v) and 0.0 < v <= upper):
        raise ValueError(f"{name} must satisfy 0 < {name} <= {upper:g}, got {value}.")
    return v


def _irodov(matrix_body: np.ndarray, c_ref: float, *, base: np.ndarray | None = None,
            d_h: float | None = None, precision: str = "float64") -> dict[str, Any]:
    """Return the pitch and height aerodynamic centres [m] and the Irodov margin.

    Far from the ground the height slopes ``CL_h`` and ``Cm_h`` fall to the
    round-off level of the solves, and the margin is then noise. With the
    base coefficients *base* ``[CL, CD, CY, Cl, Cm, Cn]`` and the height
    step *d_h* [m], the height centre is not given when ``|CL_h|`` is below
    the noise bound ``IRODOV_NOISE_FACTOR * eps * max(|CL|, |Cm|) * c_ref /
    (2 d_h)``, with ``eps`` the machine epsilon of *precision* (float32 for
    ``"float32"`` and ``"mixed"``). The verdict is then ``"not available"``.
    """
    CL_a, CL_h = matrix_body[0, 0], matrix_body[0, 3]
    Cm_a, Cm_h = matrix_body[4, 0], matrix_body[4, 3]
    h_floor = _MIN_SLOPE
    if base is not None and d_h is not None and d_h > 0.0:
        eps = float(np.finfo(np.float64 if precision == "float64" else np.float32).eps)
        scale = max(abs(float(base[0])), abs(float(base[4])))
        h_floor = max(h_floor, IRODOV_NOISE_FACTOR * eps * scale * c_ref / (2.0 * d_h))
    x_alpha = -c_ref * Cm_a / CL_a if abs(CL_a) > _MIN_SLOPE else None
    x_h = -c_ref * Cm_h / CL_h if abs(CL_h) > h_floor else None
    if x_alpha is None or x_h is None:
        return {"x_alpha_m": x_alpha, "x_h_m": x_h, "margin": None, "verdict": "not available"}
    margin = (x_alpha - x_h) / c_ref
    verdict = "stable" if margin > 0.0 else "unstable"
    return {"x_alpha_m": float(x_alpha), "x_h_m": float(x_h), "margin": float(margin), "verdict": verdict}


def _margin_rating(margin: float | None, base: SolverResult, stepped: dict[str, Any] | None,
                   lifting_line: bool) -> str | None:
    """Return the trust rating of the Irodov *margin*, or None without a margin.

    The margin comes from the loads of all cases, so it has the lowest rating
    of them: that of the *stepped* case of :func:`stepped_trust_minimum`, or
    that of the *base* case. A lifting line does not model the shift of the
    lift with the height, so its margin is ``"UNRELIABLE"`` (see
    :func:`ventorum.core.trust._lifting_line_height_note`).
    """
    if margin is None:
        return None
    if lifting_line:
        return "UNRELIABLE"
    if stepped is not None:
        return stepped["rating"]
    trust = base.totals.trust
    return None if trust is None else trust.rating


def height_derivatives(
    geometry: Aircraft | LiftingSurface,
    condition: FlightCondition,
    settings: SolverSettings | None = None,
    *,
    h_step: float = 0.05,
    alpha_step_deg: float = 0.5,
    beta_step_deg: float = 1.0,
    phi_step_deg: float = 0.5,
    axes: str = "body",
) -> HeightDerivativesResult:
    """Compute the static derivatives of one flight state in ground effect.

    Parameters
    ----------
    geometry : Aircraft or LiftingSurface
        Geometry. It is not changed. The pivot is its moment reference point
        (``Aircraft.ref_point``, default the origin); give the centre of
        gravity for the Irodov criterion.
    condition : FlightCondition
        Base flight condition. ``condition.h`` [m] (the height of the pivot
        above the ground) must be set. Its alpha, beta and phi [rad] are the
        point of the differences; its body rates are kept in every case.
    settings : SolverSettings or None
        Solver settings (default: :class:`SolverSettings`). The solvers
        ``"vlm"``, ``"linear"`` and ``"nonlinear"`` are accepted; the
        Fourier solver has no ground effect and is refused. With
        ``n_chord=None`` all the cases use the largest automatic chordwise
        count of the nine cases (normally that of the case with the smallest
        gap to the ground).
    h_step : float
        Height step as a fraction of the smallest clearance of the base
        state [-], in (0, 0.5]. Default 0.05.
    alpha_step_deg : float
        Step of the angle of attack [deg], in (0, 5]. Default 0.5.
    beta_step_deg : float
        Step of the sideslip angle [deg], in (0, 5]. Default 1.0.
    phi_step_deg : float
        Step of the bank angle [deg], in (0, 5]. Default 0.5.
    axes : str
        Axes of the moments: ``"body"`` (default), ``"stability"`` or
        ``"wind"`` of the base condition, held fixed.

    Returns
    -------
    HeightDerivativesResult
        The 24 derivatives, the Irodov centres and margin, the base result,
        the device and the notes.

    Raises
    ------
    ValueError
        If ``condition.h`` is None, for a step outside its range, an
        unknown axis system, or the Fourier solver.
    GroundStrikeError
        If the base case or a stepped case touches the ground.
    ValidityError
        If a lifting-line solver is used below its ground-effect limit in
        one of the cases.

    Notes
    -----
    Central differences ``(C(v + d) - C(v - d)) / (2 d)`` in each variable
    ``v``, with the other three held fixed. The pivot keeps its height in
    every case: alpha and phi turn the ground about the pivot (a change of
    attitude), and the height step moves the ground along its normal (a
    change of height at constant attitude).

    The moment rows in other axes turn the dimensional moments with the
    axes of the base condition: ``C' = L^-1 R L C`` with
    ``L = diag(b, c, b)``, because Cl and Cn use b_ref and Cm uses c_ref.
    CL, CD and CY are relative to the free stream in every set.

    The solves run on the selected device (see :mod:`ventorum.gpu`).
    """
    from ventorum.aero.system import ground_plane_from_condition
    from ventorum.core.axes import rotation_body_to_stability, rotation_body_to_wind
    from ventorum.geometry import lattice_cache
    from ventorum.solvers.factory import make_solver, resolve_solver_type
    from ventorum.utils.deprecation import canonical_settings
    from ventorum.utils.validation import validate_aircraft, validate_flight_condition, validate_solver_settings

    ac = Aircraft(name="SingleWing", surfaces=[geometry]) if isinstance(geometry, LiftingSurface) else geometry
    ac = ac.clone()
    settings = SolverSettings() if settings is None else settings
    validate_flight_condition(condition)
    if condition.h is None:
        raise ValueError("height_derivatives needs ground effect: set condition.h, the height [m] of the "
                         "moment reference point above the ground.")
    settings = canonical_settings(settings)
    validate_solver_settings(settings)
    canonical = resolve_solver_type(settings.solver_type)
    if canonical == "fourier":
        raise ValueError("The Fourier solver has no ground effect. Use solver_type 'vlm', 'linear' or "
                         "'nonlinear'.")
    if canonical not in ("vlm", "linear", "nonlinear"):
        raise ValueError(
            f"height_derivatives supports solver_type 'vlm', 'linear' or 'nonlinear', got {settings.solver_type!r}. "
            "For the 3D panel method, run analyze at the stepped conditions and take the differences."
        )
    h_frac = _check_step("h_step", h_step, 0.5)
    d_alpha = math.radians(_check_step("alpha_step_deg", alpha_step_deg, 5.0))
    d_beta = math.radians(_check_step("beta_step_deg", beta_step_deg, 5.0))
    d_phi = math.radians(_check_step("phi_step_deg", phi_step_deg, 5.0))
    if axes not in ("body", "stability", "wind"):
        raise ValueError(f"'axes' must be one of ['body', 'stability', 'wind'], got {axes!r}.")

    validate_aircraft(ac)
    solver = make_solver(canonical)
    fp = lattice_cache.surfaces_fingerprint(ac)
    geo = lattice_cache.geometry_info(fp, ac)
    ac.compute_reference_values(auto=geo["auto_ref"])
    rp = np.asarray(ac.moment_reference(), dtype=float)
    b_ref, c_ref = float(ac.b_ref), float(ac.c_ref)
    h0 = float(condition.h)

    # Smallest clearance of the base state, on the geometry of the solve
    # (the edges, and the mean lines and the controls of a chordwise lattice).
    from ventorum.solvers.lattice_base import ground_probe_lattice

    probe = ground_probe_lattice(ac, settings, chordwise=solver.collocation == "vlm", fingerprint=fp)

    def clearance(mesh, case, points):
        """Return the smallest gap [m] to this plane on either mesh."""
        plane = ground_plane_from_condition(mesh, case, rp)
        gap = float(np.min(plane.height(points)))
        if ac.bodies:
            from ventorum.bodies.clearance import probe_gap

            # The probe holds the full skin. Its lowest point can move
            # when an angular step turns the plane about the pivot.
            gap = probe_gap(probe, plane, gap)
        return gap

    probe_points = probe.all_points()
    h_min = clearance(probe, condition, probe_points)
    if h_min <= 0.0:
        raise GroundStrikeError(f"The base state touches the ground (minimum clearance {h_min:.4g} m at "
                                f"h={h0:g} m). No result is computed for a ground strike.")
    d_h = h_frac * h_min

    conds = [condition]
    labels = ["base"]
    for name, d, unit in (("alpha", d_alpha, "rad"), ("beta", d_beta, "rad"), ("phi", d_phi, "rad"),
                          ("h", d_h, "m")):
        base_val = float(getattr(condition, name))
        for sgn in (1.0, -1.0):
            conds.append(dataclasses.replace(condition, **{name: base_val + sgn * d}))
            labels.append(f"{name} {'+' if sgn > 0 else '-'}{d:.4g} {unit}")
    for c, lab in zip(conds[1:], labels[1:]):
        hm = clearance(probe, c, probe_points)
        if hm <= 0.0:
            raise GroundStrikeError(
                f"The case '{lab}' of the differences touches the ground (minimum clearance {hm:.4g} m). "
                "Use smaller steps (alpha_step_deg, phi_step_deg, h_step) or a larger height.")

    # One chordwise count for all the cases (the count of the smallest gap),
    # so that the differences contain no mesh change.
    if settings.n_chord is None and solver.collocation == "vlm":
        settings = settings.clone()
        settings.n_chord = max(solver.resolve_n_chord(ac, settings, c, None, rp, fingerprint=fp) for c in conds)
    lattice = solver.build(ac, settings, condition, None, rp, fingerprint=fp)
    # The probe above has DEFAULT_N_CHORD chordwise panels when the count is
    # automatic (see ground_probe_count), and the solve lattice can have up
    # to MAX_AUTO_N_CHORD. With a deflected chordwise control the two can
    # have different hinge nodes, so their clearances differ by a few
    # millimetres. The probe sets the count and the height step, as in the
    # solver; the strike check of every case and the clearance note use the
    # solve lattice.
    pts = lattice.all_points()
    h_solve = []
    for c, lab in zip(conds, labels):
        hm = clearance(lattice, c, pts)
        if hm <= 0.0:
            what, hint = (("The base state", "Use a larger height.") if lab == "base" else
                          (f"The case '{lab}' of the differences",
                           "Use smaller steps (alpha_step_deg, phi_step_deg, h_step) or a larger height."))
            raise GroundStrikeError(
                f"{what} touches the ground on the solve lattice with {lattice.n_chord} chordwise panels "
                f"(minimum clearance {hm:.4g} m). {hint}")
        h_solve.append(hm)
    results = solver.solve_batch(lattice, conds, settings, ac.S_ref, b_ref, c_ref, ref_point=rp,
                                 main_surface=geo["main"], continuation=False)
    base = results[0]
    use_cd_total = any(r.totals.CD_total is not None for r in results)
    coeffs = [_coefficients(r, use_cd_total) for r in results]
    denominators = (2.0 * d_alpha, 2.0 * d_beta, 2.0 * d_phi, 2.0 * d_h / c_ref)
    body = np.empty((6, 4))
    for j, den in enumerate(denominators):
        body[:, j] = (coeffs[1 + 2 * j] - coeffs[2 + 2 * j]) / den

    if axes == "body":
        matrix = body
    else:
        R = (rotation_body_to_stability(float(condition.alpha)) if axes == "stability"
             else rotation_body_to_wind(float(condition.alpha), float(condition.beta)))
        L = np.diag([b_ref, c_ref, b_ref])
        Li = np.diag([1.0 / b_ref, 1.0 / c_ref, 1.0 / b_ref])
        matrix = body.copy()
        matrix[3:] = Li @ R @ L @ body[3:]
    derivs = {f"{c}_{v}": float(matrix[i, j]) for i, c in enumerate(_COEFFS) for j, v in enumerate(_VARIABLES)}
    devices = {str(r.details.get("device", "cpu")) for r in results}
    precisions = {str(r.details.get("precision", "float64")) for r in results}
    precision = precisions.pop() if len(precisions) == 1 else "mixed"
    irodov = _irodov(body, c_ref, base=coeffs[0], d_h=d_h, precision=precision)
    notes = [
        f"Central differences about the state alpha={math.degrees(condition.alpha):g} deg, "
        f"beta={math.degrees(condition.beta):g} deg, phi={math.degrees(condition.phi):g} deg, h={h0:g} m "
        f"(h/c_ref={h0 / c_ref:.4g}, smallest clearance {h_min:.4g} m). Steps: alpha "
        f"{math.degrees(d_alpha):g} deg, beta {math.degrees(d_beta):g} deg, phi {math.degrees(d_phi):g} deg, "
        f"h {d_h:.4g} m ({h_frac:g} of the smallest clearance).",
        "Every derivative is about the moment reference point (the pivot) with the height of that point held "
        "fixed: alpha and phi turn the ground about the pivot, h moves the ground along its normal. The h "
        "column is per unit h/c_ref.",
        f"Moments in the '{axes}' axes of the base condition, held fixed (C' = L^-1 R L C, L = diag(b, c, b)); "
        "CL, CD and CY are relative to the free stream. Cl > 0 right wing down, Cm > 0 nose up, Cn > 0 nose "
        "right; positive phi puts the right wing nearer to the ground.",
        "Irodov criterion: margin = (x_alpha - x_h)/c_ref > 0 for longitudinal static stability at constant "
        "speed (x_alpha, x_h aft of the pivot). It applies only when the pivot is the centre of gravity.",
        "Quasi-steady, level flight: the ground stays parallel to the free stream. Heave-rate (flight-path) "
        "effects are not modelled.",
    ]
    height_note = _lifting_line_height_note(canonical)
    if height_note is not None:
        notes.append(height_note)
    if abs(h_solve[0] - h_min) > 0.01 * h_min:
        notes.append(f"The smallest clearance of the solve lattice ({h_solve[0]:.4g} m, {lattice.n_chord} chordwise "
                     f"panels) differs from that of the clearance probe ({h_min:.4g} m, h_min_m), which sets the "
                     "height step and the automatic chordwise count. The hinge nodes of a deflected control "
                     "depend on the chordwise count.")
    if irodov["x_h_m"] is None and abs(float(body[0, 3])) > _MIN_SLOPE:
        notes.append(f"The height slope CL_h = {body[0, 3]:.3g} is below the round-off noise bound of the "
                     f"{precision} solves at this height, so the height centre and the Irodov margin are not "
                     "given. Far from the ground the height derivatives go to zero.")
    case_converged = [bool(r.converged) for r in results]
    failed = [lab for lab, ok in zip(labels, case_converged) if not ok]
    if failed:
        notes.append("Not all cases of the differences converged ({}): the derivatives that use these cases are "
                     "not reliable.".format(", ".join(failed)))
    stepped = stepped_trust_minimum(results, labels)
    if stepped is not None:
        notes.append(stepped_trust_note(stepped))
    irodov["trust_rating"] = _margin_rating(irodov["margin"], base, stepped, height_note is not None)
    from ventorum.gpu.memory import combined_memory_notes

    notes.extend(combined_memory_notes(r.details.get("notes", ()) for r in results))
    return HeightDerivativesResult(
        derivatives=derivs, matrix=matrix, irodov=irodov, axes=axes,
        steps={"alpha_deg": math.degrees(d_alpha), "beta_deg": math.degrees(d_beta),
               "phi_deg": math.degrees(d_phi), "h_m": d_h},
        drag_basis="CD_total" if use_cd_total else "CDi", h_m=h0, h_min_m=h_min, b_ref=b_ref, c_ref=c_ref,
        ref_point=rp, n_chord=int(lattice.n_chord), base=base,
        device=devices.pop() if len(devices) == 1 else "mixed",
        precision=precision,
        n_solves=len(results), notes=notes, case_converged=case_converged,
        stepped_trust_min=stepped,
    )
