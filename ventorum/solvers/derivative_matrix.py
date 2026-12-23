# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Full aerodynamic derivative matrix with axis labels and units.

:func:`derivative_matrix` computes the sensitivity of the six force and
moment coefficients (CL, CD, CY, Cl, Cm, Cn) to static variables (alpha,
beta), height variables in ground effect (phi and h/c), control deflections
(per control surface name), and body rotation rates (p_hat, q_hat, r_hat).

References
----------
* B. Etkin and L. D. Reid, Dynamics of Flight: Stability and Control,
  3rd ed., Wiley, 1996.
* B. L. Stevens, F. L. Lewis and E. N. Johnson, Aircraft Control and
  Simulation, 3rd ed., Wiley, 2016.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

from ventorum.core.axes import (
    moment_axes_matrix,
    rotation_body_to_stability,
    rotation_body_to_wind,
    transform_moments,
)
from ventorum.core.datatypes import Aircraft, FlightCondition, LiftingSurface, SolverResult, SolverSettings
from ventorum.core.errors import GroundStrikeError
from ventorum.core.trust import TRUST_RATING_ORDER, _quantity_rating_notes, near_far_lateral_warnings
from ventorum.solvers.control_derivatives import control_derivatives
from ventorum.solvers.height_derivatives import height_derivatives
from ventorum.solvers.rate_derivatives import rate_axes_transform, rate_derivatives
from ventorum.solvers.static_derivatives import static_derivatives

__all__ = ["DerivativeMatrixResult", "DerivativeMatrixAllDict", "derivative_matrix"]

_ROWS = ("CL", "CD", "CY", "Cl", "Cm", "Cn")
_VALID_GROUPS = ("static", "control", "rate", "height")
_VALID_AXES = ("body", "stability", "wind", "all")
_RATE_COLUMNS = ("p_hat", "q_hat", "r_hat")
_DEFAULT_GROUPS = ("static", "control", "rate")

#: Steps of the static and height columns in ground effect (as the defaults
#: of height_derivatives): alpha 0.5 deg, beta 1 deg, phi 0.5 deg [rad], and
#: the height step as a fraction of the smallest clearance.
_GROUND_STEPS = {"alpha": math.radians(0.5), "beta": math.radians(1.0), "phi": math.radians(0.5), "h_frac": 0.05}


def effective_groups_of(groups: tuple[str, ...] | list[str], in_ground: bool) -> list[str]:
    """Return the derivative groups that a call computes.

    Parameters
    ----------
    groups : sequence of str
        Requested groups (``"static"``, ``"control"``, ``"rate"``,
        ``"height"``).
    in_ground : bool
        True when the flight condition has a height above the ground.

    Returns
    -------
    list of str
        The requested groups. In ground effect, ``"height"`` is added when
        the default groups were requested.

    Raises
    ------
    ValueError
        For an unknown group, or for ``"height"`` in free air.
    """
    if isinstance(groups, str) or not isinstance(groups, (list, tuple)):
        raise ValueError(f"'groups' must be a list of group names from {list(_VALID_GROUPS)}, got {groups!r}.")
    requested = list(groups)
    for g in requested:
        if g not in _VALID_GROUPS:
            raise ValueError(f"Unknown group {g!r}; allowed groups: {list(_VALID_GROUPS)}.")
    if not in_ground and "height" in requested:
        raise ValueError("Requesting 'height' in free air is not allowed (condition.h is not set).")
    effective = list(requested)
    if in_ground and "height" not in effective and set(requested) == set(_DEFAULT_GROUPS):
        effective.append("height")
    return effective


def mesh_probe_conditions(
    ac: Aircraft,
    condition: FlightCondition,
    settings: SolverSettings,
    groups: list[str],
    ref_point: np.ndarray,
    *,
    fingerprint: Any = None,
) -> list[FlightCondition]:
    """Return the flight conditions that set the common chordwise count.

    In ground effect the automatic chordwise count depends on the
    attitude and on the height. With the height group, the static and
    height columns come from ``height_derivatives``, which uses the largest
    count over its nine cases (base, alpha, beta, phi and height steps).
    With the static group only, the static columns come from
    ``static_derivatives``, which uses its five cases (base, alpha and beta
    steps). The control and rate cases use the base condition. Out of
    ground effect the count does not change with the attitude, so only the
    base condition is returned.

    The clearance comes from the probe lattice of
    :func:`ventorum.solvers.lattice_base.ground_probe_lattice`, the lattice
    from which the solver takes its automatic count, so the count is that of
    the solver. Each solve checks the strikes on its own lattice.

    Parameters
    ----------
    ac : Aircraft
        Case geometry with its reference values computed.
    condition : FlightCondition
        Base flight condition.
    settings : SolverSettings
        Solver settings.
    groups : list of str
        Effective groups of the call (see :func:`effective_groups_of`).
    ref_point : numpy.ndarray
        Moment reference point [m], shape (3,).
    fingerprint : object, optional
        Lattice-cache fingerprint of the surfaces.

    Returns
    -------
    list of FlightCondition
        The base condition first, then the stepped conditions.
    """
    if condition.h is None or not ({"static", "height"} & set(groups)):
        return [condition]
    from ventorum.aero.system import ground_plane_from_condition
    from ventorum.solvers.lattice_base import ground_probe_lattice

    rp = np.asarray(ref_point, dtype=float)
    # The clearance of the solve geometry, as in height_derivatives.
    probe = ground_probe_lattice(ac, settings, fingerprint=fingerprint)
    plane = ground_plane_from_condition(probe, condition, rp)
    h_min = float(np.min(plane.height(probe.all_points())))
    if ac.bodies:
        from ventorum.bodies.clearance import probe_gap

        # The level support points can overestimate the gap on a tilted plane.
        h_min = probe_gap(probe, plane, h_min)
    if h_min <= 0.0:
        # The solve refuses this state with its own message.
        return [condition]
    conds = [condition]
    steps = [("alpha", _GROUND_STEPS["alpha"]), ("beta", _GROUND_STEPS["beta"])]
    if "height" in groups:
        steps += [("phi", _GROUND_STEPS["phi"]), ("h", _GROUND_STEPS["h_frac"] * h_min)]
    for name, d in steps:
        base_val = float(getattr(condition, name))
        for sgn in (1.0, -1.0):
            conds.append(dataclasses.replace(condition, **{name: base_val + sgn * d}))
    return conds


def _mesh_probe_cases(
    ac: Aircraft,
    condition: FlightCondition,
    settings: SolverSettings,
    groups: list[str],
    ref_point: np.ndarray,
    controls: list[str],
    *,
    fingerprint: Any = None,
) -> list[tuple[Aircraft, FlightCondition]]:
    """Return the geometries and conditions that set the common mesh.

    Static and height steps use the base aircraft. Control steps use the
    same central or one-sided deflection plan as ``control_derivatives``
    with its default step of 1 deg. Rate steps use the base geometry and
    condition. Out of ground effect, control deflections do not change the
    automatic chordwise count.

    Parameters
    ----------
    ac : Aircraft
        Base geometry with its reference values computed.
    condition : FlightCondition
        Base flight condition.
    settings : SolverSettings
        Solver settings.
    groups : list of str
        Effective derivative groups.
    ref_point : numpy.ndarray
        Moment reference point [m], shape (3,).
    controls : list of str
        Names of the controls to differentiate.
    fingerprint : object, optional
        Lattice-cache fingerprint of the base surfaces.

    Returns
    -------
    list of tuple
        Aircraft and flight condition of each mesh probe, with the base first.
    """
    from ventorum.solvers.control_derivatives import _deflections, _difference_plan, _shifted

    cases = [(ac, fc) for fc in mesh_probe_conditions(
        ac, condition, settings, groups, ref_point, fingerprint=fingerprint)]
    if condition.h is not None and "control" in groups:
        step_deg = 1.0
        step = math.radians(step_deg)
        for name in controls:
            _, shifts = _difference_plan(_deflections(ac, name), step, step_deg, name)
            cases.extend((_shifted(ac, name, shift), condition) for shift in shifts)
    return cases


def _json_float(value: float | None) -> float | None:
    """Return ``float(value)``, or None when the value is None or not finite."""
    if value is None:
        return None
    v = float(value)
    return v if math.isfinite(v) else None


def _lowest_stepped_trust(stepped: list[tuple[str, dict[str, Any] | None]]) -> dict[str, Any] | None:
    """Return the stepped case with the lowest trust over the groups, with its group name, or None."""
    worst = None
    for group, info in stepped:
        if info is None:
            continue
        key = (TRUST_RATING_ORDER.index(info["rating"]), float(info["score"]))
        if worst is None or key < worst[0]:
            worst = (key, {**info, "group": group})
    return None if worst is None else worst[1]


@dataclass
class DerivativeMatrixResult:
    """Result of :func:`derivative_matrix` for a single axis system.

    Attributes
    ----------
    matrix : numpy.ndarray
        The (6, n) matrix of derivatives.
    rows : tuple of str
        Fixed row labels: ``("CL", "CD", "CY", "Cl", "Cm", "Cn")``.
    columns : tuple of str
        Column labels in group order.
    units : tuple of str
        Units per column: ``"1/rad"`` for angles and deflections,
        ``"-"`` for h/c and nondimensional body rates.
    methods : tuple of str
        Finite-difference scheme and step per column.
    axes : str
        Moment axis system: ``"body"``, ``"stability"`` or ``"wind"``.
    drag_basis : str
        ``"CD_total"`` if any group uses total drag, else ``"CDi"``.
    b_ref : float
        Reference span [m].
    c_ref : float
        Reference chord [m].
    ref_point : numpy.ndarray
        Moment reference point [m], shape (3,).
    device : str
        Device of the solves (``"cpu"``, ``"gpu"`` or ``"mixed"``).
    precision : str
        Precision of the solves (``"float64"``, ``"float32"`` or ``"mixed"``).
    diagnostics : dict[str, Any]
        Diagnostic quantities: ``static_margin`` [-] and ``neutral_point_x``
        [m] from the body-axis Cm_alpha; ``irodov_margin`` [-] and
        ``irodov`` in ground effect with the height group (with the
        ``trust_rating`` of the margin, see
        :class:`ventorum.solvers.height_derivatives.HeightDerivativesResult`);
        ``controls``, one entry per control name with the far-field derivatives ``CY_farfield`` and
        ``Cn_trefftz`` [1/rad] and the near/far lateral ``warnings``.
    notes : list of str
        Notes on the methods and conventions.
    base : SolverResult or None
        Result of the base flight condition.
    stepped_trust_min : dict or None
        The stepped case with the lowest trust over all groups, when its
        trust rating or score is lower than that of the base case (the
        ``stepped_trust_min`` of the group tools; ``group`` names the
        group). None when no stepped case is lower. The trust of the result
        stays the trust of the base case.
    """

    matrix: np.ndarray
    rows: tuple[str, ...]
    columns: tuple[str, ...]
    units: tuple[str, ...]
    methods: tuple[str, ...]
    axes: str
    drag_basis: str
    b_ref: float
    c_ref: float
    ref_point: np.ndarray
    device: str
    precision: str
    diagnostics: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    base: SolverResult | None = None
    stepped_trust_min: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dictionary of the result."""
        matrix_list = []
        for row in self.matrix:
            matrix_list.append([_json_float(v) for v in row])
        from ventorum.utils.jsonsafe import json_safe

        return {
            "matrix": matrix_list,
            "rows": list(self.rows),
            "columns": list(self.columns),
            "units": list(self.units),
            "methods": list(self.methods),
            "axes": self.axes,
            "drag_basis": self.drag_basis,
            "b_ref": _json_float(self.b_ref),
            "c_ref": _json_float(self.c_ref),
            "ref_point": [_json_float(v) for v in self.ref_point],
            "device": self.device,
            "precision": self.precision,
            "diagnostics": json_safe(self.diagnostics),
            "notes": list(self.notes),
            "stepped_trust_min": None if self.stepped_trust_min is None else dict(self.stepped_trust_min),
        }

    def as_table(self) -> str:
        """Return a Markdown table of the matrix with row and column labels and axes in the caption.

        Each note that rates a quantity UNRELIABLE follows the last row. An
        example is the height derivative of Cm of a lifting line.
        """
        header = ["Coefficient"] + list(self.columns)
        sep = ["---"] * len(header)
        lines = [
            f"Table: Derivative matrix in {self.axes} axes.",
            "",
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(sep) + " |",
        ]
        for i, row_name in enumerate(self.rows):
            vals = [
                f"{self.matrix[i, j]:.6g}" if math.isfinite(self.matrix[i, j]) else "nan"
                for j in range(len(self.columns))
            ]
            lines.append("| " + " | ".join([row_name] + vals) + " |")
        for note in _quantity_rating_notes(self.notes):
            lines += ["", note]
        return "\n".join(lines)


class DerivativeMatrixAllDict(dict):
    """Dictionary holding the derivative matrices for body, stability and wind axes.

    Parameters
    ----------
    matrices : dict of str to numpy.ndarray
        Derivative matrices keyed by axis system: ``"body"``, ``"stability"``, ``"wind"``.
    results : dict of str to DerivativeMatrixResult
        Full result objects for each axis system.
    rows : tuple of str
        Fixed row labels: ``("CL", "CD", "CY", "Cl", "Cm", "Cn")``.
    columns : tuple of str
        Column labels in group order.
    units : tuple of str
        Units per column: ``"1/rad"`` for angles and deflections, ``"-"`` for h/c and rates.
    methods : tuple of str
        Finite-difference scheme and step per column.
    drag_basis : str
        ``"CD_total"`` if any group uses total drag, else ``"CDi"``.
    b_ref : float
        Reference span [m].
    c_ref : float
        Reference chord [m].
    ref_point : numpy.ndarray
        Moment reference point [m], shape (3,).
    device : str
        Device of the solves (``"cpu"``, ``"gpu"`` or ``"mixed"``).
    precision : str
        Precision of the solves (``"float64"``, ``"float32"`` or ``"mixed"``).
    diagnostics : dict of str to Any
        Diagnostic quantities.
    notes : list of str
        Notes on the methods and conventions.
    base : SolverResult or None, optional
        Result of the base flight condition.
    stepped_trust_min : dict or None, optional
        The stepped case with the lowest trust over all groups, when its
        trust rating or score is lower than that of the base case (the
        ``stepped_trust_min`` of the group tools; ``group`` names the
        group). None when no stepped case is lower. The trust of the result
        stays the trust of the base case.
    """

    def __init__(
        self,
        matrices: dict[str, np.ndarray],
        *,
        results: dict[str, DerivativeMatrixResult],
        rows: tuple[str, ...],
        columns: tuple[str, ...],
        units: tuple[str, ...],
        methods: tuple[str, ...],
        drag_basis: str,
        b_ref: float,
        c_ref: float,
        ref_point: np.ndarray,
        device: str,
        precision: str,
        diagnostics: dict[str, Any],
        notes: list[str],
        base: SolverResult | None = None,
        stepped_trust_min: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(matrices)
        self.results = results
        self.rows = rows
        self.columns = columns
        self.units = units
        self.methods = methods
        self.axes = "all"
        self.drag_basis = drag_basis
        self.b_ref = b_ref
        self.c_ref = c_ref
        self.ref_point = ref_point
        self.device = device
        self.precision = precision
        self.diagnostics = diagnostics
        self.notes = notes
        self.base = base
        self.stepped_trust_min = stepped_trust_min

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dictionary."""
        from ventorum.utils.jsonsafe import json_safe

        out: dict[str, Any] = {
            "matrices": {
                name: [[_json_float(v) for v in row] for row in mat]
                for name, mat in self.items()
            },
            "rows": list(self.rows),
            "columns": list(self.columns),
            "units": list(self.units),
            "methods": list(self.methods),
            "axes": "all",
            "drag_basis": self.drag_basis,
            "b_ref": _json_float(self.b_ref),
            "c_ref": _json_float(self.c_ref),
            "ref_point": [_json_float(v) for v in self.ref_point],
            "device": self.device,
            "precision": self.precision,
            "diagnostics": json_safe(self.diagnostics),
            "notes": list(self.notes),
            "stepped_trust_min": None if self.stepped_trust_min is None else dict(self.stepped_trust_min),
        }
        return out

    def as_table(self) -> str:
        """Return Markdown tables for body, stability and wind axes.

        Each table gives its notes with the rating UNRELIABLE (see
        :meth:`DerivativeMatrixResult.as_table`).
        """
        parts = []
        for name in ("body", "stability", "wind"):
            res = self.results[name]
            parts.append(res.as_table())
        return "\n\n".join(parts)


def derivative_matrix(
    geometry: Aircraft | LiftingSurface,
    condition: FlightCondition,
    settings: SolverSettings | None = None,
    *,
    groups: tuple[str, ...] | list[str] = ("static", "control", "rate"),
    controls: list[str] | None = None,
    axes: str = "body",
) -> DerivativeMatrixResult | DerivativeMatrixAllDict:
    """Compute the aerodynamic derivative matrix of one flight state.

    Parameters
    ----------
    geometry : Aircraft or LiftingSurface
        Case geometry. A single surface is wrapped into an aircraft.
    condition : FlightCondition
        Base flight condition.
    settings : SolverSettings or None
        Solver settings (default: :class:`SolverSettings`).
    groups : sequence of str
        Derivative groups to include. Default ``("static", "control", "rate")``.
        In ground effect (``condition.h`` set), ``"height"`` is added when
        ``groups`` is the default. With the height group, the static and
        height columns come from :func:`height_derivatives`. Without it,
        the static columns come from :func:`static_derivatives` (alpha and
        beta steps only), also in ground effect.
    controls : list of str or None
        Control surface names to differentiate. None selects all controls
        of the aircraft.
    axes : str
        Moment axes: ``"body"`` (default), ``"stability"``, ``"wind"``,
        or ``"all"`` (returns three matrices in a dict).

    Returns
    -------
    DerivativeMatrixResult or DerivativeMatrixAllDict
        The derivative matrix, row and column labels, units, methods,
        diagnostics, and solver metadata.

    Raises
    ------
    ValueError
        For an unknown group, an unknown control name, an unknown axis system,
        or requesting ``"height"`` in free air.
    GroundStrikeError
        If the base case or a stepped case touches the ground.
    """
    from ventorum.geometry import lattice_cache
    from ventorum.solvers.factory import make_solver, resolve_solver_type
    from ventorum.utils.deprecation import canonical_settings
    from ventorum.utils.validation import validate_aircraft, validate_flight_condition, validate_solver_settings

    ac = Aircraft(name="SingleWing", surfaces=[geometry]) if isinstance(geometry, LiftingSurface) else geometry
    ac = ac.clone()
    settings = SolverSettings() if settings is None else settings
    validate_flight_condition(condition)
    settings = canonical_settings(settings)
    validate_solver_settings(settings)
    canonical = resolve_solver_type(settings.solver_type)
    if canonical == "fourier":
        raise ValueError("The Fourier solver has no derivative matrix. Use solver_type 'vlm', 'linear' or 'nonlinear'.")
    if canonical not in ("vlm", "linear", "nonlinear"):
        raise ValueError(
            f"derivative_matrix supports solver_type 'vlm', 'linear' or 'nonlinear', got {settings.solver_type!r}. "
            "For the 3D panel method, run analyze at the stepped conditions and take the differences."
        )

    if axes not in _VALID_AXES:
        raise ValueError(f"'axes' must be one of {list(_VALID_AXES)}, got {axes!r}.")

    in_ground = condition.h is not None
    effective_groups = effective_groups_of(groups, in_ground)

    known_controls = list(ac.control_names())
    ctrl_names: list[str] = []
    if "control" in effective_groups:
        if controls is not None:
            for n in controls:
                if n not in known_controls:
                    raise ValueError(f"Unknown control surface {n!r}; known control names: {known_controls}.")
            ctrl_names = list(controls)
        else:
            ctrl_names = list(known_controls)

    validate_aircraft(ac)
    solver = make_solver(canonical)
    fp = lattice_cache.surfaces_fingerprint(ac)
    geo = lattice_cache.geometry_info(fp, ac)
    ac.compute_reference_values(auto=geo["auto_ref"])
    rp = np.asarray(ac.moment_reference(), dtype=float)
    b_ref, c_ref = float(ac.b_ref), float(ac.c_ref)

    # Cost rule: resolve n_chord once so that all groups share the exact same mesh.
    if settings.n_chord is None and solver.collocation == "vlm":
        settings = settings.clone()
        cases_probe = _mesh_probe_cases(ac, condition, settings, effective_groups, rp, ctrl_names, fingerprint=fp)
        settings.n_chord = max(
            solver.resolve_n_chord(a, settings, c, None, rp, fingerprint=fp if a is ac else None)
            for a, c in cases_probe
        )

    # Solve the constituent groups in body axes
    body_columns: list[np.ndarray] = []
    col_names: list[str] = []
    col_units: list[str] = []
    col_methods: list[str] = []
    diagnostics: dict[str, Any] = {}
    notes: list[str] = []
    group_notes: list[list[str]] = []
    devices: set[str] = set()
    precisions: set[str] = set()
    base_result: SolverResult | None = None
    drag_bases: set[str] = set()
    stepped: list[tuple[str, dict[str, Any] | None]] = []

    # 1. Static and height groups. Without the height group, the static
    # columns come from static_derivatives also in ground effect: the bank
    # and height cases are then not solved, and a strike of one of them
    # does not refuse the static columns.
    if in_ground and "height" in effective_groups:
        has_static = "static" in effective_groups
        try:
            h_res = height_derivatives(ac, condition, settings, axes="body")
        except GroundStrikeError as exc:
            raise GroundStrikeError(
                f"{exc} derivative_matrix uses fixed steps (alpha 0.5 deg, beta 1 deg, phi 0.5 deg, h 0.05 "
                "of the smallest clearance): use a larger height, leave out the height group, or call "
                "height_derivatives with smaller steps.") from exc
        devices.add(h_res.device)
        precisions.add(h_res.precision)
        stepped.append(("height", h_res.stepped_trust_min))
        base_result = h_res.base
        drag_bases.add(h_res.drag_basis)
        group_notes.append(h_res.notes)
        diagnostics["irodov_margin"] = h_res.irodov.get("margin")
        diagnostics["irodov"] = dict(h_res.irodov)
        cl_a = float(h_res.matrix[0, 0])
        cm_a = float(h_res.matrix[4, 0])
        if abs(cl_a) > 1e-9:
            x_np = float(rp[0] - c_ref * cm_a / cl_a)
            diagnostics["neutral_point_x"] = x_np
            diagnostics["static_margin"] = float((x_np - rp[0]) / c_ref)
        else:
            diagnostics["neutral_point_x"] = None
            diagnostics["static_margin"] = None

        if has_static:
            # alpha
            body_columns.append(h_res.matrix[:, 0])
            col_names.append("alpha")
            col_units.append("1/rad")
            col_methods.append(f"central, {h_res.steps['alpha_deg']:g} deg")
            # beta
            body_columns.append(h_res.matrix[:, 1])
            col_names.append("beta")
            col_units.append("1/rad")
            col_methods.append(f"central, {h_res.steps['beta_deg']:g} deg")

        # phi
        body_columns.append(h_res.matrix[:, 2])
        col_names.append("phi")
        col_units.append("1/rad")
        col_methods.append(f"central, {h_res.steps['phi_deg']:g} deg")
        # h_over_c
        body_columns.append(h_res.matrix[:, 3])
        col_names.append("h_over_c")
        col_units.append("-")
        col_methods.append(f"central, {h_res.steps['h_m'] / c_ref:.4g}")
    else:
        if "static" in effective_groups:
            s_res = static_derivatives(ac, condition, settings, axes="body")
            devices.add(s_res.device)
            precisions.add(s_res.precision)
            stepped.append(("static", s_res.stepped_trust_min))
            base_result = s_res.base
            drag_bases.add(s_res.drag_basis)
            group_notes.append(s_res.notes)
            diagnostics["static_margin"] = s_res.static_margin
            diagnostics["neutral_point_x"] = s_res.neutral_point_x

            # alpha
            body_columns.append(s_res.matrix[:, 0])
            col_names.append("alpha")
            col_units.append("1/rad")
            col_methods.append(f"central, {s_res.steps['alpha_deg']:g} deg")
            # beta
            body_columns.append(s_res.matrix[:, 1])
            col_names.append("beta")
            col_units.append("1/rad")
            col_methods.append(f"central, {s_res.steps['beta_deg']:g} deg")

    # 2. Control group
    if "control" in effective_groups and ctrl_names:
        # Keep the original VLM base arithmetic, also with shared wake directions.
        c_res = control_derivatives(ac, condition, settings, controls=ctrl_names, axes="body", hinge_alpha=False,
                                    _base=base_result if canonical != "vlm" else None)
        devices.add(c_res.device)
        precisions.add(c_res.precision)
        stepped.append(("control", c_res.stepped_trust_min))
        if base_result is None:
            base_result = c_res.base
        drag_bases.add(c_res.drag_basis)
        group_notes.append(c_res.notes)

        ctrl_diags: dict[str, Any] = {}
        for name in ctrl_names:
            cd = c_res.derivatives[name]
            col_vec = np.array([cd.CL, cd.CD, cd.CY, cd.Cl, cd.Cm, cd.Cn], dtype=float)
            body_columns.append(col_vec)
            col_names.append(f"delta:{name}")
            col_units.append("1/rad")
            col_methods.append(f"{cd.scheme}, {math.degrees(cd.step):g} deg")

            # Near/far lateral diagnostics
            cn_stab = transform_moments(
                cd.Cl, cd.Cm, cd.Cn,
                float(condition.alpha), float(condition.beta),
                to="stability", from_axes="body",
                b_ref=b_ref, c_ref=c_ref,
            )["Cn"]
            warns = near_far_lateral_warnings(
                CY=cd.CY,
                CY_farfield=cd.CY_farfield,
                Cn=cn_stab,
                Cn_trefftz=cd.Cn_trefftz,
            )
            ctrl_diag = {
                "CY_farfield": _json_float(cd.CY_farfield),
                "Cn_trefftz": _json_float(cd.Cn_trefftz),
                "warnings": list(warns),
            }
            ctrl_diags[name] = ctrl_diag
        diagnostics["controls"] = ctrl_diags

    # 3. Rate group
    if "rate" in effective_groups:
        r_res = rate_derivatives(ac, condition, settings, axes="body", _base=base_result)
        devices.add(r_res.device)
        precisions.add(r_res.precision)
        stepped.append(("rate", r_res.stepped_trust_min))
        if base_result is None:
            base_result = r_res.base
        drag_bases.add(r_res.drag_basis)
        group_notes.append(r_res.notes)

        for j, rate_name in enumerate(("p_hat", "q_hat", "r_hat")):
            body_columns.append(r_res.matrix[:, j])
            col_names.append(rate_name)
            col_units.append("-")
            col_methods.append(f"central, {r_res.step:g}")

    n_cols = len(body_columns)
    if n_cols > 0:
        matrix_body = np.column_stack(body_columns)
    else:
        matrix_body = np.empty((6, 0), dtype=float)

    # Each group has the GPU memory note of its own solves; the matrix has one for all groups.
    from ventorum.gpu.memory import combined_memory_notes, is_memory_note

    notes.extend(note for group in group_notes for note in group if not is_memory_note(note))
    notes.extend(combined_memory_notes(group_notes))
    drag_basis = "CD_total" if "CD_total" in drag_bases else "CDi"
    stepped_min = _lowest_stepped_trust(stepped)
    dev_str = devices.pop() if len(devices) == 1 else "mixed"
    prec_str = precisions.pop() if len(precisions) == 1 else "mixed"

    # Moment transformation matrices
    rot_stab = moment_axes_matrix(
        float(condition.alpha), float(condition.beta),
        to="stability", from_axes="body",
        b_ref=b_ref, c_ref=c_ref,
    )
    rot_wind = moment_axes_matrix(
        float(condition.alpha), float(condition.beta),
        to="wind", from_axes="body",
        b_ref=b_ref, c_ref=c_ref,
    )

    # The rate columns turn with the rates and the moments together, as
    # rate_derivatives does (rate_axes_transform). The other columns keep
    # their variables; only their moment rows turn.
    rate_cols = [j for j, name in enumerate(col_names) if name in _RATE_COLUMNS]
    rate_rot = {
        "stability": rotation_body_to_stability(float(condition.alpha)),
        "wind": rotation_body_to_wind(float(condition.alpha), float(condition.beta)),
    }

    def _matrix_in(ax_name: str) -> np.ndarray:
        if ax_name == "body" or n_cols == 0:
            return matrix_body.copy()
        rot = rot_stab if ax_name == "stability" else rot_wind
        m = matrix_body.copy()
        m[3:] = rot @ matrix_body[3:]
        if rate_cols:
            m[:, rate_cols] = rate_axes_transform(matrix_body[:, rate_cols], rate_rot[ax_name], b_ref, c_ref)
        return m

    if axes == "all":
        matrices = {name: _matrix_in(name) for name in ("body", "stability", "wind")}
        results = {
            name: DerivativeMatrixResult(
                matrix=matrices[name],
                rows=_ROWS,
                columns=tuple(col_names),
                units=tuple(col_units),
                methods=tuple(col_methods),
                axes=name,
                drag_basis=drag_basis,
                b_ref=b_ref,
                c_ref=c_ref,
                ref_point=rp,
                device=dev_str,
                precision=prec_str,
                diagnostics=dict(diagnostics),
                notes=list(dict.fromkeys(notes)),
                base=base_result,
                stepped_trust_min=stepped_min,
            )
            for name in ("body", "stability", "wind")
        }
        return DerivativeMatrixAllDict(
            matrices,
            results=results,
            rows=_ROWS,
            columns=tuple(col_names),
            units=tuple(col_units),
            methods=tuple(col_methods),
            drag_basis=drag_basis,
            b_ref=b_ref,
            c_ref=c_ref,
            ref_point=rp,
            device=dev_str,
            precision=prec_str,
            diagnostics=diagnostics,
            notes=list(dict.fromkeys(notes)),
            base=base_result,
            stepped_trust_min=stepped_min,
        )

    mat_out = _matrix_in(axes)
    return DerivativeMatrixResult(
        matrix=mat_out,
        rows=_ROWS,
        columns=tuple(col_names),
        units=tuple(col_units),
        methods=tuple(col_methods),
        axes=axes,
        drag_basis=drag_basis,
        b_ref=b_ref,
        c_ref=c_ref,
        ref_point=rp,
        device=dev_str,
        precision=prec_str,
        diagnostics=diagnostics,
        notes=list(dict.fromkeys(notes)),
        base=base_result,
        stepped_trust_min=stepped_min,
    )
