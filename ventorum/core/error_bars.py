# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Compute numerical error bars (layer 1) from three spanwise mesh levels.

The bar covers the spanwise discretisation error of one force or moment
coefficient with the Grid Convergence Index (GCI) of Roache (1998). The
observed order of convergence comes from the fixed-point iteration of
Celik et al. (2008) for non-constant refinement ratios. The convergence
states (monotonic, oscillatory, divergent) follow Oberkampf and Roy
(2010); monotonic values are divergent only when the equation of Celik
et al. (2008) with the actual ratios has no positive order. The
oscillatory rule, the order limits 0.5 and 2.0, and the "roundoff" and
"not_converged_order" rules are project decisions
(conservative choices), not results of these sources.

Index 1 is always the FINE mesh: ``f1`` and ``N1`` are the fine-level
value and panel count, ``f2`` and ``N2`` the medium level, ``f3`` and
``N3`` the coarse level. All half-widths are absolute, never relative,
so a coefficient near zero needs no division.

The bar covers the spanwise discretisation error only. The chordwise
error is not in the bar. The bar is about the mesh, not about the model.

References
----------
P. J. Roache, Verification and Validation in Computational Science and
Engineering, Hermosa Publishers, 1998.
I. B. Celik, U. Ghia, P. J. Roache, C. J. Freitas, H. Coleman and
P. E. Raad, "Procedure for estimation and reporting of uncertainty due
to discretization in CFD applications", Journal of Fluids Engineering
130(7), 078001, 2008.
W. L. Oberkampf and C. J. Roy, Verification and Validation in
Scientific Computing, Cambridge University Press, 2010.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from ventorum.core.datatypes import (
    Aircraft,
    FlightCondition,
    LiftingSurface,
    SolverResult,
    SolverSettings,
)
from ventorum.core.trust import _quantity_rating_notes

#: Method of a monotonic numerical layer.
METHOD = "GCI, Roache (1998); observed order, Celik et al. (2008)"

#: Allowed values of ``ErrorBar.status``. Layer 1 sets only
#: ``"numerical_only"``; layer 2 sets only ``"input_only"``; the
#: combination sets only ``"numerical_and_input"``.
STATUS_VALUES = (
    "statistically_calibrated",
    "model_form_estimated",
    "numerical_only",
    "input_only",
    "numerical_and_input",
    "outside_envelope",
)

#: Coefficients with an error bar, in output order.
COEFFICIENT_NAMES = ("CL", "CD", "CY", "Cl", "Cm", "Cn")

#: Note present in the notes of every layer-1 result.
LAYER_NOTE = (
    "Layer 1 only: spanwise discretisation error. "
    "It is not an error against experiment."
)

#: Note present in the notes of every layer-2 result.
INPUT_LAYER_NOTE = (
    "Layer 2 only: input uncertainty by first-order propagation. "
    "It is not an error against experiment."
)

#: Note of a combined bar without an interval (layer 1 has no interval).
NO_COMBINED_INTERVAL_NOTE = (
    "no combined interval: the numerical layer has no interval, "
    "so the root sum of squares has no interval"
)

#: Note of a combined result.
COMBINED_NOTE = (
    "Combined layer 1 (numerical) and layer 2 (input) by root sum of "
    "squares of independent contributions; the interval is centred on "
    "the fine-level value of layer 1."
)

#: Note of a bar without an interval (divergent convergence).
DIVERGENT_NOTE = (
    "no numerical error bar because these three levels give no positive order of convergence"
)

#: Note of a bar with a value that is not finite at one mesh level.
NON_FINITE_NOTE = "a mesh-level value is not finite"

#: Note of a result without a CD bar because the drag basis changes.
DRAG_BASIS_NOTE = (
    "no CD bar: the fine level has profile drag, but a coarser level has "
    "no CD_total, so the drag basis is not the same at the three levels"
)

#: Note of a bar whose observed-order iteration did not converge.
NOT_CONVERGED_ORDER_NOTE = (
    "the observed order of convergence was not found; "
    "the bar uses a conservative rule"
)

#: Smallest fine-level panel count. Below it the coarse level is too coarse.
MIN_FINE_PANELS = 16

#: Same coefficient floor as the float32 trim tolerance (about ten times round-off).
FLOAT32_FLOOR = 1e-6

#: Trusted range of the observed order for the GCI.
ORDER_LOWER = 0.5
ORDER_UPPER = 2.0
_ORDER_TOL = 1e-10
#: Keep the previous limit for the diagnostic Richardson value only.
_EXTRAPOLATION_ORDER_MAX = 4.0
HIGH_ORDER_NOTE = (
    "the observed order exceeds the formal order of 2. "
    "The half-width is three times the largest adjacent difference"
)


def _above_formal_order(order: float) -> bool:
    """Allow for the stopping tolerance of the order iteration at order two."""
    return order > ORDER_UPPER + _ORDER_TOL


def _level_precision(result: SolverResult) -> str:
    """Read the precision of the solve. Fourier has no dispatch record and uses float64."""
    return (result.details.get("dispatch") or {}).get("precision", "float64")


def _precision_note(precisions: list[str], order: str) -> str:
    """Describe the precision of each level and the float32 floor [-]."""
    prefix = "Mixed precision" if len(set(precisions)) > 1 else "Precision"
    return (
        f"{prefix} ({order}): {', '.join(precisions)}. "
        f"The round-off limit and minimum half-width use {FLOAT32_FLOOR:g} "
        "times the largest absolute coefficient or 1, whichever is larger."
    )


def _json_float(value: float | None) -> float | None:
    """Return *value* as a float, or None when it is None or not finite.

    Strict JSON has no NaN and no infinity, so these become None.
    """
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _interval_format(low: float | None, high: float | None) -> str:
    """Keep six decimals unless they hide a nonzero interval."""
    if low is not None and high is not None and low != high and round(low, 6) == round(high, 6):
        return ""
    return ".6f"


@dataclass(slots=True)
class LayerContribution:
    """Uncertainty contribution of one layer to one coefficient.

    Attributes
    ----------
    layer : str
        Layer name: ``"numerical"`` (layer 1) or ``"input"`` (layer 2).
    half_width : float or None
        Half-width of the interval in coefficient units, or None when the
        layer gives no interval.
    method : str
        Method that produced the contribution. Layer 2 names the GUM law
        of propagation of uncertainty and the gradient method.
    state : str
        Convergence state of layer 1: ``"roundoff"``, ``"monotonic"``,
        ``"oscillatory"``, ``"divergent"`` or ``"not_converged_order"``.
        The directional panel bar uses ``"monotonic"``, ``"estimate"``
        or ``"no_estimate"``.
        Layer 2 uses ``"propagated"``.
    observed_order : float or None
        Observed order of convergence, when found (layer 1 only).
    safety_factor : float or None
        Safety factor used in the half-width, when one applies (layer 1 only).
    f_extrapolated : float or None
        Richardson-extrapolated value for information only (layer 1).
        The interval uses the fine mesh or the directional panel base mesh.
    levels : list[int]
        Spanwise counts from fine to coarse. The directional panel bar
        and layer 2 leave this list empty.
    values : list[float]
        Coefficients from fine to coarse. The directional panel bar
        and layer 2 leave this list empty.
    order_clamped_low : bool
        True when the numerical bar uses 0.5 because the observed order
        is lower. The bar notes give the spread of the three values [-].
    """

    layer: str = "numerical"
    half_width: float | None = None
    method: str = METHOD
    state: str = "monotonic"
    observed_order: float | None = None
    safety_factor: float | None = None
    f_extrapolated: float | None = None
    levels: list[int] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    order_clamped_low: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return the contribution as a dict with JSON types only.

        A number that is not finite becomes None (strict JSON).
        """
        return {
            "layer": str(self.layer),
            "half_width": _json_float(self.half_width),
            "method": str(self.method),
            "state": str(self.state),
            "observed_order": _json_float(self.observed_order),
            "order_clamped_low": bool(self.order_clamped_low),
            "safety_factor": _json_float(self.safety_factor),
            "f_extrapolated": _json_float(self.f_extrapolated),
            "levels": [int(n) for n in self.levels],
            "values": [_json_float(v) for v in self.values],
        }


@dataclass(slots=True)
class ErrorBar:
    """Error bar of one coefficient, with one entry per layer.

    Attributes
    ----------
    name : str
        Coefficient name (``"CL"``, ``"CD"``, ``"CY"``, ``"Cl"``,
        ``"Cm"`` or ``"Cn"``).
    value : float
        Coefficient value [-] on the fine mesh (f1). The combined bar uses
        the fine-level value of layer 1. The directional panel bar uses
        the coarse base mesh that starts both refinements.
    interval_low : float or None
        Lower bound of the interval [-], or None without an interval.
    interval_high : float or None
        Upper bound of the interval [-], or None without an interval.
    status : str
        One of ``STATUS_VALUES``. Layer 1 sets ``"numerical_only"``,
        layer 2 sets ``"input_only"`` and the combination sets
        ``"numerical_and_input"``.
    coverage : float or None
        Stated probability of coverage. Always None in the present code (only a
        calibrated bar has a coverage).
    layers : dict[str, LayerContribution]
        Contribution of each layer, keyed by layer name.
    notes : list[str]
        Human-readable notes about this bar.
    input_shares : dict[str, float]
        Share of each input in the input-uncertainty variance ``u_c^2``
        (layer 2 only; empty without an input layer). The shares sum to 1
        when ``u_c > 0``; with correlations a share can be negative.
    gradient_methods : dict[str, str]
        Gradient method of each input (layer 2 only; empty without an
        input layer): ``"adjoint"`` or ``"central differences"``.
    """

    name: str = "CL"
    value: float = 0.0
    interval_low: float | None = None
    interval_high: float | None = None
    status: str = "numerical_only"
    coverage: float | None = None
    layers: dict[str, LayerContribution] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    input_shares: dict[str, float] = field(default_factory=dict)
    gradient_methods: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Check that the status is one of the allowed values."""
        if self.status not in STATUS_VALUES:
            raise ValueError(
                f"Unknown error-bar status {self.status!r}. "
                f"Use one of {list(STATUS_VALUES)}."
            )

    @property
    def state(self) -> str | None:
        """Convergence state of the numerical layer, else of the input layer, else None."""
        layer = self.layers.get("numerical")
        if layer is not None:
            return layer.state
        layer = self.layers.get("input")
        return layer.state if layer is not None else None

    @property
    def half_width(self) -> float | None:
        """Half-width of the interval, or None without an interval.

        With both layers present this is the root sum of squares of the
        two half-widths; with one layer it is that half-width.
        """
        num = self.layers.get("numerical")
        inp = self.layers.get("input")
        h_num = num.half_width if num is not None else None
        h_in = inp.half_width if inp is not None else None
        if num is not None and inp is not None:
            if h_num is None or h_in is None:
                return None
            return math.sqrt(h_num * h_num + h_in * h_in)
        if num is not None:
            return h_num
        return h_in

    def to_dict(self) -> dict[str, Any]:
        """Return the bar as a dict with JSON types only.

        A number that is not finite becomes None (strict JSON).
        """
        return {
            "name": str(self.name),
            "value": _json_float(self.value),
            "interval_low": _json_float(self.interval_low),
            "interval_high": _json_float(self.interval_high),
            "status": str(self.status),
            "coverage": _json_float(self.coverage),
            "layers": {k: v.to_dict() for k, v in self.layers.items()},
            "notes": [str(n) for n in self.notes],
            "input_shares": {str(k): _json_float(v) for k, v in self.input_shares.items()},
            "gradient_methods": {str(k): str(v) for k, v in self.gradient_methods.items()},
        }


@dataclass(slots=True)
class ErrorBarResult:
    """Numerical error bars of the six force and moment coefficients.

    Attributes
    ----------
    bars : dict[str, ErrorBar]
        Bars keyed by coefficient (``"CL"``, ``"CD"``, ``"CY"``,
        ``"Cl"``, ``"Cm"``, ``"Cn"``). The ``"CD"`` bar is not present
        when the drag basis is not the same at the three levels; a note
        then says so.
    axes : str
        Moment axis system of the Cl, Cm and Cn bars (``"body"``,
        ``"stability"`` or ``"wind"``).
    drag_basis : str
        Drag coefficient used for the CD bar.
    solver : str
        Solver that produced the three mesh levels.
    levels : list[int]
        Spanwise panel counts from fine to coarse. The directional panel
        tool lists them from the coarse base mesh to the fine mesh.
    results : list[SolverResult]
        Solver results from fine to coarse. The directional panel tool
        gives the base, then chordwise and spanwise refinements, each
        from coarse to fine. These results stay out of ``to_dict``.
    notes : list[str]
        Human-readable notes about this result.
    """

    bars: dict[str, ErrorBar] = field(default_factory=dict)
    axes: str = "body"
    drag_basis: str = ""
    solver: str = ""
    levels: list[int] = field(default_factory=list)
    results: list[SolverResult] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    # Immutable snapshots for same-case checks. Like results, these internal
    # fingerprints are not part of the JSON payload.
    _case: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        """Return the result as a dict with JSON types only."""
        return {
            "bars": {k: v.to_dict() for k, v in self.bars.items()},
            "axes": str(self.axes),
            "drag_basis": str(self.drag_basis),
            "solver": str(self.solver),
            "levels": [int(n) for n in self.levels],
            "notes": [str(n) for n in self.notes],
        }

    def summary(self) -> str:
        """Return a short Markdown table with name, value, low, high, state.

        Each note that rates a quantity UNRELIABLE follows the last row. An
        example is the share of the height in the Cm bar of a lifting line.
        """
        lines = [
            "| name | value | low | high | state |",
            "| --- | --- | --- | --- | --- |",
        ]
        for name in COEFFICIENT_NAMES:
            bar = self.bars.get(name)
            if bar is None:
                continue
            spec = _interval_format(bar.interval_low, bar.interval_high)
            low = "n/a" if bar.interval_low is None else format(bar.interval_low, spec)
            high = "n/a" if bar.interval_high is None else format(bar.interval_high, spec)
            lines.append(
                f"| {bar.name} | {bar.value:{spec}} | {low} | {high} | {bar.state} |"
            )
        for note in _quantity_rating_notes(self.notes):
            lines += ["", note]
        return "\n".join(lines)


def mesh_levels(n_fine: int) -> list[int]:
    """Return the three spanwise panel counts [N1, N2, N3].

    Parameters
    ----------
    n_fine : int
        Fine-level (user) panel count per semi-span (N1).

    Returns
    -------
    list[int]
        ``[N1, N2, N3]`` with ``N2 = round(N1 / sqrt(2))`` and
        ``N3 = round(N2 / sqrt(2))``. Index 1 is the fine mesh.

    Raises
    ------
    ValueError
        If ``n_fine`` is below 16 (the coarse level would be too coarse).
    """
    n1 = int(n_fine)
    if n1 < MIN_FINE_PANELS:
        raise ValueError(
            f"n_fine={n1} is too coarse for a three-level error bar; "
            f"use at least {MIN_FINE_PANELS} spanwise panels."
        )
    root2 = math.sqrt(2.0)
    n2 = int(round(n1 / root2))
    n3 = int(round(n2 / root2))
    return [n1, n2, n3]


def refinement_ratios(levels: list[int]) -> tuple[float, float]:
    """Return the refinement ratios (r21, r32) from real panel counts.

    Parameters
    ----------
    levels : list[int]
        Spanwise panel counts [N1, N2, N3], index 1 is the fine mesh.

    Returns
    -------
    tuple[float, float]
        ``(N1 / N2, N2 / N3)``, with the representative cell size
        ``h_i = 1 / N_i`` (spanwise only).
    """
    n1, n2, n3 = (int(levels[0]), int(levels[1]), int(levels[2]))
    return (n1 / n2, n2 / n3)


#: Largest observed order that the bracketing solve of
#: :func:`observed_order` looks for [-]. A larger order is not found.
ORDER_SEARCH_MAX = 100.0


def monotonic_ratio_limit(r21: float, r32: float) -> float:
    """Return the limit of ``R = eps21 / eps32`` for a positive observed order.

    For monotonic values (``R > 0``) the equation of Celik et al. (2008),
    with index 1 = fine, is::

        eps32 / eps21 = g(p) = r21^p * (r32^p - 1) / (r21^p - 1)

    The function g increases strictly with p (its logarithmic derivative
    is ``a e^(a p) / (e^(a p) - 1) - b / (e^(b p) - 1) > 0`` with
    ``a = ln r32`` and ``b = ln r21``), from ``ln(r32) / ln(r21)`` at
    ``p -> 0`` to infinity. So a positive order exists only when
    ``R < ln(r21) / ln(r32)``. With a constant ratio the limit is 1.

    Parameters
    ----------
    r21 : float
        Refinement ratio of fine to medium (N1 / N2) [-].
    r32 : float
        Refinement ratio of medium to coarse (N2 / N3) [-].

    Returns
    -------
    float
        ``ln(r21) / ln(r32)`` [-].
    """
    return math.log(float(r21)) / math.log(float(r32))


def _log_g(p: float, r21: float, r32: float) -> float | None:
    """Return ln g(p) of :func:`monotonic_ratio_limit`, or None on overflow."""
    try:
        a1 = math.expm1(p * math.log(r21))
        a2 = math.expm1(p * math.log(r32))
    except OverflowError:
        return None
    if not (math.isfinite(a1) and math.isfinite(a2)) or a1 <= 0.0 or a2 <= 0.0:
        return None
    return p * math.log(r21) + math.log(a2) - math.log(a1)


def observed_order(
    f1: float,
    f2: float,
    f3: float,
    r21: float,
    r32: float,
) -> float | None:
    """Return the observed order of convergence, or None when not found.

    Use the fixed-point iteration of Celik et al. (2008) for non-constant
    refinement ratios, with index 1 = fine::

        eps21 = f2 - f1,  eps32 = f3 - f2,  s = sign(eps32 / eps21)
        p = | ln|eps32 / eps21| + q(p) | / ln(r21)
        q(p) = ln((r21^p - s) / (r32^p - s))

    The iteration starts from ``p = |ln|eps32 / eps21|| / ln(r21)``
    (q = 0), runs at most 100 times and stops when the change of p is
    below 1e-10.

    For monotonic values (``s = +1``) the order is the positive root of the
    equation without the absolute value,
    ``ln|eps32 / eps21| + q(p) = p ln(r21)``. That root exists only when
    ``R = eps21 / eps32`` is below :func:`monotonic_ratio_limit`; else the
    function returns None (the change does not fall at a positive order).
    A fixed point of the iteration that is not that root (the absolute
    value changed its sign) is not accepted. When the iteration does not
    converge (with ``r32`` much larger than ``r21`` the fixed-point map is
    not a contraction), the same equation is solved by bisection on
    ``0 < p <= ORDER_SEARCH_MAX``; it has one root because g increases
    strictly with p.

    Parameters
    ----------
    f1 : float
        Fine-level coefficient value [-].
    f2 : float
        Medium-level coefficient value [-].
    f3 : float
        Coarse-level coefficient value [-].
    r21 : float
        Refinement ratio of fine to medium (N1 / N2) [-].
    r32 : float
        Refinement ratio of medium to coarse (N2 / N3) [-].

    Returns
    -------
    float or None
        The observed order, or None when there is no positive order, the
        iteration and the bisection do not find it, or a value is not
        finite.
    """
    eps21 = float(f2) - float(f1)
    eps32 = float(f3) - float(f2)
    r21 = float(r21)
    r32 = float(r32)
    if not (math.isfinite(eps21) and math.isfinite(eps32)):
        return None
    if not (math.isfinite(r21) and math.isfinite(r32)):
        return None
    if r21 <= 1.0 or r32 <= 1.0:
        return None
    if eps21 == 0.0 or eps32 == 0.0:
        return None
    ratio = eps32 / eps21
    if not math.isfinite(ratio) or ratio == 0.0:
        return None
    s = 1.0 if ratio > 0.0 else -1.0
    log_r21 = math.log(r21)
    if not math.isfinite(log_r21) or log_r21 <= 0.0:
        return None
    log_abs = math.log(abs(ratio))
    if not math.isfinite(log_abs):
        return None
    if s > 0.0 and 1.0 / ratio >= monotonic_ratio_limit(r21, r32):
        # No positive root: the change does not fall at a positive order.
        return None
    p = abs(log_abs) / log_r21
    if not math.isfinite(p):
        return None
    for _ in range(100):
        try:
            a1 = r21**p - s
            a2 = r32**p - s
        except OverflowError:
            break
        if not (math.isfinite(a1) and math.isfinite(a2)):
            break
        if a1 <= 0.0 or a2 <= 0.0:
            break
        q = math.log(a1 / a2)
        if not math.isfinite(q):
            break
        p_new = abs(log_abs + q) / log_r21
        if not math.isfinite(p_new):
            break
        if abs(p_new - p) < _ORDER_TOL:
            if s < 0.0:
                return float(p_new)
            # Accept only the root of the equation without the absolute value.
            if log_abs + q > 0.0:
                return float(p_new)
            break
        p = p_new
    if s < 0.0:
        return None
    # Bisection on ln g(p) = ln(eps32 / eps21) (monotonic values only).
    lo, hi = 0.0, ORDER_SEARCH_MAX
    g_hi = _log_g(hi, r21, r32)
    if g_hi is None or g_hi < log_abs:
        return None
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        g_mid = _log_g(mid, r21, r32)
        if g_mid is None:
            return None
        if g_mid < log_abs:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12 * max(1.0, hi):
            break
    return float(0.5 * (lo + hi))


def richardson_extrapolate(f1: float, f2: float, r21: float, p_used: float) -> float:
    """Return the Richardson-extrapolated value (information only).

    Parameters
    ----------
    f1 : float
        Fine-level coefficient value [-].
    f2 : float
        Medium-level coefficient value [-].
    r21 : float
        Refinement ratio of fine to medium (N1 / N2) [-].
    p_used : float
        Order used in the extrapolation [-].

    Returns
    -------
    float
        ``(r21^p_used * f1 - f2) / (r21^p_used - 1)``.
    """
    denom = float(r21) ** float(p_used) - 1.0
    return (float(r21) ** float(p_used) * float(f1) - float(f2)) / denom


def coefficient_error_bar(
    name: str,
    values: list[float],
    levels: list[int],
) -> ErrorBar:
    """Build the layer-1 error bar of one coefficient from three levels.

    Classify the convergence with ``R = eps21 / eps32`` where
    ``eps21 = f2 - f1`` and ``eps32 = f3 - f2`` (index 1 is the fine
    mesh), and, for monotonic values, with the observed order of the
    actual refinement ratios ``r21`` and ``r32`` (Celik et al. 2008, see
    :func:`observed_order`). The limit ``R_lim = ln(r21) / ln(r32)``
    (:func:`monotonic_ratio_limit`) is the value of R at an order that
    goes to zero; it is 1 for a constant ratio:

    * ``"roundoff"``: the changes are at round-off level. The half-width
      is ``3 * max(|eps21|, |eps32|)``.
    * ``"monotonic"`` (``0 < R < R_lim``, and the order is found): with
      ``0.5 <= p <= 2`` the half-width is ``1.25 * |eps21| / (r21^p - 1)``.
      Below 0.5 use 0.5 and a safety factor of 3. The numerical layer
      sets ``order_clamped_low``. A note gives the raw spread (maximum
      minus minimum) of the three coefficients. Above the formal order
      of 2 use ``3 * max(|eps21|, |eps32|)``.
    * ``"oscillatory"`` (``R < 0``): three levels give no interval.
    * ``"divergent"`` (``R >= R_lim``, or ``eps32 = 0`` with
      ``eps21 != 0``): the equation of Celik et al. has no positive order,
      so these three levels give no interval.
      With unequal ratios a sequence with ``1 <= R < R_lim`` (possible
      when ``r21 > r32``) converges at an order below 1 and is monotonic.
    * ``"not_converged_order"``: monotonic values (``0 <= R < R_lim``)
      whose order is not found. The half-width is ``3.0 * |eps21|`` (a
      simple conservative project rule). At ``R = 0`` (``eps21 = 0``)
      this rule gives zero, so the half-width is
      ``3.0 * max(|eps21|, |eps32|)`` there.

    A bar with an interval is centred on the fine-level value f1 (not on
    the extrapolated value). A value that is not finite gives the state
    ``"divergent"`` without an interval and only the note that a
    mesh-level value is not finite.

    Parameters
    ----------
    name : str
        Coefficient name.
    values : list[float]
        Coefficient values [f1, f2, f3], index 1 is the fine mesh.
    levels : list[int]
        Spanwise panel counts [N1, N2, N3], index 1 is the fine mesh.

    Returns
    -------
    ErrorBar
        Bar with status ``"numerical_only"`` and coverage None.

    Raises
    ------
    ValueError
        If there are not three values and three counts, or if the counts
        are not strictly decreasing (``N1 > N2 > N3 >= 1``, fine level first).
    """
    return _coefficient_error_bar(name, values, levels, [])


def _coefficient_error_bar(
    name: str, values: list[float], levels: list[int], precisions: list[str],
) -> ErrorBar:
    """Build a bar from three levels, with the precision of each solve when available."""
    if len(values) != 3 or len(levels) != 3:
        raise ValueError("A numerical error bar needs three values and three panel counts.")
    f1, f2, f3 = (float(values[0]), float(values[1]), float(values[2]))
    n1, n2, n3 = (int(levels[0]), int(levels[1]), int(levels[2]))
    if not (n1 > n2 > n3 >= 1):
        raise ValueError(
            f"levels={[n1, n2, n3]} must be strictly decreasing positive panel "
            "counts [N1, N2, N3], with the fine level first."
        )
    r21, r32 = refinement_ratios([n1, n2, n3])
    notes: list[str] = []
    if "float32" in precisions:
        notes.append(_precision_note(precisions, "fine to coarse"))

    if not (math.isfinite(f1) and math.isfinite(f2) and math.isfinite(f3)):
        layer = LayerContribution(
            half_width=None,
            state="divergent",
            method="No numerical estimate, no interval",
            levels=[n1, n2, n3],
            values=[f1, f2, f3],
        )
        notes.append(NON_FINITE_NOTE)
        return ErrorBar(
            name=name,
            value=f1,
            status="numerical_only",
            layers={"numerical": layer},
            notes=notes,
        )

    eps21 = f2 - f1
    eps32 = f3 - f2
    scale = max(1.0, abs(f1), abs(f2), abs(f3))
    spread = max(abs(eps21), abs(eps32))

    floor = FLOAT32_FLOOR * scale if "float32" in precisions else 0.0
    if spread <= max(1e-12 * scale, floor):
        half = max(3.0 * spread, floor)
        layer = LayerContribution(
            half_width=half,
            state="roundoff",
            method="Three times the largest adjacent difference at round-off",
            levels=[n1, n2, n3],
            values=[f1, f2, f3],
        )
        return ErrorBar(
            name=name,
            value=f1,
            interval_low=f1 - half,
            interval_high=f1 + half,
            status="numerical_only",
            layers={"numerical": layer},
            notes=notes,
        )

    # Here the values are not at round-off, so eps21 and eps32 are not both
    # zero. With eps32 = 0 the coarse step has no change but the fine step
    # has one: the change grows with refinement whatever its sign, so R is
    # set to +inf (divergent).
    big_r = math.inf if eps32 == 0.0 else eps21 / eps32

    oscillatory = big_r < 0.0
    if oscillatory or big_r >= monotonic_ratio_limit(r21, r32):
        layer = LayerContribution(
            half_width=None,
            state="oscillatory" if oscillatory else "divergent",
            method="No numerical estimate, no interval",
            levels=[n1, n2, n3],
            values=[f1, f2, f3],
        )
        notes.append("no numerical interval because the three values oscillate" if oscillatory else DIVERGENT_NOTE)
        return ErrorBar(
            name=name,
            value=f1,
            status="numerical_only",
            layers={"numerical": layer},
            notes=notes,
        )

    order = observed_order(f1, f2, f3, r21, r32)
    if order is None or not math.isfinite(order):
        if eps21 == 0.0:
            # R = 0: the fine and medium values are equal but the coarse
            # value is not. 3 * |eps21| would give a zero half-width, so
            # use 3 * max(|eps21|, |eps32|) (project decision).
            half = 3.0 * max(abs(eps21), abs(eps32))
        else:
            half = 3.0 * abs(eps21)
        half = max(half, floor)
        layer = LayerContribution(
            half_width=half,
            state="not_converged_order",
            method="Three times the fine difference, or the coarse difference if the fine one is zero",
            levels=[n1, n2, n3],
            values=[f1, f2, f3],
        )
        notes.append(NOT_CONVERGED_ORDER_NOTE)
        return ErrorBar(
            name=name,
            value=f1,
            interval_low=f1 - half,
            interval_high=f1 + half,
            status="numerical_only",
            layers={"numerical": layer},
            notes=notes,
        )

    p_used = min(max(order, ORDER_LOWER), _EXTRAPOLATION_ORDER_MAX)
    f_ext = richardson_extrapolate(f1, f2, r21, p_used)
    order_clamped_low = order < ORDER_LOWER
    if _above_formal_order(order):
        safety = 3.0
        half = safety * spread
        method = "Three times the largest adjacent difference above the formal order"
        notes.append(HIGH_ORDER_NOTE)
    else:
        safety = 3.0 if order_clamped_low else 1.25
        half = max(safety * abs(eps21) / (r21**p_used - 1.0), floor)
        method = METHOD
        if order_clamped_low:
            raw_spread = max(f1, f2, f3) - min(f1, f2, f3)
            notes.append(
                f"the observed order {order:.6g} is below the lower limit {p_used:g} (formal order {ORDER_UPPER:g}). "
                f"The bar uses order {p_used:g} and safety factor {safety:g}. "
                f"The raw spread of the three levels (maximum minus minimum) is {raw_spread:.6g}"
            )
    layer = LayerContribution(
        half_width=half,
        state="monotonic",
        method=method,
        observed_order=order,
        order_clamped_low=order_clamped_low,
        safety_factor=safety,
        f_extrapolated=f_ext,
        levels=[n1, n2, n3],
        values=[f1, f2, f3],
    )
    return ErrorBar(
        name=name,
        value=f1,
        interval_low=f1 - half,
        interval_high=f1 + half,
        status="numerical_only",
        layers={"numerical": layer},
        notes=notes,
    )


def _surface_clip_note(
    base_settings: SolverSettings,
    results: list[SolverResult],
) -> str | None:
    """Note when a surface was not refined with the others, or None.

    With proportional panels, ``min_panels`` can hold a small surface at
    the same panel count on two mesh levels. The check reads the strip
    count of each surface from the lattice of each level. Levels without
    a lattice (Fourier solver) give no note.

    Parameters
    ----------
    base_settings : SolverSettings
        Settings of the fine level (they give ``min_panels``).
    results : list[SolverResult]
        Solver results of the fine, medium and coarse levels.

    Returns
    -------
    str or None
        The note for the first surface that was not refined, or None.
    """
    lattices = [res.details.get("lattice") for res in results]
    if any(lat is None for lat in lattices):
        return None
    n_surf = len(lattices[0].surfaces)
    if any(len(lat.surfaces) != n_surf for lat in lattices):
        return None
    for index in range(n_surf):
        # ``strips`` is a slice of the strip arrays of the lattice.
        counts = [
            lat.surfaces[index].strips.stop - lat.surfaces[index].strips.start
            for lat in lattices
        ]
        if not (counts[0] > counts[1] > counts[2]):
            label = lattices[0].surfaces[index].name
            floor = int(base_settings.min_panels)
            return (
                f"proportional panels with min_panels={floor}: the {label!r} "
                f"surface has the same panel count at two mesh levels, "
                "so it was not refined with the others"
            )
    return None


def _surface_ratio_note(level_aircraft: list[Aircraft], levels: list[int]) -> str | None:
    """Note when a surface with its own ``n_panels`` has other refinement ratios, or None.

    The GCI of a total coefficient uses one pair of refinement ratios. A
    surface with its own ``n_panels`` is scaled
    and rounded at each level, so its own ratios can differ.

    Parameters
    ----------
    level_aircraft : list[Aircraft]
        Aircraft of the fine, medium and coarse levels.
    levels : list[int]
        Spanwise counts used for the GCI [N1, N2, N3].

    Returns
    -------
    str or None
        One note that names each surface with its own ``n_panels``, its
        panel counts and its ratios, or None when no surface has one.
    """
    r21, r32 = refinement_ratios(levels)
    parts = []
    for index, surf in enumerate(level_aircraft[0].surfaces):
        if surf.n_panels is None:
            continue
        counts = [int(ac.surfaces[index].n_panels) for ac in level_aircraft]
        s21 = counts[0] / counts[1]
        s32 = counts[1] / counts[2]
        parts.append(f"{surf.name!r} {counts} (ratios {s21:.4f}, {s32:.4f})")
    if not parts:
        return None
    source = "global panel counts"
    if len(parts) == len(level_aircraft[0].surfaces):
        source = "main surface panel counts"
    return (
        f"the refinement ratios r21={r21:.4f} and r32={r32:.4f} come from the "
        f"{source} {list(levels)}. Surfaces with their own n_panels "
        f"have the panel counts {'; '.join(parts)}"
    )


def _case_metadata(
    aircraft: Aircraft,
    condition: FlightCondition,
    settings: SolverSettings,
    result: SolverResult,
) -> dict[str, Any]:
    """Snapshot the condition, geometry and fine mesh with the cache fingerprints.

    Use the existing exact surface and mesh keys. Include the resolved
    reference area [m^2], span [m], chord [m] and moment reference [m].
    Resolve the chord count from the production lattice, so an automatic
    count and its explicit value describe the same mesh.
    """
    from ventorum.geometry.lattice_cache import _fingerprint, lattice_key, surfaces_fingerprint

    ac = aircraft.clone()
    ac.compute_reference_values()
    fingerprint = surfaces_fingerprint(ac)
    lattice = result.details.get("lattice")
    collocation = lattice.collocation if lattice is not None else result.solver_type
    n_chord = lattice.n_chord if lattice is not None else 1
    # Keep the complete surface key with the mesh. Exclude only the build helpers.
    mesh = lattice_key(ac, settings, collocation, n_chord, settings.chord_spacing,
                       fingerprint=fingerprint)[1:]
    # The layers can have different discretisations of the same physical surfaces.
    for surface in ac.surfaces:
        surface.n_panels = None
        surface.spacing = None
    return {
        "flight condition": _fingerprint(condition),
        "geometry": (surfaces_fingerprint(ac), _fingerprint(
            (ac.S_ref, ac.b_ref, ac.c_ref, ac.moment_reference()))),
        "fine mesh": mesh,
    }


def numerical_error_bars(
    geometry: Aircraft | LiftingSurface,
    condition: FlightCondition | None = None,
    settings: SolverSettings | None = None,
    *,
    axes: str = "body",
    solver: str | None = None,
    use_symmetry: bool | None = None,
) -> ErrorBarResult:
    """Compute layer-1 numerical error bars from three spanwise meshes.

    Solve the case on three spanwise mesh levels and build one GCI error
    bar (see :func:`coefficient_error_bar`) for each of the six force
    and moment coefficients (CL, CD, CY, Cl, Cm, Cn).

    The user mesh is the FINE level: ``N1 = settings.n_panels`` (with
    ``settings=None`` this is the ``SolverSettings`` default, 80). The
    coarser levels are ``N2 = round(N1 / sqrt(2))`` and
    ``N3 = round(N2 / sqrt(2))``. Only the spanwise panel count changes;
    the chordwise count, the spacing rule and every other setting stay
    as the user gave them. An automatic chordwise count is resolved one
    time on the fine level and then used for all three levels, because
    in ground effect it can depend on the mesh. A surface with its own
    ``n_panels`` must have at least 16 panels per semi-span. The bar
    uses the rounded counts of the main surface for the ratios when
    all surfaces have their own counts. A note lists the overrides.
    The bar covers only the spanwise discretisation error, also for
    the 3D panel solver. A float32 solve sets a floor on the round-off
    limit and the half-width. The notes give the precision by level.

    Parameters
    ----------
    geometry : Aircraft or LiftingSurface
        Case geometry. A single surface is wrapped into an aircraft.
    condition : FlightCondition or None
        Flight condition, the same for the three levels. When None, the
        default condition is used (alpha 5 deg, V_inf 50 m/s, free air).
    settings : SolverSettings or None
        Solver settings. When None, the defaults are used (the VLM with
        80 spanwise panels per semi-span).
    axes : str
        Moment axis system of the Cl, Cm and Cn bars: ``"body"``,
        ``"stability"`` or ``"wind"``. ``"all"`` is refused.
    solver : str or None
        Solver name (``"auto"``, ``"vlm"``, ``"linear"``, ``"nonlinear"``,
        ``"fourier"`` or ``"panel3d"``). None uses the solver of *settings*.
    use_symmetry : bool or None
        Use the y = 0 symmetry plane when the geometry and flow allow
        it. When None, the value of *settings* is used.

    Returns
    -------
    ErrorBarResult
        Bars with status ``"numerical_only"`` and coverage None, the
        three solver results (fine, medium, coarse) and the notes.

    Raises
    ------
    ValueError
        If *axes* is not a known axis system, or if the fine-level panel
        count is below 16 (the coarse level would be too coarse), or if
        a mesh-level production solve does not converge.
    """
    from ventorum import analyze
    from ventorum.geometry.mesh_convergence import _level_aircraft, _refinement_counts
    from ventorum.solvers.factory import resolve_solver_type
    from ventorum.utils.deprecation import canonical_settings
    from ventorum.utils.validation import (
        _check_boolean,
        _check_type,
        validate_aircraft,
        validate_flight_condition,
        validate_solver_settings,
    )

    if axes not in ("body", "stability", "wind"):
        raise ValueError(
            f"'axes' must be one of ['body', 'stability', 'wind'], got {axes!r}."
        )
    aircraft = (
        Aircraft(name="SingleWing", surfaces=[geometry])
        if isinstance(geometry, LiftingSurface)
        else geometry
    )
    if condition is not None:
        _check_type("condition", condition, FlightCondition)
    if settings is not None:
        _check_type("settings", settings, SolverSettings)
    cond = condition.clone() if condition is not None else FlightCondition()
    base = settings.clone() if settings is not None else SolverSettings()
    if solver is not None:
        base.solver_type = solver
    if use_symmetry is not None:
        _check_boolean("use_symmetry", use_symmetry)
        base.use_symmetry = bool(use_symmetry)

    validate_flight_condition(cond)
    base = canonical_settings(base)
    validate_solver_settings(base)
    canonical = resolve_solver_type(base.solver_type)
    validate_aircraft(aircraft)
    for surface in aircraft.surfaces:
        if surface.n_panels is not None and surface.n_panels < MIN_FINE_PANELS:
            raise ValueError(
                f"Surface {surface.name!r} has n_panels={surface.n_panels}. "
                f"Use at least {MIN_FINE_PANELS} spanwise panels for a three-level error bar."
            )
    n1 = base.n_panels
    if n1 < MIN_FINE_PANELS and all(s.n_panels is not None for s in aircraft.surfaces):
        # No surface uses the nominal count. Scale from the main surface instead.
        n1 = aircraft.surfaces[aircraft.main_surface_index()].n_panels
    nominal = mesh_levels(n1)
    levels = _refinement_counts(aircraft, nominal, n1)

    frozen_chord: int | None = None
    if canonical == "vlm" and base.n_chord is None:
        from ventorum.solvers.horseshoe import VortexLatticeSolver

        fine_aircraft = _level_aircraft(aircraft, nominal[0], n1)
        probe = base.clone()
        probe.n_panels = nominal[0]
        frozen_chord = int(
            VortexLatticeSolver().resolve_n_chord(
                fine_aircraft, probe, cond, None, fine_aircraft.moment_reference()
            )
        )

    level_results: list[SolverResult] = []
    all_level_aircraft: list[Aircraft] = []
    for n_level in nominal:
        level_aircraft = _level_aircraft(aircraft, n_level, n1)
        all_level_aircraft.append(level_aircraft)
        level_settings = base.clone()
        level_settings.n_panels = n_level
        if frozen_chord is not None:
            level_settings.n_chord = frozen_chord
        result = analyze(level_aircraft, condition=cond, settings=level_settings)
        if not result.converged:
            raise ValueError(
                f"Cannot compute numerical error bars: the solve at n_panels={n_level} "
                "did not converge. Every mesh-level solve must converge."
            )
        level_results.append(result)

    fine = level_results[0]
    notes = [LAYER_NOTE]
    use_total = fine.totals.CDp is not None
    drag_ok = True
    if use_total:
        drag_basis = "CD_total (induced + profile)"
        # Use the same basis at the three levels. Do not mix CD_total and
        # CDi: when a level has no CD_total, give no CD bar.
        drag_ok = all(res.totals.CD_total is not None for res in level_results)
        if not drag_ok:
            notes.append(DRAG_BASIS_NOTE)
    else:
        drag_basis = "CDi only: the airfoils have no profile drag"

    series: dict[str, list[float]] = {name: [] for name in COEFFICIENT_NAMES}
    for res in level_results:
        moments = res.moments(axes)
        series["CL"].append(float(res.totals.CL))
        if drag_ok:
            drag = res.totals.CD_total if use_total else res.totals.CDi
            series["CD"].append(float(drag))
        series["CY"].append(float(res.totals.CY))
        series["Cl"].append(float(moments["Cl"]))
        series["Cm"].append(float(moments["Cm"]))
        series["Cn"].append(float(moments["Cn"]))

    precisions = [_level_precision(res) for res in level_results]
    if "float32" in precisions:
        notes.append(_precision_note(precisions, "fine to coarse"))
    bars = {
        name: _coefficient_error_bar(name, series[name], levels, precisions)
        for name in COEFFICIENT_NAMES
        if name != "CD" or drag_ok
    }
    clip = _surface_clip_note(base, level_results) if base.proportional_panels else None
    if clip is not None:
        notes.append(clip)
    ratio_note = _surface_ratio_note(all_level_aircraft, levels)
    if ratio_note is not None:
        notes.append(ratio_note)
    from ventorum.gpu.memory import combined_memory_notes

    notes.extend(combined_memory_notes(res.details.get("notes", ()) for res in level_results))
    return ErrorBarResult(
        bars=bars,
        axes=axes,
        drag_basis=drag_basis,
        solver=fine.solver_type,
        levels=levels,
        results=level_results,
        notes=notes,
        _case=_case_metadata(all_level_aircraft[0], cond, base, fine),
    )


def combine_error_bars(
    numerical: ErrorBarResult,
    inputs: ErrorBarResult,
) -> ErrorBarResult:
    """Combine a layer-1 result and a layer-2 result into one result.

    The two results must come from the same case (same flight condition,
    geometry, moment axes and coefficient set). The layers may use
    different meshes: the input layer is often computed on a coarser mesh
    than the fine level of the numerical layer. Each combined
    bar carries both layer contributions. The half-width is the root sum of squares of the
    independent contributions ``sqrt(h_num^2 + h_input^2)``. The
    interval is centred on the fine-level value of layer 1. A bar whose
    layer 1 has no interval keeps no interval, and a note says why. When
    one result has no CD bar (layer 1 gives none when the drag basis is
    not the same at the three levels), the other bars are combined and a
    note names the missing CD bar.

    Parameters
    ----------
    numerical : ErrorBarResult
        Layer-1 result of :func:`numerical_error_bars`.
    inputs : ErrorBarResult
        Layer-2 result of ``ventorum.core.input_uncertainty.input_error_bars``.

    Returns
    -------
    ErrorBarResult
        Bars with status ``"numerical_and_input"`` and coverage None.

    Raises
    ------
    ValueError
        If the axes, solvers, flight conditions or geometries
        differ, if case metadata is absent, or if the coefficient sets
        differ by more than the CD bar.
    """
    from ventorum.utils.validation import _check_type

    _check_type("numerical", numerical, ErrorBarResult)
    _check_type("inputs", inputs, ErrorBarResult)
    if numerical.axes != inputs.axes:
        raise ValueError(
            f"Cannot combine error bars with different axes: "
            f"{numerical.axes!r} and {inputs.axes!r}."
        )
    if numerical.solver and inputs.solver and numerical.solver != inputs.solver:
        raise ValueError(
            f"Cannot combine error bars of different solvers: {numerical.solver!r} (layer 1) and "
            f"{inputs.solver!r} (layer 2). The two results must come from the same case."
        )
    # Layer 1 gives no CD bar when the drag basis changes between the mesh
    # levels. Only a missing CD bar is accepted; it gets a note.
    missing = set(numerical.bars) ^ set(inputs.bars)
    if missing - {"CD"}:
        raise ValueError(
            f"Cannot combine error bars with different coefficients: "
            f"{sorted(numerical.bars)} and {sorted(inputs.bars)}."
        )
    for part in ("flight condition", "geometry"):
        if part not in numerical._case or part not in inputs._case:
            raise ValueError(
                f"Cannot combine error bars without {part} metadata. "
                "Compute both layers for the same case."
            )
        if numerical._case[part] != inputs._case[part]:
            raise ValueError(
                f"Cannot combine error bars: the {part} differs between the layers. "
                "The two results must come from the same case."
            )
    bars: dict[str, ErrorBar] = {}
    for name in COEFFICIENT_NAMES:
        if name not in numerical.bars or name not in inputs.bars:
            continue
        num_bar = numerical.bars[name]
        in_bar = inputs.bars[name]
        num_layer = num_bar.layers.get("numerical")
        in_layer = in_bar.layers.get("input")
        if num_layer is None or in_layer is None:
            raise ValueError(
                f"Cannot combine the {name!r} bar: it lacks a "
                "'numerical' or an 'input' layer."
            )
        h_num = num_layer.half_width
        h_in = in_layer.half_width
        notes = list(num_bar.notes) + list(in_bar.notes)
        if h_num is None or h_in is None:
            notes.append(NO_COMBINED_INTERVAL_NOTE)
            bars[name] = ErrorBar(
                name=name,
                value=float(num_bar.value),
                interval_low=None,
                interval_high=None,
                status="numerical_and_input",
                coverage=None,
                layers={"numerical": num_layer, "input": in_layer},
                notes=notes,
                input_shares=dict(in_bar.input_shares),
                gradient_methods=dict(in_bar.gradient_methods),
            )
        else:
            h_in = float(h_in)
            half = math.sqrt(h_num * h_num + h_in * h_in)
            value = float(num_bar.value)
            bars[name] = ErrorBar(
                name=name,
                value=value,
                interval_low=value - half,
                interval_high=value + half,
                status="numerical_and_input",
                coverage=None,
                layers={"numerical": num_layer, "input": in_layer},
                notes=notes,
                input_shares=dict(in_bar.input_shares),
                gradient_methods=dict(in_bar.gradient_methods),
            )
    notes = list(numerical.notes) + list(inputs.notes) + [COMBINED_NOTE]
    if "CD" in missing:
        lacking = "layer-1" if "CD" not in numerical.bars else "layer-2"
        notes.append(
            f"no combined 'CD' bar: the {lacking} result has no 'CD' bar, "
            "so only the other bars are combined"
        )
    return ErrorBarResult(
        bars=bars,
        axes=numerical.axes,
        drag_basis=numerical.drag_basis,
        solver=numerical.solver,
        levels=list(numerical.levels),
        results=list(numerical.results),
        notes=notes,
        _case=dict(numerical._case),
    )
