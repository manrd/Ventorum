# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""
Airfoil polar interpolation and management utilities.

Provides helpers for loading polar data from XFOIL-format files and CSV,
and for blending polars between spanwise stations.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ventorum.core.datatypes import TRUST_RATING_ORDER, TabulatedAirfoil
from ventorum.utils.validation import _finite_value, _validate_polar_data


# ═══════════════════════════════════════════════════════════════════════════════
# File I/O
# ═══════════════════════════════════════════════════════════════════════════════

_RE_PATTERN = re.compile(r"\bRe\s*=\s*([0-9]*\.?[0-9]+)\s*(?:[eE]\s*([+-]?\s*\d+))?")

def load_xfoil_polar(filepath: str | Path) -> TabulatedAirfoil:
    """Load a polar from an XFOIL-format file.

    XFOIL polar files have a multi-line header (lines starting with ``-``
    or containing text) followed by columnar data with columns:
    ``alpha  CL  CD  CDp  CM  Top_Xtr  Bot_Xtr``.

    Parameters
    ----------
    filepath : str or Path
        Path to the XFOIL polar file.

    Returns
    -------
    TabulatedAirfoil
    """
    filepath = Path(filepath)
    alphas, cls, cds, cms = [], [], [], []
    re_val = None
    name = filepath.stem

    with open(filepath) as f:
        in_data = False
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue

            # Reynolds number from the header, e.g. "Re =     1.000 e 6" or "Re = 3e5".
            if re_val is None:
                m = _RE_PATTERN.search(line)
                if m:
                    mant = float(m.group(1))
                    exp = int(m.group(2)) if m.group(2) is not None else 0
                    re_val = mant * 10.0 ** exp

            # Header-data boundary: a line of dashes
            if stripped.startswith("---"):
                in_data = True
                continue

            if in_data:
                cols = stripped.split()
                if len(cols) >= 5:
                    try:
                        row = [float(cols[i]) for i in (0, 1, 2, 4)]
                    except ValueError as exc:
                        raise ValueError(f"{filepath.name}: polar data row has invalid alpha [deg], Cl [-], Cd [-] or Cm [-].") from exc
                    alphas.append(row[0])
                    cls.append(row[1])
                    cds.append(row[2])
                    cms.append(row[3])

    # XFOIL writes the points in the order it ran them (for example two
    # sweeps from alpha = 0), so sort them. TabulatedAirfoil merges repeated alphas.
    order = np.argsort(np.array(alphas, dtype=float), kind="stable")
    _validate_polar_data(TabulatedAirfoil(alpha=np.radians(alphas), Cl_data=cls, Cd_data=cds, Cm_data=cms),
                         f"{filepath.name}: polar data")
    return TabulatedAirfoil(
        name=name,
        alpha=np.radians(np.array(alphas, dtype=float)[order]),
        Cl_data=np.array(cls, dtype=float)[order],
        Cd_data=np.array(cds, dtype=float)[order],
        Cm_data=np.array(cms, dtype=float)[order],
        Re=re_val,
    )


def load_csv_polar(
    filepath: str | Path,
    alpha_col: str = "alpha",
    cl_col: str = "Cl",
    cd_col: str = "Cd",
    cm_col: str | None = "Cm",
    alpha_in_degrees: bool = True,
    delimiter: str = ",",
) -> TabulatedAirfoil:
    """Load a polar from a CSV file.

    Parameters
    ----------
    filepath : str or Path
    alpha_col, cl_col, cd_col, cm_col : str
        Column header names.
    alpha_in_degrees : bool
        If *True*, the alpha column is converted from degrees to radians.
    delimiter : str
        CSV delimiter character.

    Returns
    -------
    TabulatedAirfoil
    """
    filepath = Path(filepath)
    data: dict[str, list[float]] = {}

    with open(filepath) as f:
        header = [h.strip() for h in f.readline().strip().split(delimiter)]
        for h in header:
            data[h] = []
        for line_no, line in enumerate(f, start=2):
            if not line.strip():
                continue
            cols = line.strip().split(delimiter)
            if len(cols) != len(header):
                raise ValueError(f"{filepath}: line {line_no} has {len(cols)} values, the header has {len(header)}.")
            for h, v in zip(header, cols):
                try:
                    data[h].append(float(v.strip()))
                except ValueError as exc:
                    raise ValueError(f"{filepath}: line {line_no}, column {h!r}: {v.strip()!r} is not a number.") from exc

    for col in (alpha_col, cl_col, cd_col):
        if col not in data:
            raise ValueError(f"{filepath}: column {col!r} not found (columns: {', '.join(header)}).")

    alphas = np.array(data[alpha_col])
    if alpha_in_degrees:
        alphas = np.radians(alphas)

    cm_arr = None
    if cm_col:
        if cm_col in data:
            cm_arr = np.array(data[cm_col])
        else:
            warnings.warn(f"{filepath}: no {cm_col!r} column; the section pitching moment is taken as zero.",
                          RuntimeWarning, stacklevel=2)

    _validate_polar_data(TabulatedAirfoil(alpha=alphas, Cl_data=data[cl_col], Cd_data=data[cd_col], Cm_data=cm_arr),
                         f"{filepath.name}: polar data")
    order = np.argsort(alphas)
    return TabulatedAirfoil(
        name=filepath.stem,
        alpha=alphas[order],
        Cl_data=np.array(data[cl_col])[order],
        Cd_data=np.array(data[cd_col])[order],
        Cm_data=None if cm_arr is None else cm_arr[order],
    )


@dataclass(slots=True, kw_only=True)
class CompletedPolar(TabulatedAirfoil):
    """Fixed section table with the origin of each point.

    Attributes
    ----------
    completion_model : numpy.ndarray
        One label per angle. An empty label identifies an input point.
    completion_source : str
        Input polar, model references and settings for the added points.
    """

    completion_model: np.ndarray
    completion_source: str
    _same_interpolation = True

    @property
    def completed(self) -> np.ndarray:
        """Return one flag per angle in table order; True for a model value outside the input data."""
        return self.completion_model != ""

    def clone(self) -> CompletedPolar:
        """Copy both the coefficients and the point labels."""
        fields = ("alpha", "Cl_data", "Cd_data", "Cm_data", "Cl_circulation_data", "gap_mask", "completion_model",
                  "two_solution_rating")
        copy = replace(self, **{key: np.copy(getattr(self, key)) for key in fields if getattr(self, key) is not None})
        copy._cached_points = self._cached_points
        return copy

    def _linear_points(self) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Keep model points out of the linear fit of a sparse polar."""
        use = ~self.completed
        if self._cached_points is None and use.sum() >= 2:
            circulation = self.Cl_circulation_data
            original = TabulatedAirfoil(alpha=self.alpha[use], Cl_data=self.Cl_data[use], Cd_data=self.Cd_data[use],
                                        Cl_circulation_data=None if circulation is None else circulation[use])
            self._cached_points = original._linear_points()
        # A blend can have fewer than two common input points.
        return super(CompletedPolar, self)._linear_points()


def _post_stall_side(polar, index, width, cd_max):
    """Sample one side from the end angle out to normal incidence [rad]."""
    alpha, cl, cd, cm = polar.tables()
    start = abs(alpha[index])
    sign = np.sign(alpha[index])
    join = start + width
    if join >= np.pi / 2:
        raise ValueError("The blend must end before 90 deg on each side.")
    if start + width / 2 <= start or start + width / 2 >= join:
        raise ValueError("blend_deg [deg] is too small to resolve the transition.")
    # Include the join and normal incidence. Keep at least one point in
    # the blend. Use the half-degree spacing of the V1 source grid.
    n = max(2, int(np.ceil(np.degrees(width) * 2 - 1e-12)))
    m = max(1, int(np.ceil(np.degrees(np.pi / 2 - join) * 2 - 1e-12)))
    angle = np.r_[np.linspace(start, join, n + 1)[1:], np.linspace(join, np.pi / 2, m + 1)[1:]]
    s, c = np.sin(angle), np.cos(angle)
    c[-1] = 0.0
    s0, c0 = np.sin(start), np.cos(start)

    # Invert the static Kirchhoff normal-force law at the last point.
    # Use the section lift fit for the small-angle normal-force slope.
    normal = cl[index] * c0 + sign * cd[index] * s0
    attached = polar.a0 * (alpha[index] - polar.alpha_L0)
    if attached * sign <= 0.0:
        raise ValueError("The input must bracket the fitted zero-lift angle and have a positive lift slope.")
    root = 2 * np.sqrt(np.clip(normal / attached, 0.25, 1.0)) - 1
    t = np.clip((angle - start) / width, 0., 1.)
    h = (1 - t)**2 * (1 + 2*t)
    # Normalise the excess over K(0). Cancel the common factor sqrt(f0)
    # to keep the limit when the input end is already fully separated.
    weight = h * (2 + root * h) / (2 + root)

    def blend(value, deep):
        return weight * value + (1 - weight) * deep

    def deep_lift(value):
        a = (value - sign * cd_max * s0 * c0) * s0 / c0**2
        return sign * cd_max * s * c + a * c**2 / s

    b = (cd[index] - cd_max * s0**2) / c0
    drag = cd_max * s**2 + b * c
    force = deep_lift(cl[index])
    moment = circulation = None
    if cm is not None:
        # Rayleigh's centre of pressure as a fraction of the chord.
        cp = 0.5 - 0.75 * c / (4 + np.pi * s)
        moment = blend(cm[index], (0.25 - cp) * (force * c + sign * drag * s))
    if polar.has_circulation_lift:
        value = polar._prepared_circulation[index]
        circulation = blend(value, deep_lift(value))
    model = np.where(angle < join, "Kirchhoff + Viterna-Corrigan", "Viterna-Corrigan")
    return sign * angle, blend(cl[index], force), blend(cd[index], drag), moment, circulation, model


def complete_post_stall(
    polar: TabulatedAirfoil, *, aspect_ratio: float, blend_deg: float, cd_max: float | None = None,
) -> CompletedPolar:
    """Complete a section polar on both sides to 90 deg from the chord.

    This is an explicit opt-in. Use a fixed polar or a converged slice
    from a source or PolarTable. Each end supplies its own matching point.
    The existing PCHIP lookup is C1 inside the enlarged table. It can
    change the interpolant in the last input interval on each side.

    Parameters
    ----------
    polar : TabulatedAirfoil
        Section data with angles [rad] on both sides of zero. End the
        table near stall. The fitted lift law must cross zero inside it.
    aspect_ratio : float
        Positive aspect ratio [-]. The drag at 90 deg is
        ``1.11 + 0.018 * min(aspect_ratio, 50)``.
    blend_deg : float
        Width [deg] of each transition. Both must end before 90 deg.
    cd_max : float or None
        Optional positive drag coefficient [-] at 90 deg in place of
        the aspect-ratio rule.

    Returns
    -------
    CompletedPolar
        A new fixed table. It retains the input knots and gaps. Without
        input moments, the moment data stay absent. The optional
        circulation lift uses its own matching lift at each end.

    References
    ----------
    L. A. Viterna and R. D. Corrigan, NASA CP-2230, 1982 (lift and drag).
    B. Thwaites, Incompressible Aerodynamics, 1960, and J. G. Leishman
    and T. S. Beddoes, 1989 (static Kirchhoff separation relation).
    Lord Rayleigh, On the resistance of fluids, 1876 (pressure centre).
    The normalised blend is a Ventorum interpolation.
    """
    ar = _finite_value("aspect_ratio [-]", aspect_ratio)
    blend_deg = _finite_value("blend_deg [deg]", blend_deg)
    width = np.radians(blend_deg)
    maximum = 1.11 + 0.018 * min(ar, 50.) if cd_max is None else _finite_value("cd_max [-]", cd_max)
    if ar <= 0 or width <= 0 or maximum <= 0:
        raise ValueError("aspect_ratio [-], blend_deg [deg] and cd_max [-] must be positive.")
    if isinstance(polar, CompletedPolar):
        raise ValueError("This polar already has a post-stall completion.")
    _validate_polar_data(polar, "Post-stall completion", min_points=2)
    alpha, cl, cd, cm = polar.tables()
    if not alpha[0] < 0 < alpha[-1]:
        raise ValueError("The polar needs a negative and a positive end angle [rad].")
    if polar.gap_mask is not None and np.shape(polar.gap_mask) != (len(alpha) - 1,):
        raise ValueError("The gap mask must have one entry per sorted interval.")
    left = _post_stall_side(polar, 0, width, maximum)
    right = _post_stall_side(polar, -1, width, maximum)

    def extend(i, values):
        return None if values is None else np.concatenate((left[i][::-1], values, right[i]))

    gaps = None if polar.gap_mask is None else np.pad(polar.gap_mask, (len(left[0]), len(right[0])))
    ratings = polar._prepared_two_solution
    if ratings is not None:
        # The added model points carry no two-solution flag.
        ratings = np.concatenate((np.full(len(left[0]), None, dtype=object), ratings,
                                  np.full(len(right[0]), None, dtype=object)))
    return CompletedPolar(
        name=polar.name, Re=polar.Re, alpha=extend(0, alpha), Cl_data=extend(1, cl),
        Cd_data=extend(2, cd), Cm_data=extend(3, cm), Cl_circulation_data=extend(4, polar._prepared_circulation),
        gap_mask=gaps, completion_model=extend(5, np.full(len(alpha), "")),
        two_solution_rating=ratings, h_over_c=polar.h_over_c,
        completion_source=(f"{polar.name}, Kirchhoff (Thwaites 1960, Leishman and Beddoes 1989), "
                           f"Viterna and Corrigan 1982, Rayleigh 1876, AR={ar:g}, "
                           f"Cd_max={maximum:g}, blend={blend_deg:g} deg"),
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Polar blending
# ═══════════════════════════════════════════════════════════════════════════════

def blend_tabulated(
    af1: TabulatedAirfoil,
    af2: TabulatedAirfoil,
    weight: float,
) -> TabulatedAirfoil:
    """Linearly blend two tabulated polars.

    Parameters
    ----------
    af1, af2 : TabulatedAirfoil
        The two polars to blend.
    weight : float
        Blending weight in [0, 1].  ``0`` → pure *af1*, ``1`` → pure *af2*.

    Returns
    -------
    TabulatedAirfoil
        Blended polar evaluated on the common alpha range. If the input polars
        have different alpha ranges, a RuntimeWarning is issued giving both
        ranges and the kept range in degrees. The blend has circulation lift
        data when either polar has it. A polar without these data supplies
        its section lift instead. Each interval of the blend lies
        inside one interval of each input polar. Its gap mask
        (:attr:`ventorum.core.datatypes.TabulatedAirfoil.gap_mask`) marks it
        when an input polar with a weight above 0 bridges a gap there. The
        mask is None when no interval is marked. Its two-solution rating
        (:attr:`ventorum.core.datatypes.TabulatedAirfoil.two_solution_rating`)
        at a grid point is the worst rating of the input polars that have a
        weight above 0 there (None when neither has one), so a polar with a
        zero weight does not mark the blend. At a grid point that is a knot
        of an input polar, that input gives the rating of the knot itself.
        At a grid point inside an interval of an input polar, that input
        gives the worst rating of its PCHIP stencil there
        (:meth:`ventorum.core.datatypes.TabulatedAirfoil.two_solution_rating_at`),
        because the blend value there uses those knots. A read of the blend
        thus widens a flag once, as a direct read of an input does.
    """
    _finite_value("weight [-]", weight)
    if not 0.0 <= weight <= 1.0:
        raise ValueError(f"weight={weight!r} [-] must be in [0, 1].")
    w = float(np.clip(weight, 0.0, 1.0))
    # A table may hold its angles as a list or an array [rad]; the bounds use an array.
    alpha1 = np.asarray(af1.alpha, dtype=float)
    alpha2 = np.asarray(af2.alpha, dtype=float)
    a1_min, a1_max = float(alpha1.min()), float(alpha1.max())
    a2_min, a2_max = float(alpha2.min()), float(alpha2.max())
    a_min = max(a1_min, a2_min)
    a_max = min(a1_max, a2_max)
    if a_max <= a_min:
        raise ValueError(f"Polars {af1.name!r} and {af2.name!r} have no common angle-of-attack range.")
    # Warn if the ranges differ.
    if not (np.isclose(a1_min, a2_min) and np.isclose(a1_max, a2_max)):
        warnings.warn(
            f"Blending polars with different alpha ranges: {af1.name!r} [{np.degrees(a1_min):.1f}, {np.degrees(a1_max):.1f}] deg, "
            f"{af2.name!r} [{np.degrees(a2_min):.1f}, {np.degrees(a2_max):.1f}] deg. "
            f"Kept range: [{np.degrees(a_min):.1f}, {np.degrees(a_max):.1f}] deg.",
            RuntimeWarning, stacklevel=2,
        )
    # Common grid: every tabulated point of both polars inside the range they
    # share (no resampling, so a peak at a tabulated point is kept).
    alpha_common = np.unique(np.concatenate([alpha1, alpha2]))
    alpha_common = alpha_common[(alpha_common >= a_min) & (alpha_common <= a_max)]

    def mix(f1, f2):
        return (1.0 - w) * f1(alpha_common) + w * f2(alpha_common)

    Cl = mix(af1.Cl, af2.Cl)
    Cd = mix(af1.Cd, af2.Cd)
    Cm = mix(af1.Cm, af2.Cm) if (af1.Cm_data is not None and af2.Cm_data is not None) else None
    if (af1.Cm_data is None) != (af2.Cm_data is None):
        warnings.warn("Only one of the blended polars has Cm data; the blend has no Cm.", RuntimeWarning, stacklevel=2)
    re_val = af1.Re if af1.Re == af2.Re else None
    cl_circ = None
    if af1.has_circulation_lift or af2.has_circulation_lift:
        cl_circ = mix(af1.Cl_circulation if af1.has_circulation_lift else af1.Cl,
                      af2.Cl_circulation if af2.has_circulation_lift else af2.Cl)

    # The grid holds every point of both polars, so the midpoint of a blend
    # interval is strictly inside the one interval of each polar that the
    # blend uses there. A polar with a zero weight does not change the blend.
    bridged = np.zeros(max(alpha_common.size - 1, 0), dtype=bool)
    if bridged.size:
        mid = 0.5 * (alpha_common[:-1] + alpha_common[1:])
        for af, wk in ((af1, 1.0 - w), (af2, w)):
            if wk > 0.0 and getattr(af, "has_gaps", False):
                bridged |= np.atleast_1d(af.in_gap(mid))

    # The same rule for the two-solution rating: a grid point keeps the worst
    # rating of the input polars that have a weight there. At a grid point that
    # is a knot of an input, the input value uses that knot only, so the input
    # gives the rating of that knot. At a grid point inside an interval of an
    # input, the PCHIP value uses the knots of the stencil there, so the input
    # gives the worst rating of that stencil. A read of the blend thus widens a
    # flag once, as a direct read of the input does.
    ratings = np.full(alpha_common.size, None, dtype=object)
    if alpha_common.size:
        for af, wk, knots in ((af1, 1.0 - w, alpha1), (af2, w, alpha2)):
            if wk <= 0.0 or af.two_solution_rating is None:
                continue
            at = np.atleast_1d(af.two_solution_rating_at(alpha_common))
            flagged = af.two_solution_angles()
            own = {} if flagged is None else dict(zip(flagged[0].tolist(), flagged[1].tolist()))
            on_knot = np.isin(alpha_common, knots)
            for i, value in enumerate(at):
                if on_knot[i]:
                    value = own.get(float(alpha_common[i]))
                if value is None:
                    continue
                if ratings[i] is None or (TRUST_RATING_ORDER.index(value)
                                         < TRUST_RATING_ORDER.index(ratings[i])):
                    ratings[i] = value
    rating = ratings if any(value is not None for value in ratings) else None

    # The height of the blend. The main part of the 2D ground effect is the
    # normal velocity of the image, about proportional to 1/h^2, so the blend
    # has the mean of 1/h^2. Free air is an infinite height.
    inverse_square = sum(wk / af.h_over_c**2 for af, wk in ((af1, 1.0 - w), (af2, w)) if af.h_over_c is not None)

    result = TabulatedAirfoil(
        name=f"blend({af1.name},{af2.name},w={w:.2f})",
        alpha=alpha_common,
        Cl_data=np.asarray(Cl, dtype=float),
        Cd_data=np.asarray(Cd, dtype=float),
        Cm_data=None if Cm is None else np.asarray(Cm, dtype=float),
        Re=re_val,
        Cl_circulation_data=cl_circ,
        gap_mask=bridged if bool(np.any(bridged)) else None,
        two_solution_rating=rating,
        h_over_c=1.0 / np.sqrt(inverse_square) if inverse_square > 0.0 else None,
    )
    inputs = [af for af, wk in ((af1, 1 - w), (af2, w)) if wk > 0 and isinstance(af, CompletedPolar)]
    if not inputs:
        return result
    # Every input knot in the common range is on the output grid. At
    # an intermediate angle both adjacent source points contribute.
    marked = np.zeros_like(alpha_common, dtype=bool)
    for af in inputs:
        lo = np.searchsorted(af.alpha, alpha_common, side="right") - 1
        hi = np.searchsorted(af.alpha, alpha_common)
        marked |= af.completed[lo] | af.completed[hi]
    return CompletedPolar(
        name=result.name, alpha=result.alpha, Cl_data=result.Cl_data, Cd_data=result.Cd_data,
        Cm_data=result.Cm_data, Re=result.Re, Cl_circulation_data=result.Cl_circulation_data,
        gap_mask=result.gap_mask, completion_model=np.where(marked, "post-stall blend", ""),
        completion_source=" + ".join(af.completion_source for af in inputs),
        two_solution_rating=(None if result.two_solution_rating is None
                             else np.array(result.two_solution_rating, dtype=object)),
        h_over_c=result.h_over_c,
    )

