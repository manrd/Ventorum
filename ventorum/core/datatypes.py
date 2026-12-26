# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Define all dataclasses of Ventorum.

The dataclasses hold the airfoil models, the geometry, the flight
conditions, the solver settings and the results.

Design philosophy
-----------------
Every piece of data that flows between modules is a dataclass with
``slots=True`` (mutable) so that solvers can populate result fields
incrementally. Some supporting dataclasses in other modules are frozen.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np

from ventorum.core.constants import RHO_SL
from ventorum.core.errors import InputError

if TYPE_CHECKING:
    from ventorum.bodies import SlenderBody


def _reject_boolean_numbers(value: Any, label: str) -> None:
    """Refuse booleans in numeric input before array conversion loses their type."""
    if isinstance(value, (bool, np.bool_)):
        raise InputError(f"{label}: expected numbers, not booleans.")
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "b":
            raise InputError(f"{label}: expected numbers, not booleans.")
        if value.dtype.kind == "O":
            for item in value.flat:
                _reject_boolean_numbers(item, label)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _reject_boolean_numbers(item, label)


# ═══════════════════════════════════════════════════════════════════════════════
# Airfoil section models
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(slots=True)
class LinearAirfoil:
    """Linear (thin-airfoil) aerodynamic model for a 2D section.

    Parameters
    ----------
    name : str
        Descriptive label (e.g. ``"NACA0012"``).
    a0 : float
        Lift-curve slope [1/rad].  Default is 2π (thin-airfoil theory).
    alpha_L0 : float
        Zero-lift angle of attack [rad].  Positive for cambered airfoils with
        negative zero-lift AoA convention (i.e. ``alpha_L0 < 0`` lifts at
        ``alpha = 0``).
    Cd0 : float
        Zero-lift profile drag coefficient.
    Cm0 : float
        Zero-lift pitching moment coefficient.
    """

    name: str = "Thin Airfoil"
    a0: float = 2.0 * np.pi
    alpha_L0: float = 0.0
    Cd0: float = 0.0
    Cm0: float = 0.0

    def clone(self) -> LinearAirfoil:
        """Fast explicit clone avoiding reflection."""
        return LinearAirfoil(
            name=self.name,
            a0=self.a0,
            alpha_L0=self.alpha_L0,
            Cd0=self.Cd0,
            Cm0=self.Cm0,
        )

    def __copy__(self) -> LinearAirfoil:
        return self.clone()

    def __deepcopy__(self, memo: dict) -> LinearAirfoil:
        return self.clone()

    # -- convenience ------------------------------------------------------------
    def Cl(self, alpha: float | np.ndarray) -> float | np.ndarray:
        """Section lift coefficient at angle of attack *alpha* [rad]."""
        return self.a0 * (alpha - self.alpha_L0)

    def Cd(self, alpha: float | np.ndarray) -> float | np.ndarray:  # noqa: ARG002
        """Section drag coefficient (constant for linear model)."""
        if isinstance(alpha, (int, float)):
            return float(self.Cd0)
        return np.full(np.shape(alpha), self.Cd0, dtype=float)

    def Cm(self, alpha: float | np.ndarray) -> float | np.ndarray:  # noqa: ARG002
        """Section pitching moment coefficient (constant for linear model)."""
        if isinstance(alpha, (int, float)):
            return float(self.Cm0)
        return np.full(np.shape(alpha), self.Cm0, dtype=float)


def _copy_table(value: Any) -> Any:
    """Return an independent copy of a polar table field.

    Parameters
    ----------
    value : array_like, float or None
        Table values as the user gave them: an array, a list or a scalar
        (for example a constant ``Cm_data``).

    Returns
    -------
    np.ndarray, float or None
        None for None. A Python float for a scalar that is not an array, so
        that the scalar form is kept. Otherwise a new float array.
    """
    if value is None:
        return None
    if not isinstance(value, np.ndarray) and np.ndim(value) == 0:
        return float(value)
    return np.array(value, dtype=float)


class _PchipCache(dict):
    """Interpolation curves of one airfoil, built when first read (private).

    A read of a missing key calls *build* and keeps the value. ``in``
    reports a key that can be built, also before it is. ``keys``,
    ``items``, ``values`` and iteration build every possible key first,
    so a copy of the mapping is complete.

    Parameters
    ----------
    possible : sequence of str
        Keys that *build* can make.
    build : callable
        Function that returns the curve of a key.
    """

    def __init__(self, possible: Any, build: Any) -> None:
        super().__init__()
        self._possible = frozenset(possible)
        self._build = build

    def __missing__(self, key: str) -> Any:
        if key not in self._possible:
            raise KeyError(key)
        value = self._build(key)
        self[key] = value
        return value

    def __contains__(self, key: object) -> bool:
        return dict.__contains__(self, key) or key in self._possible

    def _complete(self) -> None:
        for key in self._possible:
            self[key]

    def keys(self):
        self._complete()
        return dict.keys(self)

    def items(self):
        self._complete()
        return dict.items(self)

    def values(self):
        self._complete()
        return dict.values(self)

    def __iter__(self):
        self._complete()
        return dict.__iter__(self)

    def __reduce__(self):
        # A complete plain dict: the builder is not picklable.
        return (dict, (dict(self),))


def _pchip_cache(af: TabulatedAirfoil) -> _PchipCache:
    """Return the lazy interpolation cache of *af* (private).

    The keys are ``Cl`` and ``dCl``, ``Cd``, ``Cm`` when there is moment
    data, and ``Clc`` and ``dClc`` when there is circulation lift. A curve
    is built when it is first read.
    """
    from scipy.interpolate import PchipInterpolator

    a, cl, cd, cm = af._prepare_arrays()
    circulation = af._prepared_circulation
    possible = ["Cl", "dCl", "Cd"]
    if cm is not None:
        possible.append("Cm")
    if circulation is not None:
        possible += ["Clc", "dClc"]

    def build(key: str):
        if key == "Cl":
            return PchipInterpolator(a, np.asarray(cl, dtype=float), extrapolate=False)
        if key == "dCl":
            return cache["Cl"].derivative()
        if key == "Cd":
            return PchipInterpolator(a, np.asarray(cd, dtype=float), extrapolate=False)
        if key == "Cm":
            return PchipInterpolator(a, np.asarray(cm, dtype=float), extrapolate=False)
        if key == "Clc":
            return PchipInterpolator(a, np.asarray(circulation, dtype=float), extrapolate=False)
        return cache["Clc"].derivative()

    cache = _PchipCache(possible, build)
    return cache


#: Order of the trust ratings, from the worst to the best (see :class:`TrustScore`).
TRUST_RATING_ORDER = ("UNRELIABLE", "LOW", "MODERATE", "HIGH")


def _rating_rank(rating: str) -> int:
    """Return the position of a trust rating in :data:`TRUST_RATING_ORDER` (0 is the worst)."""
    return TRUST_RATING_ORDER.index(rating)


@dataclass(slots=True)
class TabulatedAirfoil:
    """Nonlinear aerodynamic model from polar-data tables.

    The tables are stored as the user gives them. Sorting by alpha, the
    merge of repeated alpha values (the present rule: mean values, with a
    warning) and the interpolation are done together, with one permutation
    for all arrays, when the interpolation is built. A scalar *Cm_data* is a
    constant pitching moment. If you assign new arrays after construction,
    the interpolation is made again. If you change an array in place, assign
    it again (for example ``af.Cl_data = af.Cl_data``) to clear the cached
    interpolation.

    Parameters
    ----------
    name : str
        Descriptive label (e.g. ``"NACA2412_Re1e6"``).
    alpha : np.ndarray
        Angle-of-attack array [rad].
    Cl_data : np.ndarray
        Lift-coefficient array (same length as *alpha*).
    Cd_data : np.ndarray
        Drag-coefficient array.
    Cm_data : np.ndarray | None
        Pitching-moment array (optional).
    Re : float | None
        Reynolds number this polar was generated / measured at.
    Cl_circulation_data : np.ndarray | None
        Circulation lift coefficient ``2 Gamma / (V c)`` [-] at *alpha*
        (optional, same length as *alpha*). Ventorum-2D gives the surface
        pressure lift in ``Cl_data`` and the lift of the total circulation
        in this array. These values can differ in free air. They differ near a
        wall because the Kutta-Joukowski relation on the total circulation
        does not give the force there (C. Coulliette and A. Plotkin,
        "Aerofoil ground effect revisited", The Aeronautical Journal 100,
        1996). None (default) means that the polar gives no circulation lift.
    gap_mask : np.ndarray | None
        Gap mask of the table (optional): one bool per interval between
        neighbouring angles of the sorted table (see :meth:`tables`),
        shape ``(n_alpha - 1,)``. True marks an interval that bridges a
        failed (dropped) angle of the source: there the values come from
        the interpolation across the gap, not from a solution. A lookup
        strictly inside a bridged interval gives a RuntimeWarning, once
        per polar. None (default) or no True value means no known gap
        (for example a polar file written before the mask existed).
    two_solution_rating : np.ndarray | None
        Trust rating of the two-solution flag at each angle (optional):
        one entry per angle of the table, in the order of the given
        angles, None where the angle has no flag. The values are the trust
        rating names of :class:`TrustScore` ("UNRELIABLE" for a large
        spread of the two solutions, a lower rating for a small one; see
        :func:`ventorum.panel2d.viscous.two_solution_limits`). The table
        sorts and merges it with the angles (a repeated angle keeps the
        worst rating). The loads at a flagged angle depend on the start
        route of the source. See :meth:`two_solution_rating_at`.
    h_over_c : float | None
        Height of the section above the ground in chords [-] at which the
        polar was made. The polar then holds the 2D ground effect of the
        section. None (default) is a polar of free air, or a polar that does
        not say so. :meth:`ventorum.aero.polar_table.PolarTable.at` and the
        live 2D sources set it. In ground effect, the wing solvers can give a
        note about sections with such a polar. The viscous coupling takes the 2D
        ground effect of this height out of the polar, and the images of the
        wing give that of each strip.
    """

    name: str = "Tabulated Airfoil"
    alpha: np.ndarray = field(default_factory=lambda: np.array([]))
    Cl_data: np.ndarray = field(default_factory=lambda: np.array([]))
    Cd_data: np.ndarray = field(default_factory=lambda: np.array([]))
    Cm_data: np.ndarray | None = None
    Re: float | None = None
    Cl_circulation_data: np.ndarray | None = None
    gap_mask: np.ndarray | None = None
    two_solution_rating: np.ndarray | None = None
    h_over_c: float | None = None
    _gap_warned: bool = field(default=False, init=False, repr=False)
    _cached_a0: float | None = field(default=None, init=False, repr=False)
    _cached_alpha_L0: float | None = field(default=None, init=False, repr=False)
    _cached_points: tuple | None = field(default=None, init=False, repr=False)
    _interp: dict | None = field(default=None, init=False, repr=False)
    _prepared_arrays: tuple | None = field(default=None, init=False, repr=False)
    _prepared_circulation: np.ndarray | None = field(default=None, init=False, repr=False)
    _prepared_two_solution: np.ndarray | None = field(default=None, init=False, repr=False)

    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)
        if name == "gap_mask":
            object.__setattr__(self, "_gap_warned", False)
        if name in _TABLE_FIELDS:
            # New data: the interpolation and the linear fit are made again on next use.
            object.__setattr__(self, "_interp", None)
            object.__setattr__(self, "_cached_a0", None)
            object.__setattr__(self, "_cached_alpha_L0", None)
            object.__setattr__(self, "_cached_points", None)
            object.__setattr__(self, "_prepared_arrays", None)
            object.__setattr__(self, "_prepared_circulation", None)
            object.__setattr__(self, "_prepared_two_solution", None)

    def __post_init__(self) -> None:
        # Initialisation does not prepare arrays; they are prepared on first use.
        pass

    def clone(self) -> TabulatedAirfoil:
        """Fast explicit clone avoiding reflection."""
        for name in ("alpha", "Cl_data", "Cd_data", "Cm_data", "Cl_circulation_data"):
            _reject_boolean_numbers(getattr(self, name), f"airfoil {self.name!r}: {name}")
        inst = TabulatedAirfoil(
            name=self.name,
            alpha=_copy_table(self.alpha),
            Cl_data=_copy_table(self.Cl_data),
            Cd_data=_copy_table(self.Cd_data),
            Cm_data=_copy_table(self.Cm_data),
            Re=self.Re,
            Cl_circulation_data=_copy_table(self.Cl_circulation_data),
            gap_mask=None if self.gap_mask is None else np.array(self.gap_mask, dtype=bool),
            two_solution_rating=(None if self.two_solution_rating is None
                                 else np.array(self.two_solution_rating, dtype=object)),
            h_over_c=self.h_over_c,
        )
        inst._cached_a0 = self._cached_a0
        inst._cached_alpha_L0 = self._cached_alpha_L0
        inst._cached_points = self._cached_points
        inst._prepared_arrays = self._prepared_arrays
        inst._prepared_circulation = self._prepared_circulation
        return inst

    def __copy__(self) -> TabulatedAirfoil:
        return self.clone()

    def __deepcopy__(self, memo: dict) -> TabulatedAirfoil:
        return self.clone()

    def _prepare_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        """Sort tables by alpha and merge repeated alphas. Returns (alpha, Cl, Cd, Cm).

        This is called once per data change. The result is cached in
        ``_prepared_arrays``.
        """
        if self._prepared_arrays is not None:
            return self._prepared_arrays

        a = np.atleast_1d(np.asarray(self.alpha, dtype=float))
        n = a.size
        tables = {
            "Cl_data": self.Cl_data,
            "Cd_data": self.Cd_data,
            "Cm_data": self.Cm_data,
            "Cl_circulation_data": self.Cl_circulation_data,
        }
        arrs: dict[str, np.ndarray | None] = {}
        for key, val in tables.items():
            if val is None:
                arrs[key] = None
                continue
            arr = np.asarray(val, dtype=float)
            if arr.ndim == 0 and key == "Cm_data":
                arr = np.full(n, float(arr))
            arr = np.atleast_1d(arr)
            if arr.size != n:
                raise ValueError(
                    f"TabulatedAirfoil {self.name!r}: {key} has {arr.size} values, alpha has {n}."
                )
            arrs[key] = arr
        ratings = None
        if self.two_solution_rating is not None:
            ratings = np.atleast_1d(np.asarray(self.two_solution_rating, dtype=object))
            if ratings.size != n:
                raise ValueError(
                    f"TabulatedAirfoil {self.name!r}: two_solution_rating has {ratings.size} values, alpha has {n}."
                )
            for value in ratings:
                if value is not None and value not in TRUST_RATING_ORDER:
                    raise ValueError(
                        f"TabulatedAirfoil {self.name!r}: two_solution_rating value {value!r} is not one of "
                        f"{TRUST_RATING_ORDER}."
                    )

        if n > 1:
            order = np.argsort(a, kind="stable")
            a = a[order]
            arrs = {k: (None if v is None else v[order]) for k, v in arrs.items()}
            if ratings is not None:
                ratings = ratings[order]
            uniq, inverse, counts = np.unique(a, return_inverse=True, return_counts=True)
            if uniq.size < n:
                warnings.warn(
                    f"TabulatedAirfoil {self.name!r}: {n - uniq.size} repeated alpha value(s); "
                    "the rows with the same alpha are replaced by their mean.",
                    RuntimeWarning, stacklevel=4,
                )
                a = uniq
                arrs = {
                    k: (None if v is None else np.bincount(inverse, weights=v) / counts)
                    for k, v in arrs.items()
                }
                if ratings is not None:
                    # The loads of a repeated angle are averaged: keep the worst rating.
                    worst = np.full(uniq.size, None, dtype=object)
                    for value, slot in zip(ratings, inverse):
                        if value is None:
                            continue
                        if worst[slot] is None or _rating_rank(value) < _rating_rank(worst[slot]):
                            worst[slot] = value
                    ratings = worst

        cl = arrs["Cl_data"]
        cd = arrs["Cd_data"]
        cm = arrs["Cm_data"]
        self._prepared_circulation = arrs["Cl_circulation_data"]
        self._prepared_two_solution = ratings
        self._prepared_arrays = (a, cl, cd, cm)
        return self._prepared_arrays

    def tables(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        """Return the tables sorted by alpha, with repeated angles merged.

        The attributes keep the arrays as the user gave them (any order).
        Code that needs ascending angles (for example ``np.interp``) must
        use these arrays.

        Returns
        -------
        alpha : numpy.ndarray
            Angles of attack [rad], ascending, each angle once.
        Cl, Cd : numpy.ndarray
            Lift and drag coefficients at *alpha*.
        Cm : numpy.ndarray or None
            Pitching-moment coefficients at *alpha* (None without moment data).
        """
        return self._prepare_arrays()

    # -- interpolation ----------------------------------------------------------
    # Shape-preserving cubic (PCHIP) interpolation: continuous first
    # derivative (needed by Newton's method near the maximum lift) and no
    # overshoot between the points. Outside the table the end values are kept.
    def _pchip(self) -> dict:
        """Return the interpolation curves, built when first read.

        The keys are ``Cl`` and ``dCl``, ``Cd``, ``Cm`` when there is
        moment data, and ``Clc`` and ``dClc`` when there is circulation
        lift. The values are those of an eager build of every curve.
        """
        if self._interp is None:
            self._interp = _pchip_cache(self)
        return self._interp

    # -- gaps -----------------------------------------------------------------------
    @property
    def has_gaps(self) -> bool:
        """True when the gap mask marks at least one bridged interval."""
        return self.gap_mask is not None and bool(np.any(self.gap_mask))

    def in_gap(self, alpha: float | np.ndarray) -> bool | np.ndarray:
        """Return True where *alpha* [rad] is strictly inside a bridged interval of the gap mask.

        Raises
        ------
        ValueError
            If the gap mask does not have one value per interval of the
            sorted table.
        """
        a = np.asarray(alpha, dtype=float)
        out = np.zeros(a.shape, dtype=bool)
        if self.has_gaps:
            table = self._prepare_arrays()[0]
            mask = np.atleast_1d(np.asarray(self.gap_mask, dtype=bool))
            if mask.size != table.size - 1:
                raise ValueError(
                    f"TabulatedAirfoil {self.name!r}: gap_mask has {mask.size} values, the sorted table has "
                    f"{table.size - 1} intervals."
                )
            idx = np.searchsorted(table, a, side="right") - 1
            valid = (idx >= 0) & (idx < mask.size)
            safe = np.clip(idx, 0, max(mask.size - 1, 0))
            out = valid & (a > table[safe]) & mask[safe]
        return out if np.ndim(alpha) else bool(out)

    def two_solution_rating_at(self, alpha: float | np.ndarray) -> str | None:
        """Return the worst two-solution rating of the PCHIP stencil that holds *alpha* [rad].

        The shape-preserving cubic (PCHIP) slope at knot k uses the values
        at knots k-1, k and k+1. Its cubic on the interval [a_k, a_{k+1}]
        thus uses the values at knots k-1, k, k+1 and k+2. A flagged point
        flags every interval whose PCHIP interpolation uses it.

        The table clamps a lookup outside its range to the end value, so
        only the nearest end knot counts there. A read exactly at a knot
        uses the interval above it (knots k-1 to k+2, not the interval
        below). None when the polar has no two-solution flag in the stencil.

        Parameters
        ----------
        alpha : float or np.ndarray
            Angle of attack [rad].

        Returns
        -------
        str or None
            The worst rating (see :data:`TRUST_RATING_ORDER`) of the knots
            of the PCHIP stencil of *alpha*, or None.
        """
        a = self._prepare_arrays()[0]
        ratings = self._prepared_two_solution
        if ratings is None or a.size == 0:
            return None
        n = a.size
        if np.ndim(alpha) == 0:
            k = int(np.searchsorted(a, float(alpha), side="right")) - 1
            if k < 0:
                return ratings[0]
            if k >= n - 1:
                return ratings[n - 1]
            best = None
            for e in range(max(k - 1, 0), min(k + 3, n)):
                value = ratings[e]
                if value is not None and (best is None or _rating_rank(value) < _rating_rank(best)):
                    best = value
            return best
        x = np.asarray(alpha, dtype=float)
        j = np.searchsorted(a, x, side="right") - 1
        out = np.full(x.shape, None, dtype=object)
        for flat in range(x.size):
            k = int(j.flat[flat])
            if k < 0:
                values = (ratings[0],)
            elif k >= n - 1:
                values = (ratings[n - 1],)
            else:
                values = (ratings[e] for e in range(max(k - 1, 0), min(k + 3, n)))
            best = None
            for value in values:
                if value is not None and (best is None or _rating_rank(value) < _rating_rank(best)):
                    best = value
            out.flat[flat] = best
        return out

    def two_solution_angles(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Return the flagged angles of the table and their ratings.

        Returns
        -------
        tuple of numpy.ndarray or None
            The angles [rad] with a two-solution flag and their trust
            ratings, in table order. None when no angle is flagged.
        """
        ratings = self._prepared_two_solution
        if ratings is None:
            # Prepare the table (sort and merge) before reading the ratings.
            self._prepare_arrays()
            ratings = self._prepared_two_solution
        if ratings is None:
            return None
        index = np.flatnonzero(np.array([r is not None for r in ratings], dtype=bool))
        if index.size == 0:
            return None
        table = self._prepare_arrays()[0]
        return table[index], np.asarray([ratings[k] for k in index], dtype=object)

    def _check_gap(self, alpha) -> None:
        """Warn once per polar when a lookup is inside a bridged interval."""
        if self._gap_warned or not self.has_gaps:
            return
        if np.any(self.in_gap(alpha)):
            object.__setattr__(self, "_gap_warned", True)
            warnings.warn(
                f"TabulatedAirfoil {self.name!r}: a lookup is inside an angle interval that the polar bridges "
                "across a failed angle of its source; the value there is interpolated, not a solution.",
                RuntimeWarning, stacklevel=4,
            )

    def _eval(self, key: str, alpha, data) -> np.ndarray:
        a = np.asarray(alpha, dtype=float)
        self._check_gap(a)
        f = self._pchip()
        prep = self._prepare_arrays()
        lo, hi = float(prep[0][0]), float(prep[0][-1])
        out = f[key](np.clip(a, lo, hi))
        return out if np.ndim(alpha) else float(out)

    def Cl(self, alpha: float | np.ndarray) -> float | np.ndarray:
        """Return the lift coefficient at *alpha* [rad]; end values outside the table."""
        return self._eval("Cl", alpha, self.Cl_data)

    def Cd(self, alpha: float | np.ndarray) -> float | np.ndarray:
        """Return the drag coefficient at *alpha* [rad]; end values outside the table."""
        return self._eval("Cd", alpha, self.Cd_data)

    def Cm(self, alpha: float | np.ndarray) -> float | np.ndarray:
        """Return the pitching-moment coefficient at *alpha* [rad]; zero if there is no Cm data."""
        if self.Cm_data is not None:
            return self._eval("Cm", alpha, self.Cm_data)
        if np.ndim(alpha) == 0:
            return 0.0
        return np.zeros(np.shape(alpha), dtype=float)

    def Cl_slope(self, alpha: float | np.ndarray) -> float | np.ndarray:
        """dCl/dalpha [1/rad]; zero outside the table."""
        a = np.asarray(alpha, dtype=float)
        self._check_gap(a)
        f = self._pchip()
        prep = self._prepare_arrays()
        lo, hi = float(prep[0][0]), float(prep[0][-1])
        out = np.where((a >= lo) & (a <= hi), f["dCl"](np.clip(a, lo, hi)), 0.0)
        return out if np.ndim(alpha) else float(out)

    @property
    def has_circulation_lift(self) -> bool:
        """True when the polar holds the circulation lift (``Cl_circulation_data``)."""
        return self.Cl_circulation_data is not None

    def Cl_circulation(self, alpha: float | np.ndarray) -> float | np.ndarray:
        """Return the circulation lift coefficient at *alpha* [rad]; end values outside the table.

        Raises
        ------
        ValueError
            If the polar has no circulation lift data.
        """
        if self.Cl_circulation_data is None:
            raise ValueError(f"TabulatedAirfoil {self.name!r} has no circulation lift data.")
        return self._eval("Clc", alpha, self.Cl_circulation_data)

    def Cl_circulation_slope(self, alpha: float | np.ndarray) -> float | np.ndarray:
        """Return d(Cl_circulation)/dalpha [1/rad]; zero outside the table.

        Raises
        ------
        ValueError
            If the polar has no circulation lift data.
        """
        if self.Cl_circulation_data is None:
            raise ValueError(f"TabulatedAirfoil {self.name!r} has no circulation lift data.")
        a = np.asarray(alpha, dtype=float)
        self._check_gap(a)
        f = self._pchip()
        prep = self._prepare_arrays()
        lo, hi = float(prep[0][0]), float(prep[0][-1])
        out = np.where((a >= lo) & (a <= hi), f["dClc"](np.clip(a, lo, hi)), 0.0)
        return out if np.ndim(alpha) else float(out)

    def _linear_points(self) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Return the angles [rad], the lift and the circulation lift (or None) of the points of the linear fit.

        The zero lift angle is first found where Cl changes sign nearest to
        alpha = 0. The points are those from 4 deg below to 6 deg above it
        (at least 3 points), so a cambered or low-Reynolds polar is fitted
        in its own linear range.
        """
        if self._cached_points is not None:
            return self._cached_points
        a, cl, _, _ = self._prepare_arrays()
        sign_change = np.flatnonzero(np.sign(cl[:-1]) * np.sign(cl[1:]) <= 0)
        if sign_change.size:
            k = sign_change[np.argmin(np.abs(a[sign_change]))]
            da = a[k + 1] - a[k]
            aL0_guess = a[k] - cl[k] * da / (cl[k + 1] - cl[k]) if cl[k + 1] != cl[k] else a[k]
        else:
            aL0_guess = 0.0
        mask = (a >= aL0_guess - np.radians(4.0)) & (a <= aL0_guess + np.radians(6.0))
        if mask.sum() < 3:
            order = np.argsort(np.abs(a - aL0_guess))[:3]
            mask = np.zeros_like(a, dtype=bool)
            mask[order] = True
        circulation = self._prepared_circulation
        self._cached_points = a[mask], cl[mask], None if circulation is None else circulation[mask]
        return self._cached_points

    def _compute_linear_fit(self) -> None:
        """Lift slope and zero-lift angle from the points near the zero-lift angle (:meth:`_linear_points`)."""
        a, cl, _ = self._linear_points()
        if len(a) < 2:
            self._cached_a0 = 2.0 * np.pi
            self._cached_alpha_L0 = 0.0
            return
        coeffs = np.polyfit(a, cl, 1)
        self._cached_a0 = float(coeffs[0])
        self._cached_alpha_L0 = float(-coeffs[1] / coeffs[0]) if abs(coeffs[0]) > 1e-12 else 0.0

    @property
    def a0(self) -> float:
        """Approximate lift-curve slope from the linear region of the polar."""
        if self._cached_a0 is None:
            self._compute_linear_fit()
        return self._cached_a0

    @property
    def alpha_L0(self) -> float:
        """Approximate zero-lift angle of attack [rad]."""
        if self._cached_alpha_L0 is None:
            self._compute_linear_fit()
        return self._cached_alpha_L0


# Fields of TabulatedAirfoil whose change clears the cached interpolation.
_TABLE_FIELDS = frozenset({"alpha", "Cl_data", "Cd_data", "Cm_data", "Cl_circulation_data",
                          "two_solution_rating"})


# ═══════════════════════════════════════════════════════════════════════════════
# Interpolation of many tabulated airfoils together (private)
# ═══════════════════════════════════════════════════════════════════════════════

def _same_interpolation(af: Any) -> bool:
    """Return True if *af* reads its tables as :class:`TabulatedAirfoil` does.

    A subclass can change the lookup. Only the exact type and a subclass
    that sets the class attribute ``_same_interpolation = True`` (it
    adds data only, for example the source link of a live section
    polar) use the shared vectorised lookup.
    """
    return type(af) is TabulatedAirfoil or (
        isinstance(af, TabulatedAirfoil) and getattr(type(af), "_same_interpolation", False) is True
    )


def _build_pchip_batch(airfoils: Any, keys: Any = None) -> None:
    """Build the cached interpolation of many tabulated airfoils together.

    The airfoils that have the same sorted angles and the same tables
    share one PCHIP construction per coefficient: their tables are the
    columns of one array. The construction is column by column, so each
    airfoil gets the same coefficients as from its own construction
    (:meth:`TabulatedAirfoil._pchip`); only the call overhead is shared.
    An airfoil that already has its interpolation does not change.

    Parameters
    ----------
    airfoils : sequence
        Airfoil models. Only the instances of :class:`TabulatedAirfoil`
        without a cached interpolation are used: the exact type, or a
        subclass that keeps its tables and interpolation (see
        :func:`_same_interpolation`).
    keys : iterable of str or None
        Interpolation curves to build now (``Cl``, ``dCl``, ``Cd``,
        ``Cm``, ``Clc``, ``dClc``). The other curves of the airfoils are
        built when first read. None builds every curve.
    """
    from scipy.interpolate import PchipInterpolator, PPoly

    wanted = None if keys is None else set(keys)
    if wanted is not None and "dCl" in wanted:
        wanted.add("Cl")
    if wanted is not None and "dClc" in wanted:
        wanted.add("Clc")
    groups: dict[tuple, list[TabulatedAirfoil]] = {}
    seen: set[int] = set()
    for af in airfoils:
        if not _same_interpolation(af) or af._interp is not None or id(af) in seen:
            continue
        seen.add(id(af))
        a, _, _, cm = af._prepare_arrays()
        if a.size < 2:
            continue  # The construction of the airfoil itself gives the error.
        key = (a.size, a.tobytes(), cm is not None, af._prepared_circulation is not None)
        groups.setdefault(key, []).append(af)
    for (_, _, has_cm, has_circ), members in groups.items():
        if len(members) < 2:
            continue
        a = members[0]._prepare_arrays()[0]
        columns = {
            "Cl": [m._prepare_arrays()[1] for m in members],
            "Cd": [m._prepare_arrays()[2] for m in members],
        }
        if has_cm:
            columns["Cm"] = [m._prepare_arrays()[3] for m in members]
        if has_circ:
            columns["Clc"] = [m._prepared_circulation for m in members]
        built = {
            name: PchipInterpolator(a, np.stack([np.asarray(c, dtype=float) for c in cols], axis=1),
                                    extrapolate=False)
            for name, cols in columns.items() if wanted is None or name in wanted
        }
        if wanted is None or "dCl" in wanted:
            built["dCl"] = built["Cl"].derivative()
        if has_circ and (wanted is None or "dClc" in wanted):
            built["dClc"] = built["Clc"].derivative()
        for j, af in enumerate(members):
            cache = af._interp if isinstance(af._interp, _PchipCache) else _pchip_cache(af)
            for name, pp in built.items():
                cache[name] = PPoly.construct_fast(np.ascontiguousarray(pp.c[:, :, j]), pp.x, extrapolate=False)
            object.__setattr__(af, "_interp", cache)


# The compiled lookup kernels of the common single-column case (Numba). They
# are built on first use so that the import of this module stays light, and
# the Python paths below stay the reference. Set ``_USE_COMPILED`` to False to
# force the reference path (the parity tests do this).
_USE_COMPILED = True
_LOOKUP_KERNEL = None
_POWER_KERNEL = None


def _lookup_kernel(x: np.ndarray, c: np.ndarray, dc: np.ndarray, alpha: np.ndarray):
    """Return the lift [-] and slope [1/rad] of one column, with the order of :func:`_power_sum`.

    This is the pure-Python form of the kernel. :func:`_compiled_lookup`
    compiles it with Numba.

    Parameters
    ----------
    x : numpy.ndarray
        Breakpoints [rad], ascending, shape ``(n,)``.
    c : numpy.ndarray
        Lift coefficients, highest power first, shape ``(k, n - 1)``.
    dc : numpy.ndarray
        Lift-slope coefficients, highest power first, shape ``(k, n - 1)``.
    alpha : numpy.ndarray
        Angles [rad], shape ``(p,)``.

    Returns
    -------
    tuple of numpy.ndarray
        Lift [-] and slope [1/rad], shape ``(p,)`` each. The slope is zero
        outside the table.
    """
    p = alpha.size
    kc = c.shape[0]
    kd = dc.shape[0]
    last = x.size - 2
    lo, hi = x[0], x[x.size - 1]
    cl = np.empty(p)
    slope = np.empty(p)
    for q in range(p):
        a = alpha[q]
        if a < lo:
            a = lo
        elif a > hi:
            a = hi
        # np.searchsorted(x, a, side="right") - 1, clipped to the intervals.
        left, right = 0, x.size
        while left < right:
            mid = (left + right) // 2
            if a < x[mid]:
                right = mid
            else:
                left = mid + 1
        i = left - 1
        if i < 0:
            i = 0
        elif i > last:
            i = last
        s = a - x[i]
        value = c[kc - 1, i] * 1.0
        z = s
        for m in range(1, kc):
            if m > 1:
                z = z * s
            value = value + c[kc - 1 - m, i] * z
        cl[q] = value
        if alpha[q] >= lo and alpha[q] <= hi:
            value = dc[kd - 1, i] * 1.0
            z = s
            for m in range(1, kd):
                if m > 1:
                    z = z * s
                value = value + dc[kd - 1 - m, i] * z
            slope[q] = value
        else:
            slope[q] = 0.0
    return cl, slope


def _power_kernel(c: np.ndarray, i: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Return ``sum_m c[k-1-m, i] s^m``, with the order of :func:`_power_sum`.

    This is the pure-Python form of the kernel. :func:`_compiled_power`
    compiles it with Numba.

    Parameters
    ----------
    c : numpy.ndarray
        Coefficients of one polynomial, highest power first, shape ``(k, n - 1)`` [-].
    i : numpy.ndarray
        Interval of each point, shape ``(p,)``.
    s : numpy.ndarray
        Offset [rad] of each point from the left breakpoint of its interval.

    Returns
    -------
    numpy.ndarray
        Values, shape ``(p,)``.
    """
    k = c.shape[0]
    out = np.empty(s.size)
    for q in range(s.size):
        value = c[k - 1, i[q]] * 1.0
        z = s[q]
        for m in range(1, k):
            if m > 1:
                z = z * s[q]
            value = value + c[k - 1 - m, i[q]] * z
        out[q] = value
    return out


def _compiled_lookup():
    """Return the compiled single-column lookup kernel, or None without Numba."""
    global _LOOKUP_KERNEL
    if _LOOKUP_KERNEL is None:
        try:
            from numba import njit
        except ImportError:  # pragma: no cover - numba is a dependency
            _LOOKUP_KERNEL = ()
        else:
            _LOOKUP_KERNEL = njit(cache=True, fastmath=False)(_lookup_kernel)
    return _LOOKUP_KERNEL or None


def _compiled_power():
    """Return the compiled power-sum kernel, or None without Numba."""
    global _POWER_KERNEL
    if _POWER_KERNEL is None:
        try:
            from numba import njit
        except ImportError:  # pragma: no cover - numba is a dependency
            _POWER_KERNEL = ()
        else:
            _POWER_KERNEL = njit(cache=True, fastmath=False)(_power_kernel)
    return _POWER_KERNEL or None


def _piecewise_values(x: np.ndarray, c: np.ndarray, columns: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Return the values of stacked piecewise polynomials, one point per polynomial.

    Parameters
    ----------
    x : numpy.ndarray
        Breakpoints [rad], ascending, shape ``(n,)``, shared by all polynomials.
    c : numpy.ndarray
        Coefficients, highest power first, shape ``(k, n - 1, m)``: column
        ``j`` holds polynomial ``j`` (the layout of ``scipy.interpolate.PPoly``).
    columns : numpy.ndarray
        Polynomial (column) of each point, shape ``(p,)``.
    alpha : numpy.ndarray
        Points [rad] inside ``[x[0], x[-1]]``, shape ``(p,)``.

    Returns
    -------
    numpy.ndarray
        Values at the points, shape ``(p,)``. An interval includes its left
        breakpoint; the last interval also includes ``x[-1]``. The sum
        ``sum_m c[k-1-m] s^m`` runs from the constant term up, with
        ``s = alpha - x[i]`` and the powers made by repeated products.
    """
    i = np.clip(np.searchsorted(x, alpha, side="right") - 1, 0, x.size - 2)
    columns = np.asarray(columns)
    if columns.size and not np.any(columns != columns[0]):
        # One polynomial for all points: read its coefficient columns.
        return _power_sum(c[:, :, int(columns[0])], i, alpha - x[i])
    s = alpha - x[i]
    k = c.shape[0]
    out = c[k - 1, i, columns] * 1.0
    z = np.ones_like(s)
    for p in range(1, k):
        z = z * s
        out = out + c[k - 1 - p, i, columns] * z
    return out


def _power_sum(c: np.ndarray, i: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Return ``sum_m c[k-1-m, i] s^m`` of one piecewise polynomial (see :func:`_piecewise_values`).

    *c* has the shape ``(k, n - 1)``, *i* holds the interval and *s* the
    offset [rad] of each point from the left breakpoint of its interval.
    The order of the operations is that of :func:`_piecewise_values`, so
    the values are the same bits: the first power is ``s`` itself
    (``1.0 * s``), the next powers are repeated products, and the sum runs
    from the constant term up. With ``_USE_COMPILED`` and Numba the same
    loop runs in :func:`_power_kernel`.
    """
    # The kernel takes only the common case (float64 coefficients and offsets,
    # one-dimensional points); every other input takes the Python loop.
    common = (isinstance(c, np.ndarray) and isinstance(i, np.ndarray) and isinstance(s, np.ndarray)
              and c.ndim == 2 and c.dtype == np.float64 and s.dtype == np.float64
              and i.ndim == 1 and s.ndim == 1 and i.shape == s.shape)
    kernel = _compiled_power() if (_USE_COMPILED and common) else None
    if kernel is not None:
        return kernel(c, i, s)
    k = c.shape[0]
    out = c[k - 1][i] * 1.0
    z = s
    for p in range(1, k):
        if p > 1:
            z = z * s
        out = out + c[k - 1 - p][i] * z
    return out


class _LiftLookup:
    """Lift coefficient and lift slope of many airfoils, each at its own angle (private).

    The lookup gives the same values as :meth:`TabulatedAirfoil.Cl` and
    :meth:`TabulatedAirfoil.Cl_slope` (or the circulation lift and its
    slope) of each airfoil, with one vectorised evaluation for each group
    of airfoils with the same angles. It reads the cached interpolation of
    the airfoils, so it must be made again when the data of an airfoil
    change. The entries that are not an instance of
    :class:`TabulatedAirfoil` (not of a subclass) are not handled
    (``handled`` is False): the caller reads them itself.

    Parameters
    ----------
    airfoils : sequence
        Airfoil model of each entry.
    circulation : sequence of bool
        True for an entry that reads the circulation lift.
    """

    def __init__(self, airfoils: Any, circulation: Any) -> None:
        airfoils = list(airfoils)
        circ = np.asarray(circulation, dtype=bool)
        # Only the curves that this lookup reads now; the others on first read.
        wanted: set[str] = set()
        for af, c in zip(airfoils, circ):
            if _same_interpolation(af):
                wanted.update(("Clc", "dClc") if c else ("Cl", "dCl"))
        _build_pchip_batch([af for af, c in zip(airfoils, circ) if _same_interpolation(af)], wanted)
        self.n = len(airfoils)
        self.handled = np.zeros(self.n, dtype=bool)
        groups: dict[tuple, dict] = {}
        for idx, (af, c) in enumerate(zip(airfoils, circ)):
            if not _same_interpolation(af):
                continue
            if c and af.Cl_circulation_data is None:
                raise ValueError(f"TabulatedAirfoil {af.name!r} has no circulation lift data.")
            f = af._pchip()
            pp, dpp = (f["Clc"], f["dClc"]) if c else (f["Cl"], f["dCl"])
            x = np.asarray(pp.x, dtype=float)
            key = (x.size, x.tobytes(), pp.c.shape[0], dpp.c.shape[0])
            g = groups.setdefault(key, {"x": x, "entries": [], "cols": [], "pp": {}, "gap": []})
            col = g["pp"].setdefault((id(af), bool(c)), (len(g["pp"]), pp, dpp))[0]
            g["entries"].append(idx)
            g["cols"].append(col)
            if af.has_gaps:
                g["gap"].append((len(g["entries"]) - 1, af))
            self.handled[idx] = True
        self.groups = []
        for g in groups.values():
            polys = sorted(g["pp"].values(), key=lambda t: t[0])
            self.groups.append((
                np.asarray(g["entries"], dtype=np.intp),
                g["x"],
                np.stack([np.asarray(t[1].c, dtype=float) for t in polys], axis=2),
                np.stack([np.asarray(t[2].c, dtype=float) for t in polys], axis=2),
                np.asarray(g["cols"], dtype=np.intp),
                g["gap"],
            ))
        # The usual case: one polar for all entries (one group, one column,
        # no gap mask). The call then reads the two coefficient columns.
        self._single = None
        if len(self.groups) == 1 and self.handled.all():
            entries, x, c, dc, cols, gap = self.groups[0]
            if not gap and c.shape[2] == 1 and np.array_equal(entries, np.arange(self.n)):
                self._single = (x, np.ascontiguousarray(c[:, :, 0]), np.ascontiguousarray(dc[:, :, 0]))

    def __call__(self, alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the lift coefficient [-] and the lift slope [1/rad] at the angles *alpha* [rad].

        The values of the entries that are not handled are NaN.
        """
        alpha = np.asarray(alpha, dtype=float)
        if self._single is not None and alpha.shape == (self.n,):
            # The same operations as the general path below for one column.
            x, c, dc = self._single
            kernel = _compiled_lookup() if _USE_COMPILED else None
            if kernel is not None:
                return kernel(x, c, dc, alpha)
            lo, hi = x[0], x[-1]
            ac = np.clip(alpha, lo, hi)
            i = np.clip(np.searchsorted(x, ac, side="right") - 1, 0, x.size - 2)
            s = ac - x[i]
            return _power_sum(c, i, s), np.where((alpha >= lo) & (alpha <= hi), _power_sum(dc, i, s), 0.0)
        cl = np.full(self.n, np.nan)
        slope = np.full(self.n, np.nan)
        for entries, x, c, dc, cols, gap in self.groups:
            a = alpha[entries]
            for pos, af in gap:
                af._check_gap(a[pos])
            lo, hi = x[0], x[-1]
            ac = np.clip(a, lo, hi)
            cl[entries] = _piecewise_values(x, c, cols, ac)
            slope[entries] = np.where((a >= lo) & (a <= hi), _piecewise_values(x, dc, cols, ac), 0.0)
        return cl, slope

# Type alias for convenience
AirfoilType = LinearAirfoil | TabulatedAirfoil


# ═══════════════════════════════════════════════════════════════════════════════
# Control surfaces
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(slots=True)
class ControlSurface:
    """A hinged control surface (flap, aileron, elevator, rudder) of a lifting surface.

    Parameters
    ----------
    name : str
        Identifier of the control surface.
    eta_start : float
        Span fraction of the semi-span where the control starts [-], in [0, 1].
    eta_end : float
        Span fraction where the control ends [-], in [0, 1].
    hinge_x_c : float
        Hinge position, fraction of the local chord from the leading edge [-],
        in (0, 1).
    deflection : float
        Deflection angle [rad], positive right-hand rotation about the strip hinge axis.
    symmetric : bool
        If True, symmetric deflection on left copy; if False, antisymmetric.
    """

    name: str = "flap"
    eta_start: float = 0.0
    eta_end: float = 1.0
    hinge_x_c: float = 0.75
    deflection: float = 0.0
    symmetric: bool = True

    def clone(self) -> ControlSurface:
        """Fast explicit clone avoiding reflection."""
        return ControlSurface(
            name=self.name,
            eta_start=self.eta_start,
            eta_end=self.eta_end,
            hinge_x_c=self.hinge_x_c,
            deflection=self.deflection,
            symmetric=self.symmetric,
        )

    def __copy__(self) -> ControlSurface:
        return self.clone()

    def __deepcopy__(self, memo: dict) -> ControlSurface:
        return self.clone()

    @property
    def deflection_deg(self) -> float:
        """Deflection angle in degrees [deg]."""
        return float(np.degrees(self.deflection))


# ═══════════════════════════════════════════════════════════════════════════════
# Wing geometry
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(slots=True)
class NodeDisplacements:
    """Displacements [m] of the leading-edge and trailing-edge lattice nodes of the defining half of a surface.

    Parameters
    ----------
    le : np.ndarray
        Leading-edge node displacements [m], shape (n_edges, 3).
    te : np.ndarray
        Trailing-edge node displacements [m], shape (n_edges, 3).
    eta : np.ndarray or None
        Optional spanwise stations of the edges that the displacements were
        made for, as fractions of the semi-span [-], shape (n_edges,), as
        :func:`ventorum.geometry.undeformed_nodes` gives them. When it is
        set, :func:`ventorum.geometry.lattice.build_lattice` compares it with the
        edge stations of the mesh (absolute tolerance 1e-12) and raises
        ``ValueError`` if they are different. None (the default) skips this
        check.
    """

    le: np.ndarray
    te: np.ndarray
    eta: np.ndarray | None = None

    def __post_init__(self) -> None:
        for name in ("le", "te", "eta"):
            _reject_boolean_numbers(getattr(self, name), f"node_displacements.{name}")
        object.__setattr__(self, "le", np.asarray(self.le, dtype=float))
        object.__setattr__(self, "te", np.asarray(self.te, dtype=float))
        if self.eta is not None:
            object.__setattr__(self, "eta", np.asarray(self.eta, dtype=float))

    def clone(self) -> NodeDisplacements:
        """Fast explicit clone."""
        for name in ("le", "te", "eta"):
            _reject_boolean_numbers(getattr(self, name), f"node_displacements.{name}")
        return NodeDisplacements(
            le=np.asarray(self.le, dtype=float).copy(),
            te=np.asarray(self.te, dtype=float).copy(),
            eta=None if self.eta is None else np.asarray(self.eta, dtype=float).copy(),
        )

    def __copy__(self) -> NodeDisplacements:
        return self.clone()

    def __deepcopy__(self, memo: dict) -> NodeDisplacements:
        return self.clone()


@dataclass(slots=True)
class WingSection:
    """Properties at a single spanwise station of a lifting surface.

    The user defines a small number of *sections* (at least root + tip);
    the solver interpolates between them when discretising into panels.

    Parameters
    ----------
    y_frac : float
        Spanwise position as a fraction of the semi-span, in ``[0, 1]``
        (0 = root, 1 = tip).
    chord : float
        Local chord length [m].
    twist : float
        Geometric twist angle [rad].  Positive → leading edge up (wash-in).
    x_le : float | None
        Leading-edge *x*-offset from the root LE [m].  If *None*, computed
        from the surface-level ``sweep_le`` parameter during discretisation.
    z_le : float | None
        Leading-edge *z*-offset from the root LE [m].  If *None*, computed
        from the surface-level ``dihedral`` parameter during discretisation.
    airfoil : AirfoilType
        Aerodynamic model for this section.
    shape : Any, optional
        Airfoil shape of the section. Accepts any input that
        ventorum.airfoil.airfoil() supports (NACA string, integer,
        coordinate array, or AirfoilShape). The 3D panel method meshes it
        (None: NACA 0012). The vortex lattice (two or more chordwise panels)
        puts its lattice on the mean line of the shape when every section of
        the surface gives one; the polar alpha_L0 and Cm0 then do not enter
        the boundary condition. A mean line alpha_L0 that differs from the
        polar alpha_L0 by more than 0.5 deg gives a trust warning. The
        lifting-line solvers (linear, nonlinear and Fourier) do not use the
        shape: they use the section polar (``airfoil``) only, and a section
        with a shape gives a note in the trust warnings. The vortex lattice
        with one chordwise panel does not use the shape either: it turns the
        normal by the polar alpha_L0 and uses the polar Cm0, with a note in
        the trust warnings. Default is None.
    """

    y_frac: float = 0.0
    chord: float = 1.0
    twist: float = 0.0
    x_le: float | None = None
    z_le: float | None = None
    airfoil: AirfoilType = field(default_factory=LinearAirfoil)
    shape: Any = None

    def clone(self) -> WingSection:
        """Fast explicit clone."""
        af = self.airfoil.clone() if hasattr(self.airfoil, "clone") else self.airfoil
        shape_clone = self.shape
        if hasattr(self.shape, "clone"):
            shape_clone = self.shape.clone()
        elif hasattr(self.shape, "copy"):
            shape_clone = self.shape.copy()
        return WingSection(
            y_frac=self.y_frac,
            chord=self.chord,
            twist=self.twist,
            x_le=self.x_le,
            z_le=self.z_le,
            airfoil=af,
            shape=shape_clone,
        )

    def __copy__(self) -> WingSection:
        return self.clone()

    def __deepcopy__(self, memo: dict) -> WingSection:
        return self.clone()


@dataclass(slots=True)
class LiftingSurface:
    """A complete lifting surface (wing, horizontal tail, canard, etc.).

    Parameters
    ----------
    name : str
        Human-readable label.
    semi_span : float
        Semi-span length [m], measured in the y-z plane along the dihedral
        line. A station at span fraction ``eta`` is at
        ``y = eta*semi_span*cos(dihedral)``, ``z = eta*semi_span*sin(dihedral)``.
        If any section sets ``z_le``, ``semi_span`` is the projected span
        (y extent) instead and ``z`` comes from the sections.
    sections : list[WingSection]
        Ordered list of cross-section definitions from root (``y_frac=0``)
        to tip (``y_frac=1``).  At least two sections are required.
    is_symmetric : bool
        If *True*, the surface is mirrored about the aircraft's xz-plane.
    position : np.ndarray
        ``[x, y, z]`` offset of the surface root LE from the origin of the
        geometry axes [m].
    incidence : float
        Surface incidence angle relative to the aircraft reference [rad].
        It is added to the section twist (rotation about the quarter chord).
    sweep_le : float
        Leading-edge sweep angle [rad], measured in the plane of the surface.
        Used to compute ``x_le`` at each section when the section's own
        ``x_le`` is *None*.
    dihedral : float
        Dihedral angle [rad]. ``pi/2`` with ``is_symmetric=False`` gives a
        vertical fin of height ``semi_span``.
    mirror_y : bool
        If *True*, the surface is the mirror image (y -> -y) of the geometry
        that the other fields define, including the position, camber and
        twist. Use :meth:`mirrored` to make the left copy of a surface that is
        not on the plane y = 0 (for example twin fins); ``is_symmetric`` must
        then be *False*.
    controls : list[ControlSurface]
        Hinged control surfaces defined on this surface. Controls with the
        same name move together, also two controls on one surface.
    node_displacements : NodeDisplacements | None
        Displacements [m] of the leading- and trailing-edge nodes of the defining half.
    """

    name: str = "Wing"
    semi_span: float = 5.0
    sections: list[WingSection] = field(default_factory=lambda: [
        WingSection(y_frac=0.0, chord=2.0),
        WingSection(y_frac=1.0, chord=2.0),
    ])
    is_symmetric: bool = True
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    incidence: float = 0.0
    sweep_le: float = 0.0
    dihedral: float = 0.0
    n_panels: int | None = None
    spacing: str | None = None
    mirror_y: bool = False
    controls: list[ControlSurface] = field(default_factory=list)
    node_displacements: NodeDisplacements | None = None

    def clone(self) -> LiftingSurface:
        """Fast explicit clone."""
        _reject_boolean_numbers(self.position, f"[{self.name}] position")
        return LiftingSurface(
            name=self.name,
            semi_span=self.semi_span,
            sections=[sec.clone() for sec in self.sections],
            is_symmetric=self.is_symmetric,
            position=np.array(self.position, dtype=float),
            incidence=self.incidence,
            sweep_le=self.sweep_le,
            dihedral=self.dihedral,
            n_panels=self.n_panels,
            spacing=self.spacing,
            mirror_y=self.mirror_y,
            controls=[c.clone() for c in self.controls],
            node_displacements=self.node_displacements.clone() if self.node_displacements is not None else None,
        )

    def mirrored(self, name: str | None = None) -> LiftingSurface:
        """Mirror image of this surface across the plane y = 0.

        For a surface that is not on the plane y = 0, define the right copy
        with ``is_symmetric=False`` and add ``surf.mirrored()`` to the
        aircraft as the left copy.
        """
        if self.is_symmetric:
            raise ValueError(f"[{self.name}] mirrored() needs is_symmetric=False; a symmetric surface already has both halves.")
        out = self.clone()
        out.mirror_y = not self.mirror_y
        out.name = name if name is not None else f"{self.name} (mirror)"
        return out

    def __copy__(self) -> LiftingSurface:
        return self.clone()

    def __deepcopy__(self, memo: dict) -> LiftingSurface:
        return self.clone()


@dataclass(slots=True)
class Aircraft:
    """Collection of lifting surfaces and optional slender bodies.

    Parameters
    ----------
    name : str
        Aircraft identifier.
    surfaces : list[LiftingSurface]
        All lifting surfaces to include in the analysis.
    S_ref : float | None
        Reference wing area [m²].  If *None*, computed from the main surface
        (see :meth:`main_surface_index`).
    b_ref : float | None
        Reference span [m].  If *None*, computed from the main surface.
    c_ref : float | None
        Reference chord (mean aerodynamic chord) [m].  If *None*, computed
        from the main surface.
    ref_point : (3,) array or None
        Moment reference point [m] in geometry axes (for example the centre
        of gravity). If *None*, the origin. In ground effect, the height
        ``h`` is the height of this point (``height_ref='ref'``).
    bodies : list[SlenderBody]
        Body geometry for :mod:`ventorum.bodies`. The lifting surfaces
        alone set the automatic reference values.
    """

    name: str = "Aircraft"
    surfaces: list[LiftingSurface] = field(default_factory=lambda: [
        LiftingSurface(),
    ])
    S_ref: float | None = None
    b_ref: float | None = None
    c_ref: float | None = None
    ref_point: np.ndarray | None = None
    bodies: list[SlenderBody] = field(default_factory=list)
    # Names of the reference values that were filled automatically. A value
    # that the user assigns is removed from this set (see __setattr__).
    _auto_ref: set = field(default_factory=set, init=False, repr=False, compare=False)

    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)
        if name in _REF_FIELDS:
            # An assignment by the user: keep this value from now on.
            try:
                self._auto_ref.discard(name)
            except AttributeError:
                pass  # during __init__, before _auto_ref exists

    def clone(self) -> Aircraft:
        """Fast explicit clone."""
        _reject_boolean_numbers(self.ref_point, "ref_point")
        out = Aircraft(
            name=self.name,
            surfaces=[surf.clone() for surf in self.surfaces],
            S_ref=self.S_ref,
            b_ref=self.b_ref,
            c_ref=self.c_ref,
            ref_point=None if self.ref_point is None else np.asarray(self.ref_point, dtype=float).copy(),
            bodies=[body.clone() for body in self.bodies],
        )
        out._auto_ref = set(self._auto_ref)
        return out

    def __copy__(self) -> Aircraft:
        return self.clone()

    def __deepcopy__(self, memo: dict) -> Aircraft:
        return self.clone()

    def control_names(self) -> list[str]:
        """Return the sorted, unique control surface names across all surfaces."""
        names = {c.name for surf in self.surfaces for c in getattr(surf, "controls", [])}
        return sorted(names)

    def set_deflection(self, name: str, deflection: float) -> int:
        """Set the deflection [rad] of every control with this name on all surfaces.

        Parameters
        ----------
        name : str
            Control surface name.
        deflection : float
            Deflection angle [rad].

        Returns
        -------
        int
            Number of control surfaces updated.

        Raises
        ------
        ValueError
            If no control surface with *name* exists on any surface.
        """
        known = self.control_names()
        if name not in known:
            raise ValueError(
                f"Unknown control surface {name!r}; known control names: {known}."
            )
        count = 0
        for surf in self.surfaces:
            for c in getattr(surf, "controls", []):
                if c.name == name:
                    c.deflection = float(deflection)
                    count += 1
        return count

    def moment_reference(self) -> np.ndarray:
        """Moment reference point [m] in geometry axes (the origin if ``ref_point`` is None)."""
        return np.zeros(3) if self.ref_point is None else np.asarray(self.ref_point, dtype=float).reshape(3)

    def main_surface_index(self) -> int:
        """Index of the main surface: the surface with the largest projected planform area.

        The area is the planform area of the flat (untwisted) surface
        projected on the x-y plane, after mirroring: a symmetric surface
        counts both halves, and a half surface counts together with its
        mirror copies (see :meth:`LiftingSurface.mirrored`). A tie (relative
        difference below 1e-9) goes to the first surface in the list, so the
        result does not depend on round-off. If no surface has a projected
        area (only vertical fins), the first surface is used.

        Reason: the main surface gives the reference values (*S_ref*,
        *b_ref*, *c_ref*). The order of the surfaces or a dihedral near
        45 deg (a V-tail listed first) must not make a small surface the
        reference.
        """
        from ventorum.geometry.lattice import surface_reference_line

        def projected_area(surf: LiftingSurface) -> float:
            secs = sorted(surf.sections, key=lambda s: s.y_frac)
            eta = np.array([s.y_frac for s in secs], dtype=float)
            chords = np.array([s.chord for s in secs], dtype=float)
            _, y, _ = surface_reference_line(surf, eta)
            area = float(np.sum(0.5 * (chords[:-1] + chords[1:]) * np.abs(np.diff(y))))
            return 2.0 * area if surf.is_symmetric else area

        own = [projected_area(s) for s in self.surfaces]
        total = [own[i] + sum(own[j] for j, t in enumerate(self.surfaces) if j != i and _is_mirror_pair(s, t))
                 for i, s in enumerate(self.surfaces)]
        best = 0
        for i in range(1, len(total)):
            if total[i] > total[best] * (1.0 + 1e-9) and total[i] > 0.0:
                best = i
        return best

    def reference_surfaces(self) -> list[LiftingSurface]:
        """Return the main surface and its mirror copies.

        See :meth:`main_surface_index` and :meth:`LiftingSurface.mirrored`.
        """
        k = self.main_surface_index()
        s0 = self.surfaces[k]
        out = [s0]
        for i, s in enumerate(self.surfaces):
            if i != k and _is_mirror_pair(s0, s):
                out.append(s)
        return out

    def root_point(self, which: str = "qc") -> np.ndarray:
        """Root quarter-chord (``"qc"``) or trailing-edge (``"te"``) point of the main surface [m].

        The point is computed on the undeformed geometry.
        The root is the section at ``y_frac = 0``. On a mirror copy
        (``mirror_y=True``) it is at the mirrored y.
        """
        from ventorum.geometry.lattice import surface_edge_geometry

        if which not in ("qc", "te"):
            raise ValueError(f"Unknown root point {which!r}; use 'qc' or 'te'.")
        k = self.main_surface_index()
        surf = self.surfaces[k]
        paired = any(i != k and _is_mirror_pair(surf, s) for i, s in enumerate(self.surfaces))
        geo = surface_edge_geometry(surf, np.array([0.0]), paired)
        le, te = geo["le"][0], geo["te"][0]
        p = le + 0.25 * (te - le) if which == "qc" else te
        if surf.mirror_y:
            p = p * np.array([1.0, -1.0, 1.0])
        return p

    def compute_reference_values(self, auto: dict[str, float] | None = None) -> None:
        """Fill *S_ref*, *b_ref*, *c_ref* that the user did not set.

        The values come from the main surface (see :meth:`main_surface_index`)
        and its mirror copies: projected span, projected planform area and
        mean aerodynamic chord ``(1/S) * integral(c^2 dy)``. A surface with no
        projected span (a vertical fin) uses the length along the surface.
        Values that were filled automatically are computed again at each
        call, so they follow later changes of the geometry. A value that the
        user assigns (also after an automatic value) is kept. To go back to
        the automatic value, assign None.

        *auto* holds automatic values computed before for the same surfaces
        (``b_ref``, ``S_ref``, ``c_ref``); the solvers pass it from their
        geometry cache. The same assignment rule applies.
        """
        if auto is None:
            auto = self._auto_reference_values()
        for key, val in auto.items():
            if getattr(self, key) is None or key in self._auto_ref:
                object.__setattr__(self, key, val)
                self._auto_ref.add(key)

    def _auto_reference_values(self) -> dict[str, float]:
        """Return the automatic ``b_ref``, ``S_ref`` and ``c_ref`` of the surfaces (see compute_reference_values)."""
        from ventorum.geometry.lattice import surface_reference_line

        span = area = int_c2 = 0.0
        for surf in self.reference_surfaces():
            secs = sorted(surf.sections, key=lambda s: s.y_frac)
            eta = np.array([s.y_frac for s in secs], dtype=float)
            chords = np.array([s.chord for s in secs], dtype=float)
            _, y, _ = surface_reference_line(surf, eta)
            dy = np.abs(np.diff(y))
            if float(np.sum(dy)) <= 1e-9 * max(surf.semi_span, 1e-12):
                dy = np.diff(eta) * surf.semi_span
            factor = 2.0 if surf.is_symmetric else 1.0
            span += factor * float(np.sum(dy))
            area += factor * float(np.sum(0.5 * (chords[:-1] + chords[1:]) * dy))
            int_c2 += factor * float(np.sum(dy / 3.0 * (chords[:-1] ** 2 + chords[:-1] * chords[1:] + chords[1:] ** 2)))
        return {
            "b_ref": span,
            "S_ref": area,
            "c_ref": (int_c2 / area) if area > 0 else 1.0,
        }


# Reference values of Aircraft that can be filled automatically.
_REF_FIELDS = frozenset({"S_ref", "b_ref", "c_ref"})


def _same_optional(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return bool(np.isclose(a, b))


def _same_airfoil(a: AirfoilType, b: AirfoilType) -> bool:
    """Return True if the two airfoil models give the same section data."""
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, LinearAirfoil):
        return bool(np.allclose([a.a0, a.alpha_L0, a.Cd0, a.Cm0], [b.a0, b.alpha_L0, b.Cd0, b.Cm0]))
    pairs = [(a.alpha, b.alpha), (a.Cl_data, b.Cl_data), (a.Cd_data, b.Cd_data)]
    if (a.Cm_data is None) != (b.Cm_data is None):
        return False
    if a.Cm_data is not None:
        pairs.append((a.Cm_data, b.Cm_data))
    return all(np.shape(x) == np.shape(y) and np.allclose(x, y) for x, y in pairs)


def _is_mirror_pair(a: LiftingSurface, b: LiftingSurface) -> bool:
    """Return True if *b* is the mirror copy of *a*.

    A mirror copy has the same geometry and the opposite mirror flag.
    """
    if a.is_symmetric or b.is_symmetric or a.mirror_y == b.mirror_y:
        return False
    if len(a.sections) != len(b.sections):
        return False
    same = (
        np.isclose(a.semi_span, b.semi_span)
        and np.allclose(np.asarray(a.position, dtype=float), np.asarray(b.position, dtype=float))
        and np.isclose(a.dihedral, b.dihedral)
        and np.isclose(a.sweep_le, b.sweep_le)
        and np.isclose(a.incidence, b.incidence)
    )
    if not same:
        return False
    secs_a = sorted(a.sections, key=lambda s: s.y_frac)
    secs_b = sorted(b.sections, key=lambda s: s.y_frac)
    return all(
        np.isclose(sa.y_frac, sb.y_frac) and np.isclose(sa.chord, sb.chord) and np.isclose(sa.twist, sb.twist)
        and _same_optional(sa.x_le, sb.x_le) and _same_optional(sa.z_le, sb.z_le)
        and _same_airfoil(sa.airfoil, sb.airfoil)
        for sa, sb in zip(secs_a, secs_b)
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Flight conditions & solver settings
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(slots=True)
class FlightCondition:
    """Free-stream conditions for the analysis.

    Parameters
    ----------
    V_inf : float
        Free-stream velocity [m/s].
    alpha : float
        Angle of attack [rad].
    beta : float
        Sideslip angle [rad]. All the lattice solvers (``"vlm"``,
        ``"linear"``, ``"nonlinear"``) accept it; the ``"fourier"`` solver
        refuses a sideslip that is not zero.
    rho : float
        Air density [kg/m³].
    h : float or None
        Height [m] of ``Aircraft.ref_point`` (default: the origin of the
        geometry axes) above the ground plane. *None* means free air.
    phi : float
        Bank (roll) angle [rad].
    p, q, r : float
        Body angular rates [rad/s] about the moment reference point, in the
        flight-dynamics body axes (x forward, y right, z down): ``p > 0``
        right wing down, ``q > 0`` nose up, ``r > 0`` nose right (the signs
        of Cl, Cm and Cn). Default 0. The lattice solvers (``"vlm"``,
        ``"linear"``, ``"nonlinear"``) solve the quasi-steady rotating flow
        (see :mod:`ventorum.aero.system`); the ``"fourier"`` solver refuses
        a rate that is not zero.
    mach : float or None
        Mach number [-] for the Prandtl-Glauert compressibility correction
        in the vortex-lattice solver. *None* (default) or 0 means no
        correction. The scope of Ventorum is incompressible flow (Mach below
        0.3). Between 0.3 and 0.7 the correction is an estimate with the
        trust rating UNRELIABLE. The validity check and the solvers refuse
        ``mach >= 0.7`` with :class:`~ventorum.core.errors.ValidityError`.
        The constructor accepts 0 <= mach < 1. A stated Mach number that
        differs from ``V_inf`` divided by the ISA speed of sound at the
        density ``rho`` by more than 0.05 gives a warning and a trust note.
    """

    V_inf: float = 50.0
    alpha: float = np.radians(5.0)
    beta: float = 0.0
    rho: float = RHO_SL
    h: float | None = None  # Height of Aircraft.ref_point (default: the origin) above the ground plane [m]
    phi: float = 0.0  # Bank / roll angle [rad] (default 0.0)
    p: float = 0.0  # Roll rate [rad/s], body axes, > 0 right wing down
    q: float = 0.0  # Pitch rate [rad/s], body axes, > 0 nose up
    r: float = 0.0  # Yaw rate [rad/s], body axes, > 0 nose right
    mach: float | None = None  # Mach number [-] (0 <= mach < 1; solvers refuse mach >= 0.7)

    def __post_init__(self) -> None:
        from ventorum.utils.validation import _check_mach_value

        _check_mach_value(self.mach)

    @property
    def phi_deg(self) -> float:
        """Roll / bank angle in degrees."""
        return float(np.degrees(self.phi))

    @property
    def beta_deg(self) -> float:
        """Sideslip angle in degrees."""
        return float(np.degrees(self.beta))

    @property
    def alpha_deg(self) -> float:
        """Angle of attack in degrees."""
        return float(np.degrees(self.alpha))

    def clone(self) -> FlightCondition:
        """Fast explicit clone."""
        return FlightCondition(
            V_inf=self.V_inf,
            alpha=self.alpha,
            beta=self.beta,
            rho=self.rho,
            h=self.h,
            phi=self.phi,
            p=self.p,
            q=self.q,
            r=self.r,
            mach=self.mach,
        )

    def __copy__(self) -> FlightCondition:
        return self.clone()

    def __deepcopy__(self, memo: dict) -> FlightCondition:
        return self.clone()


@dataclass(slots=True)
class SolverSettings:
    """Configuration knobs for the LLT solvers.

    Parameters
    ----------
    solver_type : str
        ``"auto"`` (default): always ``"vlm"``, also when a section has a
        tabulated polar (select ``"nonlinear"`` explicitly to use the polar
        past its linear range).
        ``"vlm"``: vortex-lattice method (lifting surface).
        ``"linear"``: linear lifting line (Phillips & Snyder).
        ``"nonlinear"``: nonlinear lifting line with section polars.
        ``"fourier"``: Lanchester–Prandtl lifting-line theory, Glauert's Fourier series (unswept planar wing).
        Old names (``"horseshoe"``, ``"lattice"``, ``"llt"``, ``"linear_llt"``)
        still work for now with a ``FutureWarning`` that names the new name.
    n_panels : int
        Number of spanwise panels **per semi-span**.
    n_chord : int or None
        Chordwise panels per strip for the vortex-lattice method. ``None``
        selects it automatically: 4 out of ground effect, more in ground
        effect so that a chordwise panel is not longer than the gap height.
    chord_spacing : str
        ``"uniform"`` (default) or ``"cosine"`` chordwise distribution.
    wake_alignment : str
        ``"freestream"`` (default): the wake leaves the trailing edge along the
        free stream. ``"body"``: along the body x-axis, as in AVL; the wake and
        the system matrix then do not change with alpha and beta (not allowed
        in ground effect).
    spacing : str
        ``"auto"`` (default), ``"cosine"`` (clustered at root and tip),
        ``"half-cosine"`` (tip-clustered; cosine over the whole span),
        ``"root"`` or ``"uniform"``. ``"auto"`` gives ``"half-cosine"`` for
        the lifting-line solvers, and for the VLM ``"half-cosine"`` on planar
        wings and ``"cosine"`` with sweep or dihedral (taken from the actual
        leading-edge line, so explicit ``x_le``/``z_le`` count too). Where
        the root or the tip of a surface meets another surface, ``"auto"``
        makes no narrow strips there and gives the surfaces at the joint one
        strip width. An explicit spacing does not change.
    max_iterations : int
        Maximum Newton iterations of the nonlinear lifting line.
    tolerance : float
        Convergence threshold of the nonlinear lifting line: the largest
        error in section lift coefficient, ``max_i |R_i| / (V c_i)``.
    proportional_panels : bool
        If True, scales panel counts proportionally across surfaces based on span.
    min_panels : int
        Minimum panels per semi-span when proportional scaling is enabled.
    panel_kutta : str
        Kutta condition of the 3D panel solver (``"panel3d"``):
        ``"morino"`` (default, linear) or ``"pressure"`` (iterative, zero
        trailing-edge pressure jump). The other solvers ignore it.
    panel_backend : str
        Backend of the 3D panel solver: ``"auto"`` (default: the device
        and precision selection of :mod:`ventorum.gpu`, the Numba kernels
        on the CPU, or the numpy kernels when Numba is not installed),
        ``"numpy"``, ``"numba"``, ``"tenuon"`` or ``"gpu"``. The other
        solvers ignore it.
    panel_wake_length : float or None
        Wake length of the 3D panel solver [m]. None (default) gives 50
        times the largest streamwise chord. The other solvers ignore it.
    panel_chord_spacing : str
        Chordwise panel distribution of the 3D panel solver: ``"cosine"``
        (default) or ``"uniform"``. The other solvers use
        ``chord_spacing``.
    panel_body_n_rings : int or None
        Axial base intervals of the body surface mesh [-] of the 3D panel
        solver (the ``n_rings`` argument of
        :func:`ventorum.panel3d.body_mesh.mesh_body`). None (default) keeps
        the default count of 32 intervals; the count must be at least 4.
        The trust factor ``body_resolution`` grades each body mesh from the
        error of its enclosed volume, and a body with straight lines
        between its stations also from its corners and the axial length of
        the panels there. A body mesh above the 2000-panel body cap is
        refused; the message gives a setting that fits. The other solvers
        ignore it.
    panel_body_n_circ : int or None
        Circumferential panels of a full body ring [-] of the 3D panel
        solver (the ``n_circ`` argument of
        :func:`ventorum.panel3d.body_mesh.mesh_body`). None (default) keeps
        the default count of 32 panels; the count must be at least 16. A
        half body mesh needs an even count. The trust factor
        ``body_resolution`` grades each body mesh as for
        ``panel_body_n_rings``. The other solvers ignore it.
    panel_estimate_mesh_error : bool
        If True, the 3D panel solver runs a mesh convergence study for each
        condition and adds the error estimate of the given mesh to the
        trust notes. Default False (the study costs much more than one
        solve). The other solvers ignore it.
    panel_scale_root_thickness : bool
        If True (default), the 3D panel mesh multiplies the thickness of
        the root section of a symmetric surface (in the plane y = 0) by
        1 / cos(G), with G the dihedral of the first panel row [rad], so
        that the thickness normal to the local surface equals the section
        thickness. False keeps the thickness along the root section normal.
        The other solvers ignore it.
    panel_cache : bool
        If True (default), the 3D panel solver keeps the mesh, the solver
        and its factorized systems of the last solves
        (:mod:`ventorum.panel3d.cache`), so that a repeated solve of the same
        geometry with the same mesh settings skips the setup and, for a
        known configuration, the factorization. In ground effect, reuse of
        a factorization can change the solution by round-off when the solver
        uses GMRES in place of a direct solve. False builds everything again for each
        solve. ``ventorum.panel3d.clear_cache()`` frees the cache. The other
        solvers ignore it.
    panel_ground_solver : str
        Ground-effect linear solve of the 3D panel solver: ``"auto"``
        (default), ``"direct"`` or ``"krylov"``. Auto reuses an anchor
        LU with GMRES for CPU ground configurations with Morino Kutta.
        Free air, GPU backends and pressure Kutta use the direct solve.
    panel_gust_froude_krylov : bool
        If True, the 3D panel time march adds the Froude-Krylov load of a
        uniform gust, ``rho V dw/dt`` [N] at the volume centroid of the body
        (with its moment). False (default) omits it, so the results do not
        change. It applies to uniform gusts only; a spatially varying gust
        field skips the term and adds a trust note. The volume integral
        uses the closed mesh of the current pose (the mean mesh when no
        control moves).
        The other solvers ignore it.
    asymmetric_seed : float
        Left-right part of the start state of a seeded solve, in [0, 1)
        (default 0, off). For the nonlinear lifting line it is the relative
        part of the start circulation, dimensionless: each panel gets
        ``G (1 + s sign(y))`` with ``sign(y) = +1`` at ``y >= 0`` and ``-1``
        at ``y < 0``. For the V1 lattice coupling it is an absolute
        antisymmetric offset of the start correction angle in degrees:
        ``delta_i += s sign(y_i)``. A non-zero seed turns the symmetry fold
        off. It is supported only by the nonlinear lifting line and the V1
        lattice coupling; :func:`ventorum.utils.validation.validate_solver_settings`
        raises ValueError for a non-zero seed with a solver without support.
    report_condition : bool
        If True, the direct CPU solves of the vortex lattice and of the
        linear lifting line factorise the system matrix with
        ``scipy.linalg.lu_factor`` and estimate its 1-norm condition number
        with the LAPACK routine ``xGECON``
        (:func:`ventorum.solvers.core.lu_solve_with_condition`). The
        estimate is in ``SolveInfo.condition_number`` and in
        ``result.details["condition_number"]``. It is an estimate (a lower
        bound, normally within a factor of 3 of the exact 1-norm condition
        number), not the exact value. Its cost is O(n^2) after the
        factorisation, but the LU path of scipy replaces the solve of numpy,
        so the circulation can differ in the last bits and a batch solves
        its matrices one at a time. With the automatic device, these solves
        stay on the CPU, so the estimate is given. The GPU pipelines (device
        ``"gpu"``) do not give the estimate: ``details["condition_number"]``
        is then None and ``details["notes"]`` says so. The other solvers
        ignore it. An
        estimate above 1e10 (or not finite) gives a trust warning
        (:data:`ventorum.core.trust.CONDITION_NUMBER_WARNING`): about 10 of
        the 16 significant float64 digits of the circulation can be lost.
        Default False: the solve path and the results do not change.
    nonlinear_low_memory : bool
        If True, the nonlinear lifting line on the CPU uses the blockwise
        form of the velocity-tensor influence (block size
        ``_LLT_BLOCK_ROWS`` in ``ventorum.solvers.core``) for the single
        solve, the sweep, the batch, the chunked sweep and the CPU fallback of
        the GPU nonlinear solve. The default False path keeps the full
        velocity tensor and its Newton temporaries: its memory estimate is 6
        dense float64 matrices (48 bytes per unknown squared). The option True
        path keeps the Jacobian and its LU copy: its estimate is 2 matrices
        (16 bytes per unknown squared) plus a block term and a state term
        that grow linearly with the unknown count (see
        :func:`ventorum.utils.validation.dense_work_bytes`); the sum is an
        upper bound of the peak of one case with the compiled kernels. The
        option True path gives bit-identical results (with the numpy
        reference kernels: equal to round-off), but it is slower: it evaluates the kernel again in each pass
        over the blocks (the linear start, the Jacobian of each Newton
        iteration and each batch of line-search trials), so its time grows
        with the Newton iterations. ``validation/bench_nonlinear_low_memory.py``
        measures the cost on a machine. Use it only when the host memory of
        the default solve is too large. The other solvers ignore it.
        A slender body with a washed tail in ground effect keeps the full
        velocity tensor whatever the option
        (:func:`ventorum.bodies.coupling.ground_circulation` assembles the
        surface influence and the image system as one tensor): its memory
        check uses the default estimate. The experimental relaxed wake
        (:mod:`ventorum.solvers.relaxed_wake`) also keeps full tensors;
        its memory check counts the wake arrays only, and it does not read
        the option.
        Default False: the fast path and its results do not change.
    """

    solver_type: Literal["auto", "vlm", "linear", "nonlinear", "fourier"] | str = "auto"
    n_panels: int = 80
    spacing: Literal["auto", "cosine", "half-cosine", "root", "uniform"] | str = "auto"
    max_iterations: int = 200
    tolerance: float = 1.0e-6
    proportional_panels: bool = False
    min_panels: int = 8
    use_symmetry: bool = True  # Toggle symmetry plane on Y=0 (default True)
    asymmetric_seed: float = 0.0
    n_chord: int | None = None
    chord_spacing: str = "uniform"
    wake_alignment: str = "freestream"
    panel_kutta: str = "morino"
    panel_backend: str = "auto"
    panel_wake_length: float | None = None
    panel_chord_spacing: str = "cosine"
    panel_body_n_rings: int | None = None
    panel_body_n_circ: int | None = None
    panel_estimate_mesh_error: bool = False
    panel_scale_root_thickness: bool = True
    panel_cache: bool = True
    panel_ground_solver: str = "auto"
    panel_gust_froude_krylov: bool = False
    report_condition: bool = False
    nonlinear_low_memory: bool = False

    def clone(self) -> SolverSettings:
        """Fast explicit clone.

        A subclass keeps its type and its own fields (the copy uses
        :func:`dataclasses.replace`).
        """
        if type(self) is not SolverSettings:
            return dataclasses.replace(self)
        return SolverSettings(
            solver_type=self.solver_type,
            n_panels=self.n_panels,
            n_chord=self.n_chord,
            chord_spacing=self.chord_spacing,
            wake_alignment=self.wake_alignment,
            spacing=self.spacing,
            max_iterations=self.max_iterations,
            tolerance=self.tolerance,
            proportional_panels=self.proportional_panels,
            min_panels=self.min_panels,
            use_symmetry=self.use_symmetry,
            asymmetric_seed=self.asymmetric_seed,
            panel_kutta=self.panel_kutta,
            panel_backend=self.panel_backend,
            panel_wake_length=self.panel_wake_length,
            panel_chord_spacing=self.panel_chord_spacing,
            panel_body_n_rings=self.panel_body_n_rings,
            panel_body_n_circ=self.panel_body_n_circ,
            panel_estimate_mesh_error=self.panel_estimate_mesh_error,
            panel_scale_root_thickness=self.panel_scale_root_thickness,
            panel_cache=self.panel_cache,
            panel_ground_solver=self.panel_ground_solver,
            panel_gust_froude_krylov=self.panel_gust_froude_krylov,
            report_condition=self.report_condition,
            nonlinear_low_memory=self.nonlinear_low_memory,
        )

    def __copy__(self) -> SolverSettings:
        return self.clone()

    def __deepcopy__(self, memo: dict) -> SolverSettings:
        return self.clone()


# ═══════════════════════════════════════════════════════════════════════════════
# Discretised geometry (internal, produced by the geometry processor)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(slots=True)
class DiscretizedSurface:
    """Panel-level representation of a single lifting surface.

    Created by :func:`ventorum.geometry.processing.discretize_surface`.

    Convention: arrays indexed ``[i]`` where ``i = 0 … N-1`` for *N* panels.
    """

    # Bound-vortex node positions at the 1/4-chord line  [N+1, 3]
    nodes_qc: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    # Control-point positions at the 3/4-chord              [N, 3]
    control_points: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    # Outward surface normals at the control points          [N, 3]
    normals: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    # Panel-centre spanwise coordinate                       [N]
    y_panels: np.ndarray = field(default_factory=lambda: np.empty(0))
    # Panel widths                                           [N]
    dy_panels: np.ndarray = field(default_factory=lambda: np.empty(0))
    # Interpolated chord at each panel centre                [N]
    chords: np.ndarray = field(default_factory=lambda: np.empty(0))
    # Interpolated twist at each panel centre                [N]
    twists: np.ndarray = field(default_factory=lambda: np.empty(0))
    # Airfoil objects at each panel (nearest-section rule)
    airfoils: list[AirfoilType] = field(default_factory=list)
    # Metadata
    surface_name: str = ""
    surface_index: int = 0
    # Precomputed cached properties for force integration & polars
    panel_centers_qc: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    has_profile_drag: bool = False
    airfoil_groups: list[tuple[Any, np.ndarray]] = field(default_factory=list)
    is_half_mesh: bool = False  # True if this surface only contains the right semi-span (y >= 0)
    # Leading- and trailing-edge positions at the panel edges [N+1, 3]
    nodes_le: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    nodes_te: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))


# ═══════════════════════════════════════════════════════════════════════════════
# Results
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(slots=True)
class SpanwiseResult:
    """Spanwise distributions for a **single** lifting surface.

    Attributes
    ----------
    y : numpy.ndarray
        Spanwise position of each strip [m].
    gamma : numpy.ndarray
        Circulation of each strip [m^2/s].
    Cl : numpy.ndarray
        Section lift coefficient [-] on the local dynamic pressure of the
        strip. On a lattice strip it is ``2 Gamma / (|U_qc| c)``, with
        ``U_qc`` [m/s] the local onset velocity (free stream plus the
        velocity of the body rates, without the induced velocity) at the
        quarter-chord mid-point of the strip. Without body rates
        ``|U_qc| = V_inf`` and ``Cl`` equals ``Cl_freestream``. The
        effective angle of a linear section of the vortex lattice,
        ``alpha_L0 + Cl / a0``, uses this value (see ``alpha_eff`` for the
        lifting lines). On a 3D panel strip ``Cl`` is the strip pressure lift
        over the strip area and the local dynamic pressure
        ``rho |U_qc|^2 / 2`` of the same onset ``U_qc`` at the strip
        quarter-chord point (the lattice rule); without body rates the
        dynamic pressure is ``q_inf``.
    Cd_i, Cd_profile : numpy.ndarray
        Section induced-drag and profile-drag coefficients [-]. On a
        lattice strip ``Cd_i`` is the strip part of the Trefftz-plane
        induced drag, ``-Gamma w_n ds / (V_inf^2 c w)``, with ``w_n`` [m/s]
        the normalwash in the Trefftz plane, ``ds`` [m] the length of the
        trailing segment and ``w`` [m] the strip width. It stays on the
        free-stream dynamic pressure also with body rates: the strips sum
        to the total induced drag ``CDi``, which uses ``V_inf`` (the wake
        and the Trefftz plane stay along the free stream). The profile-drag
        force of a lattice strip is ``Cd_profile rho |W|^2 / 2 c w`` [N] with
        its local speed ``W`` (:mod:`ventorum.aero.drag_speed`).
    alpha_eff, alpha_i : numpy.ndarray
        Effective and induced angle of attack of each strip [rad].
        On a strip of a numerical lifting line, both angles are in the
        section plane. The linear solver has ``alpha_eff = alpha_L0 +
        2 Gamma / (a0 c |U_s|)`` with the part ``U_s`` [m/s] of the onset
        ``U_qc`` in this plane, without the flow along the bound vortex.
        On a lattice strip with a mean line, both angles use the polar
        zero-lift angle ``alpha_L0`` [rad]. The mean line sets the boundary
        condition. A change of the polar zero-lift angle can thus change
        these angles with no change of circulation.
    local_lift : numpy.ndarray
        Lift per unit span [N/m]. On a lattice strip it is
        ``rho |U_qc| Gamma``, with the same onset ``U_qc`` as ``Cl``, so
        that ``local_lift = Cl (rho |U_qc|^2 / 2) c``. Without body rates
        it is ``rho V_inf Gamma``. On a 3D panel strip it is the strip
        pressure lift per unit width.
    chord : numpy.ndarray or None
        Strip chord [m].
    Cm_section : numpy.ndarray or None
        Section pitching moment about the quarter chord [-]. On a lattice
        strip it is only the moment that the solver adds to the panel
        loads: the section moment of the polar for a strip without a
        mean-line mesh, and 0 for a strip with a mean-line (camber) mesh,
        where the panel forces already give the camber moment. So on a
        lattice it is not the full physical moment of the strip; for a
        strip torsion, add the moment of the panel forces of the strip.
        On a lattice strip it is the part about the span axis of the strip,
        on the dynamic pressure of ``Cl`` (the local one with body rates). It
        holds the sweep factor and the speed in the section plane of
        :mod:`ventorum.aero.section_couple`, so on a swept or sideslipping
        strip it differs from the ``Cm`` of the polar. With flow along the
        span, the couple also has a part along the chord, which the totals
        hold.
        On a 3D panel strip it is the
        strip pressure moment about the strip quarter-chord point over
        ``q S c``, with ``S`` [m^2] the strip area, ``c`` [m] the strip
        chord and ``q`` the dynamic pressure of ``Cl``: the local
        ``rho |U_qc|^2 / 2`` with body rates, ``q_inf`` without them. The
        3D panel ``Cd_i`` stays on ``q_inf`` also with body rates (a part
        of the total induced drag).
    Cl_freestream : numpy.ndarray or None
        Section lift coefficient on the free-stream dynamic pressure,
        ``2 Gamma / (V_inf c)`` [-], so that ``Cl_freestream * q_inf * c``
        is ``rho V_inf Gamma`` [N/m] for every case. On a lattice strip
        it differs from ``Cl`` only with body rates; then
        ``Cl_freestream * q_inf * c`` differs from ``local_lift`` by the
        factor ``V_inf / |U_qc|``. On a 3D panel strip
        ``Gamma = local_lift / (rho V_inf)``, so ``Cl_freestream`` stays on
        ``V_inf`` also with body rates, and ``Cl`` differs from it by the
        factor ``(V_inf / |U_qc|)^2`` with body rates and by the ratio
        ``area / (width * chord)``: the strip area is from the mean of the
        edge chords, the chord is at the strip mid span fraction. The ratio
        is 1 for a constant chord and for a linear taper with uniform
        spacing. With a taper and cosine spacing it is not 1: 0.36 % at the
        tip strip of a taper 0.4 wing with cosine spacing (16 strips per
        semi-span). This difference is kept: ``Cl`` is the pressure lift of
        the real strip area, ``Cl_freestream`` keeps
        ``Cl_freestream * q_inf * c = rho V_inf Gamma``. None for a solver
        that does not give it.
    """

    y: np.ndarray = field(default_factory=lambda: np.empty(0))
    gamma: np.ndarray = field(default_factory=lambda: np.empty(0))
    Cl: np.ndarray = field(default_factory=lambda: np.empty(0))
    Cd_i: np.ndarray = field(default_factory=lambda: np.empty(0))
    Cd_profile: np.ndarray | None = None
    alpha_eff: np.ndarray = field(default_factory=lambda: np.empty(0))
    alpha_i: np.ndarray = field(default_factory=lambda: np.empty(0))
    local_lift: np.ndarray = field(default_factory=lambda: np.empty(0))
    surface_name: str = ""
    # Strip chord [m] and section pitching moment about the quarter chord.
    chord: np.ndarray | None = None
    Cm_section: np.ndarray | None = None
    # Section lift coefficient on the free-stream dynamic pressure [-].
    Cl_freestream: np.ndarray | None = None

    def clone(self) -> SpanwiseResult:
        """Fast explicit clone."""
        return SpanwiseResult(
            y=self.y.copy(),
            gamma=self.gamma.copy(),
            Cl=self.Cl.copy(),
            Cd_i=self.Cd_i.copy(),
            Cd_profile=self.Cd_profile.copy() if self.Cd_profile is not None else None,
            alpha_eff=self.alpha_eff.copy(),
            alpha_i=self.alpha_i.copy(),
            local_lift=self.local_lift.copy(),
            surface_name=self.surface_name,
            chord=self.chord.copy() if self.chord is not None else None,
            Cm_section=self.Cm_section.copy() if self.Cm_section is not None else None,
            Cl_freestream=self.Cl_freestream.copy() if self.Cl_freestream is not None else None,
        )

    def __copy__(self) -> SpanwiseResult:
        return self.clone()

    def __deepcopy__(self, memo: dict) -> SpanwiseResult:
        return self.clone()


@dataclass(slots=True)
class TrustScore:
    """Quantitative validity score and physical uncertainty assessment.

    Parameters
    ----------
    score : float
        Composite trust score in [0.0, 1.0]. 1.0 indicates perfect adherence
        to the assumptions of Lanchester–Prandtl lifting-line theory; values
        < 0.4 indicate that the flow physics severely violate them.
    rating : Literal["HIGH", "MODERATE", "LOW", "UNRELIABLE"]
        Qualitative categorization of analysis validity.
    uncertainty_CL : float
        Estimated absolute uncertainty margin (+/- Delta CL).
    uncertainty_CDi : float
        Estimated absolute uncertainty margin (+/- Delta CDi).
    uncertainty_LD : float
        Estimated absolute uncertainty margin (+/- Delta L/D).
    factors : dict[str, float]
        Individual penalty factor contributions (0.0 = no penalty).
    warnings : list[str]
        Specific physics alerts explaining what aerodynamic limits were approached.
    recommendations : list[str]
        Engineering advice on alternative higher-order methods (e.g. VLM, CFD).

    The property ``drag_rating`` gives the rating of CDi, total drag, L/D
    and other quantities that depend on drag. It follows the overall rating
    unless ground clearance limits it.
    """

    score: float = 1.0
    rating: Literal["HIGH", "MODERATE", "LOW", "UNRELIABLE"] = "HIGH"
    uncertainty_CL: float = 0.02
    uncertainty_CDi: float = 0.001
    uncertainty_LD: float = 0.5
    factors: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    _drag_limited: bool = field(default=False, repr=False)
    #: Smallest ``uncertainty_CL`` [-] from the thick-wing ground rule.
    _lift_effect: float = field(default=0.0, repr=False)

    @property
    def drag_rating(self) -> Literal["HIGH", "MODERATE", "LOW", "UNRELIABLE"]:
        """Return the drag rating, also after a change to the overall rating."""
        return "UNRELIABLE" if self._drag_limited else self.rating

    def clone(self) -> TrustScore:
        """Fast explicit clone."""
        return TrustScore(
            score=self.score,
            rating=self.rating,
            uncertainty_CL=self.uncertainty_CL,
            uncertainty_CDi=self.uncertainty_CDi,
            uncertainty_LD=self.uncertainty_LD,
            factors=dict(self.factors),
            warnings=list(self.warnings),
            recommendations=list(self.recommendations),
            _drag_limited=self._drag_limited,
            _lift_effect=self._lift_effect,
        )

    def __copy__(self) -> TrustScore:
        return self.clone()

    def __deepcopy__(self, memo: dict) -> TrustScore:
        return self.clone()

    def to_dict(self) -> dict[str, Any]:
        """Convert the trust assessment to a JSON-serializable dictionary."""
        return {
            "score": round(float(self.score), 4),
            "rating": self.rating,
            "drag_rating": self.drag_rating,
            "uncertainty_CL": round(float(self.uncertainty_CL), 4),
            "uncertainty_CDi": round(float(self.uncertainty_CDi), 6),
            "uncertainty_LD": round(float(self.uncertainty_LD), 2),
            "factors": {k: round(float(v), 4) for k, v in self.factors.items()},
            "warnings": list(self.warnings),
            "recommendations": list(self.recommendations),
        }

    def summary_str(self) -> str:
        """Concise one-line summary string for user interfaces and agent reasoning."""
        warn_str = f" | Warnings: {len(self.warnings)}" if self.warnings else " | No warnings"
        drag = f" | Drag {self.drag_rating}" if self.drag_rating != self.rating else ""
        return (
            f"Trust: {self.score:.2f} ({self.rating}){drag} | "
            f"heuristic band (not calibrated) CL +/- {self.uncertainty_CL:.3f}, CDi +/- {self.uncertainty_CDi:.5f}"
            f"{warn_str}"
        )


@dataclass(slots=True)
class IntegratedResult:
    """Wing-level (or aircraft-level) integrated coefficients.

    Sign conventions (the same as AVL):

    * ``CL`` is normal to the free stream in the body x-z plane, ``CD`` is
      along the free stream, ``CY`` is positive to the right wing.
    * ``CDi`` is the induced drag from the Trefftz plane. Use it as the
      reference value of the induced drag.
    * ``CDi_nearfield`` is the induced drag from the forces on the surface
      (a diagnostic). It is not reliable on swept wings; do not use it in
      place of ``CDi``.
    * ``CY_farfield`` is the side force of the trailing vortex sheet in the
      Trefftz plane, in wind axes (positive to the right). ``Cn_trefftz`` is
      the yawing moment of the Trefftz-plane induced-drag distribution about
      the moment reference point, in stability axes (``Cn > 0`` nose right).
      Both are diagnostics that show where the near field is weak; the
      near-field ``CY`` and ``Cn`` stay the result values. They are None
      for the Fourier solver. The 3D panel solver gives both, also with
      the viscous coupling (``viscous_panel3d``).
    * ``Cl``, ``Cm``, ``Cn`` are body-axis moments about the reference point
      in the standard aircraft convention: ``Cl > 0`` right wing down,
      ``Cm > 0`` nose up, ``Cn > 0`` nose right. Static stability needs
      ``Cm_alpha < 0``, ``Cl_beta < 0`` and ``Cn_beta > 0``.
    """

    CL: float = 0.0
    CDi: float = 0.0
    CDp: float | None = None
    CD_total: float | None = None
    e: float = 0.0             # span efficiency factor CL^2 / (pi AR CDi)
    CL_alpha: float | None = None
    AR: float = 0.0
    Cl: float = 0.0            # Rolling moment coefficient (positive right wing down)
    Cm: float = 0.0            # Pitching moment coefficient (positive nose up)
    Cn: float = 0.0            # Yawing moment coefficient (positive nose right)
    trust: TrustScore | None = None
    CY: float = 0.0            # Side force coefficient (positive to the right)
    CDi_nearfield: float | None = None  # Induced drag from surface forces (diagnostic)
    CY_farfield: float | None = None    # Side force from the Trefftz plane, wind axes (diagnostic)
    Cn_trefftz: float | None = None     # Yaw moment of the Trefftz induced drag, stability axes (diagnostic)

    def clone(self) -> IntegratedResult:
        """Fast explicit clone."""
        return IntegratedResult(
            CL=self.CL,
            CDi=self.CDi,
            CDp=self.CDp,
            CD_total=self.CD_total,
            e=self.e,
            CL_alpha=self.CL_alpha,
            AR=self.AR,
            Cl=self.Cl,
            Cm=self.Cm,
            Cn=self.Cn,
            trust=self.trust.clone() if self.trust is not None else None,
            CY=self.CY,
            CDi_nearfield=self.CDi_nearfield,
            CY_farfield=self.CY_farfield,
            Cn_trefftz=self.Cn_trefftz,
        )

    def __copy__(self) -> IntegratedResult:
        return self.clone()

    def __deepcopy__(self, memo: dict) -> IntegratedResult:
        return self.clone()

    def to_dict(self) -> dict[str, Any]:
        """Return the integrated coefficients as a dictionary of plain Python values.

        Returns
        -------
        dict
            The keys ``CL``, ``CDi``, ``CDp``, ``CD_total``, ``e``,
            ``CL_alpha`` [1/rad], ``AR``, ``Cl``, ``Cm``, ``Cn``, ``CY``,
            ``CDi_nearfield``, ``CY_farfield`` and ``Cn_trefftz``
            (dimensionless coefficients as float, or None when the solver
            does not give the value), and ``trust`` (the dictionary of the
            trust score, or None).
        """
        return {
            "CL": float(self.CL),
            "CDi": float(self.CDi),
            "CDp": None if self.CDp is None else float(self.CDp),
            "CD_total": None if self.CD_total is None else float(self.CD_total),
            "e": float(self.e),
            "CL_alpha": None if self.CL_alpha is None else float(self.CL_alpha),
            "AR": float(self.AR),
            "Cl": float(self.Cl),
            "Cm": float(self.Cm),
            "Cn": float(self.Cn),
            "CY": float(self.CY),
            "CDi_nearfield": None if self.CDi_nearfield is None else float(self.CDi_nearfield),
            "CY_farfield": None if self.CY_farfield is None else float(self.CY_farfield),
            "Cn_trefftz": None if self.Cn_trefftz is None else float(self.Cn_trefftz),
            "trust": self.trust.to_dict() if self.trust is not None else None,
        }


@dataclass(slots=True)
class SolverResult:
    """Top-level container returned by every solver.

    Carries both per-surface spanwise data and aircraft-level totals, plus
    solver metadata (iteration count, residual history, etc.).

    The induced drag ``totals.CDi`` comes from the Trefftz plane and is the
    reference value. ``totals.CDi_nearfield`` (from the surface forces) is a
    diagnostic only; it is not reliable on swept wings.

    Attributes
    ----------
    condition : FlightCondition or None
        A copy of the solved condition for the moment axes and the summary.
    converged : bool
        True when the solver met its convergence rule. For the 3D panel
        solver with the "morino" Kutta option there is no iteration: True
        means only that the linear solve finished. Then
        ``residual_history`` holds the trailing-edge pressure jump
        (``max |delta Cp|`` [-]), which is a diagnostic and does not go to zero.
        With the "pressure" option, True means that this jump fell below the
        tolerance.
    b_ref : float or None
        Reference span of the solve [m]. :meth:`moments` needs it for the
        stability and wind axes.
    c_ref : float or None
        Reference chord of the solve [m]. :meth:`moments` needs it for the
        stability and wind axes.
    """

    # Per-surface spanwise distributions (one entry per LiftingSurface)
    spanwise: list[SpanwiseResult] = field(default_factory=list)
    # Aircraft-level integrated coefficients
    totals: IntegratedResult = field(default_factory=IntegratedResult)
    # Solver metadata
    solver_type: str = ""
    converged: bool = True
    iterations: int = 0
    residual_history: list[float] = field(default_factory=list)
    # Fourier coefficients (only populated by the Fourier solver)
    fourier_coefficients: np.ndarray | None = None
    # Operating flight condition (optional)
    condition: FlightCondition | None = None
    execution_time: float = 0.0
    symmetry_used: bool = False  # Records if Y=0 symmetry plane was utilized
    # Solver internals kept for post-processing (lattice, loads, ground plane).
    details: dict[str, Any] = field(default_factory=dict)
    # Reference span and chord [m] of the solve.
    b_ref: float | None = None
    c_ref: float | None = None

    #: Keys of ``details`` whose objects a copy shares with the original
    #: (solver objects: the cached lattice, the loads and the ground plane).
    SHARED_DETAILS: ClassVar[tuple[str, ...]] = ("lattice", "loads", "ground")

    def __post_init__(self) -> None:
        """Keep the solved condition when the caller uses the input again."""
        if self.condition is not None:
            self.condition = self.condition.clone()

    def clone(self) -> SolverResult:
        """Return a copy that shares no mutable data with this result.

        The spanwise distributions, the totals, the condition and the
        entries of ``details`` (notes, arrays, dicts) are copied. The
        solver objects in ``details`` (the keys in
        :attr:`SHARED_DETAILS`: the cached lattice, the loads and the
        ground plane) stay shared: they belong to the solver caches, they
        can be large, and after a GPU solve the lattice holds device data
        that cannot be copied. :func:`copy.copy` and :func:`copy.deepcopy`
        give the same copy.

        Returns
        -------
        SolverResult
            The copy.
        """
        return self._clone({})

    def _clone(self, memo: dict) -> SolverResult:
        """Return the copy of :meth:`clone` with the deepcopy memo *memo*."""
        out = SolverResult(
            spanwise=[sw.clone() for sw in self.spanwise],
            totals=self.totals.clone(),
            solver_type=self.solver_type,
            converged=self.converged,
            iterations=self.iterations,
            residual_history=list(self.residual_history),
            fourier_coefficients=self.fourier_coefficients.copy() if self.fourier_coefficients is not None else None,
            condition=self.condition,
            execution_time=self.execution_time,
            symmetry_used=self.symmetry_used,
            details={},
            b_ref=self.b_ref,
            c_ref=self.c_ref,
        )
        # A result can refer to itself in details (the list of branches).
        memo[id(self)] = out
        for key in self.SHARED_DETAILS:
            obj = self.details.get(key)
            if obj is not None:
                memo.setdefault(id(obj), obj)
        out.details = copy.deepcopy(self.details, memo)
        return out

    def __copy__(self) -> SolverResult:
        return self.clone()

    def __deepcopy__(self, memo: dict) -> SolverResult:
        return self._clone(memo)

    def moments(self, axes: str = "body") -> dict[str, float] | dict[str, dict[str, float]]:
        """Moment coefficients in the selected axis system.

        Parameters
        ----------
        axes : str, optional
            ``"body"`` (default), ``"stability"`` or ``"wind"`` for one
            set ``{"Cl", "Cm", "Cn"}``; ``"all"`` for a dict with the
            three sets. The stored values are body-axis moments; the
            rotation uses the alpha and beta [rad] of ``condition``
            (0 when there is no condition). CL, CD and CY are relative
            to the free stream in every set, so they are not changed.

        Returns
        -------
        dict
            One set, or the three sets for ``axes="all"``.

        Raises
        ------
        ValueError
            If *axes* is not a known value, or if *b_ref* or *c_ref*
            is None when expressing moments in non-body axes.
        """
        if axes not in ("body", "stability", "wind", "all"):
            raise ValueError(f"'axes' must be one of ['body', 'stability', 'wind', 'all'], got {axes!r}.")
        tot = self.totals
        if axes == "body":
            return {"Cl": float(tot.Cl), "Cm": float(tot.Cm), "Cn": float(tot.Cn)}
        if self.b_ref is None:
            raise ValueError(f"'b_ref' is required to express moments in {axes!r} axes.")
        if self.c_ref is None:
            raise ValueError(f"'c_ref' is required to express moments in {axes!r} axes.")
        from ventorum.core.axes import transform_moments

        alpha = float(self.condition.alpha) if self.condition is not None else 0.0
        beta = float(self.condition.beta) if self.condition is not None else 0.0
        if axes == "all":
            return {
                name: transform_moments(tot.Cl, tot.Cm, tot.Cn, alpha, beta, name, b_ref=self.b_ref, c_ref=self.c_ref)
                for name in ("body", "stability", "wind")
            }
        return transform_moments(tot.Cl, tot.Cm, tot.Cn, alpha, beta, axes, b_ref=self.b_ref, c_ref=self.c_ref)

    def to_dict(self, detail_level: str = "standard") -> dict[str, Any]:
        """Convert solver result to a dictionary.

        Parameters
        ----------
        detail_level : str, optional
            ``"summary"``: the solver data, the condition and the totals.
            ``"standard"`` (default): also the spanwise arrays. ``"full"``:
            also the dispatch record (``details["dispatch"]``).

        Returns
        -------
        dict
            Dictionary of plain Python values: ``solver_type``,
            ``converged``, ``iterations``, ``execution_time`` [s],
            ``totals`` (see :meth:`IntegratedResult.to_dict`), ``condition``
            (all fields of :class:`FlightCondition`: ``V_inf`` [m/s],
            ``alpha`` [rad], ``beta`` [rad], ``rho`` [kg/m^3], ``h`` [m]
            or None, ``phi`` [rad], ``p``, ``q``, ``r`` [rad/s] and
            ``mach`` [-] or None) when the result has one, ``spanwise`` (``y`` [m], ``Cl``, ``Cd_i`` per
            surface) and ``dispatch``, as *detail_level* sets.

        Raises
        ------
        ValueError
            If *detail_level* is not ``"summary"``, ``"standard"`` or
            ``"full"``.
        """
        if detail_level not in ("summary", "standard", "full"):
            raise ValueError(
                f"detail_level={detail_level!r}: use 'summary', 'standard' or 'full'."
            )
        out: dict[str, Any] = {
            "solver_type": self.solver_type,
            "converged": bool(self.converged),
            "iterations": int(self.iterations),
            "execution_time": float(self.execution_time),
            "totals": self.totals.to_dict(),
        }
        if self.condition is not None:
            out["condition"] = {
                f.name: (None if getattr(self.condition, f.name) is None else float(getattr(self.condition, f.name)))
                for f in dataclasses.fields(self.condition)
            }
        if detail_level in ("standard", "full"):
            out["spanwise"] = [
                {
                    "surface_name": sw.surface_name,
                    "y": sw.y.tolist() if isinstance(sw.y, np.ndarray) else list(sw.y),
                    "Cl": sw.Cl.tolist() if isinstance(sw.Cl, np.ndarray) else list(sw.Cl),
                    "Cd_i": sw.Cd_i.tolist() if isinstance(sw.Cd_i, np.ndarray) else list(sw.Cd_i),
                    "Cl_freestream": (None if sw.Cl_freestream is None
                                      else np.asarray(sw.Cl_freestream, dtype=float).tolist()),
                }
                for sw in self.spanwise
            ]
        if detail_level == "full":
            if "dispatch" in self.details:
                out["dispatch"] = dict(self.details["dispatch"])
        return out


# ═══════════════════════════════════════════════════════════════════════════════
# JSON serialisation helpers
# ═══════════════════════════════════════════════════════════════════════════════

#: Key of the JSON object that holds a non-finite number. Strict JSON has no
#: NaN or infinity, so ``float("nan")`` is written as ``{"__nonfinite__": "nan"}``
#: (and ``"inf"``, ``"-inf"`` for the infinities).
_NONFINITE_KEY = "__nonfinite__"
_NONFINITE_TEXT = ("nan", "inf", "-inf")


def _encode_json(value: Any) -> Any:
    """Return *value* in a form that ``json.dumps(..., allow_nan=False)`` accepts.

    Numpy arrays and numpy scalars become lists and Python numbers. A
    non-finite float becomes the object ``{"__nonfinite__": "nan" | "inf" | "-inf"}``.
    """
    if isinstance(value, dict):
        return {k: _encode_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return _encode_json(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if np.isfinite(number):
            return number
        if np.isnan(number):
            return {_NONFINITE_KEY: "nan"}
        return {_NONFINITE_KEY: "inf" if number > 0.0 else "-inf"}
    return value


def _decode_json_object(obj: dict) -> Any:
    """Turn the JSON object of a non-finite number back into a float (``json.loads`` object hook)."""
    if len(obj) == 1 and _NONFINITE_KEY in obj:
        text = obj[_NONFINITE_KEY]
        if text not in _NONFINITE_TEXT:
            raise ValueError(
                f"{_NONFINITE_KEY}={text!r} is not valid; use one of {list(_NONFINITE_TEXT)}."
            )
        return float(text)
    return obj


def _table_to_json(value: Any) -> Any:
    """Serialise a polar table field: None, a scalar (kept as a number) or a list."""
    if value is None:
        return None
    if np.ndim(value) == 0:
        return float(value)
    return np.asarray(value, dtype=float).tolist()


def _table_from_json(value: Any) -> Any:
    """Deserialise a polar table field written by :func:`_table_to_json`."""
    if value is None:
        return None
    if np.ndim(value) == 0:
        return float(value)
    return np.asarray(value, dtype=float)


def _airfoil_to_dict(af: AirfoilType) -> dict:
    """Serialise an airfoil to a plain dict."""
    if isinstance(af, LinearAirfoil):
        return {
            "type": "linear",
            "name": af.name,
            "a0": af.a0,
            "alpha_L0": af.alpha_L0,
            "Cd0": af.Cd0,
            "Cm0": af.Cm0,
        }
    return {
        "type": "tabulated",
        "name": af.name,
        "alpha": _table_to_json(af.alpha),
        "Cl": _table_to_json(af.Cl_data),
        "Cd": _table_to_json(af.Cd_data),
        "Cm": _table_to_json(af.Cm_data),
        "Re": af.Re,
        "Cl_circulation": _table_to_json(af.Cl_circulation_data),
        "gap_mask": None if af.gap_mask is None else np.asarray(af.gap_mask, dtype=bool).tolist(),
        "two_solution_rating": (None if af.two_solution_rating is None
                                else [None if v is None else str(v) for v in af.two_solution_rating]),
        "h_over_c": None if af.h_over_c is None else float(af.h_over_c),
    }


def _airfoil_from_dict(d: dict) -> AirfoilType:
    """Deserialise an airfoil from a plain dict.

    A file written before the keys ``"Cl_circulation"``, ``"gap_mask"``,
    ``"two_solution_rating"`` and ``"h_over_c"`` existed gives a polar without
    circulation lift data, without a gap mask, without two-solution flags and
    without a ground height.
    """
    if d["type"] == "linear":
        return LinearAirfoil(
            name=d.get("name", ""),
            a0=d.get("a0", 2.0 * np.pi),
            alpha_L0=d.get("alpha_L0", 0.0),
            Cd0=d.get("Cd0", 0.0),
            Cm0=d.get("Cm0", 0.0),
        )
    for key, name in (("alpha", "alpha"), ("Cl", "Cl_data"), ("Cd", "Cd_data"),
                      ("Cm", "Cm_data"), ("Cl_circulation", "Cl_circulation_data")):
        _reject_boolean_numbers(d.get(key), f"airfoil: {name}")
    gap = d.get("gap_mask")
    rating = d.get("two_solution_rating")
    return TabulatedAirfoil(
        name=d.get("name", ""),
        alpha=_table_from_json(d["alpha"]),
        Cl_data=_table_from_json(d["Cl"]),
        Cd_data=_table_from_json(d["Cd"]),
        Cm_data=_table_from_json(d.get("Cm")),
        Re=d.get("Re"),
        Cl_circulation_data=_table_from_json(d.get("Cl_circulation")),
        gap_mask=None if gap is None else np.asarray(gap, dtype=bool),
        two_solution_rating=None if rating is None else np.asarray(rating, dtype=object),
        h_over_c=d.get("h_over_c"),
    )


def _shape_to_json(shape: Any) -> Any:
    """Serialise a section shape specification to a JSON-compatible object."""
    if shape is None:
        return None
    if isinstance(shape, (str, int, float, bool)):
        return shape
    if hasattr(shape, "coords"):
        data = {"name": getattr(shape, "name", "airfoil"), "coords": np.asarray(shape.coords, dtype=float).tolist()}
        reference = getattr(shape, "reference", None)
        if reference is not None:
            data["reference"] = {
                "leading_edge": list(reference.leading_edge),
                "trailing_edge": list(reference.trailing_edge),
                "chord_ref": reference.chord_ref,
            }
            hinge = getattr(reference, "hinge_x_c", None)
            if hinge is not None:
                data["reference"]["hinge_x_c"] = hinge
        return data
    if isinstance(shape, np.ndarray):
        return shape.tolist()
    if hasattr(shape, "__fspath__"):
        return str(shape)
    return shape


def _shape_from_json(data: Any) -> Any:
    """Deserialise a section shape specification from JSON data."""
    if data is None:
        return None
    if isinstance(data, dict) and "coords" in data:
        from ventorum.airfoil.geometry import AirfoilShape, SectionReference

        reference = data.get("reference")
        return AirfoilShape(
            name=data.get("name", "airfoil"), coords=np.asarray(data["coords"], dtype=float),
            reference=None if reference is None else SectionReference(**reference),
        )
    if isinstance(data, list):
        return np.asarray(data, dtype=float)
    return data


def aircraft_to_json(ac: Aircraft) -> str:
    """Serialise an :class:`Aircraft` to a strict JSON string.

    A non-finite number is written as ``{"__nonfinite__": "nan" | "inf" | "-inf"}``
    because strict JSON has no NaN or infinity.
    """
    from ventorum.utils.validation import _check_type

    _check_type("aircraft (Aircraft)", ac, Aircraft)
    surfaces = []
    for surf in ac.surfaces:
        sections = []
        for sec in surf.sections:
            sec_dict = {
                "y_frac": sec.y_frac,
                "chord": sec.chord,
                "twist": sec.twist,
                "x_le": sec.x_le,
                "z_le": sec.z_le,
                "airfoil": _airfoil_to_dict(sec.airfoil),
            }
            if getattr(sec, "shape", None) is not None:
                sec_dict["shape"] = _shape_to_json(sec.shape)
            sections.append(sec_dict)
        controls = [
            {
                "name": c.name,
                "eta_start": c.eta_start,
                "eta_end": c.eta_end,
                "hinge_x_c": c.hinge_x_c,
                "deflection": c.deflection,
                "symmetric": c.symmetric,
            }
            for c in getattr(surf, "controls", [])
        ]
        nd = getattr(surf, "node_displacements", None)
        node_disp_json = (
            {
                "le": nd.le.tolist(),
                "te": nd.te.tolist(),
                "eta": None if nd.eta is None else nd.eta.tolist(),
            }
            if nd is not None
            else None
        )
        surfaces.append({
            "name": surf.name,
            "semi_span": surf.semi_span,
            "sections": sections,
            "is_symmetric": surf.is_symmetric,
            "position": np.asarray(surf.position, dtype=float).tolist(),
            "incidence": surf.incidence,
            "sweep_le": surf.sweep_le,
            "dihedral": surf.dihedral,
            "n_panels": surf.n_panels,
            "spacing": surf.spacing,
            "mirror_y": surf.mirror_y,
            "controls": controls,
            "node_displacements": node_disp_json,
        })
    data = {
        "name": ac.name,
        "surfaces": surfaces,
        # Values filled automatically are not saved, so they follow the geometry after loading.
        "S_ref": None if "S_ref" in ac._auto_ref else ac.S_ref,
        "b_ref": None if "b_ref" in ac._auto_ref else ac.b_ref,
        "c_ref": None if "c_ref" in ac._auto_ref else ac.c_ref,
        "ref_point": None if ac.ref_point is None else np.asarray(ac.ref_point, dtype=float).tolist(),
    }
    _check_type("bodies", ac.bodies, list)
    if ac.bodies:
        from ventorum.bodies import validate_body

        for body in ac.bodies:
            validate_body(body)
        data["bodies"] = [dataclasses.asdict(body) for body in ac.bodies]
    # Strict JSON: a non-finite number is written as an object (see _encode_json).
    return json.dumps(_encode_json(data), indent=2, allow_nan=False)


def aircraft_from_json(text: str) -> Aircraft:
    """Deserialise an :class:`Aircraft` from a JSON string.

    The objects ``{"__nonfinite__": "nan" | "inf" | "-inf"}`` become non-finite
    floats again. A bare ``NaN`` or ``Infinity`` (files written before the
    strict encoding) is also read.
    """
    data = json.loads(text, object_hook=_decode_json_object)
    from ventorum.utils.validation import _check_type

    _check_type("aircraft JSON", data, dict)
    if "surfaces" not in data:
        raise ValueError("aircraft JSON requires surfaces.")
    _check_type("surfaces", data["surfaces"], list)
    for i, sd in enumerate(data["surfaces"]):
        _check_type(f"surfaces[{i}]", sd, dict)
        for key in ("semi_span", "sections"):
            if key not in sd:
                raise ValueError(f"surfaces[{i}] requires {key}.")
        _check_type(f"surfaces[{i}].sections", sd["sections"], list)
        for j, section in enumerate(sd["sections"]):
            _check_type(f"surfaces[{i}].sections[{j}]", section, dict)
            for key in ("y_frac", "chord", "airfoil"):
                if key not in section:
                    raise ValueError(f"surfaces[{i}].sections[{j}] requires {key}.")
            _check_type(f"surfaces[{i}].sections[{j}].airfoil", section["airfoil"], dict)
    _reject_boolean_numbers(data.get("ref_point"), "ref_point")
    bodies = []
    body_data = data.get("bodies", [])
    _check_type("bodies", body_data, list)
    if body_data:
        from ventorum.bodies import SlenderBody

        for i, item in enumerate(body_data):
            _check_type(f"bodies[{i}]", item, dict)
            try:
                bodies.append(SlenderBody(**item))
            except TypeError as exc:
                raise InputError(f"Invalid bodies[{i}] in aircraft JSON. {exc}") from exc
    surfaces = []
    for sd in data["surfaces"]:
        _reject_boolean_numbers(sd.get("position"), "position")
        sections = []
        for sec_d in sd["sections"]:
            sections.append(WingSection(
                y_frac=sec_d["y_frac"],
                chord=sec_d["chord"],
                twist=sec_d.get("twist", 0.0),
                x_le=sec_d.get("x_le"),
                z_le=sec_d.get("z_le"),
                airfoil=_airfoil_from_dict(sec_d["airfoil"]),
                shape=_shape_from_json(sec_d.get("shape")),
            ))
        controls = [
            ControlSurface(
                name=cd["name"],
                eta_start=cd["eta_start"],
                eta_end=cd["eta_end"],
                hinge_x_c=cd["hinge_x_c"],
                deflection=cd["deflection"],
                symmetric=cd.get("symmetric", True),
            )
            for cd in sd.get("controls", [])
        ]
        nd_data = sd.get("node_displacements")
        if nd_data is not None:
            eta_data = nd_data.get("eta")
            node_disp = NodeDisplacements(
                le=nd_data["le"],
                te=nd_data["te"],
                eta=eta_data,
            )
        else:
            node_disp = None
        surfaces.append(LiftingSurface(
            name=sd.get("name", "Surface"),
            semi_span=sd["semi_span"],
            sections=sections,
            is_symmetric=sd.get("is_symmetric", True),
            position=np.asarray(sd.get("position", [0, 0, 0])),
            incidence=sd.get("incidence", 0.0),
            sweep_le=sd.get("sweep_le", 0.0),
            dihedral=sd.get("dihedral", 0.0),
            n_panels=sd.get("n_panels", None),
            spacing=sd.get("spacing", None),
            mirror_y=sd.get("mirror_y", False),
            controls=controls,
            node_displacements=node_disp,
        ))
    return Aircraft(
        name=data.get("name", "Aircraft"),
        surfaces=surfaces,
        bodies=bodies,
        S_ref=data.get("S_ref"),
        b_ref=data.get("b_ref"),
        c_ref=data.get("c_ref"),
        ref_point=None if data.get("ref_point") is None else np.asarray(data["ref_point"], dtype=float),
    )
