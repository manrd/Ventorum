# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Section polar tables over Reynolds number and flap deflection.

The viscous coupling needs section data at the local Reynolds number of
each strip and at each flap deflection. This module builds that data
offline: it runs one polar per (Reynolds number, flap deflection) pair
through any section polar source (XFOIL now, the in-house 2D solver
later), stores the results on a grid over (Re, flap deflection, alpha),
and interpolates between the grid nodes with honest gaps.

Interpolation is bilinear in log10(Re) and in flap deflection at fixed
angle of attack. Section data change slowly with log10(Re); the
Reynolds sweeps plotted against a logarithmic Reynolds axis in Abbott
and Von Doenhoff (1959, Theory of Wing Sections, Dover) show this
behaviour. Points that the source did not converge stay NaN, and
queries outside the table range raise an error instead of extrapolating.

The builder calls ``source.polar`` once per grid point. Ventorum-2D uses
its tuned batch plan when available. The default for other sources is
the CPU count minus one. With ``workers=1`` the calls run in series. The XFOIL source
starts one XFOIL process per call, so its calls run in parallel
processes. The provenance in ``source_info`` comes from the public
method ``describe()`` of the source when it has one (feature check,
never a type test).

The flap of every source is the tuple ``(x_hinge, y_hinge,
deflection_deg)``: hinge position as a fraction of the chord [-],
hinge height as a fraction of the local thickness [-] (0 lower
surface, 1 upper surface) and deflection [deg], positive down.

Height axis: the in-house 2D solver adds an optional height axis
``h_over_c`` [-] (height of the section above the ground in chords)
to these tables. When set, stored arrays have four dimensions
(n_Re, n_flap, n_h, n_alpha). The height axis uses linear
interpolation in 1/h because the aerodynamic ground effect from
image singularities scales roughly inversely with the ground height
(Drela, 1989; Wieselsberger, 1921). Free-air tables keep their
three-dimensional shape (n_Re, n_flap, n_alpha) for backward
compatibility.

Lift definitions: in ground effect a section has a pressure (force) lift
and a circulation lift ``2 Gamma / c``, and they differ near a wall
(Coulliette and Plotkin 1996). ``Cl`` holds the lift that the source
reports. The optional array ``Cl_circulation`` holds the circulation lift
when every converged source polar gives it. It is interpolated like ``Cl``.
Ventorum-2D supplies both arrays in free air and in ground effect. Its
``Cl`` is always the pressure lift.

Sources: Drela, M., 1989, XFOIL: An analysis and design system for low
Reynolds number airfoils; Abbott, I. H. and Von Doenhoff, A. E., 1959,
Theory of Wing Sections, Dover; Wieselsberger, C., 1921, Wing resistance
near the ground, NACA TM-77; Coulliette, C. and Plotkin, A., 1996, Aerofoil
ground effect revisited, The Aeronautical Journal 100; bilinear and trilinear interpolation on a
rectangular grid follows the standard multidimensional interpolation
described in Press, W. H. and others, Numerical Recipes, Cambridge
University Press.
"""

from __future__ import annotations

import concurrent.futures
import copy
import hashlib
import inspect
import json
import operator
import os
import re
import threading
import warnings
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ventorum.aero.xfoil_runner import check_flap
from ventorum.core.datatypes import TRUST_RATING_ORDER, TabulatedAirfoil

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ventorum.aero.polar_source import SectionPolarSource


#: First Ventorum-2D solver revision that reports pressure lift in free air.
_FREE_AIR_PRESSURE_REVISION = ("2026-12-12", 1)


def _section_digest(section):
    """Identify the contents of a coordinate file used by a live provider."""
    if isinstance(section, (str, Path)) and Path(section).is_file():
        return hashlib.sha256(Path(section).read_bytes()).digest()
    return None


class _SourcePolar(TabulatedAirfoil):
    """Keep the live provider and its inputs with a section polar.

    Only the provider can repeat a solve. A saved table contains data
    alone. Never infer a provider from the name or the file metadata.
    """

    __slots__ = ("provider", "requested_deg", "inputs", "_file_digest")
    # The subclass adds the source link only. The tables, the lookup and
    # the vectorised interpolation are those of TabulatedAirfoil.
    _same_interpolation = True

    def __post_init__(self):
        # A dataclass replacement can change any coefficient or angle.
        # Only the source can attach the original inputs to the new data.
        self.provider = None

    @classmethod
    def wrap(cls, polar, provider, requested_deg, **inputs):
        """Attach the original request [deg] without changing the source data."""
        result = cls(name=polar.name, alpha=polar.alpha, Cl_data=polar.Cl_data,
                     Cd_data=polar.Cd_data, Cm_data=polar.Cm_data, Re=polar.Re,
                     Cl_circulation_data=polar.Cl_circulation_data, gap_mask=polar.gap_mask,
                     two_solution_rating=getattr(polar, "two_solution_rating", None),
                     h_over_c=getattr(polar, "h_over_c", None))
        result.provider = provider
        result.requested_deg = np.unique(requested_deg)
        result.inputs = inputs
        result._file_digest = _section_digest(inputs.get("section"))
        return result

    def can_extend(self):
        """Return True if the original provider and section are still available."""
        if self.provider is None:
            return False
        if isinstance(self.provider, PolarTable):
            if self.provider._builder is None:
                return False
            inputs, digest = self.provider._builder
        else:
            inputs, digest = self.inputs, self._file_digest
        return digest is None or digest == _section_digest(inputs["section"])

    def clone(self):
        """Copy the polar and keep its provider."""
        if not self.can_extend():
            return super().clone()
        return self.wrap(super().clone(), self.provider, self.requested_deg, **self.inputs)


def _axis(values: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    """Return one finite axis. Keep the input order."""
    axis = np.atleast_1d(np.asarray(values, dtype=float))
    if axis.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {axis.shape}.")
    if axis.size == 0:
        raise ValueError(f"{name} must hold at least one value.")
    if not np.all(np.isfinite(axis)):
        raise ValueError(f"{name} must hold finite values only.")
    return axis


def _as_sorted_axis(values: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    """Return *values* as a float array, strictly ascending and finite."""
    axis = _axis(values, name)
    if np.any(np.diff(axis) <= 0.0):
        raise ValueError(f"{name} must be strictly ascending, got {axis}.")
    return axis


@dataclass(slots=True)
class PolarTable:
    """Section polars tabulated over Reynolds number, flap deflection and height.

    Parameters
    ----------
    Re : np.ndarray
        Reynolds numbers [-], strictly ascending, shape (n_Re,).
    flap_deg : np.ndarray
        Flap deflections [deg], positive down, strictly ascending,
        shape (n_flap,). A single zero entry means the clean airfoil.
    alpha_deg : np.ndarray
        Angles of attack [deg], unique values, shape (n_alpha,).
        The order is kept as built.
    Cl, Cd, Cm : np.ndarray
        Lift, drag and pitching-moment coefficients [-], each of shape
        (n_Re, n_flap, n_alpha) for free air or
        (n_Re, n_flap, n_h, n_alpha) with a height axis. NaN marks a
        point where the source did not converge.
    source_info : dict
        Provenance: source name, section, options and version.
    h_over_c : np.ndarray or None
        Heights above ground in chords [-], strictly ascending,
        shape (n_h,). None indicates free air.
    Cl_circulation : np.ndarray or None
        Circulation lift coefficients ``2 Gamma / (V c)`` [-], the shape
        of ``Cl`` (optional). None means that the table gives no
        circulation lift. ``Cl`` holds the lift that the source reports
        (for Ventorum-2D, the pressure lift at all heights).
    two_solution_rating : np.ndarray or None
        Two-solution trust rating of each (Re, flap, height, alpha) knot,
        the shape of ``Cl`` (optional). Each entry is None or a trust
        rating name (see
        :attr:`ventorum.core.datatypes.TabulatedAirfoil.two_solution_rating`).
        None (default) means that the table has no two-solution flags.
        :meth:`at` gives the worst rating of the table knots that the
        interpolation reads (a corner with a zero weight does not count).

    Notes
    -----
    A table from :func:`build_polar_table` keeps its source and section
    in memory (a live table). The viscous coupling can then request more
    angles from the source (see the viscous coupling chapter of the
    theory manual). ``copy.copy`` and ``copy.deepcopy`` keep this link, as
    a copy of a source polar keeps its provider. A pickled, saved or
    loaded table, and a table made with the constructor, holds data only
    (a fixed table). For a live table, :meth:`at` returns a private
    subclass of :class:`~ventorum.core.datatypes.TabulatedAirfoil` that
    keeps the link. It has the same data and the same interpolation.

    The height axis uses linear interpolation in 1/h because the
    aerodynamic ground effect from image singularities scales roughly
    inversely with the ground height (Drela, 1989; Wieselsberger, 1921).
    """

    Re: np.ndarray
    flap_deg: np.ndarray
    alpha_deg: np.ndarray
    Cl: np.ndarray
    Cd: np.ndarray
    Cm: np.ndarray
    source_info: dict[str, Any] = field(default_factory=dict)
    h_over_c: np.ndarray | None = field(default=None)
    Cl_circulation: np.ndarray | None = field(default=None)
    two_solution_rating: np.ndarray | None = field(default=None)
    _dropped_local: threading.local = field(
        default_factory=threading.local, init=False, repr=False, compare=False
    )
    _builder: tuple[dict, bytes | None] | None = field(default=None, init=False, repr=False, compare=False)

    @property
    def last_dropped(self) -> int:
        """Number of alpha points dropped by the last :meth:`at` call on this thread.

        It is a property, not an argument. A copy or a pickled table starts
        again at 0.
        """
        return int(getattr(self._dropped_local, "value", 0))

    @last_dropped.setter
    def last_dropped(self, value: int) -> None:
        self._dropped_local.value = int(value)

    def __getstate__(self) -> dict[str, Any]:
        # A threading.local cannot be copied or pickled. The state holds the
        # data fields only; __setstate__ makes a new per-thread store.
        return {name: getattr(self, name) for name in self.__dataclass_fields__
                if name not in ("_dropped_local", "_builder")}

    def __setstate__(self, state: dict[str, Any]) -> None:
        for name, value in state.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "_dropped_local", threading.local())
        object.__setattr__(self, "_builder", None)

    def __copy__(self) -> PolarTable:
        # A copy in the same process keeps the live builder, as a copy of
        # a source polar keeps its provider. Only pickle gives a fixed table.
        new = object.__new__(type(self))
        new.__setstate__(self.__getstate__())
        object.__setattr__(new, "_builder", self._builder)
        return new

    def __deepcopy__(self, memo: dict) -> PolarTable:
        new = object.__new__(type(self))
        memo[id(self)] = new
        new.__setstate__(copy.deepcopy(self.__getstate__(), memo))
        # The builder holds the provider and a private copy of the section.
        # Share it: the provider repeats the same solve for both tables.
        object.__setattr__(new, "_builder", self._builder)
        return new

    def __post_init__(self) -> None:
        object.__setattr__(self, "Re", _as_sorted_axis(self.Re, "Re"))
        if np.any(self.Re <= 0.0):
            raise ValueError("Re must hold positive values only.")
        object.__setattr__(
            self, "flap_deg", _as_sorted_axis(self.flap_deg, "flap_deg")
        )
        alpha = _axis(self.alpha_deg, "alpha_deg")
        if np.unique(alpha).size != alpha.size:
            raise ValueError("alpha_deg must hold unique values.")
        object.__setattr__(self, "alpha_deg", alpha)
        if self.h_over_c is not None:
            object.__setattr__(
                self, "h_over_c", _as_sorted_axis(self.h_over_c, "h_over_c")
            )
            if np.any(self.h_over_c <= 0.0):
                raise ValueError("h_over_c must hold positive values only.")
            shape = (self.Re.size, self.flap_deg.size, self.h_over_c.size, alpha.size)
        else:
            shape = (self.Re.size, self.flap_deg.size, alpha.size)
        for name in ("Cl", "Cd", "Cm"):
            arr = np.asarray(getattr(self, name), dtype=float)
            if arr.shape != shape:
                raise ValueError(
                    f"{name} has shape {arr.shape}, expected {shape}."
                )
            object.__setattr__(self, name, arr)
        if self.Cl_circulation is not None:
            arr = np.asarray(self.Cl_circulation, dtype=float)
            if arr.shape != shape:
                raise ValueError(
                    f"Cl_circulation has shape {arr.shape}, expected {shape}."
                )
            object.__setattr__(self, "Cl_circulation", arr)
        if self.two_solution_rating is not None:
            ratings = np.asarray(self.two_solution_rating, dtype=object)
            if ratings.shape != shape:
                raise ValueError(
                    f"two_solution_rating has shape {ratings.shape}, expected {shape}."
                )
            for value in ratings.ravel():
                if value is not None and value not in TRUST_RATING_ORDER:
                    raise ValueError(
                        f"two_solution_rating value {value!r} is not one of {TRUST_RATING_ORDER}."
                    )
            object.__setattr__(self, "two_solution_rating", ratings)
        object.__setattr__(self, "source_info", _plain_metadata(dict(self.source_info)))

    def coverage(self) -> np.ndarray:
        """Return the converged fraction of alpha points.

        Returns
        -------
        np.ndarray
            Fraction of converged (non-NaN lift) alpha points [-],
            shape (n_Re, n_flap) for free air or (n_Re, n_flap, n_h)
            with a height axis.
        """
        return np.mean(np.isfinite(self.Cl), axis=-1)

    def at(
        self, Re: float, flap_deg: float, h_over_c: float | None = None
    ) -> TabulatedAirfoil:
        """Interpolate the table at one operating point.

        The interpolation is bilinear in log10(Re) and in flap
        deflection at each angle of attack for free air, and trilinear
        with linear interpolation in 1/h when a height axis is present.
        Ground influence scales roughly with 1/h. The interpolation in
        height is therefore linear in 1/h. An alpha point is dropped
        when any table value used for it is NaN. The dropped count is
        stored in :attr:`last_dropped` and in the polar name. The polar
        bridges a dropped point between two kept points by its
        interpolation; its gap mask
        (:attr:`ventorum.core.datatypes.TabulatedAirfoil.gap_mask`) marks
        each such interval. Dropped points below the first or above the
        last kept point mark no interval.

        Parameters
        ----------
        Re : float
            Reynolds number [-]. Must lie inside the table range.
        flap_deg : float
            Flap deflection [deg], positive down. Must lie inside the
            table range.
        h_over_c : float or None
            Height above ground in chords [-]. Required if the table
            holds a height axis. Must be None for a free-air table.

        Returns
        -------
        TabulatedAirfoil
            The interpolated polar. Angles are [rad]. Its ``Re`` field
            holds the query Reynolds number [-]. When the table has
            ``Cl_circulation``, the polar has ``Cl_circulation_data``
            with the same interpolation, and an angle with a NaN
            circulation lift is also dropped. Its ``gap_mask`` marks the
            intervals that bridge a dropped point, or is None when no
            interval does. Its ``h_over_c`` is the query height, or None
            for a free-air table.

        Raises
        ------
        ValueError
            If the query lies outside the table range, or if ``h_over_c``
            is missing for a table with a height axis, or given for a
            free-air table, or if only one finite angle remains. An empty
            slice returns an empty polar. No extrapolation is done.
        """
        polar, dropped = self._at_with_dropped(Re, flap_deg, h_over_c=h_over_c)
        self._dropped_local.value = dropped
        if self._builder is not None:
            return _SourcePolar.wrap(polar, self, self.alpha_deg, Re=Re, flap_deg=flap_deg, h_over_c=h_over_c)
        return polar

    def _extend(self, angles_deg: np.ndarray) -> PolarTable:
        """Compute more angles [deg] on the same grid. Keep the original finite rows."""
        extra = build_polar_table(**self._builder[0], Re_values=self.Re, flap_deg=self.flap_deg,
                                  h_over_c=self.h_over_c, alpha_deg=angles_deg)
        angles = np.union1d(self.alpha_deg, angles_deg)
        old = np.searchsorted(angles, self.alpha_deg)
        new = np.searchsorted(angles, angles_deg)
        valid = np.isfinite(self.Cl) & np.isfinite(self.Cd) & np.isfinite(self.Cm)
        if self.Cl_circulation is not None:
            valid &= np.isfinite(self.Cl_circulation)

        def merge(before, after):
            values = np.full((*before.shape[:-1], len(angles)), np.nan)
            if after is not None:
                values[..., new] = after
            values[..., old] = np.where(valid, before, values[..., old])
            return values

        def merge_ratings(before, after):
            if before is None and after is None:
                return None
            prefix = self.Cl.shape[:-1]
            values = np.full((*prefix, len(angles)), None, dtype=object)
            if after is not None:
                values[..., new] = after
            if before is not None:
                values[..., old] = np.where(valid, before, values[..., old])
            return values

        return PolarTable(
            self.Re, self.flap_deg, angles, merge(self.Cl, extra.Cl), merge(self.Cd, extra.Cd),
            merge(self.Cm, extra.Cm), self.source_info, self.h_over_c,
            None if self.Cl_circulation is None else merge(self.Cl_circulation, extra.Cl_circulation),
            merge_ratings(self.two_solution_rating, extra.two_solution_rating),
        )

    def _at_with_dropped(
        self, Re: float, flap_deg: float, h_over_c: float | None = None
    ) -> tuple[TabulatedAirfoil, int]:
        """Interpolate the table at one operating point and return ``(polar, dropped)``."""
        query_re = float(Re)
        query_flap = float(flap_deg)
        if not np.isfinite(query_re) or not np.isfinite(query_flap):
            raise ValueError("The query (Re, flap_deg) must be finite.")
        i_re, weight_re = _bracket(self.Re, query_re, "Re", use_log=True)
        j_flap, weight_flap = _bracket(self.flap_deg, query_flap, "flap_deg")

        if self.h_over_c is None:
            if h_over_c is not None:
                raise ValueError(
                    "This polar table has no height axis (free air only)."
                )
            rows = (
                (0, 0, i_re[0], j_flap[0]),
                (0, 1, i_re[0], j_flap[1]),
                (1, 0, i_re[1], j_flap[0]),
                (1, 1, i_re[1], j_flap[1]),
            )
            used_rows = {
                (di, dj)
                for di, dj, _, _ in rows
                if (di == 0 or weight_re > 0.0)
                and (dj == 0 or weight_flap > 0.0)
                and (di == 1 or weight_re < 1.0)
                and (dj == 1 or weight_flap < 1.0)
            }
            ok = np.ones(self.alpha_deg.size, dtype=bool)
            ratings = (np.full(self.alpha_deg.size, None, dtype=object)
                       if self.two_solution_rating is not None else None)
            for di, dj, ii, jj in rows:
                if (di, dj) not in used_rows:
                    continue
                ok &= (
                    np.isfinite(self.Cl[ii, jj, :])
                    & np.isfinite(self.Cd[ii, jj, :])
                    & np.isfinite(self.Cm[ii, jj, :])
                )
                if self.Cl_circulation is not None:
                    ok &= np.isfinite(self.Cl_circulation[ii, jj, :])
                if ratings is not None:
                    _merge_worst_rating(ratings, self.two_solution_rating[ii, jj, :])
            cl = _bilinear(self.Cl, i_re, j_flap, weight_re, weight_flap)
            cd = _bilinear(self.Cd, i_re, j_flap, weight_re, weight_flap)
            cm = _bilinear(self.Cm, i_re, j_flap, weight_re, weight_flap)
            cl_circ = (
                None
                if self.Cl_circulation is None
                else _bilinear(self.Cl_circulation, i_re, j_flap, weight_re, weight_flap)
            )
            name_suffix = ""
        else:
            if h_over_c is None:
                raise ValueError(
                    "h_over_c is required for a polar table with a height axis."
                )
            query_h = float(h_over_c)
            if not np.isfinite(query_h):
                raise ValueError("The query h_over_c must be finite.")
            k_h, weight_h = _bracket(
                self.h_over_c, query_h, "h_over_c", use_inv=True
            )
            rows_3d = tuple(
                (di, dj, dk, i_re[di], j_flap[dj], k_h[dk])
                for di in (0, 1)
                for dj in (0, 1)
                for dk in (0, 1)
            )
            used_3d = {
                (di, dj, dk)
                for di, dj, dk, _, _, _ in rows_3d
                if (di == 0 or weight_re > 0.0)
                and (dj == 0 or weight_flap > 0.0)
                and (dk == 0 or weight_h > 0.0)
                and (di == 1 or weight_re < 1.0)
                and (dj == 1 or weight_flap < 1.0)
                and (dk == 1 or weight_h < 1.0)
            }
            ok = np.ones(self.alpha_deg.size, dtype=bool)
            ratings = (np.full(self.alpha_deg.size, None, dtype=object)
                       if self.two_solution_rating is not None else None)
            for di, dj, dk, ii, jj, kk in rows_3d:
                if (di, dj, dk) not in used_3d:
                    continue
                ok &= (
                    np.isfinite(self.Cl[ii, jj, kk, :])
                    & np.isfinite(self.Cd[ii, jj, kk, :])
                    & np.isfinite(self.Cm[ii, jj, kk, :])
                )
                if self.Cl_circulation is not None:
                    ok &= np.isfinite(self.Cl_circulation[ii, jj, kk, :])
                if ratings is not None:
                    _merge_worst_rating(ratings, self.two_solution_rating[ii, jj, kk, :])
            cl = _trilinear(
                self.Cl, i_re, j_flap, k_h, weight_re, weight_flap, weight_h
            )
            cd = _trilinear(
                self.Cd, i_re, j_flap, k_h, weight_re, weight_flap, weight_h
            )
            cm = _trilinear(
                self.Cm, i_re, j_flap, k_h, weight_re, weight_flap, weight_h
            )
            cl_circ = (
                None
                if self.Cl_circulation is None
                else _trilinear(
                    self.Cl_circulation, i_re, j_flap, k_h, weight_re, weight_flap, weight_h
                )
            )
            name_suffix = f", h={query_h:.6g}"

        keep = np.flatnonzero(ok)
        dropped = int(self.alpha_deg.size - keep.size)
        name = (
            f"table(Re={query_re:.6g}, flap={query_flap:.6g} deg{name_suffix}, "
            f"{dropped} of {self.alpha_deg.size} alpha dropped)"
        )
        if keep.size == 1:
            raise ValueError(f"{name}: need at least 2 finite angles for interpolation.")
        # An interval between two kept angles that holds a dropped (NaN)
        # angle bridges a gap: its values come from the interpolation of the
        # polar across the gap, not from a solution of the source. The gap
        # mask of TabulatedAirfoil is per interval of the sorted table, and
        # the alpha axis can be in any order, so the mask uses the sorted axis.
        bridged = np.diff(np.flatnonzero(ok[np.argsort(self.alpha_deg, kind="stable")])) > 1
        rating_keep = None
        if ratings is not None:
            chosen = np.asarray([ratings[i] for i in keep], dtype=object)
            if any(value is not None for value in chosen):
                rating_keep = chosen
        return (
            TabulatedAirfoil(
                name=name,
                alpha=np.radians(self.alpha_deg[keep]),
                Cl_data=np.asarray(cl[keep], dtype=float),
                Cd_data=np.asarray(cd[keep], dtype=float),
                Cm_data=np.asarray(cm[keep], dtype=float),
                Re=query_re,
                Cl_circulation_data=(
                    None if cl_circ is None else np.asarray(cl_circ[keep], dtype=float)
                ),
                gap_mask=bridged if bool(np.any(bridged)) else None,
                two_solution_rating=rating_keep,
                h_over_c=None if self.h_over_c is None else query_h,
            ),
            dropped,
        )

    def to_npz(self, path: str | Path) -> Path:
        """Store the table in a numpy ``.npz`` file (no pickle).

        The array ``Cl_circulation`` is stored only when the table has it,
        so a table without it gives the same file as before. The array
        ``two_solution_rating`` is stored only when the table has it, as a
        string array with an empty string for None.

        Parameters
        ----------
        path : str or Path
            Output file path.

        Returns
        -------
        Path
            The file written.

        Raises
        ------
        ValueError
            If ``source_info`` is not JSON serialisable.
        """
        try:
            info_text = json.dumps(self.source_info)
        except TypeError as exc:
            raise ValueError(
                "source_info must be JSON serialisable."
            ) from exc
        out = Path(path)
        save_dict: dict[str, Any] = {
            "Re": np.asarray(self.Re, dtype=float),
            "flap_deg": np.asarray(self.flap_deg, dtype=float),
            "alpha_deg": np.asarray(self.alpha_deg, dtype=float),
            "Cl": np.asarray(self.Cl, dtype=float),
            "Cd": np.asarray(self.Cd, dtype=float),
            "Cm": np.asarray(self.Cm, dtype=float),
            "source_info": np.asarray(info_text),
        }
        if self.h_over_c is not None:
            save_dict["h_over_c"] = np.asarray(self.h_over_c, dtype=float)
        if self.Cl_circulation is not None:
            save_dict["Cl_circulation"] = np.asarray(self.Cl_circulation, dtype=float)
        if self.two_solution_rating is not None:
            values = np.asarray(self.two_solution_rating, dtype=object)
            save_dict["two_solution_rating"] = np.asarray(
                ["" if v is None else str(v) for v in values.ravel()], dtype=str
            ).reshape(values.shape)
        np.savez(out, **save_dict)
        return out if str(out).endswith(".npz") else Path(str(out) + ".npz")

    @classmethod
    def from_npz(cls, path: str | Path) -> PolarTable:
        """Read a table stored by :meth:`to_npz`.

        A file without ``Cl_circulation`` (for example a file of an older
        version) gives a table without circulation lift. A file without
        ``two_solution_rating`` gives a table without two-solution flags
        (``two_solution_rating`` is None).

        Parameters
        ----------
        path : str or Path
            Input file path.

        Returns
        -------
        PolarTable
            The stored table.

        Warns
        -----
        UserWarning
            If an old Ventorum-2D free-air table stores circulation lift
            in Cl. The reader keeps the stored coefficients.

        Raises
        ------
        ValueError
            If a required array is missing or the stored data is not
            a valid table.
        """
        try:
            table = cls._read_npz(path)
        except (OSError, EOFError, TypeError, ValueError, zipfile.BadZipFile, zlib.error) as exc:
            raise ValueError(f"Cannot read polar table {path}: {exc}.") from exc
        info = table.source_info
        if (table.h_over_c is None and table.Cl_circulation is None
                and info.get("source") == "Ventorum2DPolarSource"):
            # The version string also contains the package version and a fingerprint.
            match = re.search(r"\bsolver revision (\d{4}-\d{2}-\d{2})\.(\d+)(?:,|$)", str(info.get("version")))
            if match and (match[1], int(match[2])) < _FREE_AIR_PRESSURE_REVISION:
                warnings.warn(
                    f"This free-air table from Ventorum-2D solver revision {match[1]}.{match[2]} "
                    "stores circulation lift in Cl. Rebuild the table to use pressure lift in Cl.",
                    UserWarning, stacklevel=2,
                )
        return table

    @classmethod
    def _read_npz(cls, path: str | Path) -> PolarTable:
        """Read the archive and validate its contents before closing it."""
        stored = np.load(path, allow_pickle=False)
        if not isinstance(stored, np.lib.npyio.NpzFile):
            raise ValueError("Expected an npz archive.")
        with stored:
            keys = set(stored.files)
            missing = {
                "Re",
                "flap_deg",
                "alpha_deg",
                "Cl",
                "Cd",
                "Cm",
                "source_info",
            } - keys
            if missing:
                raise ValueError(f"Missing arrays {sorted(missing)}.")
            try:
                info = json.loads(str(stored["source_info"]))
            except (ValueError, TypeError) as exc:
                raise ValueError("Unreadable source_info.") from exc
            if not isinstance(info, dict):
                raise ValueError("source_info must be a JSON object.")
            h_over_c = (
                np.asarray(stored["h_over_c"], dtype=float)
                if "h_over_c" in keys
                else None
            )
            cl_circ = (
                np.asarray(stored["Cl_circulation"], dtype=float)
                if "Cl_circulation" in keys
                else None
            )
            rating = None
            if "two_solution_rating" in keys:
                raw = np.asarray(stored["two_solution_rating"])
                rating = np.full(raw.shape, None, dtype=object)
                for index, value in np.ndenumerate(raw):
                    text = str(value)
                    if text:
                        rating[index] = text
            return cls(
                Re=np.asarray(stored["Re"], dtype=float),
                flap_deg=np.asarray(stored["flap_deg"], dtype=float),
                alpha_deg=np.asarray(stored["alpha_deg"], dtype=float),
                Cl=np.asarray(stored["Cl"], dtype=float),
                Cd=np.asarray(stored["Cd"], dtype=float),
                Cm=np.asarray(stored["Cm"], dtype=float),
                source_info=info,
                h_over_c=h_over_c,
                Cl_circulation=cl_circ,
                two_solution_rating=rating,
            )


def _plain_metadata(value: Any) -> Any:
    """Convert numpy values and tuples to the plain types of JSON."""
    if isinstance(value, dict):
        return {key: _plain_metadata(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_metadata(item) for item in value]
    if isinstance(value, np.ndarray):
        return _plain_metadata(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def _bracket(
    axis: np.ndarray,
    query: float,
    name: str,
    *,
    use_log: bool = False,
    use_inv: bool = False,
) -> tuple[tuple[int, int], float]:
    """Locate the cell of *axis* that holds *query* and its weight.

    Parameters
    ----------
    axis : np.ndarray
        Strictly ascending axis values.
    query : float
        Query value in axis units.
    name : str
        Axis name used in the error message.
    use_log : bool
        Interpolate in log10 of the axis (Reynolds number [-]).
    use_inv : bool
        Interpolate linearly in 1 / axis (ground height ratio [-]).

    Returns
    -------
    (int, int)
        Lower and upper node indices (equal on a single-point axis).
    float
        Weight of the upper node in [0, 1].

    Raises
    ------
    ValueError
        If *query* lies outside the axis range.
    """
    lo, hi = float(axis[0]), float(axis[-1])
    slack = 1e-12 * max(1.0, abs(lo), abs(hi))
    if query < lo - slack or query > hi + slack:
        raise ValueError(
            f"{name}={query:g} lies outside the table range [{lo:g}, {hi:g}]."
        )
    query = min(max(query, lo), hi)
    if axis.size == 1:
        return (0, 0), 0.0
    if use_inv:
        upper = int(np.searchsorted(axis, query, side="right")) - 1
        upper = min(max(upper, 0), axis.size - 2)
        lower = upper
        upper = lower + 1
        inv_low = 1.0 / float(axis[lower])
        inv_high = 1.0 / float(axis[upper])
        inv_query = 1.0 / float(query)
        span = inv_high - inv_low
        weight = 0.0 if span == 0.0 else (inv_query - inv_low) / span
        return (lower, upper), min(max(weight, 0.0), 1.0)
    if use_log:
        scaled = np.log10(axis)
        value = float(np.log10(query))
    else:
        scaled = axis
        value = query
    upper = int(np.searchsorted(scaled, value, side="right")) - 1
    upper = min(max(upper, 0), axis.size - 2)
    lower = upper
    upper = lower + 1
    span = float(scaled[upper] - scaled[lower])
    weight = 0.0 if span == 0.0 else (value - float(scaled[lower])) / span
    return (lower, upper), min(max(weight, 0.0), 1.0)


def _merge_worst_rating(target: np.ndarray, values: np.ndarray) -> None:
    """Keep the worst non-None trust rating of *values* at each index of *target* (object arrays)."""
    for i, value in enumerate(values):
        if value is None:
            continue
        current = target[i]
        if current is None or TRUST_RATING_ORDER.index(str(value)) < TRUST_RATING_ORDER.index(str(current)):
            target[i] = str(value)


def _place_ratings(polar: TabulatedAirfoil | None, alpha_rad: np.ndarray,
                   tolerance_rad: float) -> np.ndarray:
    """Map the two-solution rating of one source polar onto the requested alpha grid.

    The rule is the one of :func:`_place_on_grid`: a requested angle takes
    the rating of the nearest tabulated source angle within *tolerance_rad*,
    otherwise None. A source polar without ratings gives an all-None row.
    """
    out = np.full(alpha_rad.shape, None, dtype=object)
    if polar is None or getattr(polar, "two_solution_rating", None) is None:
        return out
    tab_alpha = polar.tables()[0]
    ratings = polar._prepared_two_solution
    if ratings is None or tab_alpha.size == 0:
        return out
    gap = np.abs(tab_alpha.reshape(-1, 1) - alpha_rad.reshape(1, -1))
    nearest = np.argmin(gap, axis=0)
    distance = gap[nearest, np.arange(alpha_rad.size)]
    hit = distance <= tolerance_rad
    out[hit] = ratings[nearest[hit]]
    return out


def _bilinear(
    values: np.ndarray,
    i_re: tuple[int, int],
    j_flap: tuple[int, int],
    weight_re: float,
    weight_flap: float,
) -> np.ndarray:
    """Blend one table corner block to the query point.

    Parameters
    ----------
    values : np.ndarray
        Table array of shape (n_Re, n_flap, n_alpha) [-].
    i_re : (int, int)
        Lower and upper Reynolds indices.
    j_flap : (int, int)
        Lower and upper flap indices.
    weight_re, weight_flap : float
        Upper-node weights in [0, 1].

    Returns
    -------
    np.ndarray
        Blended values [-], shape (n_alpha,). A zero weight skips its
        corner, so NaN in an unused corner never spreads.
    """

    def blend(low: np.ndarray, high: np.ndarray, weight: float) -> np.ndarray:
        if weight <= 0.0:
            return low
        if weight >= 1.0:
            return high
        return (1.0 - weight) * low + weight * high

    low_re = blend(values[i_re[0], j_flap[0], :], values[i_re[0], j_flap[1], :], weight_flap)
    high_re = blend(values[i_re[1], j_flap[0], :], values[i_re[1], j_flap[1], :], weight_flap)
    return blend(low_re, high_re, weight_re)


def _trilinear(
    values: np.ndarray,
    i_re: tuple[int, int],
    j_flap: tuple[int, int],
    k_h: tuple[int, int],
    weight_re: float,
    weight_flap: float,
    weight_h: float,
) -> np.ndarray:
    """Blend one table block across Reynolds, flap, and height.

    Parameters
    ----------
    values : np.ndarray
        Table array of shape (n_Re, n_flap, n_h, n_alpha) [-].
    i_re : (int, int)
        Lower and upper Reynolds indices.
    j_flap : (int, int)
        Lower and upper flap indices.
    k_h : (int, int)
        Lower and upper height indices.
    weight_re, weight_flap, weight_h : float
        Upper-node weights in [0, 1].

    Returns
    -------
    np.ndarray
        Blended values [-], shape (n_alpha,). A zero weight skips its
        corner, so NaN in an unused corner never spreads.
    """

    def blend(low: np.ndarray, high: np.ndarray, weight: float) -> np.ndarray:
        if weight <= 0.0:
            return low
        if weight >= 1.0:
            return high
        return (1.0 - weight) * low + weight * high

    c00 = blend(
        values[i_re[0], j_flap[0], k_h[0], :],
        values[i_re[0], j_flap[0], k_h[1], :],
        weight_h,
    )
    c01 = blend(
        values[i_re[0], j_flap[1], k_h[0], :],
        values[i_re[0], j_flap[1], k_h[1], :],
        weight_h,
    )
    low_re = blend(c00, c01, weight_flap)

    c10 = blend(
        values[i_re[1], j_flap[0], k_h[0], :],
        values[i_re[1], j_flap[0], k_h[1], :],
        weight_h,
    )
    c11 = blend(
        values[i_re[1], j_flap[1], k_h[0], :],
        values[i_re[1], j_flap[1], k_h[1], :],
        weight_h,
    )
    high_re = blend(c10, c11, weight_flap)

    return blend(low_re, high_re, weight_re)


def _flap_argument(
    deflection_deg: float, x_hinge: float | None, y_hinge: float
) -> tuple[float, float, float] | None:
    """Build the source flap tuple for one deflection.

    Parameters
    ----------
    deflection_deg : float
        Flap deflection [deg], positive down.
    x_hinge : float or None
        Hinge chordwise position, fraction of chord [-].
    y_hinge : float
        Hinge height, fraction of the local thickness [-] (0 lower
        surface, 1 upper surface).

    Returns
    -------
    tuple or None
        ``(x_hinge, y_hinge, deflection_deg)`` or None for a zero
        deflection, which runs the clean airfoil.

    Raises
    ------
    ValueError
        If the deflection is not zero but no hinge is given, or if the
        flap tuple is not valid (see
        :func:`ventorum.aero.xfoil_runner.check_flap`).
    """
    if deflection_deg == 0.0:
        return None
    if x_hinge is None:
        raise ValueError(
            "x_hinge is required for a nonzero flap deflection."
        )
    return check_flap((x_hinge, y_hinge, deflection_deg))


def _source_failed_as_gap(error: BaseException) -> bool:
    """Report whether *error* means the source did not converge.

    Parameters
    ----------
    error : BaseException
        Error raised by the source.

    Returns
    -------
    bool
        True for a convergence RuntimeError, which becomes a NaN gap.
        Any other error propagates to the caller.
    """
    # The XFOIL log can mention convergence settings even when the run
    # failed to open the output file. Check only the runner diagnostic.
    message = str(error).partition("\nXFOIL Output:")[0]
    return isinstance(error, RuntimeError) and "converg" in message.lower()


def _place_on_grid(
    polar: TabulatedAirfoil | None,
    alpha_rad: np.ndarray,
    tolerance_rad: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map one source polar onto the requested alpha grid.

    Only computed points are stored: a requested angle takes the value
    of the nearest tabulated source point within *tolerance_rad*,
    otherwise NaN. Source points (converged or NaN) are never
    interpolated across a gap.

    Parameters
    ----------
    polar : TabulatedAirfoil or None
        The source polar, or None for a fully failed pair.
    alpha_rad : np.ndarray
        Requested angles [rad].
    tolerance_rad : float
        Largest accepted distance to a tabulated point [rad].

    Returns
    -------
    np.ndarray, np.ndarray, np.ndarray
        Cl, Cd, Cm rows [-] on the requested grid (NaN for gaps).
    """
    cl = np.full(alpha_rad.shape, np.nan)
    cd = np.full(alpha_rad.shape, np.nan)
    cm = np.full(alpha_rad.shape, np.nan)
    if polar is None:
        return cl, cd, cm
    tab_alpha, tab_cl, tab_cd, tab_cm = polar.tables()
    if tab_alpha.size == 0:
        return cl, cd, cm
    if tab_cm is None:
        tab_cm = np.zeros_like(tab_cl)
    gap = np.abs(tab_alpha.reshape(-1, 1) - alpha_rad.reshape(1, -1))
    nearest = np.argmin(gap, axis=0)
    distance = gap[nearest, np.arange(alpha_rad.size)]
    hit = distance <= tolerance_rad
    cl[hit] = np.asarray(tab_cl, dtype=float)[nearest[hit]]
    cd[hit] = np.asarray(tab_cd, dtype=float)[nearest[hit]]
    cm[hit] = np.asarray(tab_cm, dtype=float)[nearest[hit]]
    return cl, cd, cm


def _place_circulation(
    polar: TabulatedAirfoil | None,
    alpha_rad: np.ndarray,
    tolerance_rad: float,
) -> np.ndarray | None:
    """Map the circulation lift of one source polar onto the requested alpha grid.

    The rule is the one of :func:`_place_on_grid`.

    Parameters
    ----------
    polar : TabulatedAirfoil or None
        The source polar, or None for a fully failed pair.
    alpha_rad : np.ndarray
        Requested angles [rad].
    tolerance_rad : float
        Largest accepted distance to a tabulated point [rad].

    Returns
    -------
    np.ndarray or None
        Circulation lift row [-] on the requested grid (NaN for gaps), or
        None when the polar has no circulation lift data. A failed pair
        (None) gives a NaN row.
    """
    if polar is None:
        return np.full(alpha_rad.shape, np.nan)
    if polar.Cl_circulation_data is None:
        return None
    probe = TabulatedAirfoil(
        name=polar.name,
        alpha=polar.alpha,
        Cl_data=polar.Cl_circulation_data,
        Cd_data=polar.Cd_data,
        Cm_data=polar.Cm_data,
    )
    row, _, _ = _place_on_grid(probe, alpha_rad, tolerance_rad)
    return row


def source_supports_ground(source: Any) -> bool:
    """Report whether *source* supports ground effect (feature check).

    Parameters
    ----------
    source : object
        Section polar provider.

    Returns
    -------
    bool
        True when the source has ``supports_ground = True`` or its
        ``polar`` method takes a ``height`` keyword [-] (height above the
        ground in chords).
    """
    if getattr(source, "supports_ground", False):
        return True
    polar_fn = getattr(source, "polar", None)
    if not callable(polar_fn):
        return False
    try:
        sig = inspect.signature(polar_fn)
        return "height" in sig.parameters
    except (TypeError, ValueError):
        return False


def build_polar_table(
    source: SectionPolarSource,
    section: str | Path | np.ndarray,
    Re_values: Sequence[float] | np.ndarray,
    alpha_deg: Sequence[float] | np.ndarray,
    flap_deg: Sequence[float] | np.ndarray = (0.0,),
    x_hinge: float | None = None,
    y_hinge: float = 0.5,
    h_over_c: Sequence[float] | np.ndarray | None = None,
    workers: int | None = None,
) -> PolarTable:
    """Build a polar table over Reynolds number, flap deflection and height.

    One ``source.polar`` call runs per grid point: (Re, flap) for free
    air or (Re, flap, height) when a height axis is requested. The calls
    run in a pool of threads (see *workers*). The XFOIL source starts
    a separate process for each sweep leg on a cache miss.
    A case that fails to converge becomes a NaN slice; any other error
    stops the build. A source angle must match within 1e-6 deg (absolute).
    An absent angle, including every angle of an empty polar, becomes NaN.

    Parameters
    ----------
    source : SectionPolarSource
        Section polar provider, for example XFOIL or Ventorum-2D.
    section : str, Path or np.ndarray
        A NACA name, the path of a coordinate file for a source that
        supports it, or points (N, 2) in Selig order [any length unit].
    Re_values : sequence of float
        Reynolds numbers [-], at least one positive value. Sorted
        ascending in the table.
    alpha_deg : sequence of float
        Angles of attack [deg], at least one unique value.
    flap_deg : sequence of float
        Flap deflections [deg], positive down. The default (0.0,)
        builds the clean airfoil.
    x_hinge : float or None
        Hinge chordwise position, fraction of chord [-]. Required for
        a nonzero deflection.
    y_hinge : float
        Hinge height, fraction of the local thickness [-] (0 lower
        surface, 1 upper surface). Default 0.5.
    h_over_c : sequence of float or None
        Heights above ground in chords [-], strictly positive. None
        builds a free-air table.
    workers : int or None
        Number of threads that call the source. With None, Ventorum-2D
        uses its tuned batch plan. Other sources and untuned tables use
        the CPU count minus one (at least 1). The automatic Ventorum-2D
        plan also respects the process CPU budget. Set 1 for serial calls.

    Returns
    -------
    PolarTable
        The built table, with NaN where the source did not converge.
        ``Cl_circulation`` is set when every converged source polar
        gives the circulation lift (as Ventorum-2D does in free air
        and in ground effect), else it is None.
        ``source_info`` holds the source name, the section, the options
        (the options of ``source.describe()`` when the source has that
        method, plus ``x_hinge``, ``y_hinge`` and ``h_over_c``) and the
        source version (``"unknown"`` without ``describe()``).

    Raises
    ------
    ValueError
        If a grid axis is invalid or the source does not support the
        requested ground effect.
    TypeError
        If the source returns a value other than a TabulatedAirfoil.
    """
    res = _axis(Re_values, "Re_values")
    if np.any(res <= 0.0):
        raise ValueError("Re_values must hold positive values only.")
    if np.unique(res).size != res.size:
        raise ValueError("Re_values must hold unique values.")
    requested_flap = _axis(flap_deg, "flap_deg")
    if np.unique(requested_flap).size != requested_flap.size:
        raise ValueError("flap_deg must hold unique values.")
    requested_alpha = _axis(alpha_deg, "alpha_deg")
    if np.unique(requested_alpha).size != requested_alpha.size:
        raise ValueError("alpha_deg must hold unique values.")
    if workers is not None:
        workers = operator.index(workers)
        if workers < 1:
            raise ValueError(f"workers must be at least 1, got {workers}.")

    if h_over_c is not None:
        if not source_supports_ground(source):
            raise ValueError(
                f"Source {type(source).__name__} does not support ground effect."
            )
        h_sorted: np.ndarray | None = _as_sorted_axis(h_over_c, "h_over_c")
        if np.any(h_sorted <= 0.0):
            raise ValueError("h_over_c must hold positive values only.")
    else:
        h_sorted = None

    order_re = np.argsort(res, kind="stable")
    res = res[order_re]
    flap_sorted = np.sort(requested_flap)
    alpha_rad = np.radians(requested_alpha)
    tolerance_rad = float(np.radians(1e-6))

    if h_sorted is None:
        grid_items = [
            (i_re, j_flap, None, float(re), float(flap), None)
            for i_re, re in enumerate(res)
            for j_flap, flap in enumerate(flap_sorted)
        ]
    else:
        grid_items = [
            (i_re, j_flap, k_h, float(re), float(flap), float(h))
            for i_re, re in enumerate(res)
            for j_flap, flap in enumerate(flap_sorted)
            for k_h, h in enumerate(h_sorted)
        ]
    flaps = [
        _flap_argument(flap, x_hinge, float(y_hinge))
        for _, _, _, _, flap, _ in grid_items
    ]
    polars = _run_cases(
        source, section, requested_alpha, grid_items, flaps, workers
    )

    any_rated = any(p is not None and getattr(p, "two_solution_rating", None) is not None for p in polars)
    if h_sorted is None:
        n_re, n_flap, n_alpha = res.size, flap_sorted.size, requested_alpha.size
        cl = np.full((n_re, n_flap, n_alpha), np.nan)
        cd = np.full((n_re, n_flap, n_alpha), np.nan)
        cm = np.full((n_re, n_flap, n_alpha), np.nan)
        rating = np.full((n_re, n_flap, n_alpha), None, dtype=object) if any_rated else None
        for (i_re, j_flap, _, _, _, _), polar in zip(grid_items, polars):
            row_cl, row_cd, row_cm = _place_on_grid(polar, alpha_rad, tolerance_rad)
            cl[i_re, j_flap, :] = row_cl
            cd[i_re, j_flap, :] = row_cd
            cm[i_re, j_flap, :] = row_cm
            if rating is not None:
                rating[i_re, j_flap, :] = _place_ratings(polar, alpha_rad, tolerance_rad)
        cl_circ = _circulation_grid(
            polars, [g[:2] for g in grid_items], cl.shape, alpha_rad, tolerance_rad
        )
    else:
        n_re, n_flap, n_h, n_alpha = (
            res.size,
            flap_sorted.size,
            h_sorted.size,
            requested_alpha.size,
        )
        cl = np.full((n_re, n_flap, n_h, n_alpha), np.nan)
        cd = np.full((n_re, n_flap, n_h, n_alpha), np.nan)
        cm = np.full((n_re, n_flap, n_h, n_alpha), np.nan)
        rating = np.full((n_re, n_flap, n_h, n_alpha), None, dtype=object) if any_rated else None
        for (i_re, j_flap, k_h, _, _, _), polar in zip(grid_items, polars):
            row_cl, row_cd, row_cm = _place_on_grid(polar, alpha_rad, tolerance_rad)
            cl[i_re, j_flap, k_h, :] = row_cl
            cd[i_re, j_flap, k_h, :] = row_cd
            cm[i_re, j_flap, k_h, :] = row_cm
            if rating is not None:
                rating[i_re, j_flap, k_h, :] = _place_ratings(polar, alpha_rad, tolerance_rad)
        cl_circ = _circulation_grid(
            polars, [g[:3] for g in grid_items], cl.shape, alpha_rad, tolerance_rad
        )
    if rating is not None and not any(value is not None for value in rating.ravel()):
        rating = None

    described = _describe_source(source)
    opts: dict[str, Any] = dict(described.get("options", {}))
    opts["x_hinge"] = x_hinge
    opts["y_hinge"] = float(y_hinge)
    if h_sorted is not None:
        opts["h_over_c"] = [float(v) for v in h_sorted]
    info: dict[str, Any] = {
        "source": str(described.get("source", type(source).__name__)),
        "section": str(section) if isinstance(section, (str, Path)) else "coordinates",
        "options": opts,
        "version": str(described.get("version", "unknown")),
    }
    table = PolarTable(
        Re=res,
        flap_deg=flap_sorted,
        alpha_deg=requested_alpha,
        Cl=cl,
        Cd=cd,
        Cm=cm,
        source_info=info,
        h_over_c=h_sorted,
        Cl_circulation=cl_circ,
        two_solution_rating=rating,
    )
    inputs = dict(source=source, section=copy.deepcopy(section), x_hinge=x_hinge,
                  y_hinge=y_hinge, workers=workers)
    table._builder = inputs, _section_digest(section)
    return table


def _circulation_grid(
    polars: list[TabulatedAirfoil | None],
    indices: list[tuple],
    shape: tuple[int, ...],
    alpha_rad: np.ndarray,
    tolerance_rad: float,
) -> np.ndarray | None:
    """Return the circulation lift array of a table, or None.

    Parameters
    ----------
    polars : list
        One source polar (or None for a failed case) per grid point.
    indices : list of tuple
        Table indices (without the alpha index) of each grid point.
    shape : tuple of int
        Shape of the table arrays.
    alpha_rad : np.ndarray
        Requested angles [rad].
    tolerance_rad : float
        Largest accepted distance to a tabulated point [rad].

    Returns
    -------
    np.ndarray or None
        Circulation lift [-] of the table shape, NaN for gaps. None when a
        converged source polar has no circulation lift data, or when no
        case converged.
    """
    if not any(p is not None for p in polars):
        return None
    out = np.full(shape, np.nan)
    for idx, polar in zip(indices, polars):
        row = _place_circulation(polar, alpha_rad, tolerance_rad)
        if row is None:
            return None
        out[idx] = row
    return out


def _describe_source(source: Any) -> dict[str, Any]:
    """Return the provenance of *source* from its public ``describe()`` method.

    Parameters
    ----------
    source : object
        Section polar provider.

    Returns
    -------
    dict
        The dictionary of ``source.describe()`` (keys ``source``,
        ``options`` and ``version``), or an empty dictionary when the
        source has no such method.

    Raises
    ------
    TypeError
        If ``describe()`` does not return a dictionary.
    """
    describe = getattr(source, "describe", None)
    if not callable(describe):
        return {}
    out = describe()
    if not isinstance(out, dict):
        raise TypeError(
            f"{type(source).__name__}.describe() must return a dict, got {type(out).__name__}."
        )
    return out


def _run_cases(
    source: SectionPolarSource,
    section: str | Path | np.ndarray,
    requested_alpha: np.ndarray,
    grid_items: list[tuple[int, int, int | None, float, float, float | None]],
    flaps: list[tuple[float, float, float] | None],
    workers: int | None,
) -> list[TabulatedAirfoil | None]:
    """Run one source polar per grid point, in input order.

    Parameters
    ----------
    source : SectionPolarSource
        Section polar provider.
    section : str, Path or np.ndarray
        A NACA name, a file path or points (N, 2) in Selig order.
    requested_alpha : np.ndarray
        Requested angles of attack [deg].
    grid_items : list
        Tuples of (i_re, j_flap, k_h, re, flap, height).
    flaps : list
        One source flap tuple (or None) per case.
    workers : int or None
        Number of threads that call ``source.polar``. None selects the
        automatic plan. 1 runs the calls one after the other.

    Returns
    -------
    list
        One TabulatedAirfoil per case, or None for a case that did not
        converge. Any other error propagates.
    """

    def run_one(args: tuple[float, tuple[float, float, float] | None, float | None]):
        re, flap, h = args
        try:
            options = {} if h is None else {"height": h}
            polar = source.polar(section, re, requested_alpha, flap=flap, **options)
        except RuntimeError as exc:
            if _source_failed_as_gap(exc):
                return None
            raise
        if not isinstance(polar, TabulatedAirfoil):
            raise TypeError(f"{type(source).__name__}.polar() must return a TabulatedAirfoil, "
                            f"got {type(polar).__name__}.")
        return polar

    jobs = [(re, flap, h) for (_, _, _, re, _, h), flap in zip(grid_items, flaps)]
    run_panel2d = getattr(source, "_run_panel2d_table", None)
    if callable(run_panel2d):
        return run_panel2d(run_one, jobs, workers, requested_alpha.size)
    if workers is None:
        workers = max(1, (os.cpu_count() or 2) - 1)
    if workers == 1:
        return [run_one(job) for job in jobs]
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=workers
    ) as pool:
        return list(pool.map(run_one, jobs))
