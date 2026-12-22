# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Run parameter sweeps in ground effect and compute the static stability.

The module gives the static-stability quantities of a wing in ground
effect.

Static stability in ground effect (Irodov criterion)
----------------------------------------------------
Near the ground the lift depends on the angle of attack and on the height.
Each has its own aerodynamic centre (positions measured aft of the
reference point, in metres)::

    x_alpha = -c * (dCm/dalpha) / (dCL/dalpha)   (pitch aerodynamic centre)
    x_h     = -c * (dCm/dh)     / (dCL/dh)       (height aerodynamic centre)

At level trim and constant speed, when lift increases with incidence and
decreases with height, the coupled static test requires::

    x_h < x_alpha,   so   irodov_margin = (x_alpha - x_h) / c > 0.

This test alone cannot establish restoring pitch or dynamic stability.

The criterion applies to the derivatives about the centre of gravity: the
pitch derivative is a rotation about the moment reference point, and the
margin changes when that point moves. Give the centre of gravity as the
moment reference point.

(R. D. Irodov, "Criteria of longitudinal stability of ekranoplan", Uchenye
Zapiski TsAGI 1(4), 1970, pp. 63-72, in Russian; English machine
translation, Foreign Technology Division, 1974, DTIC AD-A002918. See also
K. V. Rozhdestvensky, "Wing-in-ground effect vehicles", Progress in
Aerospace Sciences 42, 2006, pp. 211-283.)

Both derivatives are about the moment reference point, with the height of
that point held fixed, whatever ``height_ref`` the sweep uses: the margin of
one flight state then has one value. ``height_ref`` only sets where the
given heights are measured. A change of height at constant alpha moves every
point by the same distance, so the height derivative is the same in every
height convention. The alpha derivative is not: with ``height_ref`` other
than ``'ref'``, the alpha columns of the grid are at constant height of
another point, and the reference point moves. The chain rule corrects it::

    dF/dalpha (h_ref const) = dF/dalpha (h const) - dF/dh * dh_ref/dalpha (h const)

where ``h_ref`` is the height of the reference point of each case.

The bank derivatives ``Cl_phi``, ``Cn_phi`` and ``CY_phi`` are also at
constant height of the moment reference point. With ``height_ref='min'`` the
lowest point of a banked wing is a tip, and the reference point rises with
abs(phi). The bank columns of the grid are then at constant height of the
lowest point, not of the reference point. The same chain rule applies, in
the integral form along the height grid at constant bank angle: each case
moves to the height that the reference point has at phi = 0 in its grid
row, by a piecewise-linear interpolation in the reference-point height (a
linear extrapolation outside the grid). The change of height can be a
large fraction of the clearance, so the move uses the grid values, not one
local slope.

Sign conventions are the standard ones: a bank-restoring rolling moment has
``Cl < 0`` for ``phi > 0``, so ground-effect roll stiffness is ``Cl_phi < 0``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal
from collections.abc import Sequence

import numpy as np

from ventorum.core.datatypes import Aircraft, FlightCondition, LiftingSurface, SolverSettings
from ventorum.core.errors import GroundStrikeError, InputError, ValidityError
from ventorum.core.trust import _lifting_line_height_note
from ventorum.utils import memory
from ventorum.utils.jsonsafe import json_safe
from ventorum.utils.parallel import estimate_panels, run_cases
from ventorum.core.constants import MIN_CENTRE_SLOPE, RHO_SL
from ventorum.ground_effect.solver import (
    MAX_BANK_DEG,
    _as_aircraft,
    _bank_strike_limit,
    _probe_plane,
    _probe_reference,
    _refuse_panel3d,
    analyze_ground_effect,
    check_height,
)
from ventorum.solvers.factory import make_solver, resolve_solver_type
from ventorum.solvers.lattice_base import ground_probe_lattice
from ventorum.ground_effect.state import GroundEffectResult

#: Largest height step of the grid differences, as a fraction of the smallest
#: clearance of the case, without a warning. The error of a difference grows
#: with the square of the step (central) or with the step (end point); the
#: state tool :func:`ventorum.height_derivatives` uses 0.05.
MAX_GRID_H_STEP_RATIO = 0.1

#: Change of the height of the moment reference point with the bank angle, as
#: a fraction of the reference chord, below which the bank derivatives of a
#: sweep need no correction to constant height of that point (round-off).
BANK_PIVOT_TOLERANCE = 1e-9

#: Largest change of the height of the moment reference point with the bank
#: angle, as a fraction of the smallest clearance of the case, for which a
#: sweep with one height gives the plain bank fits with a warning. With a
#: larger change, the bank derivatives of a one-height sweep are NaN.
MAX_UNCORRECTED_PIVOT_MOVE_RATIO = 0.01


def _nan_slope(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(y)
    if np.sum(ok) < 2:
        return float("nan")
    return float(np.polyfit(x[ok], y[ok], 1)[0])


def _trim_stability_note(
    a: np.ndarray, b: np.ndarray, d: np.ndarray, e: np.ndarray, valid: np.ndarray,
    bank_deg: float,
) -> str:
    """Summarise local static tests at the selected bank [deg] and fixed speed.

    The rows are lift and nose-up moment. The columns are incidence [rad]
    at fixed pivot height and upward pivot height over chord [-]. Use the
    determinant of R. D. Irodov (1970, Eq. 3a) before any division. The
    lift slope holds Cm at its local value. At zero moment this gives
    the slope of K. V. Rozhdestvensky (2006, p. 243).
    The two focus tests in IMO MSC.1/Circ.1592 (2018, section
    1.1.3.3) are separate from the test for damping.
    """
    valid = valid & np.isfinite(a) & np.isfinite(b) & np.isfinite(d) & np.isfinite(e)
    a, b, d, e = (slope[valid] for slope in (a, b, d, e))
    jacobian = a * e - b * d
    force = np.full_like(jacobian, np.nan)
    np.divide(-jacobian, d, out=force, where=np.abs(d) > MIN_CENTRE_SLOPE)
    available = force[np.isfinite(force)]

    def span(values: np.ndarray) -> str:
        finite = values[np.isfinite(values)]
        if not finite.size:
            return "unavailable"
        low, high = float(finite.min()), float(finite.max())
        first = f"{low:g}" if low else "0"
        last = f"{high:g}" if high else "0"
        return first if first == last else f"{first} to {last}"

    note = (
        f" Grid summary at bank {bank_deg:g} deg. "
        f"Local slopes at {a.size} of {valid.size} grid points ({valid.size - a.size} excluded). "
    )
    if a.size < valid.size:
        note += ("Each point needs finite slopes and finite loads at the centre and its neighbours. "
                 "All solves used for the differences must converge. ")
    note += (
        f"CL_alpha [1/rad] = {span(a)}, CL_h = {span(b)}, "
        f"Cm_alpha [1/rad] = {span(d)}, Cm_h = {span(e)}. "
        f"J [1/rad] = {span(jacobian)}, F = {span(available)}. "
    )
    if a.size:
        note += (
            f"Coupled response J < 0 at {np.count_nonzero(jacobian < 0)} of {a.size} points, "
            f"pitch Cm_alpha < 0 at {np.count_nonzero(d < 0)} of {a.size} points, "
            f"direct height response CL_h < 0 at {np.count_nonzero(b < 0)} of {a.size} points. "
        )
        if available.size:
            note += ("F is the local lift slope at constant Cm. "
                     "It gives the zero-moment slope at verified trim with Cm = 0. "
                     f"F < 0 at {np.count_nonzero(available < 0)} of "
                     f"{available.size} available points ({a.size - available.size} omitted). ")
        else:
            note += f"F available at 0 of {a.size} points ({a.size} omitted). "
        note += "Zero is a boundary. "
    note += ("The sweep does not verify trim or damping. At verified level trim, use "
             "ventorum.height_derivatives to check the four local partials about the centre "
             "of gravity with speed and controls fixed.")
    if np.any((a <= MIN_CENTRE_SLOPE) | (b >= -MIN_CENTRE_SLOPE)):
        note += (" Some slopes are outside the resolved range CL_alpha > 0 and CL_h < 0. "
                 "Use J directly there. The sign of the Irodov margin can mislead.")
    if np.any(np.abs(d) <= MIN_CENTRE_SLOPE):
        note += " F is unavailable where Cm_alpha is too small for division."
    return note


@dataclass
class GroundEffectSweepResult:
    """Grids of results over heights, angles of attack and bank angles.

    Arrays are indexed ``[h_idx, alpha_idx, phi_idx]``. Cases that strike the
    ground (or that the solver refuses) are NaN with ``is_strike`` or
    ``refused`` set, and the reason is in ``errors``. ``results`` has one
    entry per grid point in C order (None for a failed case); use
    :meth:`result_at` to get one.

    ``phi_strike_limit`` is the bank angle [deg] at the first ground contact
    (NaN if not computed). If no point touches up to the search limit
    (60 deg), the value is that limit and ``strike_limit_found`` is False:
    the true limit is larger. ``strike_limit_found`` is False also where the
    limit was not computed.

    ``n_chord`` is the number of chordwise panels of all cases. If the
    settings do not give it, the sweep sets it once from the case with the
    smallest gap to the ground (the lowest height), so that all heights use
    the same mesh and the height derivatives do not include a mesh change.

    Attributes
    ----------
    heights : numpy.ndarray
        Heights of the grid [m], in the convention of ``height_ref``.
    alphas_deg : numpy.ndarray
        Angles of attack of the grid [deg].
    phis_deg : numpy.ndarray
        Bank angles of the grid [deg].
    S_ref : float
        Reference area [m^2].
    b_ref : float
        Reference span [m].
    c_ref : float
        Reference chord [m].
    ref_point : numpy.ndarray or None
        Moment reference point [m], shape (3,).
    """

    heights: np.ndarray
    alphas_deg: np.ndarray
    phis_deg: np.ndarray
    results: list[GroundEffectResult | None] = field(default_factory=list)
    grid_shape: tuple[int, int, int] = (0, 0, 0)
    errors: dict[tuple[int, int, int], str] = field(default_factory=dict)

    CL: np.ndarray = field(default_factory=lambda: np.empty(0))
    CDi: np.ndarray = field(default_factory=lambda: np.empty(0))
    CD: np.ndarray = field(default_factory=lambda: np.empty(0))
    CY: np.ndarray = field(default_factory=lambda: np.empty(0))
    Cl: np.ndarray = field(default_factory=lambda: np.empty(0))
    Cm: np.ndarray = field(default_factory=lambda: np.empty(0))
    Cn: np.ndarray = field(default_factory=lambda: np.empty(0))
    L_over_D: np.ndarray = field(default_factory=lambda: np.empty(0))
    e: np.ndarray = field(default_factory=lambda: np.empty(0))
    h_min: np.ndarray = field(default_factory=lambda: np.empty(0))
    is_strike: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))
    refused: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))
    phi_strike_limit: np.ndarray = field(default_factory=lambda: np.empty(0))
    strike_limit_found: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))
    n_chord: int | None = None

    S_ref: float = 0.0
    b_ref: float = 0.0
    c_ref: float = 0.0
    ref_point: np.ndarray | None = None
    height_ref: str = "ref"
    execution_time: float = 0.0
    # Height [m] of the moment reference point in each case (NaN for a failed
    # case). It is needed for the Irodov derivatives when height_ref is not 'ref'.
    h_ref_grid: np.ndarray | None = None

    def result_at(self, h_idx: int, alpha_idx: int, phi_idx: int) -> GroundEffectResult | None:
        """Return the result of one grid point (None if it failed)."""
        _, na, npf = self.grid_shape
        return self.results[(h_idx * na + alpha_idx) * npf + phi_idx]

    def get_slice_1d(
        self,
        var_name: str,
        h_val: float | None = None,
        alpha_val: float | None = None,
        phi_val: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """1-D slice of a quantity. Give exactly two of (h_val, alpha_val, phi_val)."""
        arr = getattr(self, var_name)
        if h_val is None and alpha_val is not None and phi_val is not None:
            a_idx = int(np.argmin(np.abs(self.alphas_deg - alpha_val)))
            p_idx = int(np.argmin(np.abs(self.phis_deg - phi_val)))
            return self.heights, arr[:, a_idx, p_idx]
        if alpha_val is None and h_val is not None and phi_val is not None:
            h_idx = int(np.argmin(np.abs(self.heights - h_val)))
            p_idx = int(np.argmin(np.abs(self.phis_deg - phi_val)))
            return self.alphas_deg, arr[h_idx, :, p_idx]
        if phi_val is None and h_val is not None and alpha_val is not None:
            h_idx = int(np.argmin(np.abs(self.heights - h_val)))
            a_idx = int(np.argmin(np.abs(self.alphas_deg - alpha_val)))
            return self.phis_deg, arr[h_idx, a_idx, :]
        raise ValueError("Specify exactly two of (h_val, alpha_val, phi_val) to obtain a 1D slice.")

    def _height_step_ratio(self, p0: int) -> np.ndarray:
        """Return the height step of the differences over the smallest clearance, shape (n_h, n_alpha).

        The step at a height is the larger distance to its neighbours in
        the height grid (the one neighbour at an end point). The clearance
        is ``h_min`` [m] of the case, or the grid height when ``h_min`` is
        not known. The value is NaN where the clearance is not positive or
        not known (a failed case).
        """
        h = np.asarray(self.heights, dtype=float)
        gaps = np.abs(np.diff(h))
        step = np.empty_like(h)
        step[0], step[-1] = gaps[0], gaps[-1]
        if len(h) > 2:
            step[1:-1] = np.maximum(gaps[:-1], gaps[1:])
        hm = np.asarray(self.h_min, dtype=float)
        if hm.ndim == 3 and hm.shape[:2] == (len(h), len(self.alphas_deg)):
            clear = hm[:, :, p0]
        else:
            clear = np.repeat(h[:, None], len(self.alphas_deg), axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(clear > 0, step[:, None] / clear, np.nan)

    def _bank_columns_at_pivot_height(self, bank: dict[str, np.ndarray], a_nom: int, p0: int,
                                      out: dict[str, Any]) -> dict[str, np.ndarray]:
        """Move the bank columns to constant height of the moment reference point.

        Parameters
        ----------
        bank : dict of str to numpy.ndarray
            ``Cl``, ``Cn`` and ``CY`` at the angle ``a_nom``, shape (n_h, n_phi).
            The columns are at constant height of the ``height_ref`` point.
        a_nom : int
            Index of the angle of attack of the bank fits.
        p0 : int
            Index of the bank angle nearest to 0.
        out : dict
            Result dictionary. A note or a warning is added when the
            correction is not available or not accurate.

        Returns
        -------
        dict of str to numpy.ndarray
            The same coefficients, each at the height [m] that the moment
            reference point has at the bank angle ``p0`` in the same grid row.
            The values follow from the chain rule along the height grid at
            constant bank angle (see the module text): a piecewise-linear
            interpolation in the height of the reference point, and a linear
            extrapolation from the end segment outside the grid. All values
            are NaN when the grid has no reference heights. With one height,
            the coefficients are not moved when the reference point moves by
            at most ``MAX_UNCORRECTED_PIVOT_MOVE_RATIO`` of the clearance (a
            warning is added), and are NaN when it moves more.
        """
        h_vals = np.asarray(self.heights, dtype=float)
        n_h, n_phi = len(h_vals), len(self.phis_deg)
        if self.h_ref_grid is not None:
            h_ref = np.asarray(self.h_ref_grid, dtype=float)[:, a_nom, :]
            target = h_ref[:, p0]
            # A change below round-off of the geometry needs no correction.
            tol = BANK_PIVOT_TOLERANCE * (self.c_ref if self.c_ref > 0 else 1.0)
            with np.errstate(invalid="ignore"):
                if not np.any(np.abs(h_ref - target[:, None]) > tol):
                    return bank
        hm = np.asarray(self.h_min, dtype=float)
        clear = hm[:, a_nom, p0] if hm.ndim == 3 and hm.shape[0] == n_h else h_vals
        if self.h_ref_grid is not None and n_h < 2:
            with np.errstate(invalid="ignore", divide="ignore"):
                move = np.nanmax(np.abs(h_ref - target[:, None]), axis=1) / clear
            if np.all(np.isfinite(move)) and np.all(move <= MAX_UNCORRECTED_PIVOT_MOVE_RATIO):
                out["warnings"].append(
                    f"Bank derivatives with height_ref='{self.height_ref}': the moment reference point "
                    f"changes its height with the bank angle by up to {float(np.max(move)):.2g} of the "
                    "clearance, and the grid has one height, so Cl_phi, Cn_phi and CY_phi are not "
                    "corrected to constant height of that point. The error is small for a change this "
                    "small. Add heights to the grid for the corrected values.")
                return bank
        if self.h_ref_grid is None or n_h < 2:
            nan = np.full((n_h, n_phi), np.nan)
            out["note"] += (" The moment reference point changes its height with the bank angle for "
                            f"height_ref='{self.height_ref}', and the correction to constant height of that "
                            "point needs at least two heights (or a change of at most "
                            f"{MAX_UNCORRECTED_PIVOT_MOVE_RATIO:g} of the clearance) and the heights of the "
                            "reference point, so "
                            "Cl_phi, Cn_phi and CY_phi are not available.")
            return {k: nan for k in bank}
        moved = {k: np.full((n_h, n_phi), np.nan) for k in bank}
        far = np.zeros(n_h, dtype=bool)
        for k in range(n_phi):
            ok = np.isfinite(h_ref[:, k])
            for name in bank:
                ok &= np.isfinite(bank[name][:, k])
            if np.sum(ok) < 2:
                continue
            order = np.argsort(h_ref[ok, k])
            x = h_ref[ok, k][order]
            # Only the solved cases move; a failed case (a strike) stays NaN.
            rows = np.isfinite(target) & ok
            t = target[rows]
            # Index of the segment of each target; the end segments extrapolate.
            seg = np.clip(np.searchsorted(x, t) - 1, 0, len(x) - 2)
            w = (t - x[seg]) / (x[seg + 1] - x[seg])
            for name, v in bank.items():
                y = v[ok, k][order]
                moved[name][rows, k] = y[seg] + w * (y[seg + 1] - y[seg])
            outside = np.maximum(x[0] - t, t - x[-1])
            with np.errstate(invalid="ignore"):
                far[rows] |= outside > MAX_GRID_H_STEP_RATIO * clear[rows]
        if np.any(far):
            rows = ", ".join(f"{float(h_vals[i]):g}" for i in np.nonzero(far)[0])
            out["warnings"].append(
                f"Bank derivatives with height_ref='{self.height_ref}': the moment reference point "
                "changes its height with the bank angle, and at the heights " + rows + " m the height "
                "grid does not reach the height of that point at the bank angle nearest to 0. Cl_phi, "
                "Cn_phi and CY_phi there use a linear extrapolation over more than "
                f"{MAX_GRID_H_STEP_RATIO:g} of the clearance and can be wrong. Extend the height grid "
                "(for height_ref='min', heights below the lowest height), or use height_ref='ref'.")
        return moved

    def _solver_records(self) -> np.ndarray | None:
        """Return the solver records on the grid axes, or None for a data-only grid.

        Returns
        -------
        numpy.ndarray or None
            Object array of shape (n_h, n_alpha, n_phi). None when the
            result has no solver records.

        Raises
        ------
        ValueError
            If the number of records is not the number of grid points. A
            missing or an extra record would move the records onto other
            grid points.
        """
        if not self.results:
            return None
        shape = (len(self.heights), len(self.alphas_deg), len(self.phis_deg))
        count = int(np.prod(shape))
        if len(self.results) != count:
            raise ValueError(f"Expected {count} solver records for grid {shape}, got {len(self.results)}.")
        records = np.empty(count, dtype=object)
        for i, result in enumerate(self.results):
            records[i] = result
        return records.reshape(shape)

    def _height_rating(self, quantities: str = "x_h") -> str | None:
        """Return the rating of the height derivatives of a lifting line, else None.

        *quantities* names the quantities of the note. A data-only grid does
        not know its solver, so it gets no rating.
        """
        solvers = sorted({result.solver_type for result in self.results if result is not None})
        notes = (_lifting_line_height_note(solver, quantities) for solver in solvers)
        return next((note for note in notes if note is not None), None)

    def _valid_stencils(self, p0: int) -> np.ndarray:
        """Select points with valid samples for both differences in the grid summary."""
        sample = np.isfinite(self.CL[:, :, p0]) & np.isfinite(self.Cm[:, :, p0])
        # Data-only grids have no solver records. In a sweep, a missing
        # record or a failed solve invalidates even a finite load.
        records = self._solver_records()
        if records is not None:
            converged = np.zeros_like(sample)
            for index, result in np.ndenumerate(records[:, :, p0]):
                if result is not None and result.solver_result is not None:
                    converged[index] = result.solver_result.converged
            sample &= converged

        # numpy.gradient uses adjacent samples on each axis and one
        # neighbour at an end. Always require the centre as well.
        valid = sample.copy()
        valid[1:, :] &= sample[:-1, :]
        valid[:-1, :] &= sample[1:, :]
        valid[:, 1:] &= sample[:, :-1]
        valid[:, :-1] &= sample[:, 1:]
        return valid

    def compute_stability_derivatives(self) -> dict[str, Any]:
        """Compute the derivatives, the aerodynamic centres and the Irodov margin.

        Returns
        -------
        dict
            The positions are in metres aft of the reference point. The
            keys include:

            * ``CL_alpha``, ``Cm_alpha`` [1/rad] and ``x_ac`` [m] vs height
              (linear fit over abs(alpha) <= 8 deg, phi = 0). These fits
              use the alpha columns of the grid as they are: they are at
              constant height of the ``height_ref`` point, with no chain
              rule. ``x_ac`` is thus not ``x_alpha`` (constant height of
              the moment reference point) unless ``height_ref='ref'``.
            * ``CL_h``, ``Cm_h``: derivatives with respect to h/c, shape
              (n_h, n_alpha).
            * ``x_alpha``, ``x_h``: local pitch and height aerodynamic
              centres [m], shape (n_h, n_alpha).
            * ``irodov_margin``: (x_alpha - x_h)/c. With positive local
              lift slope in pitch and negative lift slope in height,
              a positive margin gives the Irodov static test J < 0. Both
              centres are about the moment reference point
              (``pivot_point_m``) with its height held fixed, for every
              ``height_ref``. The criterion applies only when that point is
              the centre of gravity.
            * ``note``: grid summary at the bank nearest zero. It gives
              ranges of local slopes, their determinant J [1/rad] and
              the lift slope F per unit h/c at constant Cm when both
              grid directions have differences. Only the summary excludes
              points with failed samples in either difference. The sweep
              does not establish equilibrium or dynamic stability.
            * ``h_step_over_clearance``: height step of the differences
              over the smallest clearance of each case, shape (n_h,
              n_alpha). The height derivatives are differences on the
              height grid, so their error grows with this step.
            * ``warnings``: list of str. It has a warning when a step is
              larger than ``MAX_GRID_H_STEP_RATIO`` (0.1) of the clearance.
              For the derivatives of one flight state with a small step,
              use :func:`ventorum.height_derivatives`. When the grid comes
              from a lifting line, a warning rates ``Cm_h`` and each quantity
              that uses it UNRELIABLE (see
              :func:`ventorum.core.trust._lifting_line_height_note`).
            * ``Cl_phi``, ``Cn_phi``, ``CY_phi`` [1/rad] vs height (bank fit
              over abs(phi) <= 5 deg at the alpha nearest 4 deg). ``Cl``
              and ``Cn`` are the stability-axis rolling and yawing moments
              about the moment reference point (Cl > 0 right wing down,
              Cn > 0 nose right); ``CY`` is the side force, positive to the
              right. The bank angle phi turns the ground about the
              free-stream direction; the aircraft keeps its body axes, and
              the ``height_ref`` point keeps the grid height. The fits are
              at constant height of the moment reference point, for every
              ``height_ref``: when that point changes its height with phi
              (for example with ``height_ref='min'``, where the lowest
              point changes from one tip to the other), each case is first
              moved along the height grid to the height that the point has
              at phi = 0 (see the module text). This needs at least two
              heights. With one height, the plain fits are given with a
              warning when the point moves by at most
              ``MAX_UNCORRECTED_PIVOT_MOVE_RATIO`` (0.01) of the clearance;
              otherwise the values are NaN and the ``note`` says why. A warning tells when the grid does not reach that
              height and the move is an extrapolation of more than
              ``MAX_GRID_H_STEP_RATIO`` of the clearance. A bank-restoring
              moment has Cl_phi < 0.

        Notes
        -----
        ``CL_alpha``, ``Cm_alpha`` and the bank derivatives are least-squares
        line fits over the window of the grid: secant slopes, not the local
        slopes at alpha = 0 or phi = 0. Near the ground the curves are not
        linear (the gap of a tip or of the trailing edge changes with the
        angle), so a fit can differ from the local slope by about 10 %
        at h/c 0.5. ``x_alpha`` uses the local ``numpy.gradient`` along the
        alpha grid, so ``x_ac`` and ``x_alpha`` of one result can differ
        also for ``height_ref='ref'``. For the local slopes of one state,
        use :func:`ventorum.height_derivatives` or a grid with small angles.
        """
        out: dict[str, Any] = {}
        h_vals = self.heights
        c = self.c_ref if self.c_ref > 0 else 1.0
        h_over_c = h_vals / c
        out.update(heights=h_vals, h_over_c=h_over_c, alphas_deg=self.alphas_deg, phis_deg=self.phis_deg)
        out["pivot_point_m"] = None if self.ref_point is None else np.asarray(self.ref_point, dtype=float)
        out["warnings"] = []
        out["note"] = ("Local pitch slopes hold the height of the moment reference point fixed. "
                       "The pitch line fits hold the grid height fixed. Height derivatives "
                       "are at constant alpha. End points of the height grid use one-sided (first-order) "
                       "differences. The Irodov criterion applies when the moment reference point is the "
                       "centre of gravity.")
        p0 = int(np.argmin(np.abs(self.phis_deg)))
        a_rad = np.radians(self.alphas_deg)

        if len(self.alphas_deg) >= 2:
            mask = np.abs(self.alphas_deg) <= 8.0
            if np.sum(mask) < 2:
                mask = np.ones_like(self.alphas_deg, dtype=bool)
            CL_a = np.array([_nan_slope(a_rad[mask], self.CL[hi, mask, p0]) for hi in range(len(h_vals))])
            Cm_a = np.array([_nan_slope(a_rad[mask], self.Cm[hi, mask, p0]) for hi in range(len(h_vals))])
            with np.errstate(divide="ignore", invalid="ignore"):
                x_ac = np.where(np.abs(CL_a) > MIN_CENTRE_SLOPE, -Cm_a / CL_a * c, np.nan)
            out.update(CL_alpha=CL_a, CL_alpha_deg=CL_a * np.pi / 180.0,
                       Cm_alpha=Cm_a, Cm_alpha_deg=Cm_a * np.pi / 180.0, x_ac=x_ac)

        if len(self.phis_deg) >= 2:
            phi_rad = np.radians(self.phis_deg)
            a_nom = int(np.argmin(np.abs(self.alphas_deg - 4.0))) if len(self.alphas_deg) else 0
            mask = np.abs(self.phis_deg) <= 5.0
            if np.sum(mask) < 2:
                mask = np.ones_like(self.phis_deg, dtype=bool)
            bank = {"Cl": self.Cl[:, a_nom, :], "Cn": self.Cn[:, a_nom, :], "CY": self.CY[:, a_nom, :]}
            if self.height_ref != "ref":
                bank = self._bank_columns_at_pivot_height(bank, a_nom, p0, out)
            Cl_phi, Cn_phi, CY_phi = (
                np.array([_nan_slope(phi_rad[mask], bank[k][hi, mask]) for hi in range(len(h_vals))])
                for k in ("Cl", "Cn", "CY"))
            out.update(Cl_phi=Cl_phi, Cl_phi_deg=Cl_phi * np.pi / 180.0,
                       Cn_phi=Cn_phi, Cn_phi_deg=Cn_phi * np.pi / 180.0, CY_phi=CY_phi)

        if len(h_over_c) >= 2:
            CL_h = np.gradient(self.CL[:, :, p0], h_over_c, axis=0)
            Cm_h = np.gradient(self.Cm[:, :, p0], h_over_c, axis=0)
            out.update(CL_h=CL_h, Cm_h=Cm_h)
            ratio = self._height_step_ratio(p0)
            out["h_step_over_clearance"] = ratio
            with np.errstate(invalid="ignore"):
                big = np.isfinite(ratio) & (ratio > MAX_GRID_H_STEP_RATIO)
            if np.any(big):
                rows = sorted({float(h_vals[i]) for i in np.nonzero(big)[0]})
                out["warnings"].append(
                    f"Coarse height grid: the height step of the differences is up to "
                    f"{float(np.nanmax(ratio)):.2f} of the smallest clearance (limit "
                    f"{MAX_GRID_H_STEP_RATIO:g}) at the heights {', '.join(f'{v:g}' for v in rows)} m. CL_h, "
                    "Cm_h, x_h and irodov_margin carry the truncation error of this step, and a margin near "
                    "zero can change sign. Use heights closer together, or ventorum.height_derivatives (a "
                    "step of 5 % of the clearance) at each flight state.")
            with np.errstate(divide="ignore", invalid="ignore"):
                x_h = np.where(np.abs(CL_h) > MIN_CENTRE_SLOPE, -Cm_h / CL_h * c, np.nan)
            out["x_h"] = x_h
            rated = "Cm_h and x_h"
            if len(self.alphas_deg) >= 2:
                moved = "" if self.height_ref == "ref" else "x_alpha (its height correction uses Cm_h), "
                rated = f"Cm_h, x_h, irodov_margin, {moved}J and F of the note"
                CL_al = np.gradient(self.CL[:, :, p0], a_rad, axis=1)
                Cm_al = np.gradient(self.Cm[:, :, p0], a_rad, axis=1)
                if self.height_ref != "ref":
                    # Chain rule to constant height of the reference point (see the module text).
                    if self.h_ref_grid is None:
                        nan = np.full_like(CL_al, np.nan)
                        CL_al, Cm_al = nan, nan
                        out["note"] += (" The heights of the moment reference point are not known for "
                                        f"height_ref='{self.height_ref}', so x_alpha and the Irodov "
                                        "margin are not available.")
                    else:
                        dhr = np.gradient(self.h_ref_grid[:, :, p0] / c, a_rad, axis=1)
                        CL_al = CL_al - CL_h * dhr
                        Cm_al = Cm_al - Cm_h * dhr
                with np.errstate(divide="ignore", invalid="ignore"):
                    x_alpha = np.where(np.abs(CL_al) > MIN_CENTRE_SLOPE, -Cm_al / CL_al * c, np.nan)
                out["x_alpha"] = x_alpha
                out["irodov_margin"] = (x_alpha - x_h) / c
                out["note"] += _trim_stability_note(
                    CL_al, CL_h, Cm_al, Cm_h, self._valid_stencils(p0), self.phis_deg[p0],
                )
            height_note = self._height_rating(rated)
            if height_note is not None:
                out["warnings"].append(height_note)
        return out

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dictionary (NaN and infinity become None)."""
        d = {
            "heights": self.heights, "alphas_deg": self.alphas_deg, "phis_deg": self.phis_deg,
            "CL": self.CL, "CDi": self.CDi, "CD": self.CD, "CY": self.CY, "Cl": self.Cl, "Cm": self.Cm,
            "Cn": self.Cn, "L_over_D": self.L_over_D, "e": self.e, "h_min": self.h_min,
            "is_strike": self.is_strike, "refused": self.refused, "phi_strike_limit": self.phi_strike_limit,
            "strike_limit_found": self.strike_limit_found, "n_chord": self.n_chord,
            "errors": {f"{k[0]},{k[1]},{k[2]}": v for k, v in self.errors.items()},
            "S_ref": self.S_ref, "b_ref": self.b_ref, "c_ref": self.c_ref,
            "height_ref": self.height_ref, "execution_time": self.execution_time,
            "derivatives": self.compute_stability_derivatives(),
        }
        return json_safe(d)


class GroundEffectSweep:
    """Sweep over heights, angles of attack and bank angles."""

    def __init__(
        self,
        geometry: Aircraft | LiftingSurface,
        n_jobs: int | str = "auto",
        backend: str = "auto",
        solver: str | None = None,
        settings: SolverSettings | None = None,
        n_panels: int = 80,
        spacing: str = "auto",
    ):
        from ventorum.utils.deprecation import canonical_settings, canonical_solver

        if solver is not None:
            solver = canonical_solver(solver)
        elif settings is not None:
            settings = canonical_settings(settings)
        self.aircraft = _as_aircraft(geometry)
        self.n_jobs = n_jobs
        self.backend = (backend or "auto").lower()
        self.solver = solver
        self.settings = settings
        self.n_panels = n_panels
        self.spacing = spacing

    def run_sweep(
        self,
        heights: Sequence[float] | np.ndarray,
        alphas_deg: Sequence[float] | np.ndarray = (5.0,),
        phis_deg: Sequence[float] | np.ndarray = (0.0,),
        *,
        V_inf: float = 50.0,
        rho: float = RHO_SL,
        ref_point: np.ndarray | Sequence[float] | None = None,
        height_ref: Literal["ref", "min", "qc", "te"] = "ref",
        compute_strike_limit: bool = True,
        progress: bool = False,
    ) -> GroundEffectSweepResult:
        """Run every combination of height, angle of attack and bank angle.

        The angles of attack ``alphas_deg`` are in deg (default 5.0); the bank
        angles ``phis_deg`` are in deg (default 0.0). Raises ValueError if a height is not a finite number larger than 0,
        or if an angle is not finite.

        Give heights [m] and angles of attack [deg] in strictly increasing
        or strictly decreasing order on each axis. The sweep keeps this
        order. A repeated value or a change of direction raises
        ``InputError`` before the sweep starts.

        With ``height_ref='te'``, heights [m] refer to the root trailing edge
        of the surface with the largest projected planform area.
        ``compute_strike_limit=False`` skips only the bank strike-limit search.
        The sweep still refuses each case that strikes the ground and sets
        ``is_strike``. With ``solver="panel3d"``, the sweep raises ``ValidityError``
        before it runs any case. Use :func:`ventorum.analyze` with ``FlightCondition(h=...)``.
        """
        t0 = time.perf_counter()
        h_arr = np.atleast_1d(np.asarray(heights, dtype=float))
        a_arr = np.atleast_1d(np.asarray(alphas_deg, dtype=float))
        p_arr = np.atleast_1d(np.asarray(phis_deg, dtype=float))
        for hv in h_arr:
            check_height(hv)
        for name, arr in (("alphas_deg", a_arr), ("phis_deg", p_arr)):
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} must contain only finite numbers (got {arr.tolist()}).")
        # The grid differences need adjacent coordinates in physical order.
        for name, arr in (("heights", h_arr), ("alphas_deg", a_arr)):
            if not (np.all(arr[1:] > arr[:-1]) or np.all(arr[1:] < arr[:-1])):
                raise InputError(f"{name} must be strictly increasing or strictly decreasing with no duplicates.")
        shape = (len(h_arr), len(a_arr), len(p_arr))

        ac = self.aircraft
        ac.compute_reference_values()
        sett = self.settings.clone() if self.settings is not None else SolverSettings(
            solver_type=self.solver or "auto", n_panels=self.n_panels, spacing=self.spacing,
        )
        if self.solver is not None:
            sett.solver_type = self.solver
        _refuse_panel3d(resolve_solver_type(sett.solver_type))
        rp = ac.moment_reference() if ref_point is None else np.asarray(ref_point, dtype=float)
        if sett.n_chord is None:
            sett.n_chord = _fixed_n_chord(ac, sett, h_arr, a_arr, p_arr, rp, height_ref)

        backend = "thread" if self.backend == "auto" else self.backend
        if backend not in ("thread", "serial"):
            raise ValueError(f"backend={self.backend!r}: use 'auto', 'thread' or 'serial'.")

        grids = {k: np.full(shape, np.nan) for k in
                 ("CL", "CDi", "CD", "CY", "Cl", "Cm", "Cn", "L_over_D", "e", "h_min", "h_ref", "phi_strike_limit")}
        strike = np.zeros(shape, dtype=bool)
        refused = np.zeros(shape, dtype=bool)
        results: list[GroundEffectResult | None] = [None] * int(np.prod(shape))

        found = np.zeros(shape, dtype=bool)
        limits: dict[tuple[int, int], float] = {}
        if compute_strike_limit:
            # One clearance probe for all the searches (None keeps the lookup of each search).
            probe = ground_probe_lattice(ac, sett) if sett.n_chord is not None else None
            # The searches run one by one in this thread for every backend. A search is
            # many small numpy calls that hold the GIL, so a worker pool is slower.
            for hi, hv in enumerate(h_arr):
                for ai, av in enumerate(a_arr):
                    limits[(hi, ai)] = _bank_strike_limit(
                        ac, sett, float(hv), float(av), 0.0, rp, height_ref,
                        max_bank_deg=MAX_BANK_DEG, probe=probe)

        cases = [(hi, ai, pi) for hi in range(shape[0]) for ai in range(shape[1]) for pi in range(shape[2])]
        gpu_reason: list[str] = []
        prepared_cache: dict = {}
        batch = _gpu_batch(ac, sett, cases, h_arr, a_arr, p_arr, V_inf, rho, rp, height_ref,
                           reason_out=gpu_reason, prepared_cache=prepared_cache)

        def run(case: tuple[int, int, int]):
            hi, ai, pi = case
            try:
                res = analyze_ground_effect(
                    ac, h=float(h_arr[hi]), alpha_deg=float(a_arr[ai]), phi_deg=float(p_arr[pi]),
                    V_inf=V_inf, rho=rho, ref_point=rp, height_ref=height_ref,
                    settings=sett, compute_strike_limit=False,
                )
                return case, res, None
            except (GroundStrikeError, ValidityError) as exc:
                return case, None, exc

        if batch is None:
            batch = _cpu_batch(ac, sett, cases, h_arr, a_arr, p_arr, V_inf, rho, rp, height_ref, backend=backend,
                               gpu_reason=gpu_reason[0] if gpu_reason else None,
                               prepared_cache=prepared_cache)
        if batch is not None:
            outputs = batch
        elif backend == "serial":
            outputs = [run(c) for c in cases]
        else:
            outputs = run_cases(run, cases, estimate_panels(ac, sett), self.n_jobs)
        errors: dict[tuple[int, int, int], str] = {}

        for count, (case, res, err) in enumerate(outputs):
            hi, ai, pi = case
            if (hi, ai) in limits:
                grids["phi_strike_limit"][hi, ai, pi] = limits[(hi, ai)]
                found[hi, ai, pi] = limits[(hi, ai)] < MAX_BANK_DEG
            if res is None:
                if isinstance(err, GroundStrikeError):
                    strike[hi, ai, pi] = True
                else:
                    refused[hi, ai, pi] = True
                errors[case] = str(err)
                continue
            for k in ("CL", "CDi", "CD", "CY", "Cl", "Cm", "Cn", "L_over_D", "e", "h_min", "h_ref"):
                grids[k][hi, ai, pi] = getattr(res, k)
            res.phi_strike_limit = limits.get((hi, ai))
            res.strike_limit_found = bool(found[hi, ai, pi]) if (hi, ai) in limits else None
            results[hi * shape[1] * shape[2] + ai * shape[2] + pi] = res
            if progress and (count + 1) % max(1, len(cases) // 10) == 0:
                print(f"Ground effect sweep: {count + 1}/{len(cases)}")

        return GroundEffectSweepResult(
            heights=h_arr, alphas_deg=a_arr, phis_deg=p_arr,
            results=results, grid_shape=shape, errors=errors,
            CL=grids["CL"], CDi=grids["CDi"], CD=grids["CD"], CY=grids["CY"],
            Cl=grids["Cl"], Cm=grids["Cm"], Cn=grids["Cn"], L_over_D=grids["L_over_D"],
            e=grids["e"], h_min=grids["h_min"], is_strike=strike, refused=refused,
            phi_strike_limit=grids["phi_strike_limit"], strike_limit_found=found, n_chord=sett.n_chord,
            S_ref=float(ac.S_ref), b_ref=float(ac.b_ref), c_ref=float(ac.c_ref),
            ref_point=rp, height_ref=height_ref, h_ref_grid=grids["h_ref"],
            execution_time=float(time.perf_counter() - t0),
        )


def _prepare_sweep_cases(
    ac: Aircraft,
    sett: SolverSettings,
    cases: list[tuple[int, int, int]],
    h_arr: np.ndarray,
    a_arr: np.ndarray,
    p_arr: np.ndarray,
    V_inf: float,
    rho: float,
    rp: np.ndarray,
    height_ref: str,
) -> tuple[Any, list[tuple[tuple[int, int, int], dict[str, Any]]], dict[tuple[int, int, int], tuple[Any, None, Exception]]]:
    """Check the cases of a sweep and place their ground, with one shared probe lattice.

    The probe lattice comes from :func:`ventorum.ground_effect.solver.place_ground`
    (from the lattice cache). Each case is prepared with
    :func:`ventorum.ground_effect.solver.prepare_ground_case`, as
    :func:`ventorum.ground_effect.analyze_ground_effect` does. This helper
    is shared by the GPU and the CPU batches of the sweep.

    Parameters
    ----------
    ac : Aircraft
        The aircraft.
    sett : SolverSettings
        Solver settings of the sweep.
    cases : list of tuple of int
        Grid indices ``(height, angle of attack, bank angle)`` of the cases.
    h_arr : numpy.ndarray
        Heights of the sweep [m].
    a_arr : numpy.ndarray
        Angles of attack of the sweep [deg].
    p_arr : numpy.ndarray
        Bank angles of the sweep [deg].
    V_inf : float
        Free-stream speed [m/s].
    rho : float
        Air density [kg/m^3].
    rp : numpy.ndarray
        Moment reference point [m], shape (3,).
    height_ref : str
        Convention of the heights (``"ref"``, ``"min"``, ``"qc"`` or ``"te"``).

    Returns
    -------
    probe : VortexLattice
        The probe lattice of the clearance (read-only). See
        :func:`ventorum.solvers.lattice_base.ground_probe_count`.
    prepared : list of tuple
        ``(case, data)`` of each valid case, in the order of *cases*. *data*
        is the dictionary of ``prepare_ground_case`` (flight condition,
        ground plane and the other values of the case).
    outputs : dict
        ``case -> (case, None, error)`` for each case that fails a check
        (ground strike or validity error).
    """
    from ventorum.ground_effect.solver import place_ground, prepare_ground_case

    first = cases[0]
    _, probe = place_ground(ac, sett, float(h_arr[first[0]]), 0.0, 0.0, 0.0, rp, height_ref)
    prepared: list[tuple[tuple[int, int, int], dict[str, Any]]] = []
    outputs: dict[tuple[int, int, int], tuple[Any, None, Exception]] = {}
    for case in cases:
        hi, ai, pi = case
        try:
            prepared.append((case, prepare_ground_case(
                ac, float(h_arr[hi]), float(a_arr[ai]), float(p_arr[pi]),
                V_inf=V_inf, rho=rho, ref_point=rp,
                height_ref=height_ref, settings=sett, probe=probe,
            )))
        except (GroundStrikeError, ValidityError) as exc:
            outputs[case] = (case, None, exc)
    return probe, prepared, outputs


def _gpu_batch(ac, sett, cases, h_arr, a_arr, p_arr, V_inf, rho, rp, height_ref,
               reason_out: list[str] | None = None, prepared_cache: dict | None = None) -> list | None:
    """Solve all cases of a sweep as one GPU batch; return the outputs ``(case, result, error)`` or None.

    The GPU takes the batch when :func:`ventorum.gpu.use_gpu` selects it
    for its work (all cases on the lattice of the fixed chordwise count).
    Each case is checked and its ground is placed as in
    :func:`ventorum.ground_effect.analyze_ground_effect`; the cases that
    fail a check keep their error, the others are solved together. None
    means the CPU path.

    When *reason_out* is a list, the function appends the reason of the
    device decision (one plain sentence, for example
    ``"device setting is cpu"``) when it returns None for a sweep with
    cases. The CPU batch records this reason in the dispatch record of
    each result (see :func:`_cpu_batch`). When *prepared_cache* is a dict,
    the prepared cases of a body sweep and their errors are stored in it
    under ``"prepared"`` for :func:`_cpu_batch`, so the CPU path does not
    prepare them again.
    """
    from ventorum import gpu
    from ventorum.gpu.pipeline import body_work_estimate, work_estimate
    from ventorum.ground_effect.solver import ground_case_result
    from ventorum.solvers.factory import make_solver, resolve_solver_type

    def fallback(reason: str) -> None:
        if reason_out is not None:
            reason_out.append(reason)

    if not cases:
        return None
    if gpu.get_device() == "cpu":
        fallback(gpu._REASON_DEVICE_CPU)
        return None
    canonical = resolve_solver_type(sett.solver_type)
    if canonical not in ("vlm", "linear", "nonlinear"):
        fallback(f"solver '{canonical}' is not supported on GPU")
        return None
    from ventorum.gpu.pipeline import REASON_REPORT_CONDITION, report_condition_on_cpu

    if gpu.get_device() == "auto" and report_condition_on_cpu(canonical, sett):
        fallback(REASON_REPORT_CONDITION)
        return None
    solver = make_solver(canonical)
    first = cases[0]
    probe_cond = FlightCondition(V_inf=V_inf, alpha=float(np.radians(a_arr[first[1]])), rho=rho)
    lattice = solver.build(ac, sett, probe_cond, None, rp)
    body_work = 0.0
    prepared_early = None
    outputs_early: dict = {}
    if ac.bodies:
        # The body work needs the explicit ground planes of the sweep cases.
        _, prepared_early, outputs_early = _prepare_sweep_cases(ac, sett, cases, h_arr, a_arr, p_arr, V_inf, rho, rp,
                                                                height_ref)
        if prepared_cache is not None:
            prepared_cache["prepared"] = (prepared_early, outputs_early)
        if prepared_early:
            body_work = float(body_work_estimate(
                lattice, [p["condition"] for _, p in prepared_early], canonical, rp,
                grounds=[p["ground"] for _, p in prepared_early]))
    use, reason = gpu.use_gpu(work_estimate(lattice, len(cases), True, body_work), canonical, len(cases),
                              lattice.n_panels, return_reason=True, body_work=body_work)
    if not use:
        fallback(reason)
        return None
    t0 = time.perf_counter()
    if prepared_early is None:
        _, prepared, outputs = _prepare_sweep_cases(ac, sett, cases, h_arr, a_arr, p_arr, V_inf, rho, rp, height_ref)
    else:
        prepared, outputs = prepared_early, outputs_early
    if prepared:
        conds = [p["condition"] for _, p in prepared]
        grounds = [p["ground"] for _, p in prepared]
        results = solver.solve_batch(lattice, conds, sett, ac.S_ref, ac.b_ref, ac.c_ref, ref_point=rp,
                                     main_surface=ac.main_surface_index(), continuation=False, grounds=grounds)
        share = (time.perf_counter() - t0) / len(prepared)
        for (case, p), res in zip(prepared, results):
            outputs[case] = (case, ground_case_result(p, res, False, time.perf_counter() - share), None)
    return [outputs[c] for c in cases]


_MAX_BATCH_BYTES = memory.DEFAULT_BATCH_BYTES


def _chunk_cap_bytes() -> int:
    """Return the largest dense matrices of one CPU chunk [bytes].

    The tuner writes the cap per machine (profile key ``"chunk_mib"``,
    ``"ground_cpu"``, in MiB); without one the default ``_MAX_BATCH_BYTES``
    applies. A missing or bad value gives the default. The cap never
    exceeds a share of the available memory
    (:func:`ventorum.utils.memory.batch_cap_bytes`), so a sweep on a small
    machine uses smaller chunks.
    """
    from ventorum.hardware.profile import tuned_setting

    try:
        mib = float(tuned_setting("chunk_mib", "ground_cpu", default=None))
        cap = max(1, int(mib * 1024 * 1024))
    except (TypeError, ValueError, OverflowError):
        return memory.batch_cap_bytes(_MAX_BATCH_BYTES)
    if not (mib > 0.0):
        return memory.batch_cap_bytes(_MAX_BATCH_BYTES)
    return memory.batch_cap_bytes(cap)


def _chunk_size(canonical: str, n_unknowns: int) -> int:
    """Return the largest number of cases K keeping matrices within the chunk cap."""
    factor = 4 if canonical in ("linear", "nonlinear") else 1
    per_case = factor * (n_unknowns ** 2) * 8
    if per_case <= 0:
        return 1
    return max(1, int(_chunk_cap_bytes() // per_case))


def _cpu_batch(
    ac: Aircraft,
    sett: SolverSettings,
    cases: list[tuple[int, int, int]],
    h_arr: np.ndarray,
    a_arr: np.ndarray,
    p_arr: np.ndarray,
    V_inf: float,
    rho: float,
    rp: np.ndarray,
    height_ref: str,
    backend: str = "auto",
    gpu_reason: str | None = None,
    prepared_cache: dict | None = None,
) -> list | None:
    """Solve the cases of a sweep as batches on the CPU, or return None.

    The batch is used when *backend* is ``"serial"`` or when the lattice is
    of the size class "small" (:func:`ventorum.hardware.profile.size_class`).
    Each case is checked and its ground is placed as in
    :func:`ventorum.ground_effect.analyze_ground_effect`
    (``_prepare_sweep_cases``); the cases that fail a check keep their
    error. The valid cases are put into groups with the same unknown map
    (symmetric and not symmetric cases), because one batch solves only
    cases with the same unknowns. Each group is solved in chunks that keep
    the matrices of one chunk within the tuned chunk cap (:func:`_chunk_cap_bytes`, default 256 MiB,
    less on a machine with little available memory), with the CPU
    branch of the solver (``LatticeSolver.solve_batch`` with ``_cpu_only=True``, no
    continuation). This function does not change the device setting of
    :mod:`ventorum.gpu`.

    Parameters
    ----------
    ac : Aircraft
        The aircraft.
    sett : SolverSettings
        Solver settings of the sweep (with the fixed chordwise count).
    cases : list of tuple of int
        Grid indices ``(height, angle of attack, bank angle)`` of the cases.
    h_arr : numpy.ndarray
        Heights of the sweep [m].
    a_arr : numpy.ndarray
        Angles of attack of the sweep [deg].
    p_arr : numpy.ndarray
        Bank angles of the sweep [deg].
    V_inf : float
        Free-stream speed [m/s].
    rho : float
        Air density [kg/m^3].
    rp : numpy.ndarray
        Moment reference point [m], shape (3,).
    height_ref : str
        Convention of the heights (``"ref"``, ``"min"``, ``"qc"`` or ``"te"``).
    backend : str, optional
        Parallel backend of the sweep (``"thread"`` or ``"serial"``).
    gpu_reason : str or None, optional
        Reason why the sweep does not run on the GPU (from
        :func:`_gpu_batch`). It goes into the ``reason`` of the dispatch
        record of each result. None gives the reason of the CPU-only flag.
    prepared_cache : dict or None, optional
        Cache from :func:`_gpu_batch` with the prepared cases under
        ``"prepared"``; when present, use it instead of preparing the
        cases again.

    Returns
    -------
    list of tuple or None
        The outputs ``(case, result, error)`` in the order of *cases*, or
        None when the sweep uses the case-by-case path (no cases, a solver
        without a lattice batch, or a lattice that is not small with a
        backend other than ``"serial"``).
    """
    from ventorum.ground_effect.solver import ground_case_result
    from ventorum.hardware.profile import size_class
    from ventorum.solvers.core import _unknown_map
    from ventorum.solvers.factory import make_solver, resolve_solver_type

    if not cases:
        return None
    canonical = resolve_solver_type(sett.solver_type)
    if canonical not in ("vlm", "linear", "nonlinear"):
        return None
    solver = make_solver(canonical)
    first = cases[0]
    probe_cond = FlightCondition(V_inf=V_inf, alpha=float(np.radians(a_arr[first[1]])), rho=rho)
    lattice = solver.build(ac, sett, probe_cond, None, rp)
    if backend != "serial" and size_class(lattice.n_panels) != "small":
        return None

    t0 = time.perf_counter()
    if prepared_cache is not None and "prepared" in prepared_cache:
        prepared, outputs = prepared_cache["prepared"]
    else:
        _, prepared, outputs = _prepare_sweep_cases(ac, sett, cases, h_arr, a_arr, p_arr, V_inf, rho, rp, height_ref)
    if prepared:
        # One batch needs one unknown map (the same object, as the batch
        # solvers check): group the cases by their map. The symmetric map
        # has about half the unknowns. The groups keep the order of the cases.
        use_sym = getattr(sett, "use_symmetry", True)
        surface = lattice
        if ac.bodies:
            from ventorum.bodies.coupling import surface_lattice

            surface = surface_lattice(lattice)
            use_sym = use_sym and lattice.geom_cache["body_model"].symmetric
        groups: dict[int, list[int]] = {}
        n_of_group: dict[int, int] = {}
        for idx, (_, p) in enumerate(prepared):
            umap = _unknown_map(surface, p["condition"], p["ground"], use_sym)
            groups.setdefault(id(umap), []).append(idx)
            n_of_group[id(umap)] = umap.n
        all_results: list[Any] = [None] * len(prepared)
        for key, members in groups.items():
            chunk_sz = _chunk_size(canonical, n_of_group[key])
            for k0 in range(0, len(members), chunk_sz):
                chunk = members[k0: k0 + chunk_sz]
                # The CPU branch of solve_batch: no GPU check, no change of the
                # device setting (safe when sweeps run in parallel threads).
                chunk_res = solver.solve_batch(
                    lattice, [prepared[i][1]["condition"] for i in chunk], sett, ac.S_ref, ac.b_ref, ac.c_ref,
                    ref_point=rp, main_surface=ac.main_surface_index(),
                    continuation=False, grounds=[prepared[i][1]["ground"] for i in chunk], _cpu_only=True,
                    _cpu_reason=gpu_reason,
                )
                for i, res in zip(chunk, chunk_res):
                    all_results[i] = res

        share = (time.perf_counter() - t0) / len(prepared)
        for (case, p), res in zip(prepared, all_results):
            outputs[case] = (case, ground_case_result(p, res, False, time.perf_counter() - share), None)

    return [outputs[c] for c in cases]


def _fixed_n_chord(
    aircraft: Aircraft,
    settings: SolverSettings,
    heights: np.ndarray,
    alphas_deg: np.ndarray,
    phis_deg: np.ndarray,
    ref_point: np.ndarray,
    height_ref: str,
) -> int | None:
    """Chordwise panel count for all cases of a sweep.

    It is the count that the solver selects for the case with the smallest
    positive gap to the ground (the lowest height). Cases that touch the
    ground are ignored. Returns None if the solver has no chordwise panels
    or if all cases touch the ground.

    The ground of each case is placed as in a single solve: the height
    reference point is rotated with the root flap (see
    :func:`ventorum.ground_effect.solver.place_ground`). Thus the count of
    the case with the smallest gap is the count that
    :func:`ventorum.ground_effect.analyze_ground_effect` selects for it.

    The gap comes from the clearance probe lattice (``DEFAULT_N_CHORD``
    chordwise panels when the count is automatic), the lattice from which
    :meth:`~ventorum.solvers.lattice_base.LatticeSolver.resolve_n_chord`
    takes the count. Thus the count is the count of the solver, also when
    the solve lattice has more chordwise panels than the probe. Each case
    checks the clearance of its own solve lattice.
    """
    try:
        solver = make_solver(resolve_solver_type(settings.solver_type))
    except (ValueError, KeyError):
        return None
    if not hasattr(solver, "resolve_n_chord"):
        return None
    from ventorum.solvers.lattice_base import ground_probe_lattice

    # The gap comes from the geometry of the solve (mean lines and controls).
    probe = ground_probe_lattice(aircraft, settings)
    pts = probe.all_points()
    # Rotate the height reference point with the root flap, as each case does.
    p_plane, mode = _probe_reference(aircraft, ref_point, height_ref, probe)
    best_gap, best_gp = np.inf, None
    for hv in heights:
        for av in alphas_deg:
            for pv in phis_deg:
                gp = _probe_plane(probe, float(hv), np.radians(av), 0.0, np.radians(pv), p_plane, mode)
                gap = float(np.min(gp.height(pts)))
                if aircraft.bodies:
                    from ventorum.bodies.clearance import probe_gap

                    gap = probe_gap(probe, gp, gap)
                if 0.0 < gap < best_gap:
                    best_gap, best_gp = gap, gp
    if best_gp is None:
        return None
    cond = FlightCondition()
    return int(solver.resolve_n_chord(aircraft, settings, cond, best_gp, ref_point))


def _split_kwargs(kwargs: dict) -> tuple[dict, dict]:
    keys = ("solver", "settings", "n_panels", "spacing")
    return ({k: v for k, v in kwargs.items() if k in keys},
            {k: v for k, v in kwargs.items() if k not in keys})


def sweep_height(
    geometry: Aircraft | LiftingSurface,
    heights: Sequence[float] | np.ndarray,
    alpha_deg: float = 5.0,
    phi_deg: float = 0.0,
    n_jobs: int | str = "auto",
    backend: str = "auto",
    **kwargs,
) -> GroundEffectSweepResult:
    """Sweep the height at fixed angle of attack and bank.

    Parameters
    ----------
    geometry : Aircraft or LiftingSurface
        The geometry.
    heights : sequence of float
        Heights above the ground [m] (each > 0), in the convention of ``height_ref``.
        Strictly increasing or strictly decreasing; a repeat or a change of
        direction raises InputError.
    alpha_deg : float
        Angle of attack [deg] (default 5.0).
    phi_deg : float
        Bank angle [deg].
    n_jobs : int or str
        Number of parallel workers, or ``"auto"``.
    backend : str
        Parallel backend, or ``"auto"``.
    **kwargs
        Solver options (``solver``, ``settings``, ``n_panels``, ``spacing``)
        and options of :meth:`GroundEffectSweep.run_sweep` (for example
        ``V_inf`` [m/s], ``rho`` [kg/m^3], ``ref_point`` [m],
        ``height_ref``).

    Returns
    -------
    GroundEffectSweepResult
        The grids of results.
    """
    sk, rk = _split_kwargs(kwargs)
    return GroundEffectSweep(geometry, n_jobs=n_jobs, backend=backend, **sk).run_sweep(
        heights=heights, alphas_deg=[alpha_deg], phis_deg=[phi_deg], **rk)


def sweep_roll(
    geometry: Aircraft | LiftingSurface,
    phis_deg: Sequence[float] | np.ndarray,
    heights: Sequence[float] | np.ndarray = (0.5, 1.0, 2.0),
    alpha_deg: float = 5.0,
    n_jobs: int | str = "auto",
    backend: str = "auto",
    **kwargs,
) -> GroundEffectSweepResult:
    """Sweep the bank angle at several heights.

    Parameters
    ----------
    geometry : Aircraft or LiftingSurface
        The geometry.
    phis_deg : sequence of float
        Bank angles [deg].
    heights : sequence of float
        Heights above the ground [m] (each > 0), in the convention of ``height_ref``.
        Strictly increasing or strictly decreasing; a repeat or a change of
        direction raises InputError.
    alpha_deg : float
        Angle of attack [deg] (default 5.0).
    n_jobs : int or str
        Number of parallel workers, or ``"auto"``.
    backend : str
        Parallel backend, or ``"auto"``.
    **kwargs
        Solver options (``solver``, ``settings``, ``n_panels``, ``spacing``)
        and options of :meth:`GroundEffectSweep.run_sweep` (for example
        ``V_inf`` [m/s], ``rho`` [kg/m^3], ``ref_point`` [m],
        ``height_ref``).

    Returns
    -------
    GroundEffectSweepResult
        The grids of results.
    """
    sk, rk = _split_kwargs(kwargs)
    return GroundEffectSweep(geometry, n_jobs=n_jobs, backend=backend, **sk).run_sweep(
        heights=heights, alphas_deg=[alpha_deg], phis_deg=phis_deg, **rk)


def sweep_alpha(
    geometry: Aircraft | LiftingSurface,
    alphas_deg: Sequence[float] | np.ndarray,
    heights: Sequence[float] | np.ndarray = (0.5, 1.0, 2.0),
    phi_deg: float = 0.0,
    n_jobs: int | str = "auto",
    backend: str = "auto",
    **kwargs,
) -> GroundEffectSweepResult:
    """Sweep the angle of attack at several heights.

    Parameters
    ----------
    geometry : Aircraft or LiftingSurface
        The geometry.
    alphas_deg : sequence of float
        Angles of attack [deg].
        Strictly increasing or strictly decreasing; a repeat or a change of
        direction raises InputError.
    heights : sequence of float
        Heights above the ground [m] (each > 0), in the convention of ``height_ref``.
        Strictly increasing or strictly decreasing; a repeat or a change of
        direction raises InputError.
    phi_deg : float
        Bank angle [deg].
    n_jobs : int or str
        Number of parallel workers, or ``"auto"``.
    backend : str
        Parallel backend, or ``"auto"``.
    **kwargs
        Solver options (``solver``, ``settings``, ``n_panels``, ``spacing``)
        and options of :meth:`GroundEffectSweep.run_sweep` (for example
        ``V_inf`` [m/s], ``rho`` [kg/m^3], ``ref_point`` [m],
        ``height_ref``).

    Returns
    -------
    GroundEffectSweepResult
        The grids of results.
    """
    sk, rk = _split_kwargs(kwargs)
    return GroundEffectSweep(geometry, n_jobs=n_jobs, backend=backend, **sk).run_sweep(
        heights=heights, alphas_deg=alphas_deg, phis_deg=[phi_deg], **rk)
