# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Section polar source driven by the Ventorum-2D viscous panel solver.

This module wraps the in-house two-dimensional coupled viscous-inviscid
panel solver into the SectionPolarSource protocol. It evaluates clean or
flapped section polars in free air or in ground effect.

The flap tuple is the same as in every section polar source:
``(x_hinge, y_hinge, deflection_deg)``, with the hinge position as a
fraction of the chord [-], the hinge height as a fraction of the local
thickness [-] (0 lower surface, 1 upper surface) and the deflection [deg],
positive trailing edge down. By default the coefficients and the Reynolds
number use the reference chord of the section, and the moment is taken
about the quarter-chord point on its chord line; for a flapped section
both belong to the section before the flap deflection (the reference of
thin-airfoil theory, Glauert 1927): the source passes the flapped
:class:`ventorum.airfoil.AirfoilShape`, which holds that reference
geometry. The options ``chord_ref`` and ``moment_ref`` override them.

Unit chord. Before the solve, the source moves the section to unit chord
with its leading edge at the origin: p -> (p - le) / c, with the leading
edge le and the chord c of the reference geometry
(:meth:`ventorum.airfoil.AirfoilShape.unit_chord_map`; for a shape without
a stored reference geometry, the leading edge is the point farthest from
the trailing-edge midpoint, the rule of
:meth:`ventorum.airfoil.AirfoilShape.normalized`). The map does not rotate
the section: the angle of attack is measured from the x axis of the
section as given. Thus a section of any size and position gives the same
polar, the height is in chords and the hinge is a fraction of the chord.
The VLM mean line (:meth:`ventorum.airfoil.AirfoilShape.normalized`) also
rotates the chord line onto the x axis. For a section whose chord line is
not parallel to the x axis the two angle frames differ by that angle (about
0.2 deg for NACA 4412, whose farthest point from the trailing edge is not
the NACA leading edge).

In free air and in ground effect the polar stores the surface pressure
lift in ``Cl_data`` [-] and the circulation lift ``2 Gamma / c`` [-] in
``Cl_circulation_data``. These values can differ even in free air. Use
``Cl_data`` at both heights to compute the ground effect on the force.

The cache key holds the package version, the solver revision
(``ventorum.panel2d.SOLVER_REVISION``) and a sha256 fingerprint of the source
files of the 2D packages (:func:`solver_fingerprint`), so a polar of an
older solver is never read back. When the 2D solver uses the optional
Tenuon kernels, the key also holds the name of this backend and its
capability key (:func:`ventorum.utils.tenuon.capability_key`, a hash of the
Tenuon version and of its features). The two kernel sets agree to round-off
only, and a polar comes back only for the kernels that made it. The source does
not store a polar when the kernels changed during its solve.

Sources: Drela, M. and Giles, M. B., 1987, Viscous-inviscid analysis of
transonic and low Reynolds number airfoils, AIAA Journal; Drela, M., 1989,
XFOIL: An analysis and design system for low Reynolds number airfoils;
Katz, J. and Plotkin, A., 2001, Low-Speed Aerodynamics, 2nd ed. (ground effect
by method of images); Glauert, H., 1927, Theoretical relationships for an
aerofoil with hinged flap, R&M 1095; Coulliette, C. and Plotkin, A., 1996,
Aerofoil ground effect revisited, The Aeronautical Journal 100 (lift
definitions in ground effect).
"""

from __future__ import annotations

import copy
import functools
import hashlib
import inspect
import logging
import sys
import warnings
from collections import defaultdict, deque
from collections.abc import Sequence
from contextlib import contextmanager
from contextvars import Context, ContextVar, copy_context
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from ventorum.aero.polar_cache import PolarCache
from ventorum.aero.polar_table import _SourcePolar
from ventorum.aero.xfoil_runner import check_flap
from ventorum.airfoil import AirfoilShape, airfoil
from ventorum.airfoil.naca import is_naca_designation
from ventorum.core.datatypes import TabulatedAirfoil
from ventorum.panel2d import kernels_tenuon
from ventorum.panel2d.solver import check_point
from ventorum.panel2d.viscous import (
    TWO_SOLUTION_NOTE,
    TransitionResolutionWarning,
    _RESOLUTION_CHECKS,
    _check_viscous_inputs,
    _warn_low_re,
    check_base_drag,
    check_chord_ref,
    solve_viscous,
)
from ventorum.utils import tenuon

#: Start texts of the notes of :func:`ventorum.panel2d.viscous.row_from_result` that
#: mark a converged angle whose loads must not be used: a near-wake sawtooth (a
#: probable false branch with too little circulation) and a transition point outside
#: its interval. The polar drops such an angle like a non-converged one. A closed
#: sharp trailing edge with two converged solutions is not dropped: the polar keeps
#: the solution that the sweep reached by continuation and carries the flag (see
#: :attr:`ventorum.core.datatypes.TabulatedAirfoil.two_solution_rating`).
_UNUSABLE_NOTES = ("near-wake sawtooth", "transition rule:")

#: End of the polar name when the polar comes from deflection continuation.
_CONTINUATION_MARK = "; deflection continuation"

__all__ = ["Ventorum2DPolarSource", "gap_mask", "solver_fingerprint", "solver_revision"]

#: Packages whose source files form the solver fingerprint.
_FINGERPRINT_PACKAGES = ("panel2d", "ibl2d", "airfoil")

#: Inputs of the 2D solver that :meth:`Ventorum2DPolarSource.polar` sets
#: itself; they are not accepted as options.
_NAMED_SOLVER_INPUTS = frozenset({"bodies", "alpha_deg", "Re", "mach", "height"})

# The public batch returns rows but emits its diagnostics as warnings.
# A process-wide recorder can take warnings from any other thread.
_CONTEXT_AWARE_WARNINGS = bool(getattr(sys.flags, "context_aware_warnings", False))
_warning_caller: ContextVar[Context | None] = ContextVar("v2d_warning_caller", default=None)


def _first_reason(result: Any) -> str:
    """Return the first reason of a failed direct flap sweep.

    Parameters
    ----------
    result : ViscousResult
        Result of the direct sweep.

    Returns
    -------
    str
        A note with the angle [deg] and the solver reason of the first row.
    """
    alphas = np.atleast_1d(np.asarray(result.alpha, dtype=float))
    reasons = getattr(result, "reason", None)
    if reasons is None or isinstance(reasons, str):
        reasons = [reasons or ""] * alphas.size
    first = next((i for i, r in enumerate(reasons) if r), 0)
    text = reasons[first] if alphas.size else ""
    angle = f" at alpha {alphas[first]:g} deg" if alphas.size else ""
    return f"direct flap sweep did not converge{angle}: {text or 'no reason given'}"


def solver_revision() -> str:
    """Return the revision of the 2D viscous solver.

    Returns
    -------
    str
        ``ventorum.panel2d.SOLVER_REVISION``, which the 2D package raises
        when a change of the solver can change a result.
    """
    import ventorum.panel2d as panel2d

    return str(panel2d.SOLVER_REVISION)


@functools.lru_cache(maxsize=1)
def solver_fingerprint() -> str:
    """Return a sha256 fingerprint of the source files of the 2D solver.

    The fingerprint covers the Python files of ``ventorum.panel2d``,
    ``ventorum.ibl2d`` and ``ventorum.airfoil`` (names and contents), so
    every code change of the solver, the boundary layer or the geometry
    gives a new cache key.

    Returns
    -------
    str
        Hex digest.
    """
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for package in _FINGERPRINT_PACKAGES:
        for path in sorted((root / package).glob("*.py")):
            digest.update(f"{package}/{path.name}\n".encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _package_version() -> str:
    """Return the version of the ventorum package."""
    import ventorum

    return str(getattr(ventorum, "__version__", "unknown"))


def _solver_option_names() -> set[str]:
    """Return the keyword options that the 2D viscous solver accepts."""
    params = inspect.signature(solve_viscous).parameters
    return {
        name
        for name, p in params.items()
        if p.kind in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        and name not in _NAMED_SOLVER_INPUTS
    }


#: Keyword options of the 2D viscous solver, read from its signature.
_SOLVER_OPTIONS = frozenset(_solver_option_names())


def _json_value(value: object) -> object:
    """Return *value* as a plain JSON type for the cache key."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_value(v) for v in np.asarray(value, dtype=object).ravel()]
    return repr(value)


def gap_mask(requested_deg: Sequence[float] | np.ndarray, kept_deg: Sequence[float] | np.ndarray) -> np.ndarray:
    """Return the gap mask of a polar: the table intervals that bridge a dropped angle.

    Parameters
    ----------
    requested_deg : array_like
        Requested angles of attack [deg].
    kept_deg : array_like
        Converged angles that the polar keeps [deg], a subset of
        *requested_deg*.

    Returns
    -------
    np.ndarray
        One bool per interval between neighbouring kept angles (sorted),
        shape ``(n_kept - 1,)``. True when a requested angle strictly
        inside the interval was dropped (see
        :attr:`ventorum.core.datatypes.TabulatedAirfoil.gap_mask`).
        Dropped angles below the first or above the last kept angle are
        outside the table and do not mark an interval.
    """
    req = np.unique(np.asarray(requested_deg, dtype=float))
    kept = np.unique(np.asarray(kept_deg, dtype=float))
    if kept.size < 2:
        return np.zeros(0, dtype=bool)
    # The nearest kept knot is on one side of the insertion point.
    pos = np.searchsorted(kept, req)
    is_kept = np.isclose(kept[np.maximum(pos - 1, 0)], req, rtol=0.0, atol=1e-6)
    is_kept |= np.isclose(kept[np.minimum(pos, kept.size - 1)], req, rtol=0.0, atol=1e-6)
    dropped = req[~is_kept]
    mask = np.zeros(kept.size - 1, dtype=bool)
    if dropped.size:
        idx = np.searchsorted(kept, dropped, side="right") - 1
        inside = (idx >= 0) & (idx < mask.size)
        mask[idx[inside]] = True
    return mask


def _unit_chord_settings(settings: dict[str, Any], origin: np.ndarray, scale: float) -> dict[str, Any]:
    """Return *settings* with ``chord_ref`` and ``moment_ref`` mapped to the unit-chord frame.

    Parameters
    ----------
    settings : dict
        Solver keywords of one call (see ``Ventorum2DPolarSource._settings``).
    origin : numpy.ndarray
        Leading edge of the section as given [chord units], shape (2,).
    scale : float
        Reference chord of the section as given [chord units].

    Returns
    -------
    dict
        A copy. ``chord_ref`` becomes ``chord_ref / scale`` and
        ``moment_ref`` becomes ``(moment_ref - origin) / scale``.
    """
    out = dict(settings)
    if "chord_ref" in out:
        out["chord_ref"] = float(out["chord_ref"]) / scale
    if "moment_ref" in out:
        x, y = out["moment_ref"]
        out["moment_ref"] = ((float(x) - float(origin[0])) / scale, (float(y) - float(origin[1])) / scale)
    return out


def _reference_key(shape: Any) -> list[float] | None:
    """Return the stored reference geometry of a shape for the cache key, or None."""
    ref = getattr(shape, "reference", None)
    if ref is None:
        return None
    return [*ref.leading_edge, *ref.trailing_edge, float(ref.chord_ref)]


@dataclass
class _Sweep:
    """Keep the clean and solved sections with the requested angles [deg]."""

    clean: AirfoilShape
    shape: AirfoilShape
    angles: np.ndarray
    inputs: dict[str, Any]
    settings: dict[str, Any]
    payload: dict[str, Any] | None
    can_continue: bool


def _kept_rows(requested, solved, usable):
    """Match the requested angles [deg] to usable rows, at most once per row."""
    # Both direct solvers return the input angles in order. Only a
    # different grid needs the search for the closest unused row.
    if np.array_equal(requested, solved):
        return np.flatnonzero(usable)
    used = set()
    kept = []
    for a in requested:
        dist = np.abs(solved - a)
        matches = np.flatnonzero(dist <= 1e-6)
        matches = matches[[int(m) not in used for m in matches]] if matches.size else matches
        if matches.size:
            idx = int(matches[np.argmin(dist[matches])])
            used.add(idx)
            if usable[idx]:
                kept.append(idx)
    return np.asarray(kept, dtype=int)


def _sequence_key(sweep: _Sweep) -> tuple:
    """Identify one physical continuation on the common angle grid.

    The prepared points and the stored reference set the chord, moment
    point and pivot. The solver has no other geometry inputs here.
    Keep the exact flow and solver settings. The name and the provider
    belong to the request and do not affect the 2D equations.
    """
    ref = _reference_key(sweep.shape)
    return (sweep.shape.coords.tobytes(), None if ref is None else tuple(ref),
            sweep.inputs["Re"], sweep.inputs["height"], tuple(sweep.settings.items()))


def _strip_warnings(groups, notes):
    """Collect one set of warnings per distinct physical sequence.

    The batch reports the resolution summary before failed angles.
    Only the original warning has the station intervals of the
    resolution check. The batch adds an input correction to each
    row reason before it returns the results.
    """
    # Match angle warnings by type and angle. Sequences with the
    # same warning at the same angle report it in submission order.
    angles = defaultdict(deque)
    summaries = deque()
    inputs = defaultdict(deque)
    prefix = "solve_viscous_batch: alpha = "
    for note in notes:
        text = str(note)
        if isinstance(note, TransitionResolutionWarning):
            summaries.append(note)
        elif text.startswith(prefix):
            angle, _, reason = text[len(prefix):].partition(" deg")
            kind = ("failure" if reason.startswith(" did not converge:")
                    else reason.removeprefix(": ").partition(":")[0])
            angles[kind, angle].append(note)
        else:
            inputs[text].append(note)

    output = []
    for rows in groups:
        issued = [queue.popleft() for text, queue in inputs.items() if queue and text in rows[0].reason]
        # The batch visits negative angles from zero downwards. The
        # direct source reports each warning type in input angle order.
        failures = (("failure", r) for r in rows if not r.converged)
        wake = (("near-wake sawtooth", r) for r in rows if r.converged and "near-wake sawtooth" in r.reason)
        transition = (("transition rule", r) for r in rows if r.converged
                      for part in r.reason.split("; ") if part.startswith("transition rule:"))
        two = ((r.reason[r.reason.index(TWO_SOLUTION_NOTE):].partition(":")[0], r)
               for r in rows if r.converged and TWO_SOLUTION_NOTE in r.reason)
        for kind, row in (*failures, *wake, *transition, *two):
            queue = angles[kind, f"{row.alpha:g}"]
            if queue:
                issued.append(queue.popleft())
        if summaries and any(value > limit for r in rows if r.converged
                             for key, _, limit in _RESOLUTION_CHECKS for value in getattr(r, key)):
            issued.append(summaries.popleft())
        output.append(issued)
    # Keep any solver diagnostic that has no matching row.
    for queue in (*inputs.values(), *angles.values(), summaries):
        for note in queue:
            _source_warning(note)
    return output


def _source_warning(note):
    """Keep the category and public text of a direct source warning."""
    message = str(note).replace("solve_viscous_batch:", "solve_viscous:", 1)
    warnings.warn(message, type(note), stacklevel=2)


def _two_solution_rating(res, index: int) -> str | None:
    """Return the two-solution trust rating of result row *index*, or None.

    Read the rating from ``details["two_solutions"]``. A result without
    details (a reduced row set) falls back to the note text.
    """
    details = getattr(res, "details", None)
    if isinstance(details, list):
        entry = details[index] if index < len(details) else {}
    elif isinstance(details, dict):
        entry = details
    else:
        entry = {}
    two = entry.get("two_solutions") if isinstance(entry, dict) else None
    if isinstance(two, dict) and two.get("trust_rating") is not None:
        return str(two["trust_rating"])
    reasons = getattr(res, "reason", None)
    if reasons is None or isinstance(reasons, str):
        reasons = [reasons or ""]
    reason = str(reasons[index]) if index < len(reasons) else ""
    if TWO_SOLUTION_NOTE not in reason:
        return None
    return "UNRELIABLE" if "Trust rating UNRELIABLE" in reason else "MODERATE"


def _two_solution_ratings(res, keep) -> np.ndarray | None:
    """Return the two-solution rating of each kept row (None if no row is flagged)."""
    ratings = np.array([_two_solution_rating(res, int(i)) for i in keep], dtype=object)
    return None if all(v is None for v in ratings) else ratings


class _SectionDiagnostics:
    """Match the message and category of a 2D diagnostic in a local warning filter.

    The warning filter calls the message pattern before the category
    check. Save a message only when both parts match. In particular, a
    different warning class can quote the text of a solver diagnostic.
    """

    def __init__(self, solver):
        self.prefix = solver + ": "
        self.notes = []
        self.pending = None

    def match(self, text):
        """Select the messages of the solver that runs in this context."""
        self.pending = None
        if text.startswith(("Irregular leading-edge curvature.", "Irregular surface curvature.")):
            self.pending = UserWarning(text)
        elif text.startswith(self.prefix):
            detail = text[len(self.prefix):]
            if detail.startswith("transition resolution:"):
                self.pending = TransitionResolutionWarning(text)
            elif detail.startswith("alpha = ") and detail.partition(" deg")[2].startswith(
                (" did not converge:", ": near-wake sawtooth:", ": transition rule:", ": two converged solutions")
            ):
                self.pending = UserWarning(text)
        return self.pending is not None

    def __subclasscheck__(self, category):
        pending = self.pending
        self.pending = None
        if type(pending) is not category:
            return False
        # A callback can quote a solver warning verbatim. Only the
        # solver entry point and its 2D helpers own these diagnostics.
        issuer = sys._getframe(1)
        if ((issuer.f_back is None or issuer.f_back.f_code is not _strip_batch.__code__)
                and not issuer.f_globals.get("__name__", "").startswith("ventorum.panel2d.")):
            return False
        self.notes.append(pending)
        return True


def _warning_filters():
    """Return the active filter list on interpreters with local or global filters."""
    get_filters = getattr(warnings, "_get_filters", None)
    return get_filters() if get_filters is not None else warnings.filters


@contextmanager
def _capture_warnings(solver):
    """Collect solver diagnostics without replacing the caller's warning handler."""
    # A nested source call must deliver its warnings to the original
    # caller, outside this batch's recorder.
    token = _warning_caller.set(copy_context())
    diagnostics = _SectionDiagnostics(solver)
    try:
        previous = _warning_filters()
        with warnings.catch_warnings():
            filters = _warning_filters()
            if filters is previous:
                # The interpreter does not expose the local filter list.
                yield None
                return
            # Use the same object for the message and category checks.
            # A non-match goes straight to the caller's filters and handler.
            filters.insert(0, ("ignore", diagnostics, diagnostics, None, 0))
            mutated = getattr(warnings, "_filters_mutated", None)
            if mutated is not None:
                mutated()
            yield diagnostics.notes
    except Exception:
        for note in diagnostics.notes:
            _source_warning(note)
        raise
    finally:
        _warning_caller.reset(token)


def _strip_batch(jobs, angles, coupled=False) -> list[_SourcePolar] | None:
    """Solve independent live strip sweeps on the common grid [deg].

    Keep each continuation sequence intact. The CPU batch uses the
    measured panel2d worker plan. Use the direct sources if the
    interpreter cannot record the warnings of this call in isolation.
    V1 needs the reference arithmetic for strip residuals and moments.
    """
    from ventorum.panel2d import vii

    # Respect custom polar methods and the disk cache. A section with
    # at most 120 points can need a second solve mesh (see _sparse_mesh).
    # Keep the direct solver for that check and for the low-Re LU order.
    if any(type(src) is not Ventorum2DPolarSource or src._cache is not None
           or src._n_panels < 120 or re <= vii._FULL_LU_RE for src, _, re, _, _ in jobs):
        return None

    from ventorum import gpu

    device = "cuda" if gpu.get_device() == "gpu" and gpu.available() else "cpu"
    if device == "cuda" and (coupled or any(flap is not None and height is not None
                                            for _, _, _, flap, height in jobs)):
        # Even a converged clean section can change which side of the
        # tolerance a residual falls on. This also changes the next start.
        logging.getLogger(__name__).debug(
            "Use CPU float64 for live 2D sections to preserve V1 stopping decisions and section moments."
        )
        device = "cpu"
    if not _CONTEXT_AWARE_WARNINGS:
        logging.getLogger(__name__).debug(
            "Use direct 2D sources because warning capture is process-wide."
        )
        return None

    from ventorum.panel2d.viscous_batch import ViscousCase, solve_viscous_batch

    requests = []
    indices = {}
    sweeps = []
    cases = []
    for src, section, re, flap, height in jobs:
        sweep = src._prepare(section, re, angles, 0.0, flap, height, {})
        key = _sequence_key(sweep)
        if key not in indices:
            indices[key] = len(sweeps)
            sweeps.append(sweep)
            opts = sweep.settings.copy()
            opts.pop("backend")
            cases.extend(ViscousCase(sweep.shape, float(a), re, height=height, **opts) for a in sweep.angles)
        requests.append((src, sweep, indices[key]))

    with _capture_warnings("solve_viscous_batch") as notes:
        if notes is None:
            logging.getLogger(__name__).debug("Use direct 2D sources because local warning filters are unavailable.")
            return None
        rows = solve_viscous_batch(cases, device=device, dtype="float64")

    size = len(sweeps[0].angles)
    groups = [rows[start:start + size] for start in range(0, len(rows), size)]
    messages = _strip_warnings(groups, notes)
    results = []
    for sweep, group, issued in zip(sweeps, groups, messages, strict=True):
        # CUDA round-off can change the retry path and the failure
        # reason. Only that sequence needs the direct continuation.
        if device == "cuda" and any(not r.converged or any(t in r.reason for t in _UNUSABLE_NOTES)
                                    for r in group):
            with _capture_warnings("solve_viscous") as issued:
                res = solve_viscous(sweep.shape, sweep.angles, sweep.inputs["Re"], mach=0.0,
                                    height=sweep.inputs["height"], **sweep.settings)
        else:
            res = SimpleNamespace(**{
                name: [getattr(row, name) for row in group]
                for name in ("alpha", "Cl", "Cl_circulation", "Cd", "Cm", "converged", "reason")
            }, details=[getattr(row, "details", {}) for row in group])
        results.append((res, issued))

    # Each request keeps its own provider, input geometry and retry.
    polars = []
    for src, sweep, index in requests:
        res, issued = results[index]
        for note in issued:
            _source_warning(note)
        polars.append(src._finish(sweep, res))
    return polars


def _one_kernel_set(payload: dict[str, Any], res: Any) -> bool:
    """Return True when the solve used the kernels of its cache key from start to end.

    Another thread can change the kernel selection during a solve. The polar
    then has values of two kernel sets and fits no key. The solver reports a
    solve with a Tenuon kernel in ``details["dispatch"]`` of each angle.
    """
    selected = "kernel_backend" in payload
    if kernels_tenuon.is_enabled() is not selected:
        return False
    rows = getattr(res, "details", None) or ()
    return selected or not any(row.get("dispatch", {}).get("backend") == "tenuon" for row in rows)


class Ventorum2DPolarSource:
    """Section polar source that runs the Ventorum-2D panel solver.

    Parameters
    ----------
    cache : bool, None or PolarCache
        True (default) uses a :class:`PolarCache` in the default folder.
        A PolarCache instance uses that folder. False or None disables
        caching.
    n_panels : int
        Number of panels [-] of the solved section. Default is 160. A NACA
        designation is generated with an odd point count, then repaneled
        when needed to give exactly ``n_panels`` panels. A coordinate
        section (points, a coordinate file or an AirfoilShape) with exactly
        ``n_panels + 1`` points is solved with its own nodes, at any node
        spacing; a coordinate section with another point count is repaneled
        to ``n_panels`` panels. So two coordinate sets of one shape can give
        different polars when only one of them has ``n_panels + 1`` points.
        To solve a coordinate section on the repaneled nodes, give it
        another point count, or repanel it first with
        ``AirfoilShape.repanel(n_panels=...)``.
    ncrit : float
        Critical amplification exponent [-] for transition. Default is 9.0.
    xtr : tuple of (float, float)
        Forced transition locations (upper, lower) as fraction of chord [-]:
        the x/c of ``xtr`` of :func:`solve_viscous` (projection on the
        chord line of the reference geometry, over the reference chord
        ``chord_ref``). Default is (1.0, 1.0).
    backend : {"numpy"}
        Computational backend. Default is "numpy".

    Attributes
    ----------
    supports_ground : bool
        True: :meth:`polar` takes the ``height`` keyword.
    last_dropped : int
        Number of requested angles that did not converge in the last
        :meth:`polar` call (the polar name also states it). The polar
        keeps the intervals that bridge a dropped angle in its gap mask
        (:attr:`ventorum.core.datatypes.TabulatedAirfoil.gap_mask`).
    last_flap_continuation : bool
        True when the last :meth:`polar` call used the deflection
        continuation after a failed flap sweep. The polar name then
        ends with "; deflection continuation".
    last_notes : tuple of str
        Notes of the last :meth:`polar` call. After a deflection
        continuation, this holds the first reason of the failed direct
        sweep. A polar from the cache has no notes.
    """

    supports_ground: bool = True

    def __init__(
        self,
        cache: bool | None | PolarCache = True,
        n_panels: int = 160,
        ncrit: float = 9.0,
        xtr: tuple[float, float] = (1.0, 1.0),
        backend: str = "numpy",
    ) -> None:
        if isinstance(cache, PolarCache):
            self._cache: PolarCache | None = cache
        elif cache is True:
            self._cache = PolarCache()
        elif cache is False or cache is None:
            self._cache = None
        else:
            raise TypeError(
                f"cache must be True, False, None or a PolarCache, got {cache!r}."
            )
        try:
            n_pan = int(n_panels)
        except (TypeError, ValueError):
            raise ValueError(
                f"n_panels must be an integer, got {n_panels!r}."
            ) from None
        if n_pan < 2:
            raise ValueError(f"n_panels must be at least 2, got {n_pan}.")
        _check_viscous_inputs(ncrit=ncrit, xtr=xtr)
        if backend != "numpy":
            raise ValueError(f"backend must be 'numpy', got {backend!r}.")
        self._n_panels = n_pan
        self._ncrit = float(ncrit)
        self._xtr = (float(xtr[0]), float(xtr[1]))
        self._backend = str(backend)
        self.last_dropped: int = 0
        self.last_flap_continuation: bool = False
        self.last_notes: tuple[str, ...] = ()

    def _settings(self, options: dict[str, object]) -> dict[str, Any]:
        """Return the solver keywords of one call (defaults, then *options*)."""
        settings: dict[str, Any] = {
            "ncrit": self._ncrit,
            "xtr": self._xtr,
            "backend": self._backend,
            "tol": 1e-6,
            "max_iter": 50,
        }
        unknown = set(options) - _SOLVER_OPTIONS
        if unknown:
            raise ValueError(
                f"Unknown Ventorum-2D option(s) {sorted(unknown)}; allowed: "
                f"{sorted(_SOLVER_OPTIONS)}."
            )
        settings.update(options)
        _check_viscous_inputs(ncrit=settings["ncrit"], xtr=settings["xtr"],
                              tol=settings["tol"], max_iter=settings["max_iter"])
        settings["ncrit"] = float(settings["ncrit"])
        settings["xtr"] = tuple(float(v) for v in settings["xtr"])  # type: ignore[union-attr]
        settings["backend"] = str(settings["backend"])
        # The reference values: None is the default (left out of the key);
        # a given value is checked and stored as plain floats.
        if settings.get("chord_ref") is None:
            settings.pop("chord_ref", None)
        else:
            settings["chord_ref"] = check_chord_ref(settings["chord_ref"])
        if settings.get("moment_ref") is None:
            settings.pop("moment_ref", None)
        else:
            settings["moment_ref"] = check_point(settings["moment_ref"], "moment_ref")
        # The base drag option: False is the default (left out of the key,
        # so that the key of a default polar does not change).
        base_drag = settings.pop("base_drag", False)
        check_base_drag(base_drag)
        if base_drag:
            settings["base_drag"] = True
        return settings

    def describe(self, **options: object) -> dict[str, Any]:
        """Return the name, the options and the version of this source.

        Polar tables record this dictionary as their provenance.

        Parameters
        ----------
        **options
            Per-call solver options to include (see :meth:`polar`).

        Returns
        -------
        dict
            ``{"source": "Ventorum2DPolarSource", "options": {...},
            "version": str}``. The version holds the package version, the
            solver revision and the first 12 characters of the solver
            fingerprint.
        """
        settings = self._settings(dict(options))
        opts = {"n_panels": self._n_panels}
        opts.update({k: _json_value(v) for k, v in sorted(settings.items())})
        version = (
            f"ventorum {_package_version()}, solver revision {solver_revision()}, "
            f"fingerprint {solver_fingerprint()[:12]}"
        )
        return {"source": type(self).__name__, "options": opts, "version": version}

    def _run_panel2d_table(self, run_one, jobs, workers, n_requested):
        """Run complete polars in grid order with the viscous batch plan."""
        from ventorum.panel2d import vii
        from ventorum.utils import parallel

        # Keep the original LU order for sensitive low-Re polars.
        indices = [i for i, (re, _, _) in enumerate(jobs) if re > vii._FULL_LU_RE]
        polars = [run_one(job) if job[0] <= vii._FULL_LU_RE else None for job in jobs]
        plan = parallel._panel2d_plan(len(indices), workers)
        if plan.source == "default" and workers is None and len(indices) > 1:
            # Keep the table builder's default within the process budget.
            import os

            workers = min(parallel.cpu_cores(), max(1, (os.cpu_count() or 2) - 1))
            plan = parallel._panel2d_plan(len(indices), workers)
        results = parallel._run_panel2d_cases(run_one, [jobs[i] for i in indices], plan)
        for i, polar in zip(indices, results):
            polars[i] = polar
        # A worker can finish out of order. Report the count of the last
        # grid point, as in a serial build.
        if polars[-1] is not None:
            self.last_dropped = int(n_requested - np.size(polars[-1].alpha))
        return polars

    def polar(
        self,
        section: Any,
        Re: float,
        alphas_deg: Sequence[float] | np.ndarray,
        *,
        mach: float = 0.0,
        flap: tuple[float, float, float] | None = None,
        height: float | None = None,
        **options: object,
    ) -> TabulatedAirfoil:
        """Return the Ventorum-2D section polar for the requested angles.

        Parameters
        ----------
        section : str, np.ndarray or AirfoilShape
            A NACA designation string, coordinates of shape (N, 2) in
            Selig order [any length unit], or an AirfoilShape instance.
            The section can have any size and position: the source moves
            it to unit chord with the leading edge at the origin, without
            a rotation (see the module docstring).
        Re : float
            Reynolds number [-].
        alphas_deg : sequence of float
            Angles of attack [deg]. The solver sweeps from 0 in both
            directions with continuation. If no angle converges with a
            nonzero flap deflection, the source retries the sweep with
            :func:`~ventorum.panel2d.viscous.solve_viscous_flapped`.
            This starts at zero deflection and uses the same target mesh.
            Each angle can then use up to 20 times the work budget of one
            angle. An explicit positive ``work_budget`` prevents this
            extra solve.
        mach : float
            Mach number [-]. Must be 0.0.
        flap : tuple or None
            ``(x_hinge, y_hinge, deflection_deg)``: hinge position as a
            fraction of the chord from the leading edge [-] (x of the
            unit-chord section), hinge height as a fraction of the local
            thickness [-] (0 lower surface, 1 upper surface) and
            deflection [deg], positive down.
        height : float or None
            Height above the ground in chords [-] of the reference point
            of the 2D solver (its default pivot, the quarter-chord point on
            the chord line of the section before a flap deflection), for
            a section of any size. None means free air.
        **options
            Extra keywords forwarded to :func:`solve_viscous` (for example
            ``ncrit``, ``xtr``, ``max_iter``, ``tol``, ``wake_length``,
            ``chord_ref`` and ``moment_ref``). ``chord_ref`` [chord units]
            is the reference chord of the coefficients and of the
            Reynolds number; ``moment_ref`` [chord units] is the moment
            reference point (x, y) in the frame of the section as given
            (before the unit-chord map, the repaneling and the flap
            deflection; the source maps both with the section). Both win over the reference geometry of the
            section and are part of the cache key. Unknown names are
            refused. A named input given twice (for example ``Re``) is a
            TypeError of the call itself.

        Returns
        -------
        TabulatedAirfoil
            The section polar over the converged requested angles. Angles
            are in radians. Non-converged angles are dropped, and also
            converged angles whose reason holds a near-wake sawtooth note
            or a transition rule note (their loads must not be used). An
            angle of a closed sharp trailing edge with two converged
            solutions stays, with the solution that the sweep reached by
            continuation; its trust rating is in `two_solution_rating`. The
            polar name states the Newton tolerance ``tol`` of the solve
            (default 1e-6, the default of :func:`solve_viscous`); the
            tolerance is also in the options of
            :meth:`describe` and in the cache key. The polar
            name and :attr:`last_dropped` give the number of dropped
            angles, and the gap
            mask of the polar marks each table interval that bridges a
            dropped angle (a lookup there gives a warning, once per
            polar). In free air and in ground effect, ``Cl_data`` holds
            the pressure lift [-] and ``Cl_circulation_data`` holds the
            circulation lift ``2 Gamma / c`` [-].
        """
        sweep = self._prepare(section, Re, alphas_deg, mach, flap, height, options)
        if isinstance(sweep, _SourcePolar):
            return sweep
        res = solve_viscous(
            sweep.shape, sweep.angles, sweep.inputs["Re"], mach=0.0,
            height=sweep.inputs["height"], **sweep.settings,
        )
        return self._finish(sweep, res)

    def _prepare(self, section, Re, alphas_deg, mach, flap, height, options) -> _Sweep | _SourcePolar:
        """Check a request and return the cached polar or the inputs of the 2D sweep."""
        try:
            mach_val = float(mach)
        except (TypeError, ValueError):
            raise ValueError(f"mach must be a float, got {mach!r}.") from None
        if abs(mach_val) > 1e-12:
            raise ValueError(
                f"Only mach=0.0 is supported in Ventorum2DPolarSource, got mach={mach}."
            )
        try:
            re_val = float(Re)
        except (TypeError, ValueError):
            raise ValueError(f"Re must be a float, got {Re!r}.") from None
        if not np.isfinite(re_val) or re_val <= 0.0:
            raise ValueError(f"Re must be positive, got {Re}.")
        alphas = np.atleast_1d(np.asarray(alphas_deg, dtype=float))
        if alphas.size == 0:
            raise ValueError("alphas_deg must hold at least one angle [deg].")
        if not np.all(np.isfinite(alphas)):
            raise ValueError("alphas_deg must hold finite values only.")
        h_val: float | None = None
        if height is not None:
            try:
                h_val = float(height)
            except (TypeError, ValueError):
                raise ValueError(
                    f"height must be a float, got {height!r}."
                ) from None
            if not np.isfinite(h_val) or h_val <= 0.0:
                raise ValueError(f"height must be positive, got {height}.")

        flap_tup = check_flap(flap)
        self.last_flap_continuation = False
        self.last_notes = ()
        settings = self._settings(dict(options))
        # Deflection continuation has a separate work budget per step.
        can_continue = flap_tup is not None and flap_tup[2] != 0.0 and not settings.get("work_budget")

        if isinstance(section, str) and is_naca_designation(section):
            # The generator needs an odd point count. The common repanel
            # step below supplies the exact requested count for odd panels.
            shape = airfoil(section, n_points=self._n_panels + 1 + self._n_panels % 2)
            key_section: object = section.strip().lower()
        else:
            # Coordinates or a coordinate file: the factory takes no generator
            # options, and the cache key uses the points, not the file name.
            shape = airfoil(section)
            key_section = None
        # The section goes to unit chord with its leading edge at the origin
        # (no rotation), so that the height is in chords and the hinge is a
        # fraction of the chord. The reference options get the same map.
        # Repeat the original map exactly once on each extension. The
        # reference values here are still in the input section frame.
        inputs = dict(section=copy.deepcopy(shape), Re=re_val, mach=mach_val,
                      flap=flap_tup, height=h_val, **settings)
        origin, scale = shape.unit_chord_map()
        shape = shape.to_unit_chord()
        settings = _unit_chord_settings(settings, origin, scale)
        if self._cache is not None and key_section is None:
            key_section = [
                [round(float(v), 9) for v in row] for row in shape.coords
            ]

        # The key uses the original unit-chord points and the requested
        # panel count and flap. Only a cache miss needs the solved shape.
        unique_req = np.unique(alphas)
        payload: dict[str, Any] | None = None
        if self._cache is not None:
            payload = {
                "source": type(self).__name__,
                "package_version": _package_version(),
                "solver_revision": solver_revision(),
                "solver_fingerprint": solver_fingerprint(),
                "section": key_section,
                # The polars of the section as given (before the unit-chord map) are not read back.
                "section_frame": "unit chord, leading edge at the origin, not rotated",
                "reference": _reference_key(shape),
                "Re": float(re_val),
                "mach": float(mach_val),
                "flap": None if flap_tup is None else list(flap_tup),
                "height": h_val,
                "alphas_deg": [round(float(v), 9) for v in unique_req],
                "n_panels": self._n_panels,
                "options": {k: _json_value(v) for k, v in sorted(settings.items())},
            }
            if can_continue:
                # The solver fingerprint does not cover the polar source.
                # An old empty polar must not prevent the retry.
                payload["flap_continuation"] = True
            if kernels_tenuon.is_enabled():
                # The default kernels have no entry, so their old cache files stay valid.
                payload["kernel_backend"] = {"name": "tenuon", "capability_key": tenuon.capability_key()}
            hit = self._cache.get(payload)
            # An old free-air entry can hold circulation lift in Cl_data.
            if hit is not None and hit.Cl_circulation_data is not None:
                # The cached polar holds the converged angles only: the requested
                # angles give the dropped angles and the gap mask again.
                dropped = int(unique_req.size - np.atleast_1d(hit.alpha).size)
                self.last_dropped = dropped
                self.last_flap_continuation = hit.name.endswith(_CONTINUATION_MARK)
                if dropped:
                    hit.gap_mask = gap_mask(unique_req, np.degrees(np.atleast_1d(hit.alpha)))
                # The cache file does not hold the height: it is a part of the key.
                hit.h_over_c = h_val
                _warn_low_re((), re_val, "Ventorum2DPolarSource.polar")
                return _SourcePolar.wrap(hit, self, unique_req, **inputs)

        # A section with n_panels + 1 points keeps its own nodes.
        if len(shape.coords) != self._n_panels + 1:
            shape = shape.repanel(n_panels=self._n_panels)

        # The flapped shape holds the reference geometry of the section
        # before the deflection (reference chord and moment point).
        clean = shape
        if flap_tup is not None:
            shape = shape.with_flap(
                x_hinge=flap_tup[0],
                deflection=flap_tup[2],
                y_hinge=flap_tup[1],
            )

        return _Sweep(clean, shape, unique_req, inputs, settings, payload, can_continue)

    def _finish(self, sweep: _Sweep, res: Any) -> _SourcePolar:
        """Apply the flap retry and the same row checks to direct and batched solutions."""
        inputs, settings, unique_req = sweep.inputs, sweep.settings, sweep.angles
        re_val, h_val, flap_tup = inputs["Re"], inputs["height"], inputs["flap"]
        self.last_flap_continuation = False
        self.last_notes = ()
        # Without a converged angle the sweep has no warm start. Approach
        # the same section in deflection, then apply the usual row checks.
        if sweep.can_continue and not np.any(res.converged):
            from ventorum.panel2d.viscous import solve_viscous_flapped

            # These two options only affect input conditioning and output
            # on a separate solve mesh. A stored flap reference excludes both.
            retry = settings.copy()
            retry.pop("check_input", None)
            retry.pop("return_solve_mesh", None)
            self.last_flap_continuation = True
            self.last_notes = (_first_reason(res),)
            res = solve_viscous_flapped(
                sweep.clean, unique_req, re_val, x_hinge=flap_tup[0], y_hinge=flap_tup[1],
                deflection_deg=flap_tup[2], mach=0.0, height=h_val, **retry,
            )

        res_alphas = np.atleast_1d(np.asarray(res.alpha, dtype=float))
        res_cls = np.atleast_1d(np.asarray(res.Cl, dtype=float))
        res_cds = np.atleast_1d(np.asarray(res.Cd, dtype=float))
        res_cms = np.atleast_1d(np.asarray(res.Cm, dtype=float))
        res_circ = np.atleast_1d(np.asarray(res.Cl_circulation, dtype=float))
        res_conv = np.atleast_1d(np.asarray(res.converged, dtype=bool))
        reasons = getattr(res, "reason", None)
        if reasons is None or isinstance(reasons, str):
            reasons = [reasons or ""] * res_conv.size
        res_usable = res_conv & np.array([not any(note in r for note in _UNUSABLE_NOTES) for r in reasons],
                                         dtype=bool)

        keep = _kept_rows(unique_req, res_alphas, res_usable)
        kept_alphas = res_alphas[keep]

        n_requested = unique_req.size
        dropped = n_requested - len(kept_alphas)
        self.last_dropped = dropped

        h_str = "free air" if h_val is None else f"{h_val:g}"
        # The Newton tolerance of the solve is part of the provenance: a
        # polar can be computed with a tolerance other than the default (1e-6).
        name = (
            f"Ventorum-2D {sweep.shape.name} Re={re_val:.6g} h={h_str} "
            f"tol={float(settings['tol']):g} "
            f"({dropped} of {n_requested} alpha dropped)"
        )
        if self.last_flap_continuation:
            name += _CONTINUATION_MARK
        polar = TabulatedAirfoil(
            name=name,
            alpha=np.radians(kept_alphas),
            Cl_data=res_cls[keep],
            Cd_data=res_cds[keep],
            Cm_data=res_cms[keep],
            Re=re_val,
            Cl_circulation_data=res_circ[keep],
            gap_mask=gap_mask(unique_req, kept_alphas) if dropped else None,
            two_solution_rating=_two_solution_ratings(res, keep),
            h_over_c=h_val,
        )

        if sweep.payload is not None and self._cache is not None and _one_kernel_set(sweep.payload, res):
            self._cache.put(sweep.payload, polar)

        return _SourcePolar.wrap(polar, self, unique_req, **inputs)
