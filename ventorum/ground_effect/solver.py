# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""
Single-point ground-effect analysis.

Model
-----
* The ground is a flat plane parallel to the free stream (level flight). The
  aircraft keeps its body axes; the plane is tilted in body axes by the
  angle of attack, turned about the free stream by the bank angle, and placed
  at the requested height (see :func:`ventorum.aero.system.make_ground_plane`).
* The image method makes the velocity normal to the ground zero. The wake
  leaves the trailing edge parallel to the ground.
* Lifting surfaces are thin (no thickness) and inviscid. At small gaps and
  low lift, a real thick section gains less lift than the sheet, or loses
  lift (suction under the wing; J. W. Paulson, Jr. and S. O. Kjelgaard,
  NASA TP-2068, 1982). This model cannot show that. The trust score warns
  below h_min/c = 0.3, and it lowers the rating of a thick wing at low lift
  (:mod:`ventorum.core._thick_wing`).

Solver limits
-------------
* Vortex-lattice method (default): the number of chordwise panels is chosen
  so that a panel is not longer than the smallest gap (``n_chord=None``).
  :class:`~ventorum.ground_effect.GroundEffectSweep` uses the count of
  the lowest height for all cases.
* Lifting-line solvers (``"linear"``, ``"nonlinear"``): one horseshoe per
  strip cannot follow the chordwise variation of the image flow. They are
  refused below h_min/c = 1. Up to h_min/c = 2 a note compares their lift
  increment with the vortex lattice for sections without camber: the linear
  solver agrees, and the nonlinear solver gives a larger increment
  (``validation/lifting_line_ground.py``). With camber, the difference can
  be larger.
* The Fourier solver has no ground effect.
"""

from __future__ import annotations

import time
from typing import Any, Literal
from collections.abc import Sequence

import numpy as np

from ventorum.aero.system import (
    GroundPlane,
    freestream_direction,
    lift_direction,
    make_ground_plane,
)
from ventorum.core.datatypes import (
    Aircraft,
    DiscretizedSurface,
    FlightCondition,
    LiftingSurface,
    SolverSettings,
)
from ventorum.core.constants import RHO_SL
from ventorum.geometry.lattice import VortexLattice, _rotate_flap_points, lattice_to_discretized
from ventorum.ground_effect.state import GroundEffectCondition, GroundEffectResult
from ventorum.solvers.factory import make_solver, resolve_solver_type
from ventorum.core.errors import GroundStrikeError, ValidityError
from ventorum.utils.validation import validate_aircraft
from ventorum.utils.vec import cross3

from ventorum.solvers.lattice_base import (  # noqa: E402
    LLT_GE_MIN_H_OVER_C, _ground_chord, ground_probe_count, ground_probe_lattice,
)


def _as_aircraft(geometry: Aircraft | LiftingSurface) -> Aircraft:
    if isinstance(geometry, Aircraft):
        return geometry
    if isinstance(geometry, LiftingSurface):
        return Aircraft(name="GroundEffectWing", surfaces=[geometry])
    if isinstance(geometry, (list, tuple)) and geometry and isinstance(geometry[0], DiscretizedSurface):
        raise TypeError(
            "analyze_ground_effect needs the Aircraft or LiftingSurface definition (section data and "
            "chordwise geometry); a list of DiscretizedSurface is no longer accepted."
        )
    raise TypeError(f"Unsupported geometry type {type(geometry).__name__}.")


def _refuse_panel3d(canonical: str) -> None:
    """Refuse the solvers that the ground-effect helpers do not support.

    Parameters
    ----------
    canonical : str
        Canonical solver name from :func:`resolve_solver_type`.

    Raises
    ------
    ValidityError
        For the Fourier solver (no ground effect) and for the 3D panel method
        (use ``ventorum.analyze`` with ``FlightCondition(h=...)``).
    """
    if canonical == "fourier":
        raise ValidityError("The Fourier solver has no ground effect. Use solver='vlm'.")
    if canonical == "panel3d":
        raise ValidityError(
            "The ground-effect helpers support the lattice solvers ('vlm', 'linear', 'nonlinear'). For the "
            "3D panel method in ground effect, use ventorum.analyze with FlightCondition(h=...)."
        )


def plane_reference(aircraft: Aircraft, ref_point: np.ndarray, height_ref: str) -> tuple[np.ndarray, str]:
    """Return the reference point [m] and the height mode for :func:`make_ground_plane`.

    For ``'qc'`` and ``'te'`` the point is the root of the main surface
    (:meth:`Aircraft.root_point`) and the mode is ``'ref'``.

    Raises
    ------
    ValueError
        If *height_ref* is not ``'ref'``, ``'min'``, ``'qc'`` or ``'te'``.
    """
    if height_ref in ("qc", "te"):
        return aircraft.root_point(height_ref), "ref"
    if height_ref not in ("ref", "min"):
        raise ValueError(f"Unknown height_ref={height_ref!r}; use 'ref', 'min', 'qc' or 'te'.")
    return np.asarray(ref_point, dtype=float), height_ref


def _probe_plane(probe, h, alpha, beta, phi, ref_point, height_ref):
    """Place the ground at height h [m]. Include the skin for minimum height."""
    gp = make_ground_plane(probe, h, alpha, beta, phi, ref_point=ref_point, height_ref=height_ref)
    if height_ref == "min" and "probe_bodies" in probe.geom_cache:
        from ventorum.bodies.clearance import probe_gap

        gp.offset += probe_gap(probe, gp, h) - h
    return gp


def place_ground(
    aircraft: Aircraft,
    settings: SolverSettings,
    h: float,
    alpha: float,
    beta: float,
    phi: float,
    ref_point: np.ndarray,
    height_ref: str,
) -> tuple[GroundPlane, VortexLattice]:
    """Make the ground plane for one attitude and height.

    Parameters
    ----------
    aircraft : Aircraft
        The aircraft.
    settings : SolverSettings
        Solver settings for the probe lattice.
    h : float
        Height above the ground [m] of the point that *height_ref* selects.
    alpha : float
        Angle of attack [rad].
    beta : float
        Sideslip angle [rad].
    phi : float
        Bank angle [rad].
    ref_point : numpy.ndarray
        Moment reference point [m], shape (3,).
    height_ref : {'ref', 'min', 'qc', 'te'}
        Point that has the height *h*. See :func:`plane_reference`.

    Returns
    -------
    gp : GroundPlane
        The ground plane in body axes.
    probe : VortexLattice
        Probe lattice used to place the ground, with deflected flap points
        and mean-line points. With a control or a mean line and an
        automatic chordwise count, it is the lattice of the solve.
    """
    probe = ground_probe_lattice(aircraft, settings)
    p, mode = _probe_reference(aircraft, ref_point, height_ref, probe)
    gp = _probe_plane(probe, h, alpha, beta, phi, p, mode)
    if settings.n_chord is None and ground_probe_count(aircraft, settings) > 1:
        # Controls and mean lines put points between the edges: place the
        # ground again on the lattice of the solve (its automatic count).
        condition = FlightCondition(V_inf=1.0, alpha=alpha, beta=beta, phi=phi)
        count = make_solver("vlm").resolve_n_chord(aircraft, settings, condition, gp, ref_point)
        final_settings = settings.clone()
        final_settings.n_chord = count
        return place_ground(aircraft, final_settings, h, alpha, beta, phi, ref_point, height_ref)
    return gp, probe


def _probe_reference(aircraft, ref_point, height_ref, probe):
    """Return the height reference point [m] after the root flap rotation."""
    point, mode = plane_reference(aircraft, ref_point, height_ref)
    if height_ref not in ("qc", "te") or probe.n_chord < 2:
        return point, mode
    main = aircraft.main_surface_index()
    root_le = aircraft.root_point("te") - (aircraft.root_point("te") - aircraft.root_point("qc")) / 0.75
    # Select the original half of the main surface at its root. The two
    # copies of an antisymmetric control can have different root points.
    strips = np.flatnonzero(probe.strip_surface == main)
    surface = aircraft.surfaces[main]
    right = not surface.mirror_y
    candidates = strips[probe.strip_is_right[strips] == right]
    if candidates.size:
        strips = candidates
    d_left = np.linalg.norm(probe.le_left[strips] - root_le, axis=1)
    d_right = np.linalg.norm(probe.le_right[strips] - root_le, axis=1)
    idx = int(np.argmin(np.minimum(d_left, d_right)))
    strip = int(strips[idx])
    side = 0 if d_left[idx] <= d_right[idx] else 1
    fraction = 0.25 if height_ref == "qc" else 1.0
    for info in probe.control_info:
        eta = abs(probe.eta[strip])
        if (info["mode"] != "chordwise" or info["surface"] != surface.name
                or not info["eta_start_eff"] - 1e-9 < eta < info["eta_end_eff"] + 1e-9):
            continue
        if fraction <= info["hinge_x_c_eff"]:
            break
        origin, end = probe.geom_cache["flap_hinges"][strip]
        axis = (end - origin) / np.linalg.norm(end - origin)
        delta = info["deflection_rad"]
        if not info["symmetric"] and not probe.strip_is_right[strip]:
            delta = -delta
        if (height_ref == "qc" and surface.is_symmetric and not info["symmetric"]
                and info["eta_start_eff"] == 0.0 and delta != 0.0):
            # The antisymmetric root join cancels the root-node rotation.
            # The quarter chord keeps its original point at that node.
            angle = probe.geom_cache["flap_field"]["angle"][strip, side]
            if angle == 0.0:
                return point, mode
        if height_ref == "te":
            # The lattice applies the join angle and the central node axis.
            # Keep the original arithmetic when the root flap does not turn.
            angle = probe.geom_cache["flap_field"]["angle"][strip, side]
            if delta != 0.0 or angle != 0.0:
                return (probe.te_left[strip] if side == 0 else probe.te_right[strip]).copy(), mode
        point = _rotate_flap_points(point[None, :], origin, axis, delta)[0]
        break
    return point, mode


def reference_surface_indices(aircraft: Aircraft) -> list[int]:
    """Return the indices in ``aircraft.surfaces`` of the main surface and its mirror copies."""
    refs = aircraft.reference_surfaces()
    return [i for i, s in enumerate(aircraft.surfaces) if any(s is r for r in refs)]


def clearance_info(
    probe: VortexLattice,
    gp: GroundPlane,
    ref_point: np.ndarray,
    surface_indices: Sequence[int] = (0,),
) -> dict[str, float]:
    """Clearances [m] to the ground.

    The tip clearances are at the spanwise edges with the smallest and the
    largest y of the reference surfaces (*surface_indices*, the main surface
    and its mirror copies), so that a pair of mirrored half wings gives the
    two real tips. Use all the chordwise nodes on each selected edge,
    including the hinge of a deflected flap.
    """
    pts = probe.all_points()
    heights = gp.height(pts)
    slices = [s for s in probe.surfaces if s.index in set(surface_indices)] or probe.surfaces[:1]
    strips = np.concatenate([np.arange(probe.n_strips)[s.strips] for s in slices])
    le = np.vstack([probe.le_left[strips], probe.le_right[strips]])
    te = np.vstack([probe.te_left[strips], probe.te_right[strips]])
    i_l, i_r = int(np.argmin(le[:, 1])), int(np.argmax(le[:, 1]))

    def tip_height(index: int) -> float:
        """Return the minimum height [m] on one strip edge."""
        side, offset = divmod(index, len(strips))
        strip = int(strips[offset])
        panels = probe.panel_strip == strip
        bound, trailing = (probe.a, probe.a_te) if side == 0 else (probe.b, probe.b_te)
        nodes = [le[index], te[index], bound[panels], trailing[panels]]
        hinge = probe.geom_cache.get("flap_hinges", {}).get(strip)
        if hinge is not None:
            nodes.append(hinge[side])
        return float(np.min(gp.height(np.vstack(nodes))))

    h_min = float(np.min(heights))
    if "probe_bodies" in probe.geom_cache:
        from ventorum.bodies.clearance import probe_gap

        h_min = probe_gap(probe, gp, h_min)
    return {
        "h_min": h_min,
        "h_ref": float(gp.height(np.asarray(ref_point, dtype=float)[None, :])[0]),
        "h_tip_left": tip_height(i_l),
        "h_tip_right": tip_height(i_r),
    }


MAX_BANK_DEG = 60.0  # Largest bank angle that the strike-limit search examines [deg]


def check_height(h: float) -> float:
    """Return *h* as a float. Raise ValueError if it is not finite or not larger than 0."""
    try:
        hv = float(h)
    except (TypeError, ValueError):
        raise ValueError(f"Ground height h={h!r} must be a finite number larger than 0.") from None
    if not (np.isfinite(hv) and hv > 0.0):
        raise ValueError(f"Ground height h={h} must be a finite number larger than 0 (0 < h < inf).")
    return hv


def find_bank_strike_limit(
    aircraft: Aircraft,
    settings: SolverSettings,
    h: float,
    alpha_deg: float,
    beta_deg: float,
    ref_point: np.ndarray,
    height_ref: str,
    max_bank_deg: float = MAX_BANK_DEG,
    tol_deg: float = 0.02,
) -> float:
    """Bank angle [deg] at which the first point of the aircraft touches the ground.

    All angles are in degrees. The height *h* (in the convention of
    *height_ref*) fixes the attitude at zero bank; the aircraft then banks
    about the free-stream direction with the reference point at a constant
    height. Returns *max_bank_deg* if no point touches below it (no contact
    up to the search limit, so the true limit is larger), and 0 if the level
    attitude already touches.
    """
    return _bank_strike_limit(aircraft, settings, h, alpha_deg, beta_deg, ref_point, height_ref,
                              max_bank_deg=max_bank_deg, tol_deg=tol_deg, probe=None)


def _bank_strike_limit(
    aircraft: Aircraft,
    settings: SolverSettings,
    h: float,
    alpha_deg: float,
    beta_deg: float,
    ref_point: np.ndarray,
    height_ref: str,
    max_bank_deg: float = MAX_BANK_DEG,
    tol_deg: float = 0.02,
    probe: VortexLattice | None = None,
) -> float:
    """Return the bank limit [deg] of :func:`find_bank_strike_limit`, with a given clearance lattice.

    *probe* is used when it is given: it must be the lattice that
    :func:`place_ground` gets from
    :func:`ventorum.solvers.lattice_base.ground_probe_lattice` for the same
    aircraft and settings. A sweep builds it once for all its searches. With
    None, or with an unresolved chordwise count of a geometry that needs one,
    each search places the ground itself.
    """
    alpha, beta = np.radians(alpha_deg), np.radians(beta_deg)
    rp = np.asarray(ref_point, dtype=float)
    if probe is None or (settings.n_chord is None and ground_probe_count(aircraft, settings) > 1):
        # Height of the reference point at zero bank, in this height convention.
        gp0, probe = place_ground(aircraft, settings, h, alpha, beta, 0.0, rp, height_ref)
    else:
        p, mode = _probe_reference(aircraft, rp, height_ref, probe)
        gp0 = _probe_plane(probe, h, alpha, beta, 0.0, p, mode)
    # The nodes of the chordwise vortex legs (cambered and flapped strips)
    # count as geometry, as in the strike check of the solve.
    pts = np.vstack([probe.all_points()] + [np.asarray(n).reshape(-1, 3)
                                            for n in (getattr(probe, "a_kink", None), getattr(probe, "b_kink", None))
                                            if n is not None and np.size(n)])
    h_rp = float(gp0.height(rp[None, :])[0])
    # The ground normal turns about the free stream with the bank angle
    # (ground_normal): its two fixed directions are built once, and the
    # height below has the same arithmetic as one GroundPlane per angle.
    free = freestream_direction(alpha, beta)
    lift = lift_direction(alpha)
    side = cross3(free, lift)

    def height(phi: float) -> np.ndarray:
        """Height [m] of the points above the ground banked by *phi* [rad]."""
        k = lift * np.cos(phi) + side * np.sin(phi)
        # sqrt(k @ k) is the value of np.linalg.norm(k) for a real vector (the
        # same dot product and square root), without the generic dispatch.
        k = k / np.sqrt(k @ k)
        return pts @ k - float(rp @ k - h_rp)

    def margin(phi_deg: float) -> float:
        best = np.inf
        for sgn in (1.0, -1.0):  # either wing down
            # hh.min() is np.min(hh) without the dispatch wrapper.
            best = min(best, float(height(sgn * np.radians(phi_deg)).min()))
        return best

    def bisect(lo: float, hi: float) -> float:
        while hi - lo > tol_deg:
            mid = 0.5 * (lo + hi)
            if margin(mid) > 0.0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    if margin(0.0) <= 0.0:
        return 0.0
    found = margin(max_bank_deg) <= 0.0
    phi = bisect(0.0, float(max_bank_deg)) if found else float(max_bank_deg)
    # The clearance need not fall monotonically with the bank (a point below
    # the pivot can touch the ground and rise again), so the search above can
    # miss an earlier contact. The height of each point is a sinusoid of the
    # bank angle, h_rp + a cos(phi) + b sin(phi), so its first contact has a
    # closed form; an earlier contact than the search result is returned.
    first = _first_sinusoid_contact(h_rp, height, float(max_bank_deg))
    if first is not None and (not found or first < phi - tol_deg):
        phi = first
    if aircraft.bodies:
        from ventorum.bodies.clearance import first_body_contact

        return first_body_contact(aircraft.bodies, h_rp, alpha, beta, rp, phi)
    return phi


def _first_sinusoid_contact(h_rp: float, height, max_bank_deg: float) -> float | None:
    """Return the first bank angle [deg] in (0, max_bank_deg] at which a point touches the ground.

    The ground turns about the free stream with the reference point at the
    height *h_rp* [m], so the height of each point is ``h_rp + a cos(phi) +
    b sin(phi)`` [m] for each bank direction; *a* and *b* come from the
    heights at 0 and 90 deg (*height* gives the height [m] of the points for
    a bank angle [rad]). Returns None when no point touches in the range, or
    when the heights are not of this form (checked at 37 deg).
    """
    best = None
    for sgn in (1.0, -1.0):
        h_of = [height(sgn * np.radians(d)) for d in (0.0, 90.0, 37.0)]
        a = h_of[0] - h_rp
        b = h_of[1] - h_rp
        t = np.radians(37.0)
        if not np.allclose(h_rp + a * np.cos(t) + b * np.sin(t), h_of[2], rtol=1e-9, atol=1e-9):
            return None
        r = np.hypot(a, b)
        ok = r >= h_rp
        if not np.any(ok):
            continue
        delta = np.arctan2(b[ok], a[ok])
        half = np.arccos(np.clip(-h_rp / r[ok], -1.0, 1.0))
        roots = np.concatenate([delta - half, delta + half]) % (2.0 * np.pi)
        roots = np.degrees(roots[(roots > 0.0) & (roots <= np.radians(max_bank_deg))])
        if roots.size:
            cand = float(np.min(roots))
            best = cand if best is None else min(best, cand)
    return best


def ground_frame_maps(gp: GroundPlane, condition: FlightCondition, h: float):
    """Return the maps from body axes to a ground frame for plots.

    Ground frame: x along the free stream, y = z x x, z normal to the ground,
    with the ground at ``z = -h`` (the older plotting convention).

    Returns
    -------
    pm : callable
        Map for points [m], shape (n, 3) to shape (n, 3).
    vm : callable
        Map for vectors, shape (n, 3) to shape (n, 3).
    """
    d = freestream_direction(condition.alpha, condition.beta)
    k = gp.normal
    y_ax = np.cross(k, d)

    def pm(p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        return np.column_stack([p @ d, p @ y_ax, gp.height(p) - h])

    def vm(v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=float)
        return np.column_stack([v @ d, v @ y_ax, v @ k])

    return pm, vm


def analyze_ground_effect(
    geometry: Aircraft | LiftingSurface,
    h: float,
    alpha_deg: float = 5.0,
    phi_deg: float = 0.0,
    beta_deg: float = 0.0,
    *,
    V_inf: float = 50.0,
    rho: float = RHO_SL,
    ref_point: np.ndarray | Sequence[float] | None = None,
    height_ref: Literal["ref", "min", "qc", "te"] = "ref",
    solver: str | None = None,
    settings: SolverSettings | None = None,
    n_panels: int = 80,
    spacing: str = "auto",
    compute_strike_limit: bool = True,
) -> GroundEffectResult:
    """Aerodynamics of an aircraft near flat ground.

    Parameters
    ----------
    geometry : Aircraft or LiftingSurface
    h : float
        Height [m] above the ground (finite, > 0) in the convention of
        *height_ref*. With the default ``height_ref='ref'``, the ground is
        at the distance h below *ref_point*.
    alpha_deg : float
        Angle of attack = pitch attitude relative to the ground [deg] (default 5.0).
    phi_deg : float
        Bank angle [deg]; positive puts the right wing nearer to the ground.
    beta_deg : float
        Sideslip [deg]; positive is wind from the right.
    V_inf : float
        Free-stream speed [m/s].
    rho : float
        Air density [kg/m^3].
    ref_point : (3,) or None
        Moment reference point [m] and the point for ``height_ref='ref'``.
        Default: ``Aircraft.ref_point`` (the origin of the geometry axes if
        None), the same point that :func:`ventorum.analyze` uses.
    height_ref : {'ref', 'min', 'qc', 'te'}
        * ``'ref'``: height of *ref_point*.
        * ``'min'``: smallest clearance of the lifting surfaces and body skins.
        * ``'qc'`` and ``'te'`` use the root quarter chord and the root trailing
          edge of the main surface, respectively. The main surface has the
          largest projected planform area. The point turns with the root
          flap when it lies aft of the effective hinge.
    solver : str or None
        ``None``/``"auto"``: VLM. The lifting-line solvers are refused below
        h_min/c = 1.
    settings : SolverSettings or None
        Discretisation; ``n_chord=None`` resolves the chordwise panels from the gap.
    compute_strike_limit : bool
        Search for the bank angle [deg] at first ground contact. False skips
        only this search. A ground strike still raises ``GroundStrikeError``.

    Returns
    -------
    GroundEffectResult

    Raises
    ------
    ValueError
        If *h* is not a finite number larger than 0, or an angle is not finite.
    GroundStrikeError
        If the aircraft touches the ground (no result is computed).
    ValidityError
        If a lifting-line solver is below its validity limit, or if the
        solver is Fourier or panel3d.
    """
    t0 = time.perf_counter()
    case = prepare_ground_case(geometry, h, alpha_deg, phi_deg, beta_deg, V_inf=V_inf, rho=rho,
                               ref_point=ref_point, height_ref=height_ref, solver=solver, settings=settings,
                               n_panels=n_panels, spacing=spacing)
    sol = make_solver(case["canonical"])
    res = sol.solve(case["aircraft"], case["condition"], case["settings"], ground=case["ground"],
                    ref_point=case["ref_point"])
    return ground_case_result(case, res, compute_strike_limit, t0)


def prepare_ground_case(
    geometry: Aircraft | LiftingSurface,
    h: float,
    alpha_deg: float = 5.0,
    phi_deg: float = 0.0,
    beta_deg: float = 0.0,
    *,
    V_inf: float = 50.0,
    rho: float = RHO_SL,
    ref_point: np.ndarray | Sequence[float] | None = None,
    height_ref: Literal["ref", "min", "qc", "te"] = "ref",
    solver: str | None = None,
    settings: SolverSettings | None = None,
    n_panels: int = 80,
    spacing: str = "auto",
    probe: VortexLattice | None = None,
) -> dict[str, Any]:
    """Check one case of :func:`analyze_ground_effect` and place its ground; return the case data.

    The arguments are those of :func:`analyze_ground_effect`; *probe* is
    the lattice that places the ground, when the caller has it from a sweep.
    Geometry with a control or a mean line gets a probe at its final
    chordwise count: the probe is then the lattice of the solve.
    The checks and the errors are those of :func:`analyze_ground_effect`.
    """
    h = check_height(h)
    for name, val in (("alpha_deg", alpha_deg), ("phi_deg", phi_deg), ("beta_deg", beta_deg)):
        if not np.isfinite(val):
            raise ValueError(f"{name}={val} must be a finite number.")

    aircraft = _as_aircraft(geometry)
    validate_aircraft(aircraft)
    aircraft.compute_reference_values()

    if settings is None:
        sett = SolverSettings(solver_type=solver or "auto", n_panels=n_panels, spacing=spacing)
    else:
        sett = settings.clone()
        if solver is not None:
            sett.solver_type = solver
    canonical = resolve_solver_type(sett.solver_type)
    _refuse_panel3d(canonical)

    alpha, beta, phi = np.radians(alpha_deg), np.radians(beta_deg), np.radians(phi_deg)
    rp = aircraft.moment_reference() if ref_point is None else np.asarray(ref_point, dtype=float)
    if probe is None or ground_probe_count(aircraft, sett) > 1:
        gp, probe = place_ground(aircraft, sett, h, alpha, beta, phi, rp, height_ref)
    else:
        p, mode = _probe_reference(aircraft, rp, height_ref, probe)
        gp = _probe_plane(probe, h, alpha, beta, phi, p, mode)
    if sett.n_chord is None and ground_probe_count(aircraft, sett) > 1:
        # The probe is the lattice of the solve: the clearance below and the
        # solve use one geometry.
        sett.n_chord = probe.n_chord
    clear = clearance_info(probe, gp, rp, reference_surface_indices(aircraft))
    if clear["h_min"] <= 0.0:
        raise GroundStrikeError(
            f"Ground strike: minimum clearance {clear['h_min']:.4g} m at h={h}, alpha={alpha_deg} deg, "
            f"phi={phi_deg} deg. No result is computed for a strike."
        )
    h_min_over_c = clear["h_min"] / _ground_chord(probe)
    if canonical in ("linear", "nonlinear") and h_min_over_c < LLT_GE_MIN_H_OVER_C:
        raise ValidityError(
            f"Lifting-line solver '{canonical}' is not valid in ground effect below "
            f"h_min/c = {LLT_GE_MIN_H_OVER_C} (here {h_min_over_c:.3f}). Use solver='vlm'."
        )
    return {
        "h": h, "alpha_deg": alpha_deg, "phi_deg": phi_deg, "beta_deg": beta_deg, "V_inf": V_inf, "rho": rho,
        "height_ref": height_ref, "aircraft": aircraft, "settings": sett, "canonical": canonical,
        "condition": FlightCondition(V_inf=V_inf, alpha=alpha, beta=beta, rho=rho, phi=phi),
        "ground": gp, "ref_point": rp, "clear": clear, "h_min_over_c": h_min_over_c,
    }


def ground_case_result(case: dict[str, Any], res, compute_strike_limit: bool, t0: float) -> GroundEffectResult:
    """Return the :class:`GroundEffectResult` of a case of :func:`prepare_ground_case` and its solver result."""
    aircraft, sett, gp, rp = case["aircraft"], case["settings"], case["ground"], case["ref_point"]
    h, alpha_deg, phi_deg, beta_deg = case["h"], case["alpha_deg"], case["phi_deg"], case["beta_deg"]
    V_inf, rho, height_ref, condition = case["V_inf"], case["rho"], case["height_ref"], case["condition"]
    clear, h_min_over_c = case["clear"], case["h_min_over_c"]
    S_ref, b_ref, c_ref = aircraft.S_ref, aircraft.b_ref, aircraft.c_ref
    alpha = condition.alpha
    tot = res.totals
    lattice: VortexLattice = res.details["lattice"]

    q_inf = 0.5 * rho * V_inf ** 2
    qS = q_inf * S_ref
    F = res.details["loads"].extras["force_total_body"]
    k = gp.normal
    CD = tot.CD_total if tot.CD_total is not None else tot.CDi
    L_over_D = tot.CL / CD if CD > 1e-12 else float("nan")

    # Standard body axes (x forward, y right, z down).
    CX_body = -float(F[0]) / qS
    CY_body = float(F[1]) / qS
    CZ_body = -float(F[2]) / qS
    # Stability-axis rolling and yawing moments (rotation by alpha about y).
    ca, sa = np.cos(alpha), np.sin(alpha)
    Cl_stab = tot.Cl * ca + tot.Cn * sa
    Cn_stab = tot.Cn * ca - tot.Cl * sa

    phi_limit = None
    limit_found = None
    if compute_strike_limit:
        phi_limit = find_bank_strike_limit(aircraft, sett, h, alpha_deg, beta_deg, rp, height_ref,
                                           max_bank_deg=MAX_BANK_DEG)
        limit_found = phi_limit < MAX_BANK_DEG

    ge_cond = GroundEffectCondition(
        h=h, alpha_deg=alpha_deg, phi_deg=phi_deg, beta_deg=beta_deg,
        V_inf=V_inf, rho=rho, ref_point=rp, height_ref=height_ref,
    )
    pm, vm = ground_frame_maps(gp, condition, h)

    return GroundEffectResult(
        condition=ge_cond,
        S_ref=float(S_ref), b_ref=float(b_ref), c_ref=float(c_ref), q_inf=float(q_inf),
        CL=float(tot.CL), CDi=float(tot.CDi), CDp=tot.CDp, CD=float(CD), CY=float(tot.CY),
        Cl=float(Cl_stab), Cm=float(tot.Cm), Cn=float(Cn_stab),
        L_over_D=float(L_over_D), e=float(tot.e),
        CX_body=CX_body, CY_body=CY_body, CZ_body=CZ_body,
        Cl_body=float(tot.Cl), Cm_body=float(tot.Cm), Cn_body=float(tot.Cn),
        L=float(tot.CL * qS), D=float(CD * qS), Y=float(tot.CY * qS),
        Mx=float(Cl_stab * qS * b_ref), My=float(tot.Cm * qS * c_ref), Mz=float(Cn_stab * qS * b_ref),
        h_min=clear["h_min"], h_ref=clear["h_ref"],
        h_tip_left=clear["h_tip_left"], h_tip_right=clear["h_tip_right"],
        phi_strike_limit=phi_limit, strike_limit_found=limit_found,
        h_over_c=float(h / c_ref), h_over_b=float(h / b_ref),
        spanwise=res.spanwise,
        reference_surface_indices=reference_surface_indices(aircraft),
        transformed_surfaces=lattice_to_discretized(lattice, point_map=pm, vector_map=vm),
        solver_result=res,
        execution_time=float(time.perf_counter() - t0),
        h_min_over_c=float(h_min_over_c),
        n_chord=int(lattice.n_chord),
        solver_type=res.solver_type,
        vertical_force_coefficient=float(F @ k) / qS,
    )
