# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""
Classical lifting-line solver: Lanchester–Prandtl lifting-line theory with Glauert's Fourier series.

The circulation is expanded as

    Gamma(theta) = 2 b V  sum_n A_n sin(n theta),   y = (b/2) cos(theta)

and the monoplane equation is collocated at ``theta_k = k pi / (N + 1)``,
``k = 1..N``:

    sum_n A_n sin(n theta_k) (1 + n mu_k / sin(theta_k)) = mu_k (alpha + twist_k - alpha_L0_k),
    mu_k = c_k a0_k / (4 b)

Results: ``CL = pi AR A_1``, ``CDi = pi AR sum n A_n^2``. The pitching moment
about ``Aircraft.ref_point`` adds the section moment ``Cm0`` and the moment
``r x F`` of the section forces, which act on the quarter-chord line. The
force of a section is ``rho V Gamma dy`` normal to the local flow: its lift
part is normal to the free stream and its induced-drag part is
``alpha_i`` times that value along the free stream. A wing above or below
the reference point therefore gets a moment from both parts.

Limitations: one symmetric, unswept, planar wing; linear section data; no
ground effect; no non-zero node displacements (the solver raises
``ValueError`` for a displaced surface); no use of ``WingSection.shape``
(the solver uses the section polar only, and a section with a shape gives
a note in the trust warnings). The solver refuses a wing outside that model with
``ValidityError`` (see ``_check_geometry_in_model``): quarter-chord sweep
above 1 deg on a spanwise interval, dihedral, or a vertical offset of the
sections. Reference: H. Glauert, "The Elements of Aerofoil and Airscrew
Theory", Cambridge University Press, 1926, chapter XI.
"""

from __future__ import annotations

import dataclasses
import threading
import warnings
from collections import OrderedDict

import numpy as np

from ventorum.core.datatypes import (
    Aircraft,
    FlightCondition,
    IntegratedResult,
    LiftingSurface,
    LinearAirfoil,
    SolverResult,
    SolverSettings,
    SpanwiseResult,
)
from ventorum.aero.system import has_rates
from ventorum.core.errors import ValidityError
from ventorum.core.trust import (
    evaluate_aerodynamic_trust,
    fourier_convergence_notes,
    polar_limits,
    polar_stats,
    surface_tip_chord_ratio,
)
from ventorum.geometry import lattice_cache
from ventorum.geometry.controls import validate_controls
from ventorum.geometry.discretization import fourier_collocation_angles
from ventorum.geometry.lattice import (
    _AirfoilBlender, _has_node_motion, _sorted_sections, airfoil_linear_properties, surface_reference_line,
)
from ventorum.solvers.base import BaseSolver
from ventorum.utils.parallel import blas_single_thread
from ventorum.utils.validation import (
    _check_fourier_size,
    _validate_mesh_surface,
    _validate_solver_settings,
    check_symmetric_root_on_plane,
    check_flight_condition_values,
    validate_aircraft,
    validate_fourier_applicability,
)

#: Largest quarter-chord sweep on one spanwise interval that the Fourier
#: solver accepts [deg]. The Fourier model has one straight, unswept,
#: planar lifting line.
SWEEP_LIMIT_DEG = 1.0
#: Smallest vertical offset that counts as out of plane, as a fraction of
#: the semi-span [m]. Above it the geometry is outside the planar model.
PLANAR_TOL_FRACTION = 1.0e-9


def _check_geometry_in_model(surf: LiftingSurface) -> None:
    """Refuse a surface outside the model of the classical Fourier solution.

    Glauert's series solution assumes one straight, unswept lifting line in
    one plane (H. Glauert, "The Elements of Aerofoil and Airscrew Theory",
    Cambridge University Press, 1926, chapter XI). The lifting line is the
    quarter-chord line. Sweep or vertical offsets from the section positions
    change the result and the solver cannot model them: with 35 deg of sweep
    from ``x_le`` its CL is 22 % above the vortex lattice (4th review, item
    5). The section positions are the ones the lattice uses (see
    :func:`ventorum.geometry.lattice.surface_reference_line`).

    Parameters
    ----------
    surf : LiftingSurface
        Surface to check.

    Raises
    ------
    ValueError
        If the surface has a non-zero node displacement [m].
    ValidityError
        If the quarter-chord line sweeps more than ``SWEEP_LIMIT_DEG`` on a
        spanwise interval between two sections, or if a section has a
        vertical offset ``z_le``, or if the surface has dihedral, above
        ``PLANAR_TOL_FRACTION`` times the semi-span. The message names the
        vortex lattice (``solver_type="vlm"``) as the solver to use.
    """
    if _has_node_motion(surf):
        raise ValueError(
            f"The Fourier solver cannot model deformed geometry with node displacements "
            f"(surface '{surf.name}' has node_displacements set). "
            "Use the vortex lattice solver (solver_type='vlm') or lifting line solvers "
            "(solver_type='linear' or 'nonlinear')."
        )
    use_vlm = 'Use the vortex lattice solver: solver_type="vlm".'
    b = surf.semi_span
    z_tol = PLANAR_TOL_FRACTION * b
    for k, sec in enumerate(_sorted_sections(surf)):
        if sec.z_le is not None and abs(sec.z_le) > z_tol:
            raise ValidityError(
                "The Fourier solver needs a flat lifting line in one plane (Glauert 1926). "
                f"Section {k} of surface '{surf.name}' has z_le={sec.z_le:.3g} m; the limit is "
                f"{z_tol:.3g} m (1e-9 times the semi-span). {use_vlm}"
            )
    rise = abs(b * np.sin(surf.dihedral))
    if rise > z_tol:
        raise ValidityError(
            "The Fourier solver needs a flat lifting line in one plane (Glauert 1926). "
            f"The dihedral of {np.degrees(surf.dihedral):.1f} deg of surface '{surf.name}' moves "
            f"the line {rise:.3g} m in z over the semi-span; the limit is {z_tol:.3g} m "
            f"(1e-9 times the semi-span). {use_vlm}"
        )
    secs = _sorted_sections(surf)
    fr = np.array([s.y_frac for s in secs])
    x_le, y, _ = surface_reference_line(surf, fr)
    x_qc = x_le + 0.25 * np.array([s.chord for s in secs])
    dx, dy = np.diff(x_qc), np.diff(y)
    sweep = np.degrees(np.arctan2(np.abs(dx), np.abs(dy)))
    if sweep.size and float(np.max(sweep)) > SWEEP_LIMIT_DEG:
        k = int(np.argmax(sweep))
        raise ValidityError(
            "The Fourier solver needs one straight, unswept lifting line (Glauert 1926). "
            f"The quarter-chord line sweeps {sweep[k]:.1f} deg between sections {k} and "
            f"{k + 1} of surface '{surf.name}'; the limit is {SWEEP_LIMIT_DEG:g} deg. {use_vlm}"
        )


def _unused_shape_notes(aircraft: Aircraft) -> list[str]:
    """Return a note for each surface whose sections give a shape that the solver does not use.

    The Fourier solver takes ``alpha_L0``, the lift slope ``a0``, ``Cd0``
    and ``Cm0`` from the section polar (``WingSection.airfoil``) only. A
    section shape (``WingSection.shape``) does not change the result. The
    note goes to the trust warnings with no penalty.

    Parameters
    ----------
    aircraft : Aircraft
        The geometry.

    Returns
    -------
    list of str
        One note for each surface with at least one section shape.
    """
    return [
        f"[{surf.name}] the sections give an airfoil shape, but the Fourier lifting line does not use it: "
        "the Fourier lifting line uses the section polar only (WingSection.airfoil: alpha_L0, lift slope, "
        "Cd0, Cm0). Give each section a polar that matches its shape, or use the VLM."
        for surf in aircraft.surfaces
        if any(sec.shape is not None for sec in surf.sections)
    ]


#: Cache of Gauss-Legendre nodes and weights by order. The nodes depend
#: only on the order, so one solve per order pays for ``leggauss`` once.
_GAUSS_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _gauss_legendre(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return Gauss-Legendre nodes and weights of order *n*.

    Parameters
    ----------
    n : int
        Quadrature order (number of points).

    Returns
    -------
    x, w : np.ndarray
        Nodes in (-1, 1) and weights. The cached arrays are read-only:
        callers must not modify them.
    """
    hit = _GAUSS_CACHE.get(int(n))
    if hit is None:
        x, w = np.polynomial.legendre.leggauss(int(n))
        hit = (np.asarray(x, dtype=float), np.asarray(w, dtype=float))
        for arr in hit:
            arr.flags.writeable = False  # shared by every solve of this order
        _GAUSS_CACHE[int(n)] = hit
    return hit


#: Cache of the Fourier basis by number of terms: the collocation angles, the
#: quadrature angles and the sine tables depend only on N, not on the geometry.
_BASIS_CACHE: dict[int, tuple[np.ndarray, ...]] = {}


def _fourier_basis(N: int) -> tuple[np.ndarray, ...]:
    """Return ``(theta, sin_theta, n_idx, sin_n_theta, theta_q, sin_n_theta_q, weights_q)`` for N terms.

    The arrays are the same as a direct evaluation (same operations in the
    same order); they are cached and read-only, so callers must not modify
    them. The quadrature has 8 N Gauss-Legendre points in theta.
    """
    hit = _BASIS_CACHE.get(int(N))
    if hit is None:
        theta = fourier_collocation_angles(N)
        n_idx = np.arange(1, N + 1)
        sin_theta = np.sin(theta)
        sin_n_theta = np.sin(theta[:, None] * n_idx[None, :])
        xg, wg = _gauss_legendre(8 * N)
        theta_q = 0.5 * np.pi * (xg + 1.0)
        sin_n_theta_q = np.sin(theta_q[:, None] * n_idx[None, :])
        weights_q = 0.5 * np.pi * wg
        hit = (theta, sin_theta, n_idx, sin_n_theta, theta_q, sin_n_theta_q, weights_q)
        for arr in hit:
            arr.flags.writeable = False  # shared by every solve with N terms
        _BASIS_CACHE[int(N)] = hit
    return hit


def _section_data(surf: LiftingSurface, y_frac: np.ndarray, *, station_airfoils: list | None = None) -> dict[str, np.ndarray]:
    """Return station geometry [m], angles [rad], slope [1/rad] and coefficients [-].

    For tabulated sections, keep the blended polars in *station_airfoils*
    when the caller needs their limits for trust.
    """
    secs = _sorted_sections(surf)
    fr = np.array([s.y_frac for s in secs])
    eta = np.asarray(y_frac, dtype=float)
    chord = np.interp(eta, fr, np.array([s.chord for s in secs]))
    twist = np.interp(eta, fr, np.array([s.twist for s in secs])) + surf.incidence
    if all(isinstance(s.airfoil, LinearAirfoil) for s in secs):
        # Linear section data blends linearly along the span, so one
        # vectorised interpolation per property gives the same values as
        # blending the airfoils one station at a time.
        a0 = np.interp(eta, fr, np.array([s.airfoil.a0 for s in secs]))
        alpha_l0 = np.interp(eta, fr, np.array([s.airfoil.alpha_L0 for s in secs]))
        cd0 = np.interp(eta, fr, np.array([s.airfoil.Cd0 for s in secs]))
        cm0 = np.interp(eta, fr, np.array([s.airfoil.Cm0 for s in secs]))
        props = np.column_stack([a0, alpha_l0, cd0, cm0])
    else:
        blender = _AirfoilBlender(secs)
        airfoils = [blender.at(float(e)) for e in eta]
        if station_airfoils is not None:
            station_airfoils.extend(airfoils)
        props = np.array([airfoil_linear_properties(af) for af in airfoils]).reshape(-1, 4)
    x_le, _, z_le = surface_reference_line(surf, eta)
    pos = np.asarray(surf.position, dtype=float)
    # The sections twist about the quarter chord, so z_qc does not change with the twist.
    x_qc = x_le + 0.25 * chord + float(pos[0])
    z_qc = np.asarray(z_le, dtype=float) + float(pos[2])
    return {"chord": chord, "twist": twist, "a0": props[:, 0], "alpha_L0": props[:, 1],
            "Cd0": props[:, 2], "Cm0": props[:, 3], "x_qc": x_qc, "z_qc": z_qc}


_SYSTEM_CACHE: OrderedDict = OrderedDict()
_SYSTEM_LOCK = threading.Lock()


def _profile_integrals(surf: LiftingSurface) -> np.ndarray:
    """Integrate section moment [m^3], drag [m^2] and its first moments [m^3].

    Simpson's rule is exact for the linear section model. For a polar
    table, the fitted zero-lift angle can cross a knot inside an interval.
    Use adaptive Gauss-Kronrod quadrature of the same law as the stations.
    """
    secs = _sorted_sections(surf)
    fr = np.array([s.y_frac for s in secs])

    def terms(eta):
        sd = _section_data(surf, eta)
        ccd = sd["chord"] * sd["Cd0"]
        return np.array([sd["chord"] ** 2 * sd["Cm0"], ccd, ccd * sd["x_qc"], ccd * sd["z_qc"]])

    if all(isinstance(sec.airfoil, LinearAirfoil) for sec in secs):
        e3 = np.sort(np.concatenate([fr, 0.5 * (fr[:-1] + fr[1:])]))
        f = terms(e3)
        h = np.diff(fr) * surf.semi_span
        return 2.0 * np.sum(h / 6.0 * (f[:, 0:-1:2] + 4.0 * f[:, 1::2] + f[:, 2::2]), axis=1)

    from scipy.integrate import quad_vec

    # Scale out the geometry so the tolerance applies to coefficients
    # for a wing of any size. Split at each defining section.
    chord = max(sec.chord for sec in secs)
    scale = np.array([chord ** 2, chord, chord ** 2, chord ** 2])
    integral, error, info = quad_vec(
        lambda eta: terms(np.array([eta]))[:, 0] / scale,
        0.0, 1.0, points=fr[1:-1], epsabs=1e-14, epsrel=1e-12, norm="max", full_output=True,
    )
    if not info.success:
        raise RuntimeError(f"Fourier section integrals did not converge (estimated error {error:.3g}).")
    return 2.0 * surf.semi_span * scale * integral


def _station_data(b, theta, st, sin_n_theta, theta_q) -> dict:
    """Return the angle-independent spanwise data of the Fourier result.

    It depends only on the Fourier system (span, collocation and quadrature
    angles, section data), not on the angle of attack, so it is cached with
    the system and shared by every solve and every angle of a sweep. The
    arrays are read-only.
    """
    order = np.argsort(np.cos(theta))
    th = theta[order]
    Cd0 = st["Cd0"][order]
    return {
        "th": th,
        "sin_th": np.sin(th),
        "y": 0.5 * b * np.cos(th),
        "sin_n": sin_n_theta[order],
        "chord": st["chord"][order],
        "twist": st["twist"][order],
        "Cd0": Cd0,
        "Cm0": st["Cm0"][order],
        "has_profile": bool(np.any(Cd0 != 0.0)),
        "dy_dth": 0.5 * b * np.sin(theta_q),
        "sin_th_q": np.sin(theta_q),
    }


def _fourier_system(fingerprint, surf: LiftingSurface, N: int):
    """Return the Fourier system of one surface with N terms, cached by the surfaces fingerprint.

    Returns ``(b, theta, st, mu, n_idx, lhs, theta_q, q_geo, sin_n_theta,
    sin_n_theta_q, stations)``; the arrays are read-only. *q_geo* holds the
    quadrature weights, the section data at the quadrature points, the
    station polar limits and the span integrals of ``c^2 Cm0`` and ``c Cd0``.
    *stations* is the angle-independent spanwise data of the result
    (:func:`_station_data`).
    """
    key = (fingerprint, int(N), _section_data, surface_reference_line)
    with _SYSTEM_LOCK:
        hit = _SYSTEM_CACHE.get(key)
        if hit is not None:
            _SYSTEM_CACHE.move_to_end(key)
            return hit
    b = 2.0 * surf.semi_span
    # The angles and the sine tables depend only on N (cached, read-only);
    # the quadrature for the moment of the lift is Gauss-Legendre in theta.
    theta, sin_theta, n_idx, sin_n_theta, theta_q, sin_n_theta_q, weights_q = _fourier_basis(N)
    station_airfoils = []
    st = _section_data(surf, np.abs(np.cos(theta)), station_airfoils=station_airfoils)
    mu = st["chord"] * st["a0"] / (4.0 * b)
    lhs = sin_n_theta * (1.0 + (mu / sin_theta)[:, None] * n_idx[None, :])
    q_geo = _section_data(surf, np.abs(np.cos(theta_q)))
    q_geo["weights"] = weights_q
    # Theta increases from the right tip. The result runs from left to right.
    limits = polar_limits(station_airfoils[::-1]) if station_airfoils else None
    if limits is not None:
        for arr in limits.values():
            arr.flags.writeable = False
    q_geo["polar_limits"] = limits
    keys = ("int_c2_cm0", "int_c_cd0", "int_c_cd0_x", "int_c_cd0_z")
    q_geo.update(zip(keys, map(float, _profile_integrals(surf)), strict=True))
    for arr in [mu, lhs, *st.values(), *(v for v in q_geo.values() if isinstance(v, np.ndarray))]:
        arr.flags.writeable = False
    stations = _station_data(b, theta, st, sin_n_theta, theta_q)
    for arr in stations.values():
        if isinstance(arr, np.ndarray):
            arr.flags.writeable = False
    hit = (b, theta, st, mu, n_idx, lhs, theta_q, q_geo, sin_n_theta, sin_n_theta_q, stations)
    with _SYSTEM_LOCK:
        _SYSTEM_CACHE[key] = hit
        while len(_SYSTEM_CACHE) > 16:
            _SYSTEM_CACHE.popitem(last=False)
    return hit


class FourierSolver(BaseSolver):
    """Classical Fourier-series lifting-line solver."""

    name = "fourier"

    @staticmethod
    def _n_terms(surf: LiftingSurface, settings: SolverSettings) -> int:
        n = int(surf.n_panels if surf.n_panels is not None else settings.n_panels)
        _check_fourier_size(n)
        return n

    def _prepare(self, aircraft: Aircraft | LiftingSurface, condition: FlightCondition, settings: SolverSettings):
        _validate_solver_settings(settings, direct_fourier=True)
        # The same error checks of the flight condition as the lattice
        # solvers (no warnings: ventorum.analyze gives them once).
        check_flight_condition_values(condition)
        if isinstance(aircraft, LiftingSurface):
            aircraft = Aircraft(surfaces=[aircraft])
        validate_aircraft(aircraft)
        if aircraft.bodies:
            from ventorum.bodies import check_body_support

            check_body_support(aircraft, self.name)
        # The geometry guard runs before the older applicability check: it
        # raises ValidityError and gives a message that names
        # solver_type="vlm" for geometry outside the model.
        for _surf in aircraft.surfaces:
            _validate_mesh_surface(_surf)
            check_symmetric_root_on_plane(_surf)
            _check_geometry_in_model(_surf)
            # Refuse invalid controls first, with the same message as the
            # lattice solvers; then refuse any deflection that is not zero.
            validate_controls(_surf)
            for _ctrl in getattr(_surf, "controls", []):
                if _ctrl.deflection != 0.0:
                    raise ValueError(
                        f"The Fourier solver cannot model deflected control surfaces (control '{_ctrl.name}' "
                        f"on surface '{_surf.name}' has deflection {np.degrees(_ctrl.deflection):.2f} deg). "
                        "Use the vortex lattice solver (solver_type='vlm') or lifting line solvers "
                        "(solver_type='linear' or 'nonlinear')."
                    )
        validate_fourier_applicability(aircraft)
        if getattr(condition, "mach", None) is not None and condition.mach > 0.0:
            raise ValidityError("The Fourier solver does not support compressibility (mach > 0). Use solver='vlm'.")
        if condition.h is not None:
            raise ValidityError("The Fourier solver has no ground effect. Use solver='vlm' or 'linear'.")
        if abs(condition.beta) > 1e-12:
            raise ValidityError("The Fourier solver is symmetric and has no sideslip. Use solver='vlm'.")
        if has_rates(condition):
            raise ValidityError("The Fourier solver has no body rates (p, q, r). Use solver='vlm', 'linear' "
                                "or 'nonlinear'.")
        for msg in _unused_shape_notes(aircraft):
            warnings.warn(msg, RuntimeWarning, stacklevel=3)
        # The reference values and the whole Fourier system depend only on the
        # surfaces and N: computed once per geometry (same fingerprint as the
        # lattice cache), read-only. The moment reference point is per call.
        fp = lattice_cache.surfaces_fingerprint(aircraft)
        refs = lattice_cache.geometry_info(fp, aircraft)["auto_ref"]
        aircraft.compute_reference_values(auto=refs)
        main_ar = refs["b_ref"] ** 2 / refs["S_ref"]
        surf = aircraft.surfaces[0]
        N = self._n_terms(surf, settings)
        (b, theta, st, mu, n_idx, lhs, theta_q, q_geo, sin_n_theta, sin_n_theta_q,
         stations) = _fourier_system(fp, surf, N)
        # The term-count warning is also a run-time warning (once per call);
        # without a surface the function gives only that warning.
        for msg in fourier_convergence_notes(None, main_ar, N):
            warnings.warn(msg, RuntimeWarning, stacklevel=3)
        q_data = dict(q_geo)
        q_data["main_ar"] = main_ar
        ref = aircraft.moment_reference()
        q_data["x_ref"] = float(ref[0])
        q_data["y_ref"] = float(ref[1])
        q_data["z_ref"] = float(ref[2])
        q_data["y_surface"] = float(np.asarray(surf.position, dtype=float)[1])
        return (aircraft, surf, N, b, theta, st, mu, n_idx, lhs, theta_q, q_data, sin_n_theta, sin_n_theta_q,
                stations)

    def _result(self, aircraft, surf, N, b, theta, st, mu, n_idx, A, theta_q, q_data,
                sin_n_theta, sin_n_theta_q, alpha, condition, stations: dict | None = None) -> SolverResult:
        V = condition.V_inf
        rho = condition.rho
        S, c_ref = aircraft.S_ref, aircraft.c_ref
        # CL and CDi need the aspect ratio of the wing span b. The reported
        # aspect ratio and span efficiency use b_ref, as in the lattice
        # solvers, so that the values of the solvers can be compared.
        AR = b * b / S
        CL = float(np.pi * AR * A[0])
        CDi = float(np.pi * AR * np.sum(n_idx * A ** 2))
        AR_ref = float(aircraft.b_ref) ** 2 / S
        e = CL ** 2 / (np.pi * AR_ref * CDi) if CDi > 1e-14 else float("nan")

        # Spanwise output at the collocation stations (left tip to right tip).
        sta = _station_data(b, theta, st, sin_n_theta, theta_q) if stations is None else stations
        sin_n = sta["sin_n"]
        gamma = 2.0 * b * V * (sin_n @ A)
        alpha_i = (sin_n @ (n_idx * A)) / sta["sin_th"]
        chord = sta["chord"].copy()
        Cl = 2.0 * gamma / (V * chord)
        alpha_eff = alpha + sta["twist"] - alpha_i
        has_profile = sta["has_profile"]
        spanwise = SpanwiseResult(
            y=sta["y"].copy(), gamma=gamma, Cl=Cl, Cd_i=Cl * alpha_i,
            Cd_profile=sta["Cd0"].copy() if has_profile else None,
            alpha_eff=alpha_eff, alpha_i=alpha_i,
            local_lift=rho * V * gamma, surface_name=surf.name,
            chord=chord, Cm_section=sta["Cm0"].copy(), Cl_freestream=Cl.copy(),
        )

        # Moment of the section forces about the reference point, M_y = r_z F_x - r_x F_z,
        # with y = (b/2) cos(theta): dy = (b/2) sin(theta) d(theta). The force of
        # each section is rho V Gamma dy normal to the local flow, which the
        # downwash turns by alpha_i: a lift part normal to the free stream,
        # (-sin(alpha), 0, cos(alpha)), and an induced-drag part alpha_i along
        # the free stream, (cos(alpha), 0, sin(alpha)) (x aft, z up).
        g_q = 2.0 * b * V * (sin_n_theta_q @ A)
        alpha_i_q = (sin_n_theta_q @ (n_idx * A)) / sta["sin_th_q"]
        dF = q_data["weights"] * rho * V * g_q * sta["dy_dth"]
        ca, sa = np.cos(alpha), np.sin(alpha)
        F_x = dF * (-sa + alpha_i_q * ca)
        F_z = dF * (ca + alpha_i_q * sa)
        q_inf = 0.5 * rho * V * V
        y_q = q_data["y_surface"] + 0.5 * b * np.cos(theta_q)
        # Moments of the section forces about the full reference point (x aft,
        # y right, z up): M = r x F with F = (F_x, 0, F_z).
        r_x = q_data["x_qc"] - q_data["x_ref"]
        r_y = y_q - q_data["y_ref"]
        r_z = q_data["z_qc"] - q_data["z_ref"]
        M_x = float(np.sum(r_y * F_z))
        M_y = float(np.sum(r_z * F_x - r_x * F_z))
        M_z = float(np.sum(-r_y * F_x))
        # The profile drag q c Cd0 dy acts along the free stream, (cos(alpha), 0,
        # sin(alpha)), at the section quarter chord, as in the lattice loads.
        drag = q_inf * q_data["int_c_cd0"]
        drag_x = q_inf * (q_data["int_c_cd0_x"] - q_data["x_ref"] * q_data["int_c_cd0"])
        drag_y = drag * (q_data["y_surface"] - q_data["y_ref"])
        drag_z = q_inf * (q_data["int_c_cd0_z"] - q_data["z_ref"] * q_data["int_c_cd0"])
        M_x += drag_y * sa
        M_y += drag_z * ca - drag_x * sa
        M_z -= drag_y * ca
        section_moment = q_inf * q_data["int_c2_cm0"]
        Cm = float((M_y + section_moment) / (q_inf * S * c_ref))
        # AVL signs: Cl > 0 right wing down, Cn > 0 nose right (geometry axes).
        b_ref = float(aircraft.b_ref)
        Cl_total = float(-M_x / (q_inf * S * b_ref))
        Cn_total = float(-M_z / (q_inf * S * b_ref))
        CDp = float(q_data["int_c_cd0"] / S) if has_profile else None
        CD_total = CDi + (CDp if CDp is not None else 0.0)

        totals = IntegratedResult(
            CL=CL, CDi=CDi, CDp=CDp, CD_total=CD_total if has_profile else None,
            e=e, AR=AR_ref, Cm=Cm, Cl=Cl_total, Cn=Cn_total,
        )
        notes = _unused_shape_notes(aircraft) + fourier_convergence_notes(surf, q_data["main_ar"], N)
        # The direct solve has no tolerance: it counts as converged when its
        # coefficients and totals are finite numbers.
        converged = bool(np.all(np.isfinite(A)) and np.all(np.isfinite([CL, CDi, Cm])))
        totals.trust = evaluate_aerodynamic_trust(
            AR=q_data["main_ar"], condition=condition, spanwise_list=[spanwise], CL=CL, CDi=CDi,
            polar=polar_stats(q_data["polar_limits"], Cl, alpha_eff),
            CD_total=totals.CD_total, converged=converged, n_panels=N, max_sweep_rad=0.0,
            solver_type="fourier", notes=notes,
            taper=surface_tip_chord_ratio(surf) if surf is not None else None,
            CDp=CDp, Cm=Cm,
        )
        return SolverResult(
            spanwise=[spanwise], totals=totals, solver_type="fourier", converged=converged,
            iterations=1, fourier_coefficients=A, condition=condition,
            b_ref=float(aircraft.b_ref), c_ref=float(aircraft.c_ref),
            details={"notes": list(notes)},
        )

    def solve(
        self,
        aircraft: Aircraft | LiftingSurface,
        condition: FlightCondition,
        settings: SolverSettings,
    ) -> SolverResult:
        """Solve the Fourier lifting line for one flight condition.

        Parameters
        ----------
        aircraft : Aircraft or LiftingSurface
            Geometry definition.
        condition : FlightCondition
            Free-stream conditions.
        settings : SolverSettings
            Discretisation parameters.

        Returns
        -------
        SolverResult
            Spanwise and integrated results, with the Fourier coefficients.
        """
        (aircraft, surf, N, b, theta, st, mu, n_idx, lhs, theta_q, q_data, sin_n, sin_n_q,
         stations) = self._prepare(aircraft, condition, settings)
        rhs = mu * (condition.alpha + st["twist"] - st["alpha_L0"])
        with blas_single_thread():
            A = np.linalg.solve(lhs, rhs)
        return self._result(aircraft, surf, N, b, theta, st, mu, n_idx, A, theta_q, q_data,
                            sin_n, sin_n_q, condition.alpha, condition, stations=stations)

    def solve_sweep(
        self,
        aircraft: Aircraft | LiftingSurface,
        condition: FlightCondition,
        settings: SolverSettings,
        alpha_range: np.ndarray,
    ) -> list[SolverResult]:
        """Angle-of-attack sweep: one factorisation, many right-hand sides.

        Each angle [rad] gets the error checks of the flight condition
        (:func:`ventorum.utils.validation.check_flight_condition_values`).
        """
        alphas = np.atleast_1d(np.asarray(alpha_range, dtype=float)).ravel()
        conditions = [dataclasses.replace(condition, alpha=float(a)) for a in alphas]
        for cond in conditions:
            check_flight_condition_values(cond)
        (aircraft, surf, N, b, theta, st, mu, n_idx, lhs, theta_q, q_data, sin_n, sin_n_q,
         stations) = self._prepare(aircraft, condition, settings)
        rhs = mu[:, None] * (alphas[None, :] + st["twist"][:, None] - st["alpha_L0"][:, None])
        with blas_single_thread():
            A_all = np.linalg.solve(lhs, rhs)
        out = []
        for i, cond in enumerate(conditions):
            out.append(self._result(aircraft, surf, N, b, theta, st, mu, n_idx, A_all[:, i], theta_q, q_data,
                                    sin_n, sin_n_q, cond.alpha, cond, stations=stations))
        return out
