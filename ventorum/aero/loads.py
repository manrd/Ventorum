# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""
Forces and moments from a solved vortex lattice.

* Lift, side force and moments: Kutta-Joukowski force on every bound vortex,
  ``F = rho * Gamma * (V_inf + v) x l``, with ``v`` the velocity induced by
  all other vortices (and ground images) at the middle of the bound vortex.
* Induced drag: Trefftz plane far downstream (the wake is straight and
  parallel to the free stream). This is the reference value ``CDi``. The
  drag component of the surface forces is kept as ``CDi_nearfield``.
* Far-field lateral diagnostics (Trefftz plane): the side force of the
  trailing vortex sheet ``CY_farfield`` (wind axes) and the yawing moment of
  the induced-drag distribution ``Cn_trefftz`` (stability axes). The
  near-field ``CY`` and ``Cn`` stay the result values.
* Profile drag: section polar ``Cd(alpha_eff)`` on every strip, at the
  local speed ``|W|`` of its section, ``1/2 rho |W|^2 c ds Cd``
  (:mod:`ventorum.aero.drag_speed`), along the onset.
* Section pitching moment: ``Cm(alpha_eff)`` about the quarter chord
  (``Cm0`` for a linear airfoil), added as a pure couple about the span axis
  of the strip, with the dynamic pressure of the onset in the section plane.
  The part at zero lift takes the cosine of the sweep. With flow along the
  span, the couple turns normal to the onset, about
  ``(U . a) e - (U . e) a`` (:mod:`ventorum.aero.section_couple`).
* Compressibility (``FlightCondition.mach > 0``, vortex lattice in free
  air): the Prandtl-Glauert rule (H. Glauert, "The effect of
  compressibility on the lift of an aerofoil", Proc. R. Soc. Lond. A 118,
  1928; J. D. Anderson, "Fundamentals of Aerodynamics", McGraw-Hill,
  chapter on subsonic compressible flow over airfoils) scales every
  section pressure coefficient by ``1 / beta``, ``beta = sqrt(1 - M^2)``.
  The solve on the stretched lattice gives this scaling to the lift and
  to the camber lift. Apply the same factor to the constant section
  moment ``Cm0`` of a linear airfoil and the one-row pitch damping. The
  effective section angle uses the compressible section slope:
  ``alpha_eff = alpha_L0 + Cl / (a0 / beta)``.
* Section angle of a linear lifting line: ``alpha_eff = alpha_L0 +
  2 Gamma / (a0 c |U_s|)``. ``U_s`` is the onset in the section plane of the
  strip, without its part along the bound vortex
  (:mod:`ventorum.aero.section_speed`). It is the angle of the relation that
  the solver solves. ``Cl`` stays on the speed of the whole onset, so with
  sideslip, on a strip with dihedral and with a yaw rate the angle is not
  ``alpha_L0 + Cl / a0``. The geometric angle of all lifting lines uses the
  chord axis of the same plane.
* Body rates (``FlightCondition.p, q, r``): the onset velocity at each
  point is ``V_inf d - Omega x (x - x_ref)`` (rotation about the moment
  reference point). It replaces the free stream in the Kutta-Joukowski
  forces, in the direction of the profile drag, and in the dynamic pressure
  and the direction of the section moment of each strip (at the quarter
  chord). The speed of the profile drag holds it too. The
  geometric angle of a strip uses the onset at its three-quarter chord.
  The section lift coefficient ``Cl`` of a strip and its effective angle
  ``alpha_L0 + Cl beta / a0`` use the dynamic pressure of the onset at the
  quarter chord, ``Cl = 2 Gamma / (|U_qc| c)``; the free-stream value
  ``2 Gamma / (V_inf c)`` is kept as ``Cl_freestream``.
  The wake and the Trefftz plane stay along the free stream. Thus the strip
  induced-drag coefficient ``Cd_i`` stays on the free-stream dynamic
  pressure: the strips are the parts of the total induced drag ``CDi``,
  which uses ``V_inf``. The strip ``local_lift`` is ``rho |U_qc| Gamma`` [N/m],
  with the same onset ``U_qc`` as the strip ``Cl``, so that
  ``local_lift = Cl (rho |U_qc|^2 / 2) c``; without rates it is
  ``rho V_inf Gamma``. With one
  chordwise panel, the section moment gets the thin-airfoil term of the
  chordwise change of the rotation velocity (-pi/(4 beta) per unit
  q c / (2 V) at zero rate on a straight wing).

Reported moments use the standard aircraft convention (body axes x forward,
y right, z down): ``Cl > 0`` right wing down, ``Cm > 0`` nose up,
``Cn > 0`` nose right. The geometry axes are x aft, y right, z up, so
``Cl = -Mx/(q S b)``, ``Cm = My/(q S c)``, ``Cn = -Mz/(q S b)``.

References
----------
* J. Katz and A. Plotkin, "Low-Speed Aerodynamics", 2nd ed., Cambridge University
  Press, 2001: the Kutta-Joukowski force on a bound vortex and the induced
  drag in the Trefftz plane.
* M. Drela, "Flight Vehicle Aerodynamics", MIT Press, 2014: the Trefftz-plane induced drag and the near-field forces.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ventorum.aero.drag_speed import drag_speed
from ventorum.aero.joint_legs import leave_out_joint_legs
from ventorum.aero.section_couple import couple_axis_parts, couple_geometry, section_plane_couple
from ventorum.aero.section_speed import section_axis, section_speed_ratio, span_part
from ventorum.aero.system import (
    GroundPlane,
    UnknownMap,
    build_sources,
    freestream_direction,
    has_rates,
    is_symmetric_condition,
    lift_direction,
    panel_targets,
    rotation_vector,
    rotation_velocity,
    side_direction,
)
from ventorum.aero.vortex import (
    HorseshoeSet,
    Targets,
    _induced_velocity_batch,
    _trefftz_normalwash_batch,
    induced_velocity,
    new_kernel_cache,
    trefftz_normalwash_prepared,
    trefftz_prepare,
)
from ventorum.core.datatypes import (
    FlightCondition,
    IntegratedResult,
    LinearAirfoil,
    SpanwiseResult,
)
from ventorum.geometry.chord_joints import (
    UnevenEdges,
    free_joint_legs,
    free_leg_scales,
    free_leg_stations,
    uneven_edges,
)
from ventorum.geometry.lattice import (
    CORE_RADIUS_FRACTION,
    CROSS_SURFACE_CORE_FRACTION,
    VortexLattice,
    _wake_nodes,
    section_cd,
    section_cm,
)
from ventorum.utils.vec import cross3


@dataclass
class LoadsResult:
    """Everything the solvers need to build a :class:`SolverResult`."""

    totals: IntegratedResult
    spanwise: list[SpanwiseResult]
    strip_gamma: np.ndarray
    strip_force: np.ndarray
    alpha_eff: np.ndarray
    extras: dict[str, Any] = field(default_factory=dict)


_cross = cross3  # shared helper (same formula as numpy.cross)


def group_strips_by_airfoil(airfoils: list) -> list[tuple[Any, np.ndarray]]:
    """Strip indices grouped by airfoil object (identity)."""
    groups: dict[int, tuple[Any, list[int]]] = {}
    for i, af in enumerate(airfoils):
        key = id(af)
        if key not in groups:
            groups[key] = (af, [])
        groups[key][1].append(i)
    return [(af, np.asarray(idx, dtype=int)) for af, idx in groups.values()]


def trefftz_induced_drag(
    lattice: VortexLattice,
    strip_gamma: np.ndarray,
    wake_dir: np.ndarray,
    rho: float,
    ground: GroundPlane | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Induced drag from the Trefftz plane.

    Parameters
    ----------
    lattice : VortexLattice
        The lattice.
    strip_gamma : (n_strips,)
        Circulation of each strip [m^2/s].
    wake_dir : (3,)
        Unit vector of the wake direction [-].
    rho : float
        Air density [kg/m^3].
    ground : GroundPlane or None
        Ground plane (image wake), or None in free air.

    Returns
    -------
    D_i : float
        Induced drag [N].
    w_n : (n_strips,)
        Normal wash at each strip in the Trefftz plane [m/s] (negative is
        downwash for a lifting strip).
    seg_len : (n_strips,)
        Length of each strip projected on the Trefftz plane [m].
    """
    from ventorum.utils.validation import _check_array, _finite_value

    _check_array("strip_gamma [m^2/s]", strip_gamma, (lattice.n_strips,), finite=False)
    _check_array("wake_dir [-]", wake_dir, (3,))
    _finite_value("rho [kg/m^3]", rho)
    if rho <= 0.0:
        raise ValueError(f"rho={rho!r} kg/m^3 must be > 0.")
    D_i, w_n, seg_len = trefftz_induced_drag_batch(
        lattice, np.asarray(strip_gamma, dtype=float)[None, :], np.asarray(wake_dir, dtype=float)[None, :],
        np.array([float(rho)]), [ground])
    return float(D_i[0]), w_n[0], seg_len[0]


# Test hook only: True makes trefftz_induced_drag_batch use the full
# evaluation also in symmetric cases (the tests compare the two paths).
_FORCE_FULL_TREFFTZ = False


def trefftz_induced_drag_batch(
    lattice: VortexLattice,
    strip_gammas: np.ndarray,
    wake_dirs: np.ndarray,
    rho: np.ndarray,
    grounds: list[GroundPlane | None],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Induced drag from the Trefftz plane for K cases on the same lattice.

    Each case gets the same result, to the last bit, as
    :func:`trefftz_induced_drag` with its own inputs.

    Parameters
    ----------
    strip_gammas : (K, n_strips)
        Circulation of every strip [m^2/s].
    wake_dirs : (K, 3)
        Wake direction of each case (the normal of its Trefftz plane).
    rho : (K,)
        Air density [kg/m^3].
    grounds : list of GroundPlane or None
        Ground plane of each case.

    Returns
    -------
    D_i : (K,)
        Induced drag [N].
    w_n : (K, n_strips)
        Normal wash in the Trefftz plane [m/s].
    seg_len : (K, n_strips)
        Length of each strip projected on the Trefftz plane [m].
    """
    from ventorum.utils.validation import _check_array

    _check_array("strip_gammas [m^2/s]", strip_gammas, (None, lattice.n_strips), finite=False)
    _check_array("wake_dirs [-]", wake_dirs, (len(strip_gammas), 3))
    _check_array("rho [kg/m^3]", rho, (len(strip_gammas),))
    if np.any(np.asarray(rho) <= 0.0):
        raise ValueError("rho [kg/m^3] must be > 0.")
    K, n_s = strip_gammas.shape
    te_l, te_r = lattice.wake_left, lattice.wake_right
    d, pl, pr, seg, seg_len, q = _trefftz_trace(lattice, wake_dirs)
    qn = _cross(d[:, None, :], seg)
    qn /= np.maximum(np.linalg.norm(qn, axis=-1, keepdims=True), 1e-300)
    w_n = np.empty((K, n_s))
    can_fold = lattice.can_fold_symmetry()
    right = np.flatnonzero(lattice.strip_is_right)
    left = np.flatnonzero(~lattice.strip_is_right)
    mirror = lattice.strip_mirror
    has_half = bool(can_fold and right.size > 0 and left.size > 0)
    pos = np.full(n_s, -1, dtype=np.int64)
    if has_half:
        pos[right] = np.arange(right.size)

    # The cases with the same vortex set (with or without ground images) and
    # the same evaluation points (all strips, or the right half) share their
    # core data: one batched kernel call evaluates them together.
    groups: dict[tuple[bool, bool], list[tuple[int, np.ndarray, np.ndarray]]] = {}
    for k in range(K):
        sg = strip_gammas[k]
        p_vort = np.vstack([pr[k], pl[k]])
        g_vort = np.concatenate([sg, -sg])
        ground = grounds[k]
        if ground is not None:
            pts = ground.reflect_points(np.vstack([te_r, te_l]))
            p_img = pts - (pts @ d[k])[:, None] * d[k]
            p_vort = np.vstack([p_vort, p_img])
            g_vort = np.concatenate([g_vort, -g_vort])

        use_half = False
        if has_half and not _FORCE_FULL_TREFFTZ:
            use_half = _trefftz_case_symmetric(sg, wake_dirs[k], ground, left, mirror)
        groups.setdefault((ground is not None, use_half), []).append((k, p_vort, g_vort))

    for (with_images, use_half), items in groups.items():
        prep = _trefftz_core_data(lattice, with_images, right_only=use_half)
        ks = [k for k, _, _ in items]
        wn_all = None
        if len(items) > 1:
            q_c, qn_c = (q[ks][:, right], qn[ks][:, right]) if use_half else (q[ks], qn[ks])
            wn_all = _trefftz_normalwash_batch(q_c, qn_c, np.stack([p for _, p, _ in items]),
                                              np.stack([g for _, _, g in items]), d[ks], prep)
        for j, (k, p_vort, g_vort) in enumerate(items):
            if use_half:
                if wn_all is None:
                    wn_r = trefftz_normalwash_prepared(q[k][right], qn[k][right], p_vort, g_vort, d[k], prep)
                else:
                    wn_r = wn_all[j]
                w_n[k, right] = wn_r
                w_n[k, left] = wn_r[pos[mirror[left]]]
            elif wn_all is None:
                w_n[k] = trefftz_normalwash_prepared(q[k], qn[k], p_vort, g_vort, d[k], prep)
            else:
                w_n[k] = wn_all[j]
    D_i = -0.5 * rho * np.sum(strip_gammas * w_n * seg_len, axis=1)
    return D_i, w_n, seg_len


def _trefftz_trace(lattice: VortexLattice, wake_dirs: np.ndarray) -> tuple:
    """Return the trace of the trailing edges in the Trefftz plane of K cases.

    Parameters
    ----------
    lattice : VortexLattice
        The lattice.
    wake_dirs : (K, 3)
        Wake direction of each case (the normal of its Trefftz plane).

    Returns
    -------
    tuple
        ``(d, pl, pr, seg, seg_len, q)``: the unit plane normals (K, 3), the
        left and right start points of the wake legs projected on the plane
        (K, n_strips, 3) [m], the trace segment ``pr - pl`` of each strip
        (K, n_strips, 3) [m], its length (K, n_strips) [m], and the
        evaluation point of each strip at the span fraction ``cp_frac``
        (K, n_strips, 3) [m].
    """
    wake_dirs = np.asarray(wake_dirs, dtype=float)
    K = wake_dirs.shape[0]
    n_s = lattice.n_strips
    te_l, te_r = lattice.wake_left, lattice.wake_right
    d = np.empty((K, 3))
    for k in range(K):
        dk = np.asarray(wake_dirs[k], dtype=float)
        d[k] = dk / np.linalg.norm(dk)
    # Projection on the plane: p - (p . d) d.
    dot_l = np.empty((K, n_s))
    dot_r = np.empty((K, n_s))
    for k in range(K):
        dot_l[k] = te_l @ d[k]
        dot_r[k] = te_r @ d[k]
    pl = te_l - dot_l[:, :, None] * d[:, None, :]
    pr = te_r - dot_r[:, :, None] * d[:, None, :]
    seg = pr - pl
    seg_len = np.linalg.norm(seg, axis=-1)
    q = pl + lattice.cp_frac[:, None] * seg
    return d, pl, pr, seg, seg_len, q


def _trefftz_case_symmetric(
    sg: np.ndarray,
    wake_dir: np.ndarray,
    ground: GroundPlane | None,
    left: np.ndarray,
    mirror: np.ndarray,
) -> bool:
    """Return True if one Trefftz-plane case is symmetric about y = 0.

    The lattice must allow the fold (the caller checks it). The case is
    symmetric when the wake direction and the ground normal have no y
    component and the circulation *sg* [m^2/s] of each left strip equals
    that of its mirror strip (to 1e-12 of the largest value).
    """
    case_is_sym = (wake_dir[1] == 0.0) and (ground is None or abs(ground.normal[1]) <= 1e-12)
    if not case_is_sym:
        return False
    sg_max = max(float(np.max(np.abs(sg))), 1e-300)
    return _close(sg[left], sg[mirror[left]], 1e-12 * sg_max)


def trefftz_lateral_batch(
    lattice: VortexLattice,
    strip_gammas: np.ndarray,
    w_n: np.ndarray,
    wake_dirs: np.ndarray,
    conditions: list[FlightCondition],
    grounds: list[GroundPlane | None],
    S_ref: float,
    b_ref: float,
    ref_point: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Far-field lateral diagnostics from the Trefftz plane for K cases on the same lattice.

    Two values per case, next to the near-field ``CY`` and ``Cn``:

    * ``CY_farfield``: the Kutta-Joukowski force of the trailing vortex
      sheet in the Trefftz plane. Each strip trace segment ``ds`` (from the
      left to the right trailing-edge point, projected on the plane) with
      the circulation ``Gamma`` gives ``F = rho V_inf Gamma (V_hat x ds)``
      [N], with ``V_hat`` the free-stream direction. ``CY_farfield`` is the
      sum of the components along the wind-axis side direction
      (``lift_direction x V_hat``, positive to the right), divided by
      ``q S_ref``.
    * ``Cn_trefftz``: the yawing moment of the Trefftz-plane induced-drag
      distribution about the moment reference point, in stability axes.
      The induced drag of a strip is ``D'_i = -0.5 rho Gamma_i w_n,i
      |ds_i|`` [N] (the distribution of :func:`trefftz_induced_drag_batch`,
      along the free stream). Its arm is the vector from the reference
      point to the strip evaluation point, both projected on the Trefftz
      plane. ``Cn_trefftz = -(sum arm_i x D'_i V_hat) . z_s / (q S_ref
      b_ref)``, with ``z_s`` the stability z axis (the lift direction, up
      in the geometry axes). With the lateral arm ``y_i`` along the side
      direction this is ``sum D'_i y_i / (q S_ref b_ref)``: more drag on
      the right wing gives ``Cn > 0`` (nose right), as for ``Cn``.

    The trace is the trace of the induced drag (the trailing edges of the
    lattice; a deflected control turns the panel normals and does not move
    the trailing edge). In ground effect the normal wash ``w_n`` includes
    the image wake, as in the induced drag. A symmetric case (the cases
    where :func:`trefftz_induced_drag_batch` evaluates one half) gives 0
    exactly for both values.

    Parameters
    ----------
    lattice : VortexLattice
        The lattice of all cases.
    strip_gammas : (K, n_strips)
        Circulation of every strip [m^2/s].
    w_n : (K, n_strips)
        Normal wash in the Trefftz plane [m/s] (from
        :func:`trefftz_induced_drag_batch`).
    wake_dirs : (K, 3)
        Wake direction of each case (the normal of its Trefftz plane).
    conditions : list of FlightCondition
        Flight condition of each case (speed [m/s], density [kg/m^3],
        alpha and beta [rad]).
    grounds : list of GroundPlane or None
        Ground plane of each case.
    S_ref : float
        Reference area [m^2].
    b_ref : float
        Reference span [m].
    ref_point : (3,) or None
        Moment reference point [m]. None is the origin.

    Returns
    -------
    CY_farfield : (K,)
        Far-field side-force coefficient in wind axes [-].
    Cn_trefftz : (K,)
        Yawing-moment coefficient of the induced-drag distribution in
        stability axes [-].

    References
    ----------
    * J. Katz and A. Plotkin, "Low-Speed Aerodynamics", 2nd ed., Cambridge
      University Press, 2001: the Kutta-Joukowski force and the Trefftz
      plane.
    * M. Drela, "Flight Vehicle Aerodynamics", MIT Press, 2014: the
      far-field force of the trailing vortex sheet in the Trefftz plane.
    """
    G = np.asarray(strip_gammas, dtype=float)
    W = np.asarray(w_n, dtype=float)
    K = G.shape[0]
    WD = np.asarray(wake_dirs, dtype=float).reshape(K, 3)
    rp = np.zeros(3) if ref_point is None else np.asarray(ref_point, dtype=float)
    # All cases at once (the GPU pipelines call this on the host for the whole batch).
    # Projection on the plane: p - (p . d) d. The two sums use the triple
    # product: (u x ds) . y = ds . (y x u), and (a x D' u) . z = D' a . (u x z).
    d = WD / np.linalg.norm(WD, axis=1, keepdims=True)
    te_l, te_r = lattice.wake_left, lattice.wake_right
    dte = te_r - te_l                                              # (n_s, 3)
    p_cp = te_l + lattice.cp_frac[:, None] * dte                   # evaluation points before the projection
    V = np.array([float(c.V_inf) for c in conditions])
    rho = np.array([float(c.rho) for c in conditions])
    alpha = np.array([float(c.alpha) for c in conditions])
    beta = np.array([float(c.beta) for c in conditions])
    ca, sa, cb, sb = np.cos(alpha), np.sin(alpha), np.cos(beta), np.sin(beta)
    D = np.stack([ca * cb, -sb, sa * cb], axis=1)                  # free-stream direction
    L = np.stack([-sa, np.zeros(K), ca], axis=1)                   # lift direction (stability z, up)
    S = _cross(L, D)                                               # wind-axis side direction
    qS = 0.5 * rho * V * V * float(S_ref)
    u_cy = _cross(S, D)                                            # (K, 3)
    u_cn = _cross(D, L)                                            # (K, 3)
    dte_d = dte @ d.T                                              # (n_s, K)
    # ds . u = dte . u - (dte . d)(d . u)
    seg_u = (dte @ u_cy.T - dte_d * np.sum(d * u_cy, axis=1)[None, :]).T
    cy = rho * V * np.sum(G * seg_u, axis=1) / qS
    seg_len = np.sqrt(np.maximum(np.sum(dte * dte, axis=1)[:, None] - dte_d * dte_d, 0.0)).T
    Dp = -0.5 * rho[:, None] * G * W * seg_len
    # The arm is (q - rp) projected on the plane: a . u = (p - rp) . u - ((p - rp) . d)(d . u).
    rel = p_cp - rp[None, :]
    arm_u = (rel @ u_cn.T - (rel @ d.T) * np.sum(d * u_cn, axis=1)[None, :]).T
    cn = -np.sum(Dp * arm_u, axis=1) / (qS * float(b_ref))
    # Symmetric cases: both values are 0 exactly. The rule is the rule of
    # _trefftz_case_symmetric, for all cases at once.
    left = np.flatnonzero(~lattice.strip_is_right)
    if lattice.can_fold_symmetry() and 0 < left.size < lattice.n_strips:
        flat = np.array([g is None or abs(g.normal[1]) <= 1e-12 for g in grounds], dtype=bool)
        cand = (WD[:, 1] == 0.0) & flat
        if cand.any():
            g_max = np.maximum(np.max(np.abs(G), axis=1), 1e-300)
            same = np.all(np.abs(G[:, left] - G[:, lattice.strip_mirror[left]]) <= 1e-12 * g_max[:, None], axis=1)
            sym = cand & same
            cy[sym] = 0.0
            # The yaw moment of a symmetric drag distribution is 0 only about a
            # reference point on the plane y = 0; off that plane the drag has
            # the arm y_ref, and the computed value above is kept.
            if float(rp[1]) == 0.0:
                cn[sym] = 0.0
    return cy, cn


def _trefftz_core_data(lattice: VortexLattice, with_images: bool, right_only: bool = False) -> tuple:
    """Core data of the Trefftz-plane vortices (lattice-only, cached on the lattice).

    The VLM uses the narrowest adjacent strip width [m] to set one
    core radius [m] per physical wake node. The signed terms then give
    the circulation jump (J. Katz and A. Plotkin, 2001, chapters 8 and 12).
    The lifting line uses the core of each strip in the near field at both
    ends of the strip. Then the wash is two times the downwash of the
    trailing legs at the bound vortex of a straight lifting line, and the
    two drags agree. In both models the ends at a joint have one core
    (:attr:`~ventorum.geometry.lattice.VortexLattice.core_width`), also
    when a small gap gives the VLM two wake nodes there. Ground
    images repeat the source cores. The cross-surface core at each
    target follows the near-field rule of :func:`panel_targets`.

    Parameters
    ----------
    lattice : VortexLattice
        The lattice.
    with_images : bool
        If True, the vortices include the ground images.
    right_only : bool, optional
        If True, the target data (core group and core radius of the
        evaluation points) is only for the strips on the right half
        (``lattice.strip_is_right``), in their index order. The source data
        stays the same (all vortices). The half evaluation of symmetric
        cases uses it. Default False (all strips).

    Returns
    -------
    tuple
        The prepared core data of ``vortex.trefftz_prepare``, as given to
        ``trefftz_normalwash_prepared``.
    """
    key = ("trefftz_core_data", with_images, right_only)
    prep = lattice.geom_cache.get(key)
    if prep is not None:
        return prep
    base_key = ("trefftz_core_data", with_images)
    base_prep = lattice.geom_cache.get(base_key)
    if base_prep is None:
        group = _core_group_of(lattice)
        width = lattice.width
        targets = Targets(group=group, rc=CROSS_SURFACE_CORE_FRACTION * width)
        # Match the source order in trefftz_induced_drag_batch, right ends first.
        if lattice.collocation == "vlm":
            node = _wake_nodes(lattice.wake_right, lattice.wake_left, group, lattice.strip_surface, width)
            core = lattice.core_width
            ends = np.where(lattice.strip_joint[:, ::-1].T.ravel() >= 0, np.tile(core, 2), np.tile(width, 2))
            shortest = np.full(node.max() + 1, np.inf)
            np.minimum.at(shortest, node, ends)
            rc_vort = CORE_RADIUS_FRACTION * shortest[node]
        else:
            rc_vort = np.tile(CORE_RADIUS_FRACTION * lattice.core_width, 2)
        if with_images:
            rc_vort = np.tile(rc_vort, 2)
        g_src = np.tile(group, 4 if with_images else 2)
        base_prep = trefftz_prepare(lattice.n_strips, rc_vort.size, rc_vort, group=g_src, targets=targets)
        lattice.geom_cache[base_key] = base_prep
        lattice.geom_cache[("trefftz_core_data", with_images, False)] = base_prep
    if not right_only:
        return base_prep
    rc2_arr, src_group, tg_group, tg_rc2, use_tg = base_prep
    right = np.flatnonzero(lattice.strip_is_right)
    prep = (
        rc2_arr,
        src_group,
        np.ascontiguousarray(tg_group[right]),
        np.ascontiguousarray(tg_rc2[right]),
        use_tg,
    )
    lattice.geom_cache[key] = prep
    return prep


_MIRROR = np.array([1.0, -1.0, 1.0])


def _close(a: np.ndarray, b: np.ndarray, atol: float) -> bool:
    """Return True if ``|a - b| <= atol`` everywhere (``np.allclose`` with rtol 0, finite data).

    A NaN gives False, as in ``np.allclose``. It avoids the temporary arrays of
    ``np.isclose``, which cost more than the comparison for small arrays.
    """
    return bool(np.all(np.abs(a - b) <= atol))


def _symmetric_fold(
    lattice: VortexLattice,
    gamma_panel: np.ndarray,
    points: list[np.ndarray],
    swap: list[int],
    leg_forces: bool | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the panels to evaluate and the mirror map, or None if the case is not symmetric.

    *points* holds arrays of evaluation points per panel (for example the
    force points and the two leg mid-points). On a symmetric case the point
    set ``points[k]`` of a left panel is the mirror image of the point set
    ``points[swap[k]]`` of its mirror panel. The function checks this, and
    that the circulation is symmetric, before it allows the fold.
    """
    cache = lattice.geom_cache
    has_legs = bool(leg_forces if leg_forces is not None else (len(points) > 1))
    key = ("symmetric_fold_geometry", has_legs)
    geom = cache.get(key)

    if geom is None:
        if not lattice.can_fold_symmetry():
            cache[key] = False
            return None
        mirror = lattice.panel_mirror
        left = np.flatnonzero(~lattice.strip_is_right[lattice.panel_strip])
        if left.size == 0:
            cache[key] = False
            return None
        scale = max(float(np.max(np.abs(lattice.all_points()))), 1.0)
        for k, pk in enumerate(points):
            if not _close(pk[left], points[swap[k]][mirror[left]] * _MIRROR, 1e-12 * scale):
                cache[key] = False
                return None
        right = np.flatnonzero(lattice.strip_is_right[lattice.panel_strip])
        geom = (right, left)
        cache[key] = geom
    elif geom is False:
        return None

    right, left = geom
    mirror = lattice.panel_mirror
    g = np.asarray(gamma_panel, dtype=float)
    gmax = max(float(np.max(np.abs(g))), 1e-300)
    if not _close(g[left], g[mirror[left]], 1e-12 * gmax):
        return None
    return right, left


# Leg-force rules (see :func:`leg_force_rules`).
#: Fold angle [rad] about the edge line at which a kink edge carries no leg
#: force at all. Below it, the leg force of the tangential rule is scaled by
#: ``1 - fold / LEG_KINK_BLEND_RAD``, so the loads stay continuous when the
#: dihedral of a surface goes through zero. The value 1 deg is a code
#: setting without a published source or study (see "Leg forces:
#: derivation" in docs/theory/forces_and_moments.md, item 5, for the kink
#: rule and the reason for the blend). At the root of a symmetric
#: surface the fold is twice the dihedral, so the blend acts for a dihedral
#: below 0.5 deg. Inside the blend only CY_beta changes its trend: on a
#: rectangular test wing (VLM) its slope against the dihedral is of the
#: order of 1e-3 per rad per deg of dihedral. Cl_beta and Cn_beta stay
#: linear in the dihedral through the blend.
LEG_KINK_BLEND_RAD = float(np.radians(1.0))
#: Fold angles [rad] below this value are round-off of the geometry
#: definition, not a kink.
LEG_KINK_ROUNDOFF_RAD = 1e-9
#: Number of candidate leg pairs that :func:`_leg_force_rules_geometric`
#: processes together [-] (the join measure). The join measure holds several
#: transient arrays of one value per candidate pair; their peak is about
#: 255 bytes per pair for the full pair array. Row blocks of 8192 pairs
#: bound these arrays to a few MiB and keep the vector operations large
#: enough for low Python overhead: at 12,000 panels the tracemalloc peak of
#: the first call falls from 41.5 to 10.3 MiB (linear lattice) and from
#: 31.6 to 10.2 MiB (VLM lattice). The leg groups and the rule arrays do not
#: change: each pair gets the same scalar operations in the same order.
LEG_RULE_PAIR_BLOCK = 8192

#: Leg kinds of :func:`leg_force_rules`.
LEG_FREE, LEG_SHARED, LEG_KINK = 0, 1, 2

# Largest difference of two bound points that counts as the same point, over the chord [-].
_SAME_POINT_REL = 1e-9
#: :func:`near_field_shares`: the least reference force of a group of joined surfaces, as a force coefficient on
#: its strip area, and as a part of the reference force of the whole lattice [-].
_SHARE_CF_FLOOR = 0.1
_SHARE_WHOLE_FLOOR = 0.05


def _leg_edge_data(lattice: VortexLattice) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return per leg the surface, the edge in the surface, the direction into the strip and a width.

    The direction is the spanwise definition direction of the strip, from
    the edge into the strip. The width [m] is the narrowest strip width [m] next to the edge on the surface of the
    leg. The a-leg of a strip lies on its first edge, the b-leg on its second
    edge (the strips are ordered along each surface).
    """
    n_p = lattice.n_panels
    ps = np.asarray(lattice.panel_strip)
    w_s = np.asarray(lattice.width, dtype=float)
    surf_of_strip = np.asarray(lattice.strip_surface)
    edge = np.empty(2 * n_p, dtype=np.int64)
    into = np.zeros((2 * n_p, 3))
    narrow = np.empty(2 * n_p)
    surf = np.concatenate([surf_of_strip[ps], surf_of_strip[ps]])
    span = np.zeros((w_s.size, 3))
    for sf in lattice.surfaces:
        sl = sf.strips
        d = getattr(sf, "strip_span_def", None)
        if d is None:
            # No definition data (a lattice built elsewhere): the y-z direction of the quarter-chord line.
            q_l = lattice.le_left[sl] + 0.25 * (lattice.te_left[sl] - lattice.le_left[sl])
            q_r = lattice.le_right[sl] + 0.25 * (lattice.te_right[sl] - lattice.le_right[sl])
            d = q_r - q_l
            d[:, 0] = 0.0
            d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-300)
        span[sl] = d
    k = np.arange(w_s.size)
    same_prev = (k > 0) & (surf_of_strip[np.maximum(k - 1, 0)] == surf_of_strip)
    same_next = (k < w_s.size - 1) & (surf_of_strip[np.minimum(k + 1, w_s.size - 1)] == surf_of_strip)
    prev = np.where(same_prev, w_s[np.maximum(k - 1, 0)], w_s)
    nxt = np.where(same_next, w_s[np.minimum(k + 1, w_s.size - 1)], w_s)
    start = np.array([sf.strips.start for sf in lattice.surfaces])
    local = k - start[surf_of_strip]
    edge[:n_p] = local[ps]
    edge[n_p:] = local[ps] + 1
    into[:n_p] = span[ps]
    into[n_p:] = -span[ps]
    narrow[:n_p] = np.minimum(w_s, prev)[ps]
    narrow[n_p:] = np.minimum(w_s, nxt)[ps]
    return surf, edge, into, narrow


def leg_segments(lattice: VortexLattice) -> tuple[np.ndarray, np.ndarray]:
    """Return the start and end points [m] of the chordwise leg segments of every panel.

    Without leg nodes (``lattice.a_kink`` is None) the rows are the legs
    ``a_te -> a`` (first ``n_panels`` rows) and ``b -> b_te`` (next
    ``n_panels`` rows). With leg nodes the rows are ``a_kink -> a``,
    ``b -> b_kink``, ``a_te -> a_kink`` and ``b_kink -> b_te``, ``n_panels``
    rows each. A straight leg then has a zero-length aft segment, which
    carries no force.

    Parameters
    ----------
    lattice : VortexLattice
        The lattice. Lengths in metres.

    Returns
    -------
    start, end : numpy.ndarray
        Segment end points [m], shape (2 n_panels, 3) or (4 n_panels, 3).
    """
    if lattice.a_kink is None:
        return np.vstack([lattice.a_te, lattice.b]), np.vstack([lattice.a, lattice.b_te])
    a_e, b_e = leg_ends(lattice)
    return (np.vstack([lattice.a_kink, lattice.b, a_e, lattice.b_kink]),
            np.vstack([lattice.a, lattice.b_kink, lattice.a_kink, b_e]))


def leg_ends(lattice: VortexLattice) -> tuple[np.ndarray, np.ndarray]:
    """Return the aft ends ``(a_end, b_end)`` [m] of the own leg segments of every panel, shape (n_panels, 3).

    The ends are the trailing-edge points, or on a leg chain the bound
    points of the next panel (see ``VortexLattice.leg_next``).
    """
    if lattice.leg_next is None:
        return lattice.a_te, lattice.b_te
    from ventorum.aero.vortex import chain_ends

    return chain_ends(lattice.a, lattice.b, lattice.a_te, lattice.b_te, lattice.leg_next)


def mixed_edge_leg_rows(lattice: VortexLattice) -> np.ndarray:
    """Return the rows of :func:`leg_segments` on the strip edges whose two sides have other bound points.

    The legs of the two sides of a strip edge are one vortex. With the same
    bound points on both sides they lie on the same points, so the forces of
    the two sides add up to the force of the difference of their
    circulations. Other bound points on the two sides (other chord rows, for
    example of two controls with other hinge fractions) divide the legs in
    two ways. Only there can the legs keep a false force on each other. The
    edges inside a surface and the edges at a joint of surfaces count.

    Parameters
    ----------
    lattice : VortexLattice
        The lattice. Lengths in metres.

    Returns
    -------
    numpy.ndarray
        Row indices of :func:`leg_segments`, shape (m,) int. Empty for most
        lattices.
    """
    key = ("joint_legs", "mixed_rows")
    cached = lattice.geom_cache.get(key)
    if cached is not None:
        return cached
    n_s, n_c, n_p = lattice.n_strips, lattice.n_chord, lattice.n_panels
    # Bound points of the left and of the right edge of each strip.
    bound = np.stack((lattice.a.reshape(n_s, n_c, 3), lattice.b.reshape(n_s, n_c, 3)))
    mixed = np.zeros((2, n_s), dtype=bool)
    surface = np.asarray(lattice.strip_surface)
    inner = np.flatnonzero(surface[:-1] == surface[1:])
    gap = np.max(np.abs(bound[1, inner] - bound[0, inner + 1]), axis=(1, 2))
    other = inner[gap > _SAME_POINT_REL * lattice.chord[inner]]
    mixed[1, other] = mixed[0, other + 1] = True
    joint = lattice.strip_joint
    for number in np.unique(joint[joint >= 0]):
        strips, sides = np.nonzero(joint == number)
        points = bound[sides, strips]
        if np.max(np.abs(points - points[0])) > _SAME_POINT_REL * float(np.max(lattice.chord[strips])):
            mixed[sides, strips] = True
    # The row sets of leg_segments alternate between the left and the right legs.
    sets = 2 if lattice.a_kink is None else 4
    rows = np.concatenate([k * n_p + np.flatnonzero(np.repeat(mixed[k % 2], n_c)) for k in range(sets)])
    edges = uneven_edges(lattice)
    if edges is not None:
        # The force on the free part of an edge is not a force between two divisions of one vortex.
        rows = np.setdiff1d(rows, np.concatenate([np.empty(0, dtype=int), *(q.rows for q in free_joint_legs(lattice, edges))]))
    if rows.size:
        lattice.geom_cache[key] = rows
    return rows


def near_field_shares(lattice: VortexLattice, condition: FlightCondition,
                      loads: LoadsResult) -> tuple[float, float] | None:
    """Return how far the near field is from the circulation, for the strips and for the legs on mixed edges [-].

    Each value is the largest share of the groups of joined surfaces
    (``lattice.strip_core_group``). A share of the whole lattice would hide a
    wrong part behind a large right one, for example a tail behind a wing.
    The first value is the near-field force of the strips of a group minus
    the Kutta-Joukowski force of their circulation at the onset velocity (the
    free stream, the body rates and the body wash). The second value is the
    induced-velocity force of the legs on the mixed edges of the group
    (:func:`mixed_edge_leg_rows`). Both use the components across the free
    stream, so the induced drag does not enter. Both are over the force of
    the circulation of the group. This reference is not smaller than the
    force of a force coefficient of 0.1 on the strip area of the group (a
    tail at zero lift has almost no force), and not smaller than 5 % of the
    reference of the whole lattice, which has the same coefficient floor (the
    induced flow of a wing acts on a very small part, and its own force says
    little there). The trust score reads both values
    (:mod:`ventorum.core.trust`).

    Parameters
    ----------
    lattice : VortexLattice
        The lattice of the loads.
    condition : FlightCondition
        The flight condition of the loads.
    loads : LoadsResult
        The loads of one case.

    Returns
    -------
    tuple of float or None
        ``(near field, mixed-edge legs)``, or None when the loads have no
        circulation force (a lifting line).
    """
    circulation = loads.extras.get("circulation_force")  # per strip [N]
    if circulation is None:
        return None
    wind = freestream_direction(condition.alpha, condition.beta)

    def across(force: np.ndarray) -> np.ndarray:
        return force - np.outer(force @ wind, wind)

    circulation = across(circulation)
    difference = across(loads.strip_force) - circulation
    edge = loads.extras.get("mixed_edge_force")
    edge = np.zeros_like(circulation) if edge is None else across(edge)
    pressure = 0.5 * condition.rho * condition.V_inf**2
    whole = max(float(np.linalg.norm(circulation.sum(axis=0))),
                _SHARE_CF_FLOOR * pressure * float(lattice.area.sum()))
    group = lattice.strip_surface if lattice.strip_core_group is None else lattice.strip_core_group
    near = legs = 0.0
    for number in np.unique(group):
        own = group == number
        scale = max(float(np.linalg.norm(circulation[own].sum(axis=0))),
                    _SHARE_CF_FLOOR * pressure * float(lattice.area[own].sum()), _SHARE_WHOLE_FLOOR * whole)
        near = max(near, float(np.linalg.norm(difference[own].sum(axis=0))) / scale)
        legs = max(legs, float(np.linalg.norm(edge[own].sum(axis=0))) / scale)
    return near, legs


def leg_strength(lattice: VortexLattice, gamma_panel: np.ndarray) -> np.ndarray:
    """Return the circulation [m^2/s] of the own leg segments of every panel.

    Without leg chains it is the panel circulation. On a chain the own
    segments of a panel are on the legs of every panel before it on the
    chain, so their circulation is the sum over these panels (the shared
    filament of a vortex-ring lattice).

    Parameters
    ----------
    lattice : VortexLattice
        The lattice.
    gamma_panel : numpy.ndarray
        Panel circulations [m^2/s], shape (..., n_panels).

    Returns
    -------
    numpy.ndarray
        Circulations [m^2/s] with the shape of *gamma_panel*.
    """
    if lattice.leg_next is None or not np.any(lattice.leg_next):
        return gamma_panel
    from ventorum.aero.vortex import chain_prefix

    return chain_prefix(gamma_panel, lattice.leg_next, axis=-1)


def leg_force_rules(lattice: VortexLattice) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the rule of the Kutta-Joukowski force on each chordwise leg.

    The legs are the segments ``a_te -> a`` (first ``n_panels`` rows) and
    ``b -> b_te`` (last ``n_panels`` rows) of every panel horseshoe. A
    lattice with leg nodes has the four segment sets of
    :func:`leg_segments` (``4 n_panels`` rows); both segments of a leg get
    the rule of the whole leg, found without the nodes. Each leg lies on a
    strip edge. The rule depends on the edge:

    * Shared edge (``LEG_SHARED``): the leg coincides with a leg of a strip
      of the same core group (the neighbour strip, the mirror strip at the
      root, or a strip of a joined surface), and the geometry definition has
      no kink there. Only the velocity tangent to the strip acts on the leg:
      the normal velocity at the leg (the leak of the discrete lattice
      between its control points) carries no force.
    * Kink edge (``LEG_KINK``): a shared edge where the geometry definition
      has a fold about the edge line: a change of dihedral between sections
      of one surface, the root of a symmetric surface with dihedral, or the
      angle between two joined surfaces (a fin on a tail tip, a winglet).
      The velocity is projected on the edge line, so the coincident legs
      carry no net force. With the strip normal of each leg, the normal
      velocity at the kink (which is tangential to the other strip) does not
      cancel between the coincident legs, and their force grows with the
      spanwise panels. For a fold below ``LEG_KINK_BLEND_RAD`` the leg keeps
      the tangential rule with its force scaled by
      ``1 - fold / LEG_KINK_BLEND_RAD``, so the loads are continuous in the
      dihedral angle.
    * Free edge (``LEG_FREE``): no other leg of the core group lies on the
      edge (a tip, or the root of a surface that is not mirrored or
      joined). The full velocity acts on the leg. This in-plane force is
      the discrete form of the side-edge force of the free edge (an
      approximation that is smaller than the edge-singularity estimate).

    At a joint of surfaces with different chords the legs of the surfaces do
    not match. All legs there get the rule of the largest fold at the joint.
    Only the part of a leg ahead of all other surfaces keeps the rule of the
    own surface, for example that of a free edge
    (:func:`_uneven_joint_rules`).

    A leg that matches no other leg on an interior strip edge of its surface
    (for example at the end of a control, where the chordwise panels of the
    two strips differ) keeps the tangential rule. A leg on an edge that the
    join rule joins to another surface, but that matches no leg there, keeps
    the tangential rule too, and the lattice gets a warning that the model
    does not resolve this junction.

    The force on a leg is ``scale * rho * Gamma * (V - (V . n) n) x l``, with
    ``n`` and ``scale`` from this function.

    Parameters
    ----------
    lattice : VortexLattice
        The lattice. Lengths in metres.

    Returns
    -------
    normal : numpy.ndarray
        Unit normal whose velocity component is removed, shape
        (n_legs, 3), with ``n_legs`` the rows of :func:`leg_segments`.
        Zero for a free edge.
    scale : numpy.ndarray
        Scale of the leg force, shape (n_legs,): 1.0, 0.0 on a kink
        edge, between them on a kink edge with a small fold.
    kind : numpy.ndarray
        ``LEG_FREE``, ``LEG_SHARED`` or ``LEG_KINK``, shape (n_legs,).

    Notes
    -----
    The derivation of the three rules from the force on a thin vortex sheet,
    the points where they are modelling choices, and their numerical checks
    are in "Leg forces: derivation" in docs/theory/forces_and_moments.md.
    In short: the force on an impermeable sheet is the pressure force
    ``rho * W_t x gamma``, which equals the Kutta-Joukowski form only when
    the normal velocity is zero. The lattice has a normal velocity at the
    legs between its control points, so the shared rule uses the pressure
    form. We found no published statement of the shared-edge rule or of
    the kink rule.

    Two legs of different strips of one core group share an edge when they
    lie on each other by the join measure of
    :func:`ventorum.geometry.lattice.core_groups`: the distance of each end
    point from the line of the other leg, and the offset of the end points
    along that line, are below the tolerance. Between two surfaces the
    tolerance is the join tolerance (``JOIN_TOL_STRIP_FRACTION`` times the
    narrowest strip next to the edge of each leg, kept between
    ``JOIN_TOL_CHORD_FRACTION`` and ``JOIN_TOL_CHORD_MAX_FRACTION`` times
    the strip chord). The strips of one surface share their nodes, so legs
    of one surface use the lower limit only.

    The fold of a set of shared legs comes from the geometry definition, not
    from the strip normals: each strip has the spanwise direction of its
    untwisted reference line without node displacements, in the plane normal
    to the untwisted chord (``SurfaceSlice.strip_span_def``). For two legs,
    with ``u`` the direction from the edge into each strip, the fold is
    ``pi`` minus the angle between the two ``u``. Twist, taper and sweep do
    not change these directions, so they never make a kink. The rules are a
    property of the mesh; they are cached on the lattice, and the gradients
    keep them fixed. The Kutta-Joukowski force on the vortex segments of a
    lattice is in J. Katz and A. Plotkin, "Low-Speed Aerodynamics", 2nd ed.,
    Cambridge University Press, 2001.
    """
    cached = lattice.geom_cache.get("leg_force_rules")
    if cached is not None:
        return cached
    edges = uneven_edges(lattice)
    if lattice.a_kink is not None:
        # A leg with a hinge node keeps the rule of the whole leg: the rule
        # comes from the legs without the nodes, and both segments of a leg
        # get it (rows of leg_segments: forward a, forward b, aft a, aft b).
        from dataclasses import replace

        normal, scale, kind = _leg_force_rules_geometric(
            replace(lattice, a_kink=None, b_kink=None, leg_next=None, geom_cache={}), edges)
        out = (np.vstack([normal, normal]), np.concatenate([scale, scale]), np.concatenate([kind, kind]))
    else:
        out = _leg_force_rules_geometric(lattice, edges)
    if edges is not None:
        out = _uneven_joint_rules(lattice, edges, *out)
    lattice.geom_cache["leg_force_rules"] = out
    return out


def _joint_fold_scales(lattice: VortexLattice, edges: UnevenEdges) -> np.ndarray:
    """Return the leg-force scale of equal chords [-] at the joint of each edge, from the largest fold between its strips."""
    into = _leg_edge_data(lattice)[2][edges.side * lattice.n_panels + edges.strip * lattice.n_chord]
    fold = np.zeros(len(edges.strip))
    for number in np.unique(edges.joint):
        at = np.flatnonzero(edges.joint == number)
        i, j = np.triu_indices(len(at), 1)
        other = edges.strip[at[i]] != edges.strip[at[j]]
        u, v = into[at[i[other]]], into[at[j[other]]]
        fold[at] = np.max(np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), -np.einsum("ij,ij->i", u, v)))
    return np.where(fold > LEG_KINK_ROUNDOFF_RAD, np.maximum(0.0, 1.0 - fold / LEG_KINK_BLEND_RAD), 1.0)


def uneven_rule_scales(lattice: VortexLattice, edges: UnevenEdges) -> tuple[np.ndarray, np.ndarray]:
    """Return the leg-force scales at the joints of different chords without those of the free parts [-].

    The first array holds the scale of the rule of the own surface for the
    legs ``a_te -> a`` and ``b -> b_te`` of every panel, shape
    (2 n_panels,). The second one holds the scale of the joint for equal
    chords for each entry of *edges*. The gradient reference multiplies them
    by the scales of :func:`ventorum.geometry.chord_joints.free_leg_scales`.
    """
    from dataclasses import replace

    plain = replace(lattice, a_kink=None, b_kink=None, leg_next=None, geom_cache={})
    return _leg_force_rules_geometric(plain, edges)[1], _joint_fold_scales(lattice, edges)


def _uneven_joint_rules(lattice: VortexLattice, edges: UnevenEdges, normal: np.ndarray, scale: np.ndarray,
                        kind: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the leg-force rules with those of the joints of different chords (:mod:`ventorum.geometry.chord_joints`).

    *normal*, *scale* and *kind* are the rules of each surface alone. The
    sheets at such a joint are one vortex line, as at a joint of equal
    chords, so the rule comes from the largest fold between the strips there.
    With a fold the legs have no force. At a flat joint the bound vortices of
    the other surface end between the force points. The legs there take the
    velocity of these vortices midway between two of them
    (:mod:`ventorum.aero.joint_legs`).
    """
    n_p, n_c = lattice.n_panels, lattice.n_chord
    own_normal, own_scale, own_kind = normal, scale, kind
    normal, scale, kind = normal.copy(), scale.copy(), kind.copy()
    first = edges.side * n_p + edges.strip * n_c
    sets = np.arange(0, normal.shape[0], 2 * n_p)
    rows = (first[:, None, None] + sets[:, None] + np.arange(n_c)).reshape(len(first), -1)
    joint_scale = _joint_fold_scales(lattice, edges)
    kind[rows] = np.where(joint_scale == 1.0, LEG_SHARED, LEG_KINK)[:, None]
    scale[rows] = joint_scale[:, None]
    normal[rows] = lattice.normal[edges.strip][:, None]
    for legs in free_joint_legs(lattice, edges):
        own, joint = free_leg_scales(legs, *free_leg_stations(np, lattice, edges, legs))
        kind[legs.rows], normal[legs.rows] = own_kind[legs.rows], own_normal[legs.rows]
        scale[legs.rows] = own_scale[legs.rows] * own
        scale[legs.joint_rows] = joint_scale[legs.edge] * joint
    return normal, scale, kind


def _leg_force_rules_geometric(lattice: VortexLattice,
                               edges: UnevenEdges | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the leg-force rules of :func:`leg_force_rules` from the leg segments of *lattice* (no cache).

    The legs on *edges* (joints of different chords) match only legs of their
    own surface. The other rules there come from :func:`_uneven_joint_rules`.
    """
    from scipy.spatial import cKDTree

    from ventorum.geometry.lattice import (
        JOIN_TOL_CHORD_FRACTION,
        JOIN_TOL_CHORD_MAX_FRACTION,
        JOIN_TOL_STRIP_FRACTION,
    )

    n_p = lattice.n_panels
    start, end = leg_segments(lattice)
    n_rep = start.shape[0] // (2 * n_p)
    strip = np.tile(lattice.panel_strip, 2 * n_rep)
    seg = end - start
    length = np.linalg.norm(seg, axis=1)
    strip_normal = lattice.normal[strip]
    group = _core_group_of(lattice)[strip]
    chord = np.asarray(lattice.chord, dtype=float)[strip]
    surf, edge, into, narrow = (np.tile(x, (n_rep,) + (1,) * (x.ndim - 1)) for x in _leg_edge_data(lattice))
    uneven = np.zeros((2, lattice.n_strips), dtype=bool)
    if edges is not None:
        uneven[edges.side, edges.strip] = True
    uneven = np.tile(np.repeat(uneven, lattice.n_chord, axis=1).ravel(), n_rep)
    tol_join = np.clip(JOIN_TOL_STRIP_FRACTION * narrow, JOIN_TOL_CHORD_FRACTION * chord,
                       JOIN_TOL_CHORD_MAX_FRACTION * chord)
    mid = 0.5 * (start + end)
    n_legs = start.shape[0]
    valid = length > 0.0
    idx = np.flatnonzero(valid)
    roots = np.arange(n_legs, dtype=np.int64)
    if idx.size > 1:
        tree = cKDTree(mid[idx])
        pq = tree.query_pairs(float(np.max(tol_join[idx])), output_type="ndarray")
        if pq.size:
            matched_i: list[np.ndarray] = []
            matched_j: list[np.ndarray] = []

            def perp(p: np.ndarray, o: np.ndarray, u: np.ndarray) -> np.ndarray:
                d = p - o
                along = np.einsum("ij,ij->i", d, u)
                return np.linalg.norm(d - along[:, None] * u, axis=1)

            # The join measure: end points near the other line, and along it
            # near the other end points. Each row block gives the same
            # per-pair result; the block bounds the transient pair arrays
            # (see LEG_RULE_PAIR_BLOCK).
            for b0 in range(0, pq.shape[0], LEG_RULE_PAIR_BLOCK):
                block = pq[b0:b0 + LEG_RULE_PAIR_BLOCK]
                i = idx[block[:, 0]]
                j = idx[block[:, 1]]
                keep = (strip[i] != strip[j]) & (group[i] == group[j]) & (
                    (surf[i] == surf[j]) | ~(uneven[i] | uneven[j]))
                i, j = i[keep], j[keep]
                if i.size == 0:
                    continue
                t = np.where(surf[i] == surf[j],
                             JOIN_TOL_CHORD_FRACTION * np.maximum(chord[i], chord[j]),
                             np.minimum(tol_join[i], tol_join[j]))
                ui = seg[i] / length[i][:, None]
                uj = seg[j] / length[j][:, None]
                gap = np.maximum.reduce([perp(start[j], start[i], ui), perp(end[j], start[i], ui),
                                         perp(start[i], start[j], uj), perp(end[i], start[j], uj)])
                s0 = np.einsum("ij,ij->i", start[j] - start[i], ui)
                s1 = np.einsum("ij,ij->i", end[j] - start[i], ui)
                li = length[i]
                match = (gap < t) & (((np.abs(s0) < t) & (np.abs(s1 - li) < t))
                                     | ((np.abs(s1) < t) & (np.abs(s0 - li) < t)))
                if np.any(match):
                    matched_i.append(i[match])
                    matched_j.append(j[match])
            if matched_i:
                from scipy.sparse import coo_matrix
                from scipy.sparse.csgraph import connected_components

                i_match = np.concatenate(matched_i)
                j_match = np.concatenate(matched_j)
                graph = coo_matrix((np.ones(i_match.size), (i_match, j_match)), shape=(n_legs, n_legs))
                _, label = connected_components(graph, directed=False)
                # The root of each group is its smallest leg index.
                first = np.full(int(label.max()) + 1, n_legs, dtype=np.int64)
                np.minimum.at(first, label, np.arange(n_legs, dtype=np.int64))
                roots = first[label]
    kind = np.full(n_legs, LEG_FREE, dtype=np.int64)
    scale = np.ones(n_legs)
    counts = np.bincount(roots, minlength=n_legs)
    shared = valid & (counts[roots] > 1)
    kind[shared] = LEG_SHARED
    # Collect pairs from the former per-group fold loop. Copies of one
    # strip are not a fold, even when they share the same aft segment.
    pair_left, pair_right = [], []
    shared_indices = np.flatnonzero(shared)
    ordered = shared_indices[np.argsort(roots[shared_indices], kind="stable")]
    group_sizes = counts[np.unique(roots[shared])]
    group_starts = np.cumsum(group_sizes) - group_sizes
    for size in np.unique(group_sizes):
        members = ordered[group_starts[group_sizes == size, None] + np.arange(size)]
        a, b = np.triu_indices(size, 1)
        left, right = members[:, a].ravel(), members[:, b].ravel()
        keep = strip[left] != strip[right]
        pair_left.append(left[keep])
        pair_right.append(right[keep])
    if pair_left:
        left, right = np.concatenate(pair_left), np.concatenate(pair_right)
        u, v = into[left], into[right]
        cross = np.cross(u, v)
        # Batched vector products retain the scalar dot-product order.
        sine = np.sqrt((cross[:, None, :] @ cross[:, :, None])[:, 0, 0])
        cosine = (u[:, None, :] @ v[:, :, None])[:, 0, 0]
        angle = np.arctan2(sine, -cosine)
        fold = np.zeros(n_legs)
        np.maximum.at(fold, roots[left], angle)
        folded = shared & (fold[roots] > LEG_KINK_ROUNDOFF_RAD)
        kind[folded] = LEG_KINK
        scale[folded] = np.maximum(0.0, 1.0 - fold[roots[folded]] / LEG_KINK_BLEND_RAD)
    # A leg that matches no other leg is free only on a boundary edge of its
    # surface that is not joined. On an interior edge (for example at the end
    # of a control, where the chordwise panels of the two strips differ) it
    # keeps the tangential rule. On a joined edge it keeps the tangential rule
    # too, and the lattice gets a warning.
    unmatched = []
    # Classify all free legs of each surface together instead of looking
    # up its edge arrays once for every leg.
    for si, sf in enumerate(lattice.surfaces):
        free = np.flatnonzero(valid & (kind == LEG_FREE) & (surf == si))
        e = edge[free]
        interior = (e > 0) & (e < np.asarray(sf.edge_le).shape[0] - 1)
        kind[free[interior]] = LEG_SHARED
        joined = getattr(sf, "edge_joined", None)
        if joined is not None:
            on_join = ~interior & joined[e] & ~uneven[free]
            if np.any(on_join):
                kind[free[on_join]] = LEG_SHARED
                unmatched.append(sf.name)
    if unmatched:
        names = ", ".join(f"'{n}'" for n in sorted(set(unmatched)))
        msg = (f"Joined edges of the surfaces {names} have chordwise legs that do not lie on the legs of the "
               "other surface (for example because the chordwise panels of the two surfaces differ). The model "
               "does not resolve this junction: these legs keep the tangential leg rule.")
        if msg not in lattice.join_warnings:
            lattice.join_warnings.append(msg)
    normal = np.where((kind == LEG_FREE)[:, None], 0.0, strip_normal)
    return normal, scale, kind


def stretched_wake_direction(condition: FlightCondition, wake_dir: np.ndarray | None) -> np.ndarray:
    """Return the unit wake direction in the stretched free-stream axes of the Goethert rule.

    The compressibility correction (Prandtl-Glauert rule, H. Glauert, Proc.
    R. Soc. Lond. A 118, 1928; Goethert rule, B. H. Goethert, NACA TM 1105,
    1946) solves the incompressible problem on the geometry stretched along
    the free stream: a point with free-stream axes components
    ``(x_fs, y_fs, z_fs)`` goes to ``(x_fs / beta, y_fs, z_fs)``, with
    ``beta = sqrt(1 - M^2)``. The wake legs are straight lines of the
    geometry, so the same map applies to their direction: the wake
    direction ``w`` in geometry axes gives ``(w . d / beta, w . s, w . l)``
    (``d``, ``s``, ``l``: the free-stream, side and lift directions),
    normalised to unit length. A wake along the free stream
    (``wake_alignment="freestream"``) gives exactly ``(1, 0, 0)``; a wake
    along the body x-axis (``wake_alignment="body"``) gives the image of
    the body x-axis in the stretched axes.

    Parameters
    ----------
    condition : FlightCondition
        The flight condition with ``mach > 0`` [-]; ``alpha`` and ``beta`` [rad].
    wake_dir : numpy.ndarray or None
        Unit direction of the wake legs in geometry axes, shape (3,). None
        means the free stream.

    Returns
    -------
    numpy.ndarray
        Unit wake direction in the stretched free-stream axes, shape (3,).
    """
    d = freestream_direction(condition.alpha, condition.beta)
    if wake_dir is None or np.allclose(np.asarray(wake_dir, dtype=float), d, rtol=0.0, atol=1e-12):
        return np.array([1.0, 0.0, 0.0])
    M = float(condition.mach)
    pg = math.sqrt(1.0 - M * M)
    R = np.vstack([d, side_direction(condition.alpha, condition.beta), lift_direction(condition.alpha)])
    w = R @ np.asarray(wake_dir, dtype=float)
    w[0] /= pg
    return w / np.linalg.norm(w)


def prandtl_glauert_beta(conditions: list[FlightCondition]) -> np.ndarray:
    """Return the Prandtl-Glauert factor of each condition.

    Parameters
    ----------
    conditions : list of FlightCondition
        The flight conditions; ``mach`` [-] can be None.

    Returns
    -------
    numpy.ndarray
        ``beta = sqrt(1 - M^2)`` [-] of each condition, exactly 1.0 when
        ``mach`` is None or 0 (H. Glauert, Proc. R. Soc. Lond. A 118, 1928).
    """
    out = np.ones(len(conditions))
    for k, c in enumerate(conditions):
        m = getattr(c, "mach", None)
        if m is not None and float(m) > 0.0:
            out[k] = math.sqrt(1.0 - float(m) * float(m))
    return out


def compute_loads(
    lattice: VortexLattice,
    gamma_panel: np.ndarray,
    condition: FlightCondition,
    S_ref: float,
    b_ref: float,
    c_ref: float,
    ground: GroundPlane | None = None,
    ref_point: np.ndarray | None = None,
    alpha_eff_strip: np.ndarray | None = None,
    wake_dir: np.ndarray | None = None,
    leg_forces: bool | None = None,
    v_control: np.ndarray | None = None,
    section_speed: np.ndarray | None = None,
) -> LoadsResult:
    """Integrate forces and moments of a solved lattice.

    Parameters
    ----------
    S_ref : float
        Reference area [m^2].
    b_ref : float
        Reference span [m] (rolling and yawing moments).
    c_ref : float
        Reference chord [m] (pitching moment).
    ground : GroundPlane or None, optional
        Ground plane for the vortices, body wash and body loads.
        Use None for free air.
    ref_point : (3,) or None
        Moment reference point [m], also the centre of the body rates.
        Default: the origin.
    gamma_panel : (n_panels,)
        Circulation of every panel horseshoe [m^2/s].
    alpha_eff_strip : (n_strips,) or None
        Effective section angle of attack from the solver. If *None*, it is
        found from the strip lift: ``alpha_L0 + Cl / a0``, with the
        compressible slope ``a0 / beta`` (``beta = sqrt(1 - M^2)``) when the
        condition has ``mach > 0``. On a lifting-line lattice the lift
        coefficient of this formula uses the onset speed in the section
        plane (see the module notes).
    leg_forces : bool or None
        Apply the Kutta-Joukowski force also to the trailing legs that lie on
        the surface (from the bound vortex to the trailing edge). These legs
        are bound vorticity of the lifting surface; their force is not zero
        in sideslip, on non-planar surfaces and near the ground. The leg force
        uses only the velocity tangent to the strip surface: the surface is
        impermeable, so the normal velocity at the leg points (the leak of
        the discrete lattice) carries no force. Default:
        True for the vortex-lattice method, False for the lifting line (whose
        model has no chordwise extent; forces on the bound vortex only, as in
        Phillips and Snyder).
    v_control : (n_panels, 3) or None
        Induced velocity at the control points [m/s] from the solver. On a
        lifting-line lattice without leg forces the force points are the
        control points, so this replaces the kernel evaluation of the loads.
    section_speed : (n_panels,) or None
        Speed ``|W|`` [m/s] at the section points of a lifting line from the
        solver. The profile drag then needs no kernel evaluation of its own
        (:func:`ventorum.aero.drag_speed.drag_speed` otherwise).

    Notes
    -----
    This is :func:`compute_loads_batch` with one case.
    """
    from ventorum.utils.validation import _check_array

    _check_array("gamma_panel [m^2/s]", gamma_panel, (lattice.n_panels,), finite=False)
    return compute_loads_batch(
        lattice, np.asarray(gamma_panel, dtype=float)[None, :], [condition], S_ref, b_ref, c_ref,
        grounds=[ground], ref_point=ref_point,
        alpha_eff_strips=None if alpha_eff_strip is None else np.asarray(alpha_eff_strip, dtype=float)[None, :],
        wake_dirs=None if wake_dir is None else np.asarray(wake_dir, dtype=float)[None, :],
        leg_forces=leg_forces,
        v_controls=None if v_control is None else np.asarray(v_control, dtype=float)[None, :, :],
        section_speeds=[section_speed],
    )[0]


def compute_loads_batch(
    lattice: VortexLattice,
    gamma_panels: np.ndarray,
    conditions: list[FlightCondition],
    S_ref: float,
    b_ref: float,
    c_ref: float,
    grounds: list[GroundPlane | None] | None = None,
    ref_point: np.ndarray | None = None,
    alpha_eff_strips: np.ndarray | None = None,
    wake_dirs: np.ndarray | None = None,
    leg_forces: bool | None = None,
    v_controls: np.ndarray | None = None,
    section_speeds: list | None = None,
) -> list[LoadsResult]:
    """Integrate forces and moments of K solved cases on the same lattice.

    The cases (for example the angles of a sweep) are computed together:
    each array operation acts on all cases at once. Each case gets the same
    result, to the last bit, as :func:`compute_loads` with its own inputs
    (the operations on one case are the same, in the same order).

    With one chordwise panel, apply the pressure factor of H. Glauert
    (1928) to the thin-airfoil pitch damping. With more rows, the
    stretched lattice of B. H. Goethert (1946) gives this load directly.

    Parameters
    ----------
    lattice : VortexLattice
        The lattice of all cases.
    gamma_panels : (K, n_panels)
        Circulation of every panel horseshoe [m^2/s], one row per case.
    conditions : list of FlightCondition
        Flight condition of each case (K items).
    S_ref, b_ref, c_ref : float
        Reference area [m^2], span [m] and chord [m].
    grounds : list of GroundPlane or None, optional
        Ground plane of each case (None items for free air). None means
        free air for all cases.
    ref_point : numpy.ndarray or None, optional
        Moment reference point [m], shape (3,), also the centre of the body
        rates. None is the origin.
    alpha_eff_strips : (K, n_strips) or None
        Effective section angle of attack [rad] from the solver, or None
        (see :func:`compute_loads`).
    wake_dirs : (K, 3) or None
        Unit wake direction of each case. None is the free-stream direction.
    leg_forces : bool or None
        See :func:`compute_loads`.
    v_controls : (K, n_panels, 3) or None
        Induced velocity at the control points [m/s] from the solver (see
        ``v_control`` in :func:`compute_loads`).
    section_speeds : list or None, optional
        ``section_speed`` of :func:`compute_loads` of each case (K items, None
        for a case without it).

    Returns
    -------
    list of LoadsResult
        One result per case.
    """
    from ventorum.utils.validation import (
        _check_array, _check_reference_values, check_flight_condition_values, condition_is_checked,
    )

    for condition in conditions:
        if not condition_is_checked(condition):
            check_flight_condition_values(condition)
    _check_reference_values(S_ref, b_ref, c_ref)
    _check_array("gamma_panels [m^2/s]", gamma_panels, (len(conditions), lattice.n_panels), finite=False)
    if ref_point is not None:
        _check_array("ref_point [m]", ref_point, (3,))
    K = len(conditions)
    G = np.asarray(gamma_panels, dtype=float).reshape(K, -1)
    grounds = [None] * K if grounds is None else list(grounds)
    V = np.array([float(c.V_inf) for c in conditions])
    rho = np.array([float(c.rho) for c in conditions])
    q_inf = 0.5 * rho * V * V
    D = np.array([freestream_direction(c.alpha, c.beta) for c in conditions]).reshape(K, 3)
    WD = D if wake_dirs is None else np.asarray(wake_dirs, dtype=float).reshape(K, 3)
    rp = np.zeros(3) if ref_point is None else np.asarray(ref_point, dtype=float)
    n_s, n_c = lattice.n_strips, lattice.n_chord
    strip_gamma = G.reshape(K, n_s, n_c).sum(axis=2)

    # --- near-field Kutta-Joukowski forces ------------------------------------
    mid = lattice.force_points
    n_p = lattice.n_panels
    if leg_forces is None:
        leg_forces = lattice.collocation == "vlm"
    use_leg = bool(leg_forces)
    geom_key = ("loads_geom", use_leg)
    cached_geom = lattice.geom_cache.get(geom_key)
    if cached_geom is None:
        points = [mid]
        swap = [0]
        if use_leg:
            leg_start, leg_end = leg_segments(lattice)
            leg_mid = 0.5 * (leg_start + leg_end)
            # One point set per segment set; the a-leg of a left panel
            # mirrors the b-leg of its mirror panel.
            points += list(leg_mid.reshape(-1, n_p, 3))
            swap += [2, 1] if len(points) == 3 else [2, 1, 4, 3]
            leg_vec = leg_end - leg_start
            leg_normal, leg_scale, _ = leg_force_rules(lattice)
        else:
            leg_mid = leg_vec = leg_normal = leg_scale = None
        l_vec = lattice.b - lattice.a
        cached_geom = (points, swap, l_vec, leg_mid, leg_vec, leg_normal, leg_scale)
        lattice.geom_cache[geom_key] = cached_geom
    points, swap, l_vec, leg_mid, leg_vec, leg_normal, leg_scale = cached_geom

    reuse = v_controls is not None and not use_leg and lattice.collocation == "llt"
    if reuse:
        v_all = [np.asarray(v_controls, dtype=float).reshape(K, n_p, 3)]
    else:
        v_all = [np.empty((K, n_p, 3)) for _ in points]
        _near_field_velocity_batch(lattice, G, conditions, grounds, WD, points, swap, use_leg, v_all)
    v_ind = v_all[0]
    Vd = V[:, None, None] * D[:, None, :]
    rated = [k for k in range(K) if has_rates(conditions[k])]
    model = lattice.geom_cache.get("body_model")
    models = None
    if model is not None:
        # The same condition can have different planes in one batch. Use
        # each plane for both the surface onset and the direct body loads.
        model = model.for_lattice(lattice)
        models = [model.for_ground(g) for g in grounds]
    wash = models if model is not None and model.tail.any() else None
    local = range(K) if wash is not None else rated
    U_mid = Vd if not local else _onset_at(conditions, rated, Vd, mid, rp, wash, lattice.panel_strip)
    F_panel = rho[:, None, None] * G[:, :, None] * _cross(U_mid + v_ind, l_vec)
    M_geo = np.sum(_cross(mid - rp, F_panel), axis=1)
    if use_leg:
        v_leg = np.concatenate(v_all[1:], axis=1)
        g_leg = np.concatenate([leg_strength(lattice, G)] * (len(v_all) - 1), axis=1)
        # The rule of each edge (leg_force_rules). Shared edge: only the
        # velocity tangent to the strip acts. The normal velocity at the leg
        # points is the leak of the discrete lattice between its control
        # points; its in-plane force would make, for example, an aileron side
        # force about 60 % too large against the far field. Kink edge: the
        # velocity along the edge line, so no force. Free edge: the full
        # velocity (the side-edge force). The onset velocity includes the
        # body rates when a case has them.
        U_leg = Vd if not local else _onset_at(conditions, rated, Vd, leg_mid, rp, wash, lattice.panel_strip)
        V_leg = U_leg + v_leg
        V_leg = V_leg - np.sum(V_leg * leg_normal, axis=-1)[:, :, None] * leg_normal
        F_leg = (rho[:, None, None] * (g_leg * leg_scale)[:, :, None]) * _cross(V_leg, leg_vec)
        M_geo += np.sum(_cross(leg_mid - rp, F_leg), axis=1)
        for r in range(0, F_leg.shape[1], n_p):
            F_panel = F_panel + F_leg[:, r:r + n_p]
    # For the trust score (see near_field_shares): per strip, the force of the
    # circulation at the onset velocity, and the induced-velocity force of the
    # legs on the mixed strip edges [N].
    F_circulation = F_mixed = None
    if use_leg:
        te_span = (lattice.wake_right - lattice.wake_left)[lattice.panel_strip]
        F_circulation = (rho[:, None, None] * G[:, :, None] * _cross(U_mid, te_span)).reshape(K, n_s, n_c, 3).sum(axis=2)
    rows = mixed_edge_leg_rows(lattice) if use_leg else np.empty(0, dtype=int)
    if rows.size:
        normal = leg_normal[rows]
        v_edge = v_leg[:, rows]
        v_edge = v_edge - np.sum(v_edge * normal, axis=-1)[:, :, None] * normal
        F_rows = rho[:, None, None] * (g_leg[:, rows] * leg_scale[rows])[:, :, None] * _cross(v_edge, leg_vec[rows])
        F_mixed = np.zeros((K, n_s, 3))
        np.add.at(F_mixed, (slice(None), (rows % n_p) // n_c), F_rows)
    F_strip = F_panel.reshape(K, n_s, n_c, 3).sum(axis=2)
    F_near = F_panel.sum(axis=1)

    # --- section quantities ---------------------------------------------------
    chord = lattice.chord
    width = lattice.width
    # Section lift coefficient on the free-stream dynamic pressure. With body
    # rates the reported Cl and alpha_eff use the local onset at the quarter
    # chord instead (below).
    Cl_ff = 2.0 * strip_gamma / (V[:, None] * chord)
    Cl = Cl_ff
    U_qc = Vd
    alpha_geom = np.empty((K, n_s))
    # A strip of a lifting line has its angles in the plane of its section
    # relation. This chord axis differs from the chord direction only on a
    # swept strip, in a flow along the span.
    line = lattice.collocation == "llt"
    chord_axis, span = _section_axes(lattice) if line else (lattice.chord_dir, None)
    for k in range(K):
        alpha_geom[k] = np.arctan2(lattice.normal @ D[k], chord_axis @ D[k])
    if local:
        # Local onset of each strip: at the three-quarter chord for the
        # geometric angle, at the quarter chord for the profile drag and the
        # section moment (direction and dynamic pressure). The points are at
        # the strip mid-point, for every lattice. The lifting-line solve
        # (ventorum.solvers.core.llt_onset) uses the span fraction of the
        # control point instead, where its boundary condition applies. The
        # geometric angle here gives only the output alpha_i.
        p34 = lattice.qc_mid + 0.5 * chord[:, None] * lattice.chord_dir
        U34 = _onset_at(conditions, rated, Vd, p34, rp, wash)
        U_qc = _onset_at(conditions, rated, Vd, lattice.qc_mid, rp, wash)
        for k in local:
            alpha_geom[k] = np.arctan2(np.sum(lattice.normal * U34[k], axis=1),
                                       np.sum(chord_axis * U34[k], axis=1))
        # Section lift coefficient on the local dynamic pressure: 2 Gamma /
        # (|U_qc| c), with U_qc the onset (free stream and body rates, no
        # induced velocity) at the quarter-chord mid-point of the strip, the
        # point of the profile drag and the section moment. The effective
        # angle below uses the same onset.
        Cl = Cl_ff.copy()
        speed_qc = np.linalg.norm(U_qc, axis=-1)
        for k in local:
            Cl[k] = 2.0 * strip_gamma[k] / (speed_qc[k] * chord)
    # Prandtl-Glauert factor beta = sqrt(1 - M^2) of each case (1 without a
    # Mach number, so the incompressible results do not change).
    pg_beta = prandtl_glauert_beta(conditions)
    if alpha_eff_strips is None:
        slope = lattice.a0
        if line:
            # The linear line solves 2 Gamma / (a0 c) = |U_s| (alpha - alpha_L0)
            # with the onset U_s in the section plane. Cl is on |U_qc|.
            slope = slope * section_speed_ratio(U_qc, lattice.chord_dir, lattice.dl, np, span)
        slope = np.maximum(slope, 1e-9)
        if np.any(pg_beta != 1.0):
            # Compressible section slope a0 / beta (Glauert 1928).
            slope = slope / pg_beta[:, None]
        alpha_eff = lattice.alpha_L0 + Cl / slope
    else:
        alpha_eff = np.asarray(alpha_eff_strips, dtype=float).reshape(K, n_s)
    alpha_i = alpha_geom - alpha_eff

    lin_afs, lin_strips, lin_index, other_groups = _airfoil_split(lattice)
    Cd_p = np.zeros((K, n_s))
    Cm_s = np.zeros((K, n_s))
    # Section moment of each polar at its zero-lift angle [-]: the part of the
    # couple that takes the sweep factor (ventorum.aero.section_couple).
    Cm0_s = np.zeros((K, n_s))
    couple = couple_geometry(lattice)
    flap_cm = couple.flap_cm
    if lin_afs:
        # Linear airfoils: constant coefficients, written for all their strips at once.
        # The values are read from the airfoil objects on every call.
        Cd_p[:, lin_strips] = np.array([af.Cd0 for af in lin_afs], dtype=float)[lin_index]
        Cm_s[:, lin_strips] = np.array([af.Cm0 for af in lin_afs], dtype=float)[lin_index]
        if np.any(pg_beta != 1.0):
            # Prandtl-Glauert: the zero-lift section moment scales by 1 / beta,
            # as the camber lift of the stretched lattice does.
            Cm_s[:, lin_strips] = Cm_s[:, lin_strips] / pg_beta[:, None]
            flap_cm = np.tile(flap_cm, (K, 1))
            flap_cm[:, lin_strips] = flap_cm[:, lin_strips] / pg_beta[:, None]
        Cm0_s[:, lin_strips] = Cm_s[:, lin_strips]
    for af, idx in other_groups:
        a_idx = alpha_eff[:, idx].ravel()
        Cd_p[:, idx] = section_cd(af, a_idx).reshape(K, idx.size)
        # One read of the table for the strip angles and for the zero-lift angle of the polar. A
        # custom section law without a zero-lift angle is read at that of the lattice strips.
        zero = getattr(af, "alpha_L0", None)
        cm = section_cm(af, np.append(a_idx, lattice.alpha_L0[idx] if zero is None else zero))
        Cm_s[:, idx] = cm[:a_idx.size].reshape(K, idx.size)
        Cm0_s[:, idx] = cm[a_idx.size:]
    if lattice.geometric_camber is not None:
        # Katz and Plotkin (2001): loads on the mean surface already give
        # the camber moment. A section moment here would count it twice.
        Cm_s[:, lattice.geometric_camber] = 0.0
        Cm0_s[:, lattice.geometric_camber] = 0.0
    # Couple of the polar of the strip: the sweep factor of its zero-lift part,
    # then the dynamic pressure of the onset in the section plane in place of
    # that of Cl. A strip without sweep or flow along its span keeps the bits of
    # the polar moment.
    couple_onset = U_qc if local else Vd
    Cm_s = section_plane_couple(lattice, couple_onset, Cm_s, Cm0_s, flap_cm, span)
    # With flow along the span, the couple turns normal to the onset: its part
    # about the span axis e (along) and a part along the chord a (chordwise).
    along, chordwise = couple_axis_parts(lattice.chord_dir, lattice.dl, couple_onset, np, span)
    Cm_damp = None
    if rated and lattice.n_chord == 1:
        # One chordwise panel has no chordwise load. Thin-airfoil theory: a
        # normal velocity that grows along the chord at the rate k [1/s]
        # gives Cm_c/4 = -(pi / 8) k c / (beta |U34|). The onset at the
        # three-quarter chord already accounts for the lift. This pitch damping
        # takes no sweep factor: on a swept wing it does not follow one.
        Cm_damp = np.zeros((K, n_s))
        for k in rated:
            omega = rotation_vector(conditions[k])
            slope = -np.sum(lattice.normal * _cross(omega[None, :], lattice.chord_dir), axis=1)
            Cm_damp[k] = -(np.pi / 8.0) * slope * chord / (pg_beta[k] * np.linalg.norm(U34[k], axis=1))
    has_profile = np.any(Cd_p != 0.0, axis=1)

    # Profile drag along the free stream (the local onset with body
    # rates), applied at the strip quarter chord. Its magnitude uses the
    # local speed |W| of the section (ventorum.aero.drag_speed).
    if local:
        speed = speed_qc
        D_loc = U_qc / speed[:, :, None]
        q_loc = 0.5 * rho[:, None] * speed * speed
    else:
        D_loc = D[:, None, :]
        q_loc = q_inf[:, None]
    # A lifting line gives |W| at its section points; the other cases need an evaluation.
    given = np.zeros(K, dtype=bool)
    speeds = np.zeros((K, lattice.n_strips))
    if section_speeds is not None and lattice.collocation == "llt":
        for k, value in enumerate(section_speeds):
            if value is not None and has_profile[k]:
                speeds[k, lattice.panel_strip] = value
                given[k] = True
    speed_w = drag_speed(lattice, strip_gamma, conditions, grounds, WD, rp, Vd[:, 0, :], models=wash,
                         cases=has_profile & ~given)
    speed_w[given] = speeds[given]
    D_p = 0.5 * rho[:, None] * speed_w * speed_w * chord * width * Cd_p
    F_prof = D_p[:, :, None] * D_loc
    M_geo += np.sum(_cross(lattice.qc_mid - rp, F_prof), axis=1)

    # Section couple, normal to the onset in the strip plane (nose up about e is positive). Cm_section
    # holds the part about the span axis e.
    couple_axis = couple.axis * along[..., None] + lattice.chord_dir * chordwise[..., None]
    M_geo += np.sum((q_loc * chord ** 2 * width * Cm_s)[:, :, None] * couple_axis, axis=1)
    Cm_s = Cm_s * along
    if Cm_damp is not None:
        # The pitch damping acts about the axis n_lift x d (nose towards the lift side).
        n_lift = _cross(D_loc, lattice.dl)
        n_lift /= np.maximum(np.linalg.norm(n_lift, axis=-1, keepdims=True), 1e-300)
        axis = _cross(n_lift, D_loc)
        axis /= np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), 1e-300)
        M_geo += np.sum((q_loc * chord ** 2 * width * Cm_damp)[:, :, None] * axis, axis=1)
        Cm_s = Cm_s + Cm_damp

    # --- Trefftz plane ----------------------------------------------------------
    D_i, w_n, seg_len = trefftz_induced_drag_batch(lattice, strip_gamma, WD, rho, grounds)
    Cd_i = -strip_gamma * w_n * seg_len / (V[:, None] * V[:, None] * chord * width)
    CY_ff, Cn_tr = trefftz_lateral_batch(lattice, strip_gamma, w_n, WD, conditions, grounds, S_ref, b_ref, rp)

    # --- totals and spanwise output per case ------------------------------------
    F_prof_sum = F_prof.sum(axis=1)
    L_dir = np.array([lift_direction(c.alpha) for c in conditions]).reshape(K, 3)
    S_dir = _cross(L_dir, D)   # side_direction of each case, row by row
    AR = b_ref ** 2 / S_ref
    out: list[LoadsResult] = []
    for k in range(K):
        qS = float(q_inf[k]) * S_ref
        F_total = F_near[k] + F_prof_sum[k]
        CL = float(F_total @ L_dir[k]) / qS
        CY = float(F_total @ S_dir[k]) / qS
        CDi = float(D_i[k]) / qS
        CDi_near = float(F_near[k] @ D[k]) / qS
        hp = bool(has_profile[k])
        CDp = float(D_p[k].sum()) / qS if hp else None
        CD_total = CDi + (CDp if CDp is not None else 0.0)
        M = M_geo[k]
        e = CL ** 2 / (np.pi * AR * CDi) if CDi > 1e-12 else float("nan")
        sg = strip_gamma[k]
        rVk = float(rho[k]) * float(V[k])
        # Local lift rho |U_qc| Gamma [N/m]: the onset of the strip Cl.
        lift_factor = rVk if k not in local else float(rho[k]) * speed_qc[k]
        out.append(loads_result(
            lattice, CL=CL, CDi=CDi, CDp=CDp, CD_total=CD_total if hp else None, e=e, AR=AR,
            Cl=-float(M[0]) / (qS * b_ref), Cm=float(M[1]) / (qS * c_ref), Cn=-float(M[2]) / (qS * b_ref),
            CY=CY, CDi_nearfield=CDi_near, strip_gamma=sg, Cl_strip=Cl[k], Cl_freestream=Cl_ff[k], Cd_i=Cd_i[k],
            Cd_profile=Cd_p[k] if hp else None, alpha_eff=alpha_eff[k], alpha_i=alpha_i[k],
            local_lift_factor=lift_factor, Cm_section=Cm_s[k], strip_force=F_strip[k], trefftz_normalwash=w_n[k],
            force_total=F_total, moment_total=M,
            CY_farfield=float(CY_ff[k]), Cn_trefftz=float(Cn_tr[k]),
        ))
        if F_circulation is not None:
            out[-1].extras["circulation_force"] = F_circulation[k]
        if F_mixed is not None:
            out[-1].extras["mixed_edge_force"] = F_mixed[k]
        if models is not None:
            models[k].add_loads(out[-1], conditions[k], S_ref, b_ref, c_ref, rp, G[k])
    return out


def _onset_at(
    conditions: list[FlightCondition],
    rated: list[int],
    Vd: np.ndarray,
    points: np.ndarray,
    rp: np.ndarray,
    models=None,
    strips: np.ndarray | None = None,
) -> np.ndarray:
    """Return the onset velocity [m/s] of K cases at *points* (m, 3), shape (K, m, 3).

    *Vd* (K, 1, 3) is the free-stream velocity of each case; the cases in
    *rated* (indices of the cases with body rates) add the rotation about *rp*.
    With body models, add the tail wash of each case at the strip or panel points.
    """
    U = np.broadcast_to(Vd, (Vd.shape[0], points.shape[0], 3)).copy()
    for k in rated:
        U[k] += rotation_velocity(conditions[k], points, rp)
    if models is not None:
        # Each set of leg points has the same panel order as the bound vortices.
        indices = slice(None) if strips is None else np.tile(strips, len(points) // len(strips))
        for k, condition in enumerate(conditions):
            U[k] += models[k].wash(points, indices, condition, rp)
    return U


def strip_onset_speed(
    lattice: VortexLattice,
    condition: FlightCondition,
    ref_point: np.ndarray | None = None,
) -> np.ndarray:
    """Return the onset speed ``|U_qc|`` [m/s] of each strip, shape (n_strips,).

    ``U_qc = V_inf d - Omega x (x_qc - x_ref)`` is the onset (free stream and
    body rates, no induced velocity) at the quarter-chord mid-point of the
    strip, the point of the strip ``Cl`` of :func:`compute_loads_batch`.
    The GPU pipelines use it for the strip local lift with body rates.

    Parameters
    ----------
    lattice : VortexLattice
        The lattice of the case.
    condition : FlightCondition
        Flight condition with the body rates.
    ref_point : numpy.ndarray or None
        Centre of the rotation [m] (the moment reference point); None is the origin.

    Returns
    -------
    numpy.ndarray
        The onset speed of each strip [m/s].
    """
    return np.linalg.norm(_strip_onset(lattice, condition, ref_point), axis=-1)


def _strip_onset(
    lattice: VortexLattice,
    condition: FlightCondition,
    ref_point: np.ndarray | None = None,
) -> np.ndarray:
    """Return the onset velocity ``U_qc`` [m/s] of each strip, shape (n_strips, 3).

    It is the velocity of :func:`strip_onset_speed`, with the body wash of the
    tail strips of a case with bodies.
    """
    rp = np.zeros(3) if ref_point is None else np.asarray(ref_point, dtype=float)
    Vd = (float(condition.V_inf) * freestream_direction(condition.alpha, condition.beta)).reshape(1, 1, 3)
    model = lattice.geom_cache.get("body_model")
    models = [model] if model is not None else None
    return _onset_at([condition], [0] if has_rates(condition) else [], Vd, lattice.qc_mid, rp, models)[0]


def max_onset_speed(
    lattice: VortexLattice,
    condition: FlightCondition,
    ref_point: np.ndarray | None = None,
) -> float:
    """Return the largest onset speed [m/s] on the lifting surfaces of *lattice*.

    The onset is the free stream plus the body-rate velocity about
    *ref_point* [m], without the induced velocity. It is evaluated at the
    leading- and trailing-edge nodes and the mean-surface points of
    :meth:`VortexLattice.all_points` and at the strip quarter chords, on
    both halves. The speed is the norm of a linear function of the
    position, so its largest value on a surface is at an extreme point:
    a pitch rate about the quarter-chord line, for example, gives its
    largest speed at the leading or trailing edge.

    Parameters
    ----------
    lattice : VortexLattice
        The lattice of the case.
    condition : FlightCondition
        Flight condition with the body rates.
    ref_point : numpy.ndarray or None
        Centre of the rotation [m] (the moment reference point); None is the origin.

    Returns
    -------
    float
        The largest onset speed [m/s].
    """
    rp = np.zeros(3) if ref_point is None else np.asarray(ref_point, dtype=float)
    points = np.vstack([lattice.all_points(), lattice.qc_mid])
    Vd = (float(condition.V_inf) * freestream_direction(condition.alpha, condition.beta)).reshape(1, 1, 3)
    U = _onset_at([condition], [0] if has_rates(condition) else [], Vd, points, rp)
    return float(np.max(np.linalg.norm(U[0], axis=-1)))


def loads_result(
    lattice: VortexLattice,
    *,
    CL: float,
    CDi: float,
    CDp: float | None,
    CD_total: float | None,
    e: float,
    AR: float,
    Cl: float,
    Cm: float,
    Cn: float,
    CY: float,
    CDi_nearfield: float,
    strip_gamma: np.ndarray,
    Cl_strip: np.ndarray,
    Cl_freestream: np.ndarray,
    Cd_i: np.ndarray,
    Cd_profile: np.ndarray | None,
    alpha_eff: np.ndarray,
    alpha_i: np.ndarray,
    local_lift_factor: float | np.ndarray,
    Cm_section: np.ndarray,
    strip_force: np.ndarray,
    trefftz_normalwash: np.ndarray,
    force_total: np.ndarray,
    moment_total: np.ndarray,
    CY_farfield: float | None = None,
    Cn_trefftz: float | None = None,
) -> LoadsResult:
    """Return the :class:`LoadsResult` of one case from its integrated values and its strip arrays.

    The CPU loads (:func:`compute_loads_batch`) and the GPU pipelines
    (:mod:`ventorum.gpu`) make their result objects here. The strip arrays
    (shape (n_strips,)) are split per surface; ``local_lift_factor`` is
    ``rho * V_inf`` [kg/(m^2 s)] without body rates, so the local lift is
    ``rho V_inf Gamma`` [N/m]. With body rates it is the array (n_strips,)
    ``rho |U_qc|`` (:func:`strip_onset_speed`), so the local lift is
    ``rho |U_qc| Gamma``, on the same onset as ``Cl_strip``.
    ``Cl_strip`` is the section lift coefficient on the local dynamic
    pressure (``2 Gamma / (|U_qc| c)``, see :class:`SpanwiseResult`) and
    ``Cl_freestream`` the one on the free-stream dynamic pressure
    (``2 Gamma / (V_inf c)``) [-].
    ``CY_farfield`` and ``Cn_trefftz`` are the far-field lateral diagnostics
    of :func:`trefftz_lateral_batch` (None if not computed).
    """
    totals = IntegratedResult(
        CL=CL,
        CDi=CDi,
        CDp=CDp,
        CD_total=CD_total,
        e=e,
        AR=AR,
        Cl=Cl,
        Cm=Cm,
        Cn=Cn,
        CY=CY,
        CDi_nearfield=CDi_nearfield,
        CY_farfield=CY_farfield,
        Cn_trefftz=Cn_trefftz,
    )
    chord = lattice.chord
    # A float (no body rates) or an array of the strips.
    scalar_lift = isinstance(local_lift_factor, float) or np.ndim(local_lift_factor) == 0
    spanwise: list[SpanwiseResult] = []
    for surf in lattice.surfaces:
        sl = surf.strips
        spanwise.append(SpanwiseResult(
            y=lattice.qc_mid[sl, 1].copy(),
            gamma=strip_gamma[sl].copy(),
            Cl=Cl_strip[sl].copy(),
            Cd_i=Cd_i[sl].copy(),
            Cd_profile=Cd_profile[sl].copy() if Cd_profile is not None else None,
            alpha_eff=alpha_eff[sl].copy(),
            alpha_i=alpha_i[sl].copy(),
            local_lift=(local_lift_factor * strip_gamma[sl] if scalar_lift
                        else np.asarray(local_lift_factor, dtype=float)[sl] * strip_gamma[sl]),
            surface_name=surf.name,
            chord=chord[sl].copy(),
            Cm_section=Cm_section[sl].copy(),
            Cl_freestream=Cl_freestream[sl].copy(),
        ))
    return LoadsResult(
        totals=totals,
        spanwise=spanwise,
        strip_gamma=strip_gamma,
        strip_force=strip_force,
        alpha_eff=alpha_eff,
        extras={
            "trefftz_normalwash": trefftz_normalwash,
            "force_total_body": force_total,
            "moment_total_geometry_axes": moment_total,
        },
    )


def _load_points(lattice: VortexLattice, eval_panels: np.ndarray, points: list[np.ndarray]) -> tuple:
    """Return the evaluation points of the loads, their targets, and the repeats among the points.

    Returns ``(P, tgt, repeat)``. *P* stacks the point sets set by set. With
    one core group (one surface, or surfaces joined into one group) the
    target core radius never acts (it acts only between different groups),
    so the velocity at a point depends only on the point. A point that occurs
    more than once (the leg mid-point of a panel is the leg mid-point of its
    neighbour) is then evaluated once: *repeat* = ``(keep, inverse)`` with
    ``P[keep][inverse]`` equal to *P* (see :func:`induced_velocity`). With
    more than one group, or no repeated point, *repeat* is None.
    """
    P = np.vstack([pk[eval_panels] for pk in points])
    # The loads use velocities only, not the section slope rows.
    tgt = panel_targets(lattice, np.tile(eval_panels, len(points)), section_rows=False)
    if np.unique(tgt.group).size > 1 or np.unique(_core_group_of(lattice)).size > 1:
        return P, tgt, None
    P_u, first, inverse = np.unique(P, axis=0, return_index=True, return_inverse=True)
    if P_u.shape[0] == P.shape[0]:
        return P, tgt, None
    order = np.argsort(first)   # keep the first-occurrence order of the points
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    return P, tgt, (first[order], rank[inverse.ravel()])


def _core_group_of(lattice: VortexLattice) -> np.ndarray:
    """Core group of every strip (the surface index when the lattice has no joined groups)."""
    g = lattice.strip_core_group
    return lattice.strip_surface if g is None else g


def _section_axes(lattice: VortexLattice) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Return the chord axis of the section relation of each strip [-], shape (n_strips, 3), and its span part.

    They are :func:`ventorum.aero.section_speed.section_axis` and
    :func:`ventorum.aero.section_speed.span_part`. Lattice-only, cached on
    the lattice.
    """
    data = lattice.geom_cache.get("section_axes")
    if data is None:
        data = section_axis(lattice.chord_dir, lattice.dl), span_part(lattice.chord_dir, lattice.dl)
        for array in (data[0], *data[1]):
            array.setflags(write=False)
        lattice.geom_cache["section_axes"] = data
    return data


def _airfoil_split(lattice: VortexLattice) -> tuple:
    """Return the strips grouped by airfoil: the linear airfoils together, the others per airfoil.

    Returns ``(lin_afs, lin_strips, lin_index, other_groups)``: the linear
    airfoil objects, their strips, the index into *lin_afs* of each of those
    strips, and ``(airfoil, strips)`` for every other airfoil. Lattice-only,
    cached on the lattice.
    """
    split = lattice.geom_cache.get("airfoil_split")
    if split is None:
        groups = lattice.geom_cache.get("airfoil_groups")
        if groups is None:
            groups = group_strips_by_airfoil(lattice.airfoils)
            lattice.geom_cache["airfoil_groups"] = groups
        lin = [(af, idx) for af, idx in groups if isinstance(af, LinearAirfoil)]
        other = [(af, idx) for af, idx in groups if not isinstance(af, LinearAirfoil)]
        lin_afs = [af for af, _ in lin]
        lin_strips = np.concatenate([idx for _, idx in lin]) if lin else np.empty(0, dtype=int)
        lin_index = np.concatenate([np.full(idx.size, i) for i, (_, idx) in enumerate(lin)]) if lin             else np.empty(0, dtype=int)
        split = (lin_afs, lin_strips, lin_index, other)
        lattice.geom_cache["airfoil_split"] = split
    return split


def _near_field_velocity(
    lattice: VortexLattice,
    gamma_panel: np.ndarray,
    condition: FlightCondition,
    ground: GroundPlane | None,
    wake_dir: np.ndarray,
    points: list[np.ndarray],
    swap: list[int],
    leg_forces: bool,
    out: list[np.ndarray],
    cache: dict | None = None,
) -> None:
    """Write the induced velocity at each point set of one case into *out* (one kernel evaluation).

    On a symmetric case only the right panels are evaluated; the left panels
    get the mirror image of their mirror panel. *cache* is the kernel cache of
    the call: None uses ``lattice.kernel_cache``. In ground effect the fixed
    part of the real sources is cached there (see
    :func:`ventorum.aero.vortex.induced_velocity`). With *leg_forces* the
    legs at the joints of two surfaces act on each other as one vortex
    (:mod:`ventorum.aero.joint_legs`).
    """
    n_p = lattice.n_panels
    if getattr(condition, "mach", None) is not None and condition.mach > 0.0:
        import math
        M = float(condition.mach)
        beta = math.sqrt(1.0 - M * M)
        d = freestream_direction(condition.alpha, condition.beta)
        lift = lift_direction(condition.alpha)
        side = side_direction(condition.alpha, condition.beta)
        R = np.vstack([d, side, lift])

        def to_s(pts: np.ndarray) -> np.ndarray:
            p_fs = pts @ R.T
            p_s = p_fs.copy()
            p_s[:, 0] /= beta
            return p_s

        if not is_symmetric_condition(condition, ground):
            fold = None
        else:
            fold = _symmetric_fold(lattice, gamma_panel, points, swap, leg_forces=leg_forces)
        eval_panels = np.arange(n_p) if fold is None else fold[0]
        n_e = eval_panels.size

        a_s = to_s(lattice.a)
        b_s = to_s(lattice.b)
        a_te_s = to_s(lattice.a_te)
        b_te_s = to_s(lattice.b_te)
        # The wake legs in the stretched axes: the free stream gives (1, 0, 0),
        # a body-axis wake its stretched image (stretched_wake_direction).
        w_fs = stretched_wake_direction(condition, wake_dir)
        group = _core_group_of(lattice)[lattice.panel_strip]
        src_s = HorseshoeSet(
            a=a_s, b=b_s, a_te=a_te_s, b_te=b_te_s,
            wake_dir=np.tile(w_fs, (n_p, 1)),
            rc=lattice.rc,
            sign=np.ones(n_p),
            column=np.arange(n_p),
            group=group,
            a_kink=None if lattice.a_kink is None else to_s(lattice.a_kink),
            b_kink=None if lattice.b_kink is None else to_s(lattice.b_kink),
            leg_next=lattice.leg_next,
        )
        points_s = [to_s(pk) for pk in points]
        P_s, tgt, repeat = _load_points(lattice, eval_panels, points_s)
        v_eval_s = induced_velocity(P_s, src_s, gamma_panel, tgt, repeat=repeat)
        if leg_forces:
            leave_out_joint_legs(lattice, v_eval_s, eval_panels, gamma_panel, w_fs, to_s)
        v_phys_fs = v_eval_s.copy()
        v_phys_fs[:, 0] /= beta
        v_phys_geo = v_phys_fs @ R
        for k in range(len(points)):
            out[k][eval_panels] = v_phys_geo[k * n_e:(k + 1) * n_e]
        if fold is not None:
            left = fold[1]
            mirror = lattice.panel_mirror[left]
            for k in range(len(points)):
                out[k][left] = out[swap[k]][mirror] * _MIRROR
        return

    if not is_symmetric_condition(condition, ground):
        fold = None
    else:
        fold = _symmetric_fold(lattice, gamma_panel, points, swap, leg_forces=leg_forces)
    eval_panels = np.arange(n_p) if fold is None else fold[0]
    src = build_sources(lattice, wake_dir, _loads_full_map(lattice), ground)
    P, tgt, repeat = _loads_points_cached(lattice, eval_panels, points, fold is not None, leg_forces)
    cache = lattice.kernel_cache if cache is None else cache
    v_eval = induced_velocity(P, src, gamma_panel, tgt, cache=cache,
                              cache_key=("loads", fold is not None, bool(leg_forces)), repeat=repeat,
                              split=ground is not None)
    if leg_forces:
        leave_out_joint_legs(lattice, v_eval, eval_panels, gamma_panel, wake_dir)
    _write_near_field(lattice, v_eval, eval_panels, fold, swap, out)


def _loads_full_map(lattice: VortexLattice) -> UnknownMap:
    """Return the unknown map of the loads: one unknown per panel, no symmetry (cached on the lattice)."""
    full_map = lattice.geom_cache.get("loads_full_map")
    if full_map is None:
        n_p = lattice.n_panels
        full_map = UnknownMap(
            unknown_panels=np.arange(n_p),
            panel_column=np.arange(n_p),
            symmetric=False,
        )
        lattice.geom_cache["loads_full_map"] = full_map
    return full_map


def _loads_points_cached(lattice: VortexLattice, eval_panels: np.ndarray, points: list[np.ndarray],
                         folded: bool, leg_forces: bool) -> tuple:
    """Return :func:`_load_points` of the loads, cached on the lattice by fold and leg-force setting."""
    p_tgt_key = ("loads_points", folded, bool(leg_forces))
    p_tgt = lattice.geom_cache.get(p_tgt_key)
    if p_tgt is None:
        p_tgt = _load_points(lattice, eval_panels, points)
        lattice.geom_cache[p_tgt_key] = p_tgt
    return p_tgt


def _write_near_field(lattice: VortexLattice, v_eval: np.ndarray, eval_panels: np.ndarray, fold, swap: list[int],
                      out: list[np.ndarray]) -> None:
    """Write the velocities *v_eval* [m/s] of the evaluated panels of one case into *out*.

    *v_eval* stacks the point sets set by set. On a symmetric case (*fold*
    not None) the left panels get the mirror image of their mirror panel.
    """
    n_e = eval_panels.size
    for k in range(len(out)):
        out[k][eval_panels] = v_eval[k * n_e:(k + 1) * n_e]
    if fold is not None:
        left = fold[1]
        mirror = lattice.panel_mirror[left]
        for k in range(len(out)):
            out[k][left] = out[swap[k]][mirror] * _MIRROR


def _near_field_velocity_batch(
    lattice: VortexLattice,
    G: np.ndarray,
    conditions: list[FlightCondition],
    grounds: list[GroundPlane | None],
    WD: np.ndarray,
    points: list[np.ndarray],
    swap: list[int],
    leg_forces: bool,
    v_all: list[np.ndarray],
) -> None:
    """Write the induced velocity at each point set of K cases into *v_all* (see :func:`_near_field_velocity`).

    The free-air cases without a Mach number that have the same symmetric
    fold share their evaluation points and their sources (except the wake
    direction). One call of :func:`ventorum.aero.vortex._induced_velocity_batch`
    gives their velocities, with the bits of :func:`_near_field_velocity` for
    each case. The other cases, and all cases when the kernel backend has
    no batched kernel, are evaluated one by one.

    Parameters
    ----------
    G : numpy.ndarray
        Circulation of every panel [m^2/s], shape (K, n_panels).
    WD : numpy.ndarray
        Unit wake direction of each case, shape (K, 3).
    v_all : list of numpy.ndarray
        One array (K, n_panels, 3) [m/s] per point set, written in place.
    """
    K = G.shape[0]
    # The real fixed part of the load velocity tensor does not depend on the
    # ground plane or the wake direction. When the lattice has no kernel
    # cache, give this call one for its ground cases. It dies with the call.
    local = lattice.kernel_cache
    if local is None and sum(1 for g in grounds if g is not None) > 1:
        local = new_kernel_cache()
    groups: dict[bool, list[tuple[int, Any]]] = {}
    for k in range(K):
        condition = conditions[k]
        stretched = getattr(condition, "mach", None) is not None and condition.mach > 0.0
        if K > 1 and grounds[k] is None and not stretched:
            fold = None
            if is_symmetric_condition(condition, None):
                fold = _symmetric_fold(lattice, G[k], points, swap, leg_forces=leg_forces)
            groups.setdefault(fold is not None, []).append((k, fold))
        else:
            _near_field_velocity(lattice, G[k], condition, grounds[k], WD[k], points, swap, leg_forces,
                                 [vk[k] for vk in v_all],
                                 cache=local if grounds[k] is not None else None)
    for folded, items in groups.items():
        ks = [k for k, _ in items]
        v_eval = None
        if len(items) > 1:
            fold = items[0][1]
            eval_panels = np.arange(lattice.n_panels) if fold is None else fold[0]
            src = build_sources(lattice, WD[ks[0]], _loads_full_map(lattice), None)
            P, tgt, repeat = _loads_points_cached(lattice, eval_panels, points, folded, leg_forces)
            v_eval = _induced_velocity_batch(P, src, G[ks], WD[ks], tgt, cache=lattice.kernel_cache,
                                             cache_key=("loads", folded, bool(leg_forces)), repeat=repeat)
        for j, (k, fold) in enumerate(items):
            if v_eval is None:
                _near_field_velocity(lattice, G[k], conditions[k], grounds[k], WD[k], points, swap, leg_forces,
                                     [vk[k] for vk in v_all],
                                     cache=local if grounds[k] is not None else None)
            else:
                eval_panels = np.arange(lattice.n_panels) if fold is None else fold[0]
                if leg_forces:
                    leave_out_joint_legs(lattice, v_eval[j], eval_panels, G[k], WD[k])
                _write_near_field(lattice, v_eval[j], eval_panels, fold, swap, [vk[k] for vk in v_all])
