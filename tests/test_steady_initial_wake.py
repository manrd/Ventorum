# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests for the optional steady starting wake of the time-domain march.

Covers:
1. Default ``initial_wake="impulsive"`` matches explicit impulsive runs bit for bit.
2. ``initial_wake="steady"`` at the fixed mean pose stays constant in time to 1e-4
   relative of the t = 0 values, and its t = 0 loads equal a direct steady
   vortex-ring solve of the same discrete system to round-off, in free air and
   at h / c = 0.5.
3. ``initial_wake="steady"`` CL at t = 0 agrees with ``ventorum.analyze`` within
   the tolerance of the existing time-domain steady-limit test.
4. Trimmed ``free_flight`` with ``initial_wake="steady"`` reduces pitch and z
   drift below 1e-3 of the impulsive drift over 60 steps.
5. Moving flaps and gusts start cleanly from the steady state (with the t = 0
   control deflection).
6. ``initial_wake_length`` controls the initial row count and drift, and invalid
   values or use with ``"impulsive"`` raise ``InputError``.
7. Agent tools ``ventorum_time_response`` and ``ventorum_free_flight`` accept
   ``initial_wake`` and ``initial_wake_length_m``, refuse invalid inputs, and
   include the initial rows in the work budget.
8. GPU against CPU parity for ``initial_wake="steady"`` in free air and ground
   effect (marked ``gpu``).

References
----------
* J. Katz and A. Plotkin, "Low-Speed Aerodynamics", 2nd ed., Cambridge
  University Press, 2001, chapter 13 (time-domain vortex-ring lattice,
  wake shedding and steady limit).
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from scipy import linalg as sl

import ventorum as vt
from ventorum import gpu
from ventorum.aero.loads import leg_force_rules, leg_segments, leg_strength
from ventorum.aero.system import freestream_direction, lift_direction, make_ground_plane, side_direction
from ventorum.aero.vortex_ring import ring_normal_influence, ring_velocity
from ventorum.agent import call_tool, get_tool_schemas
from ventorum.core.errors import InputError
from ventorum.geometry import lattice as lattice_mod
from ventorum.geometry.lattice import build_lattice
from ventorum.unsteady.freeflight import _solve_free_flight
from ventorum.unsteady.gusts import one_minus_cosine
from ventorum.unsteady.harmonic import _eval_pair_cores, _rings_to_horseshoe
from ventorum.unsteady.rings import _ring_pair_cores, build_ring_lattice
from ventorum.unsteady.timedomain import _solve_time_rings
from ventorum.utils.vec import cross3

GPU_TOL = {"float64": 1e-11, "float32": 2e-5}


def _rect_wing(
    *,
    semi_span: float = 3.0,
    chord: float = 1.0,
    n_panels: int = 6,
    ref_x: float = 0.0,
) -> vt.Aircraft:
    """Build a flat rectangular wing with moment reference at ``[ref_x, 0, 0]`` [m]."""
    wing = vt.LiftingSurface(
        name="wing",
        semi_span=semi_span,
        n_panels=n_panels,
        sections=[
            vt.WingSection(y_frac=0.0, chord=chord),
            vt.WingSection(y_frac=1.0, chord=chord),
        ],
    )
    ac = vt.Aircraft(surfaces=[wing], ref_point=np.array([ref_x, 0.0, 0.0]))
    ac.compute_reference_values()
    return ac


def _flapped_wing(
    *,
    semi_span: float = 3.0,
    chord: float = 1.0,
    n_panels: int = 4,
    deflection_deg: float = 0.0,
    ref_x: float = 0.25,
) -> vt.Aircraft:
    """Build a rectangular wing with a full-span trailing-edge flap."""
    flap = vt.ControlSurface(
        name="flap",
        eta_start=0.0,
        eta_end=1.0,
        hinge_x_c=0.75,
        deflection=math.radians(deflection_deg),
    )
    wing = vt.LiftingSurface(
        name="wing",
        semi_span=semi_span,
        n_panels=n_panels,
        controls=[flap],
        sections=[
            vt.WingSection(y_frac=0.0, chord=chord),
            vt.WingSection(y_frac=1.0, chord=chord),
        ],
    )
    ac = vt.Aircraft(surfaces=[wing], ref_point=np.array([ref_x, 0.0, 0.0]))
    ac.compute_reference_values()
    return ac


def _wing_tail(*, n_panels: int = 4, ref_x: float = -0.15) -> vt.Aircraft:
    """Build the stable wing-tail aircraft with a full-span elevator."""
    wing = vt.LiftingSurface(
        name="wing",
        semi_span=3.0,
        n_panels=n_panels,
        sections=[vt.WingSection(y_frac=0.0, chord=1.0), vt.WingSection(y_frac=1.0, chord=1.0)],
    )
    elevator = vt.ControlSurface(name="elevator", eta_start=0.0, eta_end=1.0, hinge_x_c=0.5, deflection=0.0)
    tail = vt.LiftingSurface(
        name="tail",
        semi_span=1.0,
        n_panels=n_panels,
        position=np.array([1.8, 0.0, 0.0]),
        sections=[vt.WingSection(y_frac=0.0, chord=0.5), vt.WingSection(y_frac=1.0, chord=0.5)],
        controls=[elevator],
    )
    ac = vt.Aircraft(name="wing_tail", surfaces=[wing, tail], ref_point=np.array([ref_x, 0.0, 0.0]))
    ac.compute_reference_values()
    return ac


def _direct_steady_ring_solve(
    lat: vt.VortexLattice,
    cond: vt.FlightCondition,
    *,
    S_ref: float,
    b_ref: float,
    c_ref: float,
    ref_point: np.ndarray,
    dx_w: float,
    n0: int,
    ground=None,
    te_extension_fraction: float = 0.25,
) -> dict[str, np.ndarray | float]:
    """Solve the steady discrete system (bound rings plus *n0* wake rows of length *dx_w* [m])."""
    d_0 = freestream_direction(float(cond.alpha), float(cond.beta))
    L_0 = lift_direction(float(cond.alpha))
    S_0 = side_direction(float(cond.alpha), float(cond.beta))
    V_0 = float(cond.V_inf) * d_0
    q_inf = 0.5 * float(cond.rho) * float(cond.V_inf) ** 2
    qS = q_inf * float(S_ref)

    rings = build_ring_lattice(lat, wake_dir=d_0, te_extension_fraction=te_extension_fraction)
    n_p = rings.n_panels
    n_s = rings.n_strips
    te_idx = rings.te_indices
    rc_ring, rc_wake = _ring_pair_cores(rings, None, True)

    A_bb = ring_normal_influence(
        rings.cp,
        rings.normal_bc,
        rings.corners,
        rc_ring,
        side_nodes=rings.side_nodes,
        side_counts=rings.side_counts,
    )
    if ground is not None:
        img_c = ground.reflect_points(rings.corners)
        img_sn = None if rings.side_nodes is None else ground.reflect_points(rings.side_nodes)
        A_bb = A_bb - ring_normal_influence(
            rings.cp,
            rings.normal_bc,
            img_c,
            rc_ring,
            side_nodes=img_sn,
            side_counts=rings.side_counts,
        )

    wake_conv = float(dx_w) * rings.wake_dir
    ages = np.arange(n0, dtype=np.float64)[:, None, None]
    wc = np.empty((n0, n_s, 4, 3), dtype=np.float64)
    wc[:, :, 0, :] = rings.te_left[None, :, :] + ages * wake_conv[None, :, :]
    wc[:, :, 1, :] = rings.te_right[None, :, :] + ages * wake_conv[None, :, :]
    wc[:, :, 2, :] = wc[:, :, 1, :] + wake_conv[None, :, :]
    wc[:, :, 3, :] = wc[:, :, 0, :] + wake_conv[None, :, :]

    A_w_sum = np.zeros((n_p, n_s), dtype=np.float64)
    for j in range(n0):
        blk = ring_normal_influence(rings.cp, rings.normal_bc, wc[j], rc_wake)
        if ground is not None:
            blk = blk - ring_normal_influence(rings.cp, rings.normal_bc, ground.reflect_points(wc[j]), rc_wake)
        A_w_sum += blk

    A_sys = A_bb.copy()
    A_sys[:, te_idx] += A_w_sum
    rhs = np.sum((-V_0[None, :]) * rings.normal_bc, axis=1)
    gamma = sl.solve(A_sys, rhs)

    leg_normal, leg_scale, _ = leg_force_rules(lat)
    leg_start, leg_end = leg_segments(lat)
    n_leg_sets = leg_start.shape[0] // n_p
    mid = np.asarray(lat.force_points, dtype=np.float64)
    l_vec = np.asarray(lat.b, dtype=np.float64) - np.asarray(lat.a, dtype=np.float64)
    P_load = np.vstack([mid, 0.5 * (leg_start + leg_end)])
    seg_vec = np.vstack([l_vec, leg_end - leg_start])
    seg_normal = np.vstack([np.zeros((n_p, 3), dtype=np.float64), leg_normal])
    arm = P_load - ref_point[None, :]
    seg_scale = np.concatenate([np.ones(n_p, dtype=np.float64), leg_scale])
    eval_panels = np.tile(np.arange(n_p, dtype=np.int64), 1 + n_leg_sets)
    eval_strips = rings.panel_strip[eval_panels]
    rc_lr, rc_lw = _eval_pair_cores(rings, eval_panels, None, True)

    v_ind = ring_velocity(
        P_load, rings.corners, rc_lr, side_nodes=rings.side_nodes, side_counts=rings.side_counts,
    ).swapaxes(1, 2) @ gamma
    if ground is not None:
        img_c = ground.reflect_points(rings.corners)
        img_sn = None if rings.side_nodes is None else ground.reflect_points(rings.side_nodes)
        v_ind -= ring_velocity(
            P_load, img_c, rc_lr, side_nodes=img_sn, side_counts=rings.side_counts,
        ).swapaxes(1, 2) @ gamma

    gamma_te = gamma[te_idx]
    for j in range(n0):
        v_ind += ring_velocity(P_load, wc[j], rc_lw).swapaxes(1, 2) @ gamma_te
        if ground is not None:
            v_ind -= ring_velocity(P_load, ground.reflect_points(wc[j]), rc_lw).swapaxes(1, 2) @ gamma_te

    V_tot = V_0[None, :] + v_ind
    V_eff = V_tot - np.sum(V_tot * seg_normal, axis=1, keepdims=True) * seg_normal
    g_hs = _rings_to_horseshoe(gamma, rings.n_chord)
    g_leg = leg_strength(lat, g_hs)
    g_all = np.concatenate([g_hs] + [g_leg] * n_leg_sets)
    F_seg = (float(cond.rho) * g_all * seg_scale)[:, None] * cross3(V_eff, seg_vec)
    F_tot = np.sum(F_seg, axis=0)
    M_tot = np.sum(cross3(arm, F_seg), axis=0)
    s_lift = np.zeros(n_s, dtype=np.float64)
    np.add.at(s_lift, eval_strips, F_seg @ L_0)
    strip_area = np.asarray(lat.chord, dtype=np.float64) * np.asarray(lat.width, dtype=np.float64)

    return {
        "CL": float((F_tot @ L_0) / qS),
        "CD": float((F_tot @ d_0) / qS),
        "CY": float((F_tot @ S_0) / qS),
        "Cl": float(-M_tot[0] / (qS * float(b_ref))),
        "Cm": float(M_tot[1] / (qS * float(c_ref))),
        "Cn": float(-M_tot[2] / (qS * float(b_ref))),
        "strip_cl": s_lift / (q_inf * strip_area),
        "gamma": gamma,
    }


def _need_gpu() -> None:
    """Skip the test when the CUDA GPU pipelines cannot run."""
    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")


@pytest.fixture
def gpu_device():
    """Run the test with GPU settings restored afterwards."""
    _need_gpu()
    old_dev, old_prec = gpu.get_device(), gpu._precision
    yield
    gpu.release()
    gpu.set_device(old_dev)
    gpu.set_precision(old_prec)


# ---------------------------------------------------------------------------
# 1. Default "impulsive" equals current runs bit for bit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("h_ground", [None, 0.6])
def test_default_impulsive_bit_for_bit(h_ground):
    """Default initial_wake matches explicit initial_wake='impulsive' bit for bit."""
    ac = _flapped_wing(n_panels=4)
    cond = vt.FlightCondition(V_inf=25.0, rho=1.225, alpha=math.radians(3.0), h=h_ground)
    st = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=4, chord_spacing="uniform")
    gust = one_minus_cosine(amplitude=1.5, length=4.0, direction="vertical", x_front=0.0)
    motion = {"pitch": lambda t: math.radians(1.5) * math.sin(8.0 * t)}
    controls = {"flap": lambda t: math.radians(3.0) * math.sin(8.0 * t)}

    r_def = vt.time_response(ac, cond, st, n_steps=8, motion=motion, controls=controls, gust=gust, store="strengths")
    r_imp = vt.time_response(
        ac,
        cond,
        st,
        n_steps=8,
        motion=motion,
        controls=controls,
        gust=gust,
        store="strengths",
        initial_wake="impulsive",
    )

    assert r_def.initial_wake == "impulsive"
    assert r_def.n_initial_wake == 0
    assert r_def.initial_wake_length is None
    for attr in ("CL", "CD", "CY", "Cl", "Cm", "Cn", "strip_cl", "gamma_bound", "gamma_wake", "wake_corners"):
        assert np.array_equal(getattr(r_def, attr), getattr(r_imp, attr)), f"Mismatch in {attr}"
    assert any("impulsive" in n.lower() for n in r_def.notes)
    assert r_def.trust is not None and any("impulsive" in w.lower() for w in r_def.trust.warnings)

    ff_def = vt.free_flight(
        ac, cond, st, mass=80.0, inertia=np.diag([16.0, 24.0, 36.0]), dofs=("z", "pitch"), n_steps=6, store="strengths",
    )
    ff_imp = vt.free_flight(
        ac,
        cond,
        st,
        mass=80.0,
        inertia=np.diag([16.0, 24.0, 36.0]),
        dofs=("z", "pitch"),
        n_steps=6,
        store="strengths",
        initial_wake="impulsive",
    )
    assert ff_def.initial_wake == "impulsive"
    assert ff_def.n_initial_wake == 0
    for attr in ("z", "pitch", "CL", "Cm", "gamma_bound", "gamma_wake", "wake_corners"):
        assert np.array_equal(getattr(ff_def, attr), getattr(ff_imp, attr)), f"Free-flight mismatch in {attr}"
    assert any("impulsive" in n.lower() for n in ff_def.notes)
    assert ff_def.trust is not None and any("impulsive" in w.lower() for w in ff_def.trust.warnings)


# ---------------------------------------------------------------------------
# 2. "steady" at fixed mean pose: constant in time & round-off parity at t = 0
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("h_ground", [None, 0.5])
def test_steady_fixed_mean_pose_constant_and_exact_t0(h_ground):
    """Steady start stays constant to 1e-4 relative and matches the steady ring solve at t = 0."""
    ac = _rect_wing(semi_span=3.0, chord=1.0, n_panels=6, ref_x=0.0)
    cond = vt.FlightCondition(V_inf=25.0, rho=1.225, alpha=math.radians(5.0), h=h_ground)
    st = vt.SolverSettings(solver_type="vlm", n_panels=6, n_chord=8, chord_spacing="uniform")

    n_steps = 20
    res = vt.time_response(ac, cond, st, n_steps=n_steps, initial_wake="steady", store="strengths")

    expected_L0 = max(20.0 * ac.c_ref, 5.0 * ac.b_ref)
    expected_n0 = math.ceil(expected_L0 / res.dx_w)
    assert res.initial_wake == "steady"
    assert res.n_initial_wake == expected_n0
    assert res.initial_wake_length == pytest.approx(expected_L0, rel=0.0, abs=1e-12)
    assert res.gamma_wake is not None and res.gamma_wake.shape == (expected_n0 + n_steps, res.n_strips)
    assert res.wake_corners is not None and res.wake_corners.shape == (expected_n0 + n_steps, res.n_strips, 4, 3)

    assert any("steady" in n.lower() for n in res.notes)
    assert res.trust is not None and any("steady" in w.lower() for w in res.trust.warnings)

    cl_rel_drift = float(np.max(np.abs(res.CL - res.CL[0])) / abs(res.CL[0]))
    cm_rel_drift = float(np.max(np.abs(res.Cm - res.Cm[0])) / abs(res.Cm[0]))
    assert cl_rel_drift <= 1.0e-4, f"CL relative drift {cl_rel_drift:.3e} exceeds 1e-4"
    assert cm_rel_drift <= 1.0e-4, f"Cm relative drift {cm_rel_drift:.3e} exceeds 1e-4"

    # Compare t = 0 loads against a direct steady ring solve of the same discrete system.
    lat = build_lattice(ac, st, collocation="vlm", n_chord=8, chord_spacing="uniform")
    ground = (
        make_ground_plane(lat, h_ground, cond.alpha, cond.beta, ref_point=ac.ref_point, height_ref="ref")
        if h_ground is not None
        else None
    )
    direct = _direct_steady_ring_solve(
        lat,
        cond,
        S_ref=ac.S_ref,
        b_ref=ac.b_ref,
        c_ref=ac.c_ref,
        ref_point=ac.ref_point,
        dx_w=res.dx_w,
        n0=expected_n0,
        ground=ground,
    )
    for key in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
        got = float(getattr(res, key)[0])
        ref = float(direct[key])
        assert abs(got - ref) <= 1.0e-12 * max(abs(ref), 1.0), f"{key}(0): {got} vs {ref}"
    assert np.allclose(res.strip_cl[0], direct["strip_cl"], rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 3. "steady" CL at t = 0 against ventorum.analyze (existing steady-limit tol)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("h_ground", [None, 0.5])
def test_steady_t0_matches_analyze_within_steady_limit_tolerance(monkeypatch, h_ground):
    """Steady start CL at t = 0 matches ventorum.analyze within the 5e-4 steady-limit tolerance."""
    ac = _rect_wing(semi_span=3.0, chord=1.0, n_panels=6, ref_x=0.25)
    st = vt.SolverSettings(
        solver_type="vlm",
        n_panels=6,
        n_chord=4,
        spacing="half-cosine",
        chord_spacing="uniform",
    )
    cond = vt.FlightCondition(V_inf=25.0, rho=1.225, alpha=math.radians(5.0), h=h_ground)

    monkeypatch.setattr(lattice_mod, "CORE_RADIUS_FRACTION", 0.0)
    lat = build_lattice(ac, st, collocation="vlm", n_chord=4, chord_spacing="uniform")
    ground = (
        make_ground_plane(lat, h_ground, cond.alpha, cond.beta, ref_point=ac.ref_point, height_ref="ref")
        if h_ground is not None
        else None
    )

    steady_ref = vt.analyze(ac, cond, st)
    res = _solve_time_rings(
        lat,
        cond,
        S_ref=ac.S_ref,
        b_ref=ac.b_ref,
        c_ref=ac.c_ref,
        ref_point=ac.ref_point,
        n_steps=2,
        ground=ground,
        te_extension_fraction=0.0,
        rc=0.0,
        initial_wake="steady",
    )

    # Same tolerance (5e-4 relative) as test_steady_limit_matches_analyze_exact_equivalence.
    tol = 5.0e-4
    assert abs(res.CL[0] - steady_ref.totals.CL) <= tol * max(abs(steady_ref.totals.CL), 1.0)
    assert abs(res.Cm[0] - steady_ref.totals.Cm) <= tol * max(abs(steady_ref.totals.Cm), 1.0)
    assert abs(res.CD[0] - steady_ref.totals.CDi_nearfield) <= tol * max(abs(steady_ref.totals.CDi_nearfield), 1.0)


# ---------------------------------------------------------------------------
# 4. Trimmed free_flight: steady start drift < 1e-3 of impulsive drift (60 steps)
# ---------------------------------------------------------------------------


def _trimmed_drift(ac, cond, st, mass, inertia, *, initial_wake, **extra):
    """Return (max |pitch| [rad], max |z| [m], result) of a 60-step trimmed free flight."""
    probe = vt.free_flight(
        ac, cond, st, mass=mass, inertia=inertia, dofs=(), n_steps=1, initial_wake=initial_wake, **extra,
    )
    force_b = -probe.steady_force_imbalance_body
    moment_b = -probe.steady_moment_imbalance_body
    res = vt.free_flight(
        ac,
        cond,
        st,
        mass=mass,
        inertia=inertia,
        dofs=("z", "pitch"),
        n_steps=60,
        thrust=lambda t: (force_b, moment_b),
        initial_wake=initial_wake,
        **extra,
    )
    return float(np.max(np.abs(res.pitch))), float(np.max(np.abs(res.z))), res


@pytest.mark.slow
def test_free_flight_trimmed_steady_start_reduces_drift():
    """A steady start trimmed with its own steady imbalance is exact at t = 0 and drifts little.

    With ``initial_wake="steady"`` the steady imbalance is the steady load of
    the ring march itself, so the trimmed load at t = 0 is zero to round-off.
    The remaining drift comes from the far end of the finite starting wake
    and decreases with its length. The limits hold the measured ratios
    (pitch 3.6e-3 and z 2.6e-4 at the default length, 4.9e-4 and 3.8e-5 at
    60 m) with a margin.
    """
    ac = _wing_tail(n_panels=4, ref_x=-0.15)
    cond = vt.FlightCondition(V_inf=25.0, rho=1.225, alpha=math.radians(4.0))
    st = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=8, chord_spacing="uniform")
    mass = 80.0
    inertia = np.diag([16.0, 24.0, 36.0])

    p_imp, z_imp, _ = _trimmed_drift(ac, cond, st, mass, inertia, initial_wake="impulsive")
    p_std, z_std, res_std = _trimmed_drift(ac, cond, st, mass, inertia, initial_wake="steady")
    p_60, z_60, _ = _trimmed_drift(ac, cond, st, mass, inertia, initial_wake="steady", initial_wake_length=60.0)

    weight = mass * 9.80665
    assert float(np.max(np.abs(res_std.initial_force_imbalance_body))) <= 1.0e-10 * weight
    assert float(np.max(np.abs(res_std.initial_moment_imbalance_body))) <= 1.0e-10 * weight * ac.c_ref

    assert p_imp > 0.0 and z_imp > 0.0
    assert p_std < 5.0e-3 * p_imp, f"pitch drift ratio {p_std / p_imp:.3e} >= 5e-3"
    assert z_std < 1.0e-3 * z_imp, f"z drift ratio {z_std / z_imp:.3e} >= 1e-3"
    assert p_60 < 1.0e-3 * p_imp, f"pitch drift ratio at L0 = 60 m {p_60 / p_imp:.3e} >= 1e-3"
    assert z_60 < 1.0e-4 * z_imp, f"z drift ratio at L0 = 60 m {z_60 / z_imp:.3e} >= 1e-4"
    assert p_60 < p_std
    assert any("steady" in n.lower() for n in res_std.notes)
    assert res_std.trust is not None and any("steady" in w.lower() for w in res_std.trust.warnings)


def test_steady_start_imbalance_is_the_ring_march_load_at_the_mean_pose():
    """The steady imbalance of a steady start is the ring march load at the mean pose.

    It does not depend on the initial state (a probe step at the mean pose
    gives it), and it differs from the steady vortex-lattice imbalance of the
    impulsive start only by the small model difference of the two lattices.
    """
    ac = _wing_tail(n_panels=4, ref_x=-0.15)
    cond = vt.FlightCondition(V_inf=25.0, rho=1.225, alpha=math.radians(4.0))
    st = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=4, chord_spacing="uniform")
    kw = dict(mass=80.0, inertia=np.diag([16.0, 24.0, 36.0]), n_steps=1)

    rest = vt.free_flight(ac, cond, st, dofs=(), initial_wake="steady", **kw)
    moved = vt.free_flight(
        ac,
        cond,
        st,
        dofs=("z", "pitch"),
        initial_wake="steady",
        initial_state={"z": 0.02, "pitch": math.radians(1.0), "pitch_dot": 0.1},
        **kw,
    )
    vlm = vt.free_flight(ac, cond, st, dofs=(), initial_wake="impulsive", **kw)

    np.testing.assert_allclose(rest.initial_force_imbalance_body, rest.steady_force_imbalance_body, atol=1e-9)
    np.testing.assert_allclose(rest.initial_moment_imbalance_body, rest.steady_moment_imbalance_body, atol=1e-9)
    np.testing.assert_allclose(moved.steady_force_imbalance_body, rest.steady_force_imbalance_body, atol=1e-9)
    np.testing.assert_allclose(moved.steady_moment_imbalance_body, rest.steady_moment_imbalance_body, atol=1e-9)
    assert not np.allclose(moved.initial_moment_imbalance_body, rest.initial_moment_imbalance_body, atol=1e-6)
    diff = float(np.max(np.abs(rest.steady_force_imbalance_body - vlm.steady_force_imbalance_body)))
    assert 0.0 < diff < 0.05 * 80.0 * 9.80665


# ---------------------------------------------------------------------------
# 5. Moving flaps and gusts start from the steady state (t = 0 deflection)
# ---------------------------------------------------------------------------


def test_steady_start_with_moving_flap_and_gust():
    """Moving flaps with nonzero t = 0 deflection and delayed gusts start from the steady state."""
    ac = _flapped_wing(n_panels=4, deflection_deg=0.0, ref_x=0.0)
    cond = vt.FlightCondition(V_inf=25.0, rho=1.225, alpha=math.radians(3.0))
    st = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=4, chord_spacing="uniform")

    # Control starts at 5 deg and ramps up only after t = 0.05 s; gust front starts ahead of the wing.
    d0 = math.radians(5.0)
    ctrl_const = {"flap": lambda t: d0}
    ctrl_move = {"flap": lambda t: d0 if t <= 0.05 else d0 + math.radians(3.0) * ((t - 0.05) / 0.05)}
    # Gust front at x_front = -2.0 m reaches the LE (x = 0) at t = 2.0 / 25.0 = 0.08 s.
    gust = one_minus_cosine(amplitude=2.0, length=3.0, direction="vertical", x_front=-2.0)

    r_const = vt.time_response(ac, cond, st, n_steps=12, controls=ctrl_const, initial_wake="steady")
    r_move = vt.time_response(ac, cond, st, n_steps=12, controls=ctrl_move, gust=gust, initial_wake="steady")

    # Before the flap starts moving (t = 0..0.05 s, steps 0..5 at dt = 0.01 s) and before the gust arrives,
    # both runs have identical steady loads to round-off.
    assert np.allclose(r_move.CL[:5], r_const.CL[:5], rtol=1e-12, atol=1e-12)
    assert np.allclose(r_move.Cm[:5], r_const.Cm[:5], rtol=1e-12, atol=1e-12)
    # And the constant-deflected flap stays steady in time.
    assert float(np.max(np.abs(r_const.CL - r_const.CL[0])) / abs(r_const.CL[0])) <= 1.0e-4
    # Once the flap moves and the gust arrives, CL changes appreciably.
    assert abs(r_move.CL[-1] - r_const.CL[-1]) > 0.05


# ---------------------------------------------------------------------------
# 6. initial_wake_length: longer L0 -> more rows & smaller drift; validation
# ---------------------------------------------------------------------------


def test_initial_wake_length_scaling_and_validation():
    """A longer initial_wake_length gives more rows and smaller drift; invalid inputs are refused."""
    ac = _rect_wing(semi_span=3.0, chord=1.0, n_panels=4, ref_x=0.0)
    cond = vt.FlightCondition(V_inf=25.0, rho=1.225, alpha=math.radians(5.0))
    st = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=4, chord_spacing="uniform")

    r_short = vt.time_response(
        ac, cond, st, n_steps=20, initial_wake="steady", initial_wake_length=10.0, store="strengths",
    )
    r_long = vt.time_response(
        ac, cond, st, n_steps=20, initial_wake="steady", initial_wake_length=40.0, store="strengths",
    )

    assert r_short.n_initial_wake == math.ceil(10.0 / r_short.dx_w)
    assert r_long.n_initial_wake == math.ceil(40.0 / r_long.dx_w)
    assert r_long.n_initial_wake > r_short.n_initial_wake
    assert r_short.gamma_wake is not None and r_short.gamma_wake.shape[0] == r_short.n_initial_wake + 20
    assert r_long.gamma_wake is not None and r_long.gamma_wake.shape[0] == r_long.n_initial_wake + 20

    drift_short = float(np.max(np.abs(r_short.CL - r_short.CL[0])))
    drift_long = float(np.max(np.abs(r_long.CL - r_long.CL[0])))
    assert drift_long < drift_short

    # Validation refusals on time_response and free_flight.
    for bad_mode in ("invalid", "", 123, None):
        with pytest.raises(InputError):
            vt.time_response(ac, cond, st, n_steps=2, initial_wake=bad_mode)  # type: ignore[arg-type]
        with pytest.raises(InputError):
            vt.free_flight(
                ac, cond, st, mass=80.0, inertia=np.diag([16.0, 24.0, 36.0]), n_steps=2, initial_wake=bad_mode,  # type: ignore[arg-type]
            )

    # initial_wake_length with impulsive is refused.
    with pytest.raises(InputError):
        vt.time_response(ac, cond, st, n_steps=2, initial_wake="impulsive", initial_wake_length=20.0)
    with pytest.raises(InputError):
        vt.time_response(ac, cond, st, n_steps=2, initial_wake_length=20.0)
    with pytest.raises(InputError):
        vt.free_flight(
            ac, cond, st, mass=80.0, inertia=np.diag([16.0, 24.0, 36.0]), n_steps=2, initial_wake_length=20.0,
        )

    # Invalid initial_wake_length values with steady are refused.
    for bad_len in (0.0, -5.0, float("nan"), float("inf"), True, "20"):
        with pytest.raises(InputError):
            vt.time_response(ac, cond, st, n_steps=2, initial_wake="steady", initial_wake_length=bad_len)  # type: ignore[arg-type]
        with pytest.raises(InputError):
            vt.free_flight(
                ac,
                cond,
                st,
                mass=80.0,
                inertia=np.diag([16.0, 24.0, 36.0]),
                n_steps=2,
                initial_wake="steady",
                initial_wake_length=bad_len,  # type: ignore[arg-type]
            )

    # Private entry points also enforce the same rules.
    lat = build_lattice(ac, st, collocation="vlm", n_chord=4, chord_spacing="uniform")
    with pytest.raises(InputError):
        _solve_time_rings(
            lat, cond, S_ref=ac.S_ref, b_ref=ac.b_ref, c_ref=ac.c_ref, n_steps=2, initial_wake_length=10.0,
        )
    with pytest.raises(InputError):
        _solve_free_flight(
            lat,
            cond,
            S_ref=ac.S_ref,
            b_ref=ac.b_ref,
            c_ref=ac.c_ref,
            mass=80.0,
            inertia=np.diag([16.0, 24.0, 36.0]),
            n_steps=2,
            initial_wake="steady",
            initial_wake_length=-1.0,
        )


# ---------------------------------------------------------------------------
# 7. Agent tools: schemas, parity, validation, work budget
# ---------------------------------------------------------------------------


def test_agent_tools_steady_initial_wake_and_work_budget():
    """Agent tools accept initial_wake and initial_wake_length_m, refuse invalid values, and count N0 in work."""
    for fmt in ("openai", "anthropic", "gemini", "mcp"):
        schemas = get_tool_schemas(fmt)
        by_name = {
            (s["function"]["name"] if fmt == "openai" else s["name"]): s
            for s in schemas
        }
        for tool_name in ("ventorum_time_response", "ventorum_free_flight"):
            entry = by_name[tool_name]
            params = (
                entry["function"]["parameters"]
                if fmt == "openai"
                else entry.get("input_schema", entry.get("inputSchema", entry.get("parameters")))
            )
            props = params["properties"]
            assert "initial_wake" in props, f"{tool_name} ({fmt}) missing initial_wake"
            assert props["initial_wake"]["enum"] == ["impulsive", "steady"]
            assert "initial_wake_length_m" in props, f"{tool_name} ({fmt}) missing initial_wake_length_m"

    wing_spec = {"span_m": 6.0, "chord_m": 1.0}
    fc_spec = {"V_inf_m_s": 25.0, "alpha_deg": 4.0}
    fast = {"n_panels": 4, "n_chord": 4}
    inertia_spec = {"xx": 16.0, "yy": 24.0, "zz": 36.0}

    # Parity of ventorum_time_response with library.
    p_tr = call_tool(
        "ventorum_time_response",
        {
            "wing": wing_spec,
            "flight_condition": fc_spec,
            "x_cg_m": 0.0,
            "n_steps": 5,
            "initial_wake": "steady",
            "initial_wake_length_m": 15.0,
            "settings": fast,
        },
    )
    json.dumps(p_tr, allow_nan=False)
    assert p_tr["status"] == "success", p_tr
    assert p_tr["initial_wake"] == "steady"
    assert p_tr["initial_wake_length_m"] == pytest.approx(15.0)
    assert p_tr["n_initial_wake"] == 60
    assert any("steady" in n.lower() for n in p_tr["notes"])
    assert any("steady" in w.lower() for w in p_tr["trust"]["warnings"])

    ac = _rect_wing(semi_span=3.0, chord=1.0, n_panels=4, ref_x=0.0)
    cond = vt.FlightCondition(V_inf=25.0, rho=1.225, alpha=math.radians(4.0))
    st = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=4)
    ref_tr = vt.time_response(ac, cond, st, n_steps=5, initial_wake="steady", initial_wake_length=15.0).to_dict()
    assert p_tr["CL"] == pytest.approx(ref_tr["CL"], abs=1e-12)
    assert p_tr["Cm"] == pytest.approx(ref_tr["Cm"], abs=1e-12)

    # Parity of ventorum_free_flight with library.
    p_ff = call_tool(
        "ventorum_free_flight",
        {
            "wing": wing_spec,
            "flight_condition": fc_spec,
            "x_cg_m": 0.0,
            "mass_kg": 80.0,
            "inertia_kg_m2": inertia_spec,
            "dofs": ["z", "pitch"],
            "n_steps": 4,
            "initial_wake": "steady",
            "initial_wake_length_m": 15.0,
            "settings": fast,
        },
    )
    json.dumps(p_ff, allow_nan=False)
    assert p_ff["status"] == "success", p_ff
    assert p_ff["initial_wake"] == "steady"
    assert p_ff["n_initial_wake"] == 60
    ref_ff = vt.free_flight(
        ac,
        cond,
        st,
        mass=80.0,
        inertia=np.diag([16.0, 24.0, 36.0]),
        dofs=("z", "pitch"),
        n_steps=4,
        initial_wake="steady",
        initial_wake_length=15.0,
    ).to_dict()
    assert p_ff["CL"] == pytest.approx(ref_ff["CL"], abs=1e-12)
    assert p_ff["motion"]["z_m"] == pytest.approx(ref_ff["motion"]["z_m"], abs=1e-12)

    # Invalid values refused.
    for tool_name, extra in (
        ("ventorum_time_response", {}),
        ("ventorum_free_flight", {"mass_kg": 80.0, "inertia_kg_m2": inertia_spec}),
    ):
        r_bad_mode = call_tool(
            tool_name,
            {"wing": wing_spec, "flight_condition": fc_spec, "n_steps": 2, "initial_wake": "wrong", "settings": fast, **extra},
        )
        assert r_bad_mode["status"] == "error" and r_bad_mode["error"]["type"] == "invalid_input"

        r_bad_combo = call_tool(
            tool_name,
            {
                "wing": wing_spec,
                "flight_condition": fc_spec,
                "n_steps": 2,
                "initial_wake": "impulsive",
                "initial_wake_length_m": 10.0,
                "settings": fast,
                **extra,
            },
        )
        assert r_bad_combo["status"] == "error" and r_bad_combo["error"]["type"] == "invalid_input"

        r_bad_len = call_tool(
            tool_name,
            {
                "wing": wing_spec,
                "flight_condition": fc_spec,
                "n_steps": 2,
                "initial_wake": "steady",
                "initial_wake_length_m": -5.0,
                "settings": fast,
                **extra,
            },
        )
        assert r_bad_len["status"] == "error" and r_bad_len["error"]["type"] == "invalid_input"

    # Work budget includes N0 initial rows:
    # With n_panels=50 (100 strips), n_chord=10 (1000 bound panels), n_steps=5:
    # Impulsive work = 5 * 1000 * (5 * 100) = 2.5e6 <= 2e8.
    # Steady with initial_wake_length_m = 50000 m -> dx_w = 0.1 m -> N0 = 500000:
    # Work = 5 * 1000 * (500005 * 100) = 2.5e11 > 2e8 -> refused before solve!
    big_sett = {"n_panels": 50, "n_chord": 10}
    r_tr_budget = call_tool(
        "ventorum_time_response",
        {
            "wing": wing_spec,
            "flight_condition": fc_spec,
            "n_steps": 5,
            "initial_wake": "steady",
            "initial_wake_length_m": 50000.0,
            "settings": big_sett,
        },
    )
    assert r_tr_budget["status"] == "error"
    assert r_tr_budget["error"]["type"] == "invalid_input"
    assert "budget" in r_tr_budget["error"]["message"].lower()

    r_ff_budget = call_tool(
        "ventorum_free_flight",
        {
            "wing": wing_spec,
            "flight_condition": fc_spec,
            "mass_kg": 80.0,
            "inertia_kg_m2": inertia_spec,
            "n_steps": 2,
            "initial_wake": "steady",
            "initial_wake_length_m": 5000.0,
            "settings": big_sett,
        },
    )
    assert r_ff_budget["status"] == "error"
    assert r_ff_budget["error"]["type"] == "invalid_input"
    assert "budget" in r_ff_budget["error"]["message"].lower()


def _zero_gust(points, t):
    """Return a zero gust velocity [m/s] at *points* [m]."""
    return np.zeros_like(np.asarray(points, dtype=np.float64))


@pytest.mark.parametrize("h_ground", [None, 0.5])
def test_offset_steady_start_wake_is_continuous_without_gust(h_ground):
    """An offset steady start sheds its first row from the steady wake, with or without a gust field.

    The march without a gust and the march with a zero gust field use two
    different wake paths. Both must join the first shed row to the leading
    edge of the steady wake, so they give the same loads to round-off.
    Before the correction, the path without a gust left a gap and the loads
    differed by up to 1.8e-3 in CL in free air.
    """
    ac = _rect_wing(semi_span=3.0, chord=1.0, n_panels=4, ref_x=0.0)
    cond = vt.FlightCondition(V_inf=25.0, rho=1.225, alpha=math.radians(4.0), h=h_ground)
    st = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=4, chord_spacing="uniform")
    motion = {
        "pitch": lambda t: math.radians(2.0) + math.radians(1.0) * math.sin(8.0 * t),
        "z": lambda t: 0.05,
    }
    kw = dict(n_steps=8, motion=motion, initial_wake="steady", initial_wake_length=12.0)

    r_plain = vt.time_response(ac, cond, st, **kw)
    r_gust = vt.time_response(ac, cond, st, gust=_zero_gust, **kw)

    for name in ("CL", "CD", "Cm"):
        a = np.asarray(getattr(r_plain, name))
        b = np.asarray(getattr(r_gust, name))
        np.testing.assert_allclose(a, b, rtol=0.0, atol=1e-11, err_msg=name)


def test_free_flight_steady_start_trim_leaves_out_the_gust():
    """A gust active at t = 0 does not enter the steady trim of a steady start.

    The steady wake is solved without the gust, so the trim reference is the
    ring march load at the mean pose without the gust. A constant 1 m/s
    upward gust must give the same steady imbalance as no gust.
    """
    ac = _wing_tail(n_panels=4, ref_x=-0.15)
    cond = vt.FlightCondition(V_inf=25.0, rho=1.225, alpha=math.radians(4.0))
    st = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=4, chord_spacing="uniform")
    kw = dict(mass=80.0, inertia=np.diag([16.0, 24.0, 36.0]), n_steps=1, initial_wake="steady")

    def up_gust(points, t):
        v = np.zeros_like(np.asarray(points, dtype=np.float64))
        v[:, 2] = 1.0
        return v

    plain = vt.free_flight(ac, cond, st, dofs=(), **kw)
    gusty = vt.free_flight(ac, cond, st, dofs=("z", "pitch"), gust=up_gust, **kw)

    np.testing.assert_allclose(gusty.steady_force_imbalance_body, plain.steady_force_imbalance_body, atol=1e-9)
    np.testing.assert_allclose(gusty.steady_moment_imbalance_body, plain.steady_moment_imbalance_body, atol=1e-9)
    # The gust still acts on the march: the t = 0 load differs from the trim.
    assert not np.allclose(gusty.initial_force_imbalance_body, plain.initial_force_imbalance_body, atol=1e-3)


def test_agent_work_estimate_uses_the_solver_wake_row_length():
    """The agent work estimate sizes the steady starting wake with the solver row length.

    With cosine chordwise spacing the trailing-edge panel is much shorter
    than c_ref / n_chord. The estimate must use the same mean trailing-edge
    panel length as the march, so its row count is the row count of the run.
    """
    from ventorum.agent.tools import (
        _TIME_MARCH_PAIRS_PER_RING,
        _TIME_MARCH_STEADY_START_PAIRS,
        _mean_te_panel_length,
        _time_march_work,
    )

    ac = _rect_wing(semi_span=3.0, chord=1.0, n_panels=4, ref_x=0.0)
    cond = vt.FlightCondition(V_inf=25.0, rho=1.225, alpha=math.radians(4.0))
    st = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=8, chord_spacing="cosine")
    res = vt.time_response(ac, cond, st, n_steps=2, initial_wake="steady")

    assert _mean_te_panel_length(ac, st, 8) == pytest.approx(res.dx_w, rel=1e-12)
    n_steps = 2
    kw = dict(n_steps=n_steps, t_end_s=None, dt_s=None)
    work_steady = _time_march_work(ac, st, cond, initial_wake="steady", **kw)
    work_impulsive = _time_march_work(ac, st, cond, initial_wake="impulsive", **kw)
    lat = build_lattice(ac, st, collocation="vlm", n_chord=8, chord_spacing="cosine")
    n_strips = int(lat.n_strips)
    n_bound = n_strips * 8
    # The starting wake adds its n0 rows to every step and once at the start,
    # and the fixed work of the steady start (no control, free air).
    n0 = int(res.n_initial_wake)
    extra = (_TIME_MARCH_PAIRS_PER_RING * n_bound * n_strips * n0 * (n_steps + 1)
             + _TIME_MARCH_STEADY_START_PAIRS * n_bound**2)
    assert work_steady - work_impulsive == pytest.approx(extra, abs=2.0)


# ---------------------------------------------------------------------------
# 8. GPU parity of a "steady" run (marked gpu)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("h_ground", [None, 0.5])
def test_gpu_steady_initial_wake_parity(gpu_device, precision, h_ground):
    """GPU steady-start time_response and free_flight match CPU in free air and at h/c = 0.5."""
    ac = _flapped_wing(n_panels=4, deflection_deg=0.0, ref_x=0.0)
    cond = vt.FlightCondition(V_inf=25.0, rho=1.225, alpha=math.radians(3.0), h=h_ground)
    st = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=4, chord_spacing="uniform")
    tol = GPU_TOL[precision]

    gust = one_minus_cosine(amplitude=1.5, length=3.0, direction="vertical", x_front=-0.5)
    motion = {"pitch": lambda t: math.radians(1.5) * math.sin(10.0 * t)}
    controls = {"flap": lambda t: math.radians(2.0) + math.radians(3.0) * math.sin(10.0 * t)}

    gpu.set_device("cpu")
    tr_cpu = vt.time_response(
        ac,
        cond,
        st,
        n_steps=6,
        motion=motion,
        controls=controls,
        gust=gust,
        initial_wake="steady",
        initial_wake_length=12.0,
        store="strengths",
    )
    ff_cpu = vt.free_flight(
        ac,
        cond,
        st,
        mass=80.0,
        inertia=np.diag([16.0, 24.0, 36.0]),
        dofs=("z", "pitch"),
        n_steps=5,
        initial_wake="steady",
        initial_wake_length=12.0,
        store="strengths",
    )

    gpu.set_device("gpu")
    gpu.set_precision(precision)
    tr_gpu = vt.time_response(
        ac,
        cond,
        st,
        n_steps=6,
        motion=motion,
        controls=controls,
        gust=gust,
        initial_wake="steady",
        initial_wake_length=12.0,
        store="strengths",
    )
    ff_gpu = vt.free_flight(
        ac,
        cond,
        st,
        mass=80.0,
        inertia=np.diag([16.0, 24.0, 36.0]),
        dofs=("z", "pitch"),
        n_steps=5,
        initial_wake="steady",
        initial_wake_length=12.0,
        store="strengths",
    )

    assert tr_gpu.device == "gpu" and tr_gpu.precision == precision
    assert ff_gpu.device == "gpu" and ff_gpu.precision == precision
    assert tr_gpu.n_initial_wake == tr_cpu.n_initial_wake
    assert ff_gpu.n_initial_wake == ff_cpu.n_initial_wake

    for attr in ("CL", "CD", "Cm", "gamma_bound", "gamma_wake"):
        got = np.asarray(getattr(tr_gpu, attr))
        ref = np.asarray(getattr(tr_cpu, attr))
        scale = max(float(np.max(np.abs(ref))), 1.0)
        assert float(np.max(np.abs(got - ref))) <= tol * scale, f"time_response {attr} mismatch"

    for attr in ("z", "pitch", "CL", "Cm", "gamma_bound", "gamma_wake"):
        got = np.asarray(getattr(ff_gpu, attr))
        ref = np.asarray(getattr(ff_cpu, attr))
        scale = max(float(np.max(np.abs(ref))), 1.0)
        assert float(np.max(np.abs(got - ref))) <= tol * scale, f"free_flight {attr} mismatch"


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("h_ground", [None, 0.5])
def test_gpu_offset_steady_start_without_gust_matches_cpu(gpu_device, precision, h_ground):
    """The GPU march of an offset steady start without a gust matches the CPU march.

    This path joins the first shed row to the steady wake, and the CPU and
    GPU must do it in the same way.
    """
    ac = _rect_wing(semi_span=3.0, chord=1.0, n_panels=4, ref_x=0.0)
    cond = vt.FlightCondition(V_inf=25.0, rho=1.225, alpha=math.radians(4.0), h=h_ground)
    st = vt.SolverSettings(solver_type="vlm", n_panels=4, n_chord=4, chord_spacing="uniform")
    motion = {
        "pitch": lambda t: math.radians(2.0) + math.radians(1.0) * math.sin(8.0 * t),
        "z": lambda t: 0.05,
    }
    kw = dict(n_steps=8, motion=motion, initial_wake="steady", initial_wake_length=12.0, store="strengths")
    tol = GPU_TOL[precision]

    gpu.set_device("cpu")
    r_cpu = vt.time_response(ac, cond, st, **kw)
    gpu.set_device("gpu")
    gpu.set_precision(precision)
    r_gpu = vt.time_response(ac, cond, st, **kw)

    assert r_gpu.device == "gpu" and r_gpu.precision == precision
    for attr in ("CL", "CD", "Cm", "gamma_bound", "gamma_wake"):
        got = np.asarray(getattr(r_gpu, attr))
        ref = np.asarray(getattr(r_cpu, attr))
        scale = max(float(np.max(np.abs(ref))), 1.0)
        assert float(np.max(np.abs(got - ref))) <= tol * scale, f"{attr} mismatch"
