"""Strip profile forces and trim in the time-domain ring solver."""

from __future__ import annotations

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero.drag_speed import speed_ratio
from ventorum.aero.system import freestream_direction, ground_normal, lift_direction, side_direction
from ventorum.core.errors import InputError

_SETTINGS = vt.SolverSettings(n_panels=4, n_chord=4, spacing="uniform", chord_spacing="uniform")
_BODY = dict(mass=80.0, inertia=np.diag([16.0, 24.0, 36.0]), cg=np.array([0.12, 0.0, -0.15]))
_COEFFS = ("CL", "CD", "CY", "Cl", "Cm", "Cn")


def _wing(*, table=False, shape=None):
    """Build a rectangular wing with a moment reference off the symmetry plane."""
    if table:
        alpha = np.linspace(-0.4, 0.4, 17)
        foil = vt.TabulatedAirfoil(
            alpha=alpha, Cl_data=2 * np.pi * alpha, Cd_data=0.01 + 0.15 * alpha**2,
            Cm_data=-0.02 + 0.03 * alpha,
        )
    else:
        foil = vt.LinearAirfoil(Cd0=0.015, Cm0=-0.02)
    wing = vt.LiftingSurface(
        semi_span=3.0,
        sections=[vt.WingSection(y, 1.0, airfoil=foil, shape=shape) for y in (0.0, 1.0)],
    )
    return vt.Aircraft(surfaces=[wing], ref_point=np.array([-0.1, 0.2, 0.25]))


def _gust(points, t):
    """Return a spatially varying gust [m/s] at points [m] and time [s]."""
    x, y, z = points.T
    return np.column_stack((1.0 + 0.4 * y, 0.3 + z, 0.7 + 0.2 * x + t))


@pytest.mark.parametrize("height", [None, 0.8])
def test_moving_strip_drag_uses_local_onset_and_circulation(height):
    """Reconstruct the strip forces [N] and moments [N m] from the last ring solution."""
    ac = _wing(table=True)
    cond = vt.FlightCondition(V_inf=20.0, alpha=0.0, h=height)
    motion = {"pitch": lambda t: 0.07 + 0.4 * t, "x": lambda t: -2.0 * t, "z": lambda t: 0.5 * t}
    kw = dict(motion=motion, gust=_gust, n_steps=3, store="strengths")
    off = vt.time_response(ac, cond, _SETTINGS, **kw)
    on = vt.time_response(ac, cond, _SETTINGS, profile_drag=True, **kw)
    for key in ("gamma_bound", "gamma_wake", "wake_corners"):
        np.testing.assert_array_equal(getattr(on, key), getattr(off, key))

    lattice = on.base.details["lattice"]
    t = on.time[-1]
    theta = motion["pitch"](t)
    c, s = np.cos(theta), np.sin(theta)
    rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    arm = (lattice.qc_mid - ac.ref_point) @ rotation.T
    velocity = np.array([-2.0, 0.0, 0.5])
    points = ac.ref_point + velocity * t + arm
    onset = np.array([cond.V_inf, 0, 0]) + _gust(points, t) - velocity - np.cross([0, 0.4, 0], arm)
    speed = np.linalg.norm(onset, axis=1)
    gamma = off.gamma_bound.reshape(-1, lattice.n_chord)[:, -1]
    alpha = lattice.alpha_L0 + 2 * gamma / (lattice.a0 * speed * lattice.chord)
    cd = ac.surfaces[0].sections[0].airfoil.Cd(alpha)
    area = lattice.width * lattice.chord
    forces = (0.5 * cond.rho * speed * area * cd)[:, None] * onset
    q = 0.5 * cond.rho * cond.V_inf**2
    fx, fy, fz = forces.sum(axis=0) / (q * on.S_ref)
    mx, my, mz = np.cross(arm, forces).sum(axis=0) / (q * on.S_ref)
    expected = [fz, fx, fy, -mx / on.b_ref, my / on.c_ref, -mz / on.b_ref]
    actual = [getattr(on, key)[-1] - getattr(off, key)[-1] for key in _COEFFS]
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-13)
    np.testing.assert_allclose(on.strip_cl[-1] - off.strip_cl[-1], forces[:, 2] / (q * area),
                               rtol=1e-10, atol=1e-13)


@pytest.mark.parametrize("height", [None, 0.8])
def test_profile_drag_in_sideslip_with_roll_yaw_and_translation(height):
    """Check wind-axis forces [N] and body moments [N m] in a gust."""
    ac = _wing(table=True)
    cond = vt.FlightCondition(V_inf=20.0, alpha=0.08, beta=-0.06, h=height)
    dt = 0.0125
    time = dt * np.arange(4)
    roll_rate, yaw_rate = 0.35, -0.25  # rad/s
    motion = dict(roll=0.05 + roll_rate * time, yaw=-0.09 + yaw_rate * time,
                  x=-2.0 * time, y=0.8 * time, z=0.5 * time)
    kw = dict(motion=motion, gust=_gust, n_steps=3, dt=dt, store="strengths")
    off = vt.time_response(ac, cond, _SETTINGS, **kw)
    on = vt.time_response(ac, cond, _SETTINGS, profile_drag=True, **kw)
    for key in ("gamma_bound", "gamma_wake", "wake_corners"):
        np.testing.assert_array_equal(getattr(on, key), getattr(off, key))

    # Translation follows the mean wind. Roll acts about the yawed forward axis.
    aft = freestream_direction(cond.alpha, cond.beta)
    lift = lift_direction(cond.alpha)
    right = side_direction(cond.alpha, cond.beta)
    velocity = -2.0 * aft + 0.8 * right + 0.5 * lift
    roll, yaw = motion["roll"][-1], motion["yaw"][-1]
    cr, sr = np.cos(roll), np.sin(roll)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, sr], [0, -sr, cr]])
    rz = np.array([[cy, sy, 0], [-sy, cy, 0], [0, 0, 1]])
    omega = -roll_rate * rz[:, 0] - np.array([0, 0, yaw_rate])
    lattice = off.base.details["lattice"]
    arm = (lattice.qc_mid - ac.ref_point) @ (rz @ rx).T
    points = ac.ref_point + velocity * time[-1] + arm
    onset = cond.V_inf * aft + _gust(points, time[-1]) - velocity - np.cross(omega, arm)

    speed = np.linalg.norm(onset, axis=1)
    gamma = off.gamma_bound.reshape(-1, lattice.n_chord)[:, -1]
    alpha = lattice.alpha_L0 + 2 * gamma / (lattice.a0 * speed * lattice.chord)
    cd = ac.surfaces[0].sections[0].airfoil.Cd(alpha)
    area = lattice.width * lattice.chord
    # The profile drag takes the speed |W| / |U| of the steady state on each strip.
    ratio = speed_ratio(off.base)
    assert np.all(np.abs(ratio - 1.0) < 0.05) and np.any(ratio != 1.0)
    forces = (0.5 * cond.rho * speed * ratio**2 * area * cd)[:, None] * onset
    q = 0.5 * cond.rho * cond.V_inf**2
    force = forces.sum(axis=0) / (q * on.S_ref)
    mx, my, mz = np.cross(arm, forces).sum(axis=0) / (q * on.S_ref)
    expected = [force @ lift, force @ aft, force @ right, -mx / on.b_ref, my / on.c_ref, -mz / on.b_ref]
    actual = [getattr(on, key)[-1] - getattr(off, key)[-1] for key in _COEFFS]
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(on.strip_cl[-1] - off.strip_cl[-1], forces @ lift / (q * area),
                               rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("wake", ["impulsive", "steady"])
@pytest.mark.parametrize("height", [None, 0.8])
def test_profile_trim_is_independent_of_reference(wake, height):
    """Move the moment reference [m] at fixed CG and fixed ground plane."""
    ac = _wing(table=True)
    kw = dict(**_BODY, dofs=(), n_steps=1, profile_drag=True, initial_wake=wake)
    runs = []
    alpha, beta = 0.07, 0.03
    for rp in (_BODY["cg"], np.array([-0.5, 0.3, 0.2])):
        ac.ref_point = rp
        h = None if height is None else height + (rp - _BODY["cg"]) @ ground_normal(alpha, beta)
        cond = vt.FlightCondition(V_inf=20.0, alpha=alpha, beta=beta, h=h)
        run = vt.free_flight(ac, cond, _SETTINGS, **kw)
        runs.append(run)
        if wake == "impulsive":
            tot = run.base.totals
            assert tot.CDp > 0.0
            qS = 0.5 * cond.rho * cond.V_inf**2 * run.S_ref
            lift = lift_direction(alpha)
            force = qS * (tot.CD_total * freestream_direction(alpha, beta)
                          + tot.CY * side_direction(alpha, beta) + tot.CL * lift)
            weight = _BODY["mass"] * 9.80665 * (lift if h is None else ground_normal(alpha, beta))
            np.testing.assert_allclose(run.steady_force_imbalance_body, force - weight, atol=1e-10, rtol=1e-12)
            if np.array_equal(rp, _BODY["cg"]):
                moment = qS * np.array([-tot.Cl * run.b_ref, tot.Cm * run.c_ref, -tot.Cn * run.b_ref])
                np.testing.assert_allclose(run.steady_moment_imbalance_body, moment, atol=1e-10, rtol=1e-12)
    for key in ("steady_force_imbalance_body", "steady_moment_imbalance_body"):
        np.testing.assert_allclose(getattr(runs[0], key), getattr(runs[1], key), rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize("height", [None, 0.8])
def test_profile_trim_cancels_step_zero(height):
    """Use a gust-free probe to trim the coupled equations at t = 0 s."""
    args = (_wing(), vt.FlightCondition(V_inf=20.0, alpha=0.07, h=height), _SETTINGS)
    kw = dict(**_BODY, n_steps=2, initial_wake="steady", profile_drag=True)
    probe = vt.free_flight(*args, dofs=(), **kw)
    disturbed = vt.free_flight(*args, dofs=(), gust=_gust, **kw)
    for key in ("steady_force_imbalance_body", "steady_moment_imbalance_body"):
        np.testing.assert_allclose(getattr(disturbed, key), getattr(probe, key), rtol=1e-12, atol=1e-10)
    thrust = (-probe.steady_force_imbalance_body, -probe.steady_moment_imbalance_body)
    run = vt.free_flight(*args, thrust=lambda t: thrust, **kw)
    np.testing.assert_allclose(run.initial_force_imbalance_body, 0, atol=1e-10)
    np.testing.assert_allclose(run.initial_moment_imbalance_body, 0, atol=1e-10)
    assert run.CD[0] == pytest.approx(probe.CD[0], abs=1e-13)


@pytest.mark.parametrize("height", [None, 0.8])
def test_steady_total_drag_and_moments(height):
    """Zero circulation isolates the polar loads from finite-wake and induced drag errors."""
    cond = vt.FlightCondition(V_inf=20.0, alpha=0.0, h=height)
    run = vt.time_response(_wing(), cond, _SETTINGS, n_steps=2, profile_drag=True, initial_wake="steady")
    tot = run.base.totals
    assert tot.CD_total > 0.0
    np.testing.assert_allclose(run.CD, tot.CD_total, atol=1e-14, rtol=1e-12)
    for key in ("Cl", "Cm", "Cn"):
        np.testing.assert_allclose(getattr(run, key), getattr(tot, key), atol=1e-14, rtol=1e-12)


@pytest.mark.parametrize("height", [None, 0.8])
def test_loaded_steady_limit(height):
    """Check the loaded limit and isolate the profile increment with a 50 chord wake."""
    args = (_wing(table=True), vt.FlightCondition(V_inf=20.0, alpha=0.05, h=height), _SETTINGS)
    kw = dict(n_steps=1, initial_wake="steady", initial_wake_length=50.0)
    on = vt.time_response(*args, profile_drag=True, **kw)
    off = vt.time_response(*args, **kw)
    tot = on.base.totals
    # The ring force is near-field. CD_total uses the Trefftz plane.
    # Use the finite-wake bound of test_unsteady_timedomain for the full loads.
    np.testing.assert_allclose(on.CD, tot.CD_total, rtol=0, atol=5e-4)
    for key in ("Cl", "Cm", "Cn"):
        np.testing.assert_allclose(getattr(on, key), getattr(tot, key), rtol=0, atol=5e-4)
    np.testing.assert_allclose(on.CD - off.CD, tot.CDp, rtol=5e-4, atol=1e-14)


def test_geometric_camber_keeps_profile_drag():
    """The geometric camber mask applies only to the pitch couple."""
    args = (_wing(shape="2412"), vt.FlightCondition(V_inf=20.0, alpha=0.0), _SETTINGS)
    off, on = vt.time_response_batch(*args, cases=[{}, {"profile_drag": True}], n_steps=2, n_jobs=1)
    np.testing.assert_allclose(on.CD - off.CD, on.base.totals.CDp, rtol=1e-12)
    np.testing.assert_allclose(on.Cm - off.Cm, -0.25 * on.base.totals.CDp, atol=1e-13)


def test_changed_control_trim_matches_built_deflection():
    """Use the commanded flap angle [rad] for the steady polar load in a mixed batch."""
    ac = _wing(table=True)
    ac.surfaces[0].controls = [vt.ControlSurface("flap", 0.0, 1.0, 0.75, 0.0)]
    cond = vt.FlightCondition(V_inf=20.0, alpha=0.05)
    angle = 0.04
    case = dict(dofs=(), controls={"flap": lambda t: angle})
    off, on = vt.free_flight_batch(
        ac, cond, _SETTINGS, **_BODY, cases=[case, {**case, "profile_drag": True}], n_jobs=1, n_steps=1,
    )
    ac.surfaces[0].controls[0].deflection = angle
    built = vt.free_flight(ac, cond, _SETTINGS, **_BODY, dofs=(), n_steps=1, profile_drag=True)
    assert built.base.totals.CDp != pytest.approx(on.base.totals.CDp)
    for key in ("steady_force_imbalance_body", "steady_moment_imbalance_body"):
        np.testing.assert_allclose(getattr(on, key), getattr(built, key), rtol=1e-12, atol=1e-10)
        assert not np.allclose(getattr(off, key), getattr(on, key))


def test_indicial_drag_moment_about_offset_reference():
    """The unit incidence step turns the steady profile force about the reference."""
    ac = _wing()
    cond = vt.FlightCondition(V_inf=20.0, alpha=0.0, h=0.8)
    kw = dict(kind="alpha", s_end=1.0)
    off = vt.indicial_response(ac, cond, _SETTINGS, **kw)
    on = vt.indicial_response(ac, cond, _SETTINGS, profile_drag=True, **kw)
    cd = on.base.totals.CDp
    dx = 0.25 - ac.ref_point[0]
    # Near the ground, the image of the bound vortex slows the strips more as the lift grows, so the profile
    # drag also changes with the incidence. The force acts in the wing plane, below the reference point.
    dcd = on.steady["CD"] - off.steady["CD"]
    assert dcd < 0.0
    assert on.steady["Cm"] - off.steady["Cm"] == pytest.approx(-(dx * cd + ac.ref_point[2] * dcd) / on.c_ref, rel=1e-8)
    assert on.steady["Cl"] - off.steady["Cl"] == pytest.approx(ac.ref_point[1] * cd / on.b_ref, rel=1e-8)


def test_off_keeps_results_and_rejects_non_boolean():
    """The default and explicit off give identical histories, imbalances and wake arrays."""
    args = (_wing(table=True), vt.FlightCondition(V_inf=20.0, alpha=0.05), _SETTINGS)
    for solve, kw in (
        (vt.time_response, dict(n_steps=3, gust=_gust, store="strengths")),
        (vt.free_flight, dict(**_BODY, n_steps=3, dofs=("z", "pitch"), store="strengths")),
        (vt.indicial_response, dict(kind="alpha", s_end=1.0)),
    ):
        default = solve(*args, **kw)
        off = solve(*args, profile_drag=False, **kw)
        assert default.to_dict() == off.to_dict()
        for key, data in vars(default).items():
            if isinstance(data, np.ndarray):
                assert data.tobytes() == getattr(off, key).tobytes()
        with pytest.raises(InputError, match="profile_drag"):
            solve(*args, profile_drag="false", **kw)
    for batch, kw in ((vt.time_response_batch, {}), (vt.free_flight_batch, _BODY)):
        with pytest.raises(InputError, match=r"cases\[1\].*profile_drag"):
            batch(*args, cases=[{}, {"profile_drag": [False, True]}], n_steps=1, n_jobs=1, **kw)


@pytest.mark.gpu
@pytest.mark.parametrize("precision,tol", [("float64", 1e-11), ("float32", 2e-5)])
def test_profile_drag_gpu_matches_cpu(precision, tol):
    """Compare moving strips and a coupled flight in ground effect with a gust."""
    if not gpu.available():
        pytest.skip("CUDA is not available")
    previous, old_precision = gpu.get_device(), gpu._precision
    args = (_wing(table=True), vt.FlightCondition(V_inf=20.0, alpha=0.05, h=0.8), _SETTINGS)
    kw = dict(n_steps=3, profile_drag=True, gust=_gust, initial_wake="steady", initial_wake_length=3.0)
    try:
        gpu.set_precision(precision)
        runs = []
        for device in ("cpu", "gpu"):
            gpu.set_device(device)
            prescribed = vt.time_response(*args, motion={"pitch": lambda t: 0.1 * t}, **kw)
            coupled = vt.free_flight(*args, **_BODY, dofs=("z", "pitch"), **kw)
            assert prescribed.device == coupled.device == device
            runs.append((prescribed, coupled))
        for cpu, cuda in zip(*runs, strict=True):
            for key in (*_COEFFS, "strip_cl", "pitch", "z"):
                np.testing.assert_allclose(getattr(cuda, key), getattr(cpu, key), rtol=tol, atol=tol)
    finally:
        gpu.release()
        gpu.set_device(previous)
        gpu.set_precision(old_precision)
