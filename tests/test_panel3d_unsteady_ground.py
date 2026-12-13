"""Gusts and flat ground in the prescribed-wake panel march."""

import numpy as np
import pytest
from test_panel3d_unsteady import _coeffs, _march, _roundoff, _wing
from test_time_response import _kussner_exact_2d, _kussner_sears_sparks

import ventorum as vt
from ventorum.aero.system import GroundPlane, freestream_direction, lift_direction, side_direction
from ventorum.core.errors import GroundStrikeError, InputError
from ventorum.geometry.lattice import build_lattice
from ventorum.panel3d.images import ground_plane_parameters, standardize_panel_corners
from ventorum.panel3d.kernels import doublet_potential, influence_matrices
from ventorum.panel3d.post import surface_gradient
from ventorum.panel3d.unsteady import _PanelStepper
from ventorum.unsteady.timedomain import _angular_velocity_321, _grid_rates, _rotation_matrix_321, _solve_time_rings


def _ground(ac, cond):
    return GroundPlane(*ground_plane_parameters(cond, ac.ref_point))


def _row(edge, back):
    return np.stack((edge[:, 0], back[:, 0], back[:, 1], edge[:, 1]), axis=1)


def test_six_axis_ground_matches_two_free_air_aircraft():
    """Solve for both aircraft and both wakes independently at h/c = 0.5."""
    ac = _wing(section="0012", n_span=4)
    cond = vt.FlightCondition(V_inf=13, alpha=0.06, beta=0.04, phi=0.03, h=0.5)
    plane = _ground(ac, cond)
    march = _march(ac, cond, 6, ground=plane)
    solver = march.solver
    rp, wake = ac.ref_point, solver.wake
    n = len(solver.centroids)
    up = np.r_[wake.wake_up, wake.wake_up + n]
    lo = np.r_[wake.wake_lo, wake.wake_lo + n]
    edge = np.stack((wake.p_left, wake.p_right), axis=1)

    def pair(panels):
        image = plane.reflect_points(panels)[:, [0, 3, 2, 1]]
        return np.vstack((panels, standardize_panel_corners(image)))

    direction = freestream_direction(cond.alpha, cond.beta)
    axes = np.array([direction, np.cross(plane.normal, direction), plane.normal])
    wind = np.array([lift_direction(cond.alpha), direction, side_direction(cond.alpha, cond.beta)])
    trans, rates = np.array([0.3, 0.1, -0.5]), np.array([0.15, 0.7, -0.28])
    drift = cond.V_inf * march.dt * direction
    history, rows, jumps = [], [], []
    previous = shed = None
    max_error = 0.0
    for step in range(6):
        t = step * march.dt
        rot = _rotation_matrix_321(*(t * rates))
        omega = _angular_velocity_321(*(t * rates[1:]), *rates)
        pivot = rp + t * trans @ axes
        arms = (solver.centroids - rp) @ rot.T
        x = pivot + arms
        points = np.vstack((x, plane.reflect_points(x)))
        normals = solver.normals @ rot.T
        onset = cond.V_inf * direction - trans @ axes - np.cross(omega, arms)
        sigma = -np.sum(np.vstack((onset, plane.reflect_directions(onset)))
                        * np.vstack((normals, plane.reflect_directions(normals))), axis=1)
        body = pair(pivot + (solver.body_verts - rp) @ rot.T)
        b, matrix = influence_matrices(points, body, far_ratio=solver.far_ratio)
        rhs = -b @ sigma
        te = pivot + (edge - rp) @ rot.T
        for row in rows:
            row += drift
        if previous is not None:
            line = 0.75 * te + 0.25 * (previous + drift)
            if shed is not None:
                rows.append(_row(line, shed + drift))
                jumps.append(history[-1][up] - history[-1][lo])
            for row, jump in zip(rows, jumps):
                rhs -= doublet_potential(points, pair(row), far_ratio=solver.far_ratio) @ jump
            d = doublet_potential(points, pair(_row(te, line)), far_ratio=solver.far_ratio)
            matrix[:, up] += d
            matrix[:, lo] -= d
            shed = line
        previous = te
        mu = np.linalg.solve(matrix, rhs)
        history.append(mu)
        derivative = np.zeros(n)
        if step == 1:
            derivative = (mu[:n] - history[0][:n]) / march.dt
        elif step > 1:
            derivative = (3 * mu[:n] - 4 * history[-2][:n] + history[-3][:n]) / (2 * march.dt)
        velocity = onset + sigma[:n, None] * normals - surface_gradient(solver._grad_op, mu[:n]) @ rot.T
        cp = (np.sum(onset**2 - velocity**2, axis=1) + 2 * derivative) / cond.V_inf**2
        forces = -(cp * solver.areas / ac.S_ref)[:, None] * normals
        moment = np.cross((solver._moment_points - rp) @ rot.T, forces).sum(axis=0)
        coeff = np.r_[wind @ forces.sum(axis=0), moment / [-ac.b_ref, ac.c_ref, -ac.b_ref]]

        names = ("x", "y", "z", "roll", "pitch", "yaw")
        motion = dict(zip(names, t * np.r_[trans, rates]))
        motion.update(zip([name + "_dot" for name in names], np.r_[trans, rates]))
        result = march.advance(**motion)
        _roundoff(result.sigma, sigma[:n])
        _roundoff(result.mu, mu[:n])
        _roundoff(result.mu, mu[n:])
        _roundoff(result.mu_w, mu[wake.wake_up] - mu[wake.wake_lo])
        _roundoff(result.cp, cp)
        _roundoff(_coeffs(result), coeff)
        for actual, ref in [(result.mu, mu[:n]), (result.cp, cp), (_coeffs(result), coeff)]:
            max_error = max(max_error, np.max(abs(actual - ref)) / np.max(abs(ref)))
    print("Six-axis mirror, maximum relative error in mu, Cp and loads", max_error)
    assert solver.factorization_count == march.step


@pytest.mark.parametrize("half", [False, True])
def test_ground_steady_sheet_and_refactorization(half):
    """Hold the mean solution, move parallel to the ground, then change height and pitch."""
    ac = _wing(section="2412", tip=0.6)
    cond = vt.FlightCondition(V_inf=10, alpha=0.05, h=0.5)
    march = _march(ac, cond, 8, ground=_ground(ac, cond), longitudinal=half,
                   initial_wake="steady", wake_alignment="body")
    solver = march.solver
    assert solver.mesh.half == half
    first = march.advance()
    for _ in range(3):
        _roundoff(march.advance().cp, first.cp)
    march.advance(x=0.01, x_dot=0.1)
    assert solver.factorization_count == 1
    march.advance(z=-0.03)
    march.advance(z=-0.03, pitch=0.03)
    assert solver.factorization_count == 3
    ref = solver.solve(cond)
    for name in ("mu", "sigma", "velocity", "cp", "mu_w"):
        _roundoff(getattr(first, name), getattr(ref, name))
    _roundoff(_coeffs(first), [ref.CL, ref.CD_pressure, ref.CY, ref.Cl, ref.Cm, ref.Cn])


@pytest.mark.parametrize("height", [None, 0.5])
def test_folded_gust_and_moving_wake_match_full_mesh(height):
    ac = _wing(section="2412", n_span=6, tip=0.7)
    cond = vt.FlightCondition(V_inf=10, alpha=0.04, h=height)
    ground = None if height is None else _ground(ac, cond)
    gust = vt.one_minus_cosine(0.6, 1.5, x_front=1.2)
    full, half = [_march(ac, cond, 6, ground=ground, longitudinal=h, gust=gust,
                         initial_wake="steady", backend=b) for h, b in [(False, "numpy"), (True, "numba")]]
    assert len(half.solver.centroids) * 2 == len(full.solver.centroids)
    assert half.dt == pytest.approx(full.dt)
    for i in range(6):
        kw = dict(pitch=0.003 * i, z=-0.004 * i, z_dot=-0.004 / full.dt, pitch_dot=0.003 / full.dt)
        a, b = full.advance(**kw), half.advance(**kw)
        _roundoff(_coeffs(b), _coeffs(a))
        _roundoff(b.strip_cl, a.strip_cl)
        _roundoff(b.gust_ref, a.gust_ref)


def test_ground_strike_before_advancing_and_invalid_symmetry():
    ac = _wing(section="0012")
    cond = vt.FlightCondition(V_inf=10, alpha=0, h=0.5)
    plane = _ground(ac, cond)
    march = _march(ac, cond, 6, ground=plane)
    march.advance()
    for move in (dict(z=-0.46), dict(roll=0.2)):
        with pytest.raises(GroundStrikeError, match="ground"):
            march.advance(**move)
    assert march.step == 1

    # A wind profile can have a domain limited to positive heights.
    def field(points, t):
        assert np.all(plane.height(points) > 0)
        return np.zeros_like(points)

    with pytest.raises(GroundStrikeError, match="ground"):
        _march(ac, cond, 6, ground=plane, gust=field).advance(z=-0.6)
    fresh, retry = [_march(ac, cond, 6, ground=plane, initial_wake="steady") for _ in range(2)]
    with pytest.raises(GroundStrikeError, match="ground"):
        retry.advance(z=-0.6)
    for pitch in (0.0, 0.02):
        _roundoff(retry.advance(pitch=pitch).cp, fresh.advance(pitch=pitch).cp)
    half = _march(ac, cond, 6, longitudinal=True, ground=plane)
    with pytest.raises(InputError, match="full"):
        half.advance(yaw_dot=0.1)
    with pytest.raises(InputError, match="full"):
        _march(ac, cond, 6, longitudinal=True, ground=plane, gust=vt.sharp_edged(1, "side", 2)).advance()
    with pytest.raises(InputError, match="full"):
        _march(ac, cond, 6, longitudinal=True, ground=plane, uniform_gust=lambda t: [0, 0.1, 0]).advance()
    cond.beta = 0.04
    assert not _march(ac, cond, 6, ground=_ground(ac, cond), longitudinal=True).solver.mesh.half
    with pytest.raises(InputError, match="full"):
        _PanelStepper(half.solver, cond, dt=half.dt, ground=_ground(ac, cond), strip_area=half.strip_area)


def test_longitudinal_default_pivot_and_asymmetric_controls():
    ac = _wing(n_span=4, section="0012")
    ac.ref_point = None
    cond = vt.FlightCondition(V_inf=10, alpha=0.03, h=0.5)
    plane = _ground(ac, cond)
    full, half = [_march(ac, cond, 6, longitudinal=h, ground=plane) for h in (False, True)]
    assert half.solver.mesh.half
    for _ in range(4):
        _roundoff(_coeffs(half.advance()), _coeffs(full.advance()))
    assert half.solver.factorization_count == 1
    ac.surfaces[0].controls = [vt.ControlSurface(eta_start=0.2, eta_end=0.7, deflection=0.05, symmetric=False)]
    assert not _march(ac, cond, 6, longitudinal=True, ground=plane).solver.mesh.half
    cond.q = 0.03
    with pytest.raises(InputError, match="rates"):
        _march(ac, cond, 6, ground=plane)


def test_explicit_ground_at_an_angle_to_the_stream():
    """A shift along the stream changes the gap above an explicit horizontal plane."""
    ac = _wing(n_span=4)
    cond = vt.FlightCondition(V_inf=10, alpha=0.05)
    plane = GroundPlane(np.array([0., 0., 1.]), -0.5)
    march = _march(ac, cond, 6, ground=plane, initial_wake="steady")
    first = march.advance()
    _roundoff(first.mu, march.solver.solve(cond, ground=plane).mu)
    with pytest.raises(GroundStrikeError):
        march.advance(x=-11)


def test_spatial_gust_at_moved_points_and_rk4_wake():
    """An affine field in x [m] has a known fourth-order RK step."""
    ac = _wing(n_span=4)
    cond = vt.FlightCondition(V_inf=10, alpha=0)
    rate = 3.0

    def gust(p, t):
        return np.column_stack((rate * p[:, 0], np.zeros(len(p)), 0.1 * p[:, 1]))

    march = _march(ac, cond, 6, gust=gust)
    solver = march.solver
    rot = _rotation_matrix_321(0, 0.03, 0)
    pivot = ac.ref_point + [0.1, 0, -0.01]
    points = pivot + (solver.centroids - ac.ref_point) @ rot.T
    onset = (gust(points, 0.0) + [cond.V_inf, 0, 0]) @ rot
    params = dict(x=0.1, z=-0.01, pitch=0.03)
    loads = march.advance(**params)
    _roundoff(loads.gust_ref, gust(pivot[None, :], 0)[0])
    _roundoff(loads.sigma, -np.sum(onset * solver.normals, axis=1))
    b, c = influence_matrices(solver.centroids, solver.body_verts, far_ratio=solver.far_ratio)
    _roundoff(loads.mu, np.linalg.solve(c, -b @ loads.sigma))
    _roundoff(loads.cp, np.sum(onset**2 - loads.velocity**2, axis=1) / cond.V_inf**2)
    edge = pivot + (march._te - ac.ref_point) @ rot.T
    u = rate * march.dt
    gain = u + u**2 / 2 + u**3 / 6 + u**4 / 24
    x1 = edge[:, :, 0] + 0.25 * gain * (edge[:, :, 0] + cond.V_inf / rate)
    march.advance(**params)
    march.advance(**params)
    back = x1 + gain * (x1 + cond.V_inf / rate)
    _roundoff(np.sort(march._rows[-1][:, :, 0] + ac.ref_point[0], axis=1), np.sort(np.column_stack((x1, back)), axis=1))
    march.advance(**params)
    older = back + gain * (back + cond.V_inf / rate)
    _roundoff(np.sort(march._rows[0][:, :, 0] + ac.ref_point[0], axis=1), np.sort(np.column_stack((back, older)), axis=1))


@pytest.mark.parametrize("height", [None, 0.5])
def test_uniform_field_matches_uniform_callback(height):
    ac = _wing(section="2412")
    cond = vt.FlightCondition(V_inf=10, alpha=0, h=height)
    ground = None if height is None else _ground(ac, cond)

    def uniform(t):
        return np.array([1 + t**2, 0, -0.6])

    kw = dict(ground=ground, initial_wake="steady")
    a = _march(ac, cond, 6, gust=lambda p, t: np.broadcast_to(uniform(t), p.shape), **kw)
    b = _march(ac, cond, 6, uniform_gust=uniform, **kw)
    for _ in range(5):
        left, right = a.advance(), b.advance()
        _roundoff(left.mu, right.mu)
        _roundoff(left.cp, right.cp)
        _roundoff(_coeffs(left), _coeffs(right))
        if ground is not None:
            _roundoff(a._previous_shed[:, :, 2], a._te[:, :, 2])
            for row in a._rows:
                assert np.all(ground.height(row + ac.ref_point) > 0)


def test_invalid_field_and_zero_gust():
    ac = _wing(section="2412")
    cond = vt.FlightCondition(V_inf=10, alpha=0)
    with pytest.raises(InputError, match="gust"):
        _march(ac, cond, 6, gust=lambda p, t: np.ones(3)).advance()
    with pytest.raises(InputError, match="gust"):
        _march(ac, cond, 6, gust=vt.sharp_edged(1), uniform_gust=lambda t: np.zeros(3))
    a = _march(ac, cond, 6, gust=lambda p, t: np.zeros_like(p), initial_wake="steady")
    b = _march(ac, cond, 6, initial_wake="steady")
    for _ in range(4):
        _roundoff(a.advance().cp, b.advance().cp)


def _kussner_ratio(steps, s):
    """Return the midspan lift ratio at s semichords on a 4 % thick AR 40 wing."""
    ac = _wing(ar=40, section="0004")
    cond = vt.FlightCondition(V_inf=20, alpha=0)
    amplitude = 0.02
    # Resolve the last step at the trailing edge with four columns.
    # A uniform mesh samples the same number of columns in each step.
    kw = dict(longitudinal=True, dt=1 / (steps * cond.V_inf))
    march = _march(ac, cond, 4 * steps, "uniform", gust=vt.sharp_edged(amplitude), **kw)
    # Subtract the unforced pressure sum on the same thick wing.
    still = _march(ac, cond, 4 * steps, "uniform", gust=vt.sharp_edged(0), **kw)
    baseline = still.advance().strip_cl[3]
    index = np.round(s * steps / 2).astype(int)
    lift = np.array([march.advance().strip_cl[3] for _ in range(index[-1] + 1)]) - baseline
    assert abs(lift[0]) < 1e-14
    return lift[index] / (2 * np.pi * amplitude / cond.V_inf)


@pytest.mark.slow
def test_sharp_edge_kussner_midspan():
    """H. G. Kussner (1936) and W. R. Sears and B. O. Sparks (1941)."""
    s = np.array([1, 2, 2.25, 5, 10])
    coarse, ratio = _kussner_ratio(16, s), _kussner_ratio(32, s)
    exact = np.array([_kussner_exact_2d(t) for t in s])
    fit = np.array([_kussner_sears_sparks(t) for t in s])
    error, coarse_error = abs(ratio - exact), abs(coarse - exact)
    print("Kussner, panel 16 and 32 steps, Fourier, Sears-Sparks", coarse, ratio, exact, fit)
    # During passage the error must decrease when the step is halved.
    # At s = 2 the front is at the trailing edge. The panel lift has a
    # trailing-edge crossing transient there: it is above the value at
    # s = 2.25, so the curve is not monotonic at the crossing. Its error
    # converges more slowly than first order. The limits during passage
    # are measured envelopes at 32 steps, not derived bounds.
    assert np.all(error[:3] < coarse_error[:3])
    # After passage allow the thickness ratio for the thin-wing limit.
    bound = np.array([0.02, 0.06, 0.02, 0.04, 0.04])
    assert np.all(error < bound)
    assert np.all(np.diff(ratio[[0, 1]]) > 0) and np.all(np.diff(ratio[2:]) > 0)
    # Add the approximation error of the fit separately.
    keep = [0, 1, 3, 4]
    assert np.all(abs(ratio - fit)[keep] < bound[keep] + [0.041, 0.008, 0.008, 0.008])


@pytest.mark.slow
@pytest.mark.parametrize("case", ["cosine", "shear", "plunge"])
def test_thin_wing_gust_and_sink_against_time_rings(case):
    """Compare lift, strip lift and moment on coincident time grids."""
    # Cluster strips at the dihedral joint to resolve its pressure gradient.
    ns = 12 if case == "shear" else 4
    ac = _wing(ar=6, section="0004", n_span=ns)
    nc = 16
    cond = vt.FlightCondition(V_inf=10, alpha=0)
    dt = 1 / (nc * cond.V_inf)
    n_steps = 5 * nc
    travel = np.arange(n_steps + 1) / nc
    z = np.zeros_like(travel)
    gust = plane = None
    if case == "cosine":
        gust = vt.one_minus_cosine(0.25, 4)
    elif case == "shear":
        ac.surfaces[0].dihedral = np.radians(12)
        ac.surfaces[0].spacing = "cosine"
        ac.compute_reference_values()
        cond.alpha = 0.05
        gust = vt.wind_shear(vt.linear_shear(0.5, 3), time_factor=lambda t: 0.5 * (1 - np.cos(4 * np.pi * t)))
    else:
        cond.h = 0.5
        plane = _ground(ac, cond)
        # Ramp the sink rate over one chord. Then hold 4 % of V_inf.
        ramp = np.minimum(travel, 1)
        z = -0.04 * (travel - 0.5 * ramp - np.sin(np.pi * ramp) / (2 * np.pi))
    zd = _grid_rates(z, dt)
    march = _march(ac, cond, nc, ground=plane, gust=gust, longitudinal=True, initial_wake="steady", dt=dt)
    loads = [march.advance(z=h, z_dot=v) for h, v in zip(z, zd)]
    lattice = build_lattice(ac, n_chord=nc, chord_spacing="uniform")
    rings = _solve_time_rings(
        lattice, cond, S_ref=ac.S_ref, b_ref=ac.b_ref, c_ref=ac.c_ref, ref_point=ac.ref_point,
        n_steps=n_steps, dt=dt, ground=plane, gust=gust, z=z, initial_wake="steady",
        initial_wake_length=50, backend="numba",
    )
    peak = np.max(abs(rings.CL))
    assert peak > 0
    middle = np.argmin(abs(lattice.qc_mid[:, 1]))
    series = {
        "CL": (np.array([r.CL for r in loads]), rings.CL),
        "Cm": (np.array([r.Cm for r in loads]), rings.Cm),
        "strip_cl": (np.array([r.strip_cl[ns] for r in loads]), rings.strip_cl[:, middle]),
    }
    # Same thin-wing limits as harmonic motion. The two wakes have
    # different trailing-edge closures. The panel wing has finite
    # thickness. Both marches use a second-order backward difference.
    limit = {"CL": 0.12, "Cm": 0.04, "strip_cl": 0.12}
    for name, (panel, ring) in series.items():
        error = np.max(abs(panel - ring)) / peak
        print(case, name, "max difference / peak CL", error)
        assert error < limit[name]
    if case == "shear":
        # The mean lift dominates the peak. Remove the initial values to
        # check the smaller shear response too, relative to the peak change
        # in lattice lift.
        change = np.max(abs(rings.CL - rings.CL[0]))
        for name, (panel, ring) in series.items():
            error = np.max(abs(panel - panel[0] - ring + ring[0])) / change
            print("Shear, change in", name, "/ peak change in CL", error)
            assert error < limit[name]
    if case == "plunge":
        # A. O. Nuhait and D. T. Mook (1989). Repeat the sink history in
        # free air. The ground increment of lift lags the steady increment
        # at the same gap and onset, then rises toward it.
        free_cond = vt.FlightCondition(V_inf=cond.V_inf, alpha=0)
        free = _march(ac, free_cond, nc, longitudinal=True, initial_wake="steady", dt=dt)
        free_lift = np.array([free.advance(z=h, z_dot=v).CL for h, v in zip(z, zd)])
        free_rings = _solve_time_rings(
            lattice, free_cond, S_ref=ac.S_ref, b_ref=ac.b_ref, c_ref=ac.c_ref, ref_point=ac.ref_point,
            n_steps=n_steps, dt=dt, z=z, initial_wake="steady", initial_wake_length=50, backend="numba",
        )
        angle = np.arctan(0.04)
        effective = vt.FlightCondition(V_inf=cond.V_inf / np.cos(angle), alpha=angle)
        samples = [2 * nc, 3 * nc, 4 * nc, 5 * nc]

        def steady(gap):
            # Project on the mean vertical and scale with the mean dynamic pressure.
            fixed = march.solver.solve(effective, ground=gap)
            static = _solve_time_rings(
                lattice, effective, S_ref=ac.S_ref, b_ref=ac.b_ref, c_ref=ac.c_ref, ref_point=ac.ref_point,
                n_steps=1, ground=gap, wake_dir=np.array([1., 0., 0.]), initial_wake="steady",
                initial_wake_length=50, backend="numba",
            )
            return np.array([
                fixed.CL * np.cos(angle) + fixed.CD_pressure * np.sin(angle),
                static.CL[0] * np.cos(angle) + static.CD[0] * np.sin(angle),
            ]) / np.cos(angle)**2

        free_steady = steady(None)
        ground_steady = np.array([steady(GroundPlane(plane.normal, plane.offset - z[i])) for i in samples])
        transient = np.column_stack((series["CL"][0] - free_lift, rings.CL - free_rings.CL))[samples]
        increment = ground_steady - free_steady
        for j, solver_name in enumerate(("panel", "rings")):
            ratio = transient[:, j] / increment[:, j]
            print("Plunge,", solver_name, "ground increment, transient and steady", transient[:, j], increment[:, j])
            assert np.all(np.diff(increment[:, j]) > 0)
            assert np.all(np.diff(transient[:, j]) > 0)
            # The lag is clear one chord after the acceleration. It then
            # decays, so the ratio rises.
            assert ratio[0] < 1
            assert np.all(np.diff(ratio) > 0)
