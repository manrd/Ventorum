"""Sealed moving controls in the source-doublet time march."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import hankel2
from test_panel3d_unsteady import _coeffs, _march, _roundoff, _wing
from test_panel3d_unsteady_ground import _ground, _row

import ventorum as vt
from ventorum.airfoil import airfoil
from ventorum.core.errors import GroundStrikeError, InputError
from ventorum.geometry.lattice import build_lattice
from ventorum.panel3d.images import standardize_panel_corners
from ventorum.panel3d.kernels import doublet_potential, influence_matrices
from ventorum.panel3d.mesh import check_mesh, mesh_lifting_surface
from ventorum.panel3d.post import surface_gradient
from ventorum.panel3d.solver import PanelSolver
from ventorum.unsteady.timedomain import _grid_rates, _solve_time_rings


def _flapped(*, part=False, symmetric=True, delta=0.0, **kwargs):
    ac = _wing(**kwargs)
    ac.surfaces[0].controls = [vt.ControlSurface(
        eta_start=0.25 if part else 0.0, eta_end=0.75 if part else 1.0,
        symmetric=symmetric, deflection=delta,
    )]
    return ac


def _move(march, delta, rate=0.0, **kwargs):
    return march.advance(controls={"flap": delta}, controls_dot={"flap": rate}, **kwargs)


def _steady(ac, nc, delta, half=False, backend="numpy"):
    """Build the steady mesh independently for a nonzero deflection [rad]."""
    surf = ac.surfaces[0].clone()
    surf.controls[0].deflection = delta
    mesh = mesh_lifting_surface(surf, airfoil(surf.sections[0].shape).coords, n_chord=nc, half=half)
    return PanelSolver(mesh, S_ref=ac.S_ref, b_ref=ac.b_ref, c_ref=ac.c_ref, ref_point=ac.ref_point, backend=backend)


@pytest.mark.parametrize("symmetric", [True, False])
def test_fixed_topology_through_neutral_and_limits(symmetric):
    ac = _flapped(ar=8, section="0012", n_span=4, part=True, symmetric=symmetric)
    cond = vt.FlightCondition(V_inf=10, alpha=0)
    march = _march(ac, cond, 8, longitudinal=True, moving_controls=["flap"])
    base = march.solver.mesh
    assert base.half == symmetric
    assert base.chord_index.max() == 8  # The extra hinge station is present at zero.
    assert len(base.wake_edges) == (8 if symmetric else 16)
    assert not np.any(base.kind == "side")
    original = base.nodes.copy()
    for delta in np.radians([0, 5, 15, 30, 0, -5, -15, -30, 0]):
        _move(march, delta)
        solver = march.solver
        mesh = solver.mesh
        for key in ("panels", "wake_edges", "strip", "side", "node_station", "chord_index"):
            np.testing.assert_array_equal(getattr(mesh, key), getattr(base, key))
        stats = check_mesh(mesh)
        assert stats["watertight"] and stats["outward"] and stats["volume"] > 0
        assert stats["n_self_intersections"] == 0 and stats["min_area"] > 0
        d = doublet_potential(solver.centroids, solver.body_verts)
        _roundoff(np.diag(d), np.full(len(d), 0.5))
        p = mesh.nodes[np.unique(mesh.wake_edges[:, 2:])]
        y = np.abs(p[:, 1])
        ramp = np.clip(np.minimum(y - 0.9, 3.1 - y) / 0.2, 0, 1)
        angle = delta * ramp * (1 if symmetric else np.sign(p[:, 1]))
        np.testing.assert_allclose(p[:, 0], 0.75 + 0.25 * np.cos(angle), rtol=0, atol=1e-12)
        np.testing.assert_allclose(p[:, 2], -0.25 * np.sin(angle), rtol=0, atol=1e-12)
        if delta == 0:
            np.testing.assert_array_equal(mesh.nodes, original)
    assert ac.surfaces[0].controls[0].deflection == 0.0


@pytest.mark.parametrize("backend", ["numpy", "numba"])
@pytest.mark.parametrize("half", [False, True])
def test_static_deflected_matches_steady(half, backend):
    delta = np.radians(12)
    ac = _flapped(ar=8, section="2412", n_span=4, tip=0.7, part=True, delta=delta)
    cond = vt.FlightCondition(V_inf=20, alpha=0.04)
    march = _march(ac, cond, 8, longitudinal=half, initial_wake="steady", wake_alignment="body",
                   moving_controls=["flap"], backend=backend)
    steady = _steady(ac, 8, delta, half, backend)
    ref = steady.solve(cond)
    np.testing.assert_array_equal(march.solver.mesh.nodes, steady.mesh.nodes)
    for _ in range(4):
        result = _move(march, delta)
        for name in ("mu", "sigma", "mu_w", "velocity", "cp"):
            _roundoff(getattr(result, name), getattr(ref, name))
        _roundoff(_coeffs(result), [ref.CL, ref.CD_pressure, ref.CY, ref.Cl, ref.Cm, ref.Cn])
        _roundoff(result.mu_dot, np.zeros_like(result.mu))
    assert march.solver.factorization_count == 1
    print("Static flap, half mesh, maximum Cp error", half, np.max(abs(result.cp - ref.cp)))


def test_changed_rows_columns_and_gradient(monkeypatch):
    ac = _flapped(part=True, section="2412", n_span=4, tip=0.6)
    cond = vt.FlightCondition(V_inf=12, alpha=0)
    march = _march(ac, cond, 8, moving_controls=["flap"], backend="numpy")
    old = march.solver.body_verts.copy()
    calls = []
    matrices = PanelSolver._matrices

    def record(self, points, panels):
        calls.append(len(points) * len(panels))
        return matrices(self, points, panels)

    monkeypatch.setattr(PanelSolver, "_matrices", record)
    delta = 0.12
    _move(march, delta, 0.6)
    current = march.solver
    fixed = np.all(old == current.body_verts, axis=(1, 2))
    assert 0 < sum(calls) <= len(old)**2 - fixed.sum()**2 < len(old)**2
    # Exact geometric mirror pairs need only one of the two target rows.
    assert 2 * sum(calls) == len(old)**2 - fixed.sum()**2
    fresh = _steady(ac, 8, delta)
    b, c = influence_matrices(fresh.centroids, fresh.body_verts, far_ratio=fresh.far_ratio)
    _roundoff(march._body, c)
    _roundoff(march._sources, b)
    _roundoff(current._grad_op.toarray(), fresh._grad_op.toarray())
    calls.clear()
    _move(march, delta, -0.3)
    assert not calls and march.solver.factorization_count == 2


def _rect_material(solver, rate, *, part):
    """Hinge velocity [m/s] on the rectangular wing with a 4 m semi-span."""
    p = solver.body_verts
    y = np.abs(p[:, :, 1])
    factor = np.clip(np.minimum(y - 0.9, 3.1 - y) / 0.2, 0, 1) if part else np.ones_like(y)
    rotating = np.max(p[:, :, 0], axis=1) > 0.75 + 1e-12
    v = np.cross([0., 1., 0.], p - [0.75, 0, 0]) * (rate * factor)[:, :, None]
    v[~rotating] = 0
    triangle = solver.standardized_panels[:, 2] == solver.standardized_panels[:, 3]
    material = v.mean(axis=1)
    material[triangle] = v[triangle, :3].mean(axis=1)
    return material


def _grid_rate(ac, nc, delta, rate):
    """Collocation point velocity [m/s] with the angular step of the rig."""
    h = np.cbrt(np.finfo(float).eps)
    plus, minus = [_steady(ac, nc, delta + sign * h) for sign in (1, -1)]
    v = rate * (plus.body_verts - minus.body_verts) / (2 * h)
    triangle = plus.standardized_panels[:, 2] == plus.standardized_panels[:, 3]
    grid = v.mean(axis=1)
    grid[triangle] = v[triangle, :3].mean(axis=1)
    return grid


def _surface_velocity(material, grid, normals):
    """Replace the normal part of the hinge velocity [m/s] with that of the grid."""
    return material + normals * np.sum((grid - material) * normals, axis=1)[:, None]


@pytest.mark.parametrize("part", [True, False])
def test_hinge_velocity_and_moving_grid_pressure(part):
    ac = _flapped(ar=8, section="0012", n_span=4, part=part)
    cond = vt.FlightCondition(V_inf=13, alpha=0)
    march = _march(ac, cond, 8, moving_controls=["flap"])
    for delta, rate in [(0.1, 2.1), (0.13, 1.8), (0.15, -1.2)]:
        result = _move(march, delta, rate)
        ref = _steady(ac, 8, delta)
        # Differentiate the resampled section, including the closing panels.
        grid = _grid_rate(ac, 8, delta, rate)
        hinge = _rect_material(ref, rate, part=part)
        material = _surface_velocity(hinge, grid, ref.normals)
        # The grid changes the normal velocity only where the steady
        # construction deforms the panels, mainly at the hinge notch.
        moved = np.sum((material - hinge) ** 2, axis=1) > 0
        assert 0 < moved.sum() < len(moved)
        onset = [cond.V_inf, 0., 0.] - material
        sigma = -np.sum(onset * ref.normals, axis=1)
        _roundoff(result.sigma, sigma)
        grad = surface_gradient(ref._grad_op, result.mu)
        velocity = onset + sigma[:, None] * ref.normals - grad
        _roundoff(result.velocity, velocity)
        slip = np.sum((grid - material) * grad, axis=1)
        y = np.abs(ref.centroids[:, 1])
        region = (np.minimum(abs(y - 1), abs(y - 3)) < 0.1) if part else ref.mesh.kind == "tip"
        assert np.max(abs(slip[region])) > 1e-6
        cp = (np.sum(onset**2 - velocity**2, axis=1) + 2 * (result.mu_dot - slip)) / cond.V_inf**2
        _roundoff(result.cp, cp)


def test_step_at_zero_and_symmetry_with_gust_and_ground():
    ac = _flapped(part=True, n_span=4, section="0012")
    cond = vt.FlightCondition(V_inf=10, alpha=0, h=0.5)
    kw = dict(initial_wake="steady", moving_controls=["flap"], ground=_ground(ac, cond))
    early = _march(ac, cond, 6, **kw)
    late = _march(ac, cond, 6, **kw)
    mean = late.advance()
    for delta in (0.04, 0.02, 0.0, -0.03):
        a, b = _move(early, delta), _move(late, delta)
        if early.step == 1:
            _roundoff(a.mu_dot, (a.mu - mean.mu) / early.dt)
        _roundoff(a.cp, b.cp)
    gust = vt.one_minus_cosine(0.4, 1.5, x_front=1.2)
    half = _march(ac, cond, 6, longitudinal=True, gust=gust, **kw)
    full = _march(ac, cond, 6, backend="numpy", gust=gust, **kw)
    for i in range(5):
        a, b = [_move(m, i * 0.01, 0.6, pitch=i * 0.001, pitch_dot=0.06) for m in (half, full)]
        # The half and the full march use different backends and fold the
        # mirror in a different order. After five steps the round-off on the
        # Linux BLAS of CI reached 1.2e-12 of the largest coefficient.
        for x, y in ((_coeffs(a), _coeffs(b)), (a.strip_cl, b.strip_cl)):
            np.testing.assert_allclose(x, y, atol=1e-11 * np.max(np.abs(y)), rtol=0)


def test_invalid_commands_and_ground_strike_leave_history_intact():
    ac = _flapped(section="0012")
    cond = vt.FlightCondition(V_inf=10, alpha=0, h=0.1)
    kw = dict(ground=_ground(ac, cond), initial_wake="steady", moving_controls=["flap"])
    retry, fresh = [_march(ac, cond, 8, **kw) for _ in range(2)]
    with pytest.raises(GroundStrikeError):
        _move(retry, np.radians(30))
    for arg in (dict(controls={"bad": 0}), dict(controls_dot={"flap": np.inf}), dict(controls={"flap": 0.6})):
        with pytest.raises(InputError):
            retry.advance(**arg)
    assert retry.step == 0
    for delta in (0.0, 0.05):
        _roundoff(_move(retry, delta).cp, _move(fresh, delta).cp)
    with pytest.raises(InputError):
        _march(ac, cond, 8, ground=kw["ground"], moving_controls=["bad"])
    with pytest.raises(InputError):
        _move(_march(ac, cond, 8, ground=kw["ground"]), 0.1)
    ac.surfaces[0].controls[0].eta_end = 0.5
    ac.surfaces[0].controls.append(vt.ControlSurface(name="other", eta_start=0.5, deflection=0.1))
    with pytest.raises(InputError, match="transition"):
        _march(ac, cond, 8, **kw)


@pytest.mark.parametrize("gap", [1e-6, 0.04, 0.06])
def test_overlapping_transitions_are_refused(gap):
    """A small gap gave sliver panels and lift coefficients near -2e4."""
    ac = _wing(ar=8, section="0012", n_span=6)
    ac.surfaces[0].controls = [
        vt.ControlSurface(eta_start=0.2, eta_end=0.5),
        vt.ControlSurface(name="aileron", eta_start=0.5 + gap, eta_end=0.9, symmetric=False),
    ]
    cond = vt.FlightCondition(V_inf=10, alpha=0)
    # Each transition is 0.2 chords long, that is 0.05 in span parameter.
    # The gap must hold both half widths and a strip of 0.0125.
    with pytest.raises(InputError, match=r"transitions do not overlap.*0\.0625"):
        _march(ac, cond, 8, backend="numpy", moving_controls=["flap", "aileron"])
    ac.surfaces[0].controls[1].eta_start = 0.5625
    march = _march(ac, cond, 8, backend="numpy", moving_controls=["flap", "aileron"])
    assert march.solver.mesh.chord_index.max() == 8


def test_retry_after_rejected_field_uses_the_correct_factors():
    ac = _flapped()
    cond = vt.FlightCondition(V_inf=10, alpha=0.05)
    valid = False

    def field(points, t):
        return np.zeros_like(points) if valid else np.ones(2)

    kw = dict(gust=field, initial_wake="steady", moving_controls=["flap"])
    retry, fresh = [_march(ac, cond, 8, **kw) for _ in range(2)]
    with pytest.raises(InputError, match="gust"):
        _move(retry, 0.07)
    valid = True
    for delta in (0.07, 0.09):
        _roundoff(_move(retry, delta).cp, _move(fresh, delta).cp)


def test_flap_samples_the_field_once_at_the_moved_centres():
    ac = _flapped(n_span=2)
    cond = vt.FlightCondition(V_inf=10, alpha=0)

    def field(points, t):
        return np.column_stack((points[:, 0], np.zeros(len(points)), 0.2 + points[:, 2]))

    march = _march(ac, cond, 8, gust=field, moving_controls=["flap"])
    result = _move(march, 0.05)
    ref = _steady(ac, 8, 0.05)
    onset = field(ref.centroids, 0) + [cond.V_inf, 0, 0]
    _roundoff(result.sigma, -np.sum(onset * ref.normals, axis=1))
    _roundoff(result.gust_ref, field(ac.ref_point[None, :], 0)[0])


def test_linked_flaps_with_different_hinges_and_an_aileron():
    ac = _wing(ar=8, section="0012", n_span=6)
    ac.surfaces[0].controls = [
        vt.ControlSurface(eta_end=0.25, hinge_x_c=0.65),
        vt.ControlSurface(eta_start=0.4, eta_end=0.6, hinge_x_c=0.8),
        vt.ControlSurface(name="aileron", eta_start=0.8, symmetric=False),
    ]
    cond = vt.FlightCondition(V_inf=12, alpha=0)
    march = _march(ac, cond, 8, "uniform", moving_controls=["flap", "aileron"], longitudinal=True)
    assert not march.solver.mesh.half
    delta = np.radians(30)
    rates = {"flap": -0.6, "aileron": 1.2}
    r = march.advance(controls={"flap": delta, "aileron": -delta}, controls_dot=rates)
    solver = march.solver
    p = solver.centroids
    # Check strips outside the transition and off the hinge.
    for left, right, hinge, name in [(0, 0.9, 0.65, "flap"), (1.7, 2.3, 0.8, "flap"), (3.3, 4, 0.75, "aileron")]:
        y = abs(p[:, 1])
        ids = (y > left) & (y < right) & (p[:, 0] > hinge + 0.02) & (solver.mesh.kind == "surface")
        assert np.any(ids)
        sign = np.sign(p[ids, 1])[:, None] if name == "aileron" else 1
        vel = rates[name] * sign * np.cross([0, 1, 0], p[ids] - [hinge, 0, 0])
        stream = np.sum([cond.V_inf, 0, 0] * solver.normals[ids], axis=1)
        # The sources use the normal velocity of the resampled grid. Aft
        # of the panels at the hinge notch it is near the rigid rotation.
        grid = np.sum(march._grid_velocity[ids] * solver.normals[ids], axis=1)
        _roundoff(r.sigma[ids], grid - stream)
        rigid = np.sum(vel * solver.normals[ids], axis=1)
        aft = solver.body_verts[ids, :, 0].min(axis=1) > hinge + 1e-3
        assert np.any(aft) and not np.all(aft)
        assert np.max(abs(grid - rigid)[aft]) < 2e-3 * np.max(abs(rigid))
    # A one-sided derivative at the travel limits must follow both signs.
    h = 1e-5
    centres = [p]
    for t in (h, 2 * h):
        march.advance(controls={"flap": delta + t * rates["flap"], "aileron": -delta + t * rates["aileron"]})
        centres.append(march.solver.centroids)
    derivative = (4 * (centres[1] - p) - (centres[2] - p)) / (2 * h)
    march.advance(controls={"flap": delta, "aileron": -delta}, controls_dot=rates)
    np.testing.assert_allclose(march._grid_velocity, derivative, rtol=0, atol=2e-9)


def test_moving_ground_flap_against_explicit_pair():
    """Solve the two complete systems, including two independent shed histories."""
    ac = _flapped(ar=8, section="0012", n_span=4, part=True)
    cond = vt.FlightCondition(V_inf=10, alpha=0, h=0.5)
    plane = _ground(ac, cond)
    march = _march(ac, cond, 6, ground=plane, moving_controls=["flap"])
    drift = np.array([cond.V_inf * march.dt, 0., 0.])
    rows, jumps, history = [], [], []
    previous = shed = None
    error = 0.0

    def pair(panels):
        image = plane.reflect_points(panels)[:, [0, 3, 2, 1]]
        return np.vstack((panels, standardize_panel_corners(image)))

    for i in range(5):
        rate = 0.6
        delta = 0.04 + rate * i * march.dt
        solver = _steady(ac, 6, delta)
        x, wake = solver.centroids, solver.wake
        n = len(x)
        up = np.r_[wake.wake_up, wake.wake_up + n]
        lo = np.r_[wake.wake_lo, wake.wake_lo + n]
        points = np.vstack((x, plane.reflect_points(x)))
        normals = np.vstack((solver.normals, plane.reflect_directions(solver.normals)))
        # Use the same angular increment on the independent steady meshes.
        grid = _grid_rate(ac, 6, delta, rate)
        # Both tips are outside the flap and stationary in this case.
        assert np.all(grid[solver.mesh.kind == "tip"] == 0)
        material = _surface_velocity(_rect_material(solver, rate, part=True), grid, solver.normals)
        onset = [cond.V_inf, 0, 0] - material
        sigma = -np.sum(normals * np.vstack((onset, plane.reflect_directions(onset))), axis=1)
        b, mat = influence_matrices(points, pair(solver.body_verts), far_ratio=solver.far_ratio)
        rhs = -b @ sigma
        edge = np.stack((wake.p_left, wake.p_right), axis=1)
        for row in rows:
            row += drift
        if previous is not None:
            line = 0.75 * edge + 0.25 * (previous + drift)
            if shed is not None:
                rows.append(_row(line, shed + drift))
                jumps.append(history[-1][up] - history[-1][lo])
            for row, jump in zip(rows, jumps):
                rhs -= doublet_potential(points, pair(row), far_ratio=solver.far_ratio) @ jump
            d = doublet_potential(points, pair(_row(edge, line)), far_ratio=solver.far_ratio)
            mat[:, up] += d
            mat[:, lo] -= d
            shed = line
        previous = edge
        mu = np.linalg.solve(mat, rhs)
        derivative = np.zeros(n)
        if i == 1:
            derivative = (mu[:n] - history[-1][:n]) / march.dt
        elif i > 1:
            derivative = (3 * mu[:n] - 4 * history[-1][:n] + history[-2][:n]) / (2 * march.dt)
        history.append(mu)
        result = _move(march, delta, rate)
        _roundoff(result.sigma, sigma[:n])
        _roundoff(result.mu, mu[n:])
        _roundoff(np.tile(result.mu_w, 2), mu[up] - mu[lo])
        grad = surface_gradient(solver._grad_op, mu[:n])
        velocity = onset + sigma[:n, None] * solver.normals - grad
        slip = np.sum((grid - material) * grad, axis=1)
        cp = (np.sum(onset**2 - velocity**2, axis=1) + 2 * (derivative - slip)) / cond.V_inf**2
        forces = -(cp * solver.areas / ac.S_ref)[:, None] * solver.normals
        moment = np.cross(solver._moment_points - ac.ref_point, forces).sum(axis=0)
        coeff = np.r_[forces.sum(axis=0)[[2, 0, 1]], moment / [-ac.b_ref, ac.c_ref, -ac.b_ref]]
        for actual, expected in [(result.mu, mu[:n]), (result.cp, cp), (_coeffs(result), coeff)]:
            _roundoff(actual, expected)
            error = max(error, np.max(abs(actual - expected)) / np.max(abs(expected)))
    print("Moving flap mirror, maximum relative error in mu, Cp and loads", error)
    assert march.solver.factorization_count == march.step


_AMPLITUDE = 0.005  # Flap angle [rad].
_K = 4 * np.pi / 25  # An integer number of steps per cycle on each grid.
_JUMP = 4


def _response(ar, nc, harmonic):
    ns = 4 if ar == 6 else 2
    ac = _flapped(ar=ar, section="0004", n_span=ns)
    cond = vt.FlightCondition(V_inf=10, alpha=0)
    march = _march(ac, cond, nc, longitudinal=True, moving_controls=["flap"])
    samples = round(np.pi * nc / _K)
    count = 2 * samples if harmonic else 5 * nc + _JUMP
    phase = 2 * _K * np.arange(count + 1) / nc
    delta = _AMPLITUDE * (np.sin(phase) if harmonic else (np.arange(count + 1) >= _JUMP))
    rate = _grid_rates(delta, march.dt)
    loads = [_move(march, a, b) for a, b in zip(delta, rate)]
    panel = np.array([[r.CL, r.Cm, r.strip_cl[ns]] for r in loads])
    return ac, cond, march.dt, phase, delta, panel


@pytest.mark.slow
@pytest.mark.parametrize("harmonic", [False, True])
def test_thin_flap_against_time_rings(harmonic):
    nc = 16
    ac, cond, dt, phase, delta, panel = _response(6, nc, harmonic)
    lattice = build_lattice(ac, n_chord=nc, chord_spacing="uniform")
    rings = _solve_time_rings(
        lattice, cond, S_ref=ac.S_ref, b_ref=ac.b_ref, c_ref=ac.c_ref,
        ref_point=ac.ref_point, controls={"flap": delta}, n_steps=len(delta) - 1, backend="numba",
    )
    assert rings.time[1] == pytest.approx(dt)
    _roundoff(rings.controls_dot["flap"], _grid_rates(delta, dt))
    mid = np.argmin(abs(lattice.qc_mid[:, 1]))
    ref = np.column_stack((rings.CL, rings.Cm, rings.strip_cl[:, mid]))
    start = len(phase) // 2 + 1 if harmonic else _JUMP + nc // 2
    peak = np.max(abs(ref[start:, 0]))
    assert peak > 0
    error = np.max(abs(panel[start:] - ref[start:]), axis=0) / peak
    print("Flap harmonic" if harmonic else "Flap step", "CL, Cm and strip lift errors / peak CL", error)
    assert np.all(error < [0.12, 0.04, 0.12])


def _theodorsen(k):
    return hankel2(1, k) / (hankel2(1, k) + 1j * hankel2(0, k))


def _flap_limit(harmonic, s):
    """T. Theodorsen (1935), NACA Report 496, total force, equation X."""
    d = 2 * 0.75 - 1
    theta, sine = np.arccos(d), np.sqrt(1 - d**2)
    t1 = d * theta - (2 + d**2) * sine / 3
    t4 = d * sine - theta
    t10 = theta + sine
    t11 = (1 - 2 * d) * theta + (2 - d) * sine
    if harmonic:
        return _K**2 * t1 - 1j * _K * t4 + _theodorsen(_K) * (2 * t10 + 1j * _K * t11)

    def regular(x):
        # Invert C(k) as for the Sears function in test_time_response.
        # Separate the logarithmic endpoint from the oscillating tail.
        phi = quad(lambda k: _theodorsen(k).imag / k * np.cos(k * x), 0, 1)[0]
        phi += quad(lambda k: _theodorsen(k).imag / k, 1, np.inf, weight="cos", wvar=x)[0]
        slope = quad(lambda k: -_theodorsen(k).imag * np.sin(k * x), 0, 1)[0]
        slope += quad(lambda k: -_theodorsen(k).imag, 1, np.inf, weight="sin", wvar=x)[0]
        # For positive time the added-mass impulses have passed.
        return 2 * t10 * (1 + 2 * phi / np.pi) + t11 * 2 * slope / np.pi

    return np.array([regular(x) for x in s])


@pytest.mark.slow
@pytest.mark.parametrize("harmonic", [False, True])
def test_flap_limit_with_joint_refinement(harmonic):
    s = np.array([1, 2, 5, 10])
    exact = _flap_limit(harmonic, s)
    responses = []
    for nc in (8, 16, 32):
        _, _, _, phase, _, panel = _response(40, nc, harmonic)
        lift = panel[:, 2] / _AMPLITUDE
        if harmonic:
            last = slice(len(phase) // 2 + 1, None)
            responses.append(2j * np.mean(lift[last] * np.exp(-1j * phase[last])))
        else:
            # The sampled jump is centred between the last zero and first held sample.
            i = _JUMP + s * nc // 2
            responses.append(0.5 * (lift[i - 1] + lift[i]))
    errors = abs(np.array(responses) / exact - 1)
    print("Flap limit, theory, panel and relative errors", exact, responses, errors)
    maxima = errors.reshape(3, -1).max(axis=1)
    assert np.all(np.diff(maxima) < 0)
    # Round each measured fine-grid maximum up to the next half percent.
    assert maxima[-1] < (0.020 if harmonic else 0.015)
