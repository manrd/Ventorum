"""Free-air time march of closed bodies and lifting wings."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import hankel2

import ventorum as vt
from ventorum.aero.system import freestream_direction, lift_direction, side_direction
from ventorum.core.errors import InputError
from ventorum.geometry.lattice import build_lattice
from ventorum.panel3d.convergence import order_and_extrapolation
from ventorum.panel3d.kernels import doublet_potential, influence_matrices
from ventorum.panel3d.mesh import PanelMesh
from ventorum.panel3d.solver import PanelSolver
from ventorum.panel3d.unsteady import _PanelStepper
from ventorum.reference.analytic3d import (
    ellipsoid_coefficients,
    ellipsoid_cp,
    ellipsoid_quad_mesh,
    sphere_quad_mesh,
)
from ventorum.unsteady.timedomain import _angular_velocity_321, _rotation_matrix_321, _solve_time_rings


def _wing(ar=6, section="0006", n_span=3, tip=1.0):
    """Rectangular or tapered wing with root chord 1 m and quarter-chord pivot."""
    wing = vt.LiftingSurface(
        name="wing", semi_span=ar / 2, n_panels=n_span, spacing="uniform",
        sections=[vt.WingSection(y_frac=f, chord=c, shape=section) for f, c in [(0, 1.0), (1, tip)]],
    )
    ac = vt.Aircraft(surfaces=[wing], ref_point=np.array([0.25, 0.0, 0.0]))
    ac.compute_reference_values()
    return ac


def _march(ac, cond, nc=None, spacing="cosine", backend="numba", **kw):
    settings = vt.SolverSettings(solver_type="panel3d", n_chord=nc, panel_chord_spacing=spacing)
    return _PanelStepper.from_aircraft(ac, cond, settings, backend=backend, **kw)


def _roundoff(actual, expected):
    scale = np.max(np.abs(expected))
    np.testing.assert_allclose(actual, expected, atol=max(1e-14, 1e-12 * scale), rtol=0)


def _coeffs(r):
    return np.array([r.CL, r.CD, r.CY, r.Cl, r.Cm, r.Cn])


@pytest.mark.parametrize("section,alpha", [("2412", 0.0), ("0012", 4.0)])
def test_compressed_steady_start_and_no_drift(section, alpha):
    cond = vt.FlightCondition(V_inf=20, alpha=np.radians(alpha))
    stepper = _march(_wing(section=section), cond, 10, initial_wake="steady", wake_alignment="body")
    solver = stepper.solver
    assert solver.wake_length == pytest.approx(50.0)
    first = stepper.advance()
    for _ in range(12):
        loads = stepper.advance()
        _roundoff(_coeffs(loads), _coeffs(first))
        _roundoff(loads.cp, first.cp)
    assert solver.factorization_count == 1
    ref = solver.solve(cond)
    for name in ("mu", "sigma", "velocity", "cp", "mu_w"):
        _roundoff(getattr(first, name), getattr(ref, name))
    _roundoff(_coeffs(first), [ref.CL, ref.CD_pressure, ref.CY, ref.Cl, ref.Cm, ref.Cn])
    assert np.all(first.mu_dot == 0.0)


def test_mean_chord_step_uses_strip_widths_and_chord_count():
    cond = vt.FlightCondition(V_inf=20, alpha=0)
    ac = _wing(tip=0.4)
    ac.surfaces[0].spacing = "half-cosine"
    for spacing in ("uniform", "cosine"):
        stepper = _march(ac, cond, spacing=spacing)
        assert stepper.solver.mesh.chord_index.max() + 1 == 20
        assert stepper.dt == pytest.approx(0.7 / (20 * cond.V_inf))
        assert _march(ac, cond, 16, spacing).dt == pytest.approx(0.7 / (16 * cond.V_inf))


@pytest.mark.parametrize("n_span", [2, 4])
@pytest.mark.parametrize("initial", ["impulsive", "steady"])
def test_six_axis_direct_solve_and_backend_parity(initial, n_span):
    """Assemble each moving system independently, with all old rows in the RHS."""
    ac = _wing(n_span=n_span, section="0012")
    cond = vt.FlightCondition(V_inf=13, alpha=0.06, beta=0.04)
    ref, compiled = [_march(ac, cond, 6, backend=b, initial_wake=initial) for b in ("numpy", "numba")]
    solver = ref.solver
    x, normals, wake = solver.centroids, solver.normals, solver.wake
    b, c = influence_matrices(x, solver.body_verts)
    up, lo = wake.wake_up, wake.wake_lo
    wind = np.array([freestream_direction(cond.alpha, cond.beta), side_direction(cond.alpha, cond.beta),
                     lift_direction(cond.alpha)])
    speed = cond.V_inf
    dt = ref.dt
    trans, rates = np.array([0.3, 0.1, -0.5]), np.array([0.15, 0.7, -0.28])
    q = 0.5 * cond.rho * speed**2
    old_rows, old_strength, history = [], [], []
    prev_te = None
    for i in range(5):
        time = i * dt
        angles = time * rates
        offset = time * trans @ wind
        rot = _rotation_matrix_321(*angles)
        omega = _angular_velocity_321(*angles[1:], *rates)
        params = dict(zip(("x", "y", "z", "roll", "pitch", "yaw"), time * np.r_[trans, rates]))
        params.update(zip(("x_dot", "y_dot", "z_dot", "roll_dot", "pitch_dot", "yaw_dot"), np.r_[trans, rates]))
        a, n = ref.advance(**params), compiled.advance(**params)
        for name in ("mu", "mu_w", "sigma", "cp", "velocity", "strip_cl", "F_tot", "M_tot"):
            _roundoff(getattr(n, name), getattr(a, name))
        _roundoff(_coeffs(n), _coeffs(a))

        arms = (x - ac.ref_point) @ rot.T
        onset = (speed * wind[0] - trans @ wind - np.cross(omega, arms)) @ rot
        sigma = -np.sum(onset * normals, axis=1)
        _roundoff(a.sigma, sigma)
        rhs = -b @ sigma
        mat = c.copy()
        edge = np.stack([wake.p_left, wake.p_right], axis=1)
        te = (edge - ac.ref_point) @ rot.T + offset
        for j, row in enumerate(old_rows):
            row += dt * speed * wind[0]
            rhs -= doublet_potential(x, (row - offset) @ rot + ac.ref_point) @ old_strength[j]
        if i or initial == "steady":
            back = prev_te + dt * speed * wind[0] if i else te + [solver.wake_length, 0, 0]
            row = np.stack([te[:, 0], back[:, 0], back[:, 1], te[:, 1]], axis=1)
            block = doublet_potential(x, (row - offset) @ rot + ac.ref_point)
            mat[:, up] += block
            mat[:, lo] -= block
            old_rows.append(row)
            old_strength.append(a.mu[up] - a.mu[lo])
            _roundoff(a.mu_w, old_strength[-1])
        prev_te = te
        _roundoff(a.mu, np.linalg.solve(mat, rhs))
        history.append(a.mu)
        derivative = np.zeros_like(a.mu)
        if i == 1:
            derivative = (a.mu - history[0]) / dt
        if i >= 2:
            derivative = (3 * a.mu - 4 * history[-2] + history[-3]) / (2 * dt)
        _roundoff(a.mu_dot, derivative)
        cp = (np.sum(onset**2 - a.velocity**2, axis=1) + 2 * derivative) / speed**2
        _roundoff(a.cp, cp)
        force = (-q * cp * solver.areas)[:, None] * (normals @ rot.T)
        _roundoff(a.F_tot, force.sum(axis=0))
        moment = np.cross((solver._moment_points - ac.ref_point) @ rot.T, force).sum(axis=0)
        _roundoff(a.M_tot, moment)
        _roundoff(_coeffs(a), np.r_[wind[[2, 0, 1]] @ a.F_tot,
                                   moment / [-ac.b_ref, ac.c_ref, -ac.b_ref]] / (q * ac.S_ref))
    assert ref.solver.factorization_count == compiled.solver.factorization_count == 1


def test_uniform_gust_equals_opposite_translation():
    """A uniform gust adds no background pressure gradient."""
    ac = _wing()
    cond = vt.FlightCondition(V_inf=10, alpha=0)
    gust = _march(ac, cond, 8, uniform_gust=lambda t: np.array([0.0, 0.0, 3 * t**2]))
    moving = _march(ac, cond, 8)
    for i in range(8):
        t = i * moving.dt
        a = gust.advance()
        b = moving.advance(z=-t**3, z_dot=-3 * t**2)
        _roundoff(a.gust_ref, [0, 0, 3 * t**2])
        _roundoff(a.cp, b.cp)
        _roundoff(_coeffs(a), _coeffs(b))


def test_stationary_wake_matches_direct_history_after_motion(monkeypatch):
    """Reuse wake influence by age only while the shedding edge stays fixed."""
    from ventorum.panel3d import unsteady

    ac = _wing(n_span=2)
    cond = vt.FlightCondition(V_inf=10, alpha=0.05)
    cached = _march(ac, cond, 8)
    # A single age block and no room for a second one.
    monkeypatch.setattr(unsteady, "_WAKE_BLOCK_BYTES", 8 * len(cached.solver.centroids) * 4)
    direct = _march(ac, cond, 8)
    for i in range(12):
        z = max(0, i - 6) * 0.001
        kw = dict(z=z, z_dot=0.08 if i > 6 else 0)
        a, b = cached.advance(**kw), direct.advance(**kw)
        _roundoff(a.mu, b.mu)
        _roundoff(a.cp, b.cp)
        _roundoff(_coeffs(a), _coeffs(b))


def test_steady_release_after_a_hold():
    """An aligned steady wake stays compressed until the first disturbance."""
    ac = _wing(section="2412")
    cond = vt.FlightCondition(V_inf=10, alpha=0.0)
    early, late = [_march(ac, cond, 8, initial_wake="steady") for _ in range(2)]
    # Both marches must use BDF2 at release.
    early.advance()
    early.advance()
    for _ in range(8):
        late.advance()
    assert len(late._rows) == 1
    for pitch in (0.01, 0.03, 0.02, 0.0):
        a, b = early.advance(pitch=pitch), late.advance(pitch=pitch)
        _roundoff(a.cp, b.cp)
        _roundoff(_coeffs(a), _coeffs(b))


def test_zero_gust_keeps_steady_state():
    """A zero gust has the same steady prehistory as zero translation."""
    ac = _wing(section="2412")
    cond = vt.FlightCondition(V_inf=10, alpha=0.0)
    steady = _march(ac, cond, 8, initial_wake="steady")
    gust = _march(ac, cond, 8, initial_wake="steady", uniform_gust=lambda t: np.zeros(3))
    for _ in range(5):
        _roundoff(gust.advance().cp, steady.advance().cp)


def test_unsupported_inputs_and_bad_gust():
    ac = _wing()
    cond = vt.FlightCondition(V_inf=20, alpha=0)
    with pytest.raises(InputError, match="free air"):
        _march(ac, vt.FlightCondition(h=0.5), 6)
    with pytest.raises(InputError, match="V_inf"):
        _march(ac, vt.FlightCondition(V_inf=0), 6)
    with pytest.raises(InputError, match="Morino"):
        _march(ac, cond, 6, backend="gpu")
    with pytest.raises(InputError, match="gust"):
        _march(ac, cond, 6, uniform_gust=lambda t: [0.0, np.inf, 0.0]).advance()
    with pytest.raises(InputError, match="area"):
        _PanelStepper(_march(ac, cond, 6).solver, cond, dt=0.01)


@pytest.mark.parametrize("axes,axis", [((1, 1, 1), 0), ((3, 2, 1), 0), ((3, 2, 1), 1), ((3, 2, 1), 2)])
def test_lamb_added_mass_surface_pressure_and_bdf_order(axes, axis):
    """Lamb (1932), articles 92 and 114. Separate time error from space error."""
    if axes[0] == 1:
        nodes, panels = sphere_quad_mesh(1, 18, 36)
    else:
        nodes, panels = ellipsoid_quad_mesh(*axes, 18, 36, spacing="uniform")
    mesh = PanelMesh(nodes, panels, np.zeros(len(panels), int), np.full(len(panels), "surface"), np.empty((0, 4), int))
    cond = vt.FlightCondition(V_inf=2.0, alpha=0.0)
    unit = np.eye(3)[axis]
    coeff = ellipsoid_coefficients(*axes)[axis]
    k = coeff / (2 - coeff)
    mass = cond.rho * (4 * np.pi / 3) * np.prod(axes) * k
    # The change of onset speed is cubic. At t = 1 s its derivative is 3 m/s^2.
    forces, pressures = [], []
    for steps in (4, 8, 16):
        solver = PanelSolver(mesh, backend="numba")
        march = _PanelStepper(solver, cond, dt=1 / steps)
        for t in np.linspace(0, 1, steps + 1):
            loads = march.advance(**{"xyz"[axis]: -t**4 / 4, "xyz"[axis] + "_dot": -t**3})
        forces.append(loads.F_tot[axis])
        pressures.append(loads.cp)
    for values in (forces, pressures):
        d1, d2 = np.diff(values, axis=0)
        assert np.linalg.norm(d1) / np.linalg.norm(d2) == pytest.approx(4.0, rel=1e-8)
    points = solver.centroids
    points = points / np.linalg.norm(points / axes, axis=1)[:, None]
    stream = np.array([cond.V_inf, 0.0, 0.0]) + unit
    exact = (stream @ stream * ellipsoid_cp(points, *axes, stream) - 6 * k * points[:, axis]) / cond.V_inf**2
    rel_cp = np.linalg.norm(pressures[-1] - exact) / np.linalg.norm(exact)
    print("Lamb", axes, axis, "force ratio, relative Cp error", forces[-1] / (3 * mass), rel_cp)
    assert rel_cp < 0.06
    assert forces[-1] == pytest.approx(3 * mass, rel=0.04)


@pytest.mark.parametrize("bad", [{"dt": 0}, {"initial_wake": "other"}, {"wake_alignment": "other"}])
def test_invalid_march_settings(bad):
    with pytest.raises(InputError):
        _march(_wing(), vt.FlightCondition(), 6, **bad)


def test_impulse_approaches_steady_panel_lift_and_moment():
    ac = _wing(n_span=2)
    cond = vt.FlightCondition(V_inf=10, alpha=0.04)
    march = _march(ac, cond, 10, dt=0.025, wake_alignment="body")
    ref = march.solver.solve(cond)
    loads = [march.advance() for _ in range(201)]
    print("Impulse at 50 chords and steady CL, Cm", loads[-1].CL, loads[-1].Cm, ref.CL, ref.Cm)
    assert abs(loads[-1].CL - ref.CL) < 0.005 * abs(ref.CL)
    assert abs(loads[-1].Cm - ref.Cm) < 0.001
    assert loads[4].CL < loads[20].CL < loads[-1].CL


def _wagner(nc, subdivisions, spacing="cosine"):
    """Return the midspan lift ratio at 1, 2, 5 and 10 semichords."""
    ac = _wing(ar=40, section="0004")
    cond = vt.FlightCondition(V_inf=20, alpha=np.radians(2))
    dt = 1 / (subdivisions * cond.V_inf)
    result = _march(ac, cond, nc, spacing, dt=dt)
    index = np.array([1, 2, 5, 10]) * subdivisions // 2
    lift = [result.advance().strip_cl[3] for _ in range(index[-1] + 1)]
    steady = _march(ac, cond, nc, spacing, initial_wake="steady").advance().strip_cl[3]
    return np.array(lift)[index] / steady


def test_wagner_against_jones_and_chord_refinement():
    # H. Wagner (1925) and R. T. Jones (1940), NACA Report 681.
    s = np.array([1, 2, 5, 10])
    jones = 1 - 0.165 * np.exp(-0.0455 * s) - 0.335 * np.exp(-0.3 * s)
    ratios = np.array([_wagner(nc, 20) for nc in (8, 16, 20, 32)])
    print("Wagner, Jones and chord refinement", jones, ratios)
    errors = np.linalg.norm(ratios[:-1] - ratios[-1], axis=1)
    assert errors[2] < errors[1] < errors[0]
    assert np.max(abs(ratios[2] - ratios[-1])) < 0.01
    assert np.all(np.diff(abs(ratios - jones), axis=0) < 0)
    for row in ratios[1:]:
        assert np.all(np.diff(row) > 0)
        assert np.max(abs(row - jones)) < 0.05


@pytest.mark.slow
def test_resolved_wagner_against_jones():
    """Refine both the wake and body to resolve the early lift."""
    s = np.array([1, 2, 5, 10])
    jones = 1 - 0.165 * np.exp(-0.0455 * s) - 0.335 * np.exp(-0.3 * s)
    row = _wagner(48, 384)
    print("Refined Wagner", row)
    assert np.all(np.diff(row) > 0)
    assert np.max(abs(row - jones)) < 0.05


@pytest.mark.parametrize("spacing", ["cosine", "uniform"])
def test_wagner_time_refinement(spacing):
    ratios = [_wagner(16, sub, spacing) for sub in (16, 32, 64)]
    print("Wagner, time refinement", spacing, ratios)
    d1, d2 = np.diff(ratios, axis=0)
    assert np.linalg.norm(d2) < np.linalg.norm(d1)
    assert np.max(abs(d1)) < 0.025


def _harmonic(ac, axis, k, steps_per_period, nc=16):
    """March through two cycles and return the last cycle and its phase [rad]."""
    cond = vt.FlightCondition(V_inf=10, alpha=0)
    omega = 2 * k * cond.V_inf
    dt = 2 * np.pi / (steps_per_period * omega)
    phase = np.arange(2 * steps_per_period + 1) * (omega * dt)
    amp = 0.005
    motion = amp * np.sin(phase)
    rate = amp * omega * np.cos(phase)
    march = _march(ac, cond, nc, dt=dt)
    loads = [march.advance(**{axis: a, axis + "_dot": b}) for a, b in zip(motion, rate)]
    return cond, dt, motion, phase, loads


def _theodorsen_response(nc, samples):
    """Use exp(i omega t) and normalize the rates by c / (2 V)."""
    ac = _wing(ar=40, section="0004", n_span=2)
    k = 0.5
    _, _, _, phase, heave = _harmonic(ac, "z", k, samples, nc)
    _, _, _, _, pitch = _harmonic(ac, "pitch", k, samples, nc)

    def amplitude(y):
        return 2j * np.mean(np.exp(-1j * phase[-samples:]) * np.array(y[-samples:])) / 0.005

    cl = amplitude([r.strip_cl[2] for r in heave])
    ck = (cl - 2 * np.pi * k**2) / (-4j * np.pi * k)
    exact = hankel2(1, k) / (hankel2(1, k) + 1j * hankel2(0, k))
    cm_alpha = amplitude([r.Cm for r in heave]) / (-2j * k)
    cm_adot = cm_alpha.imag / k
    cm_q = (amplitude([r.Cm for r in pitch]) - cm_alpha).imag / k
    print("Theodorsen computed, exact, Cm_q and Cm_alpha_dot", ck, exact, cm_q, cm_adot)
    return ck, exact, cm_q, cm_adot


def test_theodorsen_heave_and_quarter_chord_moment():
    """T. Theodorsen (1935), NACA Report 496."""
    ck, exact, cm_q, cm_adot = _theodorsen_response(16, 100)
    assert abs(ck - exact) < 0.1 * abs(exact)
    assert cm_q == pytest.approx(-np.pi / 4, rel=0.15)
    assert cm_adot == pytest.approx(-np.pi / 4, rel=0.15)


@pytest.mark.slow
def test_theodorsen_time_refinement():
    """Check the raw errors and the Richardson limit on a finer chord mesh."""
    samples = [50, 100, 200]
    results = [_theodorsen_response(32, n) for n in samples]
    ck, exact, cm_q, cm_adot = results[-1]
    assert all(abs(row[2] + np.pi / 4) < 0.15 * np.pi / 4 for row in results)
    errors = np.array([[abs(row[0] - exact), abs(row[3] + np.pi / 4)] for row in results])
    assert np.all(np.diff(errors, axis=0) < 0)

    def limit(values):
        estimate = order_and_extrapolation(values, samples)
        print("Time order and limit", estimate.observed_order, estimate.f_extrapolated)
        assert estimate.state == "monotonic"
        return estimate.f_extrapolated

    ck = complex(limit([r[0].real for r in results]), limit([r[0].imag for r in results]))
    cm_adot = limit([r[3] for r in results])
    assert abs(ck - exact) < 0.1 * abs(exact)
    assert cm_q == pytest.approx(-np.pi / 4, rel=0.15)
    assert cm_adot == pytest.approx(-np.pi / 4, rel=0.15)


@pytest.mark.parametrize("axis,refine", [
    ("impulsive", False), ("z", False), ("pitch", False),
    pytest.param("z", True, marks=pytest.mark.slow),
    pytest.param("pitch", True, marks=pytest.mark.slow),
])
def test_thin_wing_against_time_rings(axis, refine):
    ac = _wing(ar=6, section="0004", n_span=4)
    if axis == "impulsive":
        cond = vt.FlightCondition(V_inf=10, alpha=0.03)
        march = _march(ac, cond, 16)
        loads = [march.advance() for _ in range(81)]
        dt, motion = march.dt, {}
        start = 8
        coarse = None
    else:
        cond, dt, pose, _, loads = _harmonic(ac, axis, 0.5, 80)
        coarse = None
        if refine:
            coarse = loads
            _, _, _, _, fine = _harmonic(ac, axis, 0.5, 160, nc=32)
            loads = fine[::2]
        motion = {axis: pose}
        start = 81
    lattice = build_lattice(ac, n_chord=8, chord_spacing="uniform")
    rings = _solve_time_rings(
        lattice, cond, S_ref=ac.S_ref, b_ref=ac.b_ref, c_ref=ac.c_ref,
        ref_point=ac.ref_point, n_steps=len(loads) - 1, dt=dt, motion=motion, backend="numba",
    )
    for name in ("CL", "Cm", "strip_cl"):
        panel = np.array([getattr(r, name) for r in loads[start:]])
        ring = getattr(rings, name)[start:]
        if name == "strip_cl":
            panel = panel[:, 4]
            ring = ring[:, np.argmin(abs(lattice.qc_mid[:, 1]))]
        peak = np.max(abs(rings.CL[start:]))
        diff = np.max(abs(panel - ring)) / peak
        print("AR 6", axis, name, "max difference / peak CL", diff)
        if coarse is not None:
            base = np.array([getattr(r, name) for r in coarse[start:]])
            if name == "strip_cl":
                base = base[:, 4]
            assert diff < np.max(abs(base - ring)) / peak
        assert diff < (0.04 if name == "Cm" else 0.12)
