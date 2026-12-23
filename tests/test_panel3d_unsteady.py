"""Free-air time march of closed bodies and lifting wings."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import hankel2

import ventorum as vt
from ventorum.aero.system import freestream_direction, lift_direction, side_direction
from ventorum.core.errors import InputError, ValidityError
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

_AMPLITUDE = 0.005  # Heave [m] or pitch [rad] on a unit chord.


def _roundoff_moment(moment, expected, force, semi_span):
    """Compare a moment [N m] of a symmetric wing with recorded values to round-off.

    The roll and yaw moments are the difference of two equal half wings. Their
    round-off thus follows the largest force [N] times the semi-span [m].
    """
    moment, expected = np.asarray(moment), np.asarray(expected)
    _roundoff(moment[1], expected[1], scale_floor=1.0)
    _roundoff(moment[[0, 2]], expected[[0, 2]], scale_floor=float(np.max(np.abs(force))) * semi_span)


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


def _roundoff(actual, expected, *, scale_floor=0.0):
    # Two float64 paths of the march agree to round-off. On the Linux BLAS
    # of CI the difference reached 1.2e-12 of the largest value, so the
    # bound is 1e-11 of the scale.
    scale = max(scale_floor, np.max(np.abs(expected)))
    np.testing.assert_allclose(actual, expected, atol=max(1e-14, 1e-11 * scale), rtol=0)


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


def test_part_span_flap_uses_the_mesh_strip_areas():
    """Each extra strip at a flap end has its own planform area [m^2]."""
    ac = _wing(ar=8, section="0012", n_span=6, tip=0.6)
    ac.surfaces[0].controls = [vt.ControlSurface(eta_start=0.2, eta_end=0.7, deflection=np.radians(10))]
    cond = vt.FlightCondition(V_inf=30, alpha=np.radians(4))
    march = _march(ac, cond, 8, backend="numpy", initial_wake="steady", wake_alignment="body")
    mesh = march.solver.mesh
    y = mesh.nodes[mesh.wake_edges[:, 2:], 1]
    width = abs(y[:, 1] - y[:, 0])
    chord = 1 - 0.4 * abs(y.mean(axis=1)) / 4
    assert len(width) > 12
    _roundoff(march.strip_area[mesh.strip[mesh.wake_edges[:, 0]]], width * chord)
    assert march.dt == pytest.approx(0.8 / (8 * cond.V_inf))
    first = march.advance()
    assert first.strip_cl.shape == width.shape
    _roundoff(first.mu, march.solver.solve(cond).mu)
    _roundoff(march.advance().strip_cl, first.strip_cl)


@pytest.mark.parametrize("disturbance", ["gust", "pitch"])
def test_steady_start_preserves_a_step_at_time_zero(disturbance):
    """A disturbance at time zero has the same response after one steady sample."""
    ac = _wing(section="2412")
    cond = vt.FlightCondition(V_inf=10, alpha=0.0)
    dt = 1 / (8 * cond.V_inf)
    kw = dict(dt=dt, initial_wake="steady", wake_alignment="body")
    motion = {}
    if disturbance == "gust":
        gust = np.array([0.0, 0.0, 0.5])
        early = _march(ac, cond, 8, uniform_gust=lambda t: gust, **kw)
        late = _march(ac, cond, 8, uniform_gust=lambda t: gust if t >= dt else np.zeros(3), **kw)
    else:
        early, late = [_march(ac, cond, 8, **kw) for _ in range(2)]
        motion["pitch"] = 0.05
    steady = late.advance()
    for i in range(4):
        a, b = early.advance(**motion), late.advance(**motion)
        if i == 0:
            _roundoff(early._strengths[0], steady.mu_w)
            _roundoff(a.mu_dot, (a.mu - steady.mu) / dt)
        _roundoff(a.cp, b.cp)
        _roundoff(_coeffs(a), _coeffs(b))
    assert early.step == 4
    assert early.solver.factorization_count == 1


@pytest.mark.parametrize("n_span", [2, 4])
@pytest.mark.parametrize("initial", ["impulsive", "steady"])
def test_six_axis_direct_solve_and_backend_parity(initial, n_span):
    """Assemble each moving system independently, with all old rows in the RHS."""
    ac = _wing(n_span=n_span, section="0012")
    cond = vt.FlightCondition(V_inf=13, alpha=0.06, beta=0.04)
    ref, compiled = [_march(ac, cond, 6, backend=b, initial_wake=initial) for b in ("numpy", "numba")]
    solver = ref.solver
    x, normals, wake = solver.centroids, solver.normals, solver.wake
    # The default far ratio of the 3D panel solver changed from 5 to 6 (the
    # accuracy rule of the far-field card): the independent reference
    # assembly below uses the ratio of the march solver.
    b, c = influence_matrices(x, solver.body_verts, far_ratio=solver.far_ratio)
    up, lo = wake.wake_up, wake.wake_lo
    wind = np.array([freestream_direction(cond.alpha, cond.beta), side_direction(cond.alpha, cond.beta),
                     lift_direction(cond.alpha)])
    speed = cond.V_inf
    dt = ref.dt
    trans, rates = np.array([0.3, 0.1, -0.5]), np.array([0.15, 0.7, -0.28])
    q = 0.5 * cond.rho * speed**2
    old_rows, old_strength, history = [], [], []
    prev_te = prev_shed = None
    drift = dt * speed * wind[0]
    edge = np.stack([wake.p_left, wake.p_right], axis=1)
    if initial == "steady":
        # The rates start at time zero. Solve the undisturbed mean state
        # first. Only the sheet aft of its shed line is a material row.
        mat = c.copy()
        block = doublet_potential(x, wake.panels, far_ratio=solver.far_ratio)
        mat[:, up] += block
        mat[:, lo] -= block
        mean = np.linalg.solve(mat, b @ (normals @ (speed * wind[0])))
        history.append(mean)
        prev_te = edge - ac.ref_point
        prev_shed = prev_te + [0.25 * dt * speed, 0, 0]
        back = prev_te + [solver.wake_length, 0, 0]
        old_rows.append(np.stack([prev_shed[:, 0], back[:, 0], back[:, 1], prev_shed[:, 1]], axis=1))
        old_strength.append(mean[up] - mean[lo])
    for i in range(5):
        time = i * dt
        angles = time * rates
        offset = time * trans @ wind
        rot = _rotation_matrix_321(*angles)
        omega = _angular_velocity_321(*angles[1:], *rates)
        params = dict(zip(("x", "y", "z", "roll", "pitch", "yaw"), time * np.r_[trans, rates]))
        params.update(zip(("x_dot", "y_dot", "z_dot", "roll_dot", "pitch_dot", "yaw_dot"), np.r_[trans, rates]))
        a, n = ref.advance(**params), compiled.advance(**params)
        for name in ("mu", "mu_w", "sigma", "cp", "velocity", "strip_cl", "F_tot"):
            _roundoff(getattr(n, name), getattr(a, name))
        _roundoff(_coeffs(n), _coeffs(a))

        arms = (x - ac.ref_point) @ rot.T
        onset = (speed * wind[0] - trans @ wind - np.cross(omega, arms)) @ rot
        sigma = -np.sum(onset * normals, axis=1)
        _roundoff(a.sigma, sigma)
        rhs = -b @ sigma
        mat = c.copy()
        te = (edge - ac.ref_point) @ rot.T + offset
        for row in old_rows:
            row += drift
        if prev_te is not None:
            shed = 0.75 * te + 0.25 * (prev_te + drift)
            if prev_shed is not None:
                far = prev_shed + drift
                old_rows.append(np.stack([shed[:, 0], far[:, 0], far[:, 1], shed[:, 1]], axis=1))
                old_strength.append(history[-1][up] - history[-1][lo])
            for row, strength in zip(old_rows, old_strength):
                rhs -= doublet_potential(
                    x, (row - offset) @ rot + ac.ref_point, far_ratio=solver.far_ratio) @ strength
            prev_shed = shed
            row = np.stack([te[:, 0], shed[:, 0], shed[:, 1], te[:, 1]], axis=1)
            block = doublet_potential(x, (row - offset) @ rot + ac.ref_point, far_ratio=solver.far_ratio)
            mat[:, up] += block
            mat[:, lo] -= block
            _roundoff(a.mu_w, a.mu[up] - a.mu[lo])
        prev_te = te
        _roundoff(a.mu, np.linalg.solve(mat, rhs))
        history.append(a.mu)
        derivative = np.zeros_like(a.mu)
        if len(history) == 2:
            derivative = (a.mu - history[0]) / dt
        if len(history) >= 3:
            derivative = (3 * a.mu - 4 * history[-2] + history[-3]) / (2 * dt)
        _roundoff(a.mu_dot, derivative)
        cp = (np.sum(onset**2 - a.velocity**2, axis=1) + 2 * derivative) / speed**2
        _roundoff(a.cp, cp)
        force = (-q * cp * solver.areas)[:, None] * (normals @ rot.T)
        _roundoff(a.F_tot, force.sum(axis=0))
        moments = np.cross((solver._moment_points - ac.ref_point) @ rot.T, force)
        moment = moments.sum(axis=0)
        # The two wings give large roll moments of opposite sign.
        scale = np.max(abs(a.M_tot))
        _roundoff(n.M_tot[0], a.M_tot[0], scale_floor=max(scale, abs(moments[:, 0]).sum()))
        _roundoff(n.M_tot[1:], a.M_tot[1:], scale_floor=scale)
        _roundoff(a.M_tot, moment)
        _roundoff(_coeffs(a), np.r_[wind[[2, 0, 1]] @ a.F_tot,
                                   moment / [-ac.b_ref, ac.c_ref, -ac.b_ref]] / (q * ac.S_ref))
    assert ref.solver.factorization_count == compiled.solver.factorization_count == 1


def test_shed_lines_and_strengths_at_rest():
    """The short attached row leaves a full step between successive shed lines."""
    cond = vt.FlightCondition(V_inf=10, alpha=0.04)
    march = _march(_wing(), cond, 8, wake_alignment="body")
    dx = cond.V_inf * march.dt
    march.advance()
    previous = march.advance()
    for i in range(2, 6):
        current = march.advance()
        assert len(march._rows) == i - 1
        _roundoff(march._strengths[-1], previous.mu_w)
        for age, row in enumerate(reversed(march._rows)):
            x = np.sort(row[:, :, 0] + march.solver.ref_point[0] + i * dx, axis=1)
            expected = 1 + (np.array([0.25, 0.25, 1.25, 1.25]) + age) * dx
            _roundoff(x, np.broadcast_to(expected, x.shape))
        previous = current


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


def test_steady_cut_inside_the_attached_row():
    """A short initial sheet ends before the usual shed line."""
    ac = _wing(section="2412")
    cond = vt.FlightCondition(V_inf=10, alpha=0.0)
    settings = vt.SolverSettings(solver_type="panel3d", n_chord=8, panel_wake_length=0.01)
    march = _PanelStepper.from_aircraft(ac, cond, settings, backend="numba", initial_wake="steady")
    initial = march.advance()
    _roundoff(initial.mu, march.solver.solve(cond).mu)
    assert not march._rows
    march.advance(z=0.001)
    assert len(march._rows) == 1
    _roundoff(march._strengths[0], initial.mu_w)
    end = np.max(march._rows[0][:, :, 0]) + ac.ref_point[0]
    assert end == pytest.approx(1 + settings.panel_wake_length)


def test_zero_gust_keeps_steady_state():
    """A zero gust has the same steady prehistory as zero translation."""
    ac = _wing(section="2412")
    cond = vt.FlightCondition(V_inf=10, alpha=0.0)
    steady = _march(ac, cond, 8, initial_wake="steady")
    gust = _march(ac, cond, 8, initial_wake="steady", uniform_gust=lambda t: np.zeros(3))
    for _ in range(5):
        _roundoff(gust.advance().cp, steady.advance().cp)


def test_positive_mach_is_refused_before_factorization(monkeypatch):
    """The steady solver and the free-air march have the same Mach limit."""
    ac = _wing(n_span=4)
    cond = vt.FlightCondition(V_inf=68.0, mach=0.2)
    with pytest.raises(ValidityError, match="does not support compressibility") as steady:
        vt.analyze(ac, cond, vt.SolverSettings(solver_type="panel3d", n_chord=6))

    def unexpected_factorization(self, mat_a):
        pytest.fail("The panel march factorized the body matrix for positive Mach.")

    monkeypatch.setattr(PanelSolver, "_factorize", unexpected_factorization)
    with pytest.raises(ValidityError) as march:
        _march(ac, cond, 6)
    assert str(march.value) == str(steady.value)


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


@pytest.mark.parametrize("n_chord, text", [(6, "30 % or more"), (8, "30 %"), (20, "13 %"), (24, "10 %"),
                                          (32, "6.7 %"), (48, None)])
def test_cm_alpha_dot_note_is_quantitative_and_conditional(n_chord, text):
    """Give the measured error at the count in use, and no note from 48 panels."""
    from ventorum.unsteady._panel import (
        _CM_ALPHA_DOT_ERROR,
        _CM_ALPHA_DOT_NOTE_LIMIT,
        _cm_alpha_dot_error,
    )

    counts, errors = np.array(_CM_ALPHA_DOT_ERROR, dtype=float).T
    assert np.all(np.diff(counts) > 0) and np.all(np.diff(errors) < 0)
    assert _CM_ALPHA_DOT_NOTE_LIMIT == 48
    assert _cm_alpha_dot_error(20) == pytest.approx(0.128)

    ac = _wing(n_span=4)
    cond = vt.FlightCondition(V_inf=20, alpha=0.03)
    settings = vt.SolverSettings(solver_type="panel3d", n_chord=n_chord)
    result = vt.time_response(ac, cond, settings, n_steps=2)
    notes = [note for note in result.trust_notes if note.startswith("Known limit")]
    if text is None:
        assert notes == []
    else:
        assert len(notes) == 1
        assert f"about {text} from the Theodorsen value" in notes[0]
        assert f"n_chord = {n_chord}" in notes[0]


def test_cm_alpha_dot_note_names_the_tied_step_only_when_tied():
    """The table was measured with the tied step, so an explicit dt drops that phrase."""
    ac = _wing(n_span=4)
    cond = vt.FlightCondition(V_inf=20, alpha=0.03)
    settings = vt.SolverSettings(solver_type="panel3d", n_chord=20)
    tied = vt.time_response(ac, cond, settings, n_steps=2)
    loose = vt.time_response(ac, cond, settings, n_steps=2, dt=0.8 / (20 * cond.V_inf))
    note_t = [note for note in tied.trust_notes if note.startswith("Known limit")]
    note_l = [note for note in loose.trust_notes if note.startswith("Known limit")]
    assert len(note_t) == 1 and "with the tied step" in note_t[0]
    assert len(note_l) == 1 and "with the tied step" not in note_l[0]
    assert "about 13 %" in note_t[0] and "about 13 %" in note_l[0]
    assert any("breaks" in note for note in loose.trust_notes)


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


def _wagner(nc, subdivisions=None, spacing="cosine"):
    """Return the midspan lift ratio at 1, 2, 5 and 10 semichords."""
    ac = _wing(ar=40, section="0004")
    cond = vt.FlightCondition(V_inf=20, alpha=np.radians(2))
    dt = None if subdivisions is None else 1 / (subdivisions * cond.V_inf)
    result = _march(ac, cond, nc, spacing, dt=dt)
    if subdivisions is None:
        subdivisions = nc
        assert result.dt == pytest.approx(1 / (nc * cond.V_inf))
    index = np.array([1, 2, 5, 10]) * subdivisions // 2
    lift = [result.advance().strip_cl[3] for _ in range(index[-1] + 1)]
    steady = _march(ac, cond, nc, spacing, initial_wake="steady").advance().strip_cl[3]
    return np.array(lift)[index] / steady


def _wagner_rings(nc):
    """Use the same finite wing, step [s] and steady wake length [m]."""
    ac = _wing(ar=40, section="0004")
    cond = vt.FlightCondition(V_inf=20, alpha=np.radians(2))
    lattice = build_lattice(ac, n_chord=nc, chord_spacing="uniform")
    kw = dict(S_ref=ac.S_ref, b_ref=ac.b_ref, c_ref=ac.c_ref, ref_point=ac.ref_point, backend="numba")
    rings = _solve_time_rings(lattice, cond, **kw, n_steps=5 * nc)
    steady = _solve_time_rings(lattice, cond, **kw, n_steps=1, initial_wake="steady", initial_wake_length=50.0)
    mid = np.argmin(abs(lattice.qc_mid[:, 1]))
    index = np.array([1, 2, 5, 10]) * nc // 2
    np.testing.assert_allclose(2 * cond.V_inf * rings.time[index], [1, 2, 5, 10], rtol=1e-12)
    return rings.strip_cl[index, mid] / steady.strip_cl[0, mid]


def test_wagner_against_jones_and_chord_refinement():
    # H. Wagner (1925) and R. T. Jones (1940), NACA Report 681.
    s = np.array([1, 2, 5, 10])
    jones = 1 - 0.165 * np.exp(-0.0455 * s) - 0.335 * np.exp(-0.3 * s)
    rings = _wagner_rings(20)
    ratios = np.array([_wagner(nc) for nc in (8, 16, 20, 32)])
    # The lower finite-wing steady lift raises the ratio above the 2D fit.
    print("Wagner, lattice, bias from Jones and chord refinement", rings, rings - jones, ratios)
    assert np.all(rings > jones)
    assert np.max(abs(rings - jones)) < 0.05
    errors = np.linalg.norm(ratios[:-1] - ratios[-1], axis=1)
    assert errors[2] < errors[1] < errors[0]
    assert np.max(abs(ratios[2] - ratios[-1])) < 0.01
    assert np.all(np.diff(abs(ratios - jones), axis=0) < 0)
    assert np.all(np.diff(abs(ratios - rings), axis=0) < 0)
    for row in ratios[1:]:
        assert np.all(np.diff(row) > 0)
        assert np.max(abs(row - jones)) < 0.05
        assert np.max(abs(row - rings)) < 0.05


def test_wagner_chord_refinement_at_fixed_step():
    """Isolate the chord error with a fixed wake step of 0.05 chord."""
    ratios = np.array([_wagner(nc, 20) for nc in (8, 16, 20, 32, 48)])
    print("Wagner, fixed wake step", ratios)
    errors = np.linalg.norm(ratios[:-1] - ratios[-1], axis=1)
    assert np.all(np.diff(errors) < 0)
    assert np.all(np.diff(ratios, axis=0) < 0)
    assert np.all(np.diff(ratios, axis=1) > 0)
    assert np.max(abs(ratios[-2] - ratios[-1])) < 0.01


@pytest.mark.slow
def test_resolved_wagner_against_jones():
    """Refine both the wake and body to resolve the early lift."""
    s = np.array([1, 2, 5, 10])
    jones = 1 - 0.165 * np.exp(-0.0455 * s) - 0.335 * np.exp(-0.3 * s)
    row = _wagner(48, 384)
    print("Refined Wagner", row)
    assert np.all(np.diff(row) > 0)
    assert np.max(abs(row - jones)) < 0.05


# Loads of a small gust march (recorded by a script with the far-field
# default ratio 6). The opt-in Froude-Krylov setting is off by default,
# so these values must not change.
_FK_OFF_COEFFS = [
    [0.02367012568772686, -0.003410694792967691, 4.21135100998298e-18,
     -4.579607038675084e-15, 0.04043322278498862, -5.851136728379968e-17],
    [0.1236306244086483, 8.30758369800851e-05, 5.9070579588002744e-18,
     -1.3207398349647813e-14, 0.0015410736155164252, -2.4031745539877584e-17],
    [0.20031186472709706, 0.0030013480785459567, 6.331814442565174e-18,
     -2.211413947014808e-14, -0.024111359813605494, 2.9808930359892944e-17],
    [0.18770927250951552, 0.0024137216845669576, 8.281977003292332e-19,
     -1.922130451399031e-14, -0.013098061724663289, 3.3211120850469386e-17],
    [0.19939707167112783, 0.0028424897183830368, 5.926898121004261e-18,
     -1.9312753948170395e-14, -0.013052042212793066, 4.465150545187012e-17],
    [0.21059409785521585, 0.0032770782121288975, 8.043747546344836e-18,
     -2.021472127405831e-14, -0.012859067996246578, 7.066550333583208e-17],
]
_FK_OFF_FORCE = [-5.989582794986615, 1.1824308893126911e-14, 309.5528616616502]
_FK_OFF_MOMENT = [1.7829384163719434e-10, -18.902829954482474, -6.232697394220391e-13]
_FK_OFF_STRIP = [0.17026239378260452, 0.21267412056055354, 0.22755297122007823, 0.23188690585731717,
                 0.23188690585743033, 0.22755297122025891, 0.21267412056072815, 0.17026239378275554]


def test_froude_krylov_off_keeps_the_current_loads():
    """The default off setting adds no load: the base loads stay the same."""
    ac = _wing(section="0012", n_span=4)
    cond = vt.FlightCondition(V_inf=20, alpha=np.radians(2))
    settings = vt.SolverSettings(solver_type="panel3d", n_chord=8)
    assert settings.panel_gust_froude_krylov is False
    assert settings.clone().panel_gust_froude_krylov is False

    def gust(points, t):
        return np.broadcast_to(np.array([0.05, 0.0, 0.4 * t]), points.shape)

    march = _march(ac, cond, 8, gust=gust)
    assert not march._froude_krylov and not march.fk_skipped
    rows = []
    for i in range(6):
        loads = march.advance(pitch=0.002 * i, pitch_dot=0.002 / march.dt)
        assert march._fk_load is None
        rows.append(_coeffs(loads))
    _roundoff(np.array(rows), np.array(_FK_OFF_COEFFS), scale_floor=1.0)
    _roundoff(loads.F_tot, _FK_OFF_FORCE)
    _roundoff_moment(loads.M_tot, _FK_OFF_MOMENT, loads.F_tot, 3.0)
    _roundoff(loads.strip_cl, _FK_OFF_STRIP)


def test_body_volume_and_centroid_from_the_closed_mesh():
    """The divergence theorem gives the sphere and ellipsoid volumes."""
    from ventorum.panel3d.unsteady import _body_volume_and_centroid
    from ventorum.reference.analytic3d import ellipsoid_quad_mesh, sphere_quad_mesh

    def mesh_of(nodes, panels):
        return PanelMesh(nodes, panels, np.zeros(len(panels), int), np.full(len(panels), "surface"),
                         np.empty((0, 4), int))

    exact = 4 * np.pi / 3
    volume, centroid = _body_volume_and_centroid(mesh_of(*sphere_quad_mesh(1.0, 36, 72)))
    # The flat panels lie inside the sphere, so the volume is slightly low.
    assert volume == pytest.approx(exact, rel=0.005) and volume < exact
    _roundoff(centroid, np.zeros(3), scale_floor=1.0)

    exact = 4 * np.pi / 3 * 6
    nodes, panels = ellipsoid_quad_mesh(3, 2, 1, 18, 36, spacing="uniform")
    volume, centroid = _body_volume_and_centroid(mesh_of(nodes, panels))
    assert volume == pytest.approx(exact, rel=0.02) and volume < exact
    _roundoff(centroid, np.zeros(3), scale_floor=1.0)

    # A folded half mesh gives the same integral as the full closed wing.
    cond = vt.FlightCondition(V_inf=10, alpha=0.0)
    half = _march(_wing(), cond, 6, longitudinal=True)
    assert half.solver.mesh.half
    volume, centroid = _body_volume_and_centroid(half.solver._full_mesh)
    nodes = half.solver._full_mesh.nodes
    assert volume > 0
    assert abs(centroid[1]) < 1e-12
    assert np.all(centroid > nodes.min(axis=0)) and np.all(centroid < nodes.max(axis=0))


def test_froude_krylov_sphere_adds_the_displaced_mass():
    """A sphere in an accelerating gust: 0.5 rho V dw/dt today, 1.5 with the term."""
    from ventorum.panel3d.unsteady import _body_volume_and_centroid
    from ventorum.reference.analytic3d import sphere_quad_mesh

    nodes, panels = sphere_quad_mesh(1.0, 18, 36)
    mesh = PanelMesh(nodes, panels, np.zeros(len(panels), int), np.full(len(panels), "surface"),
                     np.empty((0, 4), int))
    cond = vt.FlightCondition(V_inf=2.0, alpha=0.0)
    exact = 4 * np.pi / 3
    volume, _ = _body_volume_and_centroid(mesh)
    # At t = 1 s the gust t^3 has an acceleration of 3 m/s^2.
    base, total = {}, {}
    for steps in (16, 32):
        for fk in (False, True):
            march = _PanelStepper(PanelSolver(mesh, backend="numba"), cond, dt=1 / steps,
                                  uniform_gust=lambda t: np.array([0.0, 0.0, t**3]), froude_krylov=fk)
            for _ in range(steps + 1):
                loads = march.advance()
            (total if fk else base)[steps] = loads.F_tot[2]
    scale = cond.rho * exact * 3
    print("Sphere FK force ratios", {k: v / scale for k, v in base.items()},
          {k: v / scale for k, v in total.items()})
    assert base[32] / scale == pytest.approx(0.5, rel=0.02)
    assert total[32] / scale == pytest.approx(1.5, rel=0.02)
    # The added part is the displaced mass of the actual closed mesh.
    for steps in (16, 32):
        assert total[steps] - base[steps] == pytest.approx(cond.rho * volume * 3, rel=0.01)
    assert (abs(total[32] - base[32] - cond.rho * volume * 3)
            < abs(total[16] - base[16] - cond.rho * volume * 3))


def test_froude_krylov_moment_uses_the_volume_centroid():
    """With a pivot off the centre the moment is the force times the arm [N m]."""
    from ventorum.panel3d.unsteady import _body_volume_and_centroid
    from ventorum.reference.analytic3d import sphere_quad_mesh

    nodes, panels = sphere_quad_mesh(1.0, 18, 36)
    mesh = PanelMesh(nodes, panels, np.zeros(len(panels), int), np.full(len(panels), "surface"),
                     np.empty((0, 4), int))
    cond = vt.FlightCondition(V_inf=2.0, alpha=0.0)
    ref = np.array([0.5, 0.0, 0.0])

    def run(fk):
        march = _PanelStepper(PanelSolver(mesh, backend="numba", ref_point=ref), cond, dt=1 / 32,
                              uniform_gust=lambda t: np.array([0.0, 0.0, t**3]), froude_krylov=fk)
        for _ in range(33):
            loads = march.advance()
        return loads

    base, total = run(False), run(True)
    _roundoff(total.F_tot - base.F_tot, [0.0, 0.0, total.F_tot[2] - base.F_tot[2]], scale_floor=1.0)
    _roundoff(total.M_tot - base.M_tot, np.cross([-0.5, 0.0, 0.0], total.F_tot - base.F_tot), scale_floor=1.0)
    # The absolute moment against the analytic value: the volume and centroid
    # of the mesh, the pivot arm and the exact gust acceleration at t = 1 s.
    # The three-point difference of t^3 is 2 dt^2 / 3 below 3 m/s^2, so the
    # bound is 2e-3 relative. A sign error of the force fails here alone.
    volume, centroid = _body_volume_and_centroid(mesh)
    analytic = np.cross(centroid - ref, [0.0, 0.0, cond.rho * volume * 3.0])
    scale = max(1.0, np.max(np.abs(analytic)))
    np.testing.assert_allclose(total.M_tot - base.M_tot, analytic, rtol=2e-3, atol=1e-11 * scale)


def test_froude_krylov_history_survives_a_restored_trial():
    """A rejected trial must not advance the gust acceleration history."""
    ac = _wing()
    cond = vt.FlightCondition(V_inf=15, alpha=0.04)
    kw = dict(uniform_gust=lambda t: np.array([0.0, 0.0, 0.2 + 0.5 * t]), froude_krylov=True)
    march, reference = _march(ac, cond, 6, **kw), _march(ac, cond, 6, **kw)
    for _ in range(5):
        target = reference.advance()
        saved = march.save_state()
        march.advance(z=0.02, pitch=0.01)
        march.restore_state(saved)
        actual = march.advance()
        _roundoff(_coeffs(actual), _coeffs(target))


@pytest.mark.parametrize("ref_x, dt", [(3.0, None), (0.25, 0.1)])
def test_froude_krylov_flags_survive_a_restored_trial(ref_x, dt):
    """A rejected trial must not shift the uniformity flags of a convected gust.

    With the pivot at x = 3 m the front passes the body samples before the
    pivot, so a time level with a non-uniform gust enters the backward
    difference. With dt = 0.1 s the front crosses every sample inside one
    step. If a restore keeps the flags of the trial, the next sample applies
    the term with the front in the difference, and its loads differ from
    the march without trials.
    """
    ac = _wing(section="0012", n_span=4)
    ac.ref_point = np.array([ref_x, 0.0, 0.0])
    ac.compute_reference_values()
    cond = vt.FlightCondition(V_inf=20.0, alpha=np.radians(2.0))
    gust = vt.sharp_edged(amplitude=1.0, direction="vertical", x_front=-0.5)
    settings = vt.SolverSettings(solver_type="panel3d", n_chord=6, panel_gust_froude_krylov=True)
    kw = {} if dt is None else {"dt": dt}

    def make():
        return _PanelStepper.from_aircraft(ac, cond, settings, backend="numba", gust=gust, **kw)

    march, reference = make(), make()
    for _ in range(26 if dt is None else 5):
        target = reference.advance()
        saved = march.save_state()
        march.advance(z=0.02, pitch=0.01)
        march.restore_state(saved)
        actual = march.advance()
        _roundoff(_coeffs(actual), _coeffs(target))
        _roundoff(actual.F_tot, target.F_tot, scale_floor=1.0)
    assert march.fk_skipped and reference.fk_skipped


def test_froude_krylov_volume_follows_a_moving_control():
    """A moving control changes the closed mesh, so the integral is not cached."""
    from ventorum.panel3d.unsteady import _body_volume_and_centroid

    ac = _wing(section="0012", n_span=4)
    ac.surfaces[0].controls = [vt.ControlSurface(name="flap", eta_start=0.0, eta_end=1.0, hinge_x_c=0.8)]
    cond = vt.FlightCondition(V_inf=15, alpha=0.0)
    march = _march(ac, cond, 8, moving_controls=["flap"], froude_krylov=True,
                   uniform_gust=lambda t: np.array([0.0, 0.0, 2.0 * t]))
    assert march._body_volume is None
    march.advance(controls={"flap": 0.0})
    # A junk cache must not reach the load of the moved mesh.
    march._body_volume, march._body_centroid = -1.0, np.zeros(3)
    march.advance(controls={"flap": 0.15})
    volume, _ = _body_volume_and_centroid(march.solver._full_mesh)
    # The linear gust has an acceleration of 2 m/s^2 at every sample.
    _roundoff(march._fk_load[0], [0.0, 0.0, 2.0 * cond.rho * volume])


def test_froude_krylov_note_for_a_non_uniform_gust():
    """A frozen spatial gust has no first-order background acceleration."""
    ac = _wing(n_span=4)
    cond = vt.FlightCondition(V_inf=20, alpha=0.03)

    def shear(points, t):
        return np.column_stack((0.05 * points[:, 0], 0.02 * points[:, 1], np.zeros(len(points))))

    on = vt.SolverSettings(solver_type="panel3d", n_chord=6, panel_gust_froude_krylov=True)
    off = on.clone()
    off.panel_gust_froude_krylov = False
    a = vt.time_response(ac, cond, on, n_steps=5, gust=shear)
    b = vt.time_response(ac, cond, off, n_steps=5, gust=shear)
    assert any("Froude-Krylov" in note and "non-uniform" in note for note in a.trust_notes)
    assert not any("Froude-Krylov" in note for note in b.trust_notes)
    for key in ("CL", "Cm", "strip_cl"):
        np.testing.assert_array_equal(getattr(a, key), getattr(b, key))


def test_froude_krylov_ground_has_no_image_term():
    """Over ground the term is rho V a of the body: the image adds nothing."""
    from ventorum.aero.system import GroundPlane
    from ventorum.panel3d.unsteady import _body_volume_and_centroid

    ac = _wing(section="0012", n_span=4)
    plane = GroundPlane(np.array([0.0, 0.0, 1.0]), -0.5)

    def velocity(t):
        return np.array([0.0, 0.0, 0.4 + 2.0 * t])

    def run(cond, ground, fk):
        kw = {} if ground is None else {"ground": ground}
        march = _march(ac, cond, 8, froude_krylov=fk, uniform_gust=velocity, **kw)
        for _ in range(9):
            loads = march.advance()
        return march, loads

    ground = vt.FlightCondition(V_inf=20, alpha=0.03, h=0.5)
    air = vt.FlightCondition(V_inf=20, alpha=0.03)
    march_g, on_g = run(ground, plane, True)
    _, off_g = run(ground, plane, False)
    _, on_a = run(air, None, True)
    _, off_a = run(air, None, False)
    volume, _ = _body_volume_and_centroid(march_g.solver._full_mesh)
    # The linear gust has a constant acceleration of 2 m/s^2.
    _roundoff(on_g.F_tot - off_g.F_tot, [0.0, 0.0, ground.rho * volume * 2.0])
    # The ground image is not a second body: the increment equals the free-air one.
    _roundoff(on_g.F_tot - off_g.F_tot, on_a.F_tot - off_a.F_tot)


def test_froude_krylov_skips_a_convected_sharp_edged_gust():
    """A convected sharp-edged gust gives no Froude-Krylov load, also after the front.

    When the front has passed the body all samples agree, but the backward
    difference history still includes the non-uniform front. The term must
    be skipped and the trust note reported.
    """
    ac = _wing(section="0012", n_span=4)
    ac.ref_point = np.array([3.0, 0.0, 0.0])
    ac.compute_reference_values()
    cond = vt.FlightCondition(V_inf=20.0, alpha=np.radians(2.0))
    gust = vt.sharp_edged(amplitude=1.0, direction="vertical", x_front=0.0)
    on = vt.SolverSettings(solver_type="panel3d", n_chord=6, panel_gust_froude_krylov=True)
    off = on.clone()
    off.panel_gust_froude_krylov = False
    a = vt.time_response(ac, cond, on, n_steps=22, gust=gust)
    b = vt.time_response(ac, cond, off, n_steps=22, gust=gust)
    assert any("Froude-Krylov" in note and "non-uniform" in note for note in a.trust_notes)
    for key in ("CL", "Cm", "strip_cl"):
        _roundoff(getattr(a, key), getattr(b, key))
    march = _PanelStepper.from_aircraft(ac, cond, on, backend="numba", gust=gust)
    for _ in range(22):
        march.advance()
        if march._fk_load is not None:
            assert np.max(np.abs(march._fk_load[0])) <= 1e-9


@pytest.mark.parametrize("dt, front_speed", [(0.1, None), (0.09, None), (0.03, 60.0)])
def test_froude_krylov_skips_a_front_that_crosses_the_body_inside_one_step(dt, front_speed):
    """A gust front that crosses every sample inside one step gives no Froude-Krylov load.

    With dt = 0.1 s the stream moves 2 m in one step, more than the 1 m chord
    and the pivot at the quarter chord. Every time level then sees a gust that
    is uniform over the samples (zero before the front, the amplitude after
    it), but the gust is not uniform inside the step. Regression: the term
    was applied (+5.73 N, then -2.87 N) without the trust note. With
    dt = 0.09 s one intermediate time is not sufficient. A front with its own
    speed of 60 m/s crosses the chord in one step of 0.03 s, although the
    stream (20 m/s) does not.
    """
    ac = _wing(section="0012", n_span=4)
    cond = vt.FlightCondition(V_inf=20.0, alpha=np.radians(2.0))
    gust = vt.sharp_edged(amplitude=1.0, direction="vertical", x_front=-0.5, V_inf=front_speed)
    on = vt.SolverSettings(solver_type="panel3d", n_chord=6, panel_gust_froude_krylov=True)
    off = on.clone()
    off.panel_gust_froude_krylov = False
    a = vt.time_response(ac, cond, on, n_steps=4, dt=dt, gust=gust)
    b = vt.time_response(ac, cond, off, n_steps=4, dt=dt, gust=gust)
    assert any("Froude-Krylov" in note and "non-uniform" in note for note in a.trust_notes)
    for key in ("CL", "Cm", "strip_cl"):
        _roundoff(getattr(a, key), getattr(b, key))
    march = _PanelStepper.from_aircraft(ac, cond, on, backend="numba", gust=gust, dt=dt)
    for _ in range(5):
        march.advance()
        if march._fk_load is not None:
            assert np.max(np.abs(march._fk_load[0])) <= 1e-9
    assert march.fk_skipped


def test_froude_krylov_uniform_field_keeps_the_term_with_a_long_step():
    """A uniform field keeps the term when the step is longer than the body.

    The field is also sampled inside each step, and those samples agree, so
    the term equals the one of ``uniform_gust`` at the same long step.
    """
    ac = _wing(section="0012", n_span=4)
    cond = vt.FlightCondition(V_inf=20, alpha=0.03)

    def velocity(t):
        return np.array([0.0, 0.0, 0.4 + 2.0 * t])

    def field(points, t):
        return np.broadcast_to(velocity(t), points.shape)

    def run(gust_input, fk):
        march = _march(ac, cond, 8, froude_krylov=fk, dt=0.1, **gust_input)
        for _ in range(4):
            loads = march.advance()
        return march, loads

    march, on_f = run({"gust": field}, True)
    off_f = run({"gust": field}, False)[1]
    on_u = run({"uniform_gust": velocity}, True)[1]
    off_u = run({"uniform_gust": velocity}, False)[1]
    assert not march.fk_skipped
    _roundoff(on_f.F_tot - off_f.F_tot, on_u.F_tot - off_u.F_tot)


def test_froude_krylov_uniform_gust_values_are_unchanged():
    """A uniform gust keeps the recorded Froude-Krylov load values."""
    ac = _wing(section="0012", n_span=4)
    cond = vt.FlightCondition(V_inf=20.0, alpha=np.radians(2.0))
    march = _march(ac, cond, 6, froude_krylov=True,
                   uniform_gust=lambda t: np.array([0.0, 0.0, 0.2 + 0.5 * t]))
    loads = None
    for _ in range(7):
        loads = march.advance()
    _roundoff(loads.F_tot, [-11.091385578689378, -2.6471880243406076e-15, 252.12131009273506],
              scale_floor=1.0)
    _roundoff_moment(loads.M_tot, [-3.387601737848031e-11, -0.9168524545470963, -3.5548278730368477e-13],
                     loads.F_tot, 3.0)
    _roundoff(_coeffs(loads), [0.17166993767152788, -0.00155491304494042, -1.8008081798235424e-18,
                              3.840818296879853e-15, -0.0006237091527531266, 4.030417089610938e-17])


def test_froude_krylov_uniform_field_equals_uniform_gust():
    """A uniform time-varying field gives the same term as uniform_gust."""
    from ventorum.panel3d.unsteady import _body_volume_and_centroid

    ac = _wing(section="0012", n_span=4)
    cond = vt.FlightCondition(V_inf=20, alpha=0.03)

    def velocity(t):
        return np.array([0.0, 0.0, 0.4 + 2.0 * t])

    def field(points, t):
        return np.broadcast_to(velocity(t), points.shape)

    def run(gust_input, fk):
        march = _march(ac, cond, 8, froude_krylov=fk, **gust_input)
        for _ in range(9):
            loads = march.advance()
        return march, loads

    march, on_f = run({"gust": field}, True)
    off_f = run({"gust": field}, False)[1]
    on_u = run({"uniform_gust": velocity}, True)[1]
    off_u = run({"uniform_gust": velocity}, False)[1]
    volume, _ = _body_volume_and_centroid(march.solver._full_mesh)
    _roundoff(on_f.F_tot - off_f.F_tot, on_u.F_tot - off_u.F_tot)
    _roundoff(on_f.F_tot - off_f.F_tot, [0.0, 0.0, cond.rho * volume * 2.0])


@pytest.mark.parametrize("bad", ["yes", 1, None])
def test_froude_krylov_setting_must_be_boolean(bad):
    """A non-boolean setting is refused by the stepper and by the API."""
    with pytest.raises(InputError, match="froude_krylov"):
        _march(_wing(n_span=4), vt.FlightCondition(V_inf=10), 6, froude_krylov=bad)
    settings = vt.SolverSettings(solver_type="panel3d", n_chord=6)
    settings.panel_gust_froude_krylov = bad
    with pytest.raises(InputError, match="froude_krylov"):
        vt.time_response(_wing(n_span=4), vt.FlightCondition(V_inf=10), settings, n_steps=1)


@pytest.mark.slow
@pytest.mark.parametrize("k", [0.5, 1.0])
def test_froude_krylov_wing_table(k):
    """Reproduce the thick-wing table: FK is 1.4, 4.2 and 8.8 % at k = 0.5.

    The term is ``4 k Volume / (S c)`` in units of the gust ratio and it
    doubles from k = 0.5 to k = 1.
    """
    from ventorum.panel3d.unsteady import _body_volume_and_centroid

    w0, samples, nc, ns = 0.01, 200, 32, 3
    expected = {0.5: {"0004": 0.0140, "0012": 0.0424, "0024": 0.0877}}
    for section in ("0004", "0012", "0024"):
        wing = vt.LiftingSurface(
            name="wing", semi_span=20.0, n_panels=ns, spacing="uniform",
            sections=[vt.WingSection(y_frac=f, chord=1.0, shape=section) for f in (0, 1)],
        )
        ac = vt.Aircraft(surfaces=[wing], ref_point=np.array([0.25, 0.0, 0.0]))
        ac.compute_reference_values()
        cond = vt.FlightCondition(V_inf=10, alpha=0)
        omega = 2 * k * cond.V_inf / ac.c_ref
        dt = 2 * np.pi / (samples * omega)
        phase = np.arange(2 * samples + 1) * (omega * dt)
        settings = vt.SolverSettings(solver_type="panel3d", n_chord=nc, panel_chord_spacing="cosine")
        responses = {}
        for fk in (False, True):
            settings.panel_gust_froude_krylov = fk
            march = _PanelStepper.from_aircraft(
                ac, cond, settings, backend="numba", dt=dt,
                uniform_gust=lambda t, omega=omega: np.array([0.0, 0.0, w0 * np.sin(omega * t)]),
            )
            loads = [march.advance() for _ in range(2 * samples + 1)]
            responses[fk] = (2j * np.mean(np.exp(-1j * phase[-samples:])
                                         * np.array([r.CL for r in loads[-samples:]])) / w0 * cond.V_inf)
        volume, _ = _body_volume_and_centroid(march.solver._full_mesh)
        fk_coefficient = 4 * k * (volume / (ac.S_ref * ac.c_ref))
        print("FK wing table", section, k, abs(responses[False]), fk_coefficient,
              fk_coefficient / abs(responses[False]))
        assert abs((responses[True] - responses[False]) - 1j * fk_coefficient) < 0.01 * fk_coefficient
        if k in expected:
            assert fk_coefficient / abs(responses[False]) == pytest.approx(expected[k][section], abs=0.002)


@pytest.mark.parametrize("spacing", ["cosine", "uniform"])
@pytest.mark.parametrize("nc", [16, 20])
def test_wagner_time_refinement(spacing, nc):
    """Successive time-step refinements change the response less and less.

    This does not show convergence to the right value: at a fixed chord
    mesh the limit carries the chord error, and a smaller step alone can
    move the result away from the lattice reference. Convergence needs
    the time step and the chord mesh refined together.
    """
    ratios = [_wagner(nc, sub, spacing) for sub in (None, 2 * nc, 4 * nc)]
    print("Wagner, time refinement", spacing, nc, ratios)
    d1, d2 = np.diff(ratios, axis=0)
    assert np.linalg.norm(d2) < np.linalg.norm(d1)
    assert np.max(abs(d1)) < 0.025


def _harmonic(ac, axis, k, steps_per_period, nc=16, *, default_step=False):
    """Return the motion, phase [rad] and loads for two cycles."""
    cond = vt.FlightCondition(V_inf=10, alpha=0)
    omega = 2 * k * cond.V_inf / ac.c_ref
    dt = 2 * np.pi / (steps_per_period * omega)
    march = _march(ac, cond, nc, dt=None if default_step else dt)
    assert march.dt == pytest.approx(dt)
    phase = np.arange(2 * steps_per_period + 1) * (omega * march.dt)
    motion = _AMPLITUDE * np.sin(phase)
    rate = _AMPLITUDE * omega * np.cos(phase)
    loads = [march.advance(**{axis: a, axis + "_dot": b}) for a, b in zip(motion, rate)]
    return cond, march.dt, motion, phase, loads


def _theodorsen_response(nc, samples, k=0.5, *, default_step=False):
    """Use exp(i omega t) and normalize the rates by c / (2 V)."""
    ac = _wing(ar=40, section="0004", n_span=2)
    _, _, _, phase, heave = _harmonic(ac, "z", k, samples, nc, default_step=default_step)
    _, _, _, _, pitch = _harmonic(ac, "pitch", k, samples, nc, default_step=default_step)

    def amplitude(y):
        return 2j * np.mean(np.exp(-1j * phase[-samples:]) * np.array(y[-samples:])) / _AMPLITUDE

    cl = amplitude([r.strip_cl[2] for r in heave])
    ck = (cl - 2 * np.pi * k**2) / (-4j * np.pi * k)
    exact = hankel2(1, k) / (hankel2(1, k) + 1j * hankel2(0, k))
    cm_alpha = amplitude([r.Cm for r in heave]) / (-2j * k)
    cm_adot = cm_alpha.imag / k
    cm_q = (amplitude([r.Cm for r in pitch]) - cm_alpha).imag / k
    print("Theodorsen", nc, samples, "computed, exact, Cm_q and Cm_alpha_dot", ck, exact, cm_q, cm_adot)
    return ck, exact, cm_q, cm_adot


def test_theodorsen_heave_and_quarter_chord_moment():
    """T. Theodorsen (1935), NACA Report 496."""
    # Check the actual default chord count at the same step as the
    # coarse mesh. The incidence-rate moment needs more than 16 panels.
    coarse, exact, q_coarse, adot_coarse = _theodorsen_response(16, 100)
    assert abs(coarse - exact) < 0.1 * abs(exact)
    assert q_coarse == pytest.approx(-np.pi / 4, rel=0.15)
    ck, exact, cm_q, cm_adot = _theodorsen_response(None, 100)
    assert abs(ck - exact) < abs(coarse - exact)
    assert abs(cm_adot + np.pi / 4) < abs(adot_coarse + np.pi / 4)
    assert abs(ck - exact) < 0.1 * abs(exact)
    assert cm_q == pytest.approx(-np.pi / 4, rel=0.15)
    assert cm_adot == pytest.approx(-np.pi / 4, rel=0.15)


@pytest.mark.slow
def test_theodorsen_time_refinement():
    """Check time refinement alone and the joint space and time limit."""
    samples = [50, 100, 200]
    fixed = [_theodorsen_response(32, n) for n in samples]
    for ck, exact, cm_q, cm_adot in fixed:
        assert abs(ck - exact) < 0.1 * abs(exact)
        assert cm_q == pytest.approx(-np.pi / 4, rel=0.15)
        assert cm_adot == pytest.approx(-np.pi / 4, rel=0.15)
    # At fixed chord count the time limit retains a spatial error. For
    # the thin-airfoil limit refine both at a constant wake to chord step ratio.
    results = [_theodorsen_response(8, 50), _theodorsen_response(16, 100), fixed[-1]]
    ck, exact, cm_q, cm_adot = results[-1]
    assert all(abs(row[2] + np.pi / 4) < 0.15 * np.pi / 4 for row in results)
    errors = np.array([[abs(row[0] - exact), abs(row[3] + np.pi / 4)] for row in results])
    assert np.all(np.diff(errors, axis=0) < 0)

    def limit(values):
        estimate = order_and_extrapolation(values, samples)
        print("Joint order and limit", estimate.observed_order, estimate.f_extrapolated)
        assert estimate.state == "monotonic"
        return estimate.f_extrapolated

    ck = complex(limit([r[0].real for r in results]), limit([r[0].imag for r in results]))
    cm_adot = limit([r[3] for r in results])
    assert abs(ck - exact) < 0.1 * abs(exact)
    assert cm_q == pytest.approx(-np.pi / 4, rel=0.15)
    assert cm_adot == pytest.approx(-np.pi / 4, rel=0.15)


@pytest.mark.slow
def test_theodorsen_default_step_convergence():
    """Use a frequency close to k = 0.5 with full cycles on all three grids."""
    k = 4 * np.pi / 25
    results = [_theodorsen_response(nc, samples, k, default_step=True)
               for nc, samples in ((16, 100), (None, 125), (32, 200))]
    errors = np.array([[abs(ck / exact - 1), abs(4 * adot / np.pi + 1)]
                       for ck, exact, _, adot in results])
    print("Default step, relative errors in C(k) and Cm_alpha_dot", errors)
    assert np.all(np.diff(errors, axis=0) < 0)
    for ck, exact, cm_q, cm_adot in results[1:]:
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
    k = 0.5
    coarse = None
    if axis == "impulsive":
        cond = vt.FlightCondition(V_inf=10, alpha=0.03)
        march = _march(ac, cond, 16)
        loads = [march.advance() for _ in range(81)]
        dt = march.dt
        start = 8
    else:
        cond, dt, _, _, loads = _harmonic(ac, axis, k, 80)
        if refine:
            coarse = loads
            _, _, _, _, fine = _harmonic(ac, axis, k, 160, nc=32)
            loads = fine[::2]
        start = 81
    # March the rings at their exact default step. Sample the same motion
    # on that grid and interpolate the loads at the panel sample times.
    nc = round(ac.c_ref / (cond.V_inf * dt))
    lattice = build_lattice(ac, n_chord=nc, chord_spacing="uniform")
    times = np.arange(len(loads)) * dt
    ring_dt = ac.c_ref / (cond.V_inf * nc)
    steps = int(np.ceil(times[-1] / ring_dt))
    motion = {}
    if axis != "impulsive":
        omega = 2 * k * cond.V_inf / ac.c_ref
        motion = {axis: _AMPLITUDE * np.sin(omega * np.arange(steps + 1) * ring_dt)}
    rings = _solve_time_rings(
        lattice, cond, S_ref=ac.S_ref, b_ref=ac.b_ref, c_ref=ac.c_ref,
        ref_point=ac.ref_point, n_steps=steps, motion=motion, backend="numba",
    )
    assert rings.time[1] == pytest.approx(ring_dt)
    assert rings.time[-1] >= times[-1] - 1e-12
    peak = np.max(abs(np.interp(times[start:], rings.time, rings.CL)))
    for name in ("CL", "Cm", "strip_cl"):
        panel = np.array([getattr(r, name) for r in loads[start:]])
        ring = getattr(rings, name)
        if name == "strip_cl":
            panel = panel[:, 4]
            ring = ring[:, np.argmin(abs(lattice.qc_mid[:, 1]))]
        ring = np.interp(times[start:], rings.time, ring)
        diff = np.max(abs(panel - ring)) / peak
        print("AR 6", axis, name, "max difference / peak CL", diff)
        if coarse is not None:
            base = np.array([getattr(r, name) for r in coarse[start:]])
            if name == "strip_cl":
                base = base[:, 4]
            assert diff < np.max(abs(base - ring)) / peak
        assert diff < (0.04 if name == "Cm" else 0.12)
