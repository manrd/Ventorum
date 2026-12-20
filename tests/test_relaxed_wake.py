"""Checks for the experimental steady wake and the unchanged rigid solve."""

import re
import warnings
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero import loads, system, vortex
from ventorum.aero._wake_paths import Paths
from ventorum.geometry.lattice import CORE_RADIUS_FRACTION
from ventorum.solvers import relaxed_wake as relaxed_module
from ventorum.solvers.relaxed_wake import _Iteration, _edges, _relax, relax_wake
from ventorum.visualization import plot_relaxed_wake


def _solve(solver="vlm", *, alpha=3.0, beta=0.0, h=None, tail=False, sweep=0.0, shape=None, flap=0.0):
    wing = vt.LiftingSurface(
        name="Wing",
        semi_span=3.0,
        sweep_le=np.deg2rad(sweep),
        sections=[vt.WingSection(y, 1.0, shape=shape) for y in (0.0, 1.0)],
        controls=[vt.ControlSurface(deflection=np.deg2rad(flap))] if flap else [],
    )
    surfaces = [wing]
    if tail:
        surfaces.append(
            vt.LiftingSurface(
                name="Tail",
                semi_span=1.4,
                position=np.array([3.5, 0.0, 0.6]),
                n_panels=4,
                sections=[vt.WingSection(y, 0.5) for y in (0.0, 1.0)],
            )
        )
    settings = vt.SolverSettings(
        solver_type=solver, n_panels=5, spacing="uniform", tolerance=1e-12, n_chord=4 if solver == "vlm" else 1
    )
    flow = vt.FlightCondition(V_inf=21.0, alpha=np.deg2rad(alpha), beta=np.deg2rad(beta), h=h)
    return vt.analyze(vt.Aircraft(surfaces=surfaces), flow, settings)


@pytest.mark.parametrize("solver", ["vlm", "linear", "nonlinear"])
def test_default_bits_and_opt_in(solver):
    before = _solve(solver)
    gamma = before.details["gamma"].copy()
    totals = before.totals.to_dict()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        wake = relax_wake(before, length=1.0)
    assert not [w for w in record if "leakage" in str(w.message)]
    after = _solve(solver)
    assert totals == before.totals.to_dict() == after.totals.to_dict()
    assert np.array_equal(gamma, before.details["gamma"])
    assert np.array_equal(gamma, after.details["gamma"])
    assert wake.converged and wake.residual_history[-1] < 1e-5
    assert wake.dispatch["device"] == "cpu" and "curved" in wake.dispatch["reason"]
    assert "experimental" in wake.trust_note.lower()
    assert f"leakage in this run is {100 * wake.face_residual:.3g}% of flight speed" in wake.trust_note
    limit = relaxed_module.FACE_LEAKAGE_LIMIT
    assert wake.face_residual <= limit
    assert f"at or below {100 * limit:.3g}% of flight speed" in wake.trust_note
    # The note gives numbers from this run and the limit only.
    assert re.findall(r"[\d.]+%", wake.trust_note) == [f"{100 * limit:.3g}%", f"{100 * wake.face_residual:.3g}%"]
    assert np.max(abs(wake.gamma - gamma)) > 1e-6
    assert wake.totals.CL != before.totals.CL
    assert np.all(wake.nodes[0][:2, :, 2] == 0)
    assert np.any(abs(wake.nodes[0][2:, :, 2]) > 1e-5)


def test_wake_array_above_the_memory_limit_warns(monkeypatch):
    """A wake array above the physical memory gives a warning and is built.

    Owner decision (decision of 2026-12-19: warn and solve when memory is
    short): the wake is not refused.
    """
    before = _solve("vlm")
    monkeypatch.setattr(relaxed_module, "_dense_matrix_limit", lambda: 1)
    with pytest.warns(RuntimeWarning, match="wake array.*bytes"):
        wake = relax_wake(before, length=1.0)
    assert wake.converged


def test_flat_elliptic_wing_and_figure():
    sections = []
    for y in np.linspace(0, 1, 21):
        chord = max(0.01, np.sqrt(1 - y**2))
        sections.append(vt.WingSection(y, chord, x_le=0.25 * (1 - chord)))
    wing = vt.LiftingSurface(semi_span=7 * np.pi / 8, sections=sections)
    settings = vt.SolverSettings(solver_type="vlm", spacing="uniform", n_panels=10, n_chord=3)
    rigid = vt.analyze(wing, alpha_deg=3.5, settings=settings)
    wake = relax_wake(rigid)
    assert wake.converged and wake.residual_history[-1] < 1e-5
    assert abs(wake.totals.CL - rigid.totals.CL) < 0.01
    assert 0.9 < rigid.totals.e < 1.1
    assert abs(wake.totals.e - rigid.totals.e) < 0.04
    assert np.ptp(wake.nodes[0][-1] @ rigid.details["wake_dir"]) < 1e-12
    fig = plot_relaxed_wake(wake)
    try:
        fig.canvas.draw()
        ax = fig.axes[0]
        assert "experimental" in ax.get_title().lower()
        np.testing.assert_allclose(np.asarray(ax.lines[0].get_data_3d()).T, wake.nodes[0][:, 0])
        for i, limits in enumerate((ax.get_xlim(), ax.get_ylim(), ax.get_zlim())):
            coordinates = wake.nodes[0][..., i]
            assert limits[0] <= coordinates.min() <= coordinates.max() <= limits[1]
        assert plot_relaxed_wake(wake, ax=ax) is fig
    finally:
        plt.close(fig)


def _check_rigid_rays(rigid, trial):
    # A single row starts the original rays without any finite wake legs.
    ray = trial.solve(tuple(w[:1] for w in trial.straight))
    np.testing.assert_allclose(ray.gamma, rigid.details["gamma"], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(ray.strip_force, rigid.details["loads"].strip_force, rtol=1e-12, atol=1e-12)
    for key in ("CL", "CDi", "CDi_nearfield", "Cm", "Cl", "Cn", "CY"):
        assert getattr(ray.totals, key) == pytest.approx(getattr(rigid.totals, key), rel=1e-12, abs=1e-14)
    return ray


@pytest.mark.parametrize("solver", ["vlm", "linear", "nonlinear"])
def test_ray_reassembly_and_changed_aft_load(solver):
    rigid = _solve(solver, tail=True, beta=2.0, sweep=6.0)
    trial = _Iteration(rigid, 1.0, 0.2)
    ray = _check_rigid_rays(rigid, trial)
    wake = relax_wake(rigid, length=1.0, step=0.2)
    assert wake.converged
    assert len(wake.nodes) == 2
    tail = rigid.details["lattice"].surfaces[1].strips
    assert abs((wake.strip_force - ray.strip_force)[tail, 2].sum()) > 1e-5
    assert abs(wake.totals.Cn - ray.totals.Cn) > 1e-9
    np.testing.assert_allclose(trial.solve(wake.nodes).gamma, wake.gamma, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("h", [None, 0.6])
def test_flap_force_with_rigid_rays(h):
    rigid = _solve(alpha=4.0, beta=4.0, sweep=20.0, flap=8.0, h=h)
    _check_rigid_rays(rigid, _Iteration(rigid, 1.0, 0.2))


def test_twisted_tapered_wing_with_rigid_rays():
    # The mesh sets the leg force directions before it updates the strip normals.
    wing = vt.LiftingSurface(
        semi_span=6.0,
        sections=[vt.WingSection(0.0, 2.0, twist=np.deg2rad(2.0)), vt.WingSection(1.0, 1.0, twist=np.deg2rad(-2.0))],
    )
    settings = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=4, spacing="uniform", use_symmetry=False)
    rigid = vt.analyze(wing, alpha_deg=6.0, settings=settings)
    _check_rigid_rays(rigid, _Iteration(rigid, 2.0, 0.125))


def test_flap_loads_on_displaced_sheet():
    rigid = _solve(alpha=4.0, beta=4.0, sweep=20.0, flap=8.0)
    lat, stream = rigid.details["lattice"], rigid.details["wake_dir"]
    wake = relax_wake(rigid, length=1.0, step=0.2)
    assert wake.converged
    w = wake.nodes[0]
    assert np.max(abs(np.cross(w[2:] - w[1], stream))) > 1e-5

    # Keep the solved circulation fixed. Replace the original rays of each
    # horseshoe by the finite segments and exit rays in the NumPy field.
    start, end = loads.leg_segments(lat)
    points = np.vstack((lat.force_points, (start + end) / 2))
    sources = system.build_sources(lat, stream, system.make_unknown_map(lat, False))
    straight = rigid.condition.V_inf * stream + np.einsum("ijk,j->ik", vortex._horseshoe_block(points, sources), wake.gamma)
    bent = straight.copy()
    for edge, sign in ((lat.panel_strip, -1), (lat.panel_strip + 1, 1)):
        path = w[:, edge]
        change = vortex.ray_velocity(points, path[-1], sources.wake_dir, lat.rc)
        change -= vortex.ray_velocity(points, path[0], sources.wake_dir, lat.rc)
        for a, b in zip(path[:-1], path[1:]):
            change += vortex.segment_velocity(points, a, b, lat.rc)
        bent += sign * np.einsum("ijk,j->ik", change, wake.gamma)

    # Use the turned normals and scales from the rigid mesh for both fields.
    n = lat.n_panels
    normal, scale, _ = loads.leg_force_rules(lat)
    leg = np.tile(loads.leg_strength(lat, wake.gamma), len(start) // n)
    strength = np.r_[wake.gamma, leg * scale]
    elements = np.vstack((lat.b - lat.a, end - start))
    flow = rigid.condition
    qs = 0.5 * flow.rho * flow.V_inf**2 * rigid.b_ref**2 / rigid.totals.AR

    def integrate(velocity):
        tangent = velocity.copy()
        tangent[n:] -= np.einsum("ij,ij->i", velocity[n:], normal)[:, None] * normal
        force = flow.rho * strength[:, None] * np.cross(tangent, elements)
        strips = np.zeros((lat.n_strips, 3))
        np.add.at(strips, np.tile(lat.panel_strip, len(points) // n), force)
        arm = points - rigid.details["ref_point"]
        pitch = arm[:, 2] @ force[:, 0] - arm[:, 0] @ force[:, 2]
        return strips, pitch / (qs * rigid.c_ref)

    strips, cm = integrate(bent)
    straight_strips, straight_cm = integrate(straight)
    assert np.max(abs(strips - straight_strips)) > 1e-3
    assert abs(cm - straight_cm) > 1e-6
    np.testing.assert_allclose(wake.strip_force, strips, rtol=1e-12, atol=1e-12)
    assert wake.totals.Cm == pytest.approx(cm, rel=1e-12, abs=1e-14)


def test_symmetric_flap_loads_with_rigid_rays():
    # The rigid load integral can mirror the leg velocities even when
    # the circulation solve uses both halves of the wing.
    wing = vt.LiftingSurface(
        semi_span=2.0,
        sweep_le=np.deg2rad(45.0),
        sections=[vt.WingSection(y, 1.0) for y in (0.0, 1.0)],
        controls=[vt.ControlSurface(hinge_x_c=0.75, deflection=np.deg2rad(30.0))],
    )
    aircraft = vt.Aircraft(surfaces=[wing], ref_point=np.array([1.25, 0.0, 0.0]))
    settings = vt.SolverSettings(solver_type="vlm", n_panels=6, n_chord=4, spacing="uniform", use_symmetry=False)
    flow = vt.FlightCondition(V_inf=50.0, alpha=np.deg2rad(10.0), h=0.6)
    rigid = vt.analyze(aircraft, flow, settings)
    _check_rigid_rays(rigid, _Iteration(rigid, 2.0, 0.125))


def test_tangent_follows_flap():
    rigid = _solve(flap=8.0)
    lat = rigid.details["lattice"]
    wake = relax_wake(rigid, length=1.0)
    assert wake.converged
    w = wake.nodes[0]
    np.testing.assert_array_equal(w[0, 1:], lat.te_right)
    last = lat.b[lat.n_chord - 1 :: lat.n_chord]
    assert np.all(w[1, :, 2] < w[0, :, 2])
    np.testing.assert_allclose(np.cross(w[1, 1:] - w[0, 1:], lat.te_right - last), 0.0, atol=1e-14)


def test_wall_and_symmetry():
    rigid = _solve(h=0.7, shape="3409")
    wall = rigid.details["ground"]
    wake = relax_wake(rigid, length=1.0)
    assert wake.converged
    w = wake.nodes[0]
    assert wall.height(w).min() > 0
    np.testing.assert_allclose(w, w[:, ::-1] * [1, -1, 1], atol=1e-11)
    points = np.array([[0.25, -0.2, 0.0], [1.5, 2.8, 0.0], [3.0, 0.1, 0.0]])
    points -= wall.height(points)[:, None] * wall.normal
    trial = _Iteration(rigid, 1.0, 0.125)
    v = trial.velocity(wake.nodes, wake.gamma, points, None)
    np.testing.assert_allclose(v @ wall.normal, 0.0, atol=1e-12)
    assert wake.face_residual > 0.0
    assert np.max(abs(w - relax_wake(_solve(shape="3409"), length=1.0).nodes[0])) > 1e-5


def test_drag_and_leakage_on_displaced_sheet():
    rigid = _solve(h=0.7)
    lat, wall = rigid.details["lattice"], rigid.details["ground"]
    stream = rigid.details["wake_dir"]
    speed = rigid.condition.V_inf
    wake = relax_wake(rigid, length=1.0, step=0.2)
    assert wake.converged
    w = wake.nodes[0]
    strength = wake.gamma.reshape(lat.n_strips, lat.n_chord).sum(axis=1)

    def drag(edges):
        # At zero sideslip, y and the ground normal span the Trefftz plane.
        basis = np.array([[0, 1, 0], wall.normal]).T
        trace = edges @ basis
        ds = np.diff(trace, axis=0)
        targets = trace[:-1] + lat.cp_frac[:, None] * ds
        core2 = (CORE_RADIUS_FRACTION * lat.width) ** 2
        wash = np.zeros_like(strength)
        for sources, sign in ((trace, 1), (wall.reflect_points(edges) @ basis, -1)):
            for ends, sense in ((sources[1:], 1), (sources[:-1], -1)):
                r = targets[:, None] - ends
                # The dot product is unchanged when both r and ds turn
                # through 90 deg to give velocity and normal directions.
                kernel = (r * ds[:, None]).sum(2) / ((r * r).sum(2) + core2)
                wash += sign * sense * (kernel @ strength) / (2 * np.pi)
        area = rigid.b_ref**2 / rigid.totals.AR
        return -(strength @ wash) / (speed**2 * area)

    exit_drag = drag(w[-1])
    assert abs(exit_drag - drag(w[0])) > 1e-8
    assert wake.totals.CDi == pytest.approx(exit_drag, rel=1e-12, abs=1e-14)

    # Use the two diagonals of each free face. Omit the pinned row.
    a, b = w[1:-1, :-1], w[1:-1, 1:]
    c, d = w[2:, 1:], w[2:, :-1]
    points = ((a + b + c + d) / 4).reshape(-1, 3)
    normal = np.cross(c - a, d - b).reshape(-1, 3)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    v = np.tile(speed * stream, (len(points), 1))
    # Sum complete horseshoes and their opposite images. This flat wing
    # has straight surface legs and a single core group.
    assert lat.a_kink is None
    for reflect, sign in ((np.asarray, 1), (wall.reflect_points, -1)):
        field = vortex.segment_velocity(points, reflect(lat.a), reflect(lat.b), lat.rc)
        for edge, bound, sense in ((lat.panel_strip, lat.a, -1), (lat.panel_strip + 1, lat.b, 1)):
            path = reflect(w[:, edge])
            field += sense * vortex.segment_velocity(points, reflect(bound), path[0], lat.rc)
            for start, end in zip(path[:-1], path[1:]):
                field += sense * vortex.segment_velocity(points, start, end, lat.rc)
            field += sense * vortex.ray_velocity(points, path[-1], np.tile(stream, (lat.n_panels, 1)), lat.rc)
        v += sign * np.einsum("ijk,j->ik", field, wake.gamma)
    leakage = np.max(abs((v * normal).sum(1))) / speed
    assert leakage > 0.0
    assert wake.face_residual == pytest.approx(leakage, rel=1e-12, abs=1e-14)


def test_bent_path_kernel_matches_numpy_with_image_and_target_cores():
    rigid = _solve(tail=True, beta=2.0, h=1.2)
    lat, wall = rigid.details["lattice"], rigid.details["ground"]
    d = rigid.details["wake_dir"]
    paths = Paths(lat, d, wall)
    nodes = _Iteration(rigid, 0.6, 0.25).straight
    for w in nodes:
        w[1:, :, 2] += np.linspace(-0.03, 0.05, w.shape[1])
    points = lat.cp[::4]
    targets = system.panel_targets(lat, np.arange(lat.n_panels)[::4])

    def reference(p):
        out = np.zeros((len(p), lat.n_panels, 3))
        for surf, w in zip(lat.surfaces, nodes):
            idx = np.flatnonzero(lat.strip_surface[lat.panel_strip] == surf.index)
            edge = lat.panel_strip[idx] - surf.strips.start
            rc = np.hypot(lat.rc[idx], targets.rc[:, None] * (targets.group[:, None] != surf.index))
            for j, sign in ((edge, -1), (edge + 1, 1)):
                out[:, idx] -= sign * vortex.ray_velocity(p, w[0, j], np.tile(d, (len(j), 1)), rc)
                out[:, idx] += sign * vortex.ray_velocity(p, w[-1, j], np.tile(d, (len(j), 1)), rc)
                for a, b in zip(w[:-1], w[1:]):
                    out[:, idx] += sign * vortex.segment_velocity(p, a[j], b[j], rc)
        return out

    ref = reference(points) + wall.reflect_directions(reference(wall.reflect_points(points)))
    tensor = paths.correction(nodes, points, targets)
    assert np.max(abs(tensor - ref)) <= 1e-12 * np.max(abs(ref))
    gamma = rigid.details["gamma"]
    expected = np.einsum("ijk,j->ik", ref, gamma)
    assert np.max(abs(paths.correction(nodes, points, targets, gamma) - expected)) <= 1e-12 * np.max(abs(expected))


def test_no_load_and_iteration_limit():
    null = relax_wake(_solve(alpha=0.0))
    assert null.converged and null.totals.CL == 0 and null.totals.CDi == 0
    assert null.iterations == 3
    assert null.face_residual == 0.0
    assert not np.any(null.nodes[0][..., 2])
    with pytest.warns(RuntimeWarning, match="last iterate"):
        wake = relax_wake(_solve(), max_iterations=1)
    assert not wake.converged and wake.iterations == 1
    assert np.isfinite(wake.gamma).all() and wake.residual_history[-1] > 1e-5


@pytest.mark.parametrize("change", ["circulation", "tail_lift"])
def test_load_change_resets_stable_updates(monkeypatch, change):
    rigid = _solve(tail=True)
    trial = _Iteration(rigid, 0.5, 0.25)
    original = trial.solve
    solved = []
    component_start = 7  # The aircraft coefficients precede the surface lifts.
    if change == "tail_lift":
        initial = original(trial.initial)
        flow = rigid.condition
        up = np.array([-np.sin(flow.alpha), 0.0, np.cos(flow.alpha)])
        qs = 0.5 * flow.rho * flow.V_inf**2 * rigid.b_ref**2 / rigid.totals.AR
        lift = np.bincount(trial.lat.strip_surface, weights=initial.strip_force @ up) / qs
        assert lift.shape == (2,) and np.all(abs(lift) > 1e-7)
        assert initial.outputs.shape == (component_start + len(lift),)
        np.testing.assert_allclose(initial.outputs[component_start:], lift, rtol=1e-12, atol=1e-14)

    def controlled(nodes):
        # After two stable updates, change only one quantity. Keep the
        # new value fixed so the next three updates qualify.
        state = original(nodes)
        if len(solved) >= 3:
            if change == "circulation":
                state.gamma[: trial.lat.n_chord] += 2e-5 * trial.flow.V_inf * trial.c / trial.lat.n_chord
            else:
                state.outputs[component_start + 1] += 2e-7
        solved.append(state)
        return state

    monkeypatch.setattr(trial, "solve", controlled)
    monkeypatch.setattr(trial, "retrace", lambda state, **kwargs: (state.nodes, 0.0))
    with pytest.warns(RuntimeWarning, match="Iteration limit.*last iterate"):
        capped = _relax(trial, 0.5, 5)
    assert not capped.converged and capped.iterations == 5
    assert len(solved) == 6 and capped.gamma is solved[-1].gamma
    solved.clear()
    wake = _relax(trial, 0.5, 6)
    assert wake.converged and wake.iterations == 6
    assert len(solved) == 7 and wake.gamma is solved[-1].gamma


@pytest.mark.parametrize(
    "options", [dict(length=0), dict(step=np.inf), dict(max_iterations=0), dict(max_iterations=2.5), dict(damping=1.1)]
)
def test_invalid_controls(options):
    with pytest.raises(ValueError):
        relax_wake(_solve(), **options)


def test_no_silent_change_of_method():
    with pytest.raises(ValueError, match="lattice"):
        relax_wake(vt.analyze(vt.LiftingSurface(), solver="fourier", n_panels=8))
    rigid = _solve()
    rigid.condition.p = 0.1
    with pytest.raises(ValueError, match="rates"):
        relax_wake(rigid)
    with pytest.raises(ValueError, match="freestream"):
        rigid = _solve()
        rigid.details["wake_dir"] = np.array([1.0, 0.0, 0.0])
        relax_wake(rigid)
    with pytest.warns(RuntimeWarning, match="wake array"):
        with pytest.raises(MemoryError, match="wake array.*memory estimate"):
            relax_wake(_solve(), step=1e-20)


def test_fixed_points_with_ground_and_section_loads():
    foil = vt.LinearAirfoil(a0=5.9, Cd0=0.009, Cm0=-0.02)
    wing = vt.LiftingSurface(sections=[vt.WingSection(y, 1.0, airfoil=foil) for y in (0.0, 1.0)])
    settings = vt.VLMSettings(solver_type="vlm", n_panels=6, n_chord=3, fixed_control_points=True)
    result = vt.analyze(wing, vt.FlightCondition(alpha=0.06, h=0.95), settings)
    trial = _Iteration(result, 1.0, 0.125)
    ray = trial.solve(tuple(w[:1] for w in trial.straight))
    for key in ("CL", "CDp", "CD_total", "Cm"):
        assert getattr(ray.totals, key) == pytest.approx(getattr(result.totals, key), rel=1e-12, abs=1e-14)
    wake = relax_wake(result, length=1.0)
    assert wake.converged and wake.totals.CD_total == wake.totals.CDi + wake.totals.CDp


def test_reject_wall_contact_fold_and_tail_cut():
    trial = _Iteration(_solve(h=1.0, tail=True), 1.0, 0.125)
    bad = [w.copy() for w in trial.initial]
    bad[0][-1, :, 2] = -2.0
    with pytest.raises(ValueError, match="ground"):
        trial.check(bad, trial.initial)
    bad = [w.copy() for w in trial.initial]
    bad[0][-1, 0:2] = bad[0][-1, [1, 0]]
    with pytest.raises(ValueError, match="fold"):
        trial.check(bad, trial.initial)
    bad = [w.copy() for w in trial.initial]
    bad[0][2:, :, 2] += 0.8
    with pytest.raises(ValueError, match="contact"):
        trial.check(bad, trial.initial)
    with pytest.raises(ValueError, match="continuous"):
        _edges(np.zeros((3, 3)), np.ones((3, 3)))


def _bent_tail(z, *, camber=False):
    wing = vt.LiftingSurface(name="Wing", semi_span=24.0, sections=[vt.WingSection(y, 1.0) for y in (0.0, 1.0)])
    tail = vt.LiftingSurface(
        name="Tail",
        semi_span=1.2,
        position=np.array([2.0, 0.0, z]),
        incidence=0.0 if camber else np.deg2rad(-5.0),
        sections=[vt.WingSection(y, 1.0, shape="3409" if camber else None) for y in (0.0, 1.0)],
        controls=[] if camber else [vt.ControlSurface(hinge_x_c=0.75, deflection=np.deg2rad(8.0))],
    )
    flow = vt.FlightCondition(V_inf=20.0, alpha=0.0)
    settings = vt.SolverSettings(solver_type="vlm", n_panels=4, spacing="uniform", n_chord=4)
    return vt.analyze(vt.Aircraft(surfaces=[wing, tail]), flow, settings)


@pytest.mark.parametrize("z, camber", [(-0.0407975237, False), (-0.0266, True)])
def test_initial_sheet_cuts_bent_tail(z, camber):
    rigid = _bent_tail(z, camber=camber)
    lat = rigid.details["lattice"]
    tail = lat.surfaces[1].strips
    panels = slice(tail.start * lat.n_chord, tail.stop * lat.n_chord)
    # A chord between bound points misses the crossing at z = 0 m.
    assert lat.le_left[tail, 2].max() < 0 and lat.te_left[tail, 2].max() < 0
    assert lat.a[panels, 2].max() < 0 < lat.a_kink[panels, 2].max()
    with pytest.raises(ValueError, match="contact of wake 0 with surface 1"):
        relax_wake(rigid, length=1.0, step=0.125)


def test_separated_tail_and_swept_contact():
    rigid = _bent_tail(-0.14)
    wake = relax_wake(rigid, length=1.0, step=0.125)
    assert wake.converged
    trial = _Iteration(rigid, 1.0, 0.125)
    below = [w.copy() for w in trial.initial]
    below[0][2:, :, 2] = -0.25
    trial.check(below, below)
    with pytest.raises(ValueError, match="contact of wake 0 with surface 1"):
        trial.check(below, trial.initial)


def test_blocked_update_at_hinge_keeps_initial_solution(monkeypatch):
    # Set the hinge just below the initial sheet. Even the smallest trial
    # step reaches the hinge but stays above all the bound points.
    trial = _Iteration(_bent_tail(-0.043579), 1.0, 0.125)
    initial = trial.solve(trial.initial)
    target = [w.copy() for w in trial.initial]
    target[0][2:, :, 2] = -0.002
    original = trial.retrace

    def towards_hinge(state, *, faces=False):
        return original(state, faces=True) if faces else (target, 0.002)

    monkeypatch.setattr(trial, "retrace", towards_hinge)
    with pytest.warns(RuntimeWarning, match="contact of wake 0 with surface 1.*last iterate"):
        wake = _relax(trial, 0.5, 1)
    assert not wake.converged and wake.iterations == 0
    np.testing.assert_array_equal(wake.nodes[0], initial.nodes[0])
    np.testing.assert_allclose(wake.gamma, initial.gamma, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("field", ["a_kink", "b_kink", "cp"])
def test_contact_at_one_outer_panel_point(field):
    rigid = _bent_tail(-0.04, camber=True)
    lat = rigid.details["lattice"]
    nodes = getattr(lat, field).copy()
    first = lat.surfaces[1].strips.start * lat.n_chord
    nodes[first if field == "a_kink" else -lat.n_chord, 2] = 0.001
    rigid.details["lattice"] = replace(lat, **{field: nodes})
    with pytest.raises(ValueError, match="contact of wake 0 with surface 1"):
        relax_wake(rigid, length=1.0)


def test_flap_hinge_outside_leg_chain():
    rigid = _bent_tail(-0.0407975237)
    lat = rigid.details["lattice"]
    # Isolate the hinge geometry that remains when the leg nodes omit it.
    assert lat.geom_cache["flap_hinges"][lat.surfaces[1].strips.start][0][2] > 0
    rigid.details["lattice"] = replace(lat, a_kink=None, b_kink=None)
    with pytest.raises(ValueError, match="contact of wake 0 with surface 1"):
        relax_wake(rigid, length=1.0)


def test_projected_tip_keeps_physical_camber_for_contact():
    rigid = _bent_tail(-0.04, camber=True)
    lat = rigid.details["lattice"]
    # A projected tip stores the physical profile separately from the
    # vortex legs. Give just the outermost edge a point above the sheet.
    frame = lat.camber_frames[1].copy()
    height = np.zeros((len(frame["le"]), 1))
    height[-1, 0] = 0.05
    frame["profile_points"] = (np.array([0.4]), height)
    rigid.details["lattice"] = replace(lat, camber_frames=[lat.camber_frames[0], frame])
    with pytest.raises(ValueError, match="contact of wake 0 with surface 1"):
        relax_wake(rigid, length=1.0)


def test_invalid_update_keeps_last_solved_state(monkeypatch):
    rigid = _solve()
    trial = _Iteration(rigid, 1.0, 0.125)
    initial = trial.solve(trial.initial)
    original = _Iteration.check

    def blocked(self, nodes, old):
        original(self, nodes, old)
        if nodes is not old:
            raise ValueError("Blocked step.")

    monkeypatch.setattr(_Iteration, "check", blocked)
    with pytest.warns(RuntimeWarning, match="Blocked step"):
        wake = relax_wake(rigid, length=1.0)
    assert not wake.converged and wake.iterations == 0
    np.testing.assert_array_equal(wake.nodes[0], initial.nodes[0])
    np.testing.assert_allclose(wake.gamma, initial.gamma, rtol=1e-12, atol=1e-14)


def test_reverse_flow_has_no_streamwise_update(monkeypatch):
    rigid = _solve()
    original = _Iteration.velocity

    def reverse(self, nodes, gamma, points, targets):
        if points is self.points:
            return original(self, nodes, gamma, points, targets)
        return np.broadcast_to(-self.e, points.shape)

    monkeypatch.setattr(_Iteration, "velocity", reverse)
    with pytest.warns(RuntimeWarning, match="downstream velocity"):
        wake = relax_wake(rigid)
    assert not wake.converged and wake.iterations == 0
    assert np.isinf(wake.residual_history[-1])
    fig = plot_relaxed_wake(wake)
    try:
        assert "last iterate" in fig.axes[0].get_title()
    finally:
        plt.close(fig)


def test_sheet_contact_and_bad_release():
    rigid = _solve(tail=True)
    trial = _Iteration(rigid, 1.0, 0.125)
    trial.solids = []
    with pytest.raises(ValueError, match="between wakes"):
        trial.check([trial.initial[0]] * 2, [trial.initial[0]] * 2)
    bad = [w.copy() for w in trial.initial]
    bad[0][-1, 0, 2] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        trial.check(bad, trial.initial)
    lat = rigid.details["lattice"]
    first = lat.surfaces[0]

    joined = replace(first, edge_joined=np.ones(len(first.edge_te), dtype=bool))
    rigid.details["lattice"] = replace(lat, surfaces=[joined, *lat.surfaces[1:]])
    with pytest.raises(ValueError, match="joined"):
        relax_wake(rigid)
    rigid.details["lattice"] = replace(lat, a=lat.a + [2.0, 0.0, 0.0], b=lat.b + [2.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="downstream"):
        relax_wake(rigid)


def _swept_flap(flap, h=None):
    # The swept flapped wing of the theory manual, free air or h = 0.6 m.
    wing = vt.LiftingSurface(
        semi_span=2.0,
        sweep_le=np.deg2rad(45.0),
        sections=[vt.WingSection(y, 1.0) for y in (0.0, 1.0)],
        controls=[vt.ControlSurface(hinge_x_c=0.75, deflection=np.deg2rad(flap))],
    )
    aircraft = vt.Aircraft(surfaces=[wing], ref_point=np.array([1.25, 0.0, 0.0]))
    settings = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=4, spacing="uniform", use_symmetry=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return vt.analyze(aircraft, vt.FlightCondition(V_inf=50.0, alpha=np.deg2rad(10.0), h=h), settings)


def _leakage_warnings(record):
    return [str(w.message) for w in record if issubclass(w.category, RuntimeWarning) and "leakage" in str(w.message)]


def test_large_face_leakage_is_not_converged():
    rigid = _swept_flap(30.0)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        wake = relax_wake(rigid)
    limit = relaxed_module.FACE_LEAKAGE_LIMIT
    # The paths and loads meet the iteration test. Only the leakage fails.
    assert wake.iterations < 200 and wake.residual_history[-1] < 1e-5
    assert wake.face_residual > limit
    assert wake.converged is False
    (message,) = _leakage_warnings(record)
    assert f"peak face leakage {100 * wake.face_residual:.3g}%" in message
    assert f"above the limit of {100 * limit:.3g}% of flight speed" in message
    assert message == wake.trust_note


@pytest.mark.parametrize("above", [False, True])
def test_face_leakage_limit_boundary(monkeypatch, above):
    limit = relaxed_module.FACE_LEAKAGE_LIMIT
    assert limit == 0.25
    value = float(np.nextafter(limit, 1.0)) if above else limit
    rigid = _solve()
    reference = relax_wake(rigid, length=1.0)
    trial = _Iteration(rigid, 1.0, 0.125)
    original = trial.retrace

    def leakage(state, *, faces=False):
        target, error = original(state, faces=faces)
        return (target, value) if faces else (target, error)

    monkeypatch.setattr(trial, "retrace", leakage)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        wake = _relax(trial, 0.5, 200)
    assert wake.face_residual == value
    assert wake.converged is (not above)
    messages = _leakage_warnings(record)
    assert len(messages) == above
    if above:
        assert "above the limit of 25% of flight speed" in messages[0]
    # The limit changes the flag, the note and the warning only.
    assert wake.iterations == reference.iterations
    assert wake.residual_history == reference.residual_history
    np.testing.assert_array_equal(wake.gamma, reference.gamma)
    np.testing.assert_array_equal(wake.strip_force, reference.strip_force)
    for mine, theirs in zip(wake.nodes, reference.nodes, strict=True):
        np.testing.assert_array_equal(mine, theirs)
    assert wake.totals.to_dict() == reference.totals.to_dict()


def test_path_failure_with_large_leakage_gives_one_warning(monkeypatch):
    rigid = _solve()
    trial = _Iteration(rigid, 1.0, 0.125)
    original = trial.retrace

    def leakage(state, *, faces=False):
        return (original(state)[0], 0.5) if faces else original(state)

    monkeypatch.setattr(trial, "retrace", leakage)
    with pytest.warns(RuntimeWarning) as record:
        wake = _relax(trial, 0.5, 1)
    (message,) = [str(w.message) for w in record]
    assert not wake.converged
    assert "Iteration limit." in message and "above the limit of 25%" in message


DOCS = Path(__file__).resolve().parents[1] / "docs"
SECTIONS = {
    "theory/vortex_lattice": ("relaxed-wake-flap", "relaxed-wake-clearance"),
    "user/solvers": ("relaxed-wake-length", "relaxed-wake-clearance"),
}


@pytest.mark.parametrize("page", sorted(SECTIONS))
def test_wake_pages_use_generated_numbers(page):
    text = (DOCS / f"{page}.md").read_text(encoding="utf-8")
    values = (DOCS / "_measured.inc").read_text(encoding="utf-8")
    for section in SECTIONS[page]:
        directive = (
            f":::{{include}} ../_measured.inc\n:start-after: <!-- {section}:start -->\n"
            f":end-before: <!-- {section}:end -->\n:::"
        )
        assert text.count(directive) == 1
        assert values.count(f"<!-- {section}:start -->") == values.count(f"<!-- {section}:end -->") == 1
    # These study values came from runs that the repository cannot repeat
    # or that the generated sections now give.
    for typed in ("10.4%", "30.5%", "259.3%", "10 of 21", "51.2%", "49.3%", "-0.0010562"):
        assert typed not in text


@pytest.mark.slow
def test_generated_wake_numbers_are_current():
    from validation import document_numbers as numbers

    values = (DOCS / "_measured.inc").read_text(encoding="utf-8")
    sections = numbers.relaxed_wake_sections()
    assert set(sections) == {"relaxed-wake-flap", "relaxed-wake-length", "relaxed-wake-clearance"}
    for key, body in sections.items():
        assert f"<!-- {key}:start -->\n{body}\n<!-- {key}:end -->" in values
    assert "downstream velocity" in sections["relaxed-wake-clearance"]
    assert "False" in sections["relaxed-wake-flap"]


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("solver", ["vlm", "linear", "nonlinear"])
def test_gpu_rigid_to_cpu_relaxation(solver):
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    old, precision = gpu.get_device(), gpu._precision
    try:
        gpu.set_device("gpu")
        gpu.set_precision("float64")
        rigid = _solve(solver)
        assert rigid.details["device"] == "gpu"
        wake = relax_wake(rigid, length=1.0)
        assert wake.converged and wake.dispatch["device"] == "cpu"
        assert gpu.get_device() == "gpu"
        gpu.set_device("cpu")
        ref = relax_wake(_solve(solver), length=1.0)
        np.testing.assert_allclose(wake.nodes[0], ref.nodes[0], rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(wake.gamma, ref.gamma, rtol=1e-12, atol=1e-14)
    finally:
        gpu.set_device(old)
        gpu.set_precision(precision)
