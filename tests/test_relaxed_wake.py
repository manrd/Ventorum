"""Checks for the experimental steady wake and the unchanged rigid solve."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero import system, vortex
from ventorum.aero._wake_paths import Paths
from ventorum.solvers.relaxed_wake import _Iteration, _edges, relax_wake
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
    wake = relax_wake(before, length=1.0)
    after = _solve(solver)
    assert totals == before.totals.to_dict() == after.totals.to_dict()
    assert np.array_equal(gamma, before.details["gamma"])
    assert np.array_equal(gamma, after.details["gamma"])
    assert wake.converged and wake.residual_history[-1] < 1e-5
    assert wake.dispatch["device"] == "cpu" and "curved" in wake.dispatch["reason"]
    assert "experimental" in wake.trust_note.lower()
    assert np.max(abs(wake.gamma - gamma)) > 1e-6
    assert wake.totals.CL != before.totals.CL
    assert np.all(wake.nodes[0][:2, :, 2] == 0)
    assert np.any(abs(wake.nodes[0][2:, :, 2]) > 1e-5)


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


@pytest.mark.parametrize("solver", ["vlm", "linear", "nonlinear"])
def test_ray_reassembly_and_changed_aft_load(solver):
    rigid = _solve(solver, tail=True, beta=2.0, sweep=6.0)
    trial = _Iteration(rigid, 1.0, 0.2)
    ray = trial.solve(tuple(w[:1] for w in trial.straight))
    np.testing.assert_allclose(ray.gamma, rigid.details["gamma"], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(ray.strip_force, rigid.details["loads"].strip_force, rtol=1e-12, atol=1e-12)
    for key in ("CL", "CDi", "CDi_nearfield", "Cm", "Cl", "Cn", "CY"):
        assert getattr(ray.totals, key) == pytest.approx(getattr(rigid.totals, key), rel=1e-12, abs=1e-14)
    wake = relax_wake(rigid, length=1.0, step=0.2)
    assert wake.converged
    assert len(wake.nodes) == 2
    tail = rigid.details["lattice"].surfaces[1].strips
    assert abs((wake.strip_force - ray.strip_force)[tail, 2].sum()) > 1e-5
    assert abs(wake.totals.Cn - ray.totals.Cn) > 1e-9
    np.testing.assert_allclose(trial.solve(wake.nodes).gamma, wake.gamma, rtol=1e-12, atol=1e-14)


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
    assert not np.any(null.nodes[0][..., 2])
    with pytest.warns(RuntimeWarning, match="last iterate"):
        wake = relax_wake(_solve(), max_iterations=1)
    assert not wake.converged and wake.iterations == 1
    assert np.isfinite(wake.gamma).all() and wake.residual_history[-1] > 1e-5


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
    with pytest.raises(ValueError, match="memory"):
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
    from dataclasses import replace

    joined = replace(first, edge_joined=np.ones(len(first.edge_te), dtype=bool))
    rigid.details["lattice"] = replace(lat, surfaces=[joined, *lat.surfaces[1:]])
    with pytest.raises(ValueError, match="joined"):
        relax_wake(rigid)
    rigid.details["lattice"] = replace(lat, a=lat.a + [2.0, 0.0, 0.0], b=lat.b + [2.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="downstream"):
        relax_wake(rigid)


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
