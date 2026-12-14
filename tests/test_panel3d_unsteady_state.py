"""Panel state, wake output and ground contact during free-flight iterations."""

import numpy as np
import pytest
from test_panel3d_unsteady import _coeffs, _march, _roundoff, _wing
from test_panel3d_unsteady_controls import _flapped
from test_panel3d_unsteady_ground import _ground

import ventorum as vt
from ventorum.core.errors import GroundStrikeError
from ventorum.panel3d.unsteady import _PanelStepper, _prepare_panel_mesh
from ventorum.unsteady import _panel
from ventorum.unsteady.gusts import one_minus_cosine
from ventorum.unsteady.timedomain import _rotation_matrix_321


def test_prepared_mesh_uses_the_same_step_and_counts_as_the_solve():
    ac = _flapped(n_span=4, tip=0.6, part=True)
    cond = vt.FlightCondition(V_inf=10, alpha=0.02)
    settings = vt.SolverSettings(solver_type="panel3d", n_chord=6)
    prepared = _prepare_panel_mesh(ac, cond, settings, longitudinal=True, moving_controls=["flap"])
    march = _PanelStepper.from_aircraft(ac, cond, settings, dt=0.01, backend="numpy", prepared=prepared)
    assert prepared.mesh.half
    assert prepared.dt_default == pytest.approx(0.8 / (6 * cond.V_inf))
    assert march.dt_default == prepared.dt_default
    assert march.dt == 0.01
    loads = march.advance(controls={"flap": 0.03})
    assert len(loads.cp) == len(prepared.mesh.panels)
    assert len(loads.strip_cl) == len(prepared.strip_area) == 2 * len(prepared.mesh.wake_edges)
    assert loads.clearance is None
    assert march.min_ground_clearance() is None


@pytest.mark.parametrize("ground", [False, True])
def test_rejected_control_gust_trials_leave_no_history(ground):
    """Compare repeated trials with an independent march of accepted samples."""
    ac = _flapped(n_span=3, section="0012")
    cond = vt.FlightCondition(V_inf=12, alpha=0.03, h=0.5 if ground else None)

    def gust(points, t):
        return np.column_stack((0.02 * points[:, 0], 0.1 * points[:, 1], np.full(len(points), 0.1 + t)))

    def make():
        return _march(ac, cond, 6, backend="numpy", ground=_ground(ac, cond) if ground else None,
                      gust=gust, initial_wake="steady", moving_controls=["flap"])

    march, reference = make(), make()
    for i in range(4):
        args = dict(z=0.01 * i, pitch=-0.02 * i, z_dot=0.4, controls={"flap": 0.015 * i}, controls_dot={"flap": 0.3})
        target = reference.advance(**args)
        saved = march.save_state()
        corners = march.wake_corners()
        strengths = march.wake_strengths()
        for angle in (-0.08, 0.13):
            march.advance(roll=0.05, pitch=0.02, controls={"flap": angle})
            march.restore_state(saved)
            assert march.step == i
            np.testing.assert_array_equal(march.wake_corners(), corners)
            np.testing.assert_array_equal(march.wake_strengths(), strengths)
        actual = march.advance(**args)
        _roundoff(_coeffs(actual), _coeffs(target))
        for name in ("mu", "mu_dot", "sigma", "cp", "strip_cl"):
            _roundoff(getattr(actual, name), getattr(target, name))
        _roundoff(march.wake_corners(), reference.wake_corners())
        _roundoff(march.wake_strengths(), reference.wake_strengths())
        assert march.n_initial_wake == 3
        assert len(march.wake_strengths()) == i + march.n_initial_wake


def test_repeated_step_restores_stationary_cache_and_uniform_gust_drift():
    ac = _wing()
    cond = vt.FlightCondition(V_inf=15, alpha=0.04)
    march = _march(ac, cond, 6, uniform_gust=lambda t: np.array([0.0, 0.0, max(t - 0.04, 0.0)]))
    for i in range(7):
        saved = march.save_state()
        target = march.advance()
        expected = march.wake_corners()
        assert expected.shape == (i, len(march.strip_area), 4, 3)
        march.restore_state(saved)
        march.advance(y=0.1, z=0.03, yaw=0.02)
        march.restore_state(saved)
        result = march.advance()
        _roundoff(result.cp, target.cp)
        np.testing.assert_array_equal(march.wake_corners(), expected)
        assert march.n_initial_wake == 0
    assert march.solver.factorization_count == 1


@pytest.mark.parametrize("half", [False, True])
def test_wake_in_mean_axes_and_strip_order(half):
    ac = _wing(n_span=3)
    cond = vt.FlightCondition(V_inf=10, alpha=0.05)
    march = _march(ac, cond, 6, longitudinal=half, initial_wake="steady", wake_alignment="body")
    for _ in range(3):
        loads = march.advance()
    assert march.n_initial_wake == 2
    assert loads.peak_onset_speed == pytest.approx(cond.V_inf)
    corners = march.wake_corners()
    strengths = march.wake_strengths()
    assert corners.shape == (2, 6, 4, 3)
    assert strengths.shape == (2, 6)
    _roundoff(corners[:, :, :, 1].mean(axis=2), np.tile(np.arange(-2.5, 3), (2, 1)))
    _roundoff(corners[0, :, :, 0].min(axis=1), np.ones(6))
    _roundoff(corners[1, :, :, 0].max(axis=1), np.full(6, 1.0 + march.solver.wake_length))
    _roundoff(strengths[0], strengths[1])
    _roundoff(strengths[0, 3:], loads.mu_w[:3])
    _roundoff(strengths[0, 2::-1], loads.mu_w[:3])
    assert np.all(np.cross(corners[:, :, 2] - corners[:, :, 0], corners[:, :, 3] - corners[:, :, 1])[..., 2] > 0)


def test_ground_probe_uses_the_thick_moving_surface_without_advancing():
    ac = _flapped(n_span=3, section="0012")
    cond = vt.FlightCondition(V_inf=12, alpha=0.03, h=0.24)
    plane = _ground(ac, cond)
    march = _march(ac, cond, 6, ground=plane, moving_controls=["flap"], longitudinal=True)
    pose = dict(x=0.1, z=-0.04, pitch=0.02, controls={"flap": 0.4})
    distance, point = march.min_ground_clearance(**pose)
    assert distance > 0.0
    assert distance < march.min_ground_clearance(z=pose["z"], pitch=pose["pitch"])[0]
    assert march.step == 0
    assert march.min_ground_clearance(**{**pose, "z": -0.14})[0] < 0.0
    with pytest.raises(GroundStrikeError):
        march.advance(**{**pose, "z": -0.14})
    loads = march.advance(**pose)
    nodes = march.solver._full_mesh.nodes
    pivot = ac.ref_point + np.array([pose["x"], 0.0, pose["z"]]) @ march._axes
    world = pivot + (nodes - ac.ref_point) @ _rotation_matrix_321(0, pose["pitch"], 0).T
    assert distance == pytest.approx(np.min(plane.height(world)))
    assert loads.clearance == pytest.approx(distance)
    assert plane.height(point) == pytest.approx(distance)
    assert np.min(np.linalg.norm(world - point, axis=1)) < 1e-14


@pytest.mark.parametrize("h", [None, 0.5])
@pytest.mark.parametrize("start", ["impulsive", "steady"])
def test_public_free_flight_ignores_restored_junk_trials(monkeypatch, h, start):
    """Insert a restored trial before each advance. The history must not change."""
    ac = _flapped(n_span=4, section="0012")
    cond = vt.FlightCondition(V_inf=20, alpha=0.03, h=h)
    settings = vt.SolverSettings(solver_type="panel3d", n_chord=6)

    def run():
        return vt.free_flight(
            ac, cond, settings, n_steps=8, dofs=("z", "pitch"), initial_state={"pitch_dot": 0.3},
            controls={"flap": lambda t, state: 0.02 - 0.2 * state.pitch}, gust=one_minus_cosine(0.5, 1.5),
            initial_wake=start, store="strengths", mass=400.0, inertia=np.diag([80.0, 120.0, 180.0]),
        )

    plain = run()
    advance = _panel._PanelMarch.advance
    junk = []

    def with_junk(self, *, dd_step=None, rate_step=None, **pose):
        saved = self.save_state()
        try:
            advance(self, dd_step={k: v - 0.05 for k, v in (dd_step or {}).items()},
                    rate_step={k: v + 1.0 for k, v in (rate_step or {}).items()},
                    **{k: v + 0.03 for k, v in pose.items()})
            junk.append(True)
        except GroundStrikeError:
            pass
        self.restore_state(saved)
        return advance(self, dd_step=dd_step, rate_step=rate_step, **pose)

    monkeypatch.setattr(_panel._PanelMarch, "advance", with_junk)
    trial = run()
    assert len(junk) > plain.n_steps
    for key in ("CL", "CD", "CY", "Cl", "Cm", "Cn", "strip_cl", "z", "pitch", "pitch_dot", "subiterations",
                "mu_body", "cp", "mu_wake", "wake_corners"):
        np.testing.assert_array_equal(getattr(trial, key), getattr(plain, key))
