"""Check the public source-doublet march and its coupling to flight dynamics."""

import json

import numpy as np
import pytest
from test_panel3d_unsteady import _march, _roundoff, _wing
from test_panel3d_unsteady_controls import _flapped

import ventorum as vt
from ventorum.core.errors import GroundStrikeError, InputError
from ventorum.unsteady.gusts import one_minus_cosine

_BODY = dict(mass=400.0, inertia=np.diag([80.0, 120.0, 180.0]))
_SETTINGS = vt.SolverSettings(solver_type="panel3d", n_chord=8)
_COEFFS = ("CL", "CD", "CY", "Cl", "Cm", "Cn")


@pytest.mark.parametrize("h", [None, 0.5])
@pytest.mark.parametrize("start", ["impulsive", "steady"])
def test_frozen_panel_flight(h, start):
    """A steady trim probe must leave the disturbed first sample intact."""
    ac = _flapped(n_span=4, part=True)
    cond = vt.FlightCondition(V_inf=20, alpha=0.02, h=h)
    kwargs = dict(
        n_steps=4, store="strengths", initial_wake=start,
        motion={"z": lambda t: 0.2 * t, "pitch": lambda t: t**2, "roll": lambda t: t / 3},
        controls={"flap": np.linspace(0, 0.04, 5)},
        gust=one_minus_cosine(0.4, 0.8),
    )
    prescribed = vt.time_response(ac, cond, _SETTINGS, **kwargs)
    frozen = vt.free_flight(ac, cond, _SETTINGS, dofs=(), **_BODY, **kwargs)
    for key in (*_COEFFS, "strip_cl", "gust_velocity", "time", "roll_dot", "z_dot",
                "mu_body", "sigma_body", "cp", "mu_wake", "wake_corners"):
        _roundoff(getattr(frozen, key), getattr(prescribed, key))
    assert np.any(prescribed.controls_dot["flap"])
    assert np.any(prescribed.gust_velocity)
    assert prescribed.n_strips == 16
    for result in (prescribed, frozen):
        assert result.solver_type == "panel3d"
        assert result.gamma_bound is result.gamma_wake is None
        assert result.cp.shape == result.mu_body.shape == result.sigma_body.shape == (result.n_panels,)
        assert result.wake_corners.shape == (*result.mu_wake.shape, 4, 3)
        assert result.mu_wake.shape[1] == result.n_strips
        assert (result.n_initial_wake > 0) == (start == "steady")
        assert result.peak_local_mach > 0
        obj = json.loads(json.dumps(result.to_dict(), allow_nan=False))
        assert obj["solver_type"] == "panel3d"
        assert obj["mu_body"] == result.mu_body.tolist()
        assert obj["mu_wake"] == result.mu_wake.tolist()
        assert obj["cp"] == result.cp.tolist()
        assert obj["sigma_body"] == result.sigma_body.tolist()
    assert ac.surfaces[0].controls[0].deflection == 0


def test_panel_tied_resolution_and_dispatch(monkeypatch):
    """Use the width-weighted mean of a taper. The caller keeps its settings."""
    from ventorum import gpu

    # Check the fallback even on a machine that can run the CUDA march.
    monkeypatch.setattr(gpu, "available", lambda: False)
    ac = _wing(n_span=4, tip=0.6)
    cond = vt.FlightCondition(V_inf=20, alpha=0.03)
    settings = vt.SolverSettings(solver_type="panel3d", panel_backend="gpu")
    done = []
    r = vt.time_response(ac, cond, settings, t_end=0.013, resolution=0.5,
                         progress=lambda i, n: done.append((i, n)))
    assert r.n_chord == 10 and settings.n_chord is None
    assert r.dt == r.dt_default == pytest.approx(0.8 / (10 * cond.V_inf))
    assert r.n_steps == 4 and done == [(i, 4) for i in range(1, 5)]
    assert r.device == "cpu" and r.precision == "float64"
    assert any("CPU" in msg and "GPU" in msg for msg in r.notes)
    assert r.mu_body is r.cp is r.wake_corners is None and "cp" not in r.to_dict()
    assert any("Cm_alpha_dot" in msg and "Theodorsen" in msg and "about 26 %" in msg
               and "n_chord = 10" in msg for msg in r.trust_notes)
    assert any("wake length" in msg for msg in r.trust.warnings)
    assert not any("breaks" in msg for msg in r.trust_notes)
    r2 = vt.free_flight(ac, cond, settings, dt=r.dt, t_end=0.013, dofs=(), **_BODY,
                        initial_wake="steady", initial_wake_length=12.0)
    assert r2.n_chord == 20 and r2.dt_default == pytest.approx(0.5 * r.dt)
    assert r2.initial_wake_length == 12.0
    assert any("breaks" in msg and "dt" in msg for msg in r2.trust.warnings)
    assert not any("short wake length" in msg for msg in r2.trust_notes)


def test_public_prescribed_equals_panel_stepper():
    """The public loads come from the thick surface, including its start sheet."""
    ac = _wing(section="2412", n_span=4)
    cond = vt.FlightCondition(V_inf=20, alpha=0)
    settings = vt.SolverSettings(solver_type="panel3d", panel_backend="numpy", n_chord=8,
                                 use_symmetry=False)
    r = vt.time_response(ac, cond, settings, n_steps=2, initial_wake="steady", store="strengths")
    march = _march(ac, cond, 8, initial_wake="steady", backend="numpy")
    for i in range(3):
        loads = march.advance()
        for key in (*_COEFFS, "strip_cl"):
            _roundoff(getattr(r, key)[i], getattr(loads, key))
    _roundoff(r.cp, loads.cp)
    _roundoff(r.CD[0], r.base.totals.CDi_nearfield)
    assert r.initial_wake_length == march.solver.wake_length


def test_coupled_panel_ground_contact_and_feedback():
    """Stop before the thick skin reaches the plane, with a free heave [m]."""
    ac = _flapped(section="0012", n_span=4)
    cond = vt.FlightCondition(V_inf=20, alpha=0, h=0.15)
    r = vt.free_flight(
        ac, cond, _SETTINGS, n_steps=10, dofs=("z",), initial_state={"z_dot": -4.0},
        controls={"flap": lambda t, state: -0.01 * state.z}, initial_wake="steady",
        store="strengths", **_BODY,
    )
    assert r.ground_contact and r.ground_contact_step == r.n_steps + 1
    assert 1 < r.n_steps < 10 and len(r.time) == len(r.controls["flap"]) == r.n_steps + 1
    assert np.all(r.subiterations[1:] > 1) and np.all(r.residuals[1:] <= 1e-10)
    assert any("clearance" in s for s in r.trust.warnings)
    assert r.cp is not None and r.z[-1] < 0
    with pytest.raises(GroundStrikeError):
        vt.time_response(ac, cond, _SETTINGS, n_steps=1, motion={"z": [0, -0.11]})


@pytest.mark.parametrize("flight", [False, True])
def test_panel_batches_match_single_cases(flight):
    ac = _flapped(n_span=4)
    cond = vt.FlightCondition(V_inf=20, alpha=0.03)
    cases = [{"motion": {"z": lambda t: t**2}}, {"controls": {"flap": [0.01, 0.02, 0.02]}}]
    shared = dict(n_steps=2, resolution=1.5)
    if flight:
        shared.update(_BODY)
        for case in cases:
            case["dofs"] = ("pitch",)
    batch = vt.free_flight_batch if flight else vt.time_response_batch
    single = vt.free_flight if flight else vt.time_response
    results = batch(ac, cond, _SETTINGS, cases=cases, n_jobs=2, **shared)
    for case, result in zip(cases, results, strict=True):
        expected = single(ac, cond, _SETTINGS, **case, **shared)
        assert result.n_chord == 12
        for key in (*_COEFFS, "strip_cl", "pitch_dot"):
            _roundoff(getattr(result, key), getattr(expected, key))
    with pytest.raises(InputError, match=r"cases\[1\]"):
        batch(ac, cond, _SETTINGS, cases=[{}, {"motion": {"bad": [0]}}], n_jobs=1, **shared)


@pytest.mark.parametrize("kind", ["alpha", "gust", "control"])
def test_panel_indicial_differences(kind):
    """Subtract the loaded mean history on the same mesh."""
    ac = _flapped(n_span=4, part=True, delta=0.01)
    cond = vt.FlightCondition(V_inf=20, alpha=0.03, h=0.5)
    control = "flap" if kind == "control" else None
    done = []
    kw = dict(kind=kind, control=control, resolution=1.5, s_end=0.5)
    work = vt.indicial_response(ac, cond, _SETTINGS, estimate_only=True, **kw)
    r = vt.indicial_response(ac, cond, _SETTINGS, progress=lambda i, n: done.append((i, n)), **kw)
    assert work > 0 and r.n_chord == 12 and r.n_steps == 3
    assert done == [(i, 6) for i in range(1, 7)]
    assert json.loads(json.dumps(r.to_dict(), allow_nan=False))["solver_type"] == "panel3d"
    assert np.max(abs(r.CL)) > 0.01
    if kind == "gust":
        assert r.steady is None
    else:
        assert r.steady["CL"] > 0.1
    if kind == "control":
        def history(angle):
            return vt.time_response(
                ac, cond, _SETTINGS, resolution=1.5, n_steps=3, controls={"flap": [angle] * 4},
            )
        pert, base = history(0.01 + r.amplitude), history(0.01)
        _roundoff(r.CL, (pert.CL - base.CL) / r.amplitude)


def test_panel_work_estimate_and_refusals():
    ac = _flapped(n_span=4)
    cond = vt.FlightCondition(V_inf=20, alpha=0)

    def forbidden(*args):
        pytest.fail("The estimate called a user function.")

    def estimate(**kw):
        return vt.time_response(ac, cond, _SETTINGS, estimate_only=True, n_steps=2, **kw)

    assert estimate(motion={"x": forbidden}, controls={"flap": forbidden}, gust=forbidden) > 0
    for kw in (dict(controls={"bad": forbidden}), dict(controls={"flap": [0.0]}),
               dict(gust=True), dict(motion={"q": forbidden}), dict(profile_drag=True),
               dict(resolution=False), dict(resolution=0.01), dict(resolution=np.inf)):
        with pytest.raises(InputError):
            estimate(**kw)
    with pytest.raises(InputError, match="Morino"):
        vt.time_response(ac, cond, vt.SolverSettings(solver_type="panel3d", panel_kutta="unknown"), n_steps=1)
    with pytest.raises(InputError, match="resolution"):
        vt.time_response(ac, cond, n_steps=1, resolution=2.0)


@pytest.mark.parametrize("wake", ["steady", "impulsive"])
def test_initial_panel_command_sets_the_trim(wake):
    """Trim the force and moment at the initial command [rad]."""
    ac = _flapped(section="0012", n_span=4)
    built = _flapped(section="0012", n_span=4, delta=0.025)
    cond = vt.FlightCondition(V_inf=20, alpha=0)
    inputs = dict(n_steps=2, initial_wake=wake, dofs=(), **_BODY)
    moved = vt.free_flight(ac, cond, _SETTINGS, controls={"flap": [0.025] * 3}, **inputs)
    reference = vt.free_flight(built, cond, _SETTINGS, **inputs)
    _roundoff(moved.steady_force_imbalance, reference.steady_force_imbalance)
    _roundoff(moved.steady_moment_imbalance, reference.steady_moment_imbalance)
    if wake == "steady":
        _roundoff(moved.CL, reference.CL)
        _roundoff(moved.Cm, reference.Cm)
        for command in (lambda t: 0.025, lambda t, state: 0.025):
            held = vt.free_flight(ac, cond, _SETTINGS, controls={"flap": command}, **inputs)
            _roundoff(held.CL, reference.CL)
            np.testing.assert_array_equal(held.controls_dot["flap"], 0.0)
    assert ac.surfaces[0].controls[0].deflection == 0.0


def test_indicial_panel_control_with_two_trim_angles():
    """Each surface retains its own control offset [rad]."""
    from test_indicial_control_surfaces import _two_surfaces

    ac = _two_surfaces(4.0)
    for surface in ac.surfaces:
        for section in surface.sections:
            section.shape = "0012"
    cond = vt.FlightCondition(V_inf=20, alpha=0.0)
    result = vt.indicial_response(ac, cond, _SETTINGS, kind="control", control="flap", s_end=0.5)
    assert np.all(np.isfinite(result.strip_cl))
    assert result.steady["CL"] > 0 and result.CL[-1] > 0
    assert ac.surfaces[1].controls[0].deflection == pytest.approx(np.radians(4))


def test_panel_peak_mach_and_small_clearance_belong_to_the_motion():
    wing = _wing(n_span=4).surfaces[0]
    cond = vt.FlightCondition(V_inf=20, alpha=0.0, h=0.55)
    with pytest.warns(RuntimeWarning, match="Peak local onset Mach"):
        r = vt.time_response(wing, cond, _SETTINGS, n_steps=2, motion={"z": [0.0, 0.5, -0.44]})
    assert r.peak_local_mach > 0.3 and r.peak_local_mach_time == r.time[-1]
    assert any("clearance" in msg for msg in r.trust_notes)
    assert r.trust.score <= r.base.totals.trust.score
    assert not any("Peak local onset" in msg for msg in r.base.totals.trust.warnings)


def test_panel_indicial_control_at_a_travel_limit():
    """Use the one-sided steady difference within the deflection range."""
    cond = vt.FlightCondition(V_inf=20, alpha=0.0)
    kw = dict(kind="control", control="flap", s_end=0.5)
    low = _flapped(n_span=4, delta=np.radians(-30))
    r = vt.indicial_response(low, cond, _SETTINGS, **kw)
    assert np.isfinite(r.steady["CL"])
    high = _flapped(n_span=4, delta=np.radians(30))
    for estimate in (False, True):
        with pytest.raises(InputError, match="commanded deflection"):
            vt.indicial_response(high, cond, _SETTINGS, estimate_only=estimate, **kw)


@pytest.mark.parametrize("h, moving, configs", [(None, False, 1), (0.5, False, 4), (None, True, 4)])
def test_panel_march_cost_model(monkeypatch, h, moving, configs):
    """Count one fixed system or a possible new configuration at each sample."""
    from ventorum.solvers.panel3d import PanelMethodSolver

    seen = []
    resolve = PanelMethodSolver._resolve_backend

    def record(self, settings, n_panels=0, n_configs=1, in_ground=False):
        if settings.panel_backend == "auto":
            seen.append((n_panels, n_configs, in_ground))
            return "numpy", "cpu", "float64", "test"
        return resolve(self, settings, n_panels, n_configs, in_ground)

    monkeypatch.setattr(PanelMethodSolver, "_resolve_backend", record)
    ac = _flapped(n_span=4)
    cond = vt.FlightCondition(V_inf=20, alpha=0.02, h=h)
    controls = {"flap": lambda t: t} if moving else None
    r = vt.time_response(ac, cond, _SETTINGS, n_steps=3, controls=controls, motion={"z": lambda t: t})
    assert seen == [(r.n_panels // 2, configs, h is not None)]
