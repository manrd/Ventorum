"""Regressions for instance state, work plans and tool payloads."""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest

import ventorum as vt
from ventorum.agent import tools
from ventorum.geometry import lattice
from ventorum.instance import Ventorum
from ventorum.utils import parallel
from ventorum.utils.validation import validate_solver_settings, validate_surface


def _wing():
    return vt.LiftingSurface(name="wing", semi_span=3, sections=[
        vt.WingSection(y_frac=0, chord=1), vt.WingSection(y_frac=1, chord=1),
    ])


@pytest.mark.parametrize("kwargs", [{"alpha_deg": 3}, {"V_inf": 35}, {"V_inf": 50}])
def test_instance_refuses_condition_shorthand_conflict(kwargs):
    with pytest.raises(vt.InputError, match="condition"):
        Ventorum(geometry=_wing(), condition=vt.FlightCondition(V_inf=30), **kwargs)


@pytest.mark.parametrize("sweep", [False, True])
def test_direct_instance_solve_completes_and_clears_error(monkeypatch, sweep):
    instance = Ventorum(geometry=_wing())
    instance.status = "failed"
    instance.error = "old failure"
    result = SimpleNamespace()
    monkeypatch.setattr(vt, "analyze", lambda *args, **kwargs: result)
    import ventorum.visualization.drag_polar as module
    monkeypatch.setattr(module, "alpha_sweep", lambda *args, **kwargs: [result])
    if sweep:
        instance.analyze_sweep([2])
    else:
        instance.analyze()
    assert instance.status == "completed"
    assert instance.error is None


@pytest.mark.parametrize("tasks", [0, 1, 3])
@pytest.mark.parametrize("jobs", [0, -3, "bad", 1.5, True])
def test_parallel_plan_checks_jobs_for_every_task_count(tasks, jobs):
    with pytest.raises(ValueError, match="n_jobs"):
        parallel.plan_parallel(tasks, n_jobs=jobs)


@pytest.mark.parametrize("field", ["workers", "threads"])
def test_negative_tuned_counts_use_default(monkeypatch, field):
    import ventorum.hardware.profile as profile

    tuned = {"workers": 4, "threads": 2, field: -3}
    monkeypatch.setattr(parallel, "cpu_cores", lambda: 8)
    monkeypatch.setattr(profile, "tuned_setting", lambda *args, **kwargs: tuned)
    plan = parallel.plan_parallel(8)
    assert plan.source == "default"
    assert plan.workers > 1


def test_fewer_cases_share_the_available_kernel_threads(monkeypatch):
    import ventorum.hardware.profile as profile

    monkeypatch.setattr(parallel, "cpu_cores", lambda: 12)
    monkeypatch.setattr(profile, "tuned_setting", lambda *args, **kwargs:
                        {"workers": 12, "threads": 1} if args[0] == "batch" else 12)
    plan = parallel.plan_parallel(3)
    assert (plan.workers, plan.threads_per_worker) == (3, 4)


def test_repeated_requested_angles_share_the_solved_row():
    assert tools._match_angles([0, 2, 2, 4], np.array([0, 2, 4])) == [0, 1, 1, 2]
    assert tools._match_angles([2, 2.00005, 2], np.array([2])) == [0, None, 0]


def test_trim_budget_covers_later_automatic_chord_counts(monkeypatch):
    def no_solve(*args, **kwargs):
        pytest.fail("trim started above its work budget")

    monkeypatch.setattr(tools.vt, "trim", no_solve)
    # The start-point mesh passes, but a later pass can use 32 chordwise panels.
    result = vt.call_tool("trim", {
        "aircraft": {"surfaces": [{"name": "wing", "span_m": 6, "chord_m": 1,
                                    "controls": [{"name": "flap", "hinge_x_c": 0.75}]}]},
        "CL_target": 0.5, "pitch_control": "flap", "max_iterations": 20,
        "flight_condition": {"V_inf_m_s": 30, "alpha_deg": 0, "h_m": 0.1},
        "settings": {"n_panels": 40},
    })
    assert result["error"]["type"] == "invalid_input"


@pytest.mark.parametrize("formatter", [tools._format_time_response_payload,
                                      tools._format_free_flight_payload])
def test_time_tool_control_histories_name_their_units(monkeypatch, formatter):
    data = {"controls": {"flap": [0.1]}, "controls_dot": {"flap": [0.2]},
            "gust_velocity": [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], "peak_local_mach_time": 0.5}
    res = SimpleNamespace(
        to_dict=lambda: dict(data), c_ref=1, n_steps=1, time=[0, 1], dt=1,
        CL=[0, 1], Cm=[0, 0], device="cpu", precision="float64", trust=None, base=None,
        ground_contact=False, subiterations=[0, 1], dofs=[], z=[0, 0], pitch=[0, 0],
        initial_force_imbalance=np.zeros(3), initial_moment_imbalance=np.zeros(3),
    )
    monkeypatch.setattr(tools, "settings_payload", lambda *args: {})
    settings = vt.SolverSettings()
    out = formatter(res, vt.Aircraft(name="wing", surfaces=[_wing()]),
                    {"h_m": None, "alpha_deg": 0, "V_inf_m_s": 30,
                     "beta_deg": 0, "rho_kg_m3": 1.225, "density_source": "given"},
                    0.25, settings, settings, None, "summary")
    assert "controls" not in out and "controls_dot" not in out
    assert out["controls_rad"] == data["controls"]
    assert out["controls_dot_rad_s"] == data["controls_dot"]
    assert "gust_velocity" not in out and out["gust_velocity_m_s"] == data["gust_velocity"]
    assert "peak_local_mach_time" not in out and out["peak_local_mach_time_s"] == data["peak_local_mach_time"]


@pytest.mark.parametrize("sweep", [90, -90, 90 - 1e-8, 100])
def test_vertical_leading_edge_sweep_is_refused(sweep):
    wing = _wing()
    wing.sweep_le = np.radians(sweep)
    with pytest.raises(vt.InputError, match="sweep_le"):
        validate_surface(wing)


@pytest.mark.parametrize("n,nc", [(10**7, 4), (80, 10**5), (10**9, 10**6)])
def test_absurd_dense_mesh_warns_without_allocation(n, nc, monkeypatch):
    """An absurd mesh gives the warning before the mesh is built.

    Owner decision (decision of 2026-12-19: warn and solve when memory is
    short): the case is not refused. The probe proves the order, and no
    large array is allocated. The early check counts the smallest work space
    of the geometry (owner rule: no false memory warning), and an absurd
    mesh is far above it.
    """
    class _Probe(Exception):
        """The mesh builder ran."""

    def probe(*args, **kwargs):
        raise _Probe

    monkeypatch.setattr(lattice, "_build_lattice", probe)
    with pytest.warns(RuntimeWarning, match="panels.*bytes.*limit"):
        with pytest.raises(_Probe):
            vt.analyze(_wing(), settings=vt.SolverSettings(n_panels=n, n_chord=nc))


@pytest.mark.parametrize("solver", ["VLM", "horseshoe", "lattice"])
def test_dense_mesh_guard_uses_the_resolved_solver_name(solver, monkeypatch):
    """The warning of an oversized mesh comes before the mesh is built.

    Owner decision (decision of 2026-12-19: warn and solve when memory is
    short): the case is not refused. The early check counts the smallest work
    space of the geometry (owner rule: no false memory warning), and an
    absurd mesh is far above it.
    """
    class _Probe(Exception):
        """The mesh builder ran."""

    def probe(*args, **kwargs):
        raise _Probe

    monkeypatch.setattr(lattice, "_build_lattice", probe)
    with pytest.warns(RuntimeWarning, match="panels.*bytes.*limit"):
        with pytest.raises(_Probe):
            vt.analyze(_wing(), settings=vt.SolverSettings(solver_type=solver, n_panels=80, n_chord=10**5))


@pytest.mark.parametrize("ram_gb,warned", [(64.0, False), (0.0, False), (2.0, False), (1.5, True)])
def test_dense_mesh_limit_is_the_physical_memory(monkeypatch, ram_gb, warned):
    """A 3.4 GB matrix (20480 panels) runs on a machine with the memory for it.

    Regression: a fixed 2 GiB limit refused the fine level of the error-bar
    test, which ran before. Unknown memory (0) uses the 16 GiB fallback.
    Owner decision (decision of 2026-12-19: warn and solve when memory is
    short): a small machine gets a warning, not a refusal.

    The wing is symmetric, so the early check now counts the folded work
    space of the smallest solver (2 dense matrices of 10240 unknowns:
    1.68 GB). With 2 GB of memory there is no warning (owner rule: no false
    memory warning); 1.5 GB is below that work space and warns.
    """
    from ventorum.hardware import detector

    monkeypatch.setattr(detector, "_get_total_ram_gb", lambda: ram_gb)
    settings = vt.SolverSettings(n_panels=1280, n_chord=8)
    validate_solver_settings(settings)
    aircraft = vt.Aircraft(surfaces=[_wing()])
    if warned:
        with pytest.warns(RuntimeWarning, match="panels.*bytes"):
            lattice._check_lattice_size(aircraft, settings, settings.n_chord)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            lattice._check_lattice_size(aircraft, settings, settings.n_chord)
