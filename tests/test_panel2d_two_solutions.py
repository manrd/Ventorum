"""Two converged solutions at a closed sharp trailing edge.

The parity tests pin the results and the work counters of the paths that the
two-solution check reads. The check adds diagnostic work only: it does not
change the returned solution, and its work is not part of the public counters.

The pinned values come from one platform (``_RECORDED_PLATFORM``, see
``tests/parity_platform.py``). The comparison is bit for bit there, for each
thread count. On another platform a load has the bound ``_PLATFORM_ATOL``, and
the counters are not compared: the Newton path can change at round-off.
"""

import warnings
from dataclasses import replace

import numpy as np
import pytest
from parity_platform import on_recording_platform

from ventorum.airfoil import airfoil
from ventorum.panel2d import coupling as cp
from ventorum.panel2d.viscous import TransitionResolutionWarning, solve_viscous

#: Platform key of the pinned values (the recording platform of the speed parity set,
#: see tests/test_panel2d_speed_parity.py).
_RECORDED_PLATFORM = {
    "blas": "scipy-openblas 0.3.34.0.0",
    "isa": "avx2",
    "machine": "amd64",
    "numba": "0.68",
    "numpy": "2.5",
    "platform": "win32",
    "python": "3.12",
    "scipy": "1.18",
}

#: Largest allowed difference of a pinned load on another platform [-]. It also applies to the
#: difference of the two solutions of a flagged pair. Each value is at least ten times the largest
#: difference that was measured on the pinned cases on four other platforms: a Zen 2 CPU with
#: another BLAS build and another torch, and the recording machine with three emulated older CPUs
#: (OpenBLAS core type Sandybridge; Prescott; Prescott with the baseline kernels of Numba, MKL and
#: torch). The largest differences are 6.9e-12 (Cl), 8.2e-14 (Cd) and 1.6e-12 (Cm), all on the
#: close pair of NACA 2412 at 6 deg (measured on 2026-12-22). The two solutions of the pinned
#: pairs differ by 1.3e-3 or more in Cl, so the bound cannot hide a change of the solution.
_PLATFORM_ATOL = {"Cl": 1e-10, "Cd": 1e-12, "Cm": 2e-11}


def _assert_pinned(name, value, recorded):
    """Compare the load *name* [-] with its pinned value (see the module text)."""
    if on_recording_platform(_RECORDED_PLATFORM):
        np.testing.assert_array_equal(value, recorded, err_msg=name)
    else:
        np.testing.assert_allclose(value, recorded, rtol=0.0, atol=_PLATFORM_ATOL[name], err_msg=name)


def _assert_counters(result, **recorded):
    """Compare the work counters with their pinned values on the recording platform."""
    if on_recording_platform(_RECORDED_PLATFORM):
        for name, value in recorded.items():
            np.testing.assert_array_equal(getattr(result, name), value, err_msg=name)


def _assert_same_result(first, second):
    """Compare two solves of one process bit for bit: the loads and the work counters (on each platform)."""
    for name in ("Cl", "Cl_circulation", "Cl_pressure", "Cd", "Cd_friction", "Cd_pressure", "Cm", "residual",
                 "iterations", "newton_iterations", "linear_solves", "newton_solves"):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name), err_msg=name)


@pytest.fixture(autouse=True)
def _empty_free_air_cache():
    """Start each solve with an empty free-air matrix cache (see test_panel2d_speed_parity)."""
    with cp._free_air_lock:
        cp._free_air.clear()
    yield


def _sharp(code, panels):
    """Return a closed sharp section with exactly *panels* panels."""
    return airfoil(code, n_points=panels + 1, closed_te=True).repanel(n_panels=panels)


def _solve(*args, **kwargs):
    """Call solve_viscous and silence only the two known diagnostic warnings.

    The parity and option tests use closed sharp sections whose known
    two-solution and transition-resolution warnings are not under test here.
    Every other warning is still reported.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"solve_viscous: alpha = .* deg: two converged solutions",
            category=UserWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message=r"solve_viscous: transition resolution: ",
            category=TransitionResolutionWarning,
        )
        return solve_viscous(*args, **kwargs)


def test_parity_single_sharp_angle():
    """Pin the loads and the work of one closed sharp solve (the high-lift branch)."""
    r = _solve(_sharp("4412", 160), 8.0, 1e6)
    assert r.converged
    _assert_pinned("Cl", r.Cl, 1.2382901469243826)
    _assert_pinned("Cd", r.Cd, 0.013672135710005202)
    _assert_pinned("Cm", r.Cm, -0.07818102724042776)
    _assert_counters(r, iterations=19, newton_iterations=19, linear_solves=19, newton_solves=1)


@pytest.mark.slow
def test_parity_sweep_over_a_sharp_angle():
    """Pin every angle of a sweep that crosses a two-solution angle (the low-lift branch)."""
    r = _solve(_sharp("4412", 160), [0.0, 2.0, 4.0, 6.0, 8.0], 1e6)
    assert np.all(r.converged)
    _assert_pinned("Cl", r.Cl, [0.46314057882320947, 0.6817672871010463, 0.8868492882398936, 1.046514036474691,
                                1.146169032830874])
    _assert_pinned("Cd", r.Cd, [0.007539691998892223, 0.0066243166483338665, 0.007576055437926896,
                                0.009149970481471214, 0.012772085664397158])
    _assert_pinned("Cm", r.Cm, [-0.09839816801732758, -0.09729329409750599, -0.09352280372667786,
                                -0.08051230775948973, -0.05782101350472236])
    _assert_counters(r, iterations=[15, 33, 21, 16, 24], newton_iterations=[15, 33, 21, 16, 24],
                     linear_solves=[15, 41, 21, 16, 24], newton_solves=[1, 2, 2, 1, 1])


def test_check_option_off_at_a_closed_sharp_edge():
    """With check_two_solutions=False the sharp edge is not checked and the reason says so.

    The loads are those of the default single solve (the check never changes
    them), there are no two-solution details, and the unchecked note replaces the flag.
    """
    r = _solve(_sharp("4412", 160), 8.0, 1e6, check_two_solutions=False)
    assert r.converged
    _assert_pinned("Cl", r.Cl, 1.2382901469243826)
    _assert_pinned("Cd", r.Cd, 0.013672135710005202)
    _assert_pinned("Cm", r.Cm, -0.07818102724042776)
    assert set(r.details) == {"near_wake"}
    assert "not checked for a second converged solution" in r.reason
    assert "two converged solutions" not in r.reason


def test_check_option_off_at_an_open_edge():
    """An open trailing edge gets no unchecked note: it has no two-solution check."""
    r = _solve(airfoil("0012", n_points=161), 4.0, 1e6, check_two_solutions=False)
    assert r.converged
    assert r.reason == "converged"
    assert set(r.details) == {"near_wake"}


def test_check_option_off_at_a_blunt_edge():
    """A blunt (open) edge gets no unchecked note either."""
    r = _solve(airfoil("4412", n_points=81, closed_te=False), 2.0, 1e6, check_two_solutions=False)
    assert r.converged
    assert set(r.details) == {"near_wake"}
    assert "not checked for a second converged solution" not in r.reason


def test_batch_check_option_off():
    """The batch case field and the batch keyword turn the check off; the row says so."""
    from ventorum.panel2d.viscous_batch import ViscousCase, solve_viscous_batch

    case = ViscousCase(_sharp("0012", 240), 4.0, 1e6)
    for run in (lambda: solve_viscous_batch([replace(case, check_two_solutions=False)],
                                           device="cpu", dtype="float64"),
                lambda: solve_viscous_batch([case], check_two_solutions=False,
                                            device="cpu", dtype="float64")):
        res = run()
        assert res[0].converged
        _assert_pinned("Cl", res[0].Cl, 0.3768203653357364)
        assert set(res[0].details) == {"near_wake"}
        assert "not checked for a second converged solution" in res[0].reason


def test_flapped_check_option_off():
    """The flapped entry point turns the check off and the final row says so."""
    from ventorum.panel2d.viscous import solve_viscous_flapped

    r = solve_viscous_flapped(_sharp("4412", 160), 4.0, 1e6, x_hinge=0.75, deflection_deg=0.0,
                              check_two_solutions=False)
    assert r.converged
    assert set(r.details) == {"near_wake", "reached_deflection", "step_history"}
    assert "not checked for a second converged solution" in r.reason


def test_check_option_must_be_a_bool():
    """A value that is not True or False is refused."""
    with pytest.raises(TypeError, match="check_two_solutions"):
        _solve(_sharp("4412", 160), 8.0, 1e6, check_two_solutions="no")


def test_parity_blunt_trailing_edge():
    """Pin the loads, the work and the reason of an open trailing edge (its path must not change)."""
    r = _solve(airfoil("0012", n_points=161), 4.0, 1e6)
    assert r.converged
    _assert_pinned("Cl", r.Cl, 0.41293573294387065)
    _assert_pinned("Cd", r.Cd, 0.007694938973062478)
    _assert_pinned("Cm", r.Cm, 0.008703548454803967)
    _assert_counters(r, iterations=15, newton_iterations=15, linear_solves=15, newton_solves=1)
    assert r.reason.startswith("converged") and "second converged solution" not in r.reason
    if on_recording_platform(_RECORDED_PLATFORM):
        assert r.reason == "converged"
    assert set(r.details) == {"near_wake"}


def test_single_solution_sharp_angle_is_not_flagged():
    """A closed sharp angle with one solution keeps its reason and has no details."""
    r = _solve(_sharp("4412", 160), 4.0, 1e6)
    assert r.converged
    _assert_pinned("Cl", r.Cl, 0.8927761060095654)
    assert set(r.details) == {"near_wake"}
    assert "two converged solutions" not in r.reason


def test_parity_closed_sharp_angle():
    """Pin a closed sharp angle (its loads and work must not change with the check)."""
    r = _solve(_sharp("0012", 160), 2.0, 1e6)
    assert r.converged
    _assert_pinned("Cl", r.Cl, 0.2026488131715414)
    _assert_pinned("Cd", r.Cd, 0.006415494246297473)
    _assert_pinned("Cm", r.Cm, 0.005105764842624615)
    _assert_counters(r, iterations=20, newton_iterations=20, linear_solves=20, newton_solves=2)


def test_false_branch_of_a_warm_seed_is_not_a_second_solution():
    """Sharp NACA 0012 (160 panels, Re 1e6, 2 deg) is not flagged: the 1 deg route gives a false branch.

    The cold start gives Cl = 0.2026. A warm start from the 1 deg solution
    gives Cl = 0.0838 with an odd-even wake mass defect (mass-defect sawtooth
    index 0.54 against the limit 0.3; the momentum-thickness index is only
    0.04). The solver restarts or signs such a solution, so the check does
    not count it: no note, no warning, and ``details["rejected_other"]``
    records it.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        r = solve_viscous(_sharp("0012", 160), 2.0, 1e6)
    assert r.converged
    _assert_pinned("Cl", r.Cl, 0.2026488131715414)
    assert set(r.details) == {"near_wake", "rejected_other"}
    assert "two converged solutions" not in r.reason
    rejected = r.details["rejected_other"]
    assert rejected["route"] == "warm start from 1 deg"
    assert rejected["Cl"] == pytest.approx(0.0837941, rel=1e-5)
    assert "near-wake sawtooth" in rejected["reason"]
    assert rejected["newton_iterations"] > 0


def test_single_sharp_angle_with_two_solutions():
    """Flag a single solve whose 1 deg seed reaches another converged solution.

    Closed NACA 0012, 240 panels, Re 1e6, 4 deg: the cold start gives Cl = 0.376820
    and a warm start from 3 deg gives Cl = 0.403645 (the sweep value). The public
    result keeps the cold solution (the route of the solver today).
    """
    r = _solve(_sharp("0012", 240), 4.0, 1e6)
    assert r.converged
    _assert_pinned("Cl", r.Cl, 0.3768203653357364)
    two = r.details["two_solutions"]
    assert two["trust_rating"] == "UNRELIABLE"
    assert two["selected_route"] == "cold start at the angle"
    assert two["primary"]["Cl"] == r.Cl
    assert two["other"]["Cl"] == pytest.approx(0.40364529545326694, rel=1e-8)
    assert abs(two["other"]["Cl"] - r.Cl) > two["tolerance"]
    assert two["limits"]["Cl"] == 0.01
    assert two["spread"]["Cl"] == pytest.approx(abs(two["other"]["Cl"] - r.Cl), rel=1e-12)
    assert "uncertainty" not in two
    assert two["check_work"]["newton_iterations"] > 0
    # Both full results: the loads, the distributions and the status.
    for solution in (two["primary"], two["other"]):
        assert {"Cl", "Cd", "Cm", "coordinates", "Cp", "H", "theta", "Cf", "wake", "reason"} <= set(solution)
    assert "two converged solutions" in r.reason
    assert "Trust rating UNRELIABLE" in r.reason
    assert f"Cl = {r.Cl:.6g}" in r.reason and f"Cl = {two['other']['Cl']:.6g}" in r.reason


@pytest.mark.slow
def test_small_spread_keeps_the_flag_with_an_uncertainty():
    """A flagged pair below the graded limits gets MODERATE and the spread as an uncertainty.

    Closed NACA 2412, 161 points, Re 1e6, 6 deg: the cold start gives Cl = 0.881268
    and a warm start from 4 deg gives Cl = 0.879935 (dCl = 1.3e-3, below the
    1e-2 absolute limit of Cl). The note and both results stay; the rating is one
    step below the highest.
    """
    r = _solve(airfoil("2412", n_points=161, closed_te=True), 6.0, 1e6)
    assert r.converged
    two = r.details["two_solutions"]
    assert two["trust_rating"] == "MODERATE"
    _assert_pinned("Cl", two["spread"]["Cl"], 0.0013332189479501322)
    assert two["uncertainty"] == two["spread"]
    assert two["limits"]["Cl"] == 0.01
    assert "Trust rating MODERATE" in r.reason
    assert "two converged solutions" in r.reason
    assert two["primary"]["Cl"] == r.Cl


@pytest.mark.slow
@pytest.mark.parametrize("code,panels,re,angle", [("4412", 160, 1e6, 8.0), ("0012", 240, 1e6, 4.0),
                                                 ("2412", 160, 5e5, 8.0), ("4412", 240, 1e6, 6.0)])
def test_known_branch_pairs_are_unreliable(code, panels, re, angle):
    """The four known two-solution cases are above the graded limits: UNRELIABLE."""
    r = _solve(_sharp(code, panels), angle, re)
    assert r.converged
    two = r.details["two_solutions"]
    assert two["trust_rating"] == "UNRELIABLE"
    assert any(two["spread"][key] > two["limits"][key] for key in ("Cl", "Cd", "Cm"))
    assert "uncertainty" not in two


@pytest.mark.slow
def test_edge_retry_angle_is_checked(monkeypatch):
    """The two-solution check runs on the final refined row after an edge retry.

    Closed NACA 0012, 160 panels, Re 1e6, 6 deg: the sharp-edge energy equation
    stalls and the solver bisects the last upper panel. The check ran only
    before the retry, so the final row was never checked (one of the missed
    cases of the review). The check is recorded, not run.
    """
    from ventorum.panel2d import viscous

    calls = []

    def record(*args, **kwargs):
        calls.append(args)

    monkeypatch.setattr(viscous, "_two_solution_check", record)
    r = _solve(_sharp("0012", 160), 6.0, 1e6)
    assert r.converged and r.edge_retry
    assert len(calls) == 1
    setup, row = calls[0][0], calls[0][1]
    assert row["edge_retry"]
    assert row["Cl"] == r.Cl
    # The setup of the check is the refined mesh, one node above the input mesh.
    assert setup.n == len(r.coordinates) + 1


@pytest.mark.slow
def test_two_solution_warning():
    """A flagged angle gives a UserWarning that starts with the two-solution note."""
    with pytest.warns(UserWarning, match="two converged solutions"):
        r = solve_viscous(_sharp("4412", 160), 8.0, 1e6)
    assert "two converged solutions" in r.reason


def test_two_solution_check_does_not_write_the_sweep_cache(monkeypatch):
    """The check works on a copy of the sweep cache, so it cannot store a start for the next angle."""
    from types import SimpleNamespace

    from ventorum.panel2d import viscous

    setup = SimpleNamespace(sys=SimpleNamespace(alpha=8.0, layout=SimpleNamespace(sharp=[True])))
    row = {"alpha": 8.0, "converged": True, "Cl": 1.0, "Cd": 0.01, "Cm": -0.1, "reason": "converged"}
    seen = {}

    def cold(body, alpha, re, tol, max_iter, kw, bk=None, ctl=None, cache=None):
        seen.update(cache)
        cache["zero_lift"] = -3.0
        cache[(0.0, "length")] = ("start", "result")
        return None, SimpleNamespace(converged=False)

    monkeypatch.setattr(viscous, "_angle_probe", lambda *a, **k: None)
    monkeypatch.setattr(viscous, "_cold_path", cold)
    # This test isolates the cache copy of the cold route; the wider seed
    # window is covered by the miss regression tests.
    monkeypatch.setattr(viscous, "TWO_SOLUTION_SEED_STEPS", ())
    monkeypatch.setattr(viscous, "_two_solution_seed_angles", lambda *a, **k: [])
    cache = {"detect_two_solutions": True, "zero_lift": 0.5}
    viscous._two_solution_check(setup, row, 6.0, np.zeros((3, 2)), 1e6, 1e-6, 50, {}, None,
                                viscous.StopRules(), cache)
    assert seen["zero_lift"] == 0.5
    assert cache == {"detect_two_solutions": True, "zero_lift": 0.5}


def test_restart_drops_the_two_solution_details(monkeypatch):
    """A replaced row keeps its other details but no entry of the two-solution check of the old row."""
    from ventorum.panel2d import viscous

    saw = 5e-3 * (1.0 + 0.25 * (-1.0) ** np.arange(30))
    smooth = np.linspace(5e-3, 4e-3, 30)

    def row(alpha, wake, **extra):
        r = {"alpha": alpha, "converged": True, "wake": {"theta": wake}, "reason": "converged",
             "Cl": 0.2, "Cd": 0.01, "Cm": 0.0, "load_suitability": {}, "newton_iterations": 1,
             "linear_solves": 1, "newton_solves": 1, "_warm_from": None}
        r.update(extra)
        return r

    rows = {0.0: row(0.0, smooth),
            2.0: row(2.0, saw, details={"two_solutions": {"trust_rating": "UNRELIABLE"},
                                       "rejected_other": {"route": "cold start at the angle"},
                                       "two_solution_check": {"stopped": "its work limit"},
                                       "reached_deflection": 2.0})}
    states = {0.0: (object(), object())}

    class Res:
        converged = True
        state = object()

    monkeypatch.setattr(viscous, "_warm_path", lambda *a, **k: (object(), Res()))
    monkeypatch.setattr(viscous, "row_from_result", lambda setup, res, alpha: row(alpha, smooth))
    # The replacement row is checked again; this test isolates the details merge.
    monkeypatch.setattr(viscous, "_two_solution_check", lambda *a, **k: None)
    viscous.restart_false_branches(rows, states, np.zeros((3, 2)), 1e6, 1e-6, 50, {})
    assert rows[2.0]["details"] == {"reached_deflection": 2.0}
    assert "two converged solutions" not in rows[2.0]["reason"]


@pytest.mark.slow
def test_two_deg_seed_finds_the_second_solution():
    """The 2 deg seed is needed: at closed NACA 4412 (160 panels, Re 1e6, 8 deg) the 1 deg seed
    keeps the cold solution, and only the 2 deg seed reaches the other one."""
    r = _solve(_sharp("4412", 160), 8.0, 1e6)
    two = r.details["two_solutions"]
    assert two["check_work"]["route"] == "warm start from 6 deg"
    assert two["selected_route"] == "cold start at the angle"


def test_two_solution_check_returns_at_a_blunt_edge(monkeypatch):
    """The check does no seed solve at a blunt edge (it still does one at a sharp edge)."""
    from types import SimpleNamespace

    from ventorum.panel2d import viscous

    called = []

    def prepare(*args, **kwargs):
        called.append("prepare")
        return SimpleNamespace()

    def cold(*args, **kwargs):
        called.append("cold")
        return SimpleNamespace(converged=False)

    monkeypatch.setattr(viscous, "prepare_case", prepare)
    monkeypatch.setattr(viscous, "_cold_solve", cold)
    setup = SimpleNamespace(sys=SimpleNamespace(alpha=2.0, layout=SimpleNamespace(sharp=[False])))
    row = {"alpha": 2.0, "converged": True, "Cl": 0.2, "Cd": 0.01, "Cm": 0.0, "reason": "converged"}
    args = (setup, row, None, np.zeros((3, 2)), 1e6, 1e-6, 50, {}, None, viscous.StopRules(), {})
    viscous._two_solution_check(*args)
    assert called == []
    setup.sys.layout = SimpleNamespace(sharp=[True])
    viscous._two_solution_check(*args)
    assert called


def test_opened_edge_entry_of_a_flagged_angle():
    """A flagged angle records the minimally opened section, as information only.

    Closed NACA 4412, 160 panels, Re 1e6, 8 deg: the opened section (one node
    moved, gap 1.01e-4 chord) has a blunt edge and one solution. It is nearer
    the primary (cold) solution than the other. The public loads, the rating
    and the spread do not change.
    """
    r = _solve(_sharp("4412", 160), 8.0, 1e6)
    unchecked = _solve(_sharp("4412", 160), 8.0, 1e6, check_two_solutions=False)
    two = r.details["two_solutions"]
    opened = two["opened_edge"]
    assert opened["converged"] is True
    assert opened["gap"] == pytest.approx(1.01e-4, rel=1e-12)
    assert opened["route"] == "cold start at the angle"
    assert opened["Cl"] == pytest.approx(1.2413977165963292, rel=1e-9)
    assert opened["Cd"] == pytest.approx(0.01367698392007462, rel=1e-9)
    assert opened["Cm"] == pytest.approx(-0.07885810657886845, rel=1e-9)
    assert opened["nearest_branch"] == "primary"
    assert opened["distances"]["primary"] == pytest.approx(3.107569671946697e-3, rel=1e-6)
    assert opened["distances"]["other"] == pytest.approx(9.522868376545346e-2, rel=1e-6)
    # The public loads, the rating and the spread are those of the closed pair.
    _assert_pinned("Cl", r.Cl, 1.2382901469243826)
    assert two["trust_rating"] == "UNRELIABLE"
    _assert_pinned("Cl", two["spread"]["Cl"], 0.09212111409350676)
    # One sentence on the opened section joins the note (details and reason).
    assert "The minimally opened section" in two["note"]
    assert "information only" in two["note"]
    assert "The minimally opened section" in r.reason
    # Its work is in check_work, not in the public counters: a solve without the check has the
    # same loads and counters, bit for bit on each platform.
    _assert_same_result(r, unchecked)
    _assert_counters(r, iterations=19, newton_solves=1)
    assert two["check_work"]["newton_solves"] >= 2


@pytest.mark.slow
def test_opened_edge_of_a_warm_flagged_angle_repeats_the_route():
    """The opened solve of a sweep angle starts like the primary row (warm from 6 deg).

    Closed NACA 4412, 160 panels, Re 1e6, sweep 0 to 8 deg: at 8 deg the
    primary solution is the continuation from 6 deg (Cl = 1.146169), so the
    opened section is nearer the other closed-edge solution (the cold one).
    """
    r = _solve(_sharp("4412", 160), [0.0, 2.0, 4.0, 6.0, 8.0], 1e6)
    opened = r.details[-1]["two_solutions"]["opened_edge"]
    assert opened["converged"] is True
    assert opened["route"] == "warm start from 6 deg"
    assert opened["nearest_branch"] == "other"
    assert opened["distances"]["other"] < opened["distances"]["primary"]
    _assert_pinned("Cl", r.Cl[-1], 1.146169032830874)


def test_opened_edge_runs_only_for_a_flag(monkeypatch):
    """An angle with one solution, and a check that is off, do no opened solve."""
    from ventorum.panel2d import viscous

    calls = []
    monkeypatch.setattr(viscous, "_opened_edge_solve", lambda *args, **kwargs: calls.append(args))
    r = _solve(_sharp("4412", 160), 4.0, 1e6)
    assert set(r.details) == {"near_wake"}
    r = _solve(_sharp("4412", 160), 8.0, 1e6, check_two_solutions=False)
    assert set(r.details) == {"near_wake"}
    assert calls == []


def test_opened_edge_failure_is_recorded(monkeypatch):
    """A failed opened solve is recorded with converged False and its reason; nothing raises."""
    from types import SimpleNamespace

    from ventorum.panel2d import viscous

    shape = _sharp("4412", 160)
    setup = SimpleNamespace(sys=SimpleNamespace(nodes_ref=shape.coords, alpha=8.0,
                                                layout=SimpleNamespace(sharp=[True])))
    lost = SimpleNamespace(converged=False, reason="the test stops the opened solve", state=None)
    monkeypatch.setattr(viscous, "_cold_path", lambda *args, **kwargs: (setup, lost))
    row = {"alpha": 8.0, "Cl": 1.2, "Cd": 0.013, "Cm": -0.078, "reason": "converged",
           "details": {"two_solutions": {"note": "two converged solutions.", "check_work": {"route": "cold start"}}}}
    other = {"Cl": 1.1, "Cd": 0.012, "Cm": -0.06}
    viscous._opened_edge_solve(setup, row, other, None, 1e6, 1e-6, 50, {}, None, viscous.StopRules(), {})
    opened = row["details"]["two_solutions"]["opened_edge"]
    assert opened["converged"] is False
    assert opened["reason"] == "the test stops the opened solve"
    assert opened["route"] == "cold start at the angle"
    assert "did not converge" in row["details"]["two_solutions"]["note"]
    assert "did not converge" in row["reason"]
    assert row["details"]["two_solutions"]["check_work"]["newton_iterations"] >= 0


@pytest.mark.slow
def test_sweep_selects_by_continuation_and_flags():
    """A sweep that crosses a two-solution angle keeps the continuation solution and flags it.

    Closed NACA 4412, 160 panels, Re 1e6: at 8 deg the sweep from 6 deg gives
    Cl = 1.146169, and the independent cold start gives Cl = 1.238290.
    """
    r = _solve(_sharp("4412", 160), [0.0, 2.0, 4.0, 6.0, 8.0], 1e6)
    _assert_pinned("Cl", r.Cl[-1], 1.146169032830874)
    two = r.details[-1]["two_solutions"]
    assert two["selected_route"] == "warm start from 6 deg"
    assert two["primary"]["Cl"] == r.Cl[-1]
    assert two["other"]["Cl"] == pytest.approx(1.2382901469243826, rel=1e-8)
    assert "two converged solutions" in r.reason[-1]


def test_batch_carries_the_two_solution_details():
    """The batch result keeps the details of the two-solution check."""
    from ventorum.panel2d.viscous_batch import ViscousCase, solve_viscous_batch

    res = solve_viscous_batch([ViscousCase(_sharp("0012", 240), 4.0, 1e6)], device="cpu", dtype="float64")
    assert res[0].converged
    _assert_pinned("Cl", res[0].Cl, 0.3768203653357364)
    assert res[0].details["two_solutions"]["trust_rating"] == "UNRELIABLE"


def test_blend_keeps_the_two_solution_rating():
    """A blend point reads the worst rating of the input polars that have a weight there."""
    from ventorum.aero.polars import blend_tabulated
    from ventorum.core.datatypes import TabulatedAirfoil

    alpha = np.radians([0.0, 2.0, 4.0, 6.0])
    clean = TabulatedAirfoil(name="clean", alpha=alpha, Cl_data=np.array([0.1, 0.3, 0.5, 0.7]),
                             Cd_data=np.array([0.01, 0.011, 0.012, 0.013]))
    hard = TabulatedAirfoil(name="hard", alpha=alpha, Cl_data=np.array([0.1, 0.3, 0.5, 0.7]),
                            Cd_data=np.array([0.01, 0.011, 0.012, 0.013]),
                            two_solution_rating=["UNRELIABLE", None, None, None])
    soft = TabulatedAirfoil(name="soft", alpha=alpha, Cl_data=np.array([0.1, 0.3, 0.5, 0.7]),
                            Cd_data=np.array([0.01, 0.011, 0.012, 0.013]),
                            two_solution_rating=[None, "MODERATE", None, None])
    # Both input polars have a weight here: the worst rating wins. Each
    # grid point is a knot of both inputs, and the blend value there uses
    # those knots only, so the blend keeps their own flags (0 deg UNRELIABLE,
    # 2 deg MODERATE). The read widens them once by the PCHIP stencil: the
    # interval (4, 6) deg uses the knots 2, 4 and 6 deg, so it reads the
    # MODERATE flag at 2 deg and not the UNRELIABLE flag at 0 deg. A read at
    # the last knot 6 deg uses that knot only.
    both = blend_tabulated(hard, soft, 0.5)
    assert both.two_solution_rating_at(np.radians(0.0)) == "UNRELIABLE"
    assert both.two_solution_rating_at(np.radians(2.0)) == "UNRELIABLE"
    assert both.two_solution_rating_at(np.radians(4.0)) == "MODERATE"
    assert both.two_solution_rating_at(np.radians(5.0)) == "MODERATE"
    assert both.two_solution_rating_at(np.radians(6.0)) is None
    angles, ratings = both.two_solution_angles()
    np.testing.assert_allclose(np.degrees(angles), [0.0, 2.0])
    assert list(ratings) == ["UNRELIABLE", "MODERATE"]
    # A polar with a zero weight does not mark the blend.
    assert blend_tabulated(clean, hard, 0.0).two_solution_rating_at(np.radians(0.0)) is None
    assert blend_tabulated(hard, clean, 1.0).two_solution_rating_at(np.radians(0.0)) is None
    # A polar with a full weight keeps its flag.
    assert blend_tabulated(hard, clean, 0.0).two_solution_rating_at(np.radians(0.0)) == "UNRELIABLE"
    assert blend_tabulated(clean, hard, 1.0).two_solution_rating_at(np.radians(0.0)) == "UNRELIABLE"


def test_blend_widens_a_two_solution_flag_once():
    """A blend read flags exactly the intervals whose value uses the flagged input knot.

    Knots every 2 deg from 0 to 20 deg, an UNRELIABLE flag at 10 deg, and a
    50/50 blend with a clean polar on the same grid. A direct read flags the
    four intervals (6, 8) to (12, 14) deg. The blend value at a grid point
    that is an input knot uses that knot only, so the blend keeps the flag at
    10 deg alone, and its read flags the same four intervals, not seven. A
    blend grid point inside an input interval reads the PCHIP stencil of the
    input there, because its value uses those knots.
    """
    from scipy.interpolate import PchipInterpolator

    from ventorum.aero.polars import blend_tabulated
    from ventorum.core.datatypes import TabulatedAirfoil

    deg = np.arange(0.0, 22.0, 2.0)
    alpha = np.radians(deg)
    cl = 0.1 * deg
    rating = [None] * deg.size
    rating[5] = "UNRELIABLE"
    flagged = TabulatedAirfoil(name="flagged", alpha=alpha, Cl_data=cl, Cd_data=np.full(deg.size, 0.01),
                               two_solution_rating=rating)
    clean = TabulatedAirfoil(name="clean", alpha=alpha, Cl_data=cl + 0.01, Cd_data=np.full(deg.size, 0.012))
    blend = blend_tabulated(flagged, clean, 0.5)
    angles, ratings = blend.two_solution_angles()
    np.testing.assert_allclose(np.degrees(angles), [10.0])
    assert list(ratings) == ["UNRELIABLE"]
    mids = deg[:-1] + 1.0
    direct = [flagged.two_solution_rating_at(np.radians(m)) is not None for m in mids]
    read = [blend.two_solution_rating_at(np.radians(m)) is not None for m in mids]
    # The blend value in an interval uses the 10 deg knot in these intervals only.
    changed = cl.copy()
    changed[5] += 0.05
    uses = [float(PchipInterpolator(alpha, changed)(np.radians(m))) != float(PchipInterpolator(alpha, cl)(np.radians(m)))
            for m in mids]
    assert direct == uses
    assert read == uses
    assert sum(read) == 4
    # A second polar with a knot at 9 deg puts a blend grid point inside the
    # flagged polar's interval (8, 10) deg. That point uses the knots 6 to
    # 12 deg of the flagged polar, so it reads the stencil flag.
    odd = TabulatedAirfoil(name="odd", alpha=np.radians([0.0, 9.0, 20.0]), Cl_data=np.array([0.0, 0.9, 2.0]),
                           Cd_data=np.full(3, 0.012))
    mixed = blend_tabulated(flagged, odd, 0.5)
    angles, _ = mixed.two_solution_angles()
    np.testing.assert_allclose(np.degrees(angles), [9.0, 10.0])


def test_two_solution_rating_at_a_knot_reads_the_knot_and_the_interval_above():
    """A read exactly at a knot reads that knot and the interval above it, not the one below."""
    from ventorum.core.datatypes import TabulatedAirfoil

    alpha = np.radians([0.0, 4.0])
    low = TabulatedAirfoil(name="low", alpha=alpha, Cl_data=np.array([0.1, 0.5]),
                           Cd_data=np.array([0.01, 0.02]),
                           two_solution_rating=["UNRELIABLE", None])
    assert low.two_solution_rating_at(np.radians(3.9)) == "UNRELIABLE"
    assert low.two_solution_rating_at(np.radians(4.0)) is None
    high = TabulatedAirfoil(name="high", alpha=alpha, Cl_data=np.array([0.1, 0.5]),
                            Cd_data=np.array([0.01, 0.02]),
                            two_solution_rating=[None, "MODERATE"])
    assert high.two_solution_rating_at(np.radians(4.0)) == "MODERATE"


def test_two_solution_rating_at_uses_the_pchip_stencil():
    """A flagged polar point flags every interval whose PCHIP interpolation uses it.

    With knots every 2 deg, a flag at 8 deg (knot 4) marks the intervals
    (4, 6), (6, 8), (8, 10) and (10, 12) deg: two intervals on each side of
    the flagged knot. The interval (2, 4) deg and (12, 14) deg stay clean.
    A read outside the table uses only the nearest end knot.
    """
    from scipy.interpolate import PchipInterpolator
    from ventorum.core.datatypes import TabulatedAirfoil

    alpha_deg = np.arange(0.0, 16.0, 2.0)
    alpha = np.radians(alpha_deg)
    cl = np.array([0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5])
    rating = [None] * alpha.size
    rating[4] = "UNRELIABLE"
    polar = TabulatedAirfoil(name="stencil", alpha=alpha, Cl_data=cl,
                             Cd_data=np.full(alpha.size, 0.01), two_solution_rating=rating)
    for deg, expected in ((1.0, None), (3.0, None), (5.0, "UNRELIABLE"),
                          (7.0, "UNRELIABLE"), (9.0, "UNRELIABLE"),
                          (11.0, "UNRELIABLE"), (13.0, None)):
        assert polar.two_solution_rating_at(np.radians(deg)) == expected, deg
    # Exact knots use the interval above the knot.
    assert polar.two_solution_rating_at(np.radians(2.0)) is None
    assert polar.two_solution_rating_at(np.radians(4.0)) == "UNRELIABLE"
    assert polar.two_solution_rating_at(np.radians(8.0)) == "UNRELIABLE"
    assert polar.two_solution_rating_at(np.radians(14.0)) is None
    # The PCHIP value in (4, 6) and (10, 12) deg depends on the flagged knot.
    for deg in (5.0, 11.0):
        changed = cl.copy()
        changed[4] += 0.05
        before = float(PchipInterpolator(alpha, cl)(np.radians(deg)))
        after = float(PchipInterpolator(alpha, changed)(np.radians(deg)))
        assert after != before, deg
    # Outside the table the clamped end value uses the nearest end knot only.
    first = TabulatedAirfoil(name="first", alpha=alpha, Cl_data=cl, Cd_data=np.full(alpha.size, 0.01),
                             two_solution_rating=["MODERATE"] + [None] * (alpha.size - 1))
    last = TabulatedAirfoil(name="last", alpha=alpha, Cl_data=cl, Cd_data=np.full(alpha.size, 0.01),
                            two_solution_rating=[None] * (alpha.size - 1) + ["MODERATE"])
    assert first.two_solution_rating_at(np.radians(-1.0)) == "MODERATE"
    assert last.two_solution_rating_at(np.radians(15.0)) == "MODERATE"
    # A flag one knot inside the last knot does not reach a clamped read above the table.
    inside = list(rating)
    inside[4] = None
    inside[-2] = "MODERATE"
    second_last = TabulatedAirfoil(name="second_last", alpha=alpha, Cl_data=cl,
                                   Cd_data=np.full(alpha.size, 0.01), two_solution_rating=inside)
    assert second_last.two_solution_rating_at(np.radians(15.0)) is None
    assert second_last.two_solution_rating_at(np.radians(13.0)) == "MODERATE"


def test_polar_cache_keeps_the_two_solution_rating(tmp_path):
    """A polar written to the disk cache reads back its two-solution rating."""
    from ventorum.aero.polar_cache import PolarCache
    from ventorum.core.datatypes import TabulatedAirfoil

    polar = TabulatedAirfoil(
        name="cached", alpha=np.radians([0.0, 2.0, 4.0]), Cl_data=np.array([0.1, 0.3, 0.5]),
        Cd_data=np.array([0.01, 0.011, 0.012]), two_solution_rating=np.array([None, "UNRELIABLE", "MODERATE"],
                                                                            dtype=object),
    )
    cache = PolarCache(tmp_path)
    payload = {"test": "two solutions"}
    cache.put(payload, polar)
    back = cache.get(payload)
    assert back is not None
    np.testing.assert_array_equal(back.two_solution_rating, [None, "UNRELIABLE", "MODERATE"])


@pytest.mark.slow
def test_polar_source_keeps_a_two_solution_angle():
    """The live polar keeps a flagged angle with the continuation value and carries the rating.

    Closed NACA 4412, 160 panels, Re 1e6, sweep 0 to 8 deg. The sweep flags
    2, 4, 6 and 8 deg (the other route finds another converged solution at
    each). 2 deg is UNRELIABLE (dCl = 0.0109) and 4 deg is MODERATE
    (dCl = 0.0059); 6 and 8 deg are UNRELIABLE (dCl = 0.041 and 0.092).
    Before this change the flagged angles were dropped and became gaps.
    """
    from ventorum.aero.polar_source_v2d import Ventorum2DPolarSource
    from ventorum.aero.polar_table import build_polar_table

    source = Ventorum2DPolarSource(cache=False, n_panels=160)
    polar = source.polar(_sharp("4412", 160), 1e6, [0.0, 2.0, 4.0, 6.0, 8.0])
    assert source.last_dropped == 0
    assert polar.gap_mask is None
    np.testing.assert_allclose(np.degrees(polar.alpha), [0.0, 2.0, 4.0, 6.0, 8.0], rtol=0.0, atol=1e-12)
    assert polar.two_solution_rating[0] is None
    assert polar.two_solution_rating[1] == "UNRELIABLE"
    assert polar.two_solution_rating[2] == "MODERATE"
    assert polar.two_solution_rating[3] == "UNRELIABLE"
    assert polar.two_solution_rating[-1] == "UNRELIABLE"
    assert polar.two_solution_angles() is not None
    table = build_polar_table(source, _sharp("4412", 160), [1e6], [0.0, 2.0, 4.0, 6.0, 8.0], workers=1)
    row = table.at(1e6, 0.0)
    assert not row.has_gaps
    np.testing.assert_allclose(np.degrees(row.alpha), [0.0, 2.0, 4.0, 6.0, 8.0], rtol=0.0, atol=1e-12)
    # 8 deg holds the continuation value of the sweep, not the cold-start value.
    assert row.Cl(np.radians(8.0)) == pytest.approx(1.146169032830874, rel=1e-9)
