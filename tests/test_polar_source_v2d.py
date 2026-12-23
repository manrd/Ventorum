# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests for the Ventorum-2D section polar source.

The sweep tests run the viscous panel solver on NACA 0012 and are marked
slow. The small tests check the protocol, the cache and the input
validation without long solves.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import numpy as np
import pytest

from ventorum.aero.polar_cache import PolarCache
from ventorum.aero.polar_source import SectionPolarSource
from ventorum.aero.polar_source_v2d import Ventorum2DPolarSource
from ventorum.airfoil import airfoil

ALPHAS_MINUS4_TO_8 = np.arange(-4.0, 8.1, 2.0)


def test_source_implements_the_polar_protocol():
    source = Ventorum2DPolarSource(cache=False)
    assert isinstance(source, SectionPolarSource)


def test_cached_polar_keeps_the_low_reynolds_warning(tmp_path, monkeypatch):
    source = Ventorum2DPolarSource(cache=PolarCache(tmp_path), n_panels=140)
    with pytest.warns(UserWarning, match="Re = 30000.*100000"):
        fresh = source.polar("naca 0012", 3e4, [0.0, 2.0])

    def unexpected_solve(*args, **kwargs):
        pytest.fail("The polar must come from the cache.")

    monkeypatch.setattr("ventorum.aero.polar_source_v2d.solve_viscous", unexpected_solve)
    with pytest.warns(UserWarning, match="Re = 30000.*100000"):
        cached = source.polar("naca 0012", 3e4, [0.0, 2.0])
    np.testing.assert_array_equal(cached.Cl_data, fresh.Cl_data)
    np.testing.assert_array_equal(cached.Cl_circulation_data, fresh.Cl_circulation_data)


def test_concurrent_free_air_polars_use_private_pivots(monkeypatch):
    """Two calls for one section reuse the LU matrix and give the sequential bits."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from ventorum.panel2d import coupling

    source = Ventorum2DPolarSource(cache=False, n_panels=80)

    def polar(re):
        return source.polar("naca 0012", re, [0.0], tol=1e-4)

    reynolds = [1e6, 2e6]
    expected = list(map(polar, reynolds))
    assert all(len(p.alpha) == 1 for p in expected)
    (lu, piv), _ = next(reversed(coupling._free_air.values()))
    solve = coupling.scipy.linalg.lu_solve
    barrier = threading.Barrier(2, timeout=10)
    threads = set()

    def checked_solve(pair, rhs, **kwargs):
        if pair[0] is lu:
            # Check before the call. Sharing the pivot buffer can corrupt the heap.
            assert not np.shares_memory(pair[1], piv)
            thread = threading.get_ident()
            if thread not in threads:
                threads.add(thread)
                barrier.wait()
        return solve(pair, rhs, **kwargs)

    monkeypatch.setattr(coupling.scipy.linalg, "lu_solve", checked_solve)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(polar, reynolds))
    assert len(threads) == 2
    for got, ref in zip(results, expected):
        for a, b in zip(got.tables(), ref.tables()):
            np.testing.assert_array_equal(a, b)


@pytest.mark.slow
def test_naca0012_re1e6_sweep_minus4_to_8():
    source = Ventorum2DPolarSource(cache=False)
    polar = source.polar("naca 0012", 1e6, ALPHAS_MINUS4_TO_8)
    deg = np.degrees(np.asarray(polar.alpha))
    assert deg.size == 7
    np.testing.assert_allclose(deg, ALPHAS_MINUS4_TO_8, atol=1e-12)
    assert "0 of 7 alpha dropped" in polar.name
    assert "h=free air" in polar.name
    zero = int(np.flatnonzero(np.isclose(deg, 0.0))[0])
    assert abs(float(polar.Cl_data[zero])) < 1e-6
    assert np.all(np.asarray(polar.Cd_data) > 0.0)
    assert float(polar.Cl_data[-1]) > 0.0 > float(polar.Cl_data[0])


def _fake_viscous_result(alpha_deg, height=None):
    """Canned solver result: thin-airfoil lift, constant drag, all converged.

    In ground effect the circulation lift differs from the pressure lift, as
    in the real solver.
    """
    alphas = np.atleast_1d(np.asarray(alpha_deg, dtype=float))
    shift = 0.0 if height is None else 0.01 / float(height)
    return SimpleNamespace(
        alpha=alphas,
        Cl=2.0 * np.pi * np.radians(alphas) + shift,
        Cl_circulation=2.0 * np.pi * np.radians(alphas) + 2.0 * shift,
        Cd=np.full(alphas.shape, 0.008),
        Cm=np.zeros(alphas.shape),
        converged=np.ones(alphas.shape, dtype=bool),
    )


@pytest.fixture
def fake_solver(monkeypatch):
    """Replace the 2D solver by a recorder, so the tests need no solve."""
    import ventorum.aero.polar_source_v2d as module

    calls: list[dict] = []

    def fake_solve(bodies, alpha_deg, Re, **kwargs):
        # The source passes an AirfoilShape (with its reference geometry): record both.
        calls.append({"bodies": np.asarray(getattr(bodies, "coords", bodies)), "shape": bodies,
                      "alpha_deg": np.asarray(alpha_deg), "Re": Re, **kwargs})
        return _fake_viscous_result(alpha_deg, kwargs.get("height"))

    monkeypatch.setattr(module, "solve_viscous", fake_solve)
    return calls


def test_flagged_converged_angles_are_dropped(monkeypatch):
    """Regression: a converged angle with a near-wake sawtooth note (a probable false branch) entered the polar.

    An angle with a transition rule note is dropped in the same way.
    """
    import ventorum.aero.polar_source_v2d as module

    def fake_solve(bodies, alpha_deg, Re, **kwargs):
        res = _fake_viscous_result(alpha_deg, kwargs.get("height"))
        res.reason = ["converged",
                      "converged; near-wake sawtooth: the wake momentum thickness alternates behind the trailing edge",
                      "converged; transition rule: the transition point lies outside its interval",
                      "converged"]
        return res

    monkeypatch.setattr(module, "solve_viscous", fake_solve)
    source = Ventorum2DPolarSource(cache=False)
    polar = source.polar("naca 0012", 1e6, [0.0, 2.0, 4.0, 6.0])
    np.testing.assert_allclose(np.degrees(polar.alpha), [0.0, 6.0])
    assert source.last_dropped == 2
    assert "2 of 4 alpha dropped" in polar.name
    assert polar.gap_mask is not None


def test_strip_warnings_keeps_the_two_solution_note():
    """The batch warning of a two-solution angle is matched to its row, not lost."""
    from ventorum.aero.polar_source_v2d import _strip_warnings

    text = ("solve_viscous_batch: alpha = 8 deg: two converged solutions at this closed sharp trailing edge: "
            "cold start at the angle: Cl = 1.2, Cd = 0.01, Cm = -0.07; warm start from 6 deg: "
            "Cl = 1.1, Cd = 0.01, Cm = -0.06. Trust rating UNRELIABLE.")
    row = SimpleNamespace(converged=True, alpha=8.0, reason=text.removeprefix("solve_viscous_batch: "))
    note = UserWarning(text)
    assert _strip_warnings([[row]], [note]) == [[note]]


def test_protocol_keyword_call_works(fake_solver):
    """Regression: polar(*args) refused section=, Re= and alphas_deg= keywords."""
    source = Ventorum2DPolarSource(cache=False)
    polar = source.polar(section="naca 0012", Re=1e6, alphas_deg=[0.0, 2.0])
    np.testing.assert_allclose(np.degrees(polar.alpha), [0.0, 2.0])
    params = inspect.signature(source.polar).parameters
    assert list(params)[:3] == ["section", "Re", "alphas_deg"]
    for name in ("mach", "flap", "height"):
        assert params[name].kind is inspect.Parameter.KEYWORD_ONLY


def test_check_two_solutions_option_reaches_the_solver(fake_solver):
    """The source forwards check_two_solutions as a solver option (and keeps the default)."""
    source = Ventorum2DPolarSource(cache=False)
    source.polar("naca 0012", 1e6, [0.0])
    assert "check_two_solutions" not in fake_solver[-1]
    source.polar("naca 0012", 1e6, [0.0], check_two_solutions=False)
    assert fake_solver[-1]["check_two_solutions"] is False


def test_same_call_uses_the_cache(tmp_path, fake_solver):
    source = Ventorum2DPolarSource(cache=PolarCache(tmp_path), n_panels=80)
    first = source.polar("naca 0012", 1e6, [0.0, 4.0])
    assert len(fake_solver) == 1
    second = source.polar("naca 0012", 1e6, [0.0, 4.0])
    assert len(fake_solver) == 1
    np.testing.assert_array_equal(second.alpha, first.alpha)
    np.testing.assert_array_equal(second.Cl_data, first.Cl_data)
    np.testing.assert_array_equal(second.Cd_data, first.Cd_data)
    # The height is part of the key, so another height solves again.
    third = source.polar("naca 0012", 1e6, [0.0, 4.0], height=50.0)
    assert len(fake_solver) == 2
    assert not np.array_equal(third.Cl_data, first.Cl_data)
    # The options are part of the key too.
    source.polar("naca 0012", 1e6, [0.0, 4.0], ncrit=7.0)
    assert len(fake_solver) == 3
    source.polar("naca 0012", 1e6, [0.0, 4.0], flap=(0.75, 0.5, 10.0))
    assert len(fake_solver) == 4
    assert len(list(tmp_path.glob("*.json"))) == 4


def test_cached_flap_skips_repanel_and_deflection(tmp_path, fake_solver, monkeypatch):
    """A hit on the original points needs no work on the mesh or flap."""
    from ventorum.airfoil import AirfoilShape

    section = airfoil("2412", n_points=121)
    source = Ventorum2DPolarSource(cache=PolarCache(tmp_path), n_panels=80)
    options = dict(flap=(0.75, 0.5, 5.0), height=0.7)
    fresh = source.polar(section, 1e6, [0.0, 2.0], **options)
    assert fake_solver[-1]["shape"].reference is not None

    def unexpected(*args, **kwargs):
        pytest.fail("The cached polar already includes the mesh and flap settings.")

    monkeypatch.setattr(AirfoilShape, "repanel", unexpected)
    monkeypatch.setattr(AirfoilShape, "with_flap", unexpected)
    hit = source.polar(section, 1e6, [2.0, 0.0], **options)
    assert len(fake_solver) == 1
    assert hit.name == fresh.name
    for field in ("alpha", "Cl_data", "Cd_data", "Cm_data", "Cl_circulation_data"):
        np.testing.assert_array_equal(getattr(hit, field), getattr(fresh, field))


def test_cache_key_holds_package_version_and_solver_revision(tmp_path, fake_solver, monkeypatch):
    """Regression: the key had no solver version, so a new solver read old polars."""
    import ventorum
    import ventorum.aero.polar_source_v2d as module
    import ventorum.panel2d as panel2d

    source = Ventorum2DPolarSource(cache=PolarCache(tmp_path))
    source.polar("naca 0012", 1e6, [0.0, 2.0])
    source.polar("naca 0012", 1e6, [0.0, 2.0])
    assert len(fake_solver) == 1
    monkeypatch.setattr(panel2d, "SOLVER_REVISION", "next")
    source.polar("naca 0012", 1e6, [0.0, 2.0])
    assert len(fake_solver) == 2
    monkeypatch.setattr(ventorum, "__version__", "99.0.0")
    source.polar("naca 0012", 1e6, [0.0, 2.0])
    assert len(fake_solver) == 3
    monkeypatch.setattr(module, "solver_fingerprint", lambda: "another solver source")
    source.polar("naca 0012", 1e6, [0.0, 2.0])
    assert len(fake_solver) == 4
    info = source.describe()
    assert info["source"] == "Ventorum2DPolarSource"
    assert "99.0.0" in info["version"] and "next" in info["version"]
    assert info["options"]["n_panels"] == 160 and info["options"]["ncrit"] == 9.0
    assert len(module.solver_fingerprint()) > 0


def _switch_kernels(monkeypatch, backend, available=True, build="build 1"):
    """Set the state of the kernel backend switch as if Tenuon is (or is not) available. No Tenuon kernel runs."""
    from ventorum.aero import vortex
    from ventorum.panel2d import kernels_tenuon
    from ventorum.utils import tenuon

    monkeypatch.setattr(kernels_tenuon, "_ENABLED", None)
    monkeypatch.setattr(vortex, "_kernel_backend", backend)
    monkeypatch.setattr(vortex, "_tenuon_manual_ready", lambda: available)
    monkeypatch.setattr(tenuon, "available", lambda: available)
    monkeypatch.setattr(tenuon, "capability_key", lambda: build)


@pytest.mark.parametrize(("backend", "available"), [("auto", True), ("numpy", True), ("tenuon", False)])
@pytest.mark.parametrize(("section", "options", "key"), [
    ("naca 0012", {}, "18f736535dc89d592e66d0e9914c46634fc904e7d8eaa0a26921324f3823aa12"),
    ("naca 2412", {"height": 0.7, "flap": (0.75, 0.5, 10.0)},
     "66a78cdead9f5f17f85deeb7ffee0531152485bff72029bede571c9dd08ceaa5"),
])
def test_default_kernels_keep_the_pinned_cache_key(tmp_path, fake_solver, monkeypatch, section, options, key,
                                                   backend, available):
    """The cache files of the default 2D kernels stay valid: their key has no backend entry.

    The keys are the values from before the backend entry. The 2D solver does not use Tenuon when it is not
    selected, and it does not use it when it is selected but not available.
    """
    import ventorum
    import ventorum.aero.polar_source_v2d as module
    import ventorum.panel2d as panel2d

    monkeypatch.setattr(ventorum, "__version__", "1.0.0")
    monkeypatch.setattr(panel2d, "SOLVER_REVISION", "pinned")
    monkeypatch.setattr(module, "solver_fingerprint", lambda: "pinned")
    _switch_kernels(monkeypatch, backend, available)
    Ventorum2DPolarSource(cache=PolarCache(tmp_path), n_panels=80).polar(section, 1e6, [0.0, 4.0], **options)
    assert [path.stem for path in tmp_path.glob("*.json")] == [key]


def test_each_2d_kernel_backend_has_its_own_cache_entry(tmp_path, fake_solver, monkeypatch):
    """Regression: after a switch to or from Tenuon the source read the polar of the other kernels.

    The two backends agree to round-off only, so the run did not repeat bit for bit.
    """
    payloads = []
    real = PolarCache.key

    def recorded(payload):
        payloads.append(dict(payload))
        return real(payload)

    monkeypatch.setattr(PolarCache, "key", staticmethod(recorded))
    source = Ventorum2DPolarSource(cache=PolarCache(tmp_path), n_panels=80)
    for backend, solves in (("auto", 1), ("tenuon", 2), ("auto", 2), ("tenuon", 2)):
        _switch_kernels(monkeypatch, backend)
        source.polar("naca 0012", 1e6, [0.0, 4.0])
        assert len(fake_solver) == solves, backend
    default, selected = payloads[0], payloads[-1]
    assert "kernel_backend" not in default
    assert selected == {**default, "kernel_backend": {"name": "tenuon", "capability_key": "build 1"}}
    assert len(list(tmp_path.glob("*.json"))) == 2


def test_each_tenuon_build_has_its_own_cache_entry(tmp_path, fake_solver, monkeypatch):
    """After an update of Tenuon the source does not read the polar of the former build."""
    source = Ventorum2DPolarSource(cache=PolarCache(tmp_path), n_panels=80)
    for build, solves in (("build 1", 1), ("build 2", 2), ("build 1", 2)):
        _switch_kernels(monkeypatch, "tenuon", build=build)
        source.polar("naca 0012", 1e6, [0.0, 4.0])
        assert len(fake_solver) == solves, build


@pytest.mark.parametrize(("start", "end"), [("auto", "tenuon"), ("tenuon", "auto")])
def test_a_polar_of_two_kernel_sets_is_not_stored(tmp_path, fake_solver, monkeypatch, start, end):
    """Another thread can change the kernels during a solve.

    Regression: the source stored such a polar under the kernels of the start.
    """
    import ventorum.aero.polar_source_v2d as module

    solve = module.solve_viscous

    def switched(*args, **kwargs):
        res = solve(*args, **kwargs)
        _switch_kernels(monkeypatch, end)
        return res

    _switch_kernels(monkeypatch, start)
    monkeypatch.setattr(module, "solve_viscous", switched)
    source = Ventorum2DPolarSource(cache=PolarCache(tmp_path), n_panels=80)
    polar = source.polar("naca 0012", 1e6, [0.0, 4.0])
    assert len(polar.alpha) == 2
    assert list(tmp_path.iterdir()) == []


def test_a_polar_with_a_tenuon_kernel_is_not_a_default_entry(tmp_path, fake_solver, monkeypatch):
    """The solver reports a Tenuon kernel of the solve, also when the default kernels are back at its end."""
    import ventorum.aero.polar_source_v2d as module

    solve = module.solve_viscous

    def mixed(*args, **kwargs):
        res = solve(*args, **kwargs)
        res.details = [{}, {"dispatch": {"backend": "tenuon"}}]
        return res

    _switch_kernels(monkeypatch, "auto")
    source = Ventorum2DPolarSource(cache=PolarCache(tmp_path), n_panels=80)
    with monkeypatch.context() as patch:
        patch.setattr(module, "solve_viscous", mixed)
        source.polar("naca 0012", 1e6, [0.0, 4.0])
    assert list(tmp_path.iterdir()) == []
    source.polar("naca 0012", 1e6, [0.0, 4.0])
    assert len(list(tmp_path.iterdir())) == 1


def test_height_and_flap_pass_through(fake_solver):
    source = Ventorum2DPolarSource(cache=False, n_panels=100)
    source.polar("naca 0012", 1e6, [2.0], height=0.4, flap=(0.7, 0.25, 8.0))
    call = fake_solver[-1]
    assert call["height"] == pytest.approx(0.4)
    # The flapped geometry goes to the solver: the trailing edge moved down.
    te_y = 0.5 * (call["bodies"][0, 1] + call["bodies"][-1, 1])
    # 0.3 chord of flap turned 8 deg down: about -0.042 chord.
    assert te_y < -0.03
    source.polar("naca 0012", 1e6, [2.0])
    assert fake_solver[-1]["height"] is None


def test_flap_tuple_is_the_common_three_tuple(fake_solver):
    """Owner decision: (x_hinge, y_hinge, deflection_deg) only, no 2-tuple alias."""
    source = Ventorum2DPolarSource(cache=False)
    with pytest.raises(ValueError, match="3 numbers"):
        source.polar("naca 0012", 1e6, [0.0], flap=(0.75, 10.0))
    with pytest.raises(ValueError, match="thickness"):
        source.polar("naca 0012", 1e6, [0.0], flap=(0.75, 2.0, 10.0))
    with pytest.raises(ValueError, match="Unknown Ventorum-2D option"):
        source.polar("naca 0012", 1e6, [0.0], bogus=1)
    assert fake_solver == []


def test_nonconverged_points_are_absent():
    source = Ventorum2DPolarSource(cache=False)
    polar = source.polar("naca 0012", 1e6, [0.0, 4.0], max_iter=1)
    assert len(polar.alpha) == 0
    assert "2 of 2 alpha dropped" in polar.name


def test_failed_flap_sweep_uses_deflection_continuation(tmp_path, monkeypatch):
    """Retry from the clean section and apply the same checks to the new rows."""
    import ventorum.aero.polar_source_v2d as module
    from ventorum.panel2d import viscous

    calls = []

    def failed(shape, angles, re, **options):
        calls.append((shape, angles, re, options))
        result = _fake_viscous_result(angles)
        result.converged[:] = False
        result.reason = ["", "stagnation at the hinge", "", "budget"]
        return result

    def continuation(shape, angles, re, *, x_hinge, y_hinge, deflection_deg, **options):
        direct, requested, reynolds, settings = calls[0]
        assert shape.reference is None
        assert (x_hinge, y_hinge, deflection_deg) == (0.7, 0.25, -8.0)
        target = shape.with_flap(x_hinge, deflection_deg, y_hinge)
        np.testing.assert_array_equal(target.coords, direct.coords)
        np.testing.assert_array_equal(angles, requested)
        assert re == reynolds
        assert settings.pop("check_input") is False
        assert settings.pop("return_solve_mesh") is True
        assert options == settings
        calls.append((shape, angles, re, options))
        result = _fake_viscous_result(angles, options["height"])
        result.converged[1] = False
        result.reason = ["converged", "stagnation", "converged; transition rule: invalid", "converged"]
        return result

    monkeypatch.setattr(module, "solve_viscous", failed)
    monkeypatch.setattr(viscous, "solve_viscous_flapped", continuation)
    source = Ventorum2DPolarSource(cache=PolarCache(tmp_path), n_panels=80)
    args = (_scaled_4412(2.0, LE_OFFSET), 1e6, [3.0, 0.0, 1.0, 2.0])
    options = dict(flap=(0.7, 0.25, -8.0), height=0.4, tol=1e-5, ncrit=8.0,
                   xtr=(0.3, 0.6), chord_ref=2.4, moment_ref=(0.7, 0.2),
                   check_input=False, return_solve_mesh=True)
    for notes in (("direct flap sweep did not converge at alpha 1 deg: stagnation at the hinge",), ()):
        polar = source.polar(*args, **options)
        assert len(calls) == 2
        assert source.last_dropped == 2
        # The polar states the retry. Only a solve gives the reason of the direct sweep.
        assert polar.name.endswith("(2 of 4 alpha dropped); deflection continuation")
        assert source.last_flap_continuation is True
        assert source.last_notes == notes
        np.testing.assert_array_equal(polar.gap_mask, [True])
        expected = _fake_viscous_result([0.0, 3.0], height=0.4)
        np.testing.assert_array_equal(polar.alpha, np.radians(expected.alpha))
        for name in ("Cl", "Cd", "Cm", "Cl_circulation"):
            np.testing.assert_array_equal(getattr(polar, name + "_data"), getattr(expected, name))


def test_flap_continuation_requires_a_failed_sweep_and_no_explicit_work_limit(monkeypatch):
    """Keep partial sweeps, flagged rows and explicit work limits on the direct path."""
    import ventorum.aero.polar_source_v2d as module
    from ventorum.panel2d import viscous

    def direct(shape, angles, re, **options):
        result = _fake_viscous_result(angles)
        result.converged[:] = angles > 0.0
        result.reason = ["converged; near-wake sawtooth" if a == 2.0 else "" for a in angles]
        return result

    def unexpected(*args, **kwargs):
        pytest.fail("The polar must keep the direct solve.")

    monkeypatch.setattr(module, "solve_viscous", direct)
    monkeypatch.setattr(viscous, "solve_viscous_flapped", unexpected)
    source = Ventorum2DPolarSource(cache=False)
    flap = (0.75, 0.5, 10.0)
    source.last_flap_continuation, source.last_notes = True, ("old",)
    for options in ({}, {"flap": (0.75, 0.5, 0.0)}, {"flap": flap, "work_budget": 1}):
        assert not source.polar("4412", 1e6, [0.0], **options).alpha.size
        assert (source.last_flap_continuation, source.last_notes) == (False, ())
    assert not source.polar("4412", 1e6, [2.0], flap=flap).alpha.size
    partial = source.polar("4412", 1e6, [0.0, 1.0], flap=flap)
    np.testing.assert_array_equal(partial.alpha, np.radians([1.0]))
    assert not partial.name.endswith("deflection continuation")
    assert source.last_flap_continuation is False


def test_old_empty_flap_polar_in_the_cache_does_not_prevent_the_retry(tmp_path, monkeypatch):
    """An empty flap polar under the key without the continuation entry is not read back."""
    import ventorum.aero.polar_source_v2d as module
    from ventorum.core.datatypes import TabulatedAirfoil
    from ventorum.panel2d import viscous

    def failed(shape, angles, re, **options):
        result = _fake_viscous_result(angles)
        result.converged[:] = False
        return result

    retries = []

    def continuation(shape, angles, re, **options):
        retries.append(angles)
        return _fake_viscous_result(angles)

    monkeypatch.setattr(module, "solve_viscous", failed)
    monkeypatch.setattr(viscous, "solve_viscous_flapped", continuation)
    payloads = []
    first = PolarCache(tmp_path / "first")
    monkeypatch.setattr(first, "put", lambda payload, polar: payloads.append(dict(payload)))
    args = ("4412", 1e6, [0.0, 2.0])
    Ventorum2DPolarSource(cache=first).polar(*args, flap=(0.75, 0.5, 10.0))
    assert len(retries) == 1 and payloads[0].pop("flap_continuation") is True

    # The key of an older version holds an empty polar.
    old = PolarCache(tmp_path / "old")
    empty = np.array([])
    old.put(payloads[0], TabulatedAirfoil(name="old empty", alpha=empty, Cl_data=empty, Cd_data=empty,
                                          Cm_data=empty, Cl_circulation_data=empty))
    assert old.get(payloads[0]) is not None
    polar = Ventorum2DPolarSource(cache=old).polar(*args, flap=(0.75, 0.5, 10.0))
    assert len(retries) == 2
    np.testing.assert_array_equal(polar.alpha, np.radians([0.0, 2.0]))


@pytest.mark.slow
def test_flap_deflection_adds_lift():
    """A 5 deg plain flap adds lift (thin-airfoil theory: Cl about 0.33 at alpha 0).

    The deflection is 5 deg because at 10 deg the viscous solver converges
    erratically for every hinge treatment (a solver limit, tested in
    test_panel2d_viscous_wake).
    """
    source = Ventorum2DPolarSource(cache=False)
    clean = source.polar("naca 0012", 1e6, [0.0])
    flapped = source.polar("naca 0012", 1e6, [0.0], flap=(0.75, 0.5, 5.0))
    assert abs(float(clean.Cl_data[0])) < 1e-6
    assert float(flapped.Cl_data[0]) > 0.2
    assert float(flapped.Cd_data[0]) > 0.0


@pytest.mark.slow
def test_section_kinds_agree():
    shape = airfoil("naca 0012")
    source = Ventorum2DPolarSource(cache=False)
    from_name = source.polar("naca 0012", 1e6, [2.0])
    from_array = source.polar(shape.coords, 1e6, [2.0])
    from_shape = source.polar(shape, 1e6, [2.0])
    np.testing.assert_array_equal(from_array.Cl_data, from_name.Cl_data)
    np.testing.assert_array_equal(from_array.Cd_data, from_name.Cd_data)
    np.testing.assert_array_equal(from_shape.Cl_data, from_name.Cl_data)
    np.testing.assert_array_equal(from_shape.Cd_data, from_name.Cd_data)


@pytest.mark.slow
def test_height_polars():
    source = Ventorum2DPolarSource(cache=False)
    free = source.polar("naca 0012", 1e6, [2.0])
    near = source.polar("naca 0012", 1e6, [2.0], height=0.2)
    assert "h=free air" in free.name
    assert "h=0.2" in near.name
    assert np.isfinite(near.Cl_data[0])
    assert float(near.Cd_data[0]) > 0.0


#: Largest |Cl(h/c = 50) - Cl(free air)| [-] at alpha 2 deg. The image of
#: the bound vortex lowers the onset speed by Gamma / (4 pi h), which
#: changes Cl by about Cl^2 c / (4 pi h) = 8e-5 here (the inviscid 2D
#: solver gives 4e-5). The bound adds the coupling tolerance of the
#: viscous solve with margin.
HEIGHT_50_CL_TOLERANCE = 1e-4


@pytest.mark.slow
def test_far_ground_matches_free_air():
    """At h/c 50 the polar is the free-air polar within a stated tolerance.

    The former check (h/c 1000 equal to free air) passed only because the
    solver treated heights of 500 chords or more as free air.
    """
    source = Ventorum2DPolarSource(cache=False)
    free = source.polar("naca 0012", 1e6, [2.0])
    far = source.polar("naca 0012", 1e6, [2.0], height=50.0)
    assert "h=50" in far.name
    assert abs(float(far.Cl_data[0]) - float(free.Cl_data[0])) < HEIGHT_50_CL_TOLERANCE


def test_input_validation():
    source = Ventorum2DPolarSource(cache=False)
    with pytest.raises(ValueError, match="mach"):
        source.polar("naca 0012", 1e6, [0.0], mach=0.2)
    with pytest.raises(ValueError, match="Re"):
        source.polar("naca 0012", 0.0, [0.0])
    with pytest.raises(ValueError, match="alphas_deg"):
        source.polar("naca 0012", 1e6, [])
    # The protocol signature names Re: a second Re is refused by the call.
    with pytest.raises(TypeError, match="multiple values"):
        source.polar("naca 0012", 1e6, [0.0], Re=2e6)
    with pytest.raises(ValueError, match="height"):
        source.polar("naca 0012", 1e6, [0.0], height=0.0)
    with pytest.raises(ValueError, match="x_hinge"):
        source.polar("naca 0012", 1e6, [0.0], flap=(0.01, 0.5, 10.0))
    with pytest.raises(TypeError, match="cache"):
        Ventorum2DPolarSource(cache="yes")
    with pytest.raises(ValueError, match="n_panels"):
        Ventorum2DPolarSource(cache=False, n_panels=1)
    with pytest.raises(ValueError, match="ncrit"):
        Ventorum2DPolarSource(cache=False, ncrit=0.0)
    with pytest.raises(ValueError, match="xtr"):
        Ventorum2DPolarSource(cache=False, xtr=(1.5, 1.0))
    with pytest.raises(ValueError, match="backend"):
        Ventorum2DPolarSource(cache=False, backend="torch")


def test_coordinate_file_section_is_keyed_by_its_points(tmp_path, fake_solver):
    """Regression: a file path got generator options (TypeError) and a key by name.

    A coordinate file must work as a section, and the cache key must use the
    points, so that an edited file with the same name solves again.
    """
    from ventorum.airfoil import airfoil
    from ventorum.airfoil.io import write_selig

    path = tmp_path / "section.dat"
    write_selig(airfoil("0012"), path)
    source = Ventorum2DPolarSource(cache=PolarCache(tmp_path / "cache"), n_panels=80)
    source.polar(str(path), 1e6, [0.0, 2.0])
    source.polar(str(path), 1e6, [0.0, 2.0])
    assert len(fake_solver) == 1
    write_selig(airfoil("2412"), path)
    source.polar(str(path), 1e6, [0.0, 2.0])
    assert len(fake_solver) == 2


def test_flap_uses_the_undeflected_chord(fake_solver):
    """The reference chord and moment point of a flapped section are those of the section before the deflection.

    The source passes the flapped shape, which holds the reference geometry of the undeflected section;
    the solver takes its defaults from it. Explicit chord_ref and moment_ref are options that win.
    """
    from ventorum.panel2d.solver import resolve_reference, section_chord

    source = Ventorum2DPolarSource(cache=False, n_panels=100)
    source.polar("naca 0012", 1e6, [2.0], flap=(0.75, 0.5, 20.0))
    flapped = fake_solver[-1]
    source.polar("naca 0012", 1e6, [2.0])
    clean = fake_solver[-1]
    chord = airfoil("naca 0012", n_points=101).chord
    assert resolve_reference(flapped["shape"]) == resolve_reference(clean["shape"]) == (chord, (0.25, 0.0),
                                                                                          (0.25, 0.0))
    assert "chord_ref" not in flapped and "moment_ref" not in flapped
    # The deflected section is about 1.1 % shorter (20 deg flap of 0.25 chord).
    assert section_chord(flapped["bodies"]) < 0.99 * chord
    source.polar("naca 0012", 1e6, [0.0], flap=(0.75, 0.5, 20.0), chord_ref=0.5, moment_ref=(0.3, 0.01))
    assert fake_solver[-1]["chord_ref"] == 0.5 and fake_solver[-1]["moment_ref"] == (0.3, 0.01)


def test_reference_options_are_in_the_cache_key(tmp_path, fake_solver):
    """chord_ref and moment_ref are options of the polar: each value solves again and is read back."""
    source = Ventorum2DPolarSource(cache=PolarCache(tmp_path), n_panels=80)
    source.polar("naca 0012", 1e6, [0.0, 2.0])
    assert len(fake_solver) == 1
    source.polar("naca 0012", 1e6, [0.0, 2.0], chord_ref=None, moment_ref=None)
    assert len(fake_solver) == 1
    source.polar("naca 0012", 1e6, [0.0, 2.0], chord_ref=2.0)
    assert len(fake_solver) == 2 and fake_solver[-1]["chord_ref"] == 2.0
    source.polar("naca 0012", 1e6, [0.0, 2.0], chord_ref=2)
    assert len(fake_solver) == 2
    source.polar("naca 0012", 1e6, [0.0, 2.0], moment_ref=(0.5, 0.0))
    assert len(fake_solver) == 3 and fake_solver[-1]["moment_ref"] == (0.5, 0.0)
    source.polar("naca 0012", 1e6, [0.0, 2.0], moment_ref=[0.5, 0.0])
    assert len(fake_solver) == 3
    source.polar("naca 0012", 1e6, [0.0, 2.0], moment_ref=(0.5, 0.1))
    assert len(fake_solver) == 4
    assert source.describe(chord_ref=2.0)["options"]["chord_ref"] == 2.0
    # A shape with a stored reference geometry is keyed by it too.
    shape = airfoil("naca 0012", n_points=81)
    flapped_ref = shape.with_flap(x_hinge=0.75, deflection=0.0)
    source.polar(shape, 1e6, [0.0, 2.0])
    assert len(fake_solver) == 5
    source.polar(flapped_ref, 1e6, [0.0, 2.0])
    assert len(fake_solver) == 6
    for bad in ({"chord_ref": 0.0}, {"chord_ref": -1.0}, {"moment_ref": (0.25,)}, {"moment_ref": (0.2, np.nan)}):
        with pytest.raises(ValueError, match=next(iter(bad))):
            source.polar("naca 0012", 1e6, [0.0], **bad)
    assert len(fake_solver) == 6


def test_nan_loads_of_failed_angles_are_dropped(monkeypatch):
    """A failed angle has NaN loads in the solver result; the polar drops it and holds finite values only."""
    import ventorum.aero.polar_source_v2d as module

    def fake_solve(bodies, alpha_deg, Re, **kwargs):
        res = _fake_viscous_result(alpha_deg)
        res.converged = np.array([True, False])
        for name in ("Cl", "Cd", "Cm"):
            getattr(res, name)[1] = np.nan
        return res

    monkeypatch.setattr(module, "solve_viscous", fake_solve)
    polar = Ventorum2DPolarSource(cache=False).polar("naca 0012", 1e6, [0.0, 4.0])
    assert "1 of 2 alpha dropped" in polar.name
    assert np.all(np.isfinite(polar.Cl_data)) and np.all(np.isfinite(polar.Cd_data))
    np.testing.assert_allclose(np.degrees(polar.alpha), [0.0])


def test_cache_hit_sets_last_dropped(tmp_path, monkeypatch):
    """Regression: a cache hit kept last_dropped of the previous call."""
    import ventorum.aero.polar_source_v2d as module

    def fake_solve(bodies, alpha_deg, Re, **kwargs):
        res = _fake_viscous_result(alpha_deg)
        res.converged = np.array([True, False])
        return res

    monkeypatch.setattr(module, "solve_viscous", fake_solve)
    source = Ventorum2DPolarSource(cache=PolarCache(tmp_path))
    source.polar("naca 0012", 1e6, [0.0, 4.0])
    assert source.last_dropped == 1
    source.last_dropped = 0
    source.polar("naca 0012", 1e6, [0.0, 4.0])
    assert source.last_dropped == 1


def test_newton_tolerance_is_in_the_polar_metadata_and_the_cache_key(tmp_path, fake_solver):
    """The Newton tolerance of the solve is stated in the polar name, in describe() and in the cache key.

    Regression: the polar itself did not state the tolerance, so polars of the source with different
    tolerances could not be told apart.
    """
    source = Ventorum2DPolarSource(cache=PolarCache(tmp_path), n_panels=80)
    default = source.polar("naca 0012", 1e6, [0.0, 2.0])
    assert fake_solver[-1]["tol"] == 1e-6
    assert "tol=1e-06" in default.name
    assert source.describe()["options"]["tol"] == 1e-6
    loose = source.polar("naca 0012", 1e6, [0.0, 2.0], tol=1e-4)
    assert len(fake_solver) == 2 and fake_solver[-1]["tol"] == 1e-4
    assert "tol=0.0001" in loose.name
    assert source.describe(tol=1e-4)["options"]["tol"] == 1e-4
    # The cache gives back each polar with its own tolerance.
    assert "tol=1e-06" in source.polar("naca 0012", 1e6, [0.0, 2.0]).name
    assert "tol=0.0001" in source.polar("naca 0012", 1e6, [0.0, 2.0], tol=1e-4).name
    assert len(fake_solver) == 2


def test_default_newton_tolerance_is_the_solve_viscous_default(fake_solver):
    """The source solves with the Newton tolerance of solve_viscous (1e-6) by default.

    Regression: the default of the source was 1e-4. Measured against 1e-6 (NACA 0012 and 4412, Re 1e6
    and 3e6, -4 to 12 deg), it changed Cl by up to 6.1e-5 and Cd by up to 6.2e-5 (relative).
    """
    from ventorum.panel2d.viscous import solve_viscous

    source = Ventorum2DPolarSource(cache=False)
    source.polar("naca 0012", 1e6, [0.0])
    assert fake_solver[-1]["tol"] == inspect.signature(solve_viscous).parameters["tol"].default == 1e-6
    assert source.describe()["options"]["tol"] == 1e-6


# ── Unit-chord map of the section ────────────────────────────────────────────

#: Leading-edge offset [chord units] of the shifted test sections.
LE_OFFSET = np.array([0.37, -0.21])


def _scaled_4412(scale, offset=(0.0, 0.0)):
    """NACA 4412 points (161, the source default) at another chord and position [chord units]."""
    return airfoil("naca 4412", n_points=161).coords * scale + np.asarray(offset)


def test_section_of_any_size_reaches_the_solver_at_unit_chord(fake_solver):
    """Regression: a section at chord 2 gave the height and the hinge in coordinate units, not in chords.

    The solver must get the same unit-chord points, height, hinge and reference options for a section
    at chord 2 (also with its leading edge away from the origin) as for the unit-chord section.
    """
    source = Ventorum2DPolarSource(cache=False)
    unit = airfoil("naca 4412", n_points=161)
    origin, scale = unit.unit_chord_map()
    kw = dict(height=0.3, flap=(0.75, 0.5, 10.0))
    source.polar(unit.coords, 1e6, [2.0], **kw)
    ref_call = fake_solver[-1]
    for given in (_scaled_4412(2.0), _scaled_4412(2.0, LE_OFFSET)):
        source.polar(given, 1e6, [2.0], **kw)
        call = fake_solver[-1]
        np.testing.assert_allclose(call["bodies"], ref_call["bodies"], rtol=0.0, atol=1e-14)
        assert call["height"] == ref_call["height"] == 0.3
    # The reference options are in the frame of the section as given: the source maps them too.
    source.polar(unit.coords, 1e6, [2.0], chord_ref=1.2, moment_ref=(0.3, 0.01))
    ref_call = fake_solver[-1]
    source.polar(_scaled_4412(2.0, LE_OFFSET), 1e6, [2.0], chord_ref=2.4,
                 moment_ref=tuple(2.0 * np.array([0.3, 0.01]) + LE_OFFSET))
    call = fake_solver[-1]
    assert call["chord_ref"] == pytest.approx(ref_call["chord_ref"], rel=1e-14)
    np.testing.assert_allclose(call["moment_ref"], ref_call["moment_ref"], rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(ref_call["moment_ref"], (np.array([0.3, 0.01]) - origin) / scale, rtol=1e-15)


def test_scaled_section_reads_the_cache_entry_of_the_unit_chord_section(tmp_path, fake_solver):
    """A unit-chord section and its copies at chord 2 (also shifted) have one cache entry."""
    source = Ventorum2DPolarSource(cache=PolarCache(tmp_path), n_panels=80)
    unit = airfoil("naca 4412", n_points=81).coords
    source.polar(unit, 1e6, [0.0, 2.0], height=0.3)
    source.polar(2.0 * unit, 1e6, [0.0, 2.0], height=0.3)
    source.polar(2.0 * unit + LE_OFFSET, 1e6, [0.0, 2.0], height=0.3)
    assert len(fake_solver) == 1


def test_unit_chord_section_at_the_origin_is_not_changed(fake_solver):
    """NACA 0012 (leading edge at the origin, chord 1) reaches the solver bit for bit as given."""
    source = Ventorum2DPolarSource(cache=False)
    given = airfoil("naca 0012", n_points=161)
    for section in ("naca 0012", given, given.coords):
        source.polar(section, 1e6, [2.0], height=0.3, moment_ref=(0.3, 0.01), chord_ref=1.2)
        call = fake_solver[-1]
        np.testing.assert_array_equal(call["bodies"], given.coords)
        assert call["height"] == 0.3 and call["chord_ref"] == 1.2 and call["moment_ref"] == (0.3, 0.01)
    flapped = given.with_flap(x_hinge=0.75, deflection=10.0, y_hinge=0.5)
    source.polar("naca 0012", 1e6, [2.0], flap=(0.75, 0.5, 10.0))
    np.testing.assert_array_equal(fake_solver[-1]["bodies"], flapped.coords)


def test_flapped_shape_with_a_stored_reference_uses_the_reference_chord_line(fake_solver):
    """A pre-flapped shape keeps the frame of its section before the deflection (its reference geometry)."""
    from ventorum.airfoil import AirfoilShape

    source = Ventorum2DPolarSource(cache=False, n_panels=160)
    unit = airfoil("naca 0012", n_points=161).with_flap(x_hinge=0.75, deflection=10.0, y_hinge=0.5)
    # The same flapped section at chord 2 with its leading edge at LE_OFFSET.
    moved = AirfoilShape(name="moved", coords=2.0 * unit.coords + LE_OFFSET,
                         reference=unit.reference.mapped(-LE_OFFSET / 2.0, np.eye(2), 0.5))
    source.polar(unit, 1e6, [2.0])
    ref_call = fake_solver[-1]
    source.polar(moved, 1e6, [2.0])
    call = fake_solver[-1]
    np.testing.assert_allclose(call["bodies"], ref_call["bodies"], rtol=0.0, atol=1e-14)
    ref = call["shape"].reference
    np.testing.assert_allclose([*ref.leading_edge, *ref.trailing_edge, ref.chord_ref], [0.0, 0.0, 1.0, 0.0, 1.0],
                               atol=1e-14)


#: Largest difference [-] of Cl, Cd and Cm between a section at chord 2 (or also shifted) and the
#: unit-chord section. The unit-chord map changes the points by round-off only (the scale 2 is exact,
#: the shift is not), and the viscous solve converges to 1e-6.
SCALED_SECTION_TOLERANCE = 1e-6


@pytest.mark.slow
def test_section_at_chord_2_gives_the_unit_chord_polar_in_ground_and_with_a_flap():
    """Regression: NACA 4412 at chord 2 and h 0.3 gave Cl(0) 0.41733 (the polar of h/c 0.15).

    A 10 deg flap at hinge 0.75 had its hinge at 37.5 % of the chord (Cl(2 deg) 1.6095).
    """
    source = Ventorum2DPolarSource(cache=False)
    unit = airfoil("naca 4412", n_points=161).coords
    # The flap can need deflection continuation at 0 deg with the clean forward panels.
    for kw, alphas in (({"height": 0.3}, [0.0, 4.0]), ({"flap": (0.75, 0.5, 10.0)}, [0.0])):
        ref = source.polar(unit, 1e6, alphas, **kw)
        assert np.asarray(ref.alpha).size == len(alphas)
        for given in (_scaled_4412(2.0), _scaled_4412(2.0, LE_OFFSET)):
            pol = source.polar(given, 1e6, alphas, **kw)
            np.testing.assert_allclose(pol.alpha, ref.alpha, rtol=0.0, atol=1e-12)
            for name in ("Cl_data", "Cd_data", "Cm_data", "Cl_circulation_data"):
                np.testing.assert_allclose(getattr(pol, name), getattr(ref, name), rtol=0.0,
                                           atol=SCALED_SECTION_TOLERANCE)


def test_coordinate_section_paneling_rule_is_the_documented_one(fake_solver):
    """The documented paneling rule of coordinate input (the n_panels parameter of the source).

    A coordinate section with exactly n_panels + 1 points keeps its own nodes; one
    with another point count is repaneled to n_panels panels.
    """
    source = Ventorum2DPolarSource(cache=False, n_panels=160)
    given = airfoil("naca 4412", n_points=161)
    source.polar(given.coords, 1e6, [2.0])
    kept = fake_solver[-1]["bodies"]
    np.testing.assert_array_equal(kept, airfoil(given.coords).to_unit_chord().coords)
    other = airfoil("naca 4412", n_points=163)
    source.polar(other.coords, 1e6, [2.0])
    solved = fake_solver[-1]["bodies"]
    assert solved.shape == (161, 2)
    expected = airfoil(other.coords).to_unit_chord().repanel(n_panels=160).coords
    np.testing.assert_allclose(solved, expected, rtol=0.0, atol=1e-12)
    assert not np.allclose(solved, kept, rtol=0.0, atol=1e-6)
    assert "n_panels + 1" in Ventorum2DPolarSource.__doc__
