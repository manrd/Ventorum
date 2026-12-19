"""Check the work and the results of live Ventorum-2D strip polars."""

from __future__ import annotations

import sys
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from types import SimpleNamespace

import numpy as np
import pytest

from test_alpha_correction import make_rectangular_wing
from ventorum import FlightCondition, SolverSettings, gpu
from ventorum.aero import polar_source_v2d as v2d
from ventorum.airfoil import airfoil
from ventorum.core.datatypes import ControlSurface
from ventorum.panel2d import viscous_batch
from ventorum.viscous import alpha_correction as ac


def _row(angle, re):
    """Return one test row at angle [deg] and chord Reynolds number [-]."""
    lift = 6.0 * np.radians(angle) + re * 1e-8
    return SimpleNamespace(alpha=angle, Cl=lift, Cl_circulation=lift + 0.01,
                           Cd=0.01 + lift**2 * 0.02, Cm=-0.03, converged=True, reason="",
                           transition_H_drop=(0.1, 0.2), transition_ue_change=(0., 0.))


def _sweep(rows):
    """Collect the fields of the test rows like the sequential solver."""
    return SimpleNamespace(**{k: np.array([getattr(r, k) for r in rows]) for k in vars(rows[0])})


def test_one_section_per_sweep_keeps_distant_gap_and_warnings(monkeypatch):
    """A drop away from the Newton reads still changes the source and trust notes."""
    shape = airfoil("2412", n_points=121)
    wing = make_rectangular_wing(shape=shape)
    source = v2d.Ventorum2DPolarSource(cache=False)
    calls = []
    maps = []
    original = ac._source_section

    def record(spec, **kwargs):
        maps.append(spec)
        return original(spec, **kwargs)

    def solve(shape, angles, re, **kwargs):
        calls.append(angles)
        result = _sweep([_row(a, re) for a in angles])
        result.converged[angles == -12.0] = False
        warnings.warn("solve_viscous: alpha = -12 deg did not converge: test", UserWarning, stacklevel=2)
        return result

    monkeypatch.setattr(ac, "_source_section", record)
    monkeypatch.setattr(v2d, "solve_viscous", solve)
    cases = [FlightCondition(V_inf=30., alpha=np.radians(a)) for a in (6., 3., -1.)]
    with pytest.warns(UserWarning, match="alpha = -12 deg") as caught:
        results = ac.solve_viscous(wing, cases, SolverSettings(n_panels=8, n_chord=4), source, model="vlm")
    assert sum(issubclass(w.category, UserWarning) for w in caught) == 1
    assert len(calls) == 1 and source.last_dropped == 1
    np.testing.assert_array_equal(calls[0], ac.SOURCE_ALPHAS_DEG)
    for result in results:
        assert result.converged and not result.details["polar_gap_strips"].any()
        assert any("1 polars with gaps" in w for w in result.totals.trust.warnings)
    assert len(maps) <= len(cases)


def _jobs(source):
    return {0: (source, "0012", 1e6, None, None),
            1: (source, "2412", 2e6, None, 1.5)}


@pytest.fixture
def isolated_batch(monkeypatch):
    """Exercise the batch in a single calling context even on older Python builds.

    Only use this fixture when no other caller can issue warnings.
    The overlap tests use the interpreter's own warning mode.
    """
    monkeypatch.setattr(v2d, "_CONTEXT_AWARE_WARNINGS", True)


def test_live_batch_matches_direct_coupling_and_reuses_both_sections(monkeypatch, isolated_batch):
    """Two sections and three conditions need one batch. Keep the direct solver bits."""
    class Direct(v2d.Ventorum2DPolarSource):
        def polar(self, *args, **kwargs):
            direct.append(kwargs["section"])
            return super().polar(*args, **kwargs)

    direct = []
    batches = []

    def solve(shape, angles, re, **kwargs):
        return _sweep([_row(a, re) for a in angles])

    def batch(cases, **kwargs):
        batches.append(len(cases))
        return viscous_batch.ViscousBatchResult([_row(c.alpha, c.Re) for c in cases])

    monkeypatch.setattr(v2d, "solve_viscous", solve)
    monkeypatch.setattr(viscous_batch, "solve_viscous_batch", batch)
    wing = make_rectangular_wing(shape="0012")
    wing.sections[-1].shape = "2412"
    cases = [FlightCondition(V_inf=30., alpha=np.radians(a)) for a in (3., -1., 5.)]
    settings = SolverSettings(n_panels=8, n_chord=3)

    def run(source):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            results = ac.solve_viscous(wing, cases, settings, source, model="vlm")
        return results, [str(w.message) for w in caught]

    ref, notes = run(Direct(cache=False))
    got, warnings_seen = run(v2d.Ventorum2DPolarSource(cache=False))
    assert len(direct) == 2 and batches == [2 * len(ac.SOURCE_ALPHAS_DEG)]
    assert warnings_seen == notes
    for a, b in zip(got, ref):
        assert a.converged and b.converged
        assert a.totals.trust == b.totals.trust
        assert a.details["notes"] == b.details["notes"]
        assert a.residual_history == b.residual_history
        for key in ("CL", "CDp", "CDi", "CD_total", "Cm", "Cl", "Cn"):
            assert getattr(a.totals, key) == getattr(b.totals, key)
        for key in ("gamma", "delta", "alpha_eff", "post_stall_strips", "polar_gap_strips"):
            np.testing.assert_array_equal(a.details[key], b.details[key])


def test_batch_keeps_flap_retry_local(monkeypatch, isolated_batch):
    from ventorum.panel2d import viscous

    source = v2d.Ventorum2DPolarSource(cache=False)
    angles = np.array([0., 1., 2.])
    monkeypatch.setattr(ac, "SOURCE_ALPHAS_DEG", angles)
    jobs = _jobs(source)
    jobs[0] = (source, "0012", 1e6, (0.75, 0.5, 5.), 0.8)
    retry = []

    def batch(cases, **kwargs):
        rows = [_row(c.alpha, c.Re) for c in cases]
        for row in rows[:3]:
            row.converged = False
            row.reason = "no convergence"
        return viscous_batch.ViscousBatchResult(rows)

    def continuation(clean, requested, re, **kwargs):
        np.testing.assert_array_equal(requested, angles)
        assert clean.reference is None and kwargs["height"] == 0.8
        assert kwargs["x_hinge"] == 0.75 and kwargs["deflection_deg"] == 5.
        retry.append(re)
        return _sweep([_row(a, re) for a in requested])

    monkeypatch.setattr(viscous_batch, "solve_viscous_batch", batch)
    monkeypatch.setattr(viscous, "solve_viscous_flapped", continuation)
    resolver = ac._StripPolars(source, None)
    resolver._run_jobs(jobs)
    assert retry == [1e6]
    assert resolver._memo[0].name.endswith("deflection continuation")
    assert not resolver._memo[1].name.endswith("deflection continuation")
    assert not source.last_flap_continuation and source.last_notes == ()


@pytest.mark.parametrize("fail", [False, True])
def test_batch_keeps_input_warning_even_on_error(monkeypatch, isolated_batch, fail):
    source = v2d.Ventorum2DPolarSource(cache=False)

    def batch(cases, **kwargs):
        warnings.warn("Check the input coordinates.", UserWarning, stacklevel=2)
        if fail:
            raise ValueError("invalid section")
        return viscous_batch.ViscousBatchResult([_row(c.alpha, c.Re) for c in cases])

    monkeypatch.setattr(viscous_batch, "solve_viscous_batch", batch)
    resolver = ac._StripPolars(source, None)
    with pytest.warns(UserWarning, match="Check the input coordinates"):
        if fail:
            with pytest.raises(ValueError, match="invalid section"):
                resolver._run_jobs(_jobs(source))
        else:
            resolver._run_jobs(_jobs(source))


def test_batch_leaves_observer_warnings_at_their_original_sites(monkeypatch, isolated_batch):
    """The default filter must see both lines before the batch returns."""
    class ObserverWarning(UserWarning):
        pass

    source = v2d.Ventorum2DPolarSource(cache=False)
    monkeypatch.setattr(ac, "SOURCE_ALPHAS_DEG", np.arange(-1., 2.))
    sites = []

    def batch(cases, **kwargs):
        first = sys._getframe().f_lineno + 1
        warnings.warn("observer", ObserverWarning, stacklevel=1)
        warnings.warn("observer", ObserverWarning, stacklevel=1)
        sites.extend([first, first + 1])
        assert len(caught) == 2
        return viscous_batch.ViscousBatchResult([_row(c.alpha, c.Re) for c in cases])

    monkeypatch.setattr(viscous_batch, "solve_viscous_batch", batch)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        ac._StripPolars(source, None)._run_jobs(_jobs(source))
        sites.append(sys._getframe().f_lineno + 1)
        warnings.warn("observer", ObserverWarning, stacklevel=1)
    assert len(sites) == 3
    assert [(w.filename, w.lineno, w.category, str(w.message)) for w in caught] == [
        (__file__, line, ObserverWarning, "observer") for line in sites
    ]


def test_batch_only_records_its_own_diagnostics(monkeypatch, isolated_batch):
    """Keep the original category and filters even when a message resembles a solver note."""
    source = v2d.Ventorum2DPolarSource(cache=False)
    text = "solve_viscous_batch: alpha = 0 deg did not converge: test"

    def observer():
        warnings.warn(text, UserWarning, stacklevel=1)

    def batch(cases, **kwargs):
        observer()
        warnings.warn(text, RuntimeWarning, stacklevel=1)
        warnings.warn("solve_viscous_batch: observer", UserWarning, stacklevel=1)
        warnings.warn("solve_viscous_batch: alpha = 0 deg did not converge: budget", UserWarning, stacklevel=2)
        raise ValueError("invalid section")

    monkeypatch.setattr(viscous_batch, "solve_viscous_batch", batch)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="invalid section"):
            ac._StripPolars(source, None)._run_jobs(_jobs(source))
    assert [(w.category, str(w.message)) for w in caught] == [
        (UserWarning, text), (RuntimeWarning, text), (UserWarning, "solve_viscous_batch: observer"),
        (UserWarning, "solve_viscous: alpha = 0 deg did not converge: budget"),
    ]
    assert caught[0].filename == caught[1].filename == __file__
    assert caught[2].filename == __file__
    assert caught[3].filename == v2d.__file__


def test_hidden_local_filters_keep_direct_sources(monkeypatch, isolated_batch):
    """Never install a recorder in a filter list shared with the caller."""
    shared = warnings.filters.copy()
    monkeypatch.setattr(v2d, "_warning_filters", lambda: shared)
    monkeypatch.setattr(ac, "run_source_jobs", lambda run, jobs, shapes: list(map(run, jobs)))
    monkeypatch.setattr(ac, "SOURCE_ALPHAS_DEG", np.arange(-1., 2.))
    source = v2d.Ventorum2DPolarSource(cache=False)
    calls = []

    def solve(shape, angles, re, **kwargs):
        calls.append(re)
        return _sweep([_row(a, re) for a in angles])

    monkeypatch.setattr(v2d, "solve_viscous", solve)
    ac._StripPolars(source, None)._run_jobs(_jobs(source))
    assert calls == [1e6, 2e6]
    assert shared == warnings.filters


@pytest.mark.slow
@pytest.mark.parametrize("action", ["always", "ignore", "error"])
def test_resolver_respects_source_warning_filter(monkeypatch, isolated_batch, action):
    """Apply the caller's module filter to the real summaries of both providers."""
    monkeypatch.setattr(gpu, "_device", "cpu")
    monkeypatch.setattr(ac, "SOURCE_ALPHAS_DEG", np.array([-5., -2., 0., 2., 5.]))
    monkeypatch.setattr(ac, "run_source_jobs", lambda run, jobs, shapes: list(map(run, jobs)))
    sources = [v2d.Ventorum2DPolarSource(cache=False, n_panels=120, ncrit=n) for n in (9., 7.)]
    jobs = {i: (src, "0012", 1e6, None, None) for i, src in enumerate(sources)}
    batches = []
    batch = viscous_batch.solve_viscous_batch

    def record(cases, **kwargs):
        batches.append(len(cases))
        return batch(cases, **kwargs)

    def resolve():
        resolver = ac._StripPolars(sources[0], None, coupled=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            warnings.filterwarnings(action, category=v2d.TransitionResolutionWarning,
                                    module=r"^ventorum\.aero\.polar_source_v2d$")
            error = None
            if action == "error":
                with pytest.raises(v2d.TransitionResolutionWarning) as exc:
                    resolver._run_jobs(jobs)
                error = exc.type, str(exc.value)
            else:
                resolver._run_jobs(jobs)
        return error, [(w.filename, w.category, str(w.message)) for w in caught]

    with monkeypatch.context() as direct:
        direct.setattr(v2d, "_strip_batch", lambda *args, **kwargs: None)
        expected = resolve()
    if action == "always":
        assert len(expected[1]) == 2
        assert all(filename == v2d.__file__ and category is v2d.TransitionResolutionWarning
                   for filename, category, _ in expected[1])
    else:
        assert expected[1] == []
    monkeypatch.setattr(viscous_batch, "solve_viscous_batch", record)
    assert resolve() == expected
    assert batches == [2 * len(ac.SOURCE_ALPHAS_DEG)]


def test_reordered_rows_keep_the_nearest_unused_angle(monkeypatch):
    def solve(shape, angles, re, **kwargs):
        return _sweep([_row(a, re) for a in [2., 1.0000004, 1.]])

    monkeypatch.setattr(v2d, "solve_viscous", solve)
    source = v2d.Ventorum2DPolarSource(cache=False)
    polar = source.polar("2412", 2e6, [1., 1.0000003, 2., 4.])
    np.testing.assert_array_equal(polar.alpha, np.radians([1., 1.0000004, 2.]))
    assert source.last_dropped == 1


def test_gap_mask_keeps_both_neighbours_of_a_knot():
    """An angle within 1e-6 deg of either end of an interval does not mark a gap."""
    np.testing.assert_array_equal(v2d.gap_mask([0., 1e-7, 2.], [0., 2.]), [False])
    requested = [0., 1. - 1e-7, 1., 1. + 1e-7, 2., 2.5, 3.]
    np.testing.assert_array_equal(v2d.gap_mask(requested, [0., 1., 2., 3.]), [False, False, True])


@pytest.mark.parametrize("panels, re, cached", [(119, 1e6, False), (120, 1e5, False), (120, 1e6, True)])
def test_mixed_jobs_keep_the_direct_source_path(monkeypatch, isolated_batch, tmp_path, panels, re, cached):
    """One sparse, low-Re or cached request keeps the complete list on the source path."""
    angles = np.arange(-1., 2.)
    monkeypatch.setattr(ac, "SOURCE_ALPHAS_DEG", angles)
    monkeypatch.setattr(ac, "run_source_jobs", lambda run, jobs, shapes: list(map(run, jobs)))
    source = v2d.Ventorum2DPolarSource(cache=False, n_panels=120)
    cache = v2d.PolarCache(tmp_path) if cached else False
    other = v2d.Ventorum2DPolarSource(cache=cache, n_panels=panels)
    jobs = {0: (source, "0012", 2e6, None, None), 1: (other, "2412", re, None, None)}
    calls = []

    def solve(shape, angles, re, **kwargs):
        calls.append((len(shape.coords) - 1, re))
        rows = [_row(a, re) for a in angles]
        rows[1].converged = False
        return _sweep(rows)

    def unexpected(*args, **kwargs):
        pytest.fail("An ineligible section reached the batch.")

    monkeypatch.setattr(v2d, "solve_viscous", solve)
    monkeypatch.setattr(viscous_batch, "solve_viscous_batch", unexpected)
    if cached:
        other.polar("2412", re, angles)
        calls.clear()
    resolver = ac._StripPolars(source, None)
    resolver._run_jobs(jobs)
    assert calls == [(120, 2e6)] + ([] if cached else [(panels, re)])
    assert resolver._source_dropped == {0: 1, 1: 1}
    for i, provider in enumerate((source, other)):
        polar = resolver._memo[i]
        assert polar.provider is provider and provider.last_dropped == 1
        np.testing.assert_array_equal(polar.gap_mask, [True])
        np.testing.assert_array_equal(polar.alpha, np.radians([-1., 1.]))


def test_first_eligible_reynolds_number_uses_batch(monkeypatch, isolated_batch):
    """The low-Re exclusion ends just above 1e5 at 120 panels."""
    source = v2d.Ventorum2DPolarSource(cache=False, n_panels=120)
    re = np.nextafter(1e5, np.inf)
    jobs = [(source, section, re, None, None) for section in ("0012", "2412")]
    batches = []

    def batch(cases, **kwargs):
        batches.append([c.Re for c in cases])
        return viscous_batch.ViscousBatchResult([_row(c.alpha, c.Re) for c in cases])

    monkeypatch.setattr(viscous_batch, "solve_viscous_batch", batch)
    assert len(v2d._strip_batch(jobs, np.array([0., 1.]))) == 2
    assert batches == [[re] * 4]


def test_batch_maps_rows_and_replays_warnings(monkeypatch, isolated_batch):
    """Keep source settings, row order, gap counts and the sequential warning text."""
    source = v2d.Ventorum2DPolarSource(cache=False, ncrit=7., xtr=(0.8, 0.9))
    angles = np.array([-1., 0., 1., 2.])
    monkeypatch.setattr(ac, "SOURCE_ALPHAS_DEG", angles)
    monkeypatch.setattr(gpu, "_device", "cpu")
    batches = []

    def batch(cases, *, device, dtype):
        batches.append((device, dtype, cases))
        rows = [_row(c.alpha, c.Re) for c in cases]
        rows[1].converged = False
        rows[-2].reason = "transition rule: bad row"
        warnings.warn("solve_viscous_batch: alpha = 0 deg did not converge: test", UserWarning, stacklevel=2)
        warnings.warn("solve_viscous_batch: alpha = 1 deg: transition rule: bad row.", UserWarning, stacklevel=2)
        return viscous_batch.ViscousBatchResult(rows)

    def unexpected(*args, **kwargs):
        pytest.fail("The distinct sections must use one batch.")

    monkeypatch.setattr(viscous_batch, "solve_viscous_batch", batch)
    monkeypatch.setattr(v2d, "solve_viscous", unexpected)
    resolver = ac._StripPolars(source, None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        resolver._run_jobs(_jobs(source))
    assert [str(w.message) for w in caught] == [
        "solve_viscous: alpha = 0 deg did not converge: test",
        "solve_viscous: alpha = 1 deg: transition rule: bad row.",
    ]
    assert len(batches) == 1
    device, dtype, cases = batches[0]
    assert device == "cpu" and dtype == "float64"
    assert [c.alpha for c in cases] == list(angles) * 2
    assert [c.height for c in cases] == [None] * 4 + [1.5] * 4
    assert all(c.ncrit == 7. and c.xtr == (0.8, 0.9) for c in cases)
    assert resolver._source_dropped == {0: 1, 1: 1}
    for key, kept in enumerate(([-1., 1., 2.], [-1., 0., 2.])):
        polar = resolver._memo[key]
        assert polar.provider is source and polar.has_gaps
        assert polar.inputs["Re"] == (key + 1) * 1e6
        np.testing.assert_array_equal(polar.requested_deg, angles)
        np.testing.assert_array_equal(polar.alpha, np.radians(kept))
        for attr in ("Cl", "Cd", "Cm", "Cl_circulation"):
            expected = [getattr(_row(a, polar.Re), attr) for a in kept]
            np.testing.assert_array_equal(getattr(polar, attr + "_data"), expected)


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_failure_warning_precedes_summary_and_keeps_direct_reason(monkeypatch, isolated_batch, device):
    """Only the failed GPU sequence needs the direct continuation and its reason."""
    from ventorum.panel2d.viscous import TransitionResolutionWarning

    monkeypatch.setattr(gpu, "_device", device)
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(ac, "SOURCE_ALPHAS_DEG", np.array([-1., 0., 1.]))
    source = v2d.Ventorum2DPolarSource(cache=False)
    direct = []

    def batch(cases, **kwargs):
        rows = [_row(c.alpha, c.Re) for c in cases]
        rows[0].transition_H_drop = (1.2, 0.)
        rows[1].converged = False
        rows[1].reason = "changed retry" if device == "gpu" else "budget"
        warnings.warn("solve_viscous_batch: transition resolution: first", TransitionResolutionWarning, stacklevel=2)
        warnings.warn(f"solve_viscous_batch: alpha = 0 deg did not converge: {rows[1].reason}",
                      UserWarning, stacklevel=2)
        rows[-1].transition_ue_change = (0., 0.1)
        warnings.warn("solve_viscous_batch: transition resolution: second", TransitionResolutionWarning, stacklevel=2)
        return viscous_batch.ViscousBatchResult(rows)

    def solve(shape, angles, re, **kwargs):
        direct.append(re)
        rows = [_row(a, re) for a in angles]
        rows[1].converged = False
        warnings.warn("solve_viscous: alpha = 0 deg did not converge: budget", UserWarning, stacklevel=2)
        warnings.warn("solve_viscous: transition resolution: first", TransitionResolutionWarning, stacklevel=2)
        return _sweep(rows)

    monkeypatch.setattr(viscous_batch, "solve_viscous_batch", batch)
    monkeypatch.setattr(v2d, "solve_viscous", solve)
    resolver = ac._StripPolars(source, None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        resolver._run_jobs(_jobs(source))
    assert direct == ([1e6] if device == "gpu" else [])
    assert resolver._source_dropped == {0: 1, 1: 0}
    assert [(w.category, str(w.message)) for w in caught] == [
        (UserWarning, "solve_viscous: alpha = 0 deg did not converge: budget"),
        (TransitionResolutionWarning, "solve_viscous: transition resolution: first"),
        (TransitionResolutionWarning, "solve_viscous: transition resolution: second"),
    ]


def _batch_parity(monkeypatch, device):
    """Compare both lift definitions, drag, moment and diagnostics with the direct sweeps."""
    angles = np.array([-0.5, 0., 0.5, 1.])
    monkeypatch.setattr(ac, "SOURCE_ALPHAS_DEG", angles)
    monkeypatch.setattr(gpu, "_device", device)
    source = v2d.Ventorum2DPolarSource(cache=False, n_panels=120)
    jobs = _jobs(source)
    original = viscous_batch.solve_viscous_batch
    batches = []

    def record(cases, **kwargs):
        batches.append((len(cases), kwargs["device"]))
        return original(cases, **kwargs)

    monkeypatch.setattr(viscous_batch, "solve_viscous_batch", record)
    resolver = ac._StripPolars(source, None)
    with warnings.catch_warnings(record=True) as expected:
        warnings.simplefilter("always")
        refs = [source.polar(section, re, angles, height=h) for _, section, re, _, h in jobs.values()]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        resolver._run_jobs(jobs)
    assert batches == [(2 * len(angles), "cuda" if device == "gpu" else "cpu")]
    assert [(w.category, str(w.message)) for w in caught] == [(w.category, str(w.message)) for w in expected]
    for key, ref in enumerate(refs):
        got = resolver._memo[key]
        assert got.name == ref.name
        np.testing.assert_array_equal(got.gap_mask, ref.gap_mask)
        np.testing.assert_array_equal(got.alpha, ref.alpha)
        for attr in ("Cl_data", "Cd_data", "Cm_data", "Cl_circulation_data"):
            a, b = getattr(got, attr), getattr(ref, attr)
            if device == "cpu":
                np.testing.assert_array_equal(a, b)
            else:
                np.testing.assert_allclose(a, b, rtol=0, atol=max(1e-14, 1e-12 * np.max(np.abs(b))))


@pytest.mark.slow
def test_cpu_sections_match_sequential(monkeypatch, isolated_batch):
    _batch_parity(monkeypatch, "cpu")


@pytest.mark.gpu
@pytest.mark.slow
def test_gpu_sections_match_sequential(monkeypatch, isolated_batch):
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    _batch_parity(monkeypatch, "gpu")


def _coupled(wing, settings, sources, model, *, height=1.1, **options):
    """Record all warnings of a sweep at 1 and 2 deg and 30 m/s."""
    cases = [FlightCondition(V_inf=30., alpha=np.radians(a), h=height if model == "panel3d" else None)
             for a in (1., 2.)]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        results = ac.solve_viscous(wing, cases, settings, sources, model=model, **options)
    return results, [(w.category, str(w.message)) for w in caught]


def _check_sweep(actual, expected):
    """Compare both starts, the complete residual histories and the final diagnostics."""
    for result, ref in zip(actual, expected, strict=True):
        assert result.converged == ref.converged
        assert result.iterations == ref.iterations
        assert result.residual_history == ref.residual_history
        assert result.totals.trust == ref.totals.trust
        for key in ("CL", "CDp", "CDi", "CD_total", "Cm", "Cl", "Cn"):
            assert getattr(result.totals, key) == getattr(ref.totals, key)
        for key in ("viscous_residual_history", "viscous_iterations", "notes", "strip_flags",
                    "polar_extended", "polar_coverage"):
            assert result.details[key] == ref.details[key]
        for key in ("delta", "alpha_eff", "post_stall_strips", "outside_table_strips", "polar_gap_strips"):
            np.testing.assert_array_equal(result.details[key], ref.details[key])


@pytest.mark.slow
def test_identical_providers_keep_both_full_grid_warning_sets(monkeypatch, isolated_batch):
    """A shared 81-angle solution must give each provider its own failures and summary."""
    monkeypatch.setattr(gpu, "_device", "cpu")
    wing = make_rectangular_wing(shape="0012")
    settings = SolverSettings(n_panels=6, n_chord=4, spacing="uniform", panel_backend="numpy", panel_cache=False)
    sources = {key: v2d.Ventorum2DPolarSource(cache=False) for key in (0, "default")}
    assert len(ac.SOURCE_ALPHAS_DEG) == 81
    with monkeypatch.context() as direct:
        direct.setattr(v2d, "_strip_batch", lambda *args, **kwargs: None)
        direct.setattr(ac, "run_source_jobs", lambda run, jobs, shapes: list(map(run, jobs)))
        reference, expected = _coupled(wing, settings, sources, "vlm")
    assert len(expected) == 8 and expected[:4] == expected[4:]
    assert expected[3][0] is v2d.TransitionResolutionWarning
    for provider in sources.values():
        provider.last_dropped = 0
    actual, messages = _coupled(wing, settings, sources, "vlm")
    assert messages == expected
    assert all(provider.last_dropped == 3 for provider in sources.values())
    _check_sweep(actual, reference)


def test_shared_sequence_keeps_each_provider_and_the_next_section(monkeypatch, isolated_batch):
    """The third section has different transition inputs, a different gap and different warnings."""
    monkeypatch.setattr(gpu, "_device", "cpu")
    angles = np.arange(-2., 3.)
    monkeypatch.setattr(ac, "SOURCE_ALPHAS_DEG", angles)
    sources = [v2d.Ventorum2DPolarSource(cache=False, ncrit=n) for n in (9., 9., 7.)]
    jobs = {i: (src, "0012", 1e6, None, None) for i, src in enumerate(sources)}
    batches = []

    def batch(cases, **kwargs):
        batches.append([c.ncrit for c in cases])
        rows = [_row(c.alpha, c.Re) for c in cases]
        warnings.warn("Irregular leading-edge curvature.", UserWarning, stacklevel=2)
        for c, row in zip(cases, rows, strict=True):
            if c.ncrit == 9.:
                row.reason = "Irregular leading-edge curvature."
            elif c.alpha < 0:
                row.reason = f"transition rule: check {c.alpha:g}"
            if c.alpha == 0:
                row.transition_H_drop = (1.2, 0.)
                if c.ncrit == 7.:
                    for a in (-1, -2):
                        warnings.warn(f"solve_viscous_batch: alpha = {a} deg: transition rule: check {a}.",
                                      UserWarning, stacklevel=2)
                warnings.warn(f"solve_viscous_batch: transition resolution: {c.ncrit:g}",
                              v2d.TransitionResolutionWarning, stacklevel=2)
            if c.alpha == 1 and c.ncrit == 7.:
                row.converged = False
                row.reason = "budget"
                warnings.warn("solve_viscous_batch: alpha = 1 deg did not converge: budget",
                              UserWarning, stacklevel=2)
        return viscous_batch.ViscousBatchResult(rows)

    monkeypatch.setattr(viscous_batch, "solve_viscous_batch", batch)
    resolver = ac._StripPolars(sources[0], None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        resolver._run_jobs(jobs)
    assert batches == [[9.] * len(angles) + [7.] * len(angles)]
    assert [(w.category, str(w.message)) for w in caught] == [
        (UserWarning, "Irregular leading-edge curvature."),
        (v2d.TransitionResolutionWarning, "solve_viscous: transition resolution: 9"),
        (UserWarning, "Irregular leading-edge curvature."),
        (v2d.TransitionResolutionWarning, "solve_viscous: transition resolution: 9"),
        (UserWarning, "solve_viscous: alpha = 1 deg did not converge: budget"),
        (UserWarning, "solve_viscous: alpha = -2 deg: transition rule: check -2."),
        (UserWarning, "solve_viscous: alpha = -1 deg: transition rule: check -1."),
        (v2d.TransitionResolutionWarning, "solve_viscous: transition resolution: 7"),
    ]
    assert resolver._source_dropped == {0: 0, 1: 0, 2: 3}
    for i, src in enumerate(sources):
        polar = resolver._memo[i]
        assert polar.provider is src and polar.inputs["ncrit"] == src._ncrit
        assert src.last_dropped == resolver._source_dropped[i]
    assert not np.shares_memory(resolver._memo[0].Cl_data, resolver._memo[1].Cl_data)


def test_shared_cuda_retry_replays_the_direct_reason_once_per_request(monkeypatch, isolated_batch):
    """A failed device sequence needs one direct solution even with two providers."""
    monkeypatch.setattr(gpu, "_device", "gpu")
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(ac, "SOURCE_ALPHAS_DEG", np.arange(-1., 2.))
    sources = [v2d.Ventorum2DPolarSource(cache=False) for _ in range(2)]
    jobs = {i: (src, "0012", 1e6, None, None) for i, src in enumerate(sources)}
    calls = []

    def batch(cases, **kwargs):
        calls.append((kwargs["device"], len(cases)))
        rows = [_row(c.alpha, c.Re) for c in cases]
        rows[1].converged = False
        rows[1].reason = "device retry"
        warnings.warn("solve_viscous_batch: alpha = 0 deg did not converge: device retry",
                      UserWarning, stacklevel=2)
        return viscous_batch.ViscousBatchResult(rows)

    def solve(shape, angles, re, **kwargs):
        calls.append(("direct", len(angles)))
        rows = [_row(a, re) for a in angles]
        rows[1].converged = False
        rows[1].reason = "budget"
        warnings.warn("solve_viscous: alpha = 0 deg did not converge: budget", UserWarning, stacklevel=2)
        return _sweep(rows)

    monkeypatch.setattr(viscous_batch, "solve_viscous_batch", batch)
    monkeypatch.setattr(v2d, "solve_viscous", solve)
    resolver = ac._StripPolars(sources[0], None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        resolver._run_jobs(jobs)
    assert calls == [("cuda", 3), ("direct", 3)]
    assert [(w.category, str(w.message)) for w in caught] == [
        (UserWarning, "solve_viscous: alpha = 0 deg did not converge: budget"),
    ] * 2
    assert resolver._source_dropped == {0: 1, 1: 1}


def test_nested_source_uses_the_context_outside_the_recorder(monkeypatch, isolated_batch):
    """A nested direct job must run outside the context that records the outer batch."""
    marker = ContextVar("recorder", default=False)
    source = v2d.Ventorum2DPolarSource(cache=False)
    monkeypatch.setattr(ac, "SOURCE_ALPHAS_DEG", np.arange(-1., 2.))
    direct = []

    def solve(shape, angles, re, **kwargs):
        direct.append(marker.get())
        return _sweep([_row(a, re) for a in angles])

    def batch(cases, **kwargs):
        token = marker.set(True)
        try:
            ac._StripPolars(source, None)._run_jobs({0: _jobs(source)[0]})
            assert marker.get()
        finally:
            marker.reset(token)
        return viscous_batch.ViscousBatchResult([_row(c.alpha, c.Re) for c in cases])

    monkeypatch.setattr(v2d, "solve_viscous", solve)
    monkeypatch.setattr(viscous_batch, "solve_viscous_batch", batch)
    ac._StripPolars(source, None)._run_jobs(_jobs(source))
    assert direct == [False]


@pytest.mark.slow
@pytest.mark.parametrize("nested", [False, True], ids=["overlap", "nested"])
def test_provider_warnings_stay_with_the_call(monkeypatch, nested):
    """Interleave two real sweeps. Each provider must receive its own direct summary."""
    angles = np.array([-5., -2., 0., 2., 5.])
    monkeypatch.setattr(ac, "SOURCE_ALPHAS_DEG", angles)
    monkeypatch.setattr(gpu, "_device", "cpu")
    monkeypatch.setattr(ac, "run_source_jobs", lambda run, jobs, shapes: list(map(run, jobs)))
    providers = [[v2d.Ventorum2DPolarSource(cache=False, n_panels=120, ncrit=n) for _ in range(2)]
                 for n in (9., 7.)]
    expected = {}
    for pair in providers:
        with warnings.catch_warnings(record=True) as notes:
            warnings.simplefilter("always")
            pair[0].polar("0012", 1e6, angles)
        assert len(notes) == 1 and notes[0].category is v2d.TransitionResolutionWarning
        for src in pair:
            expected[src] = [(notes[0].category, str(notes[0].message))]
    assert expected[providers[0][0]] != expected[providers[1][0]]

    pending = []
    received = {}
    markers = []
    finish = v2d.Ventorum2DPolarSource._finish
    solve = v2d.solve_viscous
    batch = viscous_batch.solve_viscous_batch
    entered = [threading.Event(), threading.Event()]
    done = threading.Event()

    def display(message, category, *args, **kwargs):
        if category is UserWarning:
            markers.append(str(message))
        else:
            pending.append((category, str(message)))

    def record(src, sweep, result):
        # Only one solver emits at a time. Its warnings precede its own polar.
        received[src] = pending.copy()
        pending.clear()
        return finish(src, sweep, result)

    def run(i):
        jobs = {k: (src, "0012", 1e6, None, None) for k, src in enumerate(providers[i])}
        resolver = ac._StripPolars(providers[i][0], None)
        resolver._run_jobs(jobs)
        for key, src in enumerate(providers[i]):
            assert resolver._memo[key].provider is src

    def enter(ncrit):
        i = 0 if ncrit == 9. else 1
        if entered[i].is_set():
            return
        entered[i].set()
        if i == 0:
            if nested:
                run(1)
            else:
                assert entered[1].wait(240)
            warnings.warn("during solve", UserWarning, stacklevel=2)
        elif not nested:
            assert done.wait(240)

    def direct(*args, **kwargs):
        enter(kwargs["ncrit"])
        return solve(*args, **kwargs)

    def grouped(cases, **kwargs):
        enter(cases[0].ncrit)
        return batch(cases, **kwargs)

    def second():
        assert entered[0].wait(240)
        run(1)

    monkeypatch.setattr(v2d.Ventorum2DPolarSource, "_finish", record)
    monkeypatch.setattr(v2d, "solve_viscous", direct)
    monkeypatch.setattr(viscous_batch, "solve_viscous_batch", grouped)
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = display
        if nested:
            run(0)
        else:
            # A enters, B enters, A exits, B exits.
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(second)
                try:
                    run(0)
                finally:
                    done.set()
                future.result()
        warnings.warn("after solve", UserWarning, stacklevel=2)
        assert warnings.showwarning is display
    assert markers == ["during solve", "after solve"]
    assert received == expected
    assert pending == []


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("options", [{}, {"tol": 3.979626628236588e-10, "max_iter": 2}])
def test_panel_sweep_keeps_serial_stopping_decisions(monkeypatch, isolated_batch, caplog, options):
    """Compare the CUDA panel solve with direct sections at the usual and boundary tolerances."""
    devices = _panel_sweep(monkeypatch, caplog, options, flap=True)
    assert devices == ["cpu", "cpu"]
    assert "V1 stopping decisions" in caplog.text


@pytest.mark.gpu
@pytest.mark.slow
def test_clean_panel_sweep_keeps_serial_stopping_decisions(monkeypatch, isolated_batch, caplog):
    """Probe the free-air residual between the two float64 results at the iteration limit."""
    options = {"tol": 1.300320962016599e-12, "max_iter": 2}
    devices = _panel_sweep(monkeypatch, caplog, options, flap=False)
    assert devices == ["cpu"]
    assert "V1 stopping decisions" in caplog.text


@pytest.mark.gpu
@pytest.mark.slow
def test_clean_panel_sweep_with_native_warning_mode(monkeypatch, caplog):
    """Exercise the actual interpreter dispatch at the same boundary."""
    monkeypatch.setattr(ac, "run_source_jobs", lambda run, jobs, shapes: list(map(run, jobs)))
    devices = _panel_sweep(monkeypatch, caplog, {"tol": 1.300320962016599e-12, "max_iter": 2}, flap=False)
    assert "V1 stopping decisions" in caplog.text
    if v2d._CONTEXT_AWARE_WARNINGS:
        assert devices == ["cpu"]
    else:
        assert devices == []
        assert "warning" in caplog.text


@pytest.mark.gpu
@pytest.mark.slow
def test_moment_only_keeps_direct_sections_and_couples(monkeypatch, isolated_batch, caplog):
    """Keep the CPU section bits when the pressure loads come from CUDA."""
    devices = _panel_sweep(monkeypatch, caplog, {"decambering": "moment_only"}, flap=False)
    assert devices == ["cpu"]
    assert "section moments" in caplog.text


def _check_moment_only(actual, expected):
    """Compare pressure loads, local couples and integrated moments at each condition."""
    for result, ref in zip(actual, expected, strict=True):
        assert result.converged == ref.converged
        assert result.iterations == ref.iterations
        assert result.totals.trust == ref.totals.trust
        for key in ("CL", "CY", "CDi", "CDi_nearfield", "CDp", "CD_total", "Cm", "Cl", "Cn"):
            assert getattr(result.totals, key) == getattr(ref.totals, key)
        for key in ("notes", "strip_flags", "polar_extended", "polar_coverage"):
            assert result.details[key] == ref.details[key]
        for key in ("cp", "mu", "sigma", "mu_w", "velocity"):
            np.testing.assert_array_equal(getattr(result.details["panel_result"], key),
                                          getattr(ref.details["panel_result"], key))
        assert np.any(ref.details["moment_applied"]) and np.any(ref.details["delta_cm"])
        for key in ("moment_applied", "alpha_eff", "post_stall_strips", "outside_table_strips",
                    "polar_gap_strips", "cm_section_pressure", "cm_section_inviscid", "delta_cm"):
            np.testing.assert_array_equal(result.details[key], ref.details[key])
        for surface, base in zip(result.spanwise, ref.spanwise, strict=True):
            for key in ("Cl", "local_lift", "gamma", "Cd_i", "Cm_section"):
                np.testing.assert_array_equal(getattr(surface, key), getattr(base, key))


def _panel_sweep(monkeypatch, caplog, options, *, flap):
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    monkeypatch.setattr(gpu, "_device", "gpu")
    monkeypatch.setattr(gpu, "_precision", "float64")
    monkeypatch.setattr(ac, "SOURCE_ALPHAS_DEG", np.array([-5., -2., 0., 2., 5.]))
    wing = make_rectangular_wing(shape=airfoil("0012", n_points=121, closed_te=False))
    wing.sections[-1].shape = "2412"
    if flap:
        wing.controls = [ControlSurface("flap", 0., 1., 0.75, np.radians(3.))]
    options = dict(options, height=1.1 if flap else None)
    settings = SolverSettings(n_panels=3, n_chord=10, spacing="uniform", panel_backend="gpu", panel_cache=False)
    source = v2d.Ventorum2DPolarSource(cache=False, n_panels=120)
    starts = []
    evaluate = ac._PanelCoupling.evaluate

    def record_start(coupling, *args, **kwargs):
        starts.append(None if coupling.previous is None else coupling.previous.copy())
        return evaluate(coupling, *args, **kwargs)

    monkeypatch.setattr(ac._PanelCoupling, "evaluate", record_start)
    with monkeypatch.context() as direct:
        direct.setattr(v2d, "_strip_batch", lambda *args, **kwargs: None)
        direct.setattr(ac, "run_source_jobs", lambda run, jobs, shapes: list(map(run, jobs)))
        reference, expected = _coupled(wing, settings, source, "panel3d", **options)
    devices = []
    batch = viscous_batch.solve_viscous_batch

    def record(cases, **kwargs):
        devices.append(kwargs["device"])
        return batch(cases, **kwargs)

    monkeypatch.setattr(viscous_batch, "solve_viscous_batch", record)
    with caplog.at_level("DEBUG", logger=v2d.__name__):
        actual, messages = _coupled(wing, settings, source, "panel3d", **options)
    assert all(r.details["dispatch"]["device"] == "gpu" for r in actual)
    if options.get("decambering") == "moment_only":
        assert len(actual) == 2 and messages == expected
        _check_moment_only(actual, reference)
        return devices
    _check_sweep(actual, reference)
    assert len(starts) == 4 and starts[0] is starts[2] is None
    np.testing.assert_array_equal(starts[3], starts[1])
    assert messages == expected
    return devices
