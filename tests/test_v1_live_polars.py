"""Check the work and the results of live Ventorum-2D strip polars."""

from __future__ import annotations

import warnings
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


def test_live_batch_matches_direct_coupling_and_reuses_both_sections(monkeypatch):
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


def test_batch_keeps_flap_retry_local(monkeypatch):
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
def test_batch_keeps_input_warning_even_on_error(monkeypatch, fail):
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


def test_reordered_rows_keep_the_nearest_unused_angle(monkeypatch):
    def solve(shape, angles, re, **kwargs):
        return _sweep([_row(a, re) for a in [2., 1.0000004, 1.]])

    monkeypatch.setattr(v2d, "solve_viscous", solve)
    source = v2d.Ventorum2DPolarSource(cache=False)
    polar = source.polar("2412", 2e6, [1., 1.0000003, 2., 4.])
    np.testing.assert_array_equal(polar.alpha, np.radians([1., 1.0000004, 2.]))
    assert source.last_dropped == 1


def test_batch_maps_rows_and_replays_warnings(monkeypatch):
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
def test_failure_warning_precedes_summary_and_keeps_direct_reason(monkeypatch, device):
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
def test_cpu_sections_match_sequential(monkeypatch):
    _batch_parity(monkeypatch, "cpu")


@pytest.mark.gpu
@pytest.mark.slow
def test_gpu_sections_match_sequential(monkeypatch):
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    _batch_parity(monkeypatch, "gpu")


def _coupled(wing, settings, sources, model, **options):
    """Record all warnings of a sweep at 1 and 2 deg and 30 m/s."""
    cases = [FlightCondition(V_inf=30., alpha=np.radians(a), h=1.1 if model == "panel3d" else None)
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
def test_identical_providers_keep_both_full_grid_warning_sets(monkeypatch):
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


def test_shared_sequence_keeps_each_provider_and_the_next_section(monkeypatch):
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


def test_shared_cuda_retry_replays_the_direct_reason_once_per_request(monkeypatch):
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


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("options", [{}, {"tol": 3.979626628236588e-10, "max_iter": 2}])
def test_panel_sweep_keeps_serial_stopping_decisions(monkeypatch, caplog, options):
    """Compare the CUDA panel solve with direct sections at the usual and boundary tolerances."""
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    monkeypatch.setattr(gpu, "_device", "gpu")
    monkeypatch.setattr(gpu, "_precision", "float64")
    monkeypatch.setattr(ac, "SOURCE_ALPHAS_DEG", np.array([-5., -2., 0., 2., 5.]))
    wing = make_rectangular_wing(shape=airfoil("0012", n_points=121, closed_te=False))
    wing.sections[-1].shape = "2412"
    wing.controls = [ControlSurface("flap", 0., 1., 0.75, np.radians(3.))]
    settings = SolverSettings(n_panels=3, n_chord=10, spacing="uniform", panel_backend="gpu", panel_cache=False)
    source = v2d.Ventorum2DPolarSource(cache=False, n_panels=120)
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
    _check_sweep(actual, reference)
    assert messages == expected
    assert devices == ["cpu", "cpu"]
    assert "V1 stopping decisions" in caplog.text
