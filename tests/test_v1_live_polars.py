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
