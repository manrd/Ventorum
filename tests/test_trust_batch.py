# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Exact parity of batched and per-case lattice trust evaluation."""

from __future__ import annotations

import dataclasses
import copy
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.core import trust as tr
from ventorum.solvers import lattice_base
from ventorum.solvers.factory import make_solver


ALPHAS = np.radians([-4.0, 0.0, 4.0, 8.0, 12.0, 18.0, 28.0])


def _same_trust(actual, expected):
    for field in dataclasses.fields(expected):
        a, b = getattr(actual, field.name), getattr(expected, field.name)
        assert a == b, field.name
        if isinstance(b, dict):
            assert list(a) == list(b), field.name
        if isinstance(b, (float, np.floating)):
            assert float(a).hex() == float(b).hex(), field.name


def _aircraft(kind):
    af = vt.LinearAirfoil(Cd0=0.008, Cm0=-0.03)
    if kind == "polar":
        angles = np.radians(np.arange(-16.0, 25.0, 2.0))
        cl = np.where(angles <= np.radians(10.0), 2 * np.pi * angles,
                      2 * np.pi * np.radians(10.0) - 1.5 * (angles - np.radians(10.0)))
        af = vt.TabulatedAirfoil(alpha=angles, Cl_data=cl,
                                Cd_data=0.008 + 0.02 * angles ** 2, Cm_data=np.full_like(angles, -0.03))
    controls = ([vt.ControlSurface(eta_start=0.2, eta_end=0.8, deflection=np.radians(6.0))]
                if kind == "flap" else [])
    return vt.Aircraft(surfaces=[vt.LiftingSurface(
        name="wing", semi_span=4.0, dihedral=np.radians(4.0), controls=controls,
        sections=[vt.WingSection(y_frac=0.0, chord=1.0, airfoil=af),
                  vt.WingSection(y_frac=1.0, chord=1.0, airfoil=af)])])


def _sweep(solver_name, kind, height):
    settings = vt.SolverSettings(solver_type=solver_name, n_panels=8, n_chord=4)
    condition = vt.FlightCondition(V_inf=30.0, h=height,
                                   beta=np.radians(7.0) if kind == "sideslip" else 0.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        results = make_solver(solver_name).solve_sweep(_aircraft(kind), condition, settings, ALPHAS)
    return results, [(w.category, str(w.message)) for w in caught]


@pytest.mark.parametrize("solver_name", ["vlm", "linear", "nonlinear"])
@pytest.mark.parametrize("height", [None, 3.0])
@pytest.mark.parametrize("kind", ["plain", "polar", "flap", "sideslip"])
def test_cpu_sweep_trust_equals_per_case(monkeypatch, solver_name, height, kind):
    direct = lattice_base._evaluate_aerodynamic_trust_batch
    calls = []

    def checked(cases):
        expected = [tr.evaluate_aerodynamic_trust(**case) for case in cases]
        actual = direct(cases)
        for a, b in zip(actual, expected):
            _same_trust(a, b)
        calls.append((cases, expected))
        return actual

    monkeypatch.setattr(lattice_base, "_evaluate_aerodynamic_trust_batch", checked)
    results, run_warnings = _sweep(solver_name, kind, height)
    assert len(calls) == 1
    cases, expected = calls[0]
    assert len(results) == len(expected) == len(ALPHAS)
    for result, trust, case in zip(results, expected, cases):
        _same_trust(result.totals.trust, trust)
        assert result.details["notes"] == case["notes"]
        assert result.details["dispatch"]["precision"] == "float64"
    assert expected[0].warnings != expected[-1].warnings
    if kind == "polar":
        assert any(t.factors["stall_proximity"] > 0.0 for t in expected)
    # Replay the old per-case trust calls on the same solver path. Runtime
    # warnings and notes must keep their text and their order too.
    monkeypatch.setattr(lattice_base, "_evaluate_aerodynamic_trust_batch",
                        lambda cases: [tr.evaluate_aerodynamic_trust(**case) for case in cases])
    replay, replay_warnings = _sweep(solver_name, kind, height)
    assert run_warnings == replay_warnings
    for result, old in zip(results, replay):
        _same_trust(result.totals.trust, old.totals.trust)
        assert result.details["notes"] == old.details["notes"]


def test_sweep_shared_work_call_counts(monkeypatch):
    names = ("evaluate_aerodynamic_trust", "_error_model_outcome", "mach_speed_mismatch")
    counts = dict.fromkeys(names, 0)
    for name in names:
        original = getattr(tr, name)

        def spy(*args, _name=name, _original=original, **kwargs):
            counts[_name] += 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(tr, name, spy)
        if name == "evaluate_aerodynamic_trust":
            monkeypatch.setattr(lattice_base, name, spy)
    results, _ = _sweep("vlm", "plain", None)
    assert len(results) == 7
    assert counts == {"evaluate_aerodynamic_trust": 0, "_error_model_outcome": 1, "mach_speed_mismatch": 1}


def test_batch_helper_empty():
    assert tr._evaluate_aerodynamic_trust_batch([]) == []


@pytest.mark.parametrize("dtype", [np.float32, np.float64, float])
def test_batch_helper_scalar_precisions_and_guards(dtype):
    cases = []
    for k, value in enumerate((0.0, -0.0, 0.7, 1.5, -2.0, float("nan"), float("inf"))):
        cases.append(dict(
            AR=8.0, solver_type="vlm", n_panels=8, n_span=8, n_chord=4,
            max_sweep_rad=0.1, CL=dtype(value), CDi=dtype(0.012),
            CD_total=None if k % 2 else dtype(-0.01 if k == 4 else 0.02),
            CDp=dtype(-0.001) if k == 4 else None,
            condition=vt.FlightCondition(V_inf=140.0 if k % 2 else 30.0, mach=0.2 if k % 2 else None),
            converged=k != 3, notes=["case note", "case note"] if k % 2 else [],
            h_over_c=None if k % 2 else 0.15, condition_number=1e12 if k == 3 else None,
            spanwise_stats={"max_local_cl": abs(value), "max_alpha_eff_deg": 18.0 if k == 3 else 4.0,
                            "sign_change_run": 4 if k == 2 else 0},
        ))
    with np.errstate(invalid="ignore"):
        expected = [tr.evaluate_aerodynamic_trust(**case) for case in cases]
        actual = tr._evaluate_aerodynamic_trust_batch(cases)
    for a, b in zip(actual, expected):
        _same_trust(a, b)
    actual[0].warnings.append("changed")
    actual[0].factors["changed"] = 1.0
    assert "changed" not in actual[1].warnings
    assert "changed" not in actual[1].factors
    assert cases[0]["notes"] == []


def test_batch_single_case_and_surface_defaults():
    case = dict(AR=6.0, surfaces=_aircraft("plain").surfaces, CL=0.6, CDi=0.02)
    _same_trust(tr._evaluate_aerodynamic_trust_batch([case])[0], tr.evaluate_aerodynamic_trust(**case))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_batch_numpy_penalty_keeps_scalar_promotion(dtype):
    cases = [dict(AR=8.0, solver_type="vlm", CL=0.9, CDi=0.04,
                  spanwise_stats={"max_local_cl": dtype(value), "max_alpha_eff_deg": dtype(4.0),
                                  "sign_change_run": 0})
             for value in (1.3, 1.7, 1.9)]
    for a, case in zip(tr._evaluate_aerodynamic_trust_batch(cases), cases):
        _same_trust(a, tr.evaluate_aerodynamic_trust(**case))


@pytest.mark.parametrize("name", ["CL", "CY", "Cl", "Cm", "Cn", "Cn_stability", "CDi", "CDp", "CD_total"])
def test_batch_non_finite_total_labels(name):
    cases = [dict(AR=8.0, **{name: value}) for value in (0.0, float("nan"), float("inf"), -float("inf"))]
    with np.errstate(invalid="ignore"):
        actual = tr._evaluate_aerodynamic_trust_batch(cases)
        expected = [tr.evaluate_aerodynamic_trust(**case) for case in cases]
    for a, b in zip(actual, expected):
        _same_trust(a, b)


@pytest.mark.parametrize("return_reason", [False, True])
@pytest.mark.parametrize("fallback", [False, True])
def test_gpu_batch_host_adapter_without_gpu(monkeypatch, return_reason, fallback):
    """Check retry results, reordered groups, late notes and fallback on the host."""
    from ventorum.gpu import pipeline

    source, _ = _sweep("vlm", "plain", None)
    solver = make_solver("vlm")
    lattice = source[0].details["lattice"]
    direct = lattice_base._evaluate_aerodynamic_trust_batch
    batches = []

    def checked(cases):
        batches.append(cases)
        assert len(cases) == 2
        assert cases[0]["CL"] == source[-1].totals.CL
        assert cases[1]["CL"] == source[1].totals.CL
        actual = direct(cases)
        for a, case in zip(actual, cases):
            _same_trust(a, tr.evaluate_aerodynamic_trust(**case))
        return actual

    def fake_pipeline(adapter, *args, **kwargs):
        def build(old):
            details = old.details
            info = SimpleNamespace(converged=old.converged, iterations=old.iterations,
                                   residual_history=old.residual_history, symmetric=old.symmetry_used)
            return adapter._case_result(
                lattice, old.condition, copy.deepcopy(details["loads"]), info, details["gamma"],
                details["ground"], details["h_min"], list(details["notes"]), details["wake_dir"],
                old.b_ref, old.c_ref, 0, 0.0, execution_time=0.0, dispatch=details["dispatch"])

        build(source[0])  # An abandoned result from a failed attempt.
        out = None if fallback else [build(source[-1]), build(source[1])]
        if out is not None:
            pipeline.add_out_of_memory_note(out)
        return (out, "host adapter test") if kwargs["return_reason"] else out

    monkeypatch.setattr(lattice_base, "_evaluate_aerodynamic_trust_batch", checked)
    monkeypatch.setattr(gpu, "get_device", lambda: "auto")
    monkeypatch.setattr(pipeline, "solve_batch", fake_pipeline)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        outcome = solver._gpu_batch(lattice, [r.condition for r in source[:2]],
                                    vt.SolverSettings(solver_type="vlm"), 8.0, 8.0, 1.0,
                                    None, 0, False, 0.0, return_reason=return_reason)
    results = outcome[0] if return_reason else outcome
    if fallback:
        assert results is None
        assert batches == []
    else:
        assert len(batches) == 1
        for result in results:
            assert pipeline.NOTE_OUT_OF_MEMORY in result.totals.trust.warnings
            assert pipeline.NOTE_OUT_OF_MEMORY in result.details["notes"]


@pytest.mark.gpu
@pytest.mark.parametrize("solver_name", ["vlm", "linear", "nonlinear"])
@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("height", [None, 3.0])
@pytest.mark.parametrize("kind", ["plain", "polar", "flap", "sideslip"])
def test_gpu_sweep_trust_equals_per_case(monkeypatch, solver_name, precision, height, kind):
    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")
    old_device, old_precision = gpu.get_device(), gpu._precision
    direct = lattice_base._evaluate_aerodynamic_trust_batch
    calls = []

    def checked(cases):
        expected = [tr.evaluate_aerodynamic_trust(**case) for case in cases]
        actual = direct(cases)
        for a, b in zip(actual, expected):
            _same_trust(a, b)
        calls.append(cases)
        return actual

    monkeypatch.setattr(lattice_base, "_evaluate_aerodynamic_trust_batch", checked)
    try:
        gpu.set_device("gpu")
        gpu.set_precision(precision)
        results, _ = _sweep(solver_name, kind, height)
        assert len(calls) == 1
        assert len(calls[0]) == len(ALPHAS)
        assert any(r.details["dispatch"]["device"] == "gpu" for r in results)
        assert all(r.totals.trust is not None for r in results)
    finally:
        gpu.set_device(old_device)
        gpu.set_precision(old_precision)
