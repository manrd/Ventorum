# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Defects of the instances and the tuner found by a review.

* An instance summary gave the configured solver and panel count, also when
  ``analyze`` ran with other settings.
* The stored GPU batch crossover rounded the interpolated crossover to the
  nearest integer, not to the first case count where the GPU wins.
* A quick tuner run did not pass ``quick`` to the kernel step.
"""

from __future__ import annotations

import ventorum as vt
from ventorum.hardware import tuner
from ventorum.instance import Ventorum


def _wing():
    return vt.LiftingSurface(name="W", semi_span=4.0, sections=[vt.WingSection(y_frac=0.0, chord=1.0),
                                                                 vt.WingSection(y_frac=1.0, chord=1.0)])


def test_summary_reports_the_settings_of_the_run():
    inst = Ventorum(geometry=vt.Aircraft(surfaces=[_wing()]),
                    settings=vt.SolverSettings(solver_type="vlm", n_panels=64))
    res = inst.analyze(alpha_deg=4.0, settings=vt.SolverSettings(solver_type="linear", n_panels=8))
    summary = inst.get_summary()
    assert summary["solver_type"] == "linear" == res.solver_type
    assert summary["n_panels"] == 8


def test_summary_before_a_run_reports_the_configured_settings():
    inst = Ventorum(geometry=vt.Aircraft(surfaces=[_wing()]),
                    settings=vt.SolverSettings(solver_type="vlm", n_panels=64))
    summary = inst.get_summary()
    assert summary["solver_type"] == "vlm" and summary["n_panels"] == 64


def _row(cpu_1, cpu_33, gpu_1, gpu_33):
    s = {"cpu_1": cpu_1, "cpu_33": cpu_33, "gpu_1": gpu_1, "gpu_33": gpu_33}
    return {"family": "vlm", "panels": 100, "seconds": s}


def test_crossover_cases_stored_as_the_first_winning_integer():
    # CPU cost = case count [s]; GPU cost constant 20.4 s: the GPU wins from 21 cases.
    _, min_cases, _ = tuner.crossover_from_rows([_row(1.0, 33.0, 20.4, 20.4)])
    assert min_cases["vlm"] == 21
    # A tie at an integer is not a win.
    _, min_cases, _ = tuner.crossover_from_rows([_row(1.0, 33.0, 20.0, 20.0)])
    assert min_cases["vlm"] == 21
    # The GPU wins at one case.
    _, min_cases, _ = tuner.crossover_from_rows([_row(1.0, 33.0, 0.5, 0.5)])
    assert min_cases["vlm"] == 1


def test_quick_mode_reaches_the_kernel_step(monkeypatch):
    seen = []

    def fake(cls, ac, st, cores, quick=False):
        seen.append(quick)
        raise RuntimeError("stop after the kernel step")

    monkeypatch.setattr(tuner, "_measure_kernels", fake)
    try:
        tuner.tune_machine(quick=True, save=False)
    except Exception:
        pass
    assert seen and all(seen)
