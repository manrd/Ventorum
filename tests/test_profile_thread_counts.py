# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""A malformed thread count in the machine profile gives the default, not a crash.

The profile is optional: Ventorum must solve a valid case whatever the
profile holds. A single-case thread count such as "many" or infinity
stopped the solve with ValueError or OverflowError, and an infinite batch
thread count gave OverflowError. Such a value now gives one warning and
the default (all cores), as the worker counts of the profile already did.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum.hardware import profile
from ventorum.utils import parallel


def _profile_with(settings: dict) -> dict:
    return {"settings": settings}


@pytest.fixture(autouse=True)
def _fresh_warnings(monkeypatch):
    monkeypatch.setattr(parallel, "_warned", set())
    monkeypatch.setattr(parallel, "_forced_single", [None])


@pytest.mark.parametrize("bad", ["many", math.inf, -math.inf, math.nan, True, [4], {"n": 4}])
def test_bad_single_thread_count_gives_all_cores(monkeypatch, bad):
    fake = _profile_with({"single": {cls: {"threads": bad} for cls in ("small", "medium", "large")}})
    monkeypatch.setattr(profile, "active_profile", lambda: fake)
    with pytest.warns(RuntimeWarning, match="machine profile value"):
        n = parallel.single_case_threads(200)
    assert n == parallel.cpu_cores()


@pytest.mark.parametrize("bad", ["many", math.inf, math.nan, True])
def test_bad_batch_thread_count_gives_none(monkeypatch, bad):
    fake = _profile_with({"batch_threads": {"vlm": {cls: bad for cls in ("small", "medium", "large")}}})
    monkeypatch.setattr(profile, "active_profile", lambda: fake)
    with pytest.warns(RuntimeWarning, match="machine profile value"):
        assert parallel._tuned_batch_threads(200, "vlm") is None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        assert parallel.single_case_threads(200, batch=4, family="vlm") == parallel.cpu_cores()


@pytest.mark.parametrize("good, expected", [(2, 2), ("3", 3), (2.7, 2)])
def test_valid_counts_are_unchanged(monkeypatch, good, expected):
    # Test the conversion on a machine where all these counts fit.
    monkeypatch.setattr(parallel, "cpu_cores", lambda: 8)
    fake = _profile_with({"single": {cls: {"threads": good} for cls in ("small", "medium", "large")},
                          "batch_threads": {"vlm": {cls: good for cls in ("small", "medium", "large")}}})
    monkeypatch.setattr(profile, "active_profile", lambda: fake)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert parallel.single_case_threads(200) == expected
        assert parallel._tuned_batch_threads(200, "vlm") == min(expected, parallel.cpu_cores())


def test_zero_and_negative_counts_give_the_default(monkeypatch):
    for value in (0, -3):
        fake = _profile_with({"single": {cls: {"threads": value} for cls in ("small", "medium", "large")}})
        monkeypatch.setattr(profile, "active_profile", lambda fake=fake: fake)
        assert parallel.single_case_threads(200) == parallel.cpu_cores()


def test_solve_runs_with_a_malformed_profile(monkeypatch):
    fake = _profile_with({"single": {cls: {"threads": "many"} for cls in ("small", "medium", "large")}})
    monkeypatch.setattr(profile, "active_profile", lambda: fake)
    wing = vt.LiftingSurface(name="W", semi_span=5.0, sections=[vt.WingSection(y_frac=0.0, chord=1.0),
                                                                 vt.WingSection(y_frac=1.0, chord=1.0)])
    settings = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=2)
    with pytest.warns(RuntimeWarning, match="machine profile value"):
        res = vt.analyze(vt.Aircraft(surfaces=[wing]), alpha_deg=4.0, settings=settings)
    assert np.isfinite(res.totals.CL) and res.totals.CL > 0


def test_dispatch_record_names_the_default_for_a_bad_count(monkeypatch):
    """The dispatch record agrees with the threads used: a rejected count is not a profile plan."""
    fake = _profile_with({"single": {cls: {"threads": "many"} for cls in ("small", "medium", "large")}})
    monkeypatch.setattr(profile, "active_profile", lambda: fake)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        assert parallel._dispatch_plan(200)[2] == "default"
    good = _profile_with({"single": {cls: {"threads": 2} for cls in ("small", "medium", "large")}})
    monkeypatch.setattr(profile, "active_profile", lambda: good)
    assert parallel._dispatch_plan(200)[2] == "profile"
