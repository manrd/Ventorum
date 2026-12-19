# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests of the thread policy of the batched viscous solver.

The CPU torch paths must keep the LU solve on one thread (the same rule as
the numpy path): a multithreaded MKL LU can return invalid pivots for the
float32 batch. The sequence pool on the CPU in float64 must give the same
per-case results for every worker count.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

from ventorum.airfoil import airfoil
from ventorum.panel2d import vii
from ventorum.panel2d.viscous_batch import ViscousCase, solve_viscous_batch
from ventorum.utils import parallel as par

TOL = 1e-10


def _cases(n_alpha=2, dtype=None):
    """Return a two-sequence batch (one airfoil, two Reynolds numbers)."""
    coords = airfoil("2412").repanel(n_panels=80).coords
    return [ViscousCase(coordinates=coords, alpha=float(a), Re=re, tol=TOL if dtype is None else dtype)
            for re in (5e5, 2e6) for a in np.linspace(0.0, 2.0, n_alpha)]


def test_cpu_torch_batch_keeps_the_lu_on_one_thread(monkeypatch):
    """The CPU torch batch solves under the one-thread LU context of the numpy path.

    Regression: the torch CPU path kept the default torch thread count, and a
    multithreaded MKL LU raised "Pivots given to lu_solve must all be greater
    or equal to 1" for the float32 batch.
    """
    seen = []
    original = vii.newton_solve

    def spy(*args, **kwargs):
        seen.append(torch.get_num_threads())
        return original(*args, **kwargs)

    monkeypatch.setattr(vii, "newton_solve", spy)
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(min(4, old))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            solve_viscous_batch(_cases(), device="cpu", dtype=torch.float32)
    finally:
        torch.set_num_threads(old)
    assert seen
    assert set(seen) == {1}, f"torch thread counts inside the batch: {sorted(set(seen))}"


@pytest.mark.slow
def test_cpu_float32_batch_stays_within_the_float32_floors():
    """The CPU float32 batch agrees with the CPU float64 batch within the float32 floors.

    Floors: |dCl| < 1e-4 and |dCm| < 1e-4 absolute, relative |dCd| < 1e-3 (the
    float32 rule of the 2D viscous batch).
    """
    cases = _cases()
    cases32 = [ViscousCase(coordinates=c.coordinates, alpha=c.alpha, Re=c.Re, tol=1e-6) for c in cases]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b64 = solve_viscous_batch(cases, device="cpu", dtype=torch.float64)
        b32 = solve_viscous_batch(cases32, device="cpu", dtype=torch.float32)
    ok = b32.converged
    assert ok.sum() >= 0.8 * len(ok)
    d_cl = np.abs(b32.Cl[ok] - b64.Cl[ok])
    d_cd = np.abs(b32.Cd[ok] / b64.Cd[ok] - 1.0)
    d_cm = np.abs(b32.Cm[ok] - b64.Cm[ok])
    print(f"\n[float32 CPU] {int(ok.sum())} of {len(ok)} converged; largest |dCl| {d_cl.max():.2e}, "
          f"relative |dCd| {d_cd.max():.2e}, |dCm| {d_cm.max():.2e}")
    assert d_cl.max() < 1e-4
    assert d_cd.max() < 1e-3
    assert d_cm.max() < 1e-4


@pytest.mark.slow
def test_cpu_float64_batch_is_bit_identical_across_outer_thread_counts():
    """The float64 CPU batch result does not depend on the torch thread count outside the call."""
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            one = solve_viscous_batch(_cases(), device="cpu", dtype=torch.float64)
        torch.set_num_threads(min(4, old))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            four = solve_viscous_batch(_cases(), device="cpu", dtype=torch.float64)
    finally:
        torch.set_num_threads(old)
    for a, b in zip(one, four):
        for name in ("Cl", "Cd", "Cm"):
            assert getattr(a, name) == getattr(b, name), name
        np.testing.assert_array_equal(a.transition_positions, b.transition_positions)


def test_panel2d_plan_uses_one_worker_per_sequence(monkeypatch):
    """With one thread per worker, a batch of more sequences than the profile workers uses more workers."""
    monkeypatch.setattr(par, "cpu_cores", lambda: 8)
    entry = {"workers": 2, "threads": 1}
    monkeypatch.setattr("ventorum.hardware.profile.tuned_setting", lambda *keys, **kw: entry)
    assert par._panel2d_plan(8) == par.ParallelPlan(8, 1, "profile")
    assert par._panel2d_plan(5) == par.ParallelPlan(5, 1, "profile")
    assert par._panel2d_plan(2) == par.ParallelPlan(2, 1, "profile")
    # The core count caps the workers.
    assert par._panel2d_plan(20) == par.ParallelPlan(8, 1, "profile")
    # Two threads per worker keep the profile split.
    entry = {"workers": 2, "threads": 2}
    assert par._panel2d_plan(8) == par.ParallelPlan(2, 2, "profile")
    # An explicit request is unchanged.
    assert par._panel2d_plan(8, workers=3) == par.ParallelPlan(3, 1, "user")


@pytest.mark.slow
def test_cpu_float64_batch_is_bit_identical_across_worker_counts(monkeypatch):
    """A CPU float64 batch gives the same per-case results for 1, 2, 4 and 8 workers."""
    coords = airfoil("0012").repanel(n_panels=60).coords
    xtrs = [(x, x) for x in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65)]
    cases = [ViscousCase(coordinates=coords, alpha=0.0, Re=1e6, tol=1e-8, xtr=xtr) for xtr in xtrs]
    rows = {}
    for workers in (1, 2, 4, 8):
        monkeypatch.setattr(par, "_panel2d_plan", lambda n, w=workers, **kw: par.ParallelPlan(w, 1, "profile"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rows[workers] = solve_viscous_batch(cases, device="cpu", dtype=torch.float64)
    assert np.all(rows[1].converged)
    for workers in (2, 4, 8):
        for a, b in zip(rows[1], rows[workers]):
            for name in ("Cl", "Cd", "Cm", "Cd_friction", "Cd_pressure", "residual"):
                assert getattr(a, name) == getattr(b, name), f"{name} at {workers} workers"
            np.testing.assert_array_equal(a.transition_positions, b.transition_positions)
            np.testing.assert_array_equal(a.Cp, b.Cp)
