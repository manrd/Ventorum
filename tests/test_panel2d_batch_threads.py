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
def test_cpu_float32_batch_repeats_are_stable():
    """The CPU float32 batch finishes without a linear-algebra error and gives the same bits many times.

    Regression guard for the intermittent LU error of the float32 batch (a
    near-singular Newton matrix can give an invalid pivot). Vary the outer
    torch thread count between the repeats, as a full test suite does.
    """
    cases = [ViscousCase(coordinates=c.coordinates, alpha=c.alpha, Re=c.Re, tol=1e-6) for c in _cases()]
    old = torch.get_num_threads()
    first = None
    try:
        for k in range(8):
            torch.set_num_threads((1, 4, 12, 2)[k % 4])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = solve_viscous_batch(cases, device="cpu", dtype=torch.float32)
            assert np.all(r.converged), r.reason
            got = [(x.converged, x.Cl, x.Cd, x.Cm, x.residual, x.iterations) for x in r]
            if first is None:
                first = got
            assert got == first, k
    finally:
        torch.set_num_threads(old)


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


_SCALAR_FIELDS = ("Cl", "Cd", "Cm", "residual", "iterations", "converged",
                  "transition_positions", "separation_flags", "reason")
_ARRAY_FIELDS = ("Cp", "H", "theta", "Cf")


def _assert_same_result(batch, solo, index):
    """Assert that one batch case equals its solo solve bit for bit."""
    for name in _SCALAR_FIELDS:
        assert getattr(batch, name) == getattr(solo, name), (index, name)
    for name in _ARRAY_FIELDS:
        np.testing.assert_array_equal(getattr(batch, name), getattr(solo, name),
                                      err_msg=f"case {index}: {name}")


@pytest.mark.slow
def test_batch_memo_resolves_the_reference_per_coordinates_and_settings():
    """The resolved-reference memo follows the coordinate object and the reference settings.

    Two cases that share one coordinates array object but use a different
    ``chord_ref`` (or a different ``moment_ref``) must keep their own
    reference values, and two different arrays with the same content must
    give the same result. Every case equals its solo solve bit for bit.
    """
    coords = airfoil("2412").repanel(n_panels=60).coords
    same_content = coords.copy()
    assert same_content is not coords and np.array_equal(same_content, coords)
    # Distinct Reynolds numbers keep every case in its own sequence, so each
    # case follows the same path as its solo solve.
    cases = [
        ViscousCase(coords, 2.0, 1.0e6, tol=1e-8, chord_ref=1.0),
        ViscousCase(coords, 2.0, 1.1e6, tol=1e-8, chord_ref=0.5),
        ViscousCase(coords, 2.0, 1.2e6, tol=1e-8, moment_ref=(0.25, 0.0)),
        ViscousCase(coords, 2.0, 1.3e6, tol=1e-8, moment_ref=(0.75, 0.0)),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        batch = solve_viscous_batch(cases, device="cpu", dtype=torch.float64)
        solos = [solve_viscous_batch([c], device="cpu", dtype=torch.float64)[0] for c in cases]
        plain = solve_viscous_batch([ViscousCase(coords, 2.0, 1.4e6, tol=1e-8)],
                                    device="cpu", dtype=torch.float64)[0]
        copied = solve_viscous_batch([ViscousCase(same_content, 2.0, 1.4e6, tol=1e-8)],
                                     device="cpu", dtype=torch.float64)[0]
    for i, solo in enumerate(solos):
        _assert_same_result(batch[i], solo, i)
    # The shared object with different reference settings gives different results.
    assert batch[0].Cl != batch[1].Cl
    assert batch[2].Cm != batch[3].Cm
    # Two different arrays with the same content give the same result.
    _assert_same_result(copied, plain, "copy")
