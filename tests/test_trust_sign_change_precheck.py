# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Parity of the sign-change run with the full algorithm (no pre-check).

The reference below is the algorithm of the function before the cheap
"any sign change" pre-check. Both must give the same run for every row, with
and without the skip mask and the case scale.
"""

from __future__ import annotations

import numpy as np
import pytest

from ventorum.core import trust as T


def _reference_run_rows(G, rel_tol=1e-6, skip=None, case_scale=None):
    G = np.asarray(G, dtype=float)
    K, m = G.shape
    if m < 4:
        return np.zeros(K, dtype=int)
    d = G[:, 1:] - G[:, :-1]
    row_max = np.abs(G).max(axis=1)
    scale = np.maximum(row_max, 1e-300)
    quiet = np.zeros(K, dtype=bool)
    if case_scale is not None:
        cs = np.broadcast_to(np.asarray(case_scale, dtype=float), (K,))
        use = np.isfinite(cs) & (cs > 0.0)
        scale = np.where(use, np.maximum(cs, 1e-300), scale)
        quiet = use & (row_max < rel_tol * cs)
    keep = np.abs(d) > rel_tol * scale[:, None]
    if skip is not None:
        keep &= ~np.broadcast_to(np.asarray(skip, dtype=bool), d.shape)
    s = np.where(keep, np.sign(d), 0.0)
    change = s[:, 1:] * s[:, :-1] < 0.0
    j = np.arange(change.shape[1])
    last_break = np.maximum.accumulate(np.where(change, -1, j[None, :]), axis=1)
    run = np.where(change, j[None, :] - last_break, 0)
    return np.where(quiet, 0, run.max(axis=1)).astype(int)


def _cases():
    rng = np.random.default_rng(7)
    smooth = np.cos(np.linspace(0.0, np.pi, 9))
    yield "smooth_peak", smooth[None, :]
    yield "monotone", np.linspace(0.0, 1.0, 9)[None, :]
    yield "saw_tooth", np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0])[None, :]
    yield "zeros", np.zeros((2, 6))
    yield "short", np.array([[1.0, -1.0, 1.0]])
    yield "mixed_rows", np.vstack([smooth, np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0]),
                                   np.zeros(9), rng.normal(size=9)])
    yield "nan_row", np.array([[1.0, -1.0, np.nan, 1.0, -1.0, 1.0]])
    yield "tiny_steps", np.array([[1.0, 1.0 + 1e-12, 1.0 - 1e-12, 1.0, 2.0]])


@pytest.mark.parametrize("name", [c[0] for c in _cases()])
@pytest.mark.parametrize("use_skip", [False, True])
@pytest.mark.parametrize("use_scale", [False, True])
def test_run_rows_matches_the_reference(name, use_skip, use_scale):
    G = dict(_cases())[name]
    K, m = G.shape
    skip = None
    if use_skip:
        skip = np.zeros((K, m - 1), dtype=bool)
        skip[:, ::3] = True
        skip[0, 0] = True
    case_scale = None
    if use_scale:
        case_scale = np.linspace(0.0, 3.0, K)
        if K > 1:
            case_scale[1] = np.inf
        if K > 2:
            case_scale[2] = np.nan
    expected = _reference_run_rows(G, skip=skip, case_scale=case_scale)
    got = T._sign_change_run_rows(G, skip=skip, case_scale=case_scale)
    assert np.array_equal(got, expected)


def test_run_of_one_row_matches_the_reference():
    for name, G in _cases():
        for row in G:
            if G.shape[1] < 4:
                continue
            for skip in (None, np.zeros(row.size - 1, dtype=bool)):
                for scale in (None, 1.0, 0.5 * float(np.max(np.abs(row)))):
                    expected = int(_reference_run_rows(row[None, :], skip=None if skip is None else skip[None, :],
                                                       case_scale=None if scale is None else np.array([scale]))[0])
                    got = T._sign_change_run(row, skip=skip, case_scale=scale)
                    assert got == expected, name


def test_spanwise_stats_sign_change_run_matches_the_reference():
    gamma = np.array([[0.01, -0.02, 0.03, -0.04, 0.05, -0.06],
                      [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                      [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    arrays = {"gamma": gamma, "Cl": np.abs(gamma), "Cd_i": np.zeros_like(gamma),
              "alpha_eff": np.zeros_like(gamma), "alpha_i": np.zeros_like(gamma),
              "local_lift": np.abs(gamma)}
    stats = T.spanwise_stats_batch([slice(0, 3), slice(3, 6)], arrays)
    scale = np.abs(gamma).max(axis=1)
    expected = max(int(_reference_run_rows(gamma[:, sl], case_scale=scale)[0])
                   for sl in (slice(0, 3), slice(3, 6)))
    assert stats[0]["sign_change_run"] == expected
