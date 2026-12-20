# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Bitwise parity of the compiled lift-lookup kernels against the Python path.

The V1 coupling reads the lift and the slope of a strip polar at each Newton
step. The common case (one group, one column, no gap mask) runs in the Numba
kernels ``_lookup_kernel`` and ``_power_kernel`` of
:mod:`ventorum.core.datatypes`. These tests run every case with the compiled
path and with the Python reference path (``_USE_COMPILED`` False) and require
the same bits of every value.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import ventorum.core.datatypes as dt
from ventorum.core.datatypes import (
    LinearAirfoil,
    TabulatedAirfoil,
    _LiftLookup,
    _piecewise_values,
    _power_sum,
)


@pytest.fixture(autouse=True)
def _restore_switch():
    """Leave the compiled path on after each test."""
    yield
    dt._USE_COMPILED = True


def _assert_same_bits(got, ref, msg: str = "") -> None:
    """Check two float arrays with the same bits (NaN counts as equal to NaN)."""
    got, ref = np.asarray(got, dtype=float), np.asarray(ref, dtype=float)
    assert got.shape == ref.shape, msg
    assert np.array_equal(np.isnan(got), np.isnan(ref)), msg
    nan = np.isnan(got)
    assert np.array_equal(got[~nan].view(np.uint64), ref[~nan].view(np.uint64)), msg


def _polar(seed: int, circulation: bool = False, gaps: bool = False) -> TabulatedAirfoil:
    """Return a tabulated polar with a stall, an optional circulation lift and gaps."""
    rng = np.random.default_rng(seed)
    alpha = np.unique(np.sort(rng.uniform(-0.4, 0.7, 6 + seed)))
    cl = 5.0 * alpha - 3.0 * alpha**2 + 0.4 * np.sin(9.0 * alpha)
    cd = 0.01 + 0.2 * alpha**2
    cm = -0.05 + 0.1 * alpha
    circ = cl * 1.07 + 0.01 if circulation else None
    polar = TabulatedAirfoil(name=f"p{seed}", alpha=alpha, Cl_data=cl, Cd_data=cd, Cm_data=cm,
                             Cl_circulation_data=circ, Re=1e6)
    if gaps:
        mask = np.zeros(alpha.size - 1, dtype=bool)
        mask[1] = True
        polar.gap_mask = mask
    return polar


def _angles(rng: np.random.Generator, polar: TabulatedAirfoil, n: int) -> np.ndarray:
    """Return angles [rad]: random inside and outside, at knots, at the ends, NaN and infinities."""
    x = polar.tables()[0]
    a = rng.uniform(x[0] - 0.3, x[-1] + 0.3, n)
    pick = rng.random(n) < 0.25
    a[pick] = rng.choice(x, int(pick.sum()))
    if n >= 5:
        a[0], a[1], a[2], a[3], a[4] = x[0], x[-1], np.nan, -np.inf, np.inf
    return a


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("n", [1, 2, 16, 33])
def test_lookup_bitwise_on_random_tables(n, seed):
    """The compiled single-column lookup gives the bits of the Python path."""
    rng = np.random.default_rng(100 * seed + n)
    polar = _polar(seed)
    lookup = _LiftLookup([polar] * n, np.zeros(n, dtype=bool))
    assert lookup._single is not None
    assert dt._compiled_lookup() is not None
    for _ in range(10):
        alpha = _angles(rng, polar, n)
        dt._USE_COMPILED = False
        ref = lookup(alpha)
        dt._USE_COMPILED = True
        got = lookup(alpha)
        _assert_same_bits(got[0], ref[0], "lift")
        _assert_same_bits(got[1], ref[1], "slope")


@pytest.mark.parametrize("seed", [4, 5])
def test_lookup_bitwise_with_circulation_lift(seed):
    """The circulation lift and its slope keep the bits of the Python path."""
    rng = np.random.default_rng(seed)
    polar = _polar(seed, circulation=True)
    n = 16
    lookup = _LiftLookup([polar] * n, np.ones(n, dtype=bool))
    assert lookup._single is not None
    for _ in range(10):
        alpha = _angles(rng, polar, n)
        dt._USE_COMPILED = False
        ref = lookup(alpha)
        dt._USE_COMPILED = True
        got = lookup(alpha)
        _assert_same_bits(got[0], ref[0], "lift")
        _assert_same_bits(got[1], ref[1], "slope")


def test_lookup_general_path_bitwise():
    """Mixed groups, a gap mask and a linear airfoil keep the bits of the Python path."""
    rng = np.random.default_rng(9)
    free = _polar(6, gaps=True)
    short = _polar(7)
    linear = LinearAirfoil()
    polars = [free, short, free, linear, short, free]
    lookup = _LiftLookup(polars, np.zeros(len(polars), dtype=bool))
    assert lookup._single is None
    for _ in range(10):
        alpha = rng.uniform(np.radians(-30.0), np.radians(55.0), len(polars))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dt._USE_COMPILED = False
            ref = lookup(alpha)
            dt._USE_COMPILED = True
            got = lookup(alpha)
        _assert_same_bits(got[0], ref[0], "lift")
        _assert_same_bits(got[1], ref[1], "slope")
        assert np.array_equal(lookup.handled, [True, True, True, False, True, True])


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_power_sum_bitwise(k):
    """The compiled power sum gives the bits of the Python sum for every degree."""
    rng = np.random.default_rng(k)
    c = rng.normal(size=(k, 13))
    i = rng.integers(0, 13, 40)
    s = rng.uniform(-0.2, 0.5, 40)
    s[3] = 0.0
    s[4] = -0.0
    dt._USE_COMPILED = False
    ref = _power_sum(c, i, s)
    dt._USE_COMPILED = True
    got = _power_sum(c, i, s)
    _assert_same_bits(got, ref)


def test_power_sum_keeps_the_python_path_outside_the_common_case():
    """Two-dimensional points and float32 inputs give the Python results with the switch on."""
    rng = np.random.default_rng(7)
    c = rng.normal(size=(3, 13))
    i2 = rng.integers(0, 13, (2, 3))
    s2 = rng.uniform(-0.2, 0.5, (2, 3))
    cases = [(c, i2, s2), (c.astype(np.float32), i2[0], s2[0].astype(np.float32)),
             (c, i2[0], s2[0].astype(np.float32))]
    for cc, ii, ss in cases:
        dt._USE_COMPILED = False
        ref = _power_sum(cc, ii, ss)
        dt._USE_COMPILED = True
        got = _power_sum(cc, ii, ss)
        assert got.dtype == ref.dtype and got.shape == ref.shape
        _assert_same_bits(got, ref)


def test_piecewise_values_bitwise():
    """The one-column fast path and the general column path keep the bits of the Python path."""
    rng = np.random.default_rng(21)
    for k in (2, 3, 4, 5):
        c = rng.normal(size=(k, 9, 3))
        x = np.cumsum(rng.uniform(0.1, 0.5, 10))
        alpha = rng.uniform(x[0] - 0.1, x[-1] + 0.1, 20)
        for columns in (np.zeros(20, dtype=np.intp), rng.integers(0, 3, 20)):
            dt._USE_COMPILED = False
            ref = _piecewise_values(x, c, columns, alpha)
            dt._USE_COMPILED = True
            got = _piecewise_values(x, c, columns, alpha)
            _assert_same_bits(got, ref, f"k={k}")


def test_lookup_holds_the_table_outside_its_ends():
    """Outside the table the lift is held at the end and the slope is zero, as the airfoil reads."""
    polar = _polar(3)
    lookup = _LiftLookup([polar, polar], np.zeros(2, dtype=bool))
    x = polar.tables()[0]
    for angle in (x[0] - 0.2, x[-1] + 0.2):
        cl, slope = lookup(np.array([angle, angle]))
        assert np.array_equal(slope, [0.0, 0.0])
        assert np.array_equal(cl, [float(polar.Cl(np.clip(angle, x[0], x[-1])))] * 2)
    cl, slope = lookup(np.array([np.nan, np.nan]))
    assert np.isnan(cl).all()
    assert np.array_equal(slope, [0.0, 0.0])
