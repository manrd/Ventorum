"""Unit checks of the fast parts of the Ventorum-2D Newton loop.

Each fast part must give the same floats as the plain formula that it
replaces (or agree to round-off where the text says so), and each cache
must follow a change of its inputs.
"""

from __future__ import annotations

import pytest

from ventorum.airfoil import airfoil
from ventorum.ibl2d import closure as cl
from ventorum.ibl2d import march as mr
from ventorum.panel2d import viscous as vs
from ventorum.panel2d import viscous_numba as vnb

pytestmark = pytest.mark.skipif(not vnb.HAVE_NUMBA, reason="Numba is not available")


def _setup(code="2412", alpha=4.0, n_points=81, n_wake=12):
    return vs.prepare_case(airfoil(code, n_points=n_points), alpha, 1e6, ncrit=9., xtr=(1., 1.), height=None,
                           height_reference="pivot", wake_length=1., n_wake=n_wake)


# ---------------------------------------------------------------------------
# Similarity shape factors
# ---------------------------------------------------------------------------


def _direct_root(fun, x0):
    """The secant root without the stored value."""
    return mr._scalar_root(fun, x0)


def test_similarity_shape_factors_equal_a_new_root():
    """The stored roots are the same floats as a new secant solve."""

    def stagnation(h):
        f = float(cl.laminar_cf_factor(h)[0])
        g = float(cl.laminar_dissipation_factor(h)[0])
        return 3.0 * f - (2.0 + h) * g

    def blasius(h):
        return float(cl.laminar_dissipation_factor(h)[0]) - float(cl.laminar_cf_factor(h)[0])

    for _ in range(2):
        assert mr.stagnation_shape_factor() == _direct_root(stagnation, 2.2)
        assert mr.blasius_shape_factor() == _direct_root(blasius, 2.59)


def test_similarity_shape_factors_follow_a_replaced_closure(monkeypatch):
    """A replaced closure function gives a new root; the root is computed once per closure."""
    hs = mr.stagnation_shape_factor()
    hb = mr.blasius_shape_factor()
    calls = []
    original = cl.laminar_cf_factor

    def scaled(h, xp=None):
        calls.append(h)
        f, d = original(h, xp)
        return 1.1 * f, 1.1 * d

    monkeypatch.setattr(cl, "laminar_cf_factor", scaled)
    hs_new = mr.stagnation_shape_factor()
    n_first = len(calls)
    assert n_first > 0
    assert mr.stagnation_shape_factor() == hs_new
    assert len(calls) == n_first
    assert hs_new != hs
    hb_new = mr.blasius_shape_factor()
    assert hb_new != hb

    def stagnation(h):
        f = float(scaled(h)[0])
        g = float(cl.laminar_dissipation_factor(h)[0])
        return 3.0 * f - (2.0 + h) * g

    assert hs_new == _direct_root(stagnation, 2.2)
    monkeypatch.undo()
    assert mr.stagnation_shape_factor() == hs
    assert mr.blasius_shape_factor() == hb
