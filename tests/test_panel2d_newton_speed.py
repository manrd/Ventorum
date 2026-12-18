"""Unit checks of the fast parts of the Ventorum-2D Newton loop.

Each fast part must give the same floats as the plain formula that it
replaces (or agree to round-off where the text says so), and each cache
must follow a change of its inputs.
"""

from __future__ import annotations

import numpy as np
import pytest

from ventorum.airfoil import airfoil
from ventorum.ibl2d import closure as cl
from ventorum.ibl2d import march as mr
from ventorum.panel2d import vii
from ventorum.panel2d import viscous as vs
from ventorum.panel2d import viscous_numba as vnb
from ventorum.utils.parallel import blas_single_thread

pytestmark = pytest.mark.skipif(not vnb.HAVE_NUMBA, reason="Numba is not available")


def _setup(code="2412", alpha=4.0, n_points=81, n_wake=12):
    return vs.prepare_case(airfoil(code, n_points=n_points), alpha, 1e6, ncrit=9., xtr=(1., 1.), height=None,
                           height_reference="pivot", wake_length=1., n_wake=n_wake)


def _matrix(setup, state, omega=1.0 / 64.0):
    ui, d = vii._coupling_matrices(setup, state)
    lists = vii._build_lists([setup], [state])
    s = vii._dstar_mask(setup, state).astype(float)
    r, j, _ = vii._residual_m(vii._Backend(np), lists, state.x[None], ui[None], d[None] * omega,
                              np.array([setup.re_l]), s[None], lists.drop["b"], lists.drop["g"], True)
    return j[0].copy(), r[0].copy()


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


# ---------------------------------------------------------------------------
# Levenberg-Marquardt step
# ---------------------------------------------------------------------------


def _dense_lm_direction(J, R, mu):
    """The first damped direction with the dense diagonal matrix (the plain formula)."""
    G = J.T @ J
    g = J.T @ R
    dg = np.diag(G).copy()
    dg = np.where(dg > 0.0, dg, 1.0)
    return np.linalg.solve(G + mu * np.diag(dg), -g).reshape(-1, 3)


@pytest.mark.parametrize("mu", [1e-3, 1e2])
def test_lm_direction_equals_the_dense_diagonal_sum(monkeypatch, mu):
    """The damped matrix without a dense diagonal gives the same direction as G + mu diag(dg)."""
    su = _setup("0012", 0.0)
    with blas_single_thread():
        st = vii.initial_state(su)
        ui, d = vii._coupling_matrices(su, st)
        j, r = _matrix(su, st)
        # A negative zero entry of G must give the same matrix as the dense sum.
        j[:, 0] = 0.0
        j[0, 0] = -0.0
        seen = []

        def record(setup, state, x0, step, *args):
            seen.append(step.copy())
            return 0.0

        monkeypatch.setattr(vii, "_limit_step", record)
        vii._lm_step(vii._Backend(np), su, st, st.x, j, r, np.inf, ui, d / 64, vii._dstar_mask(su, st).astype(float),
                     vii._station_mask(su, st), mu, trials=2)
        ref0 = _dense_lm_direction(j, r, mu)
        ref1 = _dense_lm_direction(j, r, 10.0 * mu)
    assert len(seen) == 2
    np.testing.assert_array_equal(seen[0], ref0)
    np.testing.assert_array_equal(seen[1], ref1)
