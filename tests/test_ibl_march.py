# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests of the direct integral boundary-layer march.

Reference solutions: Blasius (theta = 0.664 x / sqrt(Re_x)), Hiemenz
(H = 2.216), the envelope e^N transition on a flat plate, the turbulent
flat-plate skin friction Cf = 0.0592 Re_x^-0.2 (Schlichting), and a
decelerating flow that separates.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ventorum.core.errors import InputError
from ventorum.ibl2d import march as mr
from ventorum.ibl2d import transition as tr


@pytest.mark.parametrize("backend", ["single", "numpy", "torch", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("name,value", [
    ("stations", 0), ("stations", 1),
    ("s", 0.1), ("s", 0.05), ("s", np.nan), ("s", np.inf),
    ("ue", np.nan), ("ue", -np.inf),
    ("Re_ref", 0.0), ("Re_ref", -1.0), ("Re_ref", np.nan), ("Re_ref", np.inf),
    ("theta0", 0.0), ("theta0", -1e-4), ("theta0", np.nan), ("theta0", np.inf),
])
def test_invalid_march_inputs(backend, name, value):
    """Reject a bad station or a bad second surface before the march."""
    if backend == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    s = np.array([0.0, 0.1, 0.2])
    ue = np.ones((2, 3))
    re = np.full(2, 1e6)
    theta = np.full(2, 1e-4)
    if name == "stations":
        s, ue = s[:value], ue[:, :value]
    elif name == "s":
        s[-1] = value
    elif name == "ue":
        ue[-1, -1] = value
    elif name == "Re_ref":
        re[-1] = value
    else:
        theta[-1] = value
    with pytest.raises(InputError, match=rf"\b{name}\b"):
        if backend == "single":
            mr.march_direct(s, ue[-1], re[-1], theta0=theta[-1])
        else:
            kwargs = {} if backend == "numpy" else {"xp": torch, "device": "cuda" if backend == "cuda" else "cpu"}
            mr.march_direct_batch(s, ue, re, theta0=theta, **kwargs)


@pytest.mark.parametrize("s,ue", [([0.0], [1.0, 1.0]), ([0.0, 0.1], [1.0]), ([0.0, 0.1, 0.2], [1.0, 1.0])])
def test_march_needs_one_velocity_per_station(s, ue):
    with pytest.raises(InputError, match="stations"):
        mr.march_direct(s, ue, 1e6)


def test_two_stations_with_given_thickness():
    """Two increasing stations and positive initial thickness [m] are valid."""
    s = [0.0, 0.01]
    ue = [1.0, 1.0]
    single = mr.march_direct(s, ue, 1e6, theta0=1e-4)
    batch = mr.march_direct_batch(s, [ue, ue], 1e6, theta0=1e-4)
    assert single.theta[0] == 1e-4 and single.theta[1] > single.theta[0]
    np.testing.assert_array_equal(batch.theta, [single.theta, single.theta])


@pytest.mark.parametrize("backend", ["numpy", "torch", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_two_station_transpiration(backend):
    """The mass defect has one slope and two station values on a two-point grid."""
    if backend == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    s = np.array([0.1, 0.2])
    ue = np.ones((2, 2))
    kwargs = {} if backend == "numpy" else {"xp": torch, "device": "cuda" if backend == "cuda" else "cpu"}
    result = mr.march_direct_batch(s, ue, [1e6, 2e6], **kwargs)
    assert result.transpiration.shape == ue.shape
    for k, re in enumerate((1e6, 2e6)):
        row = mr.march_direct(s, ue[k], re)
        slope = np.diff(row.ue * row.delta_star)[0] / (s[1] - s[0])
        assert row.transpiration.shape == s.shape
        np.testing.assert_allclose(row.transpiration, [slope, slope], rtol=1e-12)
        values = result.transpiration[k]
        if backend != "numpy":
            values = values.cpu().numpy()
        np.testing.assert_allclose(values, row.transpiration, rtol=1e-12)


@pytest.mark.parametrize("backend", ["numpy", "torch", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_transition_inside_first_growth_interval(backend):
    """Count only the distance after the onset of amplification when N first reaches ncrit."""
    if backend == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    re = 2e6
    s = np.linspace(0.0, 1.0, 21)
    lam = mr.march_direct(s, np.ones_like(s), re, ncrit=1e9)
    i = int(np.flatnonzero(lam.N > 0.0)[0])
    excess = lam.theta * re - tr.critical_re_theta(lam.H)[0]
    assert excess[i - 1] < 0.0 < excess[i]
    onset = np.interp(0.0, excess[i - 1:i + 1], s[i - 1:i + 1])
    nc = 0.5 * lam.N[i]
    expected = 0.5 * (onset + s[i])
    trip = 0.5 * (onset + expected)
    kwargs = {} if backend == "numpy" else {"xp": torch, "device": "cuda" if backend == "cuda" else "cpu"}
    result = mr.march_direct_batch(s[:i + 2], np.ones((3, i + 2)), [re, re, re], ncrit=[nc, nc, 1e9],
                                   forced_transition_s=[1.0, trip, expected], **kwargs)
    positions = result.transition_s if backend == "numpy" else result.transition_s.cpu().numpy()
    np.testing.assert_allclose(positions, [expected, trip, expected], rtol=0.0, atol=1e-12)
    assert not bool(result.separated.any())
    # The transition and the next interval must use the reported fraction.
    for field in (result.theta, result.delta_star):
        values = field if backend == "numpy" else field.cpu().numpy()
        np.testing.assert_allclose(values[0, i:], values[2, i:], rtol=1e-12)


@pytest.mark.parametrize("re", [1e5, 1e6])
def test_laminar_flat_plate(re):
    """Laminar flat plate: theta within 2 % of Blasius and H within 2 % of 2.59."""
    s = np.linspace(0.0, 1.0, 101)
    r = mr.march_direct(s, np.ones_like(s), re, ncrit=1e9)
    m = s >= 0.05
    theta_ex = 0.664 * s[m] / np.sqrt(re * s[m])
    assert not r.separated
    assert np.max(np.abs(r.theta[m] / theta_ex - 1.0)) < 0.02
    assert np.max(np.abs(r.H[m] / 2.59 - 1.0)) < 0.02


def test_hiemenz_stagnation():
    """Stagnation flow ue = a s: H within 2 % of 2.216 and theta constant."""
    s = np.linspace(0.0, 0.2, 41)
    r = mr.march_direct(s, 5.0 * s, 1e6, ncrit=1e9)
    assert np.max(np.abs(r.H / 2.216 - 1.0)) < 0.02
    th = r.theta[1:]
    assert np.max(np.abs(th / th[0] - 1.0)) < 1e-6
    # The scaled thickness theta sqrt(a Re) of the closure solution, against the exact 0.2923.
    assert abs(th[0] * np.sqrt(5.0 * 1e6) / 0.2923 - 1.0) < 0.05


def test_free_transition_flat_plate():
    """Free transition at Re 1e7, ncrit 9 between Re_x 1e6 and 5e6; it moves downstream with ncrit."""
    s = np.concatenate([[0.0], np.geomspace(1e-4, 1.0, 250)])
    xtr = []
    for nc in (4.0, 9.0, 14.0):
        r = mr.march_direct(s, np.ones_like(s), 1e7, ncrit=nc)
        assert not r.separated
        lam = ~r.turbulent
        assert np.all(np.diff(r.N[lam]) >= 0.0)
        xtr.append(r.transition_s)
    print(f"\n[march] free transition Re_x at ncrit 4, 9, 14: {np.array(xtr) * 1e7}")
    assert 1e6 <= xtr[1] * 1e7 <= 5e6
    assert xtr[0] < xtr[1] < xtr[2]


def test_turbulent_flat_plate():
    """Forced transition at 1 % chord, Re 1e7: Cf within 10 % of 0.0592 Re_x^-0.2."""
    s = np.linspace(0.0, 1.0, 201)
    r = mr.march_direct(s, np.ones_like(s), 1e7, forced_transition_s=0.01)
    assert not r.separated
    assert abs(r.transition_s - 0.01) < 1e-12
    rex = s * 1e7
    m = (rex >= 1e6) & (rex <= 1e7)
    ref = 0.0592 * rex[m] ** -0.2
    err = np.max(np.abs(r.Cf[m] / ref - 1.0))
    print(f"\n[march] turbulent flat plate: largest Cf deviation {err:.3f}")
    assert err < 0.10


def test_adverse_gradient_separation():
    """ue = 1 - 0.5 s: the turbulent H grows and separation is flagged; laminar separation too."""
    s = np.linspace(0.0, 1.0, 101)
    ue = 1.0 - 0.5 * s
    r = mr.march_direct(s, ue, 1e6, forced_transition_s=0.05)
    assert r.separated
    ok = np.isfinite(r.H) & r.turbulent
    h = r.H[ok]
    assert h[-1] > h[len(h) // 2] > 1.4
    assert np.isfinite(r.separation_s)
    r2 = mr.march_direct(s, ue, 1e6)
    assert r2.separated and np.isnan(r2.transition_s)


def test_batch_equals_single():
    """numpy batch equals single runs to 1e-12; torch float64 equals numpy to 1e-10."""
    s = np.concatenate([[0.0], np.geomspace(1e-3, 1.0, 80)])
    ues = np.stack([np.ones_like(s), 1.0 + 0.1 * s, 1.0 - 0.1 * s])
    res = np.array([3e6, 5e6, 4e6])
    b = mr.march_direct_batch(s, ues, res, ncrit=9.0)
    for k in range(3):
        r = mr.march_direct(s, ues[k], res[k], ncrit=9.0)
        assert np.allclose(b.theta[k], r.theta, rtol=1e-12, atol=0.0, equal_nan=True)
        assert np.allclose(b.H[k], r.H, rtol=1e-12, atol=0.0, equal_nan=True)
    t = mr.march_direct_batch(s, ues, res, xp=torch, ncrit=9.0)
    assert np.allclose(t.theta.numpy(), b.theta, rtol=1e-10, atol=0.0, equal_nan=True)
    assert np.allclose(t.H.numpy(), b.H, rtol=1e-10, atol=0.0, equal_nan=True)


@pytest.mark.gpu
def test_batch_cuda_float32():
    """CUDA float32 batch within 1e-4 relative of numpy on theta."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    s = np.concatenate([[0.0], np.geomspace(1e-3, 1.0, 80)])
    ues = np.stack([np.ones_like(s), 1.0 + 0.1 * s])
    res = np.array([3e5, 5e5])
    b = mr.march_direct_batch(s, ues, res, ncrit=9.0)
    t = mr.march_direct_batch(s, ues, res, xp=torch, ncrit=9.0, device="cuda", dtype=torch.float32)
    th = t.theta.double().cpu().numpy()
    m = np.isfinite(b.theta) & (b.theta > 0.0)
    assert np.max(np.abs(th[m] / b.theta[m] - 1.0)) < 1e-4


@pytest.mark.parametrize("kind", [0, 1])
def test_station_interaction_law(kind):
    """With a local interaction law the station state solves the interval equations at ue2 = a / (1 - d delta_star2).

    Laminar and turbulent intervals; the residuals at that edge velocity
    vanish to 1e-10, and the edge velocity differs from a (the law acts).
    """
    from ventorum.ibl2d import equations as eq
    from ventorum.ibl2d.dual import constant, variables

    re = np.array([1e6])
    if kind == 0:
        k, st1 = eq.LAMINAR, (np.array([4e-4]), np.array([1.1e-3]), np.array([1.0]), np.array([1.2]))
    else:
        k, st1 = eq.TURBULENT, (np.array([1e-3]), np.array([1.5e-3]), np.array([0.03]), np.array([1.1]))
    dxi = np.array([0.02])
    law = (np.array([1.1]), np.array([30.0]))
    t, d, c, ok, _ = mr.station_newton(k, st1, np.array([1.0]), dxi, re, st1[:3], law=law)
    assert ok[0]
    ue2 = law[0] / (1.0 - law[1] * d)
    assert ue2[0] > 1.1 * (1.0 + 1e-3)
    v = variables([t, d, c])
    s1 = tuple(constant(x, v[0]) for x in st1)
    res = eq.interval_residuals(k, s1, (v[0], v[1], v[2], constant(ue2, v[0])), dxi, re)
    assert max(abs(float(r.val[0])) for r in res) < 1e-10


def test_zero_newton_step_raises_no_division_error(monkeypatch):
    """A zero Newton step (from a residual that is not finite) divides nothing by zero.

    _solve3 gives a zero step for a system that is not valid, so the step
    ratio is exactly 0. The step limit computed 0.5 / 0 in the branch that
    np.where discards, and np.errstate(divide="raise") then raised. This
    happened on a CI runner in the cold start of NACA 0012 at alpha 0.
    """
    def zero_step(xp, J, R):
        return xp.zeros(R.shape, dtype=R.dtype), xp.zeros(R.shape[0], dtype=bool)

    monkeypatch.setattr(mr, "_solve3", zero_step)
    st1 = (np.array([0.00010145]), np.array([0.0002494]), np.array([0.0]), np.array([1.14238775]))
    guess = (st1[0], st1[1], st1[2])
    with np.errstate(divide="raise", invalid="raise"):
        out = mr.station_newton(0, st1, np.array([1.15410641]), np.array([0.0062433]), np.array([1e6]),
                                guess, max_iter=2)
    assert len(out) == 5
