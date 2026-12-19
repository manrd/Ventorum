# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Parity of the bank strike-limit search: every path gives the same bits.

The search runs on the grid of a ground sweep in serial order and in the
worker pool, and the sweep solves the cases in a batch or one by one. All
orders must give the same ``phi_strike_limit`` values, totals and notes. The
search must also equal a direct transcription of the documented algorithm
(one ground plane per angle, see :func:`ventorum.aero.system.ground_normal`).

The parity set is the ground sweep of the speed studies (6 heights x 9
angles of attack), a 4 x 4 sweep of an aircraft with a body and a T-tail, and a
sweep of a flapped wing, whose clearance probe has more than one chordwise panel.
"""

from __future__ import annotations

import math
import threading

import numpy as np
import pytest

import ventorum as vt
from ventorum.aero.system import GroundPlane, ground_normal
from ventorum.bodies import SlenderBody
from ventorum.ground_effect import sweep as ge_sweep
from ventorum.ground_effect.solver import (
    MAX_BANK_DEG, _bank_strike_limit, find_bank_strike_limit, place_ground,
)
from ventorum.solvers.lattice_base import ground_probe_lattice

pytestmark = pytest.mark.filterwarnings("ignore:Lifting line in ground effect:RuntimeWarning")

_CHORD = 1.25
_H_OVER_C_MIN, _H_OVER_C_MAX = 0.25, 2.0
_ALPHA_MIN_DEG, _ALPHA_MAX_DEG = -4.0, 12.0
_GRID_FIELDS = ("CL", "CDi", "CD", "CY", "Cl", "Cm", "Cn", "L_over_D", "e", "h_min",
                "h_ref_grid", "phi_strike_limit")
_DERIVATIVE_FIELDS = ("CL_alpha", "Cm_alpha", "x_ac", "CL_h", "Cm_h", "x_h", "x_alpha",
                      "irodov_margin", "Cl_phi", "Cn_phi", "CY_phi")
_TOTAL_FIELDS = ("CL", "CDi", "CDp", "CD_total", "e", "CL_alpha", "AR", "Cl", "Cm", "Cn", "CY",
                 "CDi_nearfield", "CY_farfield", "Cn_trefftz")


def _rect_wing() -> vt.LiftingSurface:
    """Return the rectangular wing of the speed studies (chord 1.25 m)."""
    return vt.LiftingSurface(
        name="PerfWing", semi_span=5.0,
        sections=[vt.WingSection(y_frac=0.0, chord=_CHORD, airfoil=vt.LinearAirfoil()),
                  vt.WingSection(y_frac=1.0, chord=_CHORD, airfoil=vt.LinearAirfoil())],
    )


def _ttail_body_aircraft() -> vt.Aircraft:
    """Return an aircraft with a low wing, a body and a T-tail high above the wing."""
    wing = vt.LiftingSurface(
        name="Wing", semi_span=5.0,
        sections=[vt.WingSection(y_frac=0.0, chord=1.0), vt.WingSection(y_frac=1.0, chord=1.0)],
    )
    tail = vt.LiftingSurface(
        name="TTail", semi_span=1.5, position=np.array([4.0, 0.0, 1.2]),
        sections=[vt.WingSection(y_frac=0.0, chord=0.6), vt.WingSection(y_frac=1.0, chord=0.4)],
    )
    body = SlenderBody(x=np.array([-2.0, 0.5, 5.0]), width=np.array([0.0, 0.5, 0.0]),
                       height=np.array([0.0, 0.5, 0.0]), name="Hull")
    return vt.Aircraft(name="TTailBody", surfaces=[wing, tail], bodies=[body])


def _flapped_aircraft() -> vt.Aircraft:
    """Return a wing with a flap down by 25 deg on the outer half (hinge at 70 % of the chord)."""
    wing = vt.LiftingSurface(
        name="FlapWing", semi_span=4.0,
        sections=[vt.WingSection(y_frac=0.0, chord=1.0), vt.WingSection(y_frac=1.0, chord=0.8)],
    )
    wing.controls = [vt.ControlSurface("flap", eta_start=0.5, eta_end=1.0, hinge_x_c=0.7,
                                       deflection=math.radians(25.0))]
    return vt.Aircraft(name="Flapped", surfaces=[wing])


def _study_grid() -> tuple[np.ndarray, np.ndarray]:
    """Return the 6 heights [m] and 9 angles of attack [deg] of the speed studies."""
    heights = np.linspace(_H_OVER_C_MIN, _H_OVER_C_MAX, 6) * _CHORD
    alphas = np.linspace(_ALPHA_MIN_DEG, _ALPHA_MAX_DEG, 9)
    return heights, alphas


def _reference_limit(aircraft, settings, h, alpha_deg, beta_deg, ref_point, height_ref,
                     max_bank_deg=MAX_BANK_DEG, tol_deg=0.02):
    """Return the bank limit [deg] of a direct transcription of the documented search.

    It builds one ground plane per angle, as the plain reading of
    :func:`ventorum.aero.system.ground_normal` and
    :class:`ventorum.aero.system.GroundPlane` gives it, with no hoisted
    work. The search is the bisection over the two bank directions, then the
    closed-form first contact of each point height (a sinusoid of the bank
    angle), then the exact body contact.
    """
    alpha, beta = np.radians(alpha_deg), np.radians(beta_deg)
    rp = np.asarray(ref_point, dtype=float)
    gp0, probe = place_ground(aircraft, settings, h, alpha, beta, 0.0, rp, height_ref)
    pts = np.vstack([probe.all_points()] + [np.asarray(n).reshape(-1, 3)
                                           for n in (getattr(probe, "a_kink", None), getattr(probe, "b_kink", None))
                                           if n is not None and np.size(n)])
    h_rp = float(gp0.height(rp[None, :])[0])

    def plane(phi: float) -> GroundPlane:
        k = ground_normal(alpha, beta, phi)
        return GroundPlane(normal=k, offset=float(np.asarray(rp, dtype=float) @ k - h_rp))

    def margin(phi_deg: float) -> float:
        best = np.inf
        for sgn in (1.0, -1.0):
            best = min(best, float(np.min(plane(sgn * np.radians(phi_deg)).height(pts))))
        return best

    def bisect(lo: float, hi: float) -> float:
        while hi - lo > tol_deg:
            mid = 0.5 * (lo + hi)
            if margin(mid) > 0.0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    if margin(0.0) <= 0.0:
        return 0.0
    found = margin(max_bank_deg) <= 0.0
    phi = bisect(0.0, float(max_bank_deg)) if found else float(max_bank_deg)
    first = None
    for sgn in (1.0, -1.0):
        h_of = [plane(sgn * np.radians(d)).height(pts) for d in (0.0, 90.0, 37.0)]
        a = h_of[0] - h_rp
        b = h_of[1] - h_rp
        t = np.radians(37.0)
        if not np.allclose(h_rp + a * np.cos(t) + b * np.sin(t), h_of[2], rtol=1e-9, atol=1e-9):
            first = None
            break
        r = np.hypot(a, b)
        ok = r >= h_rp
        if not np.any(ok):
            continue
        delta = np.arctan2(b[ok], a[ok])
        half = np.arccos(np.clip(-h_rp / r[ok], -1.0, 1.0))
        roots = np.concatenate([delta - half, delta + half]) % (2.0 * np.pi)
        roots = np.degrees(roots[(roots > 0.0) & (roots <= np.radians(max_bank_deg))])
        if roots.size:
            cand = float(np.min(roots))
            first = cand if first is None else min(first, cand)
    if first is not None and (not found or first < phi - tol_deg):
        phi = first
    if aircraft.bodies:
        from ventorum.bodies.clearance import first_body_contact

        return first_body_contact(aircraft.bodies, h_rp, alpha, beta, rp, phi)
    return phi


def _snapshot(res) -> dict:
    """Return every grid value, total and note of a sweep result for an exact comparison."""
    snap: dict = {}
    for name in _GRID_FIELDS:
        snap[name] = np.array(getattr(res, name), dtype=float, copy=True)
    snap["strike_limit_found"] = np.array(res.strike_limit_found, copy=True)
    snap["is_strike"] = np.array(res.is_strike, copy=True)
    snap["refused"] = np.array(res.refused, copy=True)
    snap["errors"] = dict(res.errors)
    deriv = res.compute_stability_derivatives()
    snap["note"] = deriv["note"]
    snap["warnings"] = list(deriv["warnings"])
    for name in _DERIVATIVE_FIELDS:
        if name in deriv:
            snap[name] = np.array(deriv[name], dtype=float, copy=True)
    totals = []
    for result in res.results:
        if result is None or result.totals is None:
            totals.append(None)
        else:
            values = tuple(getattr(result.totals, name) for name in _TOTAL_FIELDS)
            # repr keeps NaN equal to NaN and still tells 0.0 from -0.0.
            totals.append(tuple(repr(v) if isinstance(v, float) else v for v in values)
                          + (result.phi_strike_limit, result.strike_limit_found))
    snap["totals"] = totals
    return snap


def _assert_same_snapshot(a: dict, b: dict, label: str = "") -> None:
    """Assert that two sweep snapshots agree bit for bit (strings exactly)."""
    assert a.keys() == b.keys()
    for key in a:
        if key in ("note", "warnings", "errors", "totals"):
            assert a[key] == b[key], f"{key} differs {label}"
        else:
            np.testing.assert_array_equal(a[key], b[key], err_msg=f"{key} differs {label}")


@pytest.fixture
def cpu_orders(monkeypatch):
    """Keep the sweep on the CPU so that the test does not depend on a GPU."""
    monkeypatch.setattr(ge_sweep, "_gpu_batch", lambda *args, **kwargs: None)


def _settings(n_panels: int, n_chord: int | None = None) -> vt.SolverSettings:
    return vt.SolverSettings(solver_type="vlm", n_panels=n_panels, n_chord=n_chord)


@pytest.mark.slow
def test_strike_limits_of_the_study_sweep_equal_the_reference_search(cpu_orders):
    """The 6 x 9 sweep limits equal a direct transcription of the documented search."""
    heights, alphas = _study_grid()
    aircraft = vt.Aircraft(name="Wing", surfaces=[_rect_wing()])
    settings = _settings(40)
    res = vt.GroundEffectSweep(aircraft, settings=settings, backend="serial").run_sweep(heights, alphas)
    rp = aircraft.moment_reference()
    for hi, h in enumerate(heights):
        for ai, alpha in enumerate(alphas):
            expected = _reference_limit(aircraft, settings, float(h), float(alpha), 0.0, rp, "ref")
            assert res.phi_strike_limit[hi, ai, 0] == expected, f"h={h}, alpha={alpha}"


def test_study_sweep_serial_and_parallel_orders_are_identical(cpu_orders):
    """The 6 x 9 sweep gives the same bits in serial order and in the worker pool.

    The chordwise count of the solve is fixed small to keep the test short. The
    strike search uses the clearance probe, which does not depend on it for
    this wing (no control, no mean line), so the 54 searches are those of the
    study mesh.
    """
    heights, alphas = _study_grid()
    aircraft = vt.Aircraft(name="Wing", surfaces=[_rect_wing()])
    settings = _settings(40, n_chord=2)
    serial = vt.GroundEffectSweep(aircraft, settings=settings, backend="serial")
    parallel = vt.GroundEffectSweep(aircraft, settings=settings, backend="thread", n_jobs=2)
    reference = _snapshot(serial.run_sweep(heights, alphas))
    _assert_same_snapshot(_snapshot(parallel.run_sweep(heights, alphas)), reference, "(thread pool)")


def test_body_ttail_sweep_serial_and_parallel_orders_are_identical(cpu_orders):
    """The 4 x 4 sweep of a body and T-tail aircraft gives the same bits in both orders."""
    aircraft = _ttail_body_aircraft()
    settings = _settings(12)
    heights = np.array([0.6, 1.0, 1.5, 2.2])
    alphas = np.array([0.0, 2.0, 4.0, 6.0])
    serial = vt.GroundEffectSweep(aircraft, settings=settings, backend="serial")
    parallel = vt.GroundEffectSweep(aircraft, settings=settings, backend="thread", n_jobs=2)
    reference = _snapshot(serial.run_sweep(heights, alphas, height_ref="min"))
    res = parallel.run_sweep(heights, alphas, height_ref="min")
    _assert_same_snapshot(_snapshot(res), reference)
    # The exact body contact path must equal the reference search too.
    rp = aircraft.moment_reference()
    for hi, h in enumerate(heights):
        for ai, alpha in enumerate(alphas):
            expected = _reference_limit(aircraft, settings, float(h), float(alpha), 0.0, rp, "min")
            assert res.phi_strike_limit[hi, ai, 0] == expected, f"h={h}, alpha={alpha}"


@pytest.mark.parametrize("height_ref", ["ref", "min", "qc", "te"])
def test_search_matches_the_reference_for_every_height_convention(height_ref):
    """The search of one attitude equals the reference with sideslip and each height convention."""
    aircraft = _ttail_body_aircraft()
    settings = _settings(12)
    rp = aircraft.moment_reference()
    for h, alpha, beta in ((1.0, 4.0, -3.0), (1.6, -2.0, 2.5)):
        expected = _reference_limit(aircraft, settings, h, alpha, beta, rp, height_ref)
        assert find_bank_strike_limit(aircraft, settings, h, alpha, beta, rp, height_ref) == expected


def test_shared_probe_search_equals_the_public_search():
    """The search with the probe of a sweep gives the same limit as the public search."""
    aircraft = _ttail_body_aircraft()
    settings = _settings(12)
    rp = aircraft.moment_reference()
    probe = ground_probe_lattice(aircraft, settings)
    for h, alpha, beta in ((1.0, 4.0, 0.0), (1.6, -2.0, 0.0)):
        shared = _bank_strike_limit(aircraft, settings, h, alpha, beta, rp, "min", probe=probe)
        assert shared == find_bank_strike_limit(aircraft, settings, h, alpha, beta, rp, "min")


def test_sweep_runs_the_searches_in_the_calling_thread_with_one_probe(cpu_orders, monkeypatch):
    """Every backend runs the (height, angle) searches one by one in the calling thread, with one probe.

    A search is many small numpy calls that hold the GIL, so a worker pool
    makes the search block slower. The sweep builds the clearance probe once
    and gives the same lattice to every search.
    """
    seen = []
    orig = ge_sweep._bank_strike_limit

    def spy(*args, **kwargs):
        seen.append((threading.get_ident(), kwargs.get("probe")))
        return orig(*args, **kwargs)

    monkeypatch.setattr(ge_sweep, "_bank_strike_limit", spy)
    aircraft = vt.Aircraft(name="Wing", surfaces=[_rect_wing()])
    settings = _settings(16, n_chord=2)
    for backend, n_jobs in (("serial", 1), ("thread", 2)):
        seen.clear()
        vt.GroundEffectSweep(aircraft, settings=settings, backend=backend, n_jobs=n_jobs).run_sweep(
            [0.5, 1.0], [0.0, 4.0])
        assert len(seen) == 4, backend
        assert {ident for ident, _ in seen} == {threading.get_ident()}, backend
        probe = seen[0][1]
        assert probe is not None and all(other is probe for _, other in seen), backend


def test_sweep_refuses_an_invalid_backend_before_the_searches(monkeypatch):
    """An invalid backend raises ValueError before any search or solve runs."""
    calls = []
    monkeypatch.setattr(ge_sweep, "_bank_strike_limit", lambda *args, **kwargs: calls.append(args) or 0.0)
    aircraft = vt.Aircraft(name="Wing", surfaces=[_rect_wing()])
    sweep = vt.GroundEffectSweep(aircraft, settings=_settings(16, n_chord=2), backend="pool")
    with pytest.raises(ValueError, match="backend='pool'"):
        sweep.run_sweep([0.5, 1.0], [0.0, 4.0])
    assert calls == []


@pytest.mark.parametrize("n_chord", [4, None])
@pytest.mark.filterwarnings("ignore:Deflected control with n_chord:RuntimeWarning")
def test_flapped_sweep_limits_equal_the_reference_and_the_orders_agree(cpu_orders, n_chord):
    """A flapped wing, whose probe has several chordwise panels, gives the reference limits in both orders.

    The flap hinge puts points between the leading and trailing edges, so a
    probe with one chordwise panel misses the lowest point of the strip. The
    shared probe of the sweep must be the lattice of the solve (a fixed or
    resolved count), as the reference search takes it. The test also checks
    that a one-chordwise-panel probe would give other limits for this wing,
    so that it keeps its power to find that fault.
    """
    aircraft = _flapped_aircraft()
    heights = np.array([0.6, 1.0, 1.5])
    alphas = np.array([-4.0, 0.0, 4.0, 8.0])
    serial = vt.GroundEffectSweep(aircraft, settings=_settings(12, n_chord), backend="serial")
    parallel = vt.GroundEffectSweep(aircraft, settings=_settings(12, n_chord), backend="thread", n_jobs=2)
    res = serial.run_sweep(heights, alphas)
    assert res.n_chord is not None and res.n_chord > 1
    _assert_same_snapshot(_snapshot(parallel.run_sweep(heights, alphas)), _snapshot(res), "(thread pool)")
    settings = _settings(12, res.n_chord)
    rp = aircraft.moment_reference()
    good = ground_probe_lattice(aircraft, settings)
    flat = ground_probe_lattice(aircraft, settings, chordwise=False)
    assert good.n_chord > 1 and flat.n_chord == 1
    n_flat_differs = 0
    for hi, h in enumerate(heights):
        for ai, alpha in enumerate(alphas):
            expected = _reference_limit(aircraft, settings, float(h), float(alpha), 0.0, rp, "ref")
            assert res.phi_strike_limit[hi, ai, 0] == expected, f"h={h}, alpha={alpha}"
            one_panel = _bank_strike_limit(aircraft, settings, float(h), float(alpha), 0.0, rp, "ref", probe=flat)
            n_flat_differs += one_panel != expected
    assert n_flat_differs > 0
