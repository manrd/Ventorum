# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""The Fourier spanwise stations are cached with the Fourier system.

The stations depend only on the system (span, collocation and quadrature
angles, section data), not on the angle of attack. Passing the cached dict to
the result must give the same bits as recomputing it, and a geometry change
must give new stations.
"""

from __future__ import annotations

import dataclasses

import numpy as np

import ventorum as vt
from ventorum.solvers import fourier


def _wing(chord=1.0, semi_span=4.0):
    return vt.LiftingSurface(
        name="wing", semi_span=semi_span,
        sections=[vt.WingSection(y_frac=0.0, chord=chord), vt.WingSection(y_frac=1.0, chord=chord)])


def _prepare(wing, alpha=0.05, n_panels=16):
    solver = vt.FourierSolver()
    cond = vt.FlightCondition(V_inf=30.0, alpha=alpha)
    settings = vt.SolverSettings(solver_type="fourier", n_panels=n_panels)
    return solver, cond, solver._prepare(vt.Aircraft(surfaces=[wing]), cond, settings)


def _assert_result_equal(a, b):
    sa, sb = a.spanwise[0], b.spanwise[0]
    for f in dataclasses.fields(sa):
        va, vb = getattr(sa, f.name), getattr(sb, f.name)
        if isinstance(va, np.ndarray):
            assert np.array_equal(va, vb), f.name
        else:
            assert va == vb, f.name
    ta, tb = a.totals, b.totals
    for name in ("CL", "CDi", "CDp", "CD_total", "e", "AR", "Cm", "Cl", "Cn"):
        assert getattr(ta, name) == getattr(tb, name), name
    assert ta.trust.score == tb.trust.score
    assert ta.trust.rating == tb.trust.rating
    assert ta.trust.warnings == tb.trust.warnings


def test_cached_stations_give_the_same_result_as_recomputed_ones():
    solver, cond, prepared = _prepare(_wing())
    stations = prepared[-1]
    (aircraft, surf, N, b, theta, st, mu, n_idx, lhs, theta_q, q_data,
     sin_n, sin_n_q) = prepared[:-1]
    rhs = mu * (cond.alpha + st["twist"] - st["alpha_L0"])
    A = np.linalg.solve(lhs, rhs)
    args = (aircraft, surf, N, b, theta, st, mu, n_idx, A, theta_q, q_data, sin_n, sin_n_q,
            cond.alpha, cond)
    cached = solver._result(*args, stations=stations)
    recomputed = solver._result(*args, stations=None)
    _assert_result_equal(cached, recomputed)


def test_cached_stations_are_the_stations_of_the_system():
    _solver, _cond, prepared = _prepare(_wing())
    b, theta, st, theta_q, sin_n = prepared[3], prepared[4], prepared[5], prepared[9], prepared[11]
    stations = prepared[-1]
    expected = fourier._station_data(b, theta, st, sin_n, theta_q)
    assert stations.keys() == expected.keys()
    for key, value in expected.items():
        if isinstance(value, np.ndarray):
            assert np.array_equal(stations[key], value), key
            assert not stations[key].flags.writeable, key  # shared by every solve
        else:
            assert stations[key] == value, key


def test_solve_and_sweep_of_one_angle_agree():
    wing = _wing()
    cond = vt.FlightCondition(V_inf=30.0, alpha=0.05)
    settings = vt.SolverSettings(solver_type="fourier", n_panels=16)
    one = vt.FourierSolver().solve(vt.Aircraft(surfaces=[wing]), cond, settings)
    sweep = vt.FourierSolver().solve_sweep(vt.Aircraft(surfaces=[wing]), cond, settings,
                                          np.array([cond.alpha]))
    _assert_result_equal(one, sweep[0])


def test_the_stations_follow_an_in_place_geometry_change():
    wing = _wing()
    cond = vt.FlightCondition(V_inf=30.0, alpha=0.05)
    settings = vt.SolverSettings(solver_type="fourier", n_panels=16)
    solver = vt.FourierSolver()
    first = solver.solve(vt.Aircraft(surfaces=[wing]), cond, settings)
    for sec in wing.sections:
        sec.chord *= 2.0
    second = solver.solve(vt.Aircraft(surfaces=[wing]), cond, settings)
    assert np.array_equal(second.spanwise[0].chord, 2.0 * first.spanwise[0].chord)
    assert second.totals.CL != first.totals.CL


def test_the_stations_follow_a_replaced_surface():
    wing = _wing()
    cond = vt.FlightCondition(V_inf=30.0, alpha=0.05)
    settings = vt.SolverSettings(solver_type="fourier", n_panels=16)
    solver = vt.FourierSolver()
    first = solver.solve(vt.Aircraft(surfaces=[wing]), cond, settings)
    wider = dataclasses.replace(wing, semi_span=2.0 * wing.semi_span)
    second = solver.solve(vt.Aircraft(surfaces=[wider]), cond, settings)
    assert np.array_equal(second.spanwise[0].y, 2.0 * first.spanwise[0].y)
    assert np.array_equal(second.spanwise[0].chord, first.spanwise[0].chord)
    assert second.totals.CL != first.totals.CL
