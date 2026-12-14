"""Regression checks for history stall limits and unresolved control gaps."""

from __future__ import annotations

import re
import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum.core import trust as tr
from ventorum.geometry import lattice as lat
from ventorum.unsteady import derivatives, response, timedomain


def _wing(airfoil=None):
    kwargs = {} if airfoil is None else {"airfoil": airfoil}
    return vt.LiftingSurface(name="wing", semi_span=3.0, sections=[
        vt.WingSection(y_frac=0.0, chord=1.0, **kwargs),
        vt.WingSection(y_frac=1.0, chord=1.0, **kwargs),
    ])


def _settings(n_panels=8):
    return vt.SolverSettings(solver_type="vlm", n_panels=n_panels, n_chord=8,
                             spacing="cosine", chord_spacing="uniform")


def _run(kind, amplitude, airfoil=None, *, alpha_deg=5.0, length=2.0, n_steps=16):
    wing = _wing(airfoil)
    condition = vt.FlightCondition(V_inf=20.0, alpha=np.radians(alpha_deg))
    case = {"gust": vt.one_minus_cosine(amplitude, length=length)}
    kwargs = dict(n_steps=n_steps, dt=0.0125)
    if kind.startswith("free_flight"):
        kwargs.update(mass=1000.0, inertia=np.eye(3) * 1000.0, gravity=0.0)
        case["dofs"] = ("z",)
    if kind.endswith("batch"):
        return getattr(vt, kind)(wing, condition, _settings(), cases=[case], n_jobs=1, **kwargs)[0]
    return getattr(vt, kind)(wing, condition, _settings(), **case, **kwargs)


def _pressure_lag(cn, speed, dt):
    """Apply the Leishman and Beddoes (1989) pressure lag for unit chord [m]."""
    lagged = cn.copy()
    deficiency = np.zeros_like(cn[0])
    for i in range(1, len(cn)):
        ds = dt * (speed[i] + speed[i - 1])
        deficiency = (deficiency * np.exp(-ds / 1.7)
                      + (cn[i] - cn[i - 1]) * np.exp(-ds / 3.4))
        lagged[i] -= deficiency
    return lagged


@pytest.mark.parametrize("alpha_deg", [0.0, 5.0])
@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_short_gust_stays_below_lagged_stall(monkeypatch, device, alpha_deg):
    from ventorum import gpu

    if device == "gpu" and not gpu.available():
        pytest.skip("CUDA is not available")
    saved = gpu.get_device(), gpu._precision
    measured = {}
    builder = response._build_unsteady_trust

    def capture(base, **kwargs):
        measured["lagged"] = kwargs["strip_cl"]
        return builder(base, **kwargs)

    monkeypatch.setattr(response, "_build_unsteady_trust", capture)
    try:
        gpu.set_device(device)
        gpu.set_precision("float64")
        result = _run("time_response", 12.0, alpha_deg=alpha_deg, n_steps=24)
    finally:
        gpu.release()
        gpu.set_device(saved[0])
        gpu.set_precision(saved[1])
    assert result.device == device
    assert np.max(result.strip_cl) > 1.55
    if alpha_deg == 0.0:
        # At zero incidence the strip normal is the lift axis. The gust
        # reaches the quarter chord after it travels 0.25 m.
        xi = np.clip(20.0 * result.time - 0.25, 0.0, 2.0)
        speed = np.hypot(20.0, 6.0 * (1.0 - np.cos(np.pi * xi)))
        cn = result.strip_cl * (20.0 / speed[:, None])**2
        expected = _pressure_lag(cn, speed, 0.0125)
        np.testing.assert_allclose(measured["lagged"], expected, rtol=1e-12, atol=1e-14)
    # Both lagged peaks stay below the fixed approach limits of the linear section.
    assert np.max(np.abs(measured["lagged"])) < 1.20
    assert np.max(np.abs(measured["lagged"])) / (2 * np.pi) < np.radians(12.0)
    assert result.trust.factors["stall_proximity"] == 0.0
    assert result.trust.rating == "HIGH"
    assert any("strip_cl" in note and "lagged" in note for note in result.trust_notes)


@pytest.mark.parametrize("kind", ["time_response", "time_response_batch", "free_flight", "free_flight_batch"])
def test_strong_history_stall_and_weak_history_parity(monkeypatch, kind):
    # A longer gust crosses the limit after the pressure lag. Record only
    # the last normal force [N] and speed [m/s] at each accepted step.
    samples = {}
    record_stall = timedomain._TimeDomainStepper._record_stall

    def record(self, normal_force, speed):
        samples[self.step] = (normal_force / (0.5 * self.rho * self.strip_area * speed**2), speed.copy())
        record_stall(self, normal_force, speed)

    with monkeypatch.context() as patch:
        patch.setattr(timedomain._TimeDomainStepper, "_record_stall", record)
        strong = _run(kind, 12.0, length=4.0)
    cn, speed = np.array([samples[i] for i in range(len(strong.time))]).transpose(1, 0, 2)
    local = dict(enumerate(_pressure_lag(cn, speed, 0.0125)))
    weak = _run(kind, 0.05)
    assert np.max(np.abs(strong.strip_cl)) > 1.55
    assert strong.trust.rating != "HIGH"
    load_peak = np.unravel_index(np.argmax(np.abs(strong.strip_cl)), strong.strip_cl.shape)[0]
    peak_step = max(local, key=lambda i: np.max(np.abs(local[i])))
    peak_cl = np.max(np.abs(local[peak_step]))
    assert peak_step != load_peak
    assert peak_cl > 1.55
    assert any(f"peak section Cl={peak_cl:.2f}" in note for note in strong.trust.warnings)
    assert any("Severe stall risk" in note and f"t = {strong.time[peak_step]:.6g} s" in note
               for note in strong.trust.warnings)
    old_builder = derivatives._build_unsteady_trust

    def mean_only(base_trust, **kwargs):
        return old_builder(base_trust, **{k: kwargs[k] for k in
                           ("n_chord", "dx_te_ratio", "k_values", "wake_chords")})

    monkeypatch.setattr(response, "_build_unsteady_trust", mean_only)
    from ventorum.unsteady import flight
    monkeypatch.setattr(flight, "_build_unsteady_trust", mean_only)
    old_weak = _run(kind, 0.05)
    old_strong = _run(kind, 12.0, length=4.0)
    assert weak.trust == old_weak.trust
    assert weak.trust_notes == old_weak.trust_notes
    for key in ("CL", "CD", "CY", "Cl", "Cm", "Cn", "strip_cl"):
        assert getattr(strong, key).tobytes() == getattr(old_strong, key).tobytes()
    assert strong.base.totals == old_strong.base.totals


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_history_uses_both_polar_stall_limits(sign):
    alpha = np.radians(np.arange(-25.0, 26.0))
    stall = np.radians(10.0)
    cl = np.sign(alpha) * np.where(np.abs(alpha) <= stall, 2 * np.pi * np.abs(alpha),
                                  2 * np.pi * stall - 1.5 * (np.abs(alpha) - stall))
    polar = vt.TabulatedAirfoil(alpha=alpha, Cl_data=cl, Cd_data=np.full_like(alpha, 0.01))
    if sign < 0:
        # At positive incidence the negative gust exceeds the polar limit
        # only in the force history. The lagged load approaches the limit.
        opposed = _run("time_response", -12.0, polar, length=4.0)
        assert np.max(-opposed.strip_cl) > np.max(cl)
        assert any("strip_cl" in note and "lagged" in note for note in opposed.trust_notes)
        assert 0.0 < opposed.trust.factors["stall_proximity"] < 0.5
        assert any("Approaching section stall" in note for note in opposed.trust.warnings)
        assert not any("past the stall of their polar" in note for note in opposed.trust.warnings)
    # Mirror both the gust and the incidence to cross each polar limit.
    result = _run("time_response", sign * 12.0, polar, alpha_deg=sign * 5.0, length=4.0)
    assert np.max(sign * result.strip_cl) > np.max(cl)
    assert result.trust.factors["stall_proximity"] >= 0.5
    assert any("past the stall of their polar" in note and "t = " in note
               for note in result.trust.warnings)


def test_indicial_uses_actual_loads_before_step_normalization():
    condition = vt.FlightCondition(V_inf=20.0)
    small = vt.indicial_response(_wing(), condition, _settings(), kind="alpha", s_end=2.0)
    early = vt.indicial_response(_wing(), condition, _settings(), kind="alpha", s_end=2.0, amplitude=0.5)
    assert 0.0 < early.trust.factors["stall_proximity"] < 0.5
    large = vt.indicial_response(_wing(), condition, _settings(), kind="alpha", s_end=4.0, amplitude=0.5)
    np.testing.assert_array_equal(early.strip_cl, large.strip_cl[:early.time.size])
    assert np.max(np.abs(small.strip_cl)) > 1.55
    assert small.trust.factors["stall_proximity"] == 0.0
    assert large.trust.factors["stall_proximity"] >= 0.5
    assert any("stall" in note and "t = " in note for note in large.trust.warnings)


def test_missing_strip_history_keeps_trust_and_adds_one_note():
    base = vt.TrustScore()
    result, notes = derivatives._build_unsteady_trust(
        base, n_chord=8, dx_te_ratio=np.ones(2), k_values=np.zeros(1), wake_chords=5.0,
        history_time=np.array([0.0, 0.1]), strip_cl=None,
    )
    assert result.score == base.score
    assert result.rating == base.rating
    assert len([note for note in notes if "history was not checked" in note]) == 1
    assert base.warnings == []


def test_effective_angle_history_uses_steady_rules():
    cl = np.array([[0.1, 0.2], [0.2, 0.3]])
    angles = np.radians([[0.0, 0.0], [18.0, 0.0]])
    expected = tr.evaluate_aerodynamic_trust(
        AR=6.0, CL=0.2, solver_type="vlm", n_chord=8, n_panels=8,
        spanwise_stats={"max_local_cl": 0.3, "max_alpha_eff_deg": 18.0, "sign_change_run": 0},
    )
    actual, notes = derivatives._build_unsteady_trust(
        vt.TrustScore(), n_chord=8, dx_te_ratio=np.ones(2), k_values=np.zeros(1), wake_chords=5.0,
        history_time=np.array([0.0, 0.1]), strip_cl=cl, alpha_eff=angles,
        airfoils=[vt.LinearAirfoil(), vt.LinearAirfoil()],
    )
    assert actual.factors["stall_proximity"] == expected.factors["stall_proximity"]
    assert any("alpha_eff=18.0 deg" in note and "t = 0.1 s" in note for note in notes)


def test_angle_only_stall_note_survives_equal_zero_penalties():
    actual, notes = derivatives._build_unsteady_trust(
        vt.TrustScore(), n_chord=8, dx_te_ratio=np.ones(1), k_values=np.zeros(1), wake_chords=5.0,
        history_time=np.array([0.0, 0.1]), strip_cl=np.array([[0.4], [0.2]]),
        alpha_eff=np.radians([[0.0], [13.0]]), airfoils=[vt.LinearAirfoil()],
    )
    assert actual.score == 1.0
    assert any("Approaching section stall" in note and "t = 0.1 s" in note for note in notes)


def _gap_aircraft():
    wing = vt.LiftingSurface(name="wing", semi_span=5.5, sections=[
        vt.WingSection(y_frac=y / 5.5, chord=c, twist=np.radians(t), x_le=(1.63 - c) / 4,
                       z_le=y * np.tan(np.radians(1.7)), shape="2412")
        for y, c, t in [(0.0, 1.63, 1.5), (2.6, 1.63, 1.5), (5.5, 1.13, -1.5)]
    ], controls=[
        vt.ControlSurface(name="flap", eta_start=0.0, eta_end=0.55, hinge_x_c=0.70,
                          deflection=np.radians(1.0)),
        vt.ControlSurface(name="aileron", eta_start=0.60, eta_end=1.0, hinge_x_c=0.75, symmetric=False),
    ])
    return vt.Aircraft(surfaces=[wing])


def test_collapsed_gap_note_recommends_a_resolved_mesh_without_changing_loads(monkeypatch):
    aircraft = _gap_aircraft()
    settings = _settings(12)
    settings.n_chord = 16
    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter("always")
        lattice = lat.build_lattice(aircraft, settings, n_chord=settings.n_chord)
    notes = [note for note in lattice.mesh_warnings if "control gap" in note.lower()]
    assert len(notes) == 1
    note = notes[0]
    assert "flap" in note and "aileron" in note
    assert "0.05" in note and "0.275 m" in note
    assert any(str(w.message) == note and w.category is RuntimeWarning for w in emitted)
    count = int(re.search(r"n_panels\s*=\s*(\d+)", note).group(1))
    refined = settings.clone()
    refined.n_panels = count
    resolved = lat.build_lattice(aircraft, refined, n_chord=refined.n_chord)
    assert not any("control gap" in note.lower() for note in resolved.mesh_warnings)
    info = {row["name"]: row for row in resolved.control_info}
    assert info["flap"]["eta_end_eff"] < info["aileron"]["eta_start_eff"]
    edges, _ = lat._surface_eta(aircraft.surfaces[0], count, "cosine")
    assert np.any((edges > 0.55) & (edges < 0.60))
    condition = vt.FlightCondition(V_inf=55.0, alpha=np.radians(4.0))
    from ventorum.solvers.factory import make_solver
    solver = make_solver("vlm")
    aircraft.compute_reference_values()

    def solve(mesh):
        return solver.solve_lattice(mesh, condition, settings, aircraft.S_ref, aircraft.b_ref,
                                    aircraft.c_ref, ref_point=aircraft.moment_reference())

    actual = solve(lattice)
    monkeypatch.setattr(lat, "_collapsed_control_gap_notes", lambda *args: [])
    original = solve(lat.build_lattice(aircraft, settings, n_chord=settings.n_chord))
    for key in ("CL", "CDi", "CDp", "CD_total", "CY", "Cl", "Cm", "Cn"):
        if getattr(original.totals, key) is None:
            assert getattr(actual.totals, key) is None
        else:
            assert float(getattr(actual.totals, key)).hex() == float(getattr(original.totals, key)).hex()
    assert actual.totals.trust.score == original.totals.trust.score
    assert actual.totals.trust.rating == original.totals.trust.rating
    for new, old in zip(actual.spanwise, original.spanwise, strict=True):
        assert new.Cl.tobytes() == old.Cl.tobytes()
        assert new.gamma.tobytes() == old.gamma.tobytes()
