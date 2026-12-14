"""Viscous input propagation, indicial subtraction and free-flight coupling."""

import re

import numpy as np
import pytest

import ventorum as vt
from ventorum.core.errors import InputError
from ventorum.core.trust import NOT_CONVERGED_PENALTY
from ventorum.unsteady import dynamic_stall
from ventorum.unsteady.derivatives import _build_unsteady_trust
from ventorum.unsteady.dynamic_stall import GomanKhrabrov
from ventorum.unsteady.gusts import one_minus_cosine
from ventorum.unsteady.response import _add_viscous_notes

_BODY = dict(mass=500.0, inertia=np.diag([100.0, 150.0, 200.0]))
_LOADS = ("CL", "CD", "CY", "Cl", "Cm", "Cn", "strip_cl")


def _case(alpha_deg=5.0):
    """Return a flat wing of unit chord [m] and a uniform lattice."""
    wing = vt.LiftingSurface(
        name="wing", semi_span=4.0,
        sections=[vt.WingSection(y, 1.0) for y in (0.0, 1.0)],
    )
    cond = vt.FlightCondition(V_inf=20.0, alpha=np.deg2rad(alpha_deg))
    settings = vt.SolverSettings(n_panels=4, n_chord=2, spacing="uniform", chord_spacing="uniform")
    return wing, cond, settings


def _polar():
    """Return a polar with a lift peak at 9 deg and a mild adverse slope."""
    angle = np.deg2rad(np.arange(-35.0, 36.0))
    stall = np.deg2rad(9.0)
    cl = np.where(angle <= stall, 5.6 * angle, 5.6 * stall - 0.7 * (angle - stall))
    return vt.TabulatedAirfoil(
        alpha=angle, Cl_data=cl, Cd_data=0.013 + 0.08 * angle**2, Cm_data=-0.023 + 0.03 * angle,
    )


@pytest.mark.parametrize(("solve", "options"), [
    (vt.time_response, dict(n_steps=3, store="strengths")),
    (vt.free_flight, dict(**_BODY, dofs=("z",), n_steps=3, store="strengths")),
    (vt.indicial_response, dict(kind="alpha", s_end=3.0)),
    (vt.time_response_batch, dict(n_steps=3, cases=[{}], n_jobs=1)),
    (vt.free_flight_batch, dict(**_BODY, n_steps=3, cases=[{"dofs": ()}], n_jobs=1)),
])
def test_default_bits_and_panel_refusal(solve, options):
    """Keep the old payload when both inputs are None. Refuse them for panels."""
    wing, cond, settings = _case()
    before = solve(wing, cond, settings, **options)
    after = solve(wing, cond, settings, **options, polars=None, dynamic_stall=None)
    if isinstance(before, list):
        before, after = before[0], after[0]
    assert after.to_dict() == before.to_dict()
    panel = vt.SolverSettings(solver_type="panel3d")
    with pytest.raises(InputError, match="polars"):
        solve(wing, cond, panel, **options, polars=_polar())
    with pytest.raises(InputError, match="polars"):
        solve(wing, cond, settings, **options, dynamic_stall=GomanKhrabrov())
    with pytest.raises(InputError, match="GomanKhrabrov"):
        solve(wing, cond, settings, **options, polars=_polar(), dynamic_stall=True)


def test_profile_drag_is_counted_once_with_polars():
    """Apply only the supplied polar drag to the march at zero lift."""
    args = _case(0.0)
    for section in args[0].sections:
        section.airfoil = vt.LinearAirfoil(Cd0=0.025)
    kw = dict(**_BODY, dofs=(), n_steps=2, polars=vt.LinearAirfoil(Cd0=0.017))
    on = vt.free_flight(*args, **kw, profile_drag=True)
    off = vt.free_flight(*args, **kw)
    np.testing.assert_allclose(on.CD, 0.017, rtol=1e-12, atol=1e-14)
    np.testing.assert_array_equal(on.CD, off.CD)
    assert sum("steady imbalance excludes" in note for note in on.notes) == 1


def test_post_stall_trust_distinguishes_the_steady_reference():
    """Retain the stall penalty when a section passes its static peak [rad]."""
    base = vt.TrustScore(warnings=["Base warning."], recommendations=["Base advice."])
    kw = dict(
        n_chord=8, dx_te_ratio=np.ones(1), k_values=np.zeros(1), wake_chords=50.0,
        history_time=np.array([0.0]), strip_cl=np.array([[0.7]]), airfoils=[_polar()],
        alpha_eff=np.deg2rad([[12.0]]),
    )
    reference, _ = _build_unsteady_trust(base, **kw)
    trust, notes = _build_unsteady_trust(base, **kw, viscous=True)
    assert trust.factors["stall_proximity"] == reference.factors["stall_proximity"] >= 0.5
    assert any("viscous coupling" in note for note in notes)
    assert not any("linear part" in note for note in notes)
    assert trust.warnings[0] == "Uncorrected steady reference. Base warning."
    assert trust.recommendations == ["Uncorrected steady reference. Base advice."]
    assert base.warnings == ["Base warning."]
    assert base.recommendations == ["Base advice."]


def test_strip_non_convergence_lowers_trust_once(monkeypatch):
    """Apply the steady non-convergence penalty [-] to a strip solve that did not converge."""
    args = _case(12.0)
    kw = dict(n_steps=3, polars=_polar(), dynamic_stall=GomanKhrabrov(), initial_wake="steady")
    reference = vt.time_response(*args, **kw)
    report = dynamic_stall._StripCoupling.report

    def failed(self, last, ground, gpu):
        return [*report(self, last, ground, gpu), f"{dynamic_stall.NOT_CONVERGED_NOTE} Peak residual is 0.01."]

    monkeypatch.setattr(dynamic_stall._StripCoupling, "report", failed)
    result = vt.time_response(*args, **kw)
    old, new = reference.trust, result.trust
    assert new.factors["numerical"] == pytest.approx(old.factors["numerical"] + NOT_CONVERGED_PENALTY, abs=1e-15)
    assert new.score <= max(0.0, 1.0 - sum(v for k, v in new.factors.items() if k != "error_model")) + 1e-15
    assert new.score < old.score
    assert new.rating in ("LOW", "UNRELIABLE")
    assert any(note.startswith(dynamic_stall.NOT_CONVERGED_NOTE) for note in new.warnings)

    # A trust score that already has the penalty does not get it again.
    trust = vt.TrustScore(score=0.4, rating="LOW", factors={"numerical": NOT_CONVERGED_PENALTY},
                          warnings=["Solver did not converge to the specified tolerance."])
    _add_viscous_notes(trust, [], [dynamic_stall.NOT_CONVERGED_NOTE])
    assert trust.factors["numerical"] == NOT_CONVERGED_PENALTY
    assert trust.score == 0.4


@pytest.mark.parametrize("free", [False, True])
def test_viscous_batches_use_private_strip_histories(free):
    """Match single calls in both orders of the pitch perturbation."""
    args = _case(12.0)
    solve, batch = vt.time_response, vt.time_response_batch
    shared = dict(n_steps=4, store="strengths", polars={"wing": _polar()}, dynamic_stall=GomanKhrabrov())
    cases = [dict(motion={"pitch": np.linspace(0.0, sign * 0.04, 5)}, initial_wake="steady") for sign in (1, -1)]
    if free:
        solve, batch = vt.free_flight, vt.free_flight_batch
        shared.update(_BODY)
        for case in cases:
            case["dofs"] = ()
    results = batch(*args, cases=cases, n_jobs=1, **shared)
    for result, case in zip(results, cases, strict=True):
        single = solve(*args, **case, **shared)
        assert result.to_dict() == single.to_dict()
        assert any("uncalibrated" in note.lower() for note in result.trust_notes)
        assert all(note in result.trust.warnings for note in result.trust_notes if "uncalibrated" in note.lower())
    assert np.max(np.abs(results[0].gamma_wake - results[1].gamma_wake)) > 0.0


def test_indicial_subtracts_viscous_mean_even_at_zero_lift():
    """Remove the mean profile force and moment before division by the step [rad]."""
    args = _case(0.0)
    amp = 1.0e-4
    kw = dict(polars=_polar(), dynamic_stall=GomanKhrabrov())
    step = vt.indicial_response(*args, kind="alpha", amplitude=amp, s_end=3.0, **kw)

    def onset(points, t):
        return np.broadcast_to([0.0, 0.0, amp * args[1].V_inf], points.shape).copy()

    mean = vt.time_response(*args, n_steps=step.n_steps, **kw)
    perturbed = vt.time_response(*args, n_steps=step.n_steps, gust=onset, **kw)
    assert np.all(mean.CD > 0.0)
    assert any("uncalibrated" in note.lower() for note in step.trust_notes)
    for key in _LOADS:
        expected = (getattr(perturbed, key) - getattr(mean, key)) / amp
        np.testing.assert_array_equal(getattr(step, key), expected)


def test_free_flight_attached_identity():
    """Check the coupled motion and circulation with a linear thin-airfoil polar."""
    args = _case()
    kw = dict(**_BODY, dofs=("z", "pitch"), n_steps=5, store="strengths", initial_wake="steady")
    ref = vt.free_flight(*args, **kw)
    run = vt.free_flight(*args, **kw, polars=vt.LinearAirfoil(), dynamic_stall=GomanKhrabrov())
    for name in (*_LOADS, "z", "pitch", "z_dot", "pitch_dot", "gamma_bound", "gamma_wake"):
        np.testing.assert_allclose(getattr(run, name), getattr(ref, name), atol=1e-10, rtol=0)


@pytest.mark.slow
def test_free_flight_gust_past_stall():
    """Cross the static lift peak under a smooth gust without load chatter."""
    args = _case()
    kw = dict(**_BODY, polars=_polar(), dynamic_stall=GomanKhrabrov(), initial_wake="steady")
    trim = vt.free_flight(*args, **kw, dofs=(), n_steps=1)
    thrust = -trim.steady_force_imbalance_body, -trim.steady_moment_imbalance_body
    run = vt.free_flight(
        *args, **kw, dofs=("z",), n_steps=50, gust=one_minus_cosine(4.5, 18.0),
        thrust=lambda t: thrust, coupling_tol=1e-10, max_subiterations=20,
    )
    notes = " ".join(run.trust_notes).lower()
    assert re.search(r"\b[1-9]\d* stalled strips|stalled strips\D{0,4}[1-9]", notes)
    assert "peak dynamic overshoot" in notes
    assert "viscous coupling" in notes
    assert "did not converge" not in notes
    assert run.trust.factors["stall_proximity"] >= 0.5
    assert run.n_steps == 50
    assert np.max(run.residuals) <= 1e-10
    assert np.max(run.subiterations) <= 20
    assert np.max(run.z) > 0.0
    # Four successive alternating increments indicate a grid-scale oscillation.
    increments = np.diff(run.CL)
    turns = increments[:-1] * increments[1:] < 0
    assert not np.any(turns[2:] & turns[1:-1] & turns[:-2])
