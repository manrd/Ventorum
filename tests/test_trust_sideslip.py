"""Check the steady sideslip rule and the trust of the stepped cases."""

import math

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.core.errors import ValidityError
from ventorum.core.trust import evaluate_aerodynamic_trust


def _condition(beta, h=None):
    """Return a condition at sideslip beta [rad] and height h [m]."""
    return vt.FlightCondition(V_inf=30.0, alpha=math.radians(4), beta=beta, h=h)


def _trust(beta, solver="vlm", **kwargs):
    return evaluate_aerodynamic_trust(
        AR=8.0, CL=0.32, CDi=0.004, n_panels=24, n_chord=10, solver_type=solver,
        condition=None if beta is None else _condition(beta), **kwargs,
    )


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("degrees, penalties", [
    (5, (0.0, 0.0, 0.20)), (10, (0.20, 0.20, 0.40)), (20, (0.40,) * 3),
    (35, (0.40,) * 3), (60, (0.40,) * 3), (86, (0.40,) * 3), (360, (0.40,) * 3),
])
def test_exact_sideslip_limits(sign, degrees, penalties):
    edge = math.radians(degrees)
    angles = (math.nextafter(edge, 0.0), edge, math.nextafter(edge, math.inf))
    for angle, penalty in zip(angles, penalties, strict=True):
        trust = _trust(sign * angle)
        assert trust.factors["sideslip"] == penalty
        assert trust.score == 1.0 - penalty
        assert trust.rating == {0: "HIGH", 0.2: "MODERATE", 0.4: "LOW"}[penalty]
        assert sum("uncalibrated" in w for w in trust.warnings) == 1
        assert any(f"beta {sign * degrees} deg" in w for w in trust.warnings)
        interval = {
            0.0: "0 < |beta| <= 5 deg",
            0.2: "5 < |beta| <= 10 deg",
            0.4: "|beta| > 10 deg",
        }[penalty]
        assert any(interval in w and "uncalibrated" in w for w in trust.warnings)
        if penalty:
            assert any(f"score is at most {1 - penalty:.2f}" in w for w in trust.warnings)
        assert not any("UNRELIABLE" in w for w in trust.warnings)


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("degrees, interval", [
    (5.001, "5 < |beta| <= 10 deg"),
    (10.01, "|beta| > 10 deg"),
    (19.99, "|beta| > 10 deg"),
    (20.01, "|beta| > 10 deg"),
])
def test_sideslip_warning_near_a_step(sign, degrees, interval):
    trust = _trust(math.radians(sign * degrees))
    assert any(f"beta {sign * degrees} deg" in w and interval in w for w in trust.warnings)


@pytest.mark.parametrize("beta", [None, 0.0, -0.0, math.nan, math.inf])
def test_no_sideslip_evidence(beta):
    trust = _trust(beta)
    assert "sideslip" not in trust.factors
    assert trust.warnings == [] and trust.score == 1.0


@pytest.mark.parametrize("solver, message", [
    ("linear", "wrong sign"), ("nonlinear", "wrong sign"), ("viscous_llt", "wrong sign"),
    ("vlm", "wake direction"), ("viscous_vlm", "wake direction"),
    ("panel3d", "body x"), ("viscous_panel3d", "body x"),
])
def test_small_sideslip_qualifies_lateral_loads(solver, message):
    small = _trust(-1e-6, solver)
    assert small.score == _trust(0, solver).score
    assert any(message in w and "CY" in w and "Cl" in w and "Cn" in w for w in small.warnings)
    ground = _trust(math.radians(10), solver, h_over_c=0.168)
    assert any("ground effect" in w and "bank" in w for w in ground.warnings)
    assert all("body x" not in w for w in ground.warnings)
    assert ground.factors["ground_proximity"] == 0.2
    assert ground.factors["sideslip"] == 0.2
    assert ground.score <= 0.6


@pytest.mark.parametrize("extra", [
    dict(h_over_c=0.168), dict(h_over_c=0.08, converged=False),
    dict(post_stall_branch=True), dict(CY=0.0, CY_farfield=0.0, Cn_stability=0.002, Cn_trefftz=0.0),
    dict(spanwise_stats=dict(max_local_cl=1.9, max_alpha_eff_deg=18.0, sign_change_run=0)),
    dict(polar=dict(all_with_stall=False, n_past_stall=0, stall_ratio=0.0,
                    n_out_of_table=1, n_strips=24, max_excess_deg=1.0)),
])
def test_sideslip_adds_once_to_existing_penalties(extra):
    base = _trust(0, **extra)
    side = _trust(math.radians(20), **extra)
    assert {k: v for k, v in side.factors.items() if k != "sideslip"} == base.factors
    cap = 1 - min(1, sum(v for k, v in base.factors.items() if k != "error_model") + 0.40)
    assert side.score == min(base.score, cap)
    assert sum("uncalibrated" in w for w in side.warnings) == 1
    assert any("uncalibrated" in w and "score is at most 0.60" in w and "UNRELIABLE" not in w
               for w in side.warnings)
    if "Cn_trefftz" in extra:
        assert any(w.startswith("Near field") for w in side.warnings)


def test_coarse_mesh_keeps_the_lower_model_score():
    def score(beta):
        return evaluate_aerodynamic_trust(
            AR=8.0, condition=_condition(math.radians(beta)), solver_type="vlm",
            n_panels=2, n_chord=1, taper=0.4, max_sweep_rad=math.radians(40),
        )

    base = score(0)
    assert base.score < 0.8
    assert score(8).score == base.score


def test_low_aspect_ratio_keeps_its_own_penalty():
    trust = evaluate_aerodynamic_trust(
        AR=1.5, solver_type="vlm", n_panels=24, n_chord=10,
        condition=vt.FlightCondition(V_inf=30.0, alpha=math.radians(11), beta=math.radians(8)),
    )
    assert trust.factors["side_edge_vortex"] == 0.25
    assert trust.factors["sideslip"] == 0.2
    assert trust.score == 1.0 - 0.45


def _wing():
    wing = vt.LiftingSurface(name="wing", semi_span=4.0, sections=[
        vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0),
    ])
    return vt.Aircraft(surfaces=[wing], ref_point=np.array([0.25, 0.0, 0.0]))


def test_large_sideslip_below_the_near_far_floors():
    st = vt.SolverSettings(solver_type="vlm", n_panels=24, n_chord=10, spacing="cosine")
    trust = vt.analyze(_wing(), _condition(math.radians(86)), st).totals.trust
    assert not any(w.startswith("Near field") for w in trust.warnings)
    assert trust.rating == "LOW"
    assert trust.score == 0.60
    assert any("uncalibrated" in w for w in trust.warnings)


def test_sideslip_step_across_the_limit():
    st = vt.SolverSettings(solver_type="vlm", n_panels=16, n_chord=8)
    result = vt.static_derivatives(_wing(), _condition(math.radians(5)), st)
    assert result.stepped_trust_min["case"] == "beta +"
    assert result.stepped_trust_min["score"] == 0.8
    assert result.base.totals.trust.score > result.stepped_trust_min["score"]


def test_sideslip_does_not_extend_solver_support():
    with pytest.raises(ValidityError, match="sideslip"):
        vt.analyze(_wing(), _condition(0.1), vt.SolverSettings(solver_type="fourier"))
    with pytest.raises(ValidityError, match="h_min/c"):
        vt.analyze(_wing(), _condition(0.1, 0.55), vt.SolverSettings(solver_type="linear"))


def test_ground_wake_override_keeps_the_sideslip_warning():
    st = vt.SolverSettings(solver_type="vlm", n_panels=12, n_chord=6, wake_alignment="body")
    with pytest.warns(RuntimeWarning, match="wake_alignment"):
        result = vt.analyze(_wing(), _condition(math.radians(10), 0.55), st)
    trust = result.totals.trust
    assert trust.factors["sideslip"] == 0.2
    assert any("free stream" in w and "bank" in w for w in trust.warnings)


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=[pytest.mark.gpu, pytest.mark.slow])])
@pytest.mark.parametrize("wake", ["freestream", "body"])
def test_mixed_sideslip_batch(device, wake):
    if device == "gpu" and not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    old = gpu.get_device()
    try:
        gpu.set_device(device)
        solver = vt.VortexLatticeSolver()
        st = vt.SolverSettings(solver_type="vlm", n_panels=12, n_chord=6, wake_alignment=wake)
        ac = _wing()
        ac.compute_reference_values()
        conditions = [_condition(math.radians(b)) for b in (0, 4, -8, 15, -20, 35)]
        lattice = solver.build(ac, st, conditions[0], None, ac.ref_point)
        results = solver.solve_batch(lattice, conditions, st, ac.S_ref, ac.b_ref, ac.c_ref, ac.ref_point)
        for result, penalty in zip(results, (0.0, 0.0, 0.2, 0.4, 0.4, 0.4), strict=True):
            assert result.details["dispatch"]["device"] == device
            trust = result.totals.trust
            assert trust.factors.get("sideslip", 0.0) == penalty
            assert trust.score <= 1.0 - penalty
    finally:
        gpu.set_device(old)
