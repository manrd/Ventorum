# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Regression and bit-identity tests for hinge moments and ground-effect TE placement."""

from __future__ import annotations

import re
import warnings
from dataclasses import replace

import numpy as np
import pytest

import ventorum as vt
from ventorum.aero.hinge import _copies, _hinge_line, hinge_moments
from ventorum.aero.loads import _near_field_velocity, _strip_onset, strip_onset_speed
from ventorum.aero.section_speed import section_onset
from ventorum.aero.system import (
    UnknownMap,
    build_sources,
    freestream_direction,
    make_ground_plane,
    panel_targets,
    rotation_velocity,
)
from ventorum.aero.vortex import induced_velocity
from ventorum.airfoil import airfoil
from ventorum.bodies import SlenderBody
from ventorum.bodies.coupling import case_lattice
from ventorum.core.errors import InputError
from ventorum.geometry.controls import flap_effectiveness, hinge_moment_derivatives
from ventorum.geometry.lattice import build_lattice
from ventorum.ground_effect.solver import _probe_reference, analyze_ground_effect, place_ground, plane_reference
from ventorum.utils.vec import cross3


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


# ---------------------------------------------------------------------------
# Defect 1: ground placement with height_ref="te" and deflected root flap
# ---------------------------------------------------------------------------

def _root_strip_right(ac: vt.Aircraft, lattice) -> int:
    root_le = ac.root_point("te") - (ac.root_point("te") - ac.root_point("qc")) / 0.75
    right_strips = np.flatnonzero(lattice.strip_is_right)
    dists = np.linalg.norm(lattice.le_left[right_strips] - root_le, axis=1)
    return int(right_strips[np.argmin(dists)])


@pytest.mark.parametrize(
    "label,sweep_deg,chords,symmetric_ctrl",
    [
        ("swept_sym_flap", 35.0, (1.0, 1.0), True),
        ("tapered_sym_flap", 0.0, (2.0, 0.4), True),
        ("straight_antisym_root", 0.0, (1.0, 1.0), False),
    ],
)
def test_ground_effect_te_uses_actual_rotated_root_node(label, sweep_deg, chords, symmetric_ctrl):
    """height_ref='te' places the ground at h below the actual rotated root TE node of the lattice."""
    wing = vt.LiftingSurface(
        name=label,
        semi_span=4.0,
        sweep_le=np.radians(sweep_deg),
        sections=[vt.WingSection(0.0, chords[0]), vt.WingSection(1.0, chords[1])],
        controls=[
            vt.ControlSurface(
                "ctrl", 0.0, 1.0, hinge_x_c=0.7, deflection=np.radians(20.0), symmetric=symmetric_ctrl,
            )
        ],
    )
    ac = vt.Aircraft(name=label, surfaces=[wing])
    st = vt.SolverSettings(solver_type="vlm", n_panels=6, n_chord=4, spacing="uniform")
    h_req = 1.0

    gp, probe = _quiet(place_ground, ac, st, h_req, 0.0, 0.0, 0.0, ac.moment_reference(), "te")
    ref_used, mode = _probe_reference(ac, ac.moment_reference(), "te", probe)
    root_strip = _root_strip_right(ac, probe)
    actual_root_te = probe.te_left[root_strip]

    assert mode == "ref"
    np.testing.assert_allclose(ref_used, actual_root_te, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(float(gp.height(actual_root_te[None, :])[0]), h_req, rtol=0.0, atol=1e-14)

    ge_res = _quiet(
        analyze_ground_effect,
        ac,
        h_req,
        alpha_deg=0.0,
        V_inf=20.0,
        settings=st,
        height_ref="te",
        compute_strike_limit=False,
    )
    gp_ge = ge_res.solver_result.details["ground"]
    lat_ge = ge_res.solver_result.details["lattice"]
    actual_te_ge = lat_ge.te_left[_root_strip_right(ac, lat_ge)]
    np.testing.assert_allclose(float(gp_ge.height(actual_te_ge[None, :])[0]), h_req, rtol=0.0, atol=1e-14)


def test_ground_effect_qc_antisymmetric_root_hinge_ahead_of_qc():
    """height_ref='qc' with an antisymmetric control from the root has zero root-node angle."""
    wing = vt.LiftingSurface(
        name="AntisymQC",
        semi_span=4.0,
        sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)],
        controls=[
            vt.ControlSurface("ctrl", 0.0, 1.0, hinge_x_c=0.2, deflection=np.radians(20.0), symmetric=False),
        ],
    )
    ac = vt.Aircraft(name="AntisymQC", surfaces=[wing])
    st = vt.SolverSettings(solver_type="vlm", n_panels=6, n_chord=5, spacing="uniform", chord_spacing="uniform")
    gp, probe = _quiet(place_ground, ac, st, 1.0, 0.0, 0.0, 0.0, ac.moment_reference(), "qc")
    ref_used, _ = _probe_reference(ac, ac.moment_reference(), "qc", probe)
    expected = ac.root_point("qc")
    np.testing.assert_allclose(ref_used, expected, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(float(gp.height(expected[None, :])[0]), 1.0, rtol=0.0, atol=1e-14)


# ---------------------------------------------------------------------------
# Defect 2: section-mode hinge moments with body rates use local dynamic pressure
# ---------------------------------------------------------------------------

def _section_hinge_from_q_loc(
    res: vt.SolverResult, item, onset_lattice=None,
) -> tuple[float, float]:
    lat = res.details["lattice"] if onset_lattice is None else onset_lattice
    cond = res.condition
    alpha_eff = np.asarray(res.details["loads"].alpha_eff, dtype=float)
    # The pressure of the onset in the section plane: the flow along the span (from a
    # rate or a body wash) makes no pressure on the flap.
    onset = _strip_onset(lat, cond, res.details.get("ref_point"))
    plane = section_onset(onset, lat.chord_dir, lat.dl)
    q_loc = 0.5 * float(cond.rho) * np.sum(plane * plane, axis=1)
    # The one-panel lattice gives the section angle of its Cl on the whole onset speed.
    lift_angle = alpha_eff - lat.alpha_L0
    if lat.collocation != "llt":
        lift_angle = lift_angle * np.linalg.norm(onset, axis=1) / np.linalg.norm(plane, axis=1)
    q_inf = 0.5 * float(cond.rho) * float(cond.V_inf) ** 2

    info = next(
        i for i in lat.control_info
        if i["name"] == item.control and i["surface"] == item.surface
    )
    surf = next(s for s in lat.surfaces if s.index == info["surface_index"])
    strips = np.arange(lat.n_strips)[surf.strips]
    eta = np.abs(lat.eta[strips])
    sel = strips[(eta > info["eta_start_eff"] - 1e-9) & (eta < info["eta_end_eff"] + 1e-9)]
    if item.side == "right":
        sel = sel[lat.strip_is_right[sel]]
    elif item.side == "left":
        sel = sel[~lat.strip_is_right[sel]]

    h = float(info["hinge_x_c"])
    ch_a, ch_d = hinge_moment_derivatives(h)
    tau = flap_effectiveness(h)
    cf = (1.0 - h) * lat.chord[sel]
    w = lat.width[sel]
    dl = float(item.deflection)
    a_fp = lift_angle[sel] - tau * dl
    H = float(np.sum(q_loc[sel] * cf ** 2 * w * (ch_a * a_fp + ch_d * dl)))
    Ch = H / (q_inf * float(np.sum(cf ** 2 * w)))
    return H, Ch


def test_section_hinge_moments_use_local_dynamic_pressure_with_rates():
    """Section-mode hinge moments use local onset q_loc under yaw, roll and pitch rates."""
    wing = vt.LiftingSurface(
        name="Wing",
        semi_span=5.0,
        sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)],
        controls=[vt.ControlSurface("aileron", 0.5, 1.0, hinge_x_c=0.75, deflection=np.radians(5.0), symmetric=True)],
    )
    ac_wing = vt.Aircraft(name="WingOnly", surfaces=[wing])
    st_sec = vt.SolverSettings(solver_type="linear", n_panels=12)

    # Yaw rate r = 1.0 rad/s: left wing sees higher onset speed than right wing.
    cond_yaw = vt.FlightCondition(V_inf=20.0, alpha=np.radians(4.0), r=1.0)
    r_yaw = _quiet(vt.analyze, ac_wing, cond_yaw, st_sec)
    m_yaw = hinge_moments(r_yaw)
    for item in m_yaw:
        H_exp, Ch_exp = _section_hinge_from_q_loc(r_yaw, item)
        np.testing.assert_allclose(item.H, H_exp, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(item.Ch, Ch_exp, rtol=1e-12, atol=1e-12)

    # Trend matches chordwise VLM: left copy has larger hinge-moment magnitude than right copy.
    st_vlm = vt.SolverSettings(solver_type="vlm", n_panels=12, n_chord=8, chord_spacing="uniform")
    m_vlm_yaw = hinge_moments(_quiet(vt.analyze, ac_wing, cond_yaw, st_vlm))
    m_sec_by_side = {m.side: m for m in m_yaw}
    m_vlm_by_side = {m.side: m for m in m_vlm_yaw}
    assert abs(m_vlm_by_side["left"].H) > abs(m_vlm_by_side["right"].H)
    assert abs(m_sec_by_side["left"].H) > abs(m_sec_by_side["right"].H)

    # Roll rate p = 1.5 rad/s.
    cond_roll = vt.FlightCondition(V_inf=20.0, alpha=np.radians(4.0), p=1.5)
    r_roll = _quiet(vt.analyze, ac_wing, cond_roll, st_sec)
    for item in hinge_moments(r_roll):
        H_exp, Ch_exp = _section_hinge_from_q_loc(r_roll, item)
        np.testing.assert_allclose(item.H, H_exp, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(item.Ch, Ch_exp, rtol=1e-12, atol=1e-12)

    # Pitch rate q = 1.0 rad/s on a wing + tail configuration.
    w2 = vt.LiftingSurface(name="MainWing", semi_span=4.0, sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)])
    tail = vt.LiftingSurface(
        name="Tail",
        semi_span=2.0,
        position=np.array([5.0, 0.0, 1.5]),
        sections=[vt.WingSection(0.0, 0.6), vt.WingSection(1.0, 0.6)],
        controls=[vt.ControlSurface("elevator", 0.0, 1.0, hinge_x_c=0.75, deflection=np.radians(-5.0), symmetric=True)],
    )
    ac_wt = vt.Aircraft(name="WingTail", surfaces=[w2, tail])
    cond_pitch = vt.FlightCondition(V_inf=20.0, alpha=np.radians(4.0), q=1.0)
    r_pitch = _quiet(vt.analyze, ac_wt, cond_pitch, st_sec)
    for item in hinge_moments(r_pitch):
        H_exp, Ch_exp = _section_hinge_from_q_loc(r_pitch, item)
        np.testing.assert_allclose(item.H, H_exp, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(item.Ch, Ch_exp, rtol=1e-12, atol=1e-12)


def _elevator_cases(height, method, n_chord, pitch_rate=0.0, *, alpha=0.06, wing_controls=(), elevator_span=(0.0, 0.25)):
    """Solve both cases at the same height [m], pitch rate [rad/s] and angle of attack [rad]."""
    tail = vt.LiftingSurface(
        name="Tail", semi_span=2.0, position=np.array([4.0, 0.0, height]),
        sections=[vt.WingSection(0.0, 0.8), vt.WingSection(1.0, 0.8)],
        controls=[vt.ControlSurface("elevator", *elevator_span, hinge_x_c=0.75, deflection=0.08)],
    )
    sizes = [0.0, 0.4, 0.4, 0.0]
    body = SlenderBody([-4.0, -1.0, 6.0, 9.0], sizes, sizes)
    wing = vt.LiftingSurface(controls=list(wing_controls))
    ac = vt.Aircraft(surfaces=[wing, tail], ref_point=[1.5, 0.0, 0.0], bodies=[])
    cond = vt.FlightCondition(V_inf=25.0, alpha=alpha, q=pitch_rate)
    settings = vt.SolverSettings(solver_type=method, n_panels=12, n_chord=n_chord,
                                 spacing="uniform", chord_spacing="uniform", wake_alignment="body")
    clean = vt.analyze(ac, cond, settings)
    washed = vt.analyze(replace(ac, bodies=[body]), cond, settings)
    return clean, washed


@pytest.mark.parametrize("pitch_rate", [0.0, 0.12])
@pytest.mark.parametrize(
    "elevator_span, wash_sign, with_flap",
    [
        pytest.param((0.0, 0.25), -1, False, id="inboard"),
        pytest.param((0.5, 0.75), 1, False, id="outboard"),
        pytest.param((0.0, 0.25), -1, True, id="wing-flap"),
    ],
)
def test_chordwise_elevator_body_wash(pitch_rate, elevator_span, wash_sign, with_flap):
    """Check the direct wash moment on the deflected T-tail at fixed circulation."""
    wing_controls = [vt.ControlSurface("flap", 0.0, 0.5, deflection=0.05)] if with_flap else []
    clean, washed = _elevator_cases(0.6, "vlm", 16, pitch_rate, wing_controls=wing_controls, elevator_span=elevator_span)
    lat = washed.details["lattice"]
    cond = washed.condition
    q = 0.5 * cond.rho * cond.V_inf**2
    wash = lat.geom_cache["body_model"].wash(lat.force_points, lat.panel_strip, cond, washed.details["ref_point"])
    force = cond.rho * washed.details["gamma"][:, None] * np.cross(wash, lat.b - lat.a)
    arm = lat.force_points - [4.0 + 0.75 * 0.8, 0.0, 0.6]
    moment = np.cross(arm, force)[:, 1]
    strips = np.arange(lat.n_strips)[lat.surfaces[1].strips]
    eta = np.abs(lat.eta[strips])
    strips = strips[(eta > elevator_span[0]) & (eta < elevator_span[1])]
    # Use the same solved circulation and wake on the lattice without the body.
    fixed = replace(washed, details={**washed.details, "lattice": clean.details["lattice"]})
    copies = hinge_moments(washed)
    controls = {"flap", "elevator"} if with_flap else {"elevator"}
    expected = {(name, side) for name in controls for side in ("right", "left")}
    assert {(item.control, item.side) for item in copies} == expected
    for item, base, ref in zip(copies, hinge_moments(clean), hinge_moments(fixed), strict=True):
        assert item.mode == "chordwise"
        if item.control == "flap":
            # The wing gets no direct wash. Its circulation can change between solves.
            assert item == ref
            continue
        # The total change includes the new circulation. It is positive at both spans.
        assert base.H < item.H < 0.0
        assert base.Ch < item.Ch < 0.0
        # The last four of sixteen equal panels lie aft of the straight hinge.
        side = strips[lat.strip_is_right[strips] == (item.side == "right")]
        panels = np.arange(lat.n_panels).reshape(-1, 16)[side, 12:]
        # At fixed circulation the direct change follows the sign of the vertical wash.
        assert np.all(wash_sign * wash[panels, 2] > 0.0)
        direct = moment[panels].sum()
        assert wash_sign * direct > 0.0
        assert item.H == pytest.approx(ref.H + direct, rel=1e-12, abs=1e-14)
        assert item.Ch == pytest.approx(ref.Ch + direct / (q * item.S_f * item.c_f), rel=1e-12, abs=1e-14)


@pytest.mark.parametrize("method", ["vlm", "linear", "nonlinear"])
def test_section_elevator_body_wash(method):
    """Use the local quarter-chord pressure on a T-tail even at zero body rates."""
    clean, washed = _elevator_cases(0.6, method, 1)
    copies = hinge_moments(washed)
    assert {item.side for item in copies} == {"right", "left"}
    for item, base in zip(copies, hinge_moments(clean), strict=True):
        assert base.H < item.H < 0.0
        assert base.Ch < item.Ch < 0.0
        H, Ch = _section_hinge_from_q_loc(washed, item)
        assert item.H == pytest.approx(H, rel=1e-12, abs=1e-14)
        assert item.Ch == pytest.approx(Ch, rel=1e-12, abs=1e-14)


@pytest.mark.parametrize("method,n_chord", [("vlm", 16), ("vlm", 1), ("linear", 1), ("nonlinear", 1)])
def test_elevator_crossing_body_has_no_wash(method, n_chord):
    """A tail through the body keeps the exact hinge moments of the body-free case."""
    clean, crossing = _elevator_cases(0.0, method, n_chord)
    assert "Body wash on no surfaces." in crossing.details["notes"]
    assert hinge_moments(crossing) == hinge_moments(clean)


def test_elevator_wash_preserves_wing_flap_pressure():
    """Keep the exact free-stream pressure on the wing when only the tail receives wash."""
    flap = vt.ControlSurface("flap", 0.0, 0.5, deflection=0.05)
    clean, washed = _elevator_cases(0.6, "linear", 1, alpha=0.02, wing_controls=[flap])
    # Hold the section angles fixed. The two surfaces exchange induced velocity.
    fixed = replace(washed, details={**washed.details, "lattice": clean.details["lattice"]})
    actual = hinge_moments(washed)
    reference = hinge_moments(fixed)
    assert {item.control for item in actual} == {"flap", "elevator"}
    for item, ref in zip(actual, reference, strict=True):
        if item.control == "flap":
            assert item == ref
        else:
            assert item.H != ref.H


# ---------------------------------------------------------------------------
# Ground-effect body image wash and result plane in hinge moments
# ---------------------------------------------------------------------------

def _ground_reviewer_aircraft(height: float, *, wing_controls=()) -> vt.Aircraft:
    """Return the reviewer ground case: slender hull, clear tail and full-span elevator."""
    tail = vt.LiftingSurface(
        name="Tail", position=np.array([4.0, 0.0, height]), semi_span=1.5,
        controls=[vt.ControlSurface("elevator", 0.0, 1.0, hinge_x_c=0.75, deflection=0.09, symmetric=True)],
        sections=[vt.WingSection(y_frac=y, chord=0.6) for y in (0.0, 1.0)],
    )
    wing = vt.LiftingSurface(controls=list(wing_controls))
    body = SlenderBody(
        x=[-3.0, 1.0, 6.0], width=[0.0, 0.4, 0.0], height=[0.0, 0.4, 0.0], name="Hull",
    )
    return vt.Aircraft(surfaces=[wing, tail], bodies=[body])


def _solve_ground_reviewer(
    method: str, n_chord: int, pitch_rate: float, *, height: float = 0.45,
    bodies: bool = True, wing_controls=(),
) -> vt.SolverResult:
    """Solve the reviewer ground case with the given method, mesh, rate and tail height."""
    ac = _ground_reviewer_aircraft(height, wing_controls=wing_controls)
    if not bodies:
        ac = replace(ac, bodies=[])
    cond = vt.FlightCondition(
        V_inf=30.0, rho=1.2, alpha=0.06, beta=0.02, q=pitch_rate, phi=0.04, h=3.0,
    )
    settings = vt.SolverSettings(
        solver_type=method, n_panels=10, n_chord=n_chord, tolerance=1e-13, wake_alignment="freestream",
    )
    return _quiet(vt.analyze, ac, cond, settings)


def _chordwise_hinge_reference(result: vt.SolverResult, side: str, wash_mode: str) -> float:
    """Integrate the bound-vortex hinge moment [N m] with the selected body wash."""
    d = result.details
    lat = d["lattice"]
    cond = result.condition
    rp = d.get("ref_point")
    ground = d.get("ground")
    gamma = np.asarray(d["gamma"], dtype=float)
    info = lat.control_info[0]
    h = float(info["hinge_x_c_eff"])
    strips = next(idx for name, idx in _copies(lat, info, None) if name == side)
    panel_rows = []
    chunks = []
    for s in strips:
        row = int(s) * lat.n_chord + np.arange(lat.n_chord)
        x0 = np.concatenate([[0.0], np.cumsum(lat.panel_length[row])[:-1]]) / lat.chord[int(s)]
        sel = row[x0 >= h - 1e-9]
        panel_rows.append((int(s), sel, sum(len(c) for c in chunks)))
        chunks.append(sel)
    flat = np.concatenate(chunks)
    P = lat.force_points[flat]
    U = float(cond.V_inf) * freestream_direction(cond.alpha, cond.beta)[None, :]
    w_rot = rotation_velocity(cond, P, rp)
    if w_rot is not None:
        U = U + w_rot
    if wash_mode != "none":
        model = lat.geom_cache["body_model"]
        if wash_mode == "direct":
            wash = model.wash(P, lat.panel_strip[flat], cond, rp)
        elif wash_mode == "ground":
            wash = model.for_ground(ground).wash(P, lat.panel_strip[flat], cond, rp)
        else:
            raise ValueError(f"Unknown wash mode {wash_mode!r}.")
        U = U + wash
    umap = UnknownMap(unknown_panels=np.arange(lat.n_panels), panel_column=np.arange(lat.n_panels), symmetric=False)
    src = build_sources(lat, np.asarray(d["wake_dir"], dtype=float), umap, ground)
    v = induced_velocity(P, src, gamma, panel_targets(lat, flat))
    F = float(cond.rho) * gamma[flat, None] * cross3(U + v, lat.b[flat] - lat.a[flat])
    H = 0.0
    for s, sel, offset in panel_rows:
        mid, axis = _hinge_line(lat, s, h)
        rows = slice(offset, offset + len(sel))
        H += float(np.sum(cross3(P[rows] - mid, F[rows]) @ axis))
    return H


@pytest.mark.parametrize("rate", [0.0, 0.12])
@pytest.mark.parametrize("method", ["linear", "nonlinear", "vlm"])
def test_ground_clear_tail_section_hinge_uses_result_plane(method, rate):
    """Use the result ground plane for the body wash of the section onset speed."""
    result = _solve_ground_reviewer(method, 1, rate)
    assert "Body wash on Tail." in result.details["notes"]
    lat = result.details["lattice"]
    cond = result.condition
    rp = result.details["ref_point"]
    ground = result.details["ground"]
    on = case_lattice(lat, ground)
    tail = lat.surfaces[1].strips
    span = result.spanwise[1]
    local = span.local_lift / (cond.rho * span.gamma)
    plane_speed = strip_onset_speed(on, cond, rp)
    no_plane_speed = strip_onset_speed(lat, cond, rp)
    np.testing.assert_allclose(plane_speed[tail], local, rtol=1e-11, atol=1e-12)
    assert np.max(np.abs(no_plane_speed[tail] - local)) > 1e-5
    items = hinge_moments(result)
    assert {item.mode for item in items} == {"section"}
    for item in items:
        H_plane, Ch_plane = _section_hinge_from_q_loc(result, item, on)
        H_direct, _ = _section_hinge_from_q_loc(result, item)
        assert item.H == pytest.approx(H_plane, rel=1e-12, abs=1e-12)
        assert item.Ch == pytest.approx(Ch_plane, rel=1e-12, abs=1e-14)
        image_delta = H_plane - H_direct
        assert image_delta > 0.0
        assert abs(image_delta) > 1e-6
        assert item.H - H_direct == pytest.approx(image_delta, rel=1e-12, abs=1e-14)
    if method == "linear" and rate == 0.12:
        # -1.63822609499 and -1.63824400912 with the pressure of the whole onset.
        right = next(item for item in items if item.side == "right")
        assert right.H == pytest.approx(-1.63735112288, rel=0.0, abs=1e-9)
        H_direct, _ = _section_hinge_from_q_loc(result, right)
        assert H_direct == pytest.approx(-1.63736969067, rel=0.0, abs=1e-9)


@pytest.mark.parametrize("rate", [0.0, 0.12])
def test_ground_clear_tail_chordwise_vlm_hinge(rate):
    """Include direct and image body wash in the chordwise bound-vortex force."""
    result = _solve_ground_reviewer("vlm", 4, rate)
    assert "Body wash on Tail." in result.details["notes"]
    cond = result.condition
    lat = result.details["lattice"]
    rp = result.details["ref_point"]
    ground = result.details["ground"]
    model = lat.geom_cache["body_model"]
    direct_wash = model.wash(lat.force_points, lat.panel_strip, cond, rp)
    ground_wash = model.for_ground(ground).wash(lat.force_points, lat.panel_strip, cond, rp)
    assert np.max(np.abs(ground_wash - direct_wash)) > 1e-6
    items = {item.side: item for item in hinge_moments(result)}
    assert {item.mode for item in items.values()} == {"chordwise"}
    for side in ("right", "left"):
        H_bare = _chordwise_hinge_reference(result, side, "none")
        H_direct = _chordwise_hinge_reference(result, side, "direct")
        H_ground = _chordwise_hinge_reference(result, side, "ground")
        assert H_direct - H_bare < 0.0
        assert H_ground - H_direct < 0.0
        assert abs(H_ground - H_direct) > 1e-8
        assert items[side].H == pytest.approx(H_ground, rel=1e-12, abs=1e-14)
        if rate == 0.12 and side == "right":
            assert H_bare == pytest.approx(-1.75867998318, rel=0.0, abs=1e-9)
            assert H_direct == pytest.approx(-1.75901257601, rel=0.0, abs=1e-9)
            assert H_ground == pytest.approx(-1.75902561486, rel=0.0, abs=1e-9)


@pytest.mark.parametrize("rate", [0.0, 0.12])
@pytest.mark.parametrize(
    "method,n_chord", [("linear", 1), ("nonlinear", 1), ("vlm", 1), ("vlm", 4)],
)
def test_ground_crossing_tail_gets_no_hinge_wash(method, n_chord, rate):
    """A tail through the body has no direct or image hinge wash in ground effect."""
    result = _solve_ground_reviewer(method, n_chord, rate, height=0.0)
    assert "Body wash on no surfaces." in result.details["notes"]
    lat = result.details["lattice"]
    model = lat.geom_cache["body_model"]
    assert not model.tail.any()
    cond = result.condition
    ground = result.details["ground"]
    wash = model.for_ground(ground).wash(
        lat.force_points, lat.panel_strip, cond, result.details["ref_point"],
    )
    assert np.array_equal(wash, np.zeros_like(wash))
    clean = _solve_ground_reviewer(method, n_chord, rate, height=0.0, bodies=False)
    fixed = replace(result, details={**result.details, "lattice": clean.details["lattice"]})
    assert hinge_moments(result) == hinge_moments(fixed)


@pytest.mark.parametrize("rate", [0.0, 0.12])
@pytest.mark.parametrize("method,n_chord", [("linear", 1), ("vlm", 4)])
def test_ground_wing_control_has_no_body_wash(method, n_chord, rate):
    """A wing flap keeps its hinge moments when only the clear tail gets body wash."""
    wing_controls = [vt.ControlSurface("flap", 0.0, 0.5, deflection=0.05)]
    result = _solve_ground_reviewer(method, n_chord, rate, wing_controls=wing_controls)
    clean = _solve_ground_reviewer(method, n_chord, rate, bodies=False, wing_controls=wing_controls)
    fixed = replace(result, details={**result.details, "lattice": clean.details["lattice"]})
    actual = {(item.control, item.side): item for item in hinge_moments(result)}
    reference = {(item.control, item.side): item for item in hinge_moments(fixed)}
    assert {key[0] for key in actual} == {"flap", "elevator"}
    for key, item in actual.items():
        if key[0] == "flap":
            assert item == reference[key]
        else:
            assert item.H != reference[key].H


@pytest.mark.parametrize("method,n_chord", [("linear", 1), ("vlm", 4)])
def test_ground_no_body_hinge_moments_bit_identical(method, n_chord):
    """A ground case without bodies keeps its previous hinge moments bit for bit."""
    result = _solve_ground_reviewer(method, n_chord, 0.12, bodies=False)
    items = hinge_moments(result)
    if method == "linear":
        fixed = replace(result, details={**result.details, "ground": None})
        assert items == hinge_moments(fixed)
    else:
        for item in items:
            assert item.H == _chordwise_hinge_reference(result, item.side, "none")


# ---------------------------------------------------------------------------
# Defect 3: two touching controls sharing one strip
# ---------------------------------------------------------------------------

def _touching_sections(shape: str | None = None) -> list[vt.WingSection]:
    return [
        vt.WingSection(0.0, 1.0, shape=shape),
        vt.WingSection(3.0 / 7.0, 1.0, shape=shape),
        vt.WingSection(4.0 / 7.0, 0.9, shape=shape),
        vt.WingSection(1.0, 0.7, shape=shape),
    ]


def _panel_hinge_reference(res, shape):
    """Integrate panel forces [N] about each control's hinge on this mesh [m]."""
    lat = res.details["lattice"]
    cond = res.condition
    panels = np.arange(lat.n_panels)
    umap = UnknownMap(unknown_panels=panels, panel_column=panels, symmetric=False)
    src = build_sources(lat, res.details["wake_dir"], umap, None)
    velocity = induced_velocity(lat.force_points, src, res.details["gamma"], panel_targets(lat, panels))
    onset = cond.V_inf * freestream_direction(cond.alpha, cond.beta)
    forces = cond.rho * res.details["gamma"][:, None] * cross3(onset + velocity, lat.b - lat.a)
    reference = {}
    for info in lat.control_info:
        h = info["hinge_x_c_eff"]
        camber = 0.0 if shape is None else float(airfoil(shape).normalized().camber(h))
        for side, is_right in (("right", True), ("left", False)):
            strips = np.flatnonzero(
                (lat.strip_is_right == is_right)
                & (np.abs(lat.eta) >= info["eta_start_eff"] - 1e-9)
                & (np.abs(lat.eta) <= info["eta_end_eff"] + 1e-9)
            )
            moment = 0.0
            for s in strips:
                row = s * lat.n_chord + np.arange(lat.n_chord)
                x0 = np.r_[0.0, np.cumsum(lat.panel_length[row])[:-1]] / lat.chord[s]
                aft = row[x0 >= h - 1e-9]
                le = np.array([lat.le_left[s], lat.le_right[s]])
                te = np.array([lat.te_left[s], lat.te_right[s]])
                hinge = le + h * (te - le)
                hinge[:, 2] += camber * np.linalg.norm(te - le, axis=1)
                axis = hinge[1] - hinge[0]
                axis /= np.linalg.norm(axis)
                # The common strip runs from 3/7 to 4/7. Each control covers half.
                fraction = 0.5 if abs(abs(lat.eta[s]) - 0.5) < 1e-12 else 1.0
                moment += fraction * float(np.sum(cross3(lat.force_points[aft] - hinge.mean(axis=0), forces[aft]) @ axis))
            reference[info["name"], side] = moment
    return reference


@pytest.mark.parametrize("shape", [None, "2412"])
@pytest.mark.parametrize("hinges", [(0.6, 0.8), (0.65, 0.85)])
def test_shared_strip_touching_controls_match_alone_at_zero_deflection(shape, hinges):
    """Each zero-deflection control matches a reference on the same chord grid."""
    secs = _touching_sections(shape)
    c_in = vt.ControlSurface("inboard_flap", 0.0, 0.5, hinge_x_c=hinges[0], deflection=0.0)
    c_out = vt.ControlSurface("outboard_ail", 0.5, 1.0, hinge_x_c=hinges[1], deflection=0.0)
    cond = vt.FlightCondition(V_inf=25.0, alpha=np.radians(4.0))
    st = vt.SolverSettings(solver_type="vlm", n_panels=7, n_chord=5, spacing="uniform", chord_spacing="uniform")

    def solve_right(ctrls):
        w = vt.LiftingSurface(name="W", semi_span=5.0, sections=secs, controls=ctrls)
        res = _quiet(vt.analyze, vt.Aircraft(name="W", surfaces=[w]), cond, st)
        return res, {m.control: m for m in hinge_moments(res) if m.side == "right"}

    _, single_in = solve_right([c_in.clone()])
    _, single_out = solve_right([c_out.clone()])
    alone_in = single_in["inboard_flap"]
    alone_out = single_out["outboard_ail"]
    res12, pair_12 = solve_right([c_in.clone(), c_out.clone()])
    res21, pair_21 = solve_right([c_out.clone(), c_in.clone()])
    for name in ("a", "b", "cp", "panel_length", "a_kink", "b_kink"):
        np.testing.assert_array_equal(getattr(res12.details["lattice"], name), getattr(res21.details["lattice"], name))
    for name in pair_12:
        assert pair_12[name].H == pair_21[name].H
        assert pair_12[name].Ch == pair_21[name].Ch
    if hinges != (0.6, 0.8):
        # Off-grid hinges change the mesh. Integrate each control alone
        # from the pair's panel forces on that common mesh.
        reference = _panel_hinge_reference(res12, shape)
        alone_in = replace(alone_in, H=reference["inboard_flap", "right"])
        alone_out = replace(alone_out, H=reference["outboard_ail", "right"])

    for res in (res12, res21):
        reference = _panel_hinge_reference(res, shape)
        for item in hinge_moments(res):
            np.testing.assert_allclose(item.H, reference[item.control, item.side], rtol=1e-5, atol=1e-5)

    # Split chordwise vortex legs at different hinge nodes shift gamma by ~1e-6 at zero deflection.
    np.testing.assert_allclose(pair_12["inboard_flap"].H, alone_in.H, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(pair_12["outboard_ail"].H, alone_out.H, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(pair_21["inboard_flap"].H, alone_in.H, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(pair_21["outboard_ail"].H, alone_out.H, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("chord_spacing", ["uniform", "cosine"])
def test_shared_strip_hinges_need_distinct_nodes(reverse, chord_spacing):
    """Refuse conflicting hinge nodes and give a chord count that resolves them."""
    controls = [
        vt.ControlSurface("inboard_flap", 0.0, 0.5, hinge_x_c=0.61),
        vt.ControlSurface("outboard_ail", 0.5, 1.0, hinge_x_c=0.64),
    ]
    if reverse:
        controls.reverse()
    wing = vt.LiftingSurface(name="SharedWing", semi_span=5.0, sections=_touching_sections(), controls=controls)
    ac = vt.Aircraft(surfaces=[wing])
    settings = vt.SolverSettings(n_panels=7, spacing="uniform")
    with pytest.raises(InputError) as caught:
        _quiet(build_lattice, ac, settings, n_chord=2, chord_spacing=chord_spacing)
    message = str(caught.value)
    for name in ("inboard_flap", "outboard_ail", "SharedWing"):
        assert name in message
    match = re.search(r"Use n_chord = (\d+)", message)
    assert match is not None
    count = int(match[1])
    assert count > 5
    # Two rows at 0.03 chord apart are too close on the five-panel grid.
    with pytest.raises(InputError, match=f"Use n_chord = {count} or more"):
        _quiet(build_lattice, ac, settings, n_chord=5, chord_spacing=chord_spacing)
    lat = _quiet(build_lattice, ac, settings, n_chord=count, chord_spacing=chord_spacing)
    assert lat.n_chord == count
    for s in np.flatnonzero(np.isclose(np.abs(lat.eta), 0.5)):
        panels = s * count + np.arange(count)
        nodes = np.r_[0.0, np.cumsum(lat.panel_length[panels])] / lat.chord[s]
        assert np.all(np.diff(nodes) > 0.0)
        for control in controls:
            assert np.any(np.isclose(nodes, control.hinge_x_c, rtol=0.0, atol=1e-14))


@pytest.mark.parametrize("hinges", [(0.6, 0.8), (0.65, 0.85)])
def test_shared_strip_touching_controls_deflected_order_independent(hinges):
    """Deflected touching controls sharing a strip are independent of control list order."""
    secs = _touching_sections()
    c_in = vt.ControlSurface("inboard_flap", 0.0, 0.5, hinge_x_c=hinges[0], deflection=np.radians(5.0))
    c_out = vt.ControlSurface("outboard_ail", 0.5, 1.0, hinge_x_c=hinges[1], deflection=np.radians(5.0))
    cond = vt.FlightCondition(V_inf=25.0, alpha=np.radians(4.0))
    st = vt.SolverSettings(solver_type="vlm", n_panels=7, n_chord=5, spacing="uniform", chord_spacing="uniform")

    w12 = vt.LiftingSurface(name="Order1", semi_span=5.0, sections=secs, controls=[c_in.clone(), c_out.clone()])
    w21 = vt.LiftingSurface(name="Order2", semi_span=5.0, sections=secs, controls=[c_out.clone(), c_in.clone()])
    r12 = _quiet(vt.analyze, vt.Aircraft(name="Order1", surfaces=[w12]), cond, st)
    r21 = _quiet(vt.analyze, vt.Aircraft(name="Order2", surfaces=[w21]), cond, st)

    lat12, lat21 = r12.details["lattice"], r21.details["lattice"]
    for name in ("a", "b", "cp", "panel_length", "a_kink", "b_kink"):
        np.testing.assert_array_equal(getattr(lat12, name), getattr(lat21, name))
    for lat_order in (lat12, lat21):
        shared = np.flatnonzero(np.isclose(np.abs(lat_order.eta), 0.5))
        assert shared.size == 2
        for s in shared:
            panels = s * lat_order.n_chord + np.arange(lat_order.n_chord)
            nodes = np.concatenate([[0.0], np.cumsum(lat_order.panel_length[panels])]) / lat_order.chord[s]
            assert np.all(np.diff(nodes) > 0.0)
            for h in hinges:
                assert np.any(np.isclose(nodes, h, rtol=0.0, atol=1e-14))

    m12 = {(m.control, m.side): m for m in hinge_moments(r12)}
    m21 = {(m.control, m.side): m for m in hinge_moments(r21)}
    for key in m12:
        np.testing.assert_allclose(m12[key].H, m21[key].H, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(m12[key].Ch, m21[key].Ch, rtol=1e-13, atol=1e-13)

    # Verify inboard_flap on the shared strip uses its own panels (x/c >= 0.6) and its own hinge (0.6).
    lat = r12.details["lattice"]
    gamma = np.asarray(r12.details["gamma"], dtype=float)
    n_p = lat.n_panels
    n_c = lat.n_chord
    umap = UnknownMap(unknown_panels=np.arange(n_p), panel_column=np.arange(n_p), symmetric=False)
    src = build_sources(lat, np.asarray(r12.details["wake_dir"], dtype=float), umap, None)
    P_all = lat.force_points
    v_all = induced_velocity(P_all, src, gamma, panel_targets(lat, np.arange(n_p)))
    U = float(cond.V_inf) * freestream_direction(cond.alpha, cond.beta)[None, :]
    F_all = float(cond.rho) * gamma[:, None] * cross3(U + v_all, lat.b - lat.a)
    right = np.flatnonzero(lat.strip_is_right)
    for info in lat.control_info:
        h = float(info["hinge_x_c_eff"])
        strips = right[(lat.eta[right] > info["eta_start_eff"] - 1e-9) & (lat.eta[right] < info["eta_end_eff"] + 1e-9)]
        H_direct = 0.0
        for s in strips:
            panels = s * n_c + np.arange(n_c)
            x0 = np.concatenate([[0.0], np.cumsum(lat.panel_length[panels])[:-1]]) / lat.chord[s]
            fp = panels[x0 >= h - 1e-9]
            h_stored = float(lat.geom_cache["flap_field"]["hinge"][s])
            H_l0, H_r0 = lat.geom_cache["flap_hinges"][s]
            H_l = lat.le_left[s] + (h / h_stored) * (H_l0 - lat.le_left[s])
            H_r = lat.le_right[s] + (h / h_stored) * (H_r0 - lat.le_right[s])
            ax = (H_r - H_l) / np.linalg.norm(H_r - H_l)
            mid = 0.5 * (H_l + H_r)
            fraction = 0.5 if abs(lat.eta[s] - 0.5) < 1e-12 else 1.0
            H_direct += fraction * float(np.sum(cross3(P_all[fp] - mid, F_all[fp]) @ ax))
        np.testing.assert_allclose(m12[(info["name"], "right")].H, H_direct, rtol=1e-13, atol=1e-13)

    # Kink-free 4-control case where mid_a (h=0.6) and mid_b (h=0.8) share only one strip.
    def make_four(swap_mid: bool):
        mids = [
            vt.ControlSurface("mid_a", 0.4, 0.5, hinge_x_c=0.6, deflection=np.radians(5.0)),
            vt.ControlSurface("mid_b", 0.5, 0.6, hinge_x_c=0.8, deflection=np.radians(5.0)),
        ]
        if swap_mid:
            mids = mids[::-1]
        ctrls = [
            vt.ControlSurface("inner", 0.0, 0.4, hinge_x_c=0.6, deflection=np.radians(5.0)),
            vt.ControlSurface("outer", 0.6, 1.0, hinge_x_c=0.8, deflection=np.radians(5.0)),
            *mids,
        ]
        w = vt.LiftingSurface(
            name="FourCtrl",
            semi_span=5.0,
            sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)],
            controls=ctrls,
        )
        st5 = vt.SolverSettings(solver_type="vlm", n_panels=5, n_chord=5, spacing="uniform", chord_spacing="uniform")
        res = _quiet(vt.analyze, vt.Aircraft(name="FourCtrl", surfaces=[w]), cond, st5)
        return {m.control: m for m in hinge_moments(res) if m.side == "right"}

    f1 = make_four(False)
    f2 = make_four(True)
    assert f1["mid_a"].H != f1["mid_b"].H
    assert abs(f1["mid_a"].H) > abs(f1["mid_b"].H)
    np.testing.assert_allclose(f1["mid_a"].H, f2["mid_a"].H, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(f1["mid_b"].H, f2["mid_b"].H, rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# Defect 4: chordwise hinge forces at Mach > 0 use Goethert induced velocity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "label,sweep_deg,delta_deg,alpha_deg",
    [
        ("straight_m06", 0.0, 10.0, 4.0),
        ("swept_m06", 35.0, 15.0, 10.0),
    ],
)
def test_chordwise_hinge_moments_use_goethert_velocity_at_mach(label, sweep_deg, delta_deg, alpha_deg):
    """Chordwise hinge forces at Mach > 0 match loads._near_field_velocity (Goethert mapping)."""
    wing = vt.LiftingSurface(
        name=label,
        semi_span=4.0,
        sweep_le=np.radians(sweep_deg),
        sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)],
        controls=[vt.ControlSurface("flap", 0.0, 1.0, hinge_x_c=0.75, deflection=np.radians(delta_deg))],
    )
    ac = vt.Aircraft(name=label, surfaces=[wing])
    cond = vt.FlightCondition(V_inf=100.0, alpha=np.radians(alpha_deg), mach=0.6)
    st = vt.SolverSettings(solver_type="vlm", n_panels=6, n_chord=4, chord_spacing="uniform")

    res = _quiet(vt.analyze, ac, cond, st)
    ms = hinge_moments(res)
    m_right = next(m for m in ms if m.side == "right")

    lat = res.details["lattice"]
    gamma = np.asarray(res.details["gamma"], dtype=float)
    wake_dir = np.asarray(res.details["wake_dir"], dtype=float)
    v_goethert = [np.zeros((lat.n_panels, 3))]
    _near_field_velocity(
        lat, gamma, cond, res.details.get("ground"), wake_dir,
        [lat.force_points], [0], False, v_goethert,
    )
    U = float(cond.V_inf) * freestream_direction(cond.alpha, cond.beta)[None, :]
    l_vec = lat.b - lat.a
    F_goe = float(cond.rho) * gamma[:, None] * cross3(U + v_goethert[0], l_vec)

    info = lat.control_info[0]
    h = float(info["hinge_x_c_eff"])
    n_c = lat.n_chord
    right_strips = np.flatnonzero(lat.strip_is_right)
    H_goe = 0.0
    for s in right_strips:
        panels = s * n_c + np.arange(n_c)
        x0 = np.concatenate([[0.0], np.cumsum(lat.panel_length[panels])[:-1]]) / lat.chord[s]
        fp = panels[x0 >= h - 1e-9]
        mid, axis = _hinge_line(lat, int(s), h)
        H_goe += float(np.sum(cross3(lat.force_points[fp] - mid, F_goe[fp]) @ axis))

    q = 0.5 * float(cond.rho) * float(cond.V_inf) ** 2
    cf = (1.0 - h) * lat.chord[right_strips]
    Ch_goe = H_goe / (q * float(np.sum(cf ** 2 * lat.width[right_strips])))

    np.testing.assert_allclose(m_right.H, H_goe, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m_right.Ch, Ch_goe, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# Bit-identity checks for all non-defect cases
# ---------------------------------------------------------------------------

def test_bit_identity_zero_rates_section_mode():
    """With zero body rates, section-mode hinge moments are bit-identical to the scalar q_inf formula."""
    wing = vt.LiftingSurface(
        name="Wing",
        semi_span=5.0,
        sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)],
        controls=[vt.ControlSurface("aileron", 0.5, 1.0, hinge_x_c=0.75, deflection=np.radians(5.0), symmetric=True)],
    )
    ac = vt.Aircraft(name="WingOnly", surfaces=[wing])
    cond = vt.FlightCondition(V_inf=20.0, alpha=np.radians(4.0))
    st = vt.SolverSettings(solver_type="linear", n_panels=10)
    res = _quiet(vt.analyze, ac, cond, st)
    ms = hinge_moments(res)

    lat = res.details["lattice"]
    alpha_eff = np.asarray(res.details["loads"].alpha_eff, dtype=float)
    q = 0.5 * float(cond.rho) * float(cond.V_inf) ** 2
    h = 0.75
    ch_a, ch_d = hinge_moment_derivatives(h)
    tau = flap_effectiveness(h)
    info = lat.control_info[0]
    strips = np.arange(lat.n_strips)
    eta = np.abs(lat.eta[strips])
    sel_all = strips[(eta > info["eta_start_eff"] - 1e-9) & (eta < info["eta_end_eff"] + 1e-9)]
    for item in ms:
        sel = sel_all[lat.strip_is_right[sel_all]] if item.side == "right" else sel_all[~lat.strip_is_right[sel_all]]
        cf = (1.0 - h) * lat.chord[sel]
        w = lat.width[sel]
        H_ref = 0.0
        for i, s in enumerate(sel):
            dl = float(item.deflection)
            a_fp = alpha_eff[s] - lat.alpha_L0[s] - tau * dl
            H_ref += q * cf[i] ** 2 * w[i] * (ch_a * a_fp + ch_d * dl)
        denom = q * float(np.sum(cf ** 2 * w))
        assert item.H == H_ref
        assert item.Ch == H_ref / denom


def test_bit_identity_mach_zero_chordwise():
    """At Mach 0, chordwise hinge moments are bit-identical to incompressible induced_velocity."""
    wing = vt.LiftingSurface(
        name="StraightWing",
        semi_span=4.0,
        sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)],
        controls=[vt.ControlSurface("flap", 0.0, 1.0, hinge_x_c=0.75, deflection=np.radians(10.0))],
    )
    ac = vt.Aircraft(name="StraightWing", surfaces=[wing])
    st = vt.SolverSettings(solver_type="vlm", n_panels=6, n_chord=4, chord_spacing="uniform")

    res_none = _quiet(vt.analyze, ac, vt.FlightCondition(V_inf=50.0, alpha=np.radians(4.0)), st)
    res_zero = _quiet(vt.analyze, ac, vt.FlightCondition(V_inf=50.0, alpha=np.radians(4.0), mach=0.0), st)
    m_none = hinge_moments(res_none)
    m_zero = hinge_moments(res_zero)
    for a, b in zip(m_none, m_zero):
        assert a.H == b.H
        assert a.Ch == b.Ch

    # Direct incompressible induced_velocity check (bit-identical).
    lat = res_zero.details["lattice"]
    gamma = np.asarray(res_zero.details["gamma"], dtype=float)
    cond = res_zero.condition
    n_p = lat.n_panels
    n_c = lat.n_chord
    h = float(lat.control_info[0]["hinge_x_c_eff"])
    umap = UnknownMap(unknown_panels=np.arange(n_p), panel_column=np.arange(n_p), symmetric=False)
    src = build_sources(lat, np.asarray(res_zero.details["wake_dir"], dtype=float), umap, None)
    right_strips = np.flatnonzero(lat.strip_is_right)
    left_strips = np.flatnonzero(~lat.strip_is_right)
    flap_by_strip = {}
    for s in np.concatenate([right_strips, left_strips]):
        panels = s * n_c + np.arange(n_c)
        x0 = np.concatenate([[0.0], np.cumsum(lat.panel_length[panels])[:-1]]) / lat.chord[s]
        flap_by_strip[int(s)] = panels[x0 >= h - 1e-9]
    all_flap = np.concatenate(list(flap_by_strip.values()))
    P_all = lat.force_points[all_flap]
    v = induced_velocity(P_all, src, gamma, panel_targets(lat, all_flap))
    U = float(cond.V_inf) * freestream_direction(cond.alpha, cond.beta)[None, :]
    F_all = float(cond.rho) * gamma[all_flap, None] * cross3(U + v, lat.b[all_flap] - lat.a[all_flap])
    row = {int(p): i for i, p in enumerate(all_flap)}
    for item, strips in zip(m_zero, (right_strips, left_strips)):
        H_ref = 0.0
        for s in strips:
            rows = [row[int(p)] for p in flap_by_strip[int(s)]]
            H_l, H_r = lat.geom_cache["flap_hinges"][int(s)]
            ax = H_r - H_l
            mid, ax = 0.5 * (H_l + H_r), ax / max(float(np.linalg.norm(ax)), 1e-300)
            H_ref += float(np.sum(cross3(P_all[rows] - mid, F_all[rows]) @ ax))
        assert item.H == H_ref


def test_bit_identity_one_control_per_strip():
    """Two touching controls with no shared strip are bit-identical across list order."""
    c_in = vt.ControlSurface("flap", 0.0, 0.5, hinge_x_c=0.6, deflection=np.radians(5.0))
    c_out = vt.ControlSurface("ail", 0.5, 1.0, hinge_x_c=0.8, deflection=np.radians(5.0))
    cond = vt.FlightCondition(V_inf=25.0, alpha=np.radians(4.0))
    st = vt.SolverSettings(solver_type="vlm", n_panels=6, n_chord=5, spacing="uniform", chord_spacing="uniform")

    w12 = vt.LiftingSurface(
        name="W", semi_span=5.0, sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 0.8)],
        controls=[c_in.clone(), c_out.clone()],
    )
    w21 = vt.LiftingSurface(
        name="W", semi_span=5.0, sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 0.8)],
        controls=[c_out.clone(), c_in.clone()],
    )
    m12 = {(m.control, m.side): m for m in hinge_moments(_quiet(vt.analyze, vt.Aircraft(surfaces=[w12]), cond, st))}
    m21 = {(m.control, m.side): m for m in hinge_moments(_quiet(vt.analyze, vt.Aircraft(surfaces=[w21]), cond, st))}
    for key in m12:
        assert m12[key].H == m21[key].H
        assert m12[key].Ch == m21[key].Ch


def test_bit_identity_ground_no_control_at_root():
    """With no control at the root, height_ref='te' is bit-identical to the undeformed root TE."""
    wing = vt.LiftingSurface(
        name="OutboardOnly",
        semi_span=4.0,
        sweep_le=np.radians(30.0),
        sections=[vt.WingSection(0.0, 1.5), vt.WingSection(1.0, 0.6)],
        controls=[vt.ControlSurface("ail", 0.5, 1.0, hinge_x_c=0.75, deflection=np.radians(15.0), symmetric=False)],
    )
    ac = vt.Aircraft(name="OutboardOnly", surfaces=[wing])
    st = vt.SolverSettings(solver_type="vlm", n_panels=6, n_chord=4, spacing="uniform")
    rp = ac.moment_reference()
    gp, probe = _quiet(place_ground, ac, st, 1.0, 0.0, 0.0, 0.0, rp, "te")
    ref_used, mode = _probe_reference(ac, rp, "te", probe)
    ref_plain, mode_plain = plane_reference(ac, rp, "te")
    gp_plain = make_ground_plane(probe, 1.0, 0.0, 0.0, 0.0, ref_point=ref_plain, height_ref=mode_plain)
    assert mode == mode_plain
    np.testing.assert_array_equal(ref_used, ref_plain)
    np.testing.assert_array_equal(gp.normal, gp_plain.normal)
    assert gp.offset == gp_plain.offset
