"""Tests of slender bodies in the 3D panel method (Ventorum-3DP).

The tests cover the release rule (bodies alone and bodies clear of every
lifting surface), the per-component loads and the Trefftz drag note, the
half-mesh selection, the body trust and budget rules, the body clearance
above the ground, the GPU parity of the body cases, and the agent tools.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum.aero.system import GroundPlane
from ventorum.bodies import SlenderBody, check_body_clearance
from ventorum.core.datatypes import (
    Aircraft,
    ControlSurface,
    FlightCondition,
    LiftingSurface,
    SolverSettings,
    WingSection,
)
from ventorum.core.errors import GroundStrikeError, InputError, ValidityError
from ventorum.core.trust import (
    _PANEL3D_BODY_FORCE_LEVELS,
    _PANEL3D_BODY_FORCE_NOTE_LEVEL,
    PANEL3D_BODY_PANEL_CAP,
    PANEL3D_DRAG_ABSOLUTE_FLOOR,
    _body_force_level,
    panel3d_mesh_checks,
)
from ventorum.panel3d.images import ground_plane_parameters

_ALPHA = math.radians(4.0)
_V_INF = 30.0
_RHO = 1.225


def _settings(**changes) -> SolverSettings:
    """Return small 3D panel settings for the body tests."""
    values = dict(solver_type="panel3d", n_panels=4, n_chord=4)
    values.update(changes)
    return SolverSettings(**values)


def _condition(**changes) -> FlightCondition:
    """Return the test flight condition [rad, m/s, kg/m^3]."""
    values = dict(V_inf=_V_INF, alpha=_ALPHA, rho=_RHO)
    values.update(changes)
    return FlightCondition(**values)


def _body(name: str = "Fuselage", **changes) -> SlenderBody:
    """Return a spheroid body of length 6 m and diameter 1 m on the x axis."""
    values = dict(
        name=name,
        x=[0.0, 3.0, 6.0],
        width=[0.0, 1.0, 0.0],
        height=[0.0, 1.0, 0.0],
        profile="spheroid",
    )
    values.update(changes)
    return SlenderBody(**values)


def _wing(name: str = "Wing", z: float = 2.0, x: float = 0.0, y: float = 0.0) -> LiftingSurface:
    """Return a rectangular symmetric wing of semi-span 2 m and chord 1 m."""
    return LiftingSurface(
        name=name,
        semi_span=2.0,
        sections=[WingSection(y_frac=0.0, chord=1.0), WingSection(y_frac=1.0, chord=1.0)],
        is_symmetric=True,
        position=np.array([x, y, z]),
    )


def _aircraft(surfaces, bodies, **changes) -> Aircraft:
    """Return an aircraft with the given surfaces and bodies."""
    return Aircraft(name="A", surfaces=list(surfaces), bodies=list(bodies), **changes)


def _body_references() -> dict:
    """Return the reference values of the spheroid body mesh tests."""
    return dict(S_ref=math.pi / 4.0, b_ref=1.0, c_ref=6.0, ref_point=np.array([3.0, 0.0, 0.0]))


# --------------------------------------------------------------------------
# Item 1: release rule
# --------------------------------------------------------------------------

def test_analyze_body_alone():
    """A body alone is solved by vt.analyze with the 3D panel method."""
    ac = _aircraft([], [_body()], **_body_references())
    result = vt.analyze(ac, condition=_condition(), settings=_settings())
    assert result.converged
    assert abs(result.totals.CL) < 1e-9
    assert math.isfinite(result.totals.Cm)
    mesh = result.details["mesh"]
    assert result.details["cp"].shape[0] == mesh.panels.shape[0]
    assert np.unique(mesh.component).size == 1


def test_analyze_wing_with_clear_body():
    """A body clear of the wing is solved and merged after the wing mesh."""
    ac = _aircraft([_wing(z=2.0)], [_body()])
    result = vt.analyze(ac, condition=_condition(), settings=_settings())
    assert result.converged
    assert math.isfinite(result.totals.CL)
    assert math.isfinite(result.totals.Cm)
    mesh = result.details["mesh"]
    assert np.unique(mesh.component).size == 2
    assert result.details["cp"].shape[0] == mesh.panels.shape[0]
    assert result.totals.trust is not None


def test_analyze_wing_body_junction_is_refused():
    """A wing that touches or enters a body is refused as a junction."""
    ac = _aircraft([_wing(z=0.0)], [_body()])
    with pytest.raises(ValidityError, match="junction") as exc:
        vt.analyze(ac, condition=_condition(), settings=_settings())
    assert "Fuselage" in str(exc.value)
    assert "Wing" in str(exc.value)


def test_body_support_refuses_wing_touching_body_top_at_one_point():
    """A wing that touches the body top at one point is refused by the support check."""
    from ventorum.airfoil import airfoil
    from ventorum.bodies import check_body_support

    coords = np.asarray(airfoil("0012").coords)
    lower = coords[coords[:, 1] <= 0.0]
    lower = lower[np.argsort(lower[:, 0])]
    xs = np.linspace(2.5, 3.5, 4001)
    y_lower = np.interp(xs - 2.5, lower[:, 0], lower[:, 1])
    body_top = 0.5 * np.sqrt(1.0 - ((xs - 3.0) / 3.0) ** 2)
    z_touch = float(np.max(body_top - y_lower))
    wing = _wing(z=z_touch, x=2.5)
    ac = _aircraft([wing], [_body()])
    with pytest.raises(ValidityError, match="junction") as exc:
        check_body_support(ac, "panel3d")
    assert "Fuselage" in str(exc.value)
    assert "Wing" in str(exc.value)
    with pytest.raises(ValidityError, match="junction"):
        vt.analyze(ac, condition=_condition(), settings=_settings())


# --------------------------------------------------------------------------
# Item 2: loads, component loads and Trefftz note
# --------------------------------------------------------------------------

def test_component_loads_include_every_surface_and_body():
    """Check the per-component forces, moments and coefficients of a wing and a body."""
    ac = _aircraft([_wing(z=1.5)], [_body()])
    result = vt.analyze(ac, condition=_condition(), settings=_settings())
    loads = result.details["component_loads"]
    assert len(loads) == 2
    assert [load.name for load in loads] == ["Wing", "Fuselage"]
    assert [load.kind for load in loads] == ["surface", "body"]
    for load in loads:
        assert np.asarray(load.force).shape == (3,)
        assert np.asarray(load.moment).shape == (3,)
        assert math.isfinite(load.CL) and math.isfinite(load.Cm)
    body = loads[1]
    assert np.linalg.norm(body.moment) > 0.0
    assert abs(body.Cm) > 1e-4
    # The component loads add up to the totals: forces [N], moments [N m] and coefficients.
    force = sum(np.asarray(load.force) for load in loads)
    moment = sum(np.asarray(load.moment) for load in loads)
    q_inf = 0.5 * _RHO * _V_INF**2
    alpha = _ALPHA
    u_hat = np.array([math.cos(alpha), 0.0, math.sin(alpha)])
    l_hat = np.array([-math.sin(alpha), 0.0, math.cos(alpha)])
    y_hat = np.cross(l_hat, u_hat)
    s_ref, b_ref, c_ref = ac.S_ref, ac.b_ref, ac.c_ref
    assert float(force @ l_hat) / (q_inf * s_ref) == pytest.approx(result.totals.CL, abs=1e-10)
    assert float(force @ u_hat) / (q_inf * s_ref) == pytest.approx(result.totals.CDi_nearfield, abs=1e-10)
    assert float(force @ y_hat) / (q_inf * s_ref) == pytest.approx(result.totals.CY, abs=1e-10)
    assert -moment[0] / (q_inf * s_ref * b_ref) == pytest.approx(result.totals.Cl, abs=1e-10)
    assert moment[1] / (q_inf * s_ref * c_ref) == pytest.approx(result.totals.Cm, abs=1e-10)
    assert -moment[2] / (q_inf * s_ref * b_ref) == pytest.approx(result.totals.Cn, abs=1e-10)
    for load_name, total_name in (("CL", "CL"), ("CD_pressure", "CDi_nearfield"), ("CY", "CY"),
                                  ("Cl", "Cl"), ("Cm", "Cm"), ("Cn", "Cn")):
        assert sum(getattr(load, load_name) for load in loads) == pytest.approx(
            getattr(result.totals, total_name), abs=1e-10
        )


def test_component_loads_of_a_body_alone_and_no_wake():
    """A body alone has one component load and no Trefftz induced drag (it has no wake)."""
    ac = _aircraft([], [_body()], **_body_references())
    result = vt.analyze(ac, condition=_condition(), settings=_settings())
    loads = result.details["component_loads"]
    assert len(loads) == 1
    assert loads[0].name == "Fuselage" and loads[0].kind == "body"
    assert result.totals.CDi == 0.0
    assert loads[0].CL == pytest.approx(result.totals.CL, abs=1e-14)
    notes = list(result.details["notes"]) + list(result.totals.trust.warnings)
    assert any("no wake" in msg for msg in notes)
    assert any("carry-over" in msg and "junction" in msg for msg in notes)


def test_wing_only_result_has_no_component_loads():
    """A case without a body keeps the base result fields (no component_loads key)."""
    ac = _aircraft([_wing(z=1.5)], [])
    result = vt.analyze(ac, condition=_condition(), settings=_settings())
    assert "component_loads" not in result.details


# --------------------------------------------------------------------------
# Item 3: half mesh selection
# --------------------------------------------------------------------------

def test_half_mesh_for_centreline_body_and_symmetric_flow():
    """A centreline body and a symmetric flow use the half mesh, equal to the full mesh."""
    ac = _aircraft([_wing(z=1.5)], [_body()])
    half = vt.analyze(ac, condition=_condition(), settings=_settings())
    full = vt.analyze(ac, condition=_condition(), settings=_settings(use_symmetry=False))
    assert half.symmetry_used is True
    assert half.details["mesh"].half is True
    assert full.symmetry_used is False
    assert full.details["mesh"].half is False
    assert half.totals.CL == pytest.approx(full.totals.CL, rel=1e-8, abs=1e-10)
    assert half.totals.Cm == pytest.approx(full.totals.Cm, rel=1e-8, abs=1e-10)
    assert half.totals.CDi == pytest.approx(full.totals.CDi, rel=1e-8, abs=1e-10)
    # The component loads of the half mesh also match the full mesh.
    for part_half, part_full in zip(half.details["component_loads"], full.details["component_loads"]):
        assert part_half.CL == pytest.approx(part_full.CL, rel=1e-8, abs=1e-10)
        assert part_half.Cm == pytest.approx(part_full.Cm, rel=1e-8, abs=1e-10)


def test_half_mesh_for_centreline_body_alone():
    """A centreline body alone with a symmetric flow uses the half mesh."""
    ac = _aircraft([], [_body()], **_body_references())
    result = vt.analyze(ac, condition=_condition(), settings=_settings())
    assert result.symmetry_used is True
    assert result.details["mesh"].half is True


@pytest.mark.parametrize("changes", [
    {"position": np.array([0.0, 1.0, 0.0])},
    {"mirror_y": True},
    {"roll": 0.1},
    {"yaw": 0.1},
])
def test_full_mesh_for_body_off_centreline_or_rotated(changes):
    """A body off the centreline, mirrored, rolled or yawed uses the full mesh."""
    ac = _aircraft([_wing(z=1.5)], [_body(**changes)])
    result = vt.analyze(ac, condition=_condition(), settings=_settings())
    assert result.symmetry_used is False
    assert result.details["mesh"].half is False


def test_full_mesh_for_sideslip_or_antisymmetric_control():
    """Sideslip or an antisymmetric control makes the mesh full."""
    ac = _aircraft([_wing(z=1.5)], [_body()])
    slipped = vt.analyze(ac, condition=_condition(beta=math.radians(2.0)), settings=_settings())
    assert slipped.symmetry_used is False
    assert slipped.details["mesh"].half is False

    wing = _wing(z=1.5)
    wing.controls = [ControlSurface(
        name="ail", eta_start=0.5, eta_end=1.0, deflection=0.2, symmetric=False,
    )]
    aileron = vt.analyze(_aircraft([wing], [_body()]), condition=_condition(), settings=_settings())
    assert aileron.symmetry_used is False
    assert aileron.details["mesh"].half is False


# --------------------------------------------------------------------------
# Item 4: body trust rules, panel budget, mesh-error estimate and clearance
# --------------------------------------------------------------------------

def _sphere(name: str = "Sphere", radius: float = 0.5, **changes) -> SlenderBody:
    """Return a spheroid body that is a sphere of the given radius centered at the origin."""
    values = dict(
        name=name,
        x=[-radius, 0.0, radius],
        width=[0.0, 2.0 * radius, 0.0],
        height=[0.0, 2.0 * radius, 0.0],
        profile="spheroid",
    )
    values.update(changes)
    return SlenderBody(**values)


def test_body_resolution_trust_rule_from_coarse_mesh(monkeypatch):
    """A coarse body mesh gets the graded body resolution penalty and the body mesh warning."""
    import ventorum.panel3d.body_mesh as body_mesh_module
    import ventorum.solvers.panel3d as solver_module

    def coarse(body, half=False):
        return body_mesh_module.mesh_body(body, n_rings=8, n_circ=8, half=half)

    default = vt.analyze(
        _aircraft([], [_body()], **_body_references()), condition=_condition(), settings=_settings()
    )
    info = default.details["mesh_stats"]["body_meshes"][0]
    assert default.totals.trust.factors["body_resolution"] == pytest.approx(
        _graded_body_penalty(info["volume_error"], "spheroid"), abs=1e-12)
    assert default.totals.trust.factors["body_resolution"] < 1.0 - 0.85
    assert not any(msg.startswith("Body mesh error") for msg in default.totals.trust.warnings)
    monkeypatch.setattr(solver_module, "mesh_body", coarse)
    result = vt.analyze(
        _aircraft([], [_body()], **_body_references()), condition=_condition(), settings=_settings()
    )
    info = result.details["mesh_stats"]["body_meshes"][0]
    assert result.totals.trust.factors["body_resolution"] == pytest.approx(
        _graded_body_penalty(info["volume_error"], "spheroid"), abs=1e-12)
    assert result.totals.trust.factors["body_resolution"] > 1.0 - 0.65
    coarse_warning = [msg for msg in result.totals.trust.warnings if msg.startswith("Body mesh error")]
    assert any("Fuselage" in msg for msg in coarse_warning)
    assert all("fineness 4 to 16" not in msg for msg in coarse_warning)


@pytest.mark.parametrize(("n_rings", "n_circ", "use_symmetry", "penalised"), [
    (31, 32, True, True),
    (32, 32, True, False),
    (32, 31, False, True),
    (32, 32, False, False),
])
def test_body_resolution_trust_rule_boundary(monkeypatch, n_rings, n_circ, use_symmetry, penalised):
    """The solver records the base mesh counts; the count rule without a volume error compares them."""
    import ventorum.panel3d.body_mesh as body_mesh_module
    import ventorum.solvers.panel3d as solver_module

    def fixed(body, half=False):
        return body_mesh_module.mesh_body(body, n_rings=n_rings, n_circ=n_circ, half=half)

    monkeypatch.setattr(solver_module, "mesh_body", fixed)
    result = vt.analyze(
        _aircraft([], [_body()], **_body_references()),
        condition=_condition(),
        settings=_settings(use_symmetry=use_symmetry),
    )
    info = result.details["mesh_stats"]["body_meshes"][0]
    assert info["n_rings"] == n_rings
    assert info["n_circ"] == n_circ
    # The solver result uses the graded rule (small error at these counts: no warning).
    assert result.totals.trust.factors["body_resolution"] == pytest.approx(
        _graded_body_penalty(info["volume_error"], "spheroid"), abs=1e-12)
    assert not any(msg.startswith(("Body mesh error", "Coarse body mesh")) for msg in result.totals.trust.warnings)
    # A direct call without the volume error uses the count rule (31 penalised, 32 not).
    entry = {key: info[key] for key in ("name", "n_rings", "n_circ")}
    penalties, warnings_list, _ = panel3d_mesh_checks({"body_meshes": [entry]})
    warned = any("Coarse body mesh" in msg for msg in warnings_list)
    if penalised:
        assert penalties["body_resolution"] == pytest.approx(0.20)
        assert warned
    else:
        assert "body_resolution" not in penalties
        assert not warned


def _wing_rule_texts(trust) -> list[str]:
    """Return the warnings of a body result that belong to wing rules only."""
    markers = (
        "Coarse spanwise mesh",
        "Predicted error",
        "Chordwise bias of the panel method",
        "Morino Kutta condition",
        "Near-field pressure drag",
        "far-field kernel",
        "Near field and far field do not agree",
        "The wake length",
    )
    return [msg for msg in trust.warnings if any(marker in msg for marker in markers)]


def test_body_alone_coarse_body_mesh_lowers_the_rating_by_the_body_rule(monkeypatch):
    """The body resolution rule, not the wing error model, rates a coarse body mesh."""
    import ventorum.panel3d.body_mesh as body_mesh_module
    import ventorum.solvers.panel3d as solver_module

    def coarse(body, half=False):
        return body_mesh_module.mesh_body(body, n_rings=16, n_circ=16, half=half)

    monkeypatch.setattr(solver_module, "mesh_body", coarse)
    ac = _aircraft([], [_body()], **_body_references())
    default = vt.analyze(ac, condition=_condition(), settings=SolverSettings(solver_type="panel3d"))
    small = vt.analyze(ac, condition=_condition(), settings=_settings())
    for result in (default, small):
        trust = result.totals.trust
        info = result.details["mesh_stats"]["body_meshes"][0]
        penalty = _graded_body_penalty(info["volume_error"], "spheroid")
        assert trust.factors["body_resolution"] == pytest.approx(penalty, abs=1e-12)
        assert trust.score == pytest.approx(1.0 - penalty, abs=1e-12)
        assert trust.rating == "MODERATE"
        assert "error_model" not in trust.factors
        assert any(msg.startswith("Body mesh error") and "Fuselage" in msg for msg in trust.warnings)
        assert _wing_rule_texts(trust) == []
    assert default.totals.trust.rating == small.totals.trust.rating
    assert default.totals.trust.score == small.totals.trust.score


def test_body_resolution_recommendation_names_the_settings_and_respects_the_cap():
    """The coarse body mesh advice names the settings and does not advise a refused default."""
    coarse = {"body_meshes": [{"name": "Fus", "n_rings": 16, "n_circ": 16}]}
    _, _, recommendations = panel3d_mesh_checks(coarse)
    advice = " ".join(recommendations)
    assert "panel_body_n_rings" in advice and "panel_body_n_circ" in advice
    assert "Use the default body mesh counts" in advice

    refused = {"body_meshes": [
        {"name": "F20", "n_rings": 24, "n_circ": 24, "default_mesh_refused": True},
    ]}
    _, _, recommendations = panel3d_mesh_checks(refused)
    advice = " ".join(recommendations)
    assert "panel_body_n_rings" in advice and "panel_body_n_circ" in advice
    assert "Use the default body mesh counts" not in advice
    assert "2000" in advice


def _predicted_body_error(volume_error: float, profile: str, corner_sum: float = 0.0) -> float:
    """Return the predicted Munk moment error [-] of a volume error [-], a body profile and the corner sum of the mesh [-]."""
    from ventorum.core.trust import _PANEL3D_BODY_CORNER_ERROR, _PANEL3D_BODY_VOLUME_FACTOR

    return _PANEL3D_BODY_VOLUME_FACTOR[profile] * abs(volume_error) + _PANEL3D_BODY_CORNER_ERROR * corner_sum


def _graded_body_penalty(volume_error: float, profile: str, corner_sum: float = 0.0) -> float:
    """Return the graded body mesh penalty [-] of the same input."""
    from ventorum.core.trust import error_score

    return 1.0 - error_score(_predicted_body_error(volume_error, profile, corner_sum))


def test_body_mesh_penalty_is_graded_from_the_volume_error():
    """The body mesh penalty is graded from the enclosed-volume error and the factor of the profile."""
    from ventorum.core.trust import _PANEL3D_BODY_VOLUME_FACTOR, error_band, error_score

    assert set(_PANEL3D_BODY_VOLUME_FACTOR) == {"linear", "spheroid"}
    assert _PANEL3D_BODY_VOLUME_FACTOR["linear"] >= _PANEL3D_BODY_VOLUME_FACTOR["spheroid"] >= 1.0
    fine = {"body_meshes": [{"name": "S", "n_rings": 32, "n_circ": 32, "profile": "spheroid",
                             "volume_error": -0.0088}]}
    penalties, warnings_list, recommendations = panel3d_mesh_checks(fine)
    assert penalties["body_resolution"] == pytest.approx(_graded_body_penalty(-0.0088, "spheroid"), abs=1e-15)
    assert 0.0 < penalties["body_resolution"] < 1.0 - 0.85
    assert not any(msg.startswith(("Body mesh error", "Coarse body mesh")) for msg in warnings_list)
    assert recommendations == []

    coarse = {"body_meshes": [{"name": "S", "n_rings": 16, "n_circ": 16, "profile": "spheroid",
                               "volume_error": -0.035}]}
    penalties, warnings_list, recommendations = panel3d_mesh_checks(coarse)
    predicted = _PANEL3D_BODY_VOLUME_FACTOR["spheroid"] * 0.035
    assert penalties["body_resolution"] == pytest.approx(1.0 - error_score(predicted), abs=1e-15)
    body_warnings = [msg for msg in warnings_list if msg.startswith("Body mesh error")]
    assert len(body_warnings) == 1
    assert "'S'" in body_warnings[0] and f"band {error_band(predicted)}" in body_warnings[0]
    assert "validation/panel3d_body_mesh.py" in body_warnings[0]
    advice = " ".join(recommendations)
    assert "panel_body_n_rings" in advice and "panel_body_n_circ" in advice

    # The linear profile has its own factor, and the worst body sets the penalty.
    linear = {"name": "L", "n_rings": 24, "n_circ": 24, "profile": "linear", "volume_error": -0.0114}
    penalties, _, _ = panel3d_mesh_checks({"body_meshes": [coarse["body_meshes"][0], linear]})
    worst = max(_PANEL3D_BODY_VOLUME_FACTOR["spheroid"] * 0.035, _PANEL3D_BODY_VOLUME_FACTOR["linear"] * 0.0114)
    assert penalties["body_resolution"] == pytest.approx(1.0 - error_score(worst), abs=1e-15)


def test_body_mesh_penalty_of_a_linear_body_grows_with_its_corner_sum():
    """The predicted error of a linear body has a part for its corners, and the warning names the largest one.

    Regression: the rule read the volume error only, so a body with a
    corner of 59 deg had the rating of a body without corners.
    """
    def check(corner_sum: float, corner_deg: float = 30.0, volume_error: float = -0.0064):
        info = {"name": "Hull", "n_rings": 32, "n_circ": 32, "profile": "linear", "volume_error": volume_error,
                "corner_deg": corner_deg, "corner_sum": corner_sum}
        penalties, messages, advice = panel3d_mesh_checks({"body_meshes": [info]})
        return penalties["body_resolution"], [msg for msg in messages if msg.startswith("Body mesh error")], advice

    from ventorum.core.trust import _rating_from_score

    ratings = {}
    for corner_sum in (0.0, 0.05, 0.2, 0.6, 1.0, 2.0):
        penalty, messages, advice = check(corner_sum)
        assert penalty == pytest.approx(_graded_body_penalty(-0.0064, "linear", corner_sum), abs=1e-15)
        ratings[corner_sum] = _rating_from_score(1.0 - penalty)
        assert len(messages) == int(ratings[corner_sum] != "HIGH")
        for text in messages:
            assert "largest corner 30 deg" in text and "--corner-table" in text
        # A finer mesh makes the part of a corner smaller only slowly: the advice also says what else does.
        assert any("panel_body_n_rings" in text and "give more stations" in text for text in advice) == (corner_sum >= 0.2)
    assert list(ratings.values()) == ["HIGH", "HIGH", "MODERATE", "LOW", "LOW", "UNRELIABLE"]
    # Without a corner the text and the advice do not name one.
    _, messages, advice = check(0.0, 0.0, -0.0255)
    assert len(messages) == 1 and "corner" not in messages[0] and not any("corner" in text for text in advice)


def test_the_corner_of_a_body_with_a_wing_counts_once():
    """The force at a corner is in the drag comparison of a wing with a body too: the larger penalty counts.

    A body alone has the force check, which allows for the corner. There the
    two penalties add.
    """
    def check(corner_sum: float, near: float, **stats):
        info = {"name": "Hull", "profile": "linear", "volume_error": -0.0064, "corner_deg": 59.0, "corner_sum": corner_sum}
        found = panel3d_mesh_checks({"body_meshes": [info], **stats}, 0.01, near, None, error_model=True)[0]
        return found["mesh_resolution"], found["body_resolution"]

    volume = _graded_body_penalty(-0.0064, "linear")
    for corner_sum in (0.0, 0.2, 0.5, 1.0, 2.0):
        corner_part = _graded_body_penalty(-0.0064, "linear", corner_sum) - volume
        assert check(corner_sum, 0.01) == (0.0, pytest.approx(volume + corner_part, abs=1e-12))
        drag, body = check(corner_sum, 0.02)
        assert drag == pytest.approx(0.40)
        assert drag + body == pytest.approx(volume + max(0.40, corner_part), abs=1e-12)
        # Alone, the level at a corner of 59 deg is 0.65.
        drag, body = check(corner_sum, 0.71, body_only=True)
        assert (drag, body) == (pytest.approx(0.40), pytest.approx(volume + corner_part, abs=1e-12))


@pytest.mark.parametrize("changes, convex_deg, concave_deg", [
    # A round nose cone of 45 deg and a tail cone of atan(0.5 / 2.5).
    (dict(x=[0.0, 0.5, 3.5, 6.0], width=[0.0, 1.0, 1.0, 0.0], height=[0.0, 1.0, 1.0, 0.0]), 45.0, 0.0),
    # A double cone: the turn is the sum of the two half angles.
    (dict(x=[0.0, 1.0, 3.0], width=[0.0, 1.0, 0.0], height=[0.0, 1.0, 0.0]),
     math.degrees(math.atan(0.5) + math.atan(0.25)), 0.0),
    # Elliptic sections: the larger of the side and of the top.
    (dict(x=[0.0, 1.0, 4.0, 6.0], width=[0.0, 0.4, 0.4, 0.0], height=[0.0, 1.2, 1.2, 0.0]), math.degrees(math.atan(0.6)), 0.0),
    (dict(x=[0.0, 1.0, 4.0, 6.0], width=[0.0, 1.2, 1.2, 0.0], height=[0.0, 0.4, 0.4, 0.0]), math.degrees(math.atan(0.6)), 0.0),
    # A bend of the axis turns the top and the bottom. The upper side of a drooped nose has the larger corner.
    (dict(x=[0.0, 1.0, 4.0, 6.0], width=[0.0, 1.0, 1.0, 0.0], height=[0.0, 1.0, 1.0, 0.0], centerline_z=[-0.3, 0.0, 0.0, 0.0]),
     math.degrees(math.atan(0.8)), 0.0),
    # A bend in the middle of a cylinder is a convex corner on one side and a concave one on the other side.
    (dict(x=[0.0, 2.0, 5.0], width=[1.0, 1.0, 1.0], height=[1.0, 1.0, 1.0], centerline_z=[-0.4, 0.0, 0.0]),
     math.degrees(math.atan(0.2)), math.degrees(math.atan(0.2))),
    # The corner at a waist is concave, and the corners beside it are convex.
    (dict(x=[0.0, 2.0, 2.5, 3.0, 5.0], width=[0.0, 1.0, 0.4, 1.0, 0.0], height=[0.0, 1.0, 0.4, 1.0, 0.0]),
     math.degrees(math.atan(0.25) + math.atan(0.6)), 2.0 * math.degrees(math.atan(0.6))),
    # The rim of a blunt end does not count.
    (dict(x=[0.0, 2.0, 6.0], width=[0.0, 1.0, 1.0], height=[0.0, 1.0, 1.0]), math.degrees(math.atan(0.25)), 0.0),
    (dict(x=[0.0, 6.0], width=[1.0, 1.0], height=[1.0, 1.0]), 0.0, 0.0),
    (dict(x=[0.0, 3.0, 6.0], width=[0.0, 1.0, 0.0], height=[0.0, 1.0, 0.0], profile="spheroid"), 0.0, 0.0),
])
def test_the_largest_corners_of_a_body(changes, convex_deg, concave_deg):
    """A corner is the largest turn of a generator, toward or away from the axis, at any size, position and attitude."""
    from ventorum.panel3d.body_mesh import _body_corners

    body = SlenderBody(name="Corner", **changes)
    moved = dataclasses.replace(body, x=3.0 + 10.0 * body.x, width=10.0 * body.width, height=10.0 * body.height, position=[1.0, 2.0, 3.0],
                    centerline_z=None if body.centerline_z is None else 10.0 * body.centerline_z, pitch=0.1, yaw=0.2, mirror_y=True)
    found = [_body_corners(case, 8, 24) for case in (body, moved)]
    for corners in found:
        assert corners["corner_deg"] == pytest.approx(convex_deg, abs=1e-9)
        assert corners["concave_deg"] == pytest.approx(concave_deg, abs=1e-9)
        assert (corners["corner_sum"] > 0.0) == (convex_deg > 0.0)
    assert found[1]["corner_sum"] == pytest.approx(found[0]["corner_sum"], rel=1e-9)


def test_the_corner_sum_follows_the_rings_near_a_corner():
    """Each convex corner adds the square of its turn, its section and a power of the longest ring near it.

    With 4 intervals the rings after a corner at 1.2 m end at 1.318, 4.5
    and 7.682 m. The short ring at the corner does not hide the long one
    behind it. A body with more stations has short rings at the same count.
    The sum is relative to the Munk moment, so it is over k2 - k1.
    """
    from ventorum.bodies import lamb_factor
    from ventorum.panel3d.body_mesh import _body_corners

    def corner_sum(x, d, count: int) -> float:
        return _body_corners(SlenderBody(name="Rings", x=x, width=d, height=d), count, 32)["corner_sum"]

    turn = math.atan(0.5 / 1.2)
    order = (math.pi - turn) / (math.pi + turn)

    def long_ring(length: float) -> float:
        """Return the second one of 4 cosine intervals of a body [m]."""
        return 0.5 * length * (math.cos(0.25 * math.pi) - math.cos(0.5 * math.pi))

    expected = (turn / math.radians(45.0)) ** 2 * long_ring(9.0) ** order / lamb_factor(9.0)
    assert corner_sum([0.0, 1.2, 9.0], [0.0, 1.0, 1.0], 4) == pytest.approx(expected, rel=1e-12)
    # The area at the corner counts as a part of the largest one. The corner of the flare at 9 m is concave.
    expected = (turn / math.radians(45.0)) ** 2 * 0.25 * long_ring(9.5) ** order / lamb_factor(9.5 / 2.0)
    assert corner_sum([0.0, 1.2, 9.0, 9.5], [0.0, 1.0, 1.0, 2.0], 4) == pytest.approx(expected, rel=1e-12)
    # A body near a sphere has no Munk moment, and one that is wider than long has no prolate spheroid. The sum is
    # large there, but finite.
    for length in (1.0, 0.7):
        assert 5.0 < corner_sum([0.0, 0.5 * length, length], [0.0, 1.0, 0.0], 4) < 50.0
    sums = [corner_sum([0.0, 1.2, 9.0], [0.0, 1.0, 1.0], count) for count in (4, 8, 16, 32, 64)]
    assert sums == sorted(sums, reverse=True) and sums[-1] < 0.2 * sums[0]
    stations = np.concatenate([[0.0], np.linspace(1.2, 9.0, 40)])
    assert corner_sum(stations, np.minimum(stations / 1.2, 1.0), 4) < 1.2 * sums[2]


def _moment_error(body: SlenderBody, n_rings: int, n_circ: int):
    """Return the error of the Munk moment [-] against the boundary solution of the script, and the totals of the solve."""
    from validation import panel3d_body_mesh as script

    totals = vt.analyze(_body_aircraft(body), condition=_condition(), settings=SolverSettings(
        solver_type="panel3d", panel_body_n_rings=n_rings, panel_body_n_circ=n_circ)).totals
    return float(totals.Cm) / script._corner_moment(body) - 1.0, totals


@pytest.mark.parametrize("x, diameter", [
    ([0.0, 3.0, 12.0, 14.0], [0.0, 1.0, 1.0, 0.0]), ([0.0, 0.6, 1.5, 7.0, 9.0], [0.0, 0.7, 1.0, 1.0, 0.0])],
    ids=["missile", "torpedo"])
def test_few_axial_intervals_lower_the_rating_of_a_linear_body(x, diameter):
    """The volume of a linear body does not change with the axial count, but the error of its moment does.

    Regression: with 4 intervals the moment was 7 % and 8 % too low, and the
    rating was HIGH, as with 16 intervals.
    """
    body = SlenderBody(name="Hull", x=x, width=diameter, height=diameter)
    errors, ratings = [], []
    for count in (4, 8, 16):
        error, totals = _moment_error(body, count, 32)
        errors.append(abs(error))
        ratings.append(totals.trust.rating)
    assert errors[0] > 0.05 > errors[1] > 0.02 and errors == sorted(errors, reverse=True)
    assert ratings == ["LOW", "MODERATE", "MODERATE"]


def test_a_corner_counts_more_on_a_short_body():
    """The Munk moment of a short body is small, so its corners give a larger relative error.

    The moment of this double cone of three diameters is 8 % too low on the
    default mesh, and 11 % with 16 axial intervals. Regression: a sum over
    the corners alone gave 4.6 % on the default mesh, and the rating MODERATE.
    """
    body = SlenderBody(name="Short", x=[0.0, 0.6, 3.0], width=[0.0, 1.0, 0.0], height=[0.0, 1.0, 0.0])
    for count in (16, 32):
        error, totals = _moment_error(body, count, 32)
        assert 0.05 < abs(error) < 0.15 and totals.trust.rating == "LOW"


def test_few_base_intervals_do_not_lower_the_rating_of_a_body_with_many_stations():
    """Each station is a ring, so a smooth body with 37 stations has short rings also with 4 base intervals."""
    s = np.linspace(0.0, np.pi, 37)
    diameter = np.sin(s)
    diameter[[0, -1]] = 0.0
    body = SlenderBody(name="Smooth", x=3.0 * (1.0 - np.cos(s)), width=diameter, height=diameter)
    # The cross value minus the axial value of the added mass over the density [m^3], from a separate program
    # (Green's formula for the potential on the generator, converged to seven digits).
    exact = 2.7340518 * math.sin(2.0 * _ALPHA) / (math.pi / 4.0 * 6.0)
    scores = []
    for count in (4, 16):
        totals = vt.analyze(_body_aircraft(body), condition=_condition(), settings=SolverSettings(
            solver_type="panel3d", panel_body_n_rings=count, panel_body_n_circ=24)).totals
        assert abs(totals.Cm / exact - 1.0) < 0.02 and totals.trust.rating == "HIGH"
        scores.append(totals.trust.score)
    assert scores[0] == pytest.approx(scores[1], abs=0.01)


@pytest.mark.parametrize("reverse", [False, True], ids=["flare", "rear step"])
def test_a_concave_corner_gives_no_false_alarm_of_the_force_check(reverse):
    """The level of the pressure force follows the largest corner of either kind.

    The hull has a flare of 35 deg and convex corners of up to 15 deg.
    Regression: the level read the convex corners only, so correct solutions
    were LOW with the text "probably a wrong solution".
    """
    from validation import panel3d_body_mesh as script

    x, diameter = (np.array(values) for values in script.WRONG_HULLS["hull of 9 D with a flare"])
    if reverse:
        x, diameter = x[-1] - x[::-1], diameter[::-1]
    body = SlenderBody(name="Flare", x=x, width=diameter, height=diameter)
    for count in (16, 24):
        error, totals = _moment_error(body, count, 24)
        assert abs(error) < 0.05
        # The force is above the level of the convex corners.
        assert abs(totals.CDi_nearfield) > 0.30 * (15.0 / 40.0) ** 2
        assert totals.trust.factors["mesh_resolution"] == 0.0 and totals.trust.rating == "MODERATE"
        assert not _force_messages(totals.trust.warnings)


@pytest.mark.parametrize(("rings", "circ", "rating"), [(32, 32, "HIGH"), (16, 16, "MODERATE"), (4, 16, "LOW")])
def test_body_alone_rating_follows_the_volume_error_of_its_mesh(rings, circ, rating):
    """The solver records the volume error of each body mesh, and the rating follows it."""
    from ventorum.panel3d.body_mesh import mesh_body
    from ventorum.panel3d.mesh import check_mesh

    ac = _aircraft([], [_body()], **_body_references())
    result = vt.analyze(ac, condition=_condition(), settings=SolverSettings(
        solver_type="panel3d", panel_body_n_rings=rings, panel_body_n_circ=circ))
    info = result.details["mesh_stats"]["body_meshes"][0]
    expected = 2.0 * check_mesh(mesh_body(_body(), n_rings=rings, n_circ=circ, half=True))["volume"]
    expected = expected / _body().volume() - 1.0
    assert info["profile"] == "spheroid"
    assert info["volume_error"] == pytest.approx(expected, rel=1e-10, abs=1e-15)
    assert info["volume_error"] < 0.0
    trust = result.totals.trust
    assert trust.factors["body_resolution"] == pytest.approx(
        _graded_body_penalty(info["volume_error"], "spheroid"), abs=1e-12)
    assert trust.score == pytest.approx(1.0 - trust.factors["body_resolution"], abs=1e-12)
    assert trust.rating == rating


def test_volume_factor_script_derives_the_factors_from_the_measurement():
    """The volume table script derives each factor as the 90th percentile of the ratio, rounded up."""
    from validation import panel3d_body_mesh

    spheroid = [0.5, 1.0, 1.1, 1.2, 1.31]
    linear = [1.5, 2.0, 3.0, 6.0]
    rows = ([{"profile": "spheroid", "ratio": r} for r in spheroid]
            + [{"profile": "linear", "ratio": r} for r in linear])
    factors = panel3d_body_mesh.derive_volume_factors(rows)
    for profile, ratios in (("spheroid", spheroid), ("linear", linear)):
        value = float(np.percentile(ratios, 90.0))
        # Rounded up to 0.05 (a round-off of 1e-9 of the percentile does not round up).
        assert factors[profile] >= value - 1e-9
        assert factors[profile] - value < 0.05
        assert factors[profile] == pytest.approx(round(factors[profile] / 0.05) * 0.05, abs=1e-12)


@pytest.mark.slow
def test_body_trust_constants_match_the_measurements():
    """The volume factors and the ground note range of the body trust rules match their measurement."""
    from validation import panel3d_body_mesh

    from ventorum.core import trust

    rows = panel3d_body_mesh.measure_volume_table()
    assert panel3d_body_mesh.derive_volume_factors(rows)["spheroid"] == trust._PANEL3D_BODY_VOLUME_FACTOR["spheroid"]
    # The rule also predicts the error of the linear bodies, with 4 and 8 axial intervals too. The volume error
    # does not see these counts. Regression: 8 of the 18 meshes with few intervals were in a better band than
    # their error, and the largest error was 3.4 times the predicted one.
    many, few = panel3d_body_mesh.split_by_intervals([row for row in rows if row["profile"] == "linear"])
    assert {row["n_rings"] for row in few} == {4, 8}
    for group, high in ((many, 0), (few, 5)):
        counts = panel3d_body_mesh.count_predictions(group)
        assert counts["high"] <= high and counts["higher"] == 0
        assert counts["largest"] < panel3d_body_mesh.LARGEST_MISS
    ground = panel3d_body_mesh.measure_ground_bias()
    assert all(row["error"] < 0.0 for row in ground)
    assert panel3d_body_mesh.derive_ground_range(ground) == tuple(trust._PANEL3D_BODY_GROUND_BIAS_PERCENT)


@pytest.mark.parametrize(("x", "diameter", "added_mass"), [
    ([-2.5, 0.0, 3.0, 5.8], [0.0, 0.8, 0.8, 0.0], 2.2048798),
    ([0.0, 0.5, 7.5, 10.0], [0.0, 1.0, 1.0, 0.0], 5.6362379),
    ([0.0, 3.0, 6.0], [0.0, 1.0, 0.0], 1.3045524),
])
def test_the_reference_moment_of_the_force_level_script(x, diameter, added_mass):
    """The boundary solution with source rings agrees with a second method on bodies with corners.

    *added_mass* [m^3] is the cross value minus the axial value, divided by
    the density. It comes from a separate program with another equation:
    Green's formula for the potential on the generator, with Gauss panels that
    are graded toward each corner (converged to seven digits).
    """
    from validation import panel3d_body_mesh as script

    body = SlenderBody(name="Corner", x=x, width=diameter, height=diameter)
    scale = math.sin(2.0 * math.radians(script.ALPHA_DEG)) / (math.pi / 4.0 * max(diameter) ** 2 * body.length)
    assert script._corner_moment(body) == pytest.approx(added_mass * scale, rel=1e-3)


def test_force_level_script_derives_the_levels_from_the_rows():
    """The levels of a linear body come from the meshes with a small moment error only. Each level is rounded up."""
    from validation import panel3d_body_mesh as script

    def rows(corner: str, *values):
        other = {"corner_deg": "concave_deg", "concave_deg": "corner_deg"}[corner]
        return [{corner: turn, other: 0.0, "error": error, "force": force} for turn, error, force in values]

    few = [{"force": 0.021}, {"force": -0.0654}]
    # The forces of the meshes with a small moment error are 0.31 and 0.32 at a corner of 40 deg. A force below
    # the level of a spheroid does not count.
    corners = rows("corner_deg", (20.0, -0.049, -0.0775), (50.0, 0.012, 0.5), (40.0, -0.051, 0.55), (40.0, 0.2, -0.02),
                   (3.0, 0.01, 0.009))
    concave = rows("concave_deg", (20.0, 0.03, 0.03), (60.0, 0.06, 0.9))
    ground = [{"force": -0.0096}, {"force": 0.004}]
    assert script.derive_force_levels(few, corners, concave, ground) == {
        "note": 0.07, "linear": 0.4, "concave": 0.2, "spheroid": 0.01}
    # A force of exactly a multiple of the step is not rounded up.
    exact = rows("corner_deg", (40.0, 0.0, 0.4))
    assert script.derive_force_levels([{"force": 0.07}], exact, concave, ground)["linear"] == 0.4
    # The trust level is 0.30 at 40 deg, so 0.075 at 20 deg and 0.469 at 50 deg. For a concave corner it is 0.20.
    assert script.count_force_levels(corners) == {
        "right": 3, "right_above_note": 2, "right_above_level": 2, "wrong": 2, "wrong_above_note": 1, "wrong_above_level": 1}
    assert script.count_force_levels(concave) == {
        "right": 1, "right_above_note": 0, "right_above_level": 0, "wrong": 1, "wrong_above_note": 1, "wrong_above_level": 1}


def test_corner_table_script_derives_the_constants_from_the_rows():
    """The two constants of a linear body put the most rows in the band of their error and the fewest in a better one."""
    from ventorum.core import trust

    from validation import panel3d_body_mesh as script

    rows = []
    for volume in (0.0064, 0.0114, 0.0255):
        for corner_sum in (0.01, 0.1, 0.3, 0.6, 1.0, 2.5):
            # Errors just below the prediction of the factor 2.25 and the corner part 0.08.
            error = 0.999 * (2.25 * volume + 0.08 * corner_sum)
            rows.append({"corner_sum": corner_sum, "volume_error": -volume, "error": -error})
    model = script.derive_corner_model(rows)
    predicted = [model["volume_factor"] * abs(row["volume_error"]) + model["corner_error"] * row["corner_sum"] for row in rows]
    assert [trust.error_band(p) for p in predicted] == [trust.error_band(abs(row["error"])) for row in rows]
    # The ratings against the errors: right, one band too high, more than one too high, and too low.
    rated = [{"error": error, "rating": rating} for error, rating in [
        (0.01, "HIGH"), (-0.03, "MODERATE"), (-0.03, "HIGH"), (0.06, "HIGH"), (0.2, "HIGH"), (0.2, "LOW"), (0.06, "UNRELIABLE")]]
    assert script.count_ratings(rated) == {"right": 2, "high": 2, "higher": 2, "low": 1}
    # The same counts for the predicted error of the trust rule: 0.8 % and 5.6 % here.
    rows = [{"volume_error": -0.0064, "corner_sum": corner_sum, "error": error} for corner_sum, error in [
        (0.0, 0.012), (0.0, -0.03), (0.0, 0.06), (0.6, 0.01), (0.6, -0.1)]]
    counts = script.count_predictions(rows)
    assert {key: counts[key] for key in ("right", "high", "higher", "low")} == {"right": 2, "high": 1, "higher": 1, "low": 1}
    assert counts["largest"] == pytest.approx(0.06 / _predicted_body_error(0.0064, "linear"))
    # A mesh with 16 axial intervals does not count as one with few intervals.
    split = script.split_by_intervals([{"n_rings": count} for count in (4, 15, 16, 32)])
    assert [[row["n_rings"] for row in group] for group in split] == [[16, 32], [4, 15]]


def test_corner_table_counts_the_ratings_that_miss_the_moment_error():
    """A rating of MODERATE or HIGH misses a moment error of 5 % or more. A corner of exactly the limit is steep."""
    from validation import panel3d_body_mesh as script

    rows = [{"corner_deg": turn, "error": error, "rating": rating} for turn, error, rating in [
        (20.0, 0.03, "MODERATE"), (44.9, -0.06, "MODERATE"), (44.9, 0.06, "LOW"), (45.0, 0.05, "HIGH"),
        (59.0, -0.09, "MODERATE"), (59.0, 0.2, "UNRELIABLE"), (59.0, 0.0499, "HIGH")]]
    assert script.count_corner_ratings(rows) == {
        "ordinary": {"meshes": 3, "wrong": 2, "missed": 1}, "steep": {"meshes": 4, "wrong": 3, "missed": 2}}


@pytest.mark.slow
def test_body_force_levels_match_the_measurement():
    """The levels of the pressure force check follow from the measured forces of right and of wrong solutions."""
    from validation import panel3d_body_mesh as script

    few = script.measure_force_table()
    assert {row["profile"] for row in few} == {"linear", "spheroid"}
    corners, ground, wrong = script.measure_corner_table(), script.measure_smooth_ground(), script.measure_wrong_sources()
    concave = script.measure_corner_table(script.CONCAVE_COUNTS, script._concave_bodies())
    levels = script.derive_force_levels(few, corners, concave, ground)
    assert levels == {"note": _PANEL3D_BODY_FORCE_NOTE_LEVEL, **_PANEL3D_BODY_FORCE_LEVELS}
    # A spheroid without the ground has no force on any mesh.
    assert max(abs(row["force"]) for row in few if row["profile"] == "spheroid") < 1e-12
    # A wrong solution of a spheroid is above its level when 5 % of the moment is wrong, up to a fineness of 8.
    assert min(row["force"] for row in wrong if row["fineness"] <= 8.0) > levels["spheroid"]
    # The counts that the manual gives: no right mesh is above the level of a linear body, and most
    # meshes with the note have a moment error of 5 % or more, as the note says.
    counts = script.count_force_levels(corners)
    assert counts["right"] > 100 and counts["wrong"] > 50
    assert counts["right_above_level"] == 0
    assert counts["wrong_above_note"] > counts["right_above_note"]
    # The same with concave corners of 20 to 60 deg. Regression: the level of their small convex corners gave a
    # false alarm on many of these meshes.
    assert min(row["concave_deg"] for row in concave) > 20.0 and max(row["corner_deg"] for row in concave) < 20.0
    counts = script.count_force_levels(concave)
    assert counts["right"] > 80 and counts["right_above_level"] == 0
    assert sum(abs(row["force"]) > _body_force_level([{"corner_deg": row["corner_deg"]}]) for row in concave) > 10
    # Most wrong solutions of ordinary hulls are above the level of their corners, and some of hulls with a large
    # concave corner. A correct solution of a spheroid in a very small gap is above its level on a coarse mesh only.
    hulls = script.measure_wrong_hulls()
    assert min(abs(row["error"]) for row in hulls) > 0.05 and max(row["corner_deg"] for row in hulls) < 25.0
    for limit, group in ((0.75, [row for row in hulls if row["concave_deg"] < 1.0]),
                         (0.25, [row for row in hulls if row["concave_deg"] > 30.0])):
        assert len(group) >= 16
        assert sum(abs(row["force"]) > _body_force_level([row]) for row in group) > limit * len(group)
    small = script.measure_small_gaps()
    for to in ("ground", "body"):
        forces = {default: max(abs(row["force"]) for row in small if row["to"] == to and (row["n_circ"] == 32) == default)
                  for default in (True, False)}
        assert forces[True] < levels["spheroid"] < forces[False]
    # A mesh with a wrong moment has the rating LOW or UNRELIABLE. Regression: most meshes with a steep corner
    # had MODERATE or HIGH.
    ratings = script.count_corner_ratings(corners)
    assert ratings["ordinary"]["missed"] < 0.25 * ratings["ordinary"]["wrong"]
    assert ratings["steep"]["wrong"] > 50 and ratings["steep"]["missed"] == 0


@pytest.mark.slow
def test_corner_constants_match_the_measurement():
    """The corner table gives the two constants of a linear body, and they also rate bodies that are not in the table."""
    from ventorum.core import trust

    from validation import panel3d_body_mesh as script

    corners = script.measure_corner_table()
    assert script.derive_corner_model(corners) == {"volume_factor": trust._PANEL3D_BODY_VOLUME_FACTOR["linear"],
                                                   "corner_error": trust._PANEL3D_BODY_CORNER_ERROR}
    other = script._check_bodies()
    assert len(other) == script.CHECK_BODIES
    for group in (corners, script.measure_corner_table(script.CHECK_COUNTS, other)):
        many, few = script.split_by_intervals(group)
        for rows, right, high in ((many, 0.75, 0.05), (few, 0.70, 0.12)):
            counts = script.count_ratings(rows)
            assert counts["right"] > right * len(rows)
            assert counts["high"] < high * len(rows) and counts["higher"] == 0


def test_panel_budget_warning_at_8000_and_no_warning_below():
    """panel3d_mesh_checks warns above 8000 solved panels with bodies and does not warn below."""
    ok = {"body_meshes": [{"name": "Fus", "n_rings": 32, "n_circ": 32}], "n_panels_total": 7900}
    penalties, warnings, _ = panel3d_mesh_checks(ok)
    assert not any("8000" in msg for msg in warnings)
    assert "body_resolution" not in penalties
    big = {"body_meshes": [{"name": "Fus", "n_rings": 32, "n_circ": 32}], "n_panels_total": 8500}
    penalties, warnings, recommendations = panel3d_mesh_checks(big)
    assert any("8000" in msg and "8500" in msg for msg in warnings)
    assert "body_resolution" not in penalties
    assert recommendations


def test_body_cap_refuses_a_body_over_2000_panels():
    """A body mesh above the 2000-panel cap is refused with a clear message."""
    x = np.linspace(0.0, 10.0, 80)
    width = 0.2 + 0.3 * np.sin(np.pi * x / 10.0)
    body = SlenderBody(name="Dense", x=x, width=width, height=width)
    ac = _aircraft([], [body], S_ref=0.2, b_ref=0.5, c_ref=10.0)
    with pytest.raises(InputError, match="2000") as exc:
        vt.analyze(ac, condition=_condition(), settings=_settings())
    assert "Dense" in str(exc.value)


def test_hard_cap_refuses_a_body_configuration_over_10000_panels():
    """A configuration with bodies above 10000 solved panels is refused with a clear message."""
    bodies = [_body(name=f"Pod{i}", position=np.array([10.0 * i, 0.0, 0.0])) for i in range(8)]
    ac = _aircraft([], bodies, S_ref=1.0, b_ref=1.0, c_ref=6.0)
    with pytest.raises(InputError, match="10000") as exc:
        vt.analyze(ac, condition=_condition(), settings=_settings(use_symmetry=False))
    assert "hard cap" in str(exc.value).lower()


def test_mesh_error_estimate_with_bodies():
    """The mesh-error option skips a body-only case with a note and includes bodies with a wing."""
    alone = vt.analyze(
        _aircraft([], [_body()], **_body_references()),
        condition=_condition(),
        settings=_settings(panel_estimate_mesh_error=True),
    )
    assert "mesh_convergence" not in alone.details
    notes = list(alone.details["notes"]) + list(alone.totals.trust.warnings)
    assert any("body-only" in msg and "mesh error estimate" in msg for msg in notes)

    aircraft = vt.analyze(
        _aircraft([_wing(z=1.5)], [_body()]),
        condition=_condition(),
        settings=_settings(panel_estimate_mesh_error=True),
    )
    assert "mesh_convergence" in aircraft.details
    assert "component_loads" in aircraft.details
    notes = list(aircraft.details["notes"]) + list(aircraft.totals.trust.warnings)
    assert any(
        "body mesh" in msg and "panel_body_n_rings" in msg and "panel_body_n_circ" in msg
        for msg in notes
    )
    assert not any("keeps its default counts" in msg for msg in notes)


def test_mesh_error_study_note_with_explicit_body_counts():
    """The body mesh note does not say default when the study uses explicit body counts."""
    aircraft = vt.analyze(
        _aircraft([_wing(z=1.5)], [_body()]),
        condition=_condition(),
        settings=_settings(panel_estimate_mesh_error=True,
                           panel_body_n_rings=24, panel_body_n_circ=24),
    )
    notes = list(aircraft.details["notes"]) + list(aircraft.totals.trust.warnings)
    assert aircraft.details["mesh_stats"]["body_meshes"][0]["n_rings"] == 24
    assert aircraft.details["mesh_stats"]["body_meshes"][0]["n_circ"] == 24
    body_notes = [msg for msg in notes if "body mesh" in msg and "mesh error" in msg]
    assert body_notes
    assert all("panel_body_n_rings" in msg and "panel_body_n_circ" in msg for msg in body_notes)
    assert not any("default" in msg for msg in body_notes)


def test_body_exact_pitched_clearance_in_ground_effect():
    """The ground clearance of a body uses its exact skin, also with a tilted ground plane."""
    body = _sphere()
    cond = _condition(alpha=math.radians(4.0), h=0.6)
    ac = _aircraft([], [body], S_ref=math.pi / 4.0, b_ref=1.0, c_ref=1.0)
    result = vt.analyze(ac, condition=cond, settings=_settings())
    normal, offset = ground_plane_parameters(cond, ac.moment_reference())
    expected = check_body_clearance(body, GroundPlane(normal=normal, offset=offset))
    assert expected == pytest.approx(0.1, abs=1e-12)
    assert result.details["h_min"] == pytest.approx(expected, abs=1e-12)

    # With h = 0.499 m the exact body skin has a negative clearance (-1 mm),
    # while the inscribed panels are still above the ground.
    strike = _condition(alpha=math.radians(4.0), h=0.499)
    with pytest.raises(GroundStrikeError, match="Sphere") as exc:
        vt.analyze(ac, condition=strike, settings=_settings())
    assert "clearance" in str(exc.value).lower()


# --------------------------------------------------------------------------
# Item 5: GPU parity of the body cases (6 GB card)
# --------------------------------------------------------------------------

def _need_cuda(min_free_mb: int = 512):
    """Return torch on a CUDA GPU with the panel kernels and enough free memory."""
    torch = pytest.importorskip("torch")
    from ventorum import gpu as _vgpu

    if not _vgpu.has_kernels("panel3d"):
        pytest.skip(_vgpu.kernels_reason("panel3d"))
    if not torch.cuda.is_available():
        pytest.skip("A CUDA GPU is not available.")
    free = int(torch.cuda.mem_get_info()[0])
    if free < min_free_mb * 2**20:
        pytest.skip(f"Only {free / 2**20:.0f} MiB free on the shared GPU; the body GPU test needs {min_free_mb} MiB.")
    return torch


@pytest.mark.gpu
@pytest.mark.parametrize("precision,tol", [("float32", 1e-6), ("float64", 1e-10)])
@pytest.mark.parametrize("case", ["body", "wing_body", "blunt_base"])
def test_gpu_body_cases_parity(case, precision, tol):
    """The GPU body solves match the numpy CPU reference in float32 and float64 (also the base disk mesh)."""
    _need_cuda()
    from ventorum import gpu

    body = _body()
    if case == "body":
        ac = _aircraft([], [body], **_body_references())
    elif case == "blunt_base":
        ac = _aircraft([], [SlenderBody(name="BluntBase", x=[0.0, 1.0, 6.0], width=[0.0, 1.0, 1.0],
                                        height=[0.0, 1.0, 1.0])], **_body_references())
    else:
        ac = _aircraft([_wing(z=1.5)], [body])
    cond = _condition()
    ref = vt.analyze(ac, condition=cond, settings=_settings(panel_backend="numpy"))
    old_device, old_precision = gpu.get_device(), gpu._precision
    try:
        gpu.set_device("gpu")
        gpu.set_precision(precision)
        result = vt.analyze(ac, condition=cond, settings=_settings(panel_backend="gpu"))
    finally:
        gpu.set_device(old_device)
        gpu.set_precision(old_precision)
    dispatch = result.details["dispatch"]
    assert dispatch["backend"] == "gpu" and dispatch["device"] == "gpu"
    assert dispatch["dtype"] == precision
    assert abs(result.totals.CL - ref.totals.CL) <= tol
    assert "component_loads" in result.details
    assert abs(result.totals.Cm - ref.totals.Cm) <= max(10.0 * tol, 1e-12)


# --------------------------------------------------------------------------
# Item 6: agent panel tools with bodies
# --------------------------------------------------------------------------

_CLEAR_BODY_SPEC = {
    "name": "Fuselage", "x_m": [0.0, 3.0, 6.0], "width_m": [0.0, 1.0, 0.0],
    "height_m": [0.0, 1.0, 0.0], "profile": "spheroid",
}
_CLEAR_WING_SPEC = {
    "name": "Wing", "span_m": 4.0, "chord_m": 1.0, "position_m": [0.0, 0.0, 1.5],
}


def test_agent_panel_analysis_body_only():
    """The panel analysis tool solves a body alone and reports its component load."""
    from ventorum.agent import get_tool_schemas
    from ventorum.agent.schemas import build_aircraft_from_spec
    from ventorum.agent.tools import panel_analysis, wing_analysis

    built = build_aircraft_from_spec(aircraft={"surfaces": [], "bodies": [_CLEAR_BODY_SPEC]})
    assert built.S_ref == pytest.approx(math.pi / 4.0, rel=1e-5)
    assert built.b_ref == pytest.approx(1.0, rel=1e-5)
    assert built.c_ref == pytest.approx(6.0, rel=1e-5)

    for spec in ({"surfaces": [], "bodies": [_CLEAR_BODY_SPEC]}, {"bodies": [_CLEAR_BODY_SPEC]}):
        p = panel_analysis(
            aircraft=spec, flight_condition={"alpha_deg": 4.0}, n_chord=4, n_span=4,
        )
        json.loads(json.dumps(p, allow_nan=False))
        assert p["status"] == "success", p
        loads = p["component_loads"]
        assert len(loads) == 1
        assert loads[0]["name"] == "Fuselage" and loads[0]["kind"] == "body"
        assert len(loads[0]["force_N"]) == 3 and len(loads[0]["moment_Nm"]) == 3
        geom = p["geometry"]
        assert geom["S_ref_m2"] == pytest.approx(math.pi / 4.0, rel=1e-5)
        assert geom["b_ref_m"] == pytest.approx(1.0, rel=1e-5)
        assert geom["c_ref_m"] == pytest.approx(6.0, rel=1e-5)
        assert geom["surfaces"] == []

    full = panel_analysis(
        aircraft={"surfaces": [], "bodies": [_CLEAR_BODY_SPEC]},
        flight_condition={"alpha_deg": 4.0}, n_chord=4, n_span=4, detail_level="full",
    )
    json.loads(json.dumps(full, allow_nan=False))
    assert full["status"] == "success", full
    assert full["spanwise_distributions"] == []

    instance = panel_analysis(
        aircraft=_aircraft([], [_body()]), flight_condition={"alpha_deg": 4.0}, n_chord=4, n_span=4,
    )
    json.loads(json.dumps(instance, allow_nan=False))
    assert instance["status"] == "success", instance
    assert instance["component_loads"][0]["name"] == "Fuselage"
    assert instance["geometry"]["S_ref_m2"] == pytest.approx(math.pi / 4.0, rel=1e-5)

    # Neither surfaces nor bodies is refused with a clear message.
    for bad_spec in ({"surfaces": []}, {"surfaces": [], "bodies": []}, {}):
        bad = panel_analysis(
            aircraft=bad_spec, flight_condition={"alpha_deg": 4.0}, n_chord=4, n_span=4,
        )
        assert bad["status"] == "error", bad
        assert bad["error"]["type"] == "invalid_input"
        msg = bad["error"]["message"].lower()
        assert "at least one" in msg and "surface" in msg and "body" in msg

    schemas = {s["function"]["name"]: s["function"] for s in get_tool_schemas()}
    panel_aircraft = schemas["ventorum_panel_analysis"]["parameters"]["properties"]["aircraft"]
    assert panel_aircraft["properties"]["surfaces"]["minItems"] == 0
    other = wing_analysis(
        aircraft={"surfaces": [], "bodies": [_CLEAR_BODY_SPEC]},
        settings={"n_panels": 4, "n_chord": 2},
    )
    assert other["status"] == "error" and other["error"]["type"] == "invalid_input"
    for name in ("ventorum_wing_analysis", "ventorum_polar_sweep", "ventorum_ground_effect",
                 "ventorum_stability_derivatives"):
        other = schemas[name]["parameters"]["properties"]["aircraft"]
        assert other["properties"]["surfaces"]["minItems"] == 1
        assert other.get("required") == ["surfaces"]
        assert "3d panel" not in other["properties"]["bodies"]["description"].lower()


def test_agent_panel_analysis_with_clear_body():
    """The panel analysis tool accepts a clear body, counts its panels and reports the loads."""
    from ventorum.agent import get_tool_schemas
    from ventorum.agent.schemas import build_aircraft_from_spec
    from ventorum.agent.tools import _panel_counts, error_bars, panel_analysis
    from ventorum.panel3d.body_mesh import mesh_body

    ac_spec = {"surfaces": [_CLEAR_WING_SPEC], "bodies": [_CLEAR_BODY_SPEC]}
    p = panel_analysis(aircraft=ac_spec, flight_condition={"alpha_deg": 4.0}, n_chord=4, n_span=4)
    json.loads(json.dumps(p, allow_nan=False))
    assert p["status"] == "success", p
    loads = p["component_loads"]
    assert [row["name"] for row in loads] == ["Wing", "Fuselage"]
    assert [row["kind"] for row in loads] == ["surface", "body"]
    assert len(loads[1]["force_N"]) == 3 and len(loads[1]["moment_Nm"]) == 3

    ac = build_aircraft_from_spec(aircraft=ac_spec)
    wing_only = build_aircraft_from_spec(aircraft={"surfaces": [_CLEAR_WING_SPEC]})
    half_with, solved_with = _panel_counts(ac, 4, 4, 0.0)
    half_wing, solved_wing = _panel_counts(wing_only, 4, 4, 0.0)
    body_half = mesh_body(ac.bodies[0], half=True).panels.shape[0]
    body_full = mesh_body(ac.bodies[0], half=False).panels.shape[0]
    assert solved_with - solved_wing == body_half
    assert half_with - half_wing == body_half
    _, solved_slip_with = _panel_counts(ac, 4, 4, 2.0)
    _, solved_slip_wing = _panel_counts(wing_only, 4, 4, 2.0)
    assert solved_slip_with - solved_slip_wing == body_full

    junction_spec = {
        "surfaces": [dict(_CLEAR_WING_SPEC, position_m=[0.0, 0.0, 0.0])],
        "bodies": [_CLEAR_BODY_SPEC],
    }
    bad = panel_analysis(aircraft=junction_spec, flight_condition={"alpha_deg": 4.0}, n_chord=4, n_span=4)
    assert bad["status"] == "error", bad
    assert "junction" in bad["error"]["message"].lower()

    bars = error_bars(aircraft=ac_spec, method="panel3d", panel_settings={"n_chord": 4, "n_panels": 4})
    json.loads(json.dumps(bars, allow_nan=False))
    assert bars["status"] == "success", bars

    schemas = {s["function"]["name"]: s["function"] for s in get_tool_schemas()}
    desc = schemas["ventorum_panel_analysis"]["description"].lower()
    assert "bodies" in desc and "body panels" in desc and "junction" in desc
    aircraft_schema = schemas["ventorum_panel_analysis"]["parameters"]["properties"]["aircraft"]
    body_desc = aircraft_schema["properties"]["bodies"]["description"].lower()
    assert "3d panel" in body_desc


def _agent_body(name: str, x: list[float], diameter: list[float], profile: str = "linear", z: float = 0.0) -> dict:
    """Return the agent input of a round body with its stations [m] and diameters [m]."""
    return {"name": name, "position_m": [0.0, 0.0, z], "x_m": x, "width_m": diameter, "height_m": diameter,
            "profile": profile}


def _agent_panel(bodies: list[dict], settings: dict | None = None, surfaces: list[dict] | None = None, **changes) -> dict:
    """Return the output of the agent panel tool for *bodies* at 4 deg on a small wing mesh."""
    from ventorum.agent.tools import panel_analysis

    out = panel_analysis(aircraft={"surfaces": surfaces or [], "bodies": bodies}, settings=settings, n_chord=4, n_span=4,
                         flight_condition={"alpha_deg": 4.0, "V_inf_m_s": _V_INF, **changes})
    json.loads(json.dumps(out, allow_nan=False))
    return out


#: Agent input of a spheroid of fineness 20: its default mesh has more than 2000 panels.
_SLENDER_BODY_SPEC = _agent_body("F20", [0.0, 4.0, 8.0], [0.0, 0.4, 0.0], profile="spheroid")


def _mesh_notes(out: dict) -> list[str]:
    """Return the notes of the agent panel tool about a smaller body mesh."""
    return [note for note in out["notes"] if note.startswith("Smaller body mesh")]


@pytest.mark.parametrize("beta_deg", [0.0, 3.0])
def test_agent_panel_tool_takes_the_body_mesh_counts(beta_deg):
    """The two body counts of the agent panel tool give the result of the same solver settings."""
    counts = {"panel_body_n_rings": 20, "panel_body_n_circ": 24}
    out = _agent_panel([_CLEAR_BODY_SPEC], counts, beta_deg=beta_deg)
    assert out["status"] == "success", out
    used = out["settings_used"]
    assert {key: used[key] for key in counts} == counts
    ac = _aircraft([], [_body()], **_body_references())
    result = vt.analyze(ac, condition=_condition(beta=math.radians(beta_deg)), settings=_settings(**counts))
    assert used["solved_panels"] == result.details["mesh"].panels.shape[0]
    assert out["component_loads"][0]["n_panels"] == used["solved_panels"] * (1 if beta_deg else 2)
    assert out["metrics"]["Cm"] == pytest.approx(result.totals.Cm, abs=1e-6)
    # Without the counts the tool uses the default mesh and gives its counts.
    default = _agent_panel([_CLEAR_BODY_SPEC], beta_deg=beta_deg)
    assert (default["settings_used"]["panel_body_n_rings"], default["settings_used"]["panel_body_n_circ"]) == (32, 32)
    assert default["settings_used"]["solved_panels"] == (1280 if beta_deg else 640)
    for case in (out, default):
        assert not _mesh_notes(case) and "mesh_note" not in case["settings_used"]
    # One count alone: the other one keeps its default.
    single = _agent_panel([_CLEAR_BODY_SPEC], {"panel_body_n_circ": 24}, beta_deg=beta_deg)["settings_used"]
    assert (single["panel_body_n_rings"], single["panel_body_n_circ"]) == (32, 24)


def test_agent_panel_tool_solves_a_slender_body_with_counts_that_fit():
    """A body whose default mesh is above the panel cap: the tool uses smaller counts and a note gives them.

    Regression: the solver refused the body and named two settings that the tool did not take.
    """
    stations = [k / 16.0 for k in range(49)]
    many = _agent_body("Many", stations, [x * (3.0 - x) / 2.25 for x in stations])
    fine = {"panel_body_n_rings": 32, "panel_body_n_circ": 32}
    for spec, name in ((_SLENDER_BODY_SPEC, "F20"), (many, "Many")):
        out = _agent_panel([spec])
        assert out["status"] == "success", out
        used = out["settings_used"]
        rings, circ = used["panel_body_n_rings"], used["panel_body_n_circ"]
        assert 4 <= rings < 32 and 16 <= circ < 32 and circ % 2 == 0
        assert 2 * used["solved_panels"] <= PANEL3D_BODY_PANEL_CAP
        note, = _mesh_notes(out)
        assert note == used["mesh_note"]
        assert f"panel_body_n_rings={rings} and panel_body_n_circ={circ}" in note and repr(name) in note
        # The same counts as an input give the same result, without the note.
        again = _agent_panel([spec], {"panel_body_n_rings": rings, "panel_body_n_circ": circ})
        assert again["metrics"]["Cm"] == out["metrics"]["Cm"]
        assert not _mesh_notes(again)
        # Counts of the caller are never changed: the solver refuses them and names counts that fit.
        refused = _agent_panel([spec], fine)
        assert refused["status"] == "error" and refused["error"]["type"] == "invalid_input"
        assert f"panel_body_n_rings={rings} and panel_body_n_circ={circ}" in refused["error"]["message"]


def test_agent_panel_tool_uses_one_pair_of_counts_for_all_bodies():
    """Two bodies in one call: the counts fit the body with the most panels."""
    alone = _agent_panel([_SLENDER_BODY_SPEC])["settings_used"]
    out = _agent_panel([dict(_CLEAR_BODY_SPEC, position_m=[0.0, 0.0, 3.0]), _SLENDER_BODY_SPEC])
    assert out["status"] == "success", out
    keys = ("panel_body_n_rings", "panel_body_n_circ")
    assert [out["settings_used"][key] for key in keys] == [alone[key] for key in keys]
    note, = _mesh_notes(out)
    assert "'F20'" in note and "'Fuselage'" not in note
    assert 2 * out["settings_used"]["solved_panels"] == sum(row["n_panels"] for row in out["component_loads"])


def test_a_spheroid_has_the_same_result_at_each_nose_station():
    """The station of the nose [m] only moves the body: the loads, the rating and the notes stay the same.

    Regression: round-off in the radius at the tail made a blunt end. The
    solver then refused the default mesh (2016 panels), refused a wing
    with the body, and the agent tool gave a smaller mesh and LOW.
    """
    nose, length, diameter = 1.05, 1.0, 0.25
    results = []
    for start in (0.0, nose):
        body = _body(x=[start, start + 0.5 * length, start + length], width=[0.0, diameter, 0.0], height=[0.0, diameter, 0.0])
        ac = _aircraft([], [body], S_ref=math.pi / 4.0 * diameter**2, b_ref=diameter, c_ref=length,
                       ref_point=np.array([start + 0.5 * length, 0.0, 0.0]))
        results.append(vt.analyze(ac, condition=_condition(), settings=SolverSettings(solver_type="panel3d")))
    first, moved = results
    assert moved.details["mesh_stats"]["body_meshes"][0]["blunt_ends"] == []
    assert moved.totals.Cm == pytest.approx(first.totals.Cm, rel=1e-6)
    assert moved.totals.trust.rating == first.totals.trust.rating == "HIGH"
    assert moved.totals.trust.score == pytest.approx(first.totals.trust.score, abs=1e-9)
    # The agent tool keeps the default mesh.
    spec = _agent_body("Pod", [nose, nose + 0.5 * length, nose + length], [0.0, diameter, 0.0], profile="spheroid")
    out = _agent_panel([spec])
    assert out["status"] == "success", out
    assert not _mesh_notes(out) and out["settings_used"]["panel_body_n_rings"] == 32
    assert out["trust"]["rating"] == "HIGH"


@pytest.mark.parametrize("height", [2.0, 0.0], ids=["clear of the wing", "through the wing"])
def test_a_wing_with_a_spheroid_has_the_same_result_at_each_nose_station(height):
    """Regression: with the nose at 0.1 m the solver refused the wing and the body for a blunt end."""
    metrics = []
    for start in (0.0, 0.1):
        spec = _agent_body("Pod", [start, start + 2.5, start + 5.0], [0.0, 0.6, 0.0], profile="spheroid")
        out = _agent_panel([dict(spec, position_m=[-2.0 - start, 0.0, height])],
                           surfaces=[dict(_CLEAR_WING_SPEC, position_m=[0.0, 0.0, 0.0])])
        assert out["status"] == "success", out
        metrics.append([out["metrics"][key] for key in ("CL", "Cm", "CD_pressure")] + [out["trust"]["score"]])
    assert metrics[1] == pytest.approx(metrics[0], abs=1e-5)


def test_agent_panel_tool_solves_a_wing_on_a_slender_body():
    """A wing on a body whose default mesh is above the cap: the count around the body is a multiple of 4."""
    wing = dict(_CLEAR_WING_SPEC, position_m=[2.5, 0.0, 0.0])
    out = _agent_panel([_SLENDER_BODY_SPEC], surfaces=[wing])
    assert out["status"] == "success", out
    used = out["settings_used"]
    assert used["panel_body_n_circ"] % 4 == 0 and used["panel_body_n_circ"] < 32
    assert len(_mesh_notes(out)) == 1
    assert 2 * used["solved_panels"] == sum(row["n_panels"] for row in out["component_loads"])


def test_agent_panel_tool_refuses_a_body_without_counts_that_fit():
    """A body with too many stations has no mesh below the cap: the refusal says to use fewer stations."""
    from ventorum.agent.tools import panel_analysis

    # The agent input takes at most 50 stations. An aircraft object can have more.
    x = 0.02 * np.arange(151)
    diameter = x * (3.0 - x) / 2.25
    diameter[-1] = 0.0
    table = SlenderBody(name="Table", x=x, width=diameter, height=diameter)
    out = panel_analysis(aircraft=_aircraft([], [table]), flight_condition={"alpha_deg": 4.0}, n_chord=4, n_span=4)
    assert out["status"] == "error" and out["error"]["type"] == "invalid_input"
    assert "use fewer body stations" in out["error"]["message"]


@pytest.mark.parametrize(("key", "value"), [
    ("panel_body_n_rings", 3), ("panel_body_n_rings", 201), ("panel_body_n_rings", 20.5), ("panel_body_n_rings", True),
    ("panel_body_n_circ", 14), ("panel_body_n_circ", 201), ("panel_body_n_circ", "24"), ("panel_body_n_circ", 17),
])
def test_agent_panel_tool_refuses_wrong_body_counts(key, value):
    """A count outside the range of the schema, or an odd count around a half body, is refused by its name."""
    out = _agent_panel([_CLEAR_BODY_SPEC], {key: value})
    assert out["status"] == "error" and out["error"]["type"] == "invalid_input", out
    assert key in out["error"]["message"]


def test_the_body_counts_are_in_the_schemas_of_the_two_steady_panel_tools():
    """The panel tool and the error bars show the limits of the two counts."""
    from ventorum.agent import get_tool_schemas
    from ventorum.panel3d.body_mesh import BODY_MIN_N_CIRC, BODY_MIN_N_RINGS

    schemas = {s["function"]["name"]: s["function"] for s in get_tool_schemas()}
    for tool, argument in (("ventorum_panel_analysis", "settings"), ("ventorum_error_bars", "panel_settings")):
        panel = schemas[tool]["parameters"]["properties"][argument]["properties"]
        assert panel["panel_body_n_rings"]["minimum"] == BODY_MIN_N_RINGS
        assert panel["panel_body_n_circ"]["minimum"] == BODY_MIN_N_CIRC


def _agent_bars(bodies: list[dict], panel_settings: dict | None = None, **changes) -> dict:
    """Return the output of the agent error bars for a clear wing with *bodies* at 4 deg on a small wing mesh."""
    from ventorum.agent.tools import error_bars

    out = error_bars(aircraft={"surfaces": [_CLEAR_WING_SPEC], "bodies": bodies}, method="panel3d",
                     panel_settings={"n_chord": 4, "n_panels": 4, **(panel_settings or {})},
                     flight_condition={"alpha_deg": 4.0, "V_inf_m_s": _V_INF, **changes})
    json.loads(json.dumps(out, allow_nan=False))
    return out


def test_agent_error_bars_take_the_body_mesh_counts():
    """The error bars of the panel method use the two body counts of the caller in each solve.

    The bar values are those of the panel tool at the same counts.
    Regression: the tool refused the two settings.
    """
    counts = {"panel_body_n_rings": 12, "panel_body_n_circ": 16}
    body = dict(_CLEAR_BODY_SPEC, position_m=[0.0, 0.0, -1.0])
    out = _agent_bars([body], counts)
    assert out["status"] == "success", out
    used = out["settings_used"]
    assert {key: used[key] for key in counts} == counts and "mesh_note" not in used
    panel = _agent_panel([body], counts, surfaces=[_CLEAR_WING_SPEC])
    assert panel["status"] == "success", panel
    for name in ("CL", "Cm"):
        assert out["error_bars"]["bars"][name]["value"] == pytest.approx(panel["metrics"][name], abs=1e-5)
    # The output says that the bars leave out the error of the body mesh.
    assert any("do not include the error of the body mesh" in note and "body_resolution" in note for note in out["notes"])
    assert "The error of the body mesh is not included" in out["executive_summary"]
    # The wing has 4 x 4, 4 x 6, 4 x 9, 6 x 4 and 9 x 4 panels. The body panels are the same in each mesh.
    default = _agent_bars([body])["settings_used"]
    assert (default["panel_body_n_rings"], default["panel_body_n_circ"]) == (32, 32)
    steps = np.array(default["solved_panels"]) - np.array(used["solved_panels"])
    assert np.all(steps == steps[0]) and steps[0] > 0
    assert used["solved_panels"][0] == panel["settings_used"]["solved_panels"]
    # A count below the limit is refused with the name of the setting.
    refused = _agent_bars([body], {"panel_body_n_circ": 12})
    assert refused["status"] == "error" and "panel_settings.panel_body_n_circ" in refused["error"]["message"]


def test_agent_error_bars_fit_the_mesh_of_a_slender_body():
    """A body whose default mesh is above the cap gets the smaller counts and the note of the panel tool.

    Regression: the tool refused the body, and the message named two
    settings that the tool did not take.
    """
    wing_and_body = _agent_panel([dict(_SLENDER_BODY_SPEC, position_m=[0.0, 0.0, -1.0])], surfaces=[_CLEAR_WING_SPEC])
    body = dict(_SLENDER_BODY_SPEC, position_m=[0.0, 0.0, -1.0])
    out = _agent_bars([body])
    assert out["status"] == "success", out
    used, expected = out["settings_used"], wing_and_body["settings_used"]
    for key in ("panel_body_n_rings", "panel_body_n_circ", "mesh_note"):
        assert used[key] == expected[key]
    assert _mesh_notes(out) == _mesh_notes(wing_and_body) == [used["mesh_note"]]
    # Counts of the caller are never changed. The refusal names settings that the tool takes.
    refused = _agent_bars([body], {"panel_body_n_rings": 32, "panel_body_n_circ": 32})
    assert refused["status"] == "error"
    assert "panel_body_n_rings" in refused["error"]["message"] and "2000" in refused["error"]["message"]


# --------------------------------------------------------------------------
# Item 7: ground effect of a body and of a body with a clear wing
# --------------------------------------------------------------------------

@pytest.mark.parametrize("case", ["body", "wing_body"])
def test_ground_effect_body_cases_free_air_limit_and_contact(case):
    """Ground effect solves body cases, tends to free air at large height and refuses contact."""
    body = _sphere()
    if case == "body":
        ac = _aircraft([], [body], S_ref=math.pi / 4.0, b_ref=1.0, c_ref=1.0)
    else:
        ac = _aircraft([_wing(z=2.0)], [body])
    far = vt.analyze(ac, condition=_condition(h=1000.0), settings=_settings())
    asymptote = vt.analyze(ac, condition=_condition(h=1.0e5), settings=_settings())
    assert far.converged and asymptote.converged
    assert far.details["h_min"] > 0.0
    assert abs(far.totals.CL - asymptote.totals.CL) <= 1e-5 * max(1.0, abs(asymptote.totals.CL))
    assert abs(far.totals.Cm - asymptote.totals.Cm) <= 1e-5 * max(1.0, abs(asymptote.totals.Cm))
    if not ac.surfaces:
        # A body has no wake: its far-ground limit is the free-air result itself.
        free = vt.analyze(ac, condition=_condition(), settings=_settings())
        assert abs(far.totals.CL - free.totals.CL) <= 1e-8 * max(1.0, abs(free.totals.CL))
        assert abs(far.totals.Cm - free.totals.Cm) <= 1e-8 * max(1.0, abs(free.totals.Cm))
    near = vt.analyze(ac, condition=_condition(h=1.0), settings=_settings())
    assert near.converged
    assert near.details["h_min"] > 0.0
    assert "component_loads" in near.details
    if not ac.surfaces:
        assert near.totals.CDi == 0.0
    # Exact contact of the sphere with the ground is refused with the body name.
    with pytest.raises(GroundStrikeError, match="Sphere"):
        vt.analyze(ac, condition=_condition(h=0.5), settings=_settings())


# --------------------------------------------------------------------------
# Trust of a body alone, body limits note and parity pins
# --------------------------------------------------------------------------

_WING_ONLY_WARNINGS_FREE = (
    "Coarse spanwise mesh (n_panels=6 < 8).",
    "Morino Kutta condition: the condition is linear, so the panel solve has no Kutta iteration "
    "(kutta_converged is always True, kutta_iters is 0) and the convergence flag of the panel solve "
    "refers only to the linear solve. The condition does not set the trailing-edge pressure jump to zero: "
    "the largest jump of Cp between the upper and the lower trailing-edge panels (kutta_residual) is 0.0173. "
    "Use panel_kutta=\"pressure\" to remove it.",
    "Near-field pressure drag (0.0088) and far-field Trefftz induced drag (0.0059) differ by 0.0029 "
    "(relative difference 48.6%, above 45%): the mesh error is probably above 5 % in CL or 10 % in CDi.",
    "Near-field pressure drag (CD_pressure) can differ from the far-field value by more than 5 % with "
    "6 chordwise panels (below 64). Use the Trefftz-plane CDi as the induced drag.",
    "Predicted error about 18.9 % (calibrated error model of the 3D panel method: probable upper bound of "
    "max(eCL, eCDi/2, eCm), band UNRELIABLE). The largest term (84 % of the error) comes from the chordwise "
    "panel count.",
    "Chordwise bias of the panel method: with 6 chordwise panels the lift is probably 9.2 to 14.2 % low "
    "(about -(55 to 85)/n_chord % for t/c 6 to 24 %), a property of the constant-strength source and doublet "
    "panels at a trailing edge with a finite angle. Set panel_estimate_mesh_error=True for a Richardson "
    "estimate in n_chord.",
    "For nose Cp on rounded sections, start with cosine chord spacing and n_chord >= 38 per side to fit "
    "three panels within one nose radius. The predicted error covers integrated loads only. Refine the mesh "
    "and compare Cp at the same position on the same side of the wing.",
)


def _shaped_wing(z: float = 2.0) -> LiftingSurface:
    """Return the NACA 0012 test wing with explicit section shapes."""
    return LiftingSurface(
        name="Wing",
        semi_span=2.0,
        sections=[WingSection(y_frac=0.0, chord=1.0, shape="0012"),
                  WingSection(y_frac=1.0, chord=1.0, shape="0012")],
        is_symmetric=True,
        position=np.array([0.0, 0.0, z]),
    )


def test_parity_wing_only_results_and_trust_are_unchanged():
    """Pin the wing-only loads and trust of the base for free air and ground effect."""
    wing = _shaped_wing(z=2.0)
    settings = _settings(n_panels=6, n_chord=6)
    free = vt.analyze(_aircraft([wing], []), condition=_condition(), settings=settings)
    assert free.totals.CL == pytest.approx(0.2628324900201196, rel=1e-12, abs=1e-15)
    assert free.totals.CDi == pytest.approx(0.005943819102600107, rel=1e-12, abs=1e-15)
    assert free.totals.Cm == pytest.approx(-0.07898706054988842, rel=1e-10, abs=1e-14)
    assert free.totals.trust.score == pytest.approx(0.34774815386163066, rel=1e-12)
    assert free.totals.trust.rating == "UNRELIABLE"
    assert free.totals.trust.factors == pytest.approx({
        "aspect_ratio": 0.0, "stall_proximity": 0.0, "polar_range": 0.0, "side_edge_vortex": 0.0,
        "compressibility": 0.0, "ground_proximity": 0.0, "numerical": 0.0, "mesh_adequacy": 0.0,
        "mesh_resolution": 0.4, "post_stall_branch": 0.0, "error_model": 0.6522518461383693,
    }, rel=1e-12, abs=1e-15)
    assert tuple(free.totals.trust.warnings) == _WING_ONLY_WARNINGS_FREE

    ground = vt.analyze(_aircraft([wing], []), condition=_condition(h=0.8), settings=settings)
    assert ground.totals.CL == pytest.approx(0.26793998120566437, rel=1e-12, abs=1e-15)
    assert ground.totals.CDi == pytest.approx(0.005858404238050507, rel=1e-12, abs=1e-15)
    assert ground.totals.Cm == pytest.approx(-0.0808818068116159, rel=1e-10, abs=1e-14)
    assert ground.totals.trust.score == pytest.approx(0.34774815386163066, rel=1e-12)
    assert ground.totals.trust.rating == "UNRELIABLE"


def test_parity_default_body_mesh_loads_are_unchanged():
    """Pin the default body mesh panel count and pressure loads of the base."""
    ac = _aircraft([], [_body()], **_body_references())
    result = vt.analyze(ac, condition=_condition(), settings=SolverSettings(solver_type="panel3d"))
    assert result.details["mesh"].panels.shape[0] == 640
    assert result.totals.CL == pytest.approx(-2.186019558531171e-16, abs=1e-15)
    assert result.totals.CDi == 0.0
    assert result.totals.Cm == pytest.approx(0.08016904117294768, rel=1e-12, abs=1e-15)
    body = result.details["component_loads"][0]
    assert body.Cm == pytest.approx(0.08016904117294775, rel=1e-12, abs=1e-15)
    np.testing.assert_allclose(body.force, [0.0, 0.0, 0.0], rtol=0.0, atol=1e-11)
    np.testing.assert_allclose(body.moment, [-2.342083752419624e-16, 208.25547303801227, -1.3445773793781333e-14],
                               rtol=1e-12, atol=1e-11)


def test_parity_wing_body_default_body_mesh_loads_are_unchanged():
    """Pin the wing and body component loads of the base with the default body mesh."""
    ac = _aircraft([_shaped_wing(z=1.5)], [_body()])
    result = vt.analyze(ac, condition=_condition(), settings=_settings(n_panels=6, n_chord=6))
    assert result.totals.CL == pytest.approx(0.3092258408138095, rel=1e-12, abs=1e-15)
    assert result.totals.CDi == pytest.approx(0.008328610159951427, rel=1e-12, abs=1e-15)
    assert result.totals.Cm == pytest.approx(-0.013510593633234614, rel=1e-10, abs=1e-14)
    wing, body = result.details["component_loads"]
    assert wing.CL == pytest.approx(0.31312595837448487, rel=1e-12, abs=1e-15)
    assert wing.Cm == pytest.approx(-0.09053336087072116, rel=1e-10, abs=1e-14)
    assert body.CL == pytest.approx(-0.003900117560674904, rel=1e-10, abs=1e-14)
    assert body.Cm == pytest.approx(0.07702276723748654, rel=1e-10, abs=1e-14)
    # The roll and yaw moments are zero by symmetry: their round-off follows the size of the pitching moment.
    np.testing.assert_allclose(np.asarray(body.moment), [0.0, 169.8352017586578, 0.0],
                               rtol=1e-10, atol=1e-11)


def test_body_alone_trust_does_not_depend_on_wing_settings():
    """A body alone gets the same rating, factors and notes at different wing panel settings."""
    ac = _aircraft([], [_body()], **_body_references())
    coarse = vt.analyze(ac, condition=_condition(), settings=_settings(n_panels=4, n_chord=4))
    fine = vt.analyze(ac, condition=_condition(), settings=_settings(n_panels=20, n_chord=20))
    default = vt.analyze(ac, condition=_condition(), settings=SolverSettings(solver_type="panel3d"))
    info = default.details["mesh_stats"]["body_meshes"][0]
    for res in (coarse, fine, default):
        assert res.totals.trust.rating == "HIGH"
        assert res.totals.trust.score == pytest.approx(
            1.0 - _graded_body_penalty(info["volume_error"], "spheroid"), abs=1e-12)
        assert res.totals.trust.score == default.totals.trust.score
        assert res.totals.trust.factors == default.totals.trust.factors
        assert res.totals.trust.warnings == default.totals.trust.warnings
        assert res.totals.Cm == fine.totals.Cm
        warnings_text = " ".join(res.totals.trust.warnings)
        for wing_only in ("Coarse spanwise mesh", "Predicted error", "Chordwise bias",
                          "Near-field pressure drag", "Morino Kutta condition"):
            assert wing_only not in warnings_text


def test_body_alone_beta_has_no_trefftz_cn_warning():
    """A body alone in sideslip gets no wing near-field and far-field Trefftz comparison warning."""
    ac = _aircraft([], [_body()], **_body_references())
    beta = vt.analyze(ac, condition=_condition(beta=math.radians(4.0)), settings=_settings())
    trust = beta.totals.trust
    assert trust.rating == "HIGH"
    assert not any("Near field and far field do not agree" in msg for msg in trust.warnings)


def test_body_alone_high_alpha_has_no_low_aspect_ratio_warning():
    """A body alone at a high angle of attack gets no wing side-edge vortex warning."""
    ac = _aircraft([], [_body()], **_body_references())
    result = vt.analyze(ac, condition=_condition(alpha=math.radians(12.0)), settings=_settings())
    assert result.totals.trust.rating == "HIGH"
    assert not any("Low aspect ratio" in msg for msg in result.totals.trust.warnings)


def test_body_alone_ground_effect_uses_largest_diameter():
    """The body ground proximity rule compares the clearance with the body diameter, not its length."""
    ac = _aircraft([], [_body()], **_body_references())
    # h = 0.65 m and alpha = 4 deg give a skin clearance of about 0.108 m.
    # Over the diameter 1 m it is 0.108 (strong ground effect); over the
    # body length 6 m it would be 0.018 (extreme ground proximity).
    low = vt.analyze(ac, condition=_condition(h=0.65), settings=_settings())
    warnings_text = " ".join(low.totals.trust.warnings)
    assert "Strong ground effect" in warnings_text
    assert "Extreme ground proximity" not in warnings_text
    assert "Drag rating UNRELIABLE" not in warnings_text
    assert "strip loads of the outermost strip" not in warnings_text
    assert low.totals.trust.factors["ground_proximity"] == pytest.approx(0.20)
    assert low.totals.trust.rating == "MODERATE"

    far = vt.analyze(ac, condition=_condition(h=1.0), settings=_settings())
    far_text = " ".join(far.totals.trust.warnings)
    assert "Extreme ground proximity" not in far_text and "Strong ground effect" not in far_text
    assert "far-field kernel" not in far_text
    # A body in ground effect is at most MODERATE (body ground rule).
    assert far.totals.trust.rating == "MODERATE"


@pytest.mark.parametrize("area_ratio", [1.0, 0.25])
def test_body_alone_near_the_ground_has_no_wing_stall_rule(area_ratio):
    """The stall rule of a wing does not act on a body alone, so the reference area does not change its rating.

    A spheroid of length 4 m and diameter 1 m, 0.02 m above the ground, has a
    suction force. On a quarter of its section area the lift coefficient is
    below -1. The stall rule read 1.25 times that value as a section load,
    and the rating fell from LOW to UNRELIABLE.
    """
    area = math.pi / 4.0
    body = _body(x=[-2.0, 0.0, 2.0])
    ac = _aircraft([], [body], S_ref=area_ratio * area, b_ref=1.0, c_ref=4.0, ref_point=np.zeros(3))
    result = vt.analyze(ac, condition=_condition(alpha=0.0, h=0.52), settings=_settings())
    trust = result.totals.trust
    assert result.totals.CL * area_ratio == pytest.approx(-0.292, abs=0.01)
    assert trust.factors["stall_proximity"] == 0.0
    assert not any("stall" in msg for msg in (*trust.warnings, *trust.recommendations))
    assert trust.rating == "LOW"


def test_the_stall_rule_reads_the_total_lift_of_a_wing_but_not_of_a_body_alone():
    """A result without strip loads: 1.25 times the total lift is a section load for a wing only."""
    from ventorum.core.trust import evaluate_aerodynamic_trust

    case = dict(AR=8.0, CL=2.0, CDi=0.0, n_panels=40, n_chord=64, solver_type="panel3d")
    wing = evaluate_aerodynamic_trust(**case)
    assert wing.factors["stall_proximity"] == pytest.approx(0.85)
    assert any("stall" in msg for msg in wing.warnings)
    body = evaluate_aerodynamic_trust(**case, mesh_stats={"body_only": True})
    assert body.factors["stall_proximity"] == 0.0
    assert not any("stall" in msg for msg in body.warnings)


def _incidence_warnings(trust) -> list[str]:
    """Return the body incidence warnings of a trust score."""
    return [msg for msg in trust.warnings if msg.startswith("Body at incidence")]


def test_body_incidence_rule_warns_then_lowers_the_rating():
    """A body alone: warning from 10 deg, one band lower from 15 deg, at most LOW from 20 deg."""
    from ventorum.core.trust import _PANEL3D_BODY_INCIDENCE_DEG

    assert tuple(_PANEL3D_BODY_INCIDENCE_DEG) == (10.0, 15.0, 20.0)
    ac = _aircraft([], [_body()], **_body_references())
    base = vt.analyze(ac, condition=_condition(), settings=_settings()).totals.trust
    assert base.rating == "HIGH" and _incidence_warnings(base) == []
    expected = {9.0: (None, "HIGH"), 12.0: (None, "HIGH"), 16.0: (0.65, "MODERATE"), 22.0: (0.40, "LOW")}
    for alpha_deg, (score, rating) in expected.items():
        trust = vt.analyze(ac, condition=_condition(alpha=math.radians(alpha_deg)), settings=_settings()).totals.trust
        warned = _incidence_warnings(trust)
        assert trust.rating == rating, (alpha_deg, trust.score)
        if alpha_deg < 10.0:
            assert warned == []
            assert "body_incidence" not in trust.factors
            continue
        assert len(warned) == 1
        assert f"{alpha_deg:.1f} deg" in warned[0] and "'Fuselage'" in warned[0]
        assert "viscous cross-flow" in warned[0] and "Allen and Perkins (1951)" in warned[0]
        if score is None:
            assert "body_incidence" not in trust.factors
            assert trust.score == pytest.approx(base.score, abs=1e-12)
        else:
            assert trust.score == pytest.approx(score, abs=1e-12)
            assert trust.factors["body_incidence"] == pytest.approx(base.score - score, abs=1e-12)


def test_body_incidence_uses_sideslip_and_body_pitch_and_lowers_a_moderate_or_low_rating():
    """The incidence is the angle of the body axis to the free stream; the rule also lowers lower ratings."""
    ac = _aircraft([], [_body()], **_body_references())
    slip = vt.analyze(ac, condition=_condition(alpha=0.0, beta=math.radians(16.0)), settings=_settings())
    assert len(_incidence_warnings(slip.totals.trust)) == 1
    assert "16.0 deg" in _incidence_warnings(slip.totals.trust)[0]
    assert "body_incidence" in slip.totals.trust.factors
    pitched = _aircraft([], [_body(pitch=math.radians(12.0))], **_body_references())
    nose_up = vt.analyze(pitched, condition=_condition(), settings=_settings())
    assert "16.0 deg" in _incidence_warnings(nose_up.totals.trust)[0]
    assert nose_up.totals.trust.rating == "MODERATE"
    # A MODERATE result (body in ground effect) drops to LOW from 15 deg.
    ground = vt.analyze(ac, condition=_condition(alpha=math.radians(16.0), h=2.0), settings=_settings())
    assert ground.totals.trust.rating == "LOW"
    assert ground.totals.trust.score == pytest.approx(0.40, abs=1e-12)
    # A LOW result (blunt base) drops to UNRELIABLE from 15 deg.
    blunt = Aircraft(name="A", surfaces=[], bodies=[_blunt_base_body()], S_ref=math.pi / 4.0, b_ref=1.0,
                     c_ref=6.0, ref_point=np.array([3.0, 0.0, 0.0]))
    low = vt.analyze(blunt, condition=_condition(alpha=math.radians(16.0)), settings=_settings())
    assert low.totals.trust.rating == "UNRELIABLE"
    # A wing with a body at incidence gets the warning too.
    both = vt.analyze(_aircraft([_wing(z=1.5)], [_body()]), condition=_condition(alpha=math.radians(12.0)),
                      settings=_settings(n_panels=8, n_chord=8))
    assert len(_incidence_warnings(both.totals.trust)) == 1
    wing = vt.analyze(_aircraft([_wing(z=1.5)], []), condition=_condition(alpha=math.radians(12.0)),
                      settings=_settings(n_panels=8, n_chord=8))
    assert _incidence_warnings(wing.totals.trust) == []


@pytest.mark.parametrize("plane", ["alpha", "beta", "alpha_and_pitch"])
@pytest.mark.parametrize(("limit_deg", "rating", "score"), [
    (10.0, "HIGH", None), (15.0, "MODERATE", 0.65), (20.0, "LOW", 0.40),
])
def test_body_incidence_rules_act_at_exactly_their_limits(plane, limit_deg, rating, score):
    """The incidence rules act at exactly 10, 15 and 20 deg, in alpha, in beta and with a body pitch.

    The incidence comes from the arc cosine of the axis and free-stream
    directions, so it has a round-off error (14.999999999999996 deg at
    15 deg). The rules must still act at their limits.
    """
    body = _body()
    condition = _condition(alpha=math.radians(limit_deg))
    if plane == "beta":
        condition = _condition(alpha=0.0, beta=math.radians(limit_deg))
    elif plane == "alpha_and_pitch":
        # 5 deg of alpha and the rest as body pitch (9.999999999999975 deg at the 10 deg limit).
        body = _body(pitch=math.radians(limit_deg - 5.0))
        condition = _condition(alpha=math.radians(5.0))
    trust = vt.analyze(_aircraft([], [body], **_body_references()), condition=condition,
                       settings=_settings()).totals.trust
    warned = _incidence_warnings(trust)
    assert len(warned) == 1 and f"{limit_deg:.1f} deg" in warned[0]
    assert trust.rating == rating, trust.score
    if score is None:
        assert "body_incidence" not in trust.factors
    else:
        assert trust.score == pytest.approx(score, abs=1e-12)
        assert trust.factors["body_incidence"] > 0.0


@pytest.mark.parametrize("angle_deg", [6.0, 12.0, 16.0, 22.0])
def test_body_alone_in_sideslip_rates_as_at_the_same_angle_of_attack(angle_deg):
    """A body alone gets the body incidence rule for its sideslip, not the wing sideslip penalty.

    An axisymmetric body at a sideslip angle gets the rating, the score and
    the factors of the same angle of attack.
    """
    ac = _aircraft([], [_body()], **_body_references())
    pitch = vt.analyze(ac, condition=_condition(alpha=math.radians(angle_deg)), settings=_settings()).totals.trust
    slip = vt.analyze(ac, condition=_condition(alpha=0.0, beta=math.radians(angle_deg)),
                      settings=_settings()).totals.trust
    assert "sideslip" not in slip.factors
    assert not any(msg.startswith("Sideslip") for msg in slip.warnings)
    assert slip.rating == pitch.rating
    assert slip.score == pytest.approx(pitch.score, abs=1e-12)
    assert set(slip.factors) == set(pitch.factors)
    for key, value in pitch.factors.items():
        assert slip.factors[key] == pytest.approx(value, abs=1e-12), key
    assert len(_incidence_warnings(slip)) == len(_incidence_warnings(pitch)) == (1 if angle_deg >= 10.0 else 0)


def test_wing_and_wing_with_body_keep_the_sideslip_penalty():
    """A wing alone and a wing with a body keep the wing sideslip penalty and its warning."""
    for bodies in ([], [_body()]):
        trust = vt.analyze(_aircraft([_wing(z=1.5)], bodies), condition=_condition(beta=math.radians(12.0)),
                           settings=_settings(n_panels=8, n_chord=8)).totals.trust
        assert trust.factors["sideslip"] == pytest.approx(0.40)
        assert any(msg.startswith("Sideslip") for msg in trust.warnings)


def test_body_incidence_band_step_is_monotone_and_one_band_lower():
    """The band step of the body incidence rule keeps the order of the scores and lowers the band by one."""
    from ventorum.core.trust import _lower_band_keep_order, _rating_from_score

    order = ("UNRELIABLE", "LOW", "MODERATE", "HIGH")
    scores = np.linspace(0.0, 1.0, 2001)
    stepped = np.array([_lower_band_keep_order(float(score)) for score in scores])
    assert np.all(np.diff(stepped) >= 0.0)
    assert np.all(stepped <= scores)
    for score, lower in zip(scores, stepped):
        before = order.index(_rating_from_score(float(score)))
        assert order.index(_rating_from_score(float(lower))) == max(0, before - 1)
    # HIGH and MODERATE go to the lower limit of the next band; no LOW score goes to 0.
    assert _lower_band_keep_order(1.0) == pytest.approx(0.65)
    assert _lower_band_keep_order(0.70) == pytest.approx(0.40)
    assert _lower_band_keep_order(0.40) > 0.0


def _incidence_wing_body() -> Aircraft:
    """Return a wing with a spheroid fuselage below it for the incidence score order test.

    The rectangular NACA 0012 wing has a semi-span of 3 m and a chord of 1 m.
    The fuselage has a length of 6 m and a diameter of 0.8 m, 0.9 m below the
    wing. With 12 spanwise and 16 chordwise panels the calibrated error model
    rates the result LOW at 12 and 16 deg; at 22 deg stall proximity makes it
    UNRELIABLE before the body incidence rule acts.
    """
    wing = LiftingSurface(
        name="Wing", semi_span=3.0, is_symmetric=True,
        sections=[WingSection(y_frac=0.0, chord=1.0, shape="0012"),
                  WingSection(y_frac=1.0, chord=1.0, shape="0012")],
    )
    fuselage = _body(x=[-1.0, 2.0, 5.0], width=[0.0, 0.8, 0.0], height=[0.0, 0.8, 0.0],
                     position=np.array([0.0, 0.0, -0.9]))
    return _aircraft([wing], [fuselage], ref_point=np.array([0.25, 0.0, 0.0]))


def test_body_incidence_band_step_keeps_the_score_monotone_in_the_angle():
    """From LOW the band step of the body incidence rule gives no jump to a score of 0.

    A LOW wing + body result at 16 deg becomes UNRELIABLE, and it does not
    score below the same case at 22 deg, which is UNRELIABLE before the step.
    """
    from ventorum.core.trust import RATING_SCORE_LOW, RATING_SCORE_MODERATE

    ac = _incidence_wing_body()
    settings = _settings(n_panels=12, n_chord=16)
    trusts = {
        alpha_deg: vt.analyze(ac, condition=_condition(alpha=math.radians(alpha_deg)),
                              settings=settings).totals.trust
        for alpha_deg in (12.0, 16.0, 22.0)
    }
    assert trusts[12.0].rating == "LOW" and "body_incidence" not in trusts[12.0].factors
    step = trusts[16.0]
    before = step.score + step.factors["body_incidence"]
    assert RATING_SCORE_LOW <= before < RATING_SCORE_MODERATE
    assert step.rating == "UNRELIABLE"
    assert step.score == pytest.approx(before * RATING_SCORE_LOW / RATING_SCORE_MODERATE, abs=1e-12)
    late = trusts[22.0]
    assert late.rating == "UNRELIABLE"
    assert trusts[12.0].score >= step.score >= late.score > 0.0


def _body_ground_notes(trust) -> list[str]:
    """Return the body ground notes of a trust score."""
    return [msg for msg in trust.warnings if msg.startswith("Body in ground effect")]


def test_body_in_ground_effect_is_at_most_moderate_with_the_measured_ground_note():
    """A body alone in ground effect is at most MODERATE; a wing with a body gets the ground note only."""
    from ventorum.core.trust import _PANEL3D_BODY_GROUND_BIAS_PERCENT, _PANEL3D_PENALTY_BODY_GROUND

    assert 1.0 - _PANEL3D_PENALTY_BODY_GROUND < 0.85
    lo, hi = _PANEL3D_BODY_GROUND_BIAS_PERCENT
    ac = _aircraft([], [_body()], **_body_references())
    expected_ground = {1.0: _PANEL3D_PENALTY_BODY_GROUND, 0.65: 0.20, 0.58: 0.45}
    for h, ground in expected_ground.items():
        result = vt.analyze(ac, condition=_condition(h=h), settings=_settings())
        trust = result.totals.trust
        notes = _body_ground_notes(trust)
        assert len(notes) == 1, (h, trust.warnings)
        assert f"{lo} to {hi} % low" in notes[0]
        assert "at most MODERATE" in notes[0] and "validation/panel3d_body_mesh.py" in notes[0]
        assert trust.factors["ground_proximity"] == pytest.approx(ground)
        assert trust.rating in ("MODERATE", "LOW", "UNRELIABLE")
    free = vt.analyze(ac, condition=_condition(), settings=_settings())
    assert _body_ground_notes(free.totals.trust) == []
    assert free.totals.trust.factors["ground_proximity"] == 0.0
    assert free.totals.trust.rating == "HIGH"
    both = vt.analyze(_aircraft([_wing(z=2.0)], [_body()]), condition=_condition(h=1.5),
                      settings=_settings(n_panels=8, n_chord=8))
    both_notes = _body_ground_notes(both.totals.trust)
    assert len(both_notes) == 1
    assert f"{lo} to {hi} % low" in both_notes[0]
    assert "at most MODERATE" not in both_notes[0]
    # No body ground cap with a wing: the clearance (h_min / c_max >= 0.3 here) gives no ground penalty.
    assert both.details["h_min"] / 1.0 >= 0.3
    assert both.totals.trust.factors["ground_proximity"] == pytest.approx(0.0)
    wing = vt.analyze(_aircraft([_wing(z=2.0)], []), condition=_condition(h=1.5),
                      settings=_settings(n_panels=8, n_chord=8))
    assert _body_ground_notes(wing.totals.trust) == []


def _force_messages(messages) -> list[str]:
    """Return the warnings and the notes of the pressure force check of a body alone."""
    return [msg for msg in messages if msg.startswith("Body pressure force")]


def test_body_alone_blunt_base_warns_with_the_pressure_force_check():
    """A blunt-base body alone fails the closed-body pressure force check and is not HIGH."""
    blunt = SlenderBody(
        name="BluntBase", x=[0.0, 1.0, 6.0], width=[0.0, 1.0, 1.0], height=[0.0, 1.0, 1.0],
    )
    ac = Aircraft(
        name="A", surfaces=[], bodies=[blunt], S_ref=math.pi / 4.0, b_ref=1.0, c_ref=6.0,
        ref_point=np.array([3.0, 0.0, 0.0]),
    )
    result = vt.analyze(
        ac, condition=_condition(), settings=SolverSettings(solver_type="panel3d"),
    )
    trust = result.totals.trust
    # The rule of the blunt end sets the penalty. The rim of the base explains the force, so the force gives a note.
    assert _PANEL3D_BODY_FORCE_NOTE_LEVEL < abs(result.totals.CDi_nearfield) < 1.0
    assert trust.factors["body_blunt_end"] == pytest.approx(0.40)
    assert trust.score == pytest.approx(max(0.0, 1.0 - sum(trust.factors.values())), abs=1e-12)
    assert trust.score <= 0.60 + 1e-12
    assert trust.rating in ("LOW", "UNRELIABLE")
    body_checks = _force_messages(trust.warnings)
    assert len(body_checks) == 1
    assert "closed body without a wake has no such force in steady potential flow" in body_checks[0]
    assert "d'Alembert" in body_checks[0]
    assert "blunt base or a sharp edge gives a spurious force" in body_checks[0]
    assert "mesh error is probably" not in body_checks[0]


def test_body_alone_pressure_force_check_gives_body_advice_not_wing_advice():
    """The body pressure force check advises the body mesh settings, not the wing chordwise count."""
    stats = {"body_only": True, "body_meshes": [{"name": "Blunt", "n_rings": 32, "n_circ": 32}]}
    penalties, warnings_list, recommendations = panel3d_mesh_checks(stats, 0.0, -0.9, None, error_model=True)
    assert penalties["mesh_resolution"] == pytest.approx(0.40)
    assert any(msg.startswith("Body pressure force check") for msg in warnings_list)
    advice = " ".join(recommendations)
    assert "n_chord" not in advice
    assert "panel_body_n_rings" in advice and "panel_body_n_circ" in advice
    # A wing result keeps the chordwise advice.
    _, _, wing_advice = panel3d_mesh_checks({}, 0.01, 0.02, 40, error_model=True)
    assert any("Increase n_chord" in msg for msg in wing_advice)


def _force_check(force: float, profiles=("linear",), s_ref: float = 0.5, area: float = 0.5, corner_deg: float = 40.0):
    """Return the penalty, the messages and the advice for a force [-] on q times the largest section area.

    The bodies have the *profiles* and the largest section *area* [m^2]. A
    linear body has the largest corner *corner_deg* [deg]. The coefficient is
    on the reference area *s_ref* [m^2].
    """
    entries = [{"name": f"Body {k}", "n_rings": 32, "n_circ": 32, "largest_section_area": area, "profile": profile,
                "corner_deg": corner_deg if profile == "linear" else 0.0} for k, profile in enumerate(profiles)]
    penalties, messages, advice = panel3d_mesh_checks(
        {"body_only": True, "S_ref": s_ref, "body_meshes": entries}, 0.0, force * area / s_ref, None, error_model=True)
    return penalties["mesh_resolution"], _force_messages(messages), advice


def test_body_pressure_force_check_has_one_level_for_each_profile():
    """A linear body gets a note from 0.07 and a penalty from the level of its corner. A spheroid has a small level.

    A correct solution of a spheroid has no force, but the corners of a
    linear body give one. Regression: both profiles had the levels 0.07 and
    0.21, so a wrong solution of a spheroid passed, and a steep nose gave LOW.
    """
    note, linear, smooth = _PANEL3D_BODY_FORCE_NOTE_LEVEL, _PANEL3D_BODY_FORCE_LEVELS["linear"], _PANEL3D_BODY_FORCE_LEVELS["spheroid"]
    assert 0.0 < smooth < note < linear
    for sign in (1.0, -1.0):
        assert _force_check(sign * 0.99 * note) == (0.0, [], [])
        for force in (1.01 * note, 0.99 * linear):
            penalty, messages, advice = _force_check(sign * force)
            assert penalty == 0.0 and len(messages) == 1
            assert messages[0].startswith("Body pressure force note") and "does not lower the rating" in messages[0]
            assert f"{force:.4f}" in messages[0]
            assert len(advice) == 1 and "panel_body_n_rings" in advice[0]
        penalty, messages, _ = _force_check(sign * 1.01 * linear)
        assert penalty == pytest.approx(0.40) and len(messages) == 1
        assert messages[0].startswith("Body pressure force check")
        assert "error below 5 % had a force below this level" in messages[0]
        assert _force_check(sign * 0.99 * smooth, ["spheroid"]) == (0.0, [], [])
        penalty, messages, advice = _force_check(sign * 1.01 * smooth, ["spheroid"])
        assert penalty == pytest.approx(0.40) and len(messages) == 1
        assert messages[0].startswith("Body pressure force check") and "wrong solution" in messages[0]
        # A correct solution can have this force too, and the text says when.
        assert "only on a coarse body mesh very close to the ground or to another body" in messages[0]
        assert "panel_backend" in " ".join(advice)
    assert _force_check(1.01 * smooth, ["spheroid", "spheroid"])[0] == pytest.approx(0.40)


@pytest.mark.parametrize("corner_deg, level", [(60.0, 0.675), (40.0, 0.30), (20.0, 0.075), (12.0, 0.027), (7.0, 0.01), (0.0, 0.01)])
def test_the_force_level_of_a_linear_body_follows_its_largest_corner(corner_deg, level):
    """The level grows with the square of the corner, as the corner force of a correct solution. The least is 0.01.

    Regression: with one level of 0.4 the check saw no wrong solution of a
    hull with corners of 14 to 20 deg.
    """
    assert _force_check(0.99 * level, corner_deg=corner_deg)[0] == 0.0
    penalty, messages, _ = _force_check(1.01 * level, corner_deg=corner_deg)
    assert penalty == pytest.approx(0.40) and messages[0].startswith("Body pressure force check")
    assert f"above the level {level:.3g} " in messages[0]
    # The forces of several bodies can add, each on its own section area. A spheroid adds nothing.
    entry = {"profile": "linear", "corner_deg": corner_deg, "largest_section_area": 2.0}
    least = _PANEL3D_BODY_FORCE_LEVELS["spheroid"]
    corner_level = 0.30 * (corner_deg / 40.0) ** 2
    for entries, expected in (([entry], corner_level), ([entry, entry], 2.0 * corner_level),
                              ([entry, {**entry, "largest_section_area": 0.5}], 1.25 * corner_level),
                              ([entry, {"profile": "spheroid", "corner_deg": 0.0, "largest_section_area": 4.0}], 0.5 * corner_level)):
        assert _body_force_level(entries) == pytest.approx(max(expected, least), rel=1e-12)
    # A concave corner has its own level, and the larger one counts.
    concave = 0.20 * (30.0 / 40.0) ** 2
    assert _body_force_level([{**entry, "concave_deg": 30.0}]) == pytest.approx(max(corner_level, concave, least), rel=1e-12)
    # The rim of a blunt end is a corner of 90 deg. Its force has the penalty of the blunt end rule.
    assert _body_force_level([{**entry, "blunt_ends": ["tail"]}]) == pytest.approx(0.30 * (90.0 / 40.0) ** 2)


def test_body_pressure_force_check_uses_q_times_the_largest_section_area():
    """The pressure force check of a body alone measures the force on q times the largest body section area.

    The same force gives the same result at any reference area of the
    coefficients: a coefficient on the user's S_ref is scaled to the
    largest section area before the comparison with the levels.
    """
    for profile in ("linear", "spheroid"):
        for force in (0.005, 0.02, 0.09, 0.5):
            first = _force_check(force, [profile])
            for s_ref in (2.0, 8.0, 20.0):
                assert _force_check(force, [profile], s_ref) == first
            for text in first[1]:
                assert "q times the largest body section area" in text and "--force-table" in text
                # Above a plane that is not parallel to the stream the number is not the drag.
                assert "(above a ground plane that is not parallel to the stream, of the pressure force along the plane)" in text


@pytest.mark.parametrize("part", ["rear", "front"])
def test_a_wrong_solution_of_a_spheroid_is_low_or_below(monkeypatch, part):
    """Wrong sources on one half of a spheroid change its moment by 13 %, and the pressure force shows it.

    Regression: the force of 0.03 was below the level of 0.07, and the
    result was HIGH.
    """
    from ventorum.panel3d.solver import PanelSolver

    ac = _body_aircraft(_body(x=[0.0, 3.75, 7.5]))
    settings = SolverSettings(solver_type="panel3d", panel_cache=False)
    right = vt.analyze(ac, condition=_condition(), settings=settings).totals
    assert right.trust.rating == "HIGH" and abs(right.CDi_nearfield) < 1e-12
    onsets = PanelSolver._unit_onsets

    def wrong(self, ref_point):
        velocity, sources = onsets(self, ref_point)
        rear = self.centroids[:, 0] > 3.75
        return velocity, np.where((rear if part == "rear" else ~rear)[:, None], 0.5 * sources, sources)

    monkeypatch.setattr(PanelSolver, "_unit_onsets", wrong)
    result = vt.analyze(ac, condition=_condition(), settings=settings).totals
    assert result.Cm / right.Cm - 1.0 == pytest.approx(-0.13, abs=0.01)
    assert abs(result.CDi_nearfield) == pytest.approx(0.03, abs=0.003)
    assert result.trust.factors["mesh_resolution"] == pytest.approx(0.40)
    assert result.trust.rating == "LOW"
    assert len(_force_messages(result.trust.warnings)) == 1


@pytest.mark.parametrize("nose", [0.5, 0.8])
def test_a_steep_nose_keeps_the_rating_of_its_mesh(nose):
    """The corner force of a correct solution does not lower the rating, and the rating does not flip with the mesh.

    A cylinder of 10 diameters has a nose cone of 45 deg or 32 deg half
    angle. The force changes with the counts and passes 0.07 on some meshes.
    Regression: these meshes were LOW or UNRELIABLE, between MODERATE meshes.
    """
    body = SlenderBody(name="Steep", x=[0.0, nose, 7.5, 10.0], width=[0.0, 1.0, 1.0, 0.0], height=[0.0, 1.0, 1.0, 0.0])
    forces, scores = [], []
    for count in (20, 22, 24, 26, 28, 30):
        settings = SolverSettings(solver_type="panel3d", panel_body_n_rings=count, panel_body_n_circ=count)
        totals = vt.analyze(_body_aircraft(body), condition=_condition(), settings=settings).totals
        forces.append(abs(totals.CDi_nearfield))
        scores.append(totals.trust.score)
        assert totals.trust.factors["mesh_resolution"] == 0.0
        assert len(_force_messages(totals.trust.warnings)) == int(forces[-1] > _PANEL3D_BODY_FORCE_NOTE_LEVEL)
    assert max(forces) > _PANEL3D_BODY_FORCE_NOTE_LEVEL
    assert scores == sorted(scores)


def test_the_pressure_force_of_a_turning_body_is_physical():
    """With a pitch rate a closed body has a pressure force from the momentum of the fluid, so the check does not act.

    The momentum of the fluid about a turning body also turns. In a steady
    turn the drag on q times the section area S is
    (q L / V) (volume / (S L)) (k2 - k1) sin(2 alpha), with Lamb's factors.
    """
    from ventorum.reference.analytic3d import ellipsoid_coefficients

    body = _body(x=[-3.0, 0.0, 3.0])
    axial, cross, _ = ellipsoid_coefficients(3.0, 0.5, 0.5)
    factor = cross / (2.0 - cross) - axial / (2.0 - axial)
    ac = _aircraft([], [body], S_ref=math.pi / 4.0, b_ref=1.0, c_ref=6.0, ref_point=np.zeros(3))
    alpha, rate = math.radians(8.0), 2.0
    still = vt.analyze(ac, condition=_condition(alpha=alpha), settings=_settings()).totals
    turning = vt.analyze(ac, condition=_condition(alpha=alpha, q=rate), settings=_settings()).totals
    drag = rate / _V_INF * body.volume() / (math.pi / 4.0) * factor * math.sin(2.0 * alpha)
    assert turning.CDi_nearfield == pytest.approx(drag, rel=0.05)
    assert drag > 5.0 * _PANEL3D_BODY_FORCE_LEVELS["spheroid"]
    assert turning.trust.factors["mesh_resolution"] == 0.0
    assert not _force_messages(turning.trust.warnings)
    assert turning.trust.score == still.trust.score
    # The rule of a blunt end does not read the force, so it also acts on a turning body.
    blunt = vt.analyze(_body_aircraft(_blunt_base_body()), condition=_condition(q=rate), settings=_settings()).totals.trust
    assert blunt.factors["body_blunt_end"] == pytest.approx(0.40) and blunt.rating == "LOW"


@pytest.mark.parametrize("alpha_deg", [0.0, 4.0])
@pytest.mark.parametrize("tilt_deg", [4.0, 8.0])
def test_a_plane_that_is_not_parallel_to_the_stream_gives_a_physical_drag(alpha_deg, tilt_deg):
    """The suction of a tilted ground plane has a part along the stream. The check reads the force along the plane.

    The exact force is normal to the plane. Regression: the drag from the
    suction was read as an error of the solve.
    """
    from ventorum.solvers.panel3d import PanelMethodSolver

    tilt, alpha = math.radians(tilt_deg), math.radians(alpha_deg)
    normal = np.array([math.sin(tilt), 0.0, math.cos(tilt)])
    clearance = math.hypot(normal[0], 0.5 * normal[2]) + 0.05   # the spheroid has the semi-axes 1 m and 0.5 m
    ac = _aircraft([], [_body(x=[-1.0, 0.0, 1.0])], S_ref=math.pi / 4.0, b_ref=1.0, c_ref=2.0, ref_point=np.zeros(3))
    totals = PanelMethodSolver().solve(ac, _condition(alpha=alpha), SolverSettings(solver_type="panel3d"),
                                       ground=GroundPlane(normal=normal, offset=-clearance)).totals
    level = _PANEL3D_BODY_FORCE_LEVELS["spheroid"]
    # The drag is the suction times the sine of the angle from the plane to the stream.
    assert totals.CDi_nearfield == pytest.approx(totals.CL * math.tan(tilt + alpha), abs=0.4 * level)
    assert abs(totals.CDi_nearfield) > 2.0 * level
    assert totals.trust.factors["mesh_resolution"] == 0.0 and not _force_messages(totals.trust.warnings)


@pytest.mark.parametrize("beta_deg, bank_deg", [(-8.0, 25.0), (8.0, -25.0), (-12.0, 40.0)])
def test_the_force_above_a_banked_plane_in_sideslip_is_normal_to_the_plane(beta_deg, bank_deg):
    """The side force counts in the force along the plane with its sign (y to the right).

    The exact force is normal to the plane, so its part along the plane is
    zero. A wrong sign of the side force gives a part above the level.
    """
    from ventorum.aero.system import freestream_direction, lift_direction, side_direction
    from ventorum.solvers.panel3d import PanelMethodSolver, _force_along_ground

    condition = _condition(alpha=math.radians(4.0), beta=math.radians(beta_deg))
    bank = math.radians(bank_deg)
    plane = GroundPlane(normal=np.array([0.0, math.sin(bank), math.cos(bank)]), offset=-0.55)
    ac = _aircraft([], [_body(x=[-1.0, 0.0, 1.0])], S_ref=math.pi / 4.0, b_ref=1.0, c_ref=2.0, ref_point=np.zeros(3))
    totals = PanelMethodSolver().solve(ac, condition, SolverSettings(solver_type="panel3d"), ground=plane).totals
    level = _PANEL3D_BODY_FORCE_LEVELS["spheroid"]
    stream = freestream_direction(condition.alpha, condition.beta)
    parts = (totals.CDi_nearfield * stream, totals.CL * lift_direction(condition.alpha),
             totals.CY * side_direction(condition.alpha, condition.beta))
    along = stream - (stream @ plane.normal) * plane.normal
    along /= np.linalg.norm(along)
    drag, lift, side = (float(part @ along) for part in parts)
    assert _force_along_ground(totals, condition, plane) == pytest.approx(drag + lift + side, abs=1e-12)
    force = sum(parts)
    assert np.linalg.norm(force - (force @ plane.normal) * plane.normal) < 0.4 * level
    # The drag, and the sum with a wrong sign of the side force, are above the level.
    assert min(abs(drag), abs(drag + lift - side)) > 1.2 * level
    assert totals.trust.factors["mesh_resolution"] == 0.0 and not _force_messages(totals.trust.warnings)


def test_a_spheroid_near_the_ground_or_a_second_body_passes_the_pressure_force_check():
    """The ground and a second body take the fore-aft symmetry away: a correct solution has a small force."""
    body = _body(x=[-1.0, 0.0, 1.0])
    ac = _aircraft([], [body], S_ref=math.pi / 4.0, b_ref=1.0, c_ref=2.0, ref_point=np.zeros(3))
    for count in (16, 32):
        settings = SolverSettings(solver_type="panel3d", panel_body_n_rings=count, panel_body_n_circ=count)
        alpha = math.radians(8.0)
        lowest = math.hypot(math.sin(alpha), 0.5 * math.cos(alpha))
        totals = vt.analyze(ac, condition=_condition(alpha=alpha, h=lowest + 0.05), settings=settings).totals
        assert 1e-4 < abs(totals.CDi_nearfield) < _PANEL3D_BODY_FORCE_LEVELS["spheroid"]
        assert totals.trust.factors["mesh_resolution"] == 0.0 and not _force_messages(totals.trust.warnings)
        # The same for two spheroids of different size in line, 0.05 m apart.
        pair = [_body(name="Front", x=[-1.0, 0.0, 1.0]),
                _body(name="Rear", x=[-0.5, 0.0, 0.5], width=[0.0, 0.5, 0.0], height=[0.0, 0.5, 0.0],
                      position=np.array([1.55, 0.0, 0.0]))]
        totals = vt.analyze(_aircraft([], pair, S_ref=math.pi / 4.0, b_ref=1.0, c_ref=2.0), condition=_condition(),
                            settings=settings).totals
        assert 1e-4 < abs(totals.CDi_nearfield) < _PANEL3D_BODY_FORCE_LEVELS["spheroid"]
        assert totals.trust.factors["mesh_resolution"] == 0.0 and not _force_messages(totals.trust.warnings)


def _cone_cylinder_hull() -> SlenderBody:
    """Return the pointed cone-cylinder-cone hull of the lattice tests (length 8.3 m, diameter 0.8 m)."""
    return SlenderBody(name="Hull", x=[-2.5, 0.0, 3.0, 5.8], width=[0.0, 0.8, 0.8, 0.0],
                       height=[0.0, 0.8, 0.8, 0.0])


def _hull_rating(s_ref: float, count: int):
    """Return the trust score of the hull alone at alpha 4 deg with a body mesh of count x count."""
    ac = Aircraft(name="H", surfaces=[], bodies=[_cone_cylinder_hull()], S_ref=s_ref, b_ref=0.8, c_ref=8.3,
                  ref_point=np.array([1.0, 0.0, 0.0]))
    settings = SolverSettings(solver_type="panel3d", panel_body_n_rings=count, panel_body_n_circ=count)
    return vt.analyze(ac, condition=_condition(), settings=settings)


def test_solver_gives_the_body_section_scale_of_the_pressure_force_check():
    """A blunt elliptic body alone gets the same force check at any reference area, also from the cached geometry."""
    body = SlenderBody(name="Blunt", x=[0.0, 1.0, 6.0], width=[0.0, 1.6, 1.6], height=[0.0, 0.8, 0.8])
    area = math.pi / 4.0 * 1.6 * 0.8   # largest section area [m^2]
    texts = []
    for s_ref in (area, 600.0, 0.5 * area):
        ac = Aircraft(name="B", surfaces=[], bodies=[body], S_ref=s_ref, b_ref=1.6, c_ref=6.0,
                      ref_point=np.array([3.0, 0.0, 0.0]))
        res = vt.analyze(ac, condition=FlightCondition(V_inf=30.0, alpha=math.radians(4.0)),
                         settings=SolverSettings(solver_type="panel3d"))
        force = abs(res.totals.CDi_nearfield) * s_ref / area
        assert force > _PANEL3D_BODY_FORCE_NOTE_LEVEL
        texts += _force_messages(res.totals.trust.warnings)
        assert f"{force:.4f}" in texts[-1]
    assert len(texts) == 3 and len(set(texts)) == 1



def test_body_pressure_force_rating_does_not_depend_on_the_reference_area():
    """The pointed hull alone gets the same rating at S_ref 0.5, 2, 8 and 20 m^2 (same body, mesh and flow)."""
    results = [_hull_rating(s_ref, 24) for s_ref in (math.pi / 4.0 * 0.64, 2.0, 8.0, 20.0)]
    first = results[0].totals.trust
    for result in results:
        trust = result.totals.trust
        assert trust.rating == first.rating
        assert trust.score == pytest.approx(first.score, abs=1e-12)
        assert trust.factors.get("mesh_resolution", 0.0) == pytest.approx(0.0)
        assert not _force_messages(trust.warnings)


def test_body_pressure_force_check_does_not_flip_the_hull_rating_with_the_mesh():
    """The corner force of the pointed hull changes sign from 16 to 28 rings; the rating follows the body mesh rule.

    The force on q times the largest section area stays below the note
    level at each count, so the rating comes from the graded body mesh
    rule alone and does not fall with a finer mesh.
    """
    scores = []
    for count in (16, 20, 24, 28):
        result = _hull_rating(math.pi / 4.0 * 0.64, count)
        trust = result.totals.trust
        info = result.details["mesh_stats"]["body_meshes"][0]
        assert trust.factors.get("mesh_resolution", 0.0) == pytest.approx(0.0), count
        assert trust.score == pytest.approx(1.0 - _graded_body_penalty(info["volume_error"], "linear", info["corner_sum"]), abs=1e-12)
        assert trust.rating in ("MODERATE", "HIGH"), (count, trust.score)
        scores.append(trust.score)
    assert scores == sorted(scores)


def _blunt_base_body() -> SlenderBody:
    """Return the conical-nose body with a flat base disk (length 6 m, diameter 1 m)."""
    return SlenderBody(name="BluntBase", x=[0.0, 1.0, 6.0], width=[0.0, 1.0, 1.0], height=[0.0, 1.0, 1.0])


def _blunt_warnings(trust) -> list[str]:
    """Return the blunt body end warnings of a trust score."""
    return [msg for msg in trust.warnings if msg.startswith("Blunt body end")]


def test_blunt_end_rule_warns_and_keeps_the_rating_at_low_or_below():
    """A body mesh entry with a blunt end gets the warning and the penalty that alone gives LOW."""
    from ventorum.core.trust import _PANEL3D_PENALTY_BODY_BLUNT_END

    stats = {"body_meshes": [{"name": "Hull", "n_rings": 32, "n_circ": 32, "blunt_ends": ["tail"]}]}
    penalties, warnings_list, recommendations = panel3d_mesh_checks(stats)
    assert _PANEL3D_PENALTY_BODY_BLUNT_END > 1.0 - 0.65
    assert penalties["body_blunt_end"] == pytest.approx(_PANEL3D_PENALTY_BODY_BLUNT_END)
    blunt = [msg for msg in warnings_list if msg.startswith("Blunt body end")]
    assert len(blunt) == 1
    assert "'Hull'" in blunt[0] and "tail" in blunt[0]
    assert "separates" in blunt[0] and "attached potential flow" in blunt[0]
    assert "no base drag and no base lift" in blunt[0]
    assert "about -0.1 for small bodies" in blunt[0] and "Hoerner" in blunt[0]
    assert "at most LOW" in blunt[0] and "base-separation model" in blunt[0]
    assert any("pointed or rounded end" in msg for msg in recommendations)
    # The rim of the base is a corner of 90 deg for the pressure force check, so its force gives a note only.
    stats_force = dict(stats, body_only=True)
    penalties, messages, _ = panel3d_mesh_checks(stats_force, 0.0, -0.9, None, error_model=True)
    assert penalties["mesh_resolution"] == 0.0 and _force_messages(messages)[0].startswith("Body pressure force note")
    assert penalties["body_blunt_end"] == pytest.approx(_PANEL3D_PENALTY_BODY_BLUNT_END)
    # A larger force has the penalty of the check, which reads the same base force: the two penalties do not add.
    penalties, _, _ = panel3d_mesh_checks(stats_force, 0.0, -1.6, None, error_model=True)
    assert penalties["mesh_resolution"] == pytest.approx(0.40)
    assert penalties["body_blunt_end"] == pytest.approx(max(0.0, _PANEL3D_PENALTY_BODY_BLUNT_END - 0.40))
    # A pointed body has no blunt end rule.
    pointed = {"body_meshes": [{"name": "Spheroid", "n_rings": 32, "n_circ": 32, "blunt_ends": []}]}
    penalties, warnings_list, _ = panel3d_mesh_checks(pointed)
    assert "body_blunt_end" not in penalties
    assert not any(msg.startswith("Blunt body end") for msg in warnings_list)


def _blunt_nose_body() -> SlenderBody:
    """Return the body with a flat nose disk and a conical tail (length 6 m, diameter 1 m)."""
    return SlenderBody(name="BluntNose", x=[0.0, 5.0, 6.0], width=[1.0, 1.0, 0.0], height=[1.0, 1.0, 0.0])


def test_blunt_end_warning_gives_a_flat_nose_its_own_text():
    """A flat nose gets its own text; the base separation text with the Hoerner base pressure is for a base only."""
    def warning(ends):
        stats = {"body_meshes": [{"name": "Body", "n_rings": 32, "n_circ": 32, "blunt_ends": ends}]}
        blunt = [msg for msg in panel3d_mesh_checks(stats)[1] if msg.startswith("Blunt body end")]
        assert len(blunt) == 1
        return blunt[0]

    base_only = ("Hoerner", "base pressure coefficient", "-0.1", "no base drag", "base-separation model",
                 "A real base separates")
    nose_only = ("flat nose", "separates at the sharp rim", "reattaches on the body side", "separation bubble",
                 "Sigurdson", "does not include")
    nose = warning(["nose"])
    assert "'Body' has a blunt nose" in nose and "at most LOW" in nose
    assert all(phrase in nose for phrase in nose_only), nose
    assert not any(phrase in nose for phrase in base_only), nose
    tail = warning(["tail"])
    assert all(phrase in tail for phrase in base_only), tail
    assert not any(phrase in tail for phrase in nose_only[1:]), tail
    both = warning(["nose", "tail"])
    assert all(phrase in both for phrase in nose_only + base_only[:2]), both
    # A flat-nose body alone gets the nose text from the solver.
    ac = Aircraft(name="A", surfaces=[], bodies=[_blunt_nose_body()], S_ref=math.pi / 4.0, b_ref=1.0, c_ref=6.0,
                  ref_point=np.array([3.0, 0.0, 0.0]))
    trust = vt.analyze(ac, condition=_condition(), settings=_settings()).totals.trust
    assert len(_blunt_warnings(trust)) == 1
    assert "separates at the sharp rim" in _blunt_warnings(trust)[0]
    assert "Hoerner" not in _blunt_warnings(trust)[0]
    # A wing with a flat-nose body is refused with the nose reason, not the base reason.
    with pytest.raises(InputError) as exc:
        vt.analyze(_aircraft([_wing(z=1.5)], [_blunt_nose_body()]), condition=_condition(),
                   settings=_settings(n_panels=8, n_chord=8))
    assert "separates at the sharp rim" in str(exc.value)
    assert "a real base separates" not in str(exc.value) and "no base drag" not in str(exc.value)


@pytest.mark.parametrize(("name", "body", "ends"), [
    ("blunt_base", _blunt_base_body(), ["tail"]),
    ("blunt_nose", SlenderBody(name="BluntNose", x=[0.0, 5.0, 6.0], width=[1.0, 1.0, 0.0],
                               height=[1.0, 1.0, 0.0]), ["nose"]),
    ("cylinder", SlenderBody(name="Cylinder", x=[0.0, 6.0], width=[1.0, 1.0], height=[1.0, 1.0]),
     ["nose", "tail"]),
])
def test_body_alone_with_a_blunt_end_is_rated_low_or_below(name, body, ends):
    """A body alone with a blunt end (flat nose or base disk) is LOW or below and gets the warning."""
    ac = Aircraft(name="A", surfaces=[], bodies=[body], S_ref=math.pi / 4.0, b_ref=1.0, c_ref=6.0,
                  ref_point=np.array([3.0, 0.0, 0.0]))
    # 24 x 24: a body with two base disks of the default 32 x 32 mesh is above the 2000-panel cap.
    settings = SolverSettings(solver_type="panel3d", panel_body_n_rings=24, panel_body_n_circ=24)
    result = vt.analyze(ac, condition=_condition(), settings=settings)
    trust = result.totals.trust
    assert result.details["mesh_stats"]["body_meshes"][0]["blunt_ends"] == ends
    assert trust.rating in ("LOW", "UNRELIABLE")
    assert trust.score <= 0.60 + 1e-12
    assert len(_blunt_warnings(trust)) == 1
    for end in ends:
        assert end in _blunt_warnings(trust)[0]
    combined = trust.factors.get("mesh_resolution", 0.0) + trust.factors["body_blunt_end"]
    assert combined == pytest.approx(0.40)


def test_wing_with_a_blunt_body_is_refused_and_pointed_body_has_no_blunt_rule():
    """A wing with a blunt-end body is refused until a separation model of the end exists; a pointed body solves."""
    for body, model in ((_blunt_base_body(), "base-separation model"),
                        (_blunt_nose_body(), "separation model of a flat nose")):
        with pytest.raises(InputError) as exc:
            vt.analyze(_aircraft([_wing(z=1.5)], [body]), condition=_condition(),
                       settings=_settings(n_panels=8, n_chord=8))
        message = str(exc.value)
        assert repr(body.name) in message and "blunt" in message
        assert "lifting surface" in message and model in message
        assert "pointed or rounded end" in message
    pointed = vt.analyze(_aircraft([_wing(z=1.5)], [_body()]), condition=_condition(),
                         settings=_settings(n_panels=8, n_chord=8))
    assert pointed.details["mesh_stats"]["body_meshes"][0]["blunt_ends"] == []
    assert "body_blunt_end" not in pointed.totals.trust.factors
    assert _blunt_warnings(pointed.totals.trust) == []


def test_pointed_body_default_mesh_keeps_high_rating_with_pressure_force_check():
    """A pointed body with the default mesh stays HIGH with the restored drag check."""
    result = vt.analyze(
        _aircraft([], [_body()], **_body_references()),
        condition=_condition(),
        settings=SolverSettings(solver_type="panel3d"),
    )
    trust = result.totals.trust
    assert abs(result.totals.CDi_nearfield) < PANEL3D_DRAG_ABSOLUTE_FLOOR
    assert trust.rating == "HIGH"
    info = result.details["mesh_stats"]["body_meshes"][0]
    assert trust.score == pytest.approx(1.0 - _graded_body_penalty(info["volume_error"], "spheroid"), abs=1e-12)
    assert trust.factors.get("mesh_resolution", 0.0) == pytest.approx(0.0)
    assert not any("closed body has no pressure force" in msg for msg in trust.warnings)


def test_every_body_result_has_the_potential_flow_limits_note():
    """A body alone and a body with a wing carry the potential-flow limits note."""
    alone = vt.analyze(_aircraft([], [_body()], **_body_references()), condition=_condition(),
                       settings=_settings())
    both = vt.analyze(_aircraft([_wing(z=1.5)], [_body()]), condition=_condition(),
                      settings=_settings())
    for result in (alone, both):
        notes = list(result.details["notes"]) + list(result.totals.trust.warnings)
        text = " ".join(notes)
        assert "no viscous cross-flow lift" in text
        assert "Munk moment is usually larger than the moment of a real body" in text
        assert "afterbody separation" in text
        assert "blunt base separates in real flow" in text
        assert "blunt base or a sharp edge gives a spurious force" in text
        assert any("in this version" in msg for msg in notes)



def _refused_body_cases() -> dict[str, SlenderBody]:
    """Return the three bodies that the default body mesh refuses above the 2000-panel cap."""
    return {
        "spheroid20": SlenderBody(
            name="F20", x=[0.0, 4.0, 8.0], width=[0.0, 0.4, 0.0], height=[0.0, 0.4, 0.0],
            profile="spheroid",
        ),
        "double_cone": SlenderBody(
            name="DC", x=[0.0, 3.0, 6.0], width=[0.0, 1.0, 0.0], height=[0.0, 1.0, 0.0],
        ),
        "lattice_hull": SlenderBody(
            name="Hull", x=[-2.5, 0.0, 3.0, 5.8], width=[0.0, 0.8, 0.8, 0.0],
            height=[0.0, 0.8, 0.8, 0.0],
        ),
    }


def _body_aircraft(body: SlenderBody) -> Aircraft:
    """Return a body-only aircraft with the reference values of its largest section."""
    length = float(body.x[-1] - body.x[0])
    s_ref = math.pi / 4.0 * float(np.max(body.width)) * float(np.max(body.height))
    return Aircraft(name="A", surfaces=[], bodies=[body], S_ref=s_ref,
                    b_ref=float(np.max(body.width)), c_ref=length,
                    ref_point=np.array([body.x[0] + 0.5 * length, 0.0, 0.0]) + body.position)


def test_body_mesh_resolution_setting_default_mesh_is_bit_identical():
    """The default setting keeps the body mesh and loads bit-identical."""
    ac = _aircraft([], [_body()], **_body_references())
    default = vt.analyze(
        ac, condition=_condition(),
        settings=SolverSettings(solver_type="panel3d", panel_cache=False),
    )
    explicit = vt.analyze(
        ac, condition=_condition(),
        settings=SolverSettings(solver_type="panel3d", panel_cache=False,
                                panel_body_n_rings=32, panel_body_n_circ=32),
    )
    np.testing.assert_array_equal(default.details["mesh"].nodes, explicit.details["mesh"].nodes)
    np.testing.assert_array_equal(default.details["mesh"].panels, explicit.details["mesh"].panels)
    assert default.totals.CL == explicit.totals.CL
    assert default.totals.Cm == explicit.totals.Cm
    assert default.totals.Cn == explicit.totals.Cn
    info = default.details["mesh_stats"]["body_meshes"][0]
    assert info["n_rings"] == 32 and info["n_circ"] == 32 and info["n_panels"] == 1280


@pytest.mark.parametrize("case", ["spheroid20", "double_cone", "lattice_hull"])
def test_body_mesh_resolution_setting_solves_the_refused_cases(case):
    """The three bodies that the default mesh refuses solve with a coarser explicit mesh."""
    body = _refused_body_cases()[case]
    ac = _body_aircraft(body)
    with pytest.raises(InputError) as exc:
        vt.analyze(ac, condition=_condition(), settings=SolverSettings(solver_type="panel3d"))
    message = str(exc.value)
    assert "2000" in message
    assert "panel_body_n_rings" in message and "panel_body_n_circ" in message
    # The refused message gives an example setting and its full panel count.
    numbers = [int(token) for token in re.findall(r"\d+", message)]
    assert any(number <= 2000 and number > 100 for number in numbers)
    result = vt.analyze(
        ac, condition=_condition(),
        settings=SolverSettings(solver_type="panel3d", panel_body_n_rings=24, panel_body_n_circ=24),
    )
    assert result.converged
    assert math.isfinite(result.totals.Cm)
    info = result.details["mesh_stats"]["body_meshes"][0]
    assert info["n_rings"] == 24 and info["n_circ"] == 24
    assert info["n_panels"] <= PANEL3D_BODY_PANEL_CAP
    trust = result.totals.trust
    assert info["profile"] == body.profile
    assert (info["corner_sum"] > 0.0) == (info["corner_deg"] > 0.0) == (body.profile == "linear")
    assert trust.factors["body_resolution"] == pytest.approx(
        _graded_body_penalty(info["volume_error"], body.profile, info["corner_sum"]), abs=1e-12)
    predicted = _predicted_body_error(info["volume_error"], body.profile, info["corner_sum"])
    warned = any(msg.startswith("Body mesh error") for msg in trust.warnings)
    assert warned == (predicted >= 0.02)
    # The reference area is the largest section area, so the pressure drag coefficient is the
    # force of the pressure force check (on q times the largest body section area).
    assert abs(result.totals.CDi_nearfield - result.totals.CDi) < _PANEL3D_BODY_FORCE_NOTE_LEVEL
    assert trust.factors["mesh_resolution"] == 0.0
    assert not _force_messages(trust.warnings)
    assert trust.score == pytest.approx(max(0.0, 1.0 - sum(trust.factors.values())), abs=1e-12)
    advice = " ".join(trust.recommendations)
    assert "Use the default body mesh counts" not in advice
    if warned:
        assert "panel_body_n_rings" in advice and "panel_body_n_circ" in advice
        assert "2000" in advice


def test_body_cap_refusal_message_gives_the_panel_count_it_would_need():
    """The body cap message names the setting and a panel count of a mesh under the cap."""
    body = SlenderBody(
        name="F20", x=[0.0, 4.0, 8.0], width=[0.0, 0.4, 0.0], height=[0.0, 0.4, 0.0],
        profile="spheroid",
    )
    with pytest.raises(InputError) as exc:
        vt.analyze(_body_aircraft(body), condition=_condition(), settings=SolverSettings(solver_type="panel3d"))
    message = str(exc.value)
    # Read the example panel_body_n_rings and panel_body_n_circ from the message.
    match = re.search(r"panel_body_n_rings=(\d+) and panel_body_n_circ=(\d+) gives (\d+) panels", message)
    assert match is not None, message
    rings, circ, panels = (int(value) for value in match.groups())
    assert panels <= PANEL3D_BODY_PANEL_CAP
    assert (rings, circ) != (32, 32)
    # The example setting solves the body.
    result = vt.analyze(
        _body_aircraft(body), condition=_condition(),
        settings=SolverSettings(solver_type="panel3d", panel_body_n_rings=rings, panel_body_n_circ=circ),
    )
    assert result.converged
    assert result.details["mesh_stats"]["body_meshes"][0]["n_panels"] == panels


def test_body_mesh_resolution_setting_is_in_the_geometry_cache_key():
    """The solver cache separates body meshes with different resolution settings."""
    ac = _aircraft([], [_body()], **_body_references())
    default_settings = SolverSettings(solver_type="panel3d", panel_cache=True)
    coarse_settings = SolverSettings(solver_type="panel3d", panel_cache=True,
                                     panel_body_n_rings=16, panel_body_n_circ=16)
    default = vt.analyze(ac, condition=_condition(), settings=default_settings)
    coarse = vt.analyze(ac, condition=_condition(), settings=coarse_settings)
    again = vt.analyze(ac, condition=_condition(), settings=default_settings)
    replaced = vt.analyze(
        ac, condition=_condition(),
        settings=dataclasses.replace(default_settings, panel_body_n_rings=16, panel_body_n_circ=16),
    )
    assert default.details["mesh_stats"]["body_meshes"][0]["n_panels"] == 1280
    assert coarse.details["mesh_stats"]["body_meshes"][0]["n_panels"] == 384
    assert coarse.details["mesh"].panels.shape[0] != default.details["mesh"].panels.shape[0]
    np.testing.assert_array_equal(default.details["mesh"].panels, again.details["mesh"].panels)
    assert default.totals.Cm == again.totals.Cm
    np.testing.assert_array_equal(coarse.details["mesh"].panels, replaced.details["mesh"].panels)
    assert coarse.totals.Cm == replaced.totals.Cm
    cloned = coarse_settings.clone()
    assert cloned.panel_body_n_rings == 16 and cloned.panel_body_n_circ == 16


@pytest.mark.parametrize(("field", "value"), [
    ("panel_body_n_rings", 0),
    ("panel_body_n_rings", -1),
    ("panel_body_n_rings", 1),
    ("panel_body_n_rings", 2),
    ("panel_body_n_rings", 3),
    ("panel_body_n_circ", 2),
    ("panel_body_n_circ", 8),
    ("panel_body_n_circ", 12),
    ("panel_body_n_circ", 14),
    ("panel_body_n_circ", 15),
])
def test_body_mesh_resolution_setting_rejects_invalid_counts(field, value):
    """Body mesh counts below 4 rings or 16 circumferential panels raise InputError with the setting name."""
    ac = _aircraft([], [_body()], **_body_references())
    settings = SolverSettings(solver_type="panel3d", **{field: value})
    with pytest.raises(InputError, match=field) as exc:
        vt.analyze(ac, condition=_condition(), settings=settings)
    minimum = 4 if field == "panel_body_n_rings" else 16
    assert f">= {minimum}" in str(exc.value)


def test_body_mesh_resolution_setting_accepts_the_smallest_counts():
    """The smallest accepted body mesh counts are 4 rings and 16 circumferential panels."""
    ac = _aircraft([], [_body()], **_body_references())
    result = vt.analyze(ac, condition=_condition(),
                        settings=SolverSettings(solver_type="panel3d", panel_body_n_rings=4, panel_body_n_circ=16))
    info = result.details["mesh_stats"]["body_meshes"][0]
    assert info["n_rings"] == 4 and info["n_circ"] == 16


def test_body_cap_refusal_hint_stays_above_the_smallest_counts():
    """The cap refusal hint never proposes counts below 4 rings or 16 circumferential panels."""
    ac = _aircraft([], [_body()], **_body_references())
    settings = SolverSettings(solver_type="panel3d", panel_body_n_rings=300, panel_body_n_circ=16)
    with pytest.raises(InputError) as exc:
        vt.analyze(ac, condition=_condition(), settings=settings)
    match = re.search(r"panel_body_n_rings=(\d+) and panel_body_n_circ=(\d+) gives (\d+) panels",
                      str(exc.value))
    assert match is not None, str(exc.value)
    rings, circ, panels = (int(value) for value in match.groups())
    assert rings >= 4 and circ >= 16
    assert panels <= PANEL3D_BODY_PANEL_CAP
    result = vt.analyze(ac, condition=_condition(),
                        settings=SolverSettings(solver_type="panel3d", panel_body_n_rings=rings,
                                                panel_body_n_circ=circ))
    assert result.details["mesh_stats"]["body_meshes"][0]["n_panels"] == panels


def test_body_mesh_resolution_setting_rejects_an_odd_count_for_the_half_mesh():
    """An odd circumferential count on the half body mesh raises InputError, not a bare ValueError."""
    ac = _aircraft([], [_body()], **_body_references())
    settings = SolverSettings(solver_type="panel3d", panel_body_n_circ=31)
    with pytest.raises(InputError, match="panel_body_n_circ"):
        vt.analyze(ac, condition=_condition(), settings=settings)
    # The same odd count is valid on the full mesh (sideslip uses the full mesh).
    full = vt.analyze(ac, condition=_condition(beta=math.radians(3.0)),
                      settings=SolverSettings(solver_type="panel3d", panel_body_n_circ=31))
    assert full.details["mesh"].half is False
    assert full.details["mesh_stats"]["body_meshes"][0]["n_circ"] == 31


# --------------------------------------------------------------------------
# Small wing-body gap note
# --------------------------------------------------------------------------

def _gap_aircraft(gap: float) -> Aircraft:
    """Return the rectangular NACA 0012 wing above the spheroid body at a nominal skin gap [m]."""
    wing = LiftingSurface(
        name="Wing",
        semi_span=2.0,
        sections=[WingSection(y_frac=0.0, chord=1.0, shape="0012"),
                  WingSection(y_frac=1.0, chord=1.0, shape="0012")],
        is_symmetric=True,
        position=np.array([2.5, 0.0, 0.5 + 0.06 + gap]),
    )
    return Aircraft(name="GapCase", surfaces=[wing], bodies=[_body()])


def test_body_alone_ground_effect_uses_the_largest_diameter_of_an_elliptic_body():
    """The ground size of a body uses the larger of its width and height."""
    body = SlenderBody(name="Elliptic", x=[0.0, 6.0], width=[1.5, 1.5], height=[0.6, 0.6])
    ac = _aircraft(
        [], [body], S_ref=math.pi / 4.0 * 1.5 * 0.6, b_ref=1.5, c_ref=6.0,
        ref_point=np.array([3.0, 0.0, 0.0]),
    )
    # 24 x 24: the two base disks of the default 32 x 32 mesh are above the 2000-panel cap.
    result = vt.analyze(ac, condition=_condition(alpha=0.0, h=0.5),
                        settings=_settings(panel_body_n_rings=24, panel_body_n_circ=24))
    assert result.details["h_min"] == pytest.approx(0.2, abs=1e-12)
    trust = result.totals.trust
    # h_min / D = 0.2 / 1.5 = 0.133; with the smaller height 0.6 the ratio
    # would be 0.333 and the rule would not act.
    assert trust.factors["ground_proximity"] == pytest.approx(0.20)
    assert any("Strong ground effect (h_min/D=0.133" in msg for msg in trust.warnings)
    # The body is an elliptic cylinder with two flat end disks: the blunt end
    # rule keeps the rating at LOW or below.
    assert result.details["mesh_stats"]["body_meshes"][0]["blunt_ends"] == ["nose", "tail"]
    assert trust.factors["body_blunt_end"] == pytest.approx(0.40)
    assert trust.score == pytest.approx(max(0.0, 1.0 - sum(trust.factors.values())), abs=1e-12)
    assert trust.rating in ("LOW", "UNRELIABLE")


def test_small_wing_body_gap_ratio_ignores_surface_surface_pairs():
    """With a wing, a tail and a body, a closer wing-tail pair does not set the wing-body gap."""
    body = _body()
    wing = LiftingSurface(
        name="Wing",
        semi_span=2.0,
        sections=[WingSection(y_frac=0.0, chord=1.0, shape="0012"),
                  WingSection(y_frac=1.0, chord=1.0, shape="0012")],
        is_symmetric=True,
        position=np.array([2.5, 0.0, 1.16]),
    )
    tail = LiftingSurface(
        name="Tail",
        semi_span=0.8,
        sections=[WingSection(y_frac=0.0, chord=0.5, shape="0012"),
                  WingSection(y_frac=1.0, chord=0.5, shape="0012")],
        is_symmetric=True,
        position=np.array([2.5, 0.0, 1.31]),
    )
    ac = Aircraft(name="WingTailBody", surfaces=[wing, tail], bodies=[body])
    result = vt.analyze(ac, condition=_condition(), settings=_settings(n_panels=8, n_chord=8))
    from ventorum.panel3d.mesh import check_contact

    stats = result.details["mesh_stats"]
    report = check_contact(result.details["mesh"])
    pairs = report["pair_min_gap_ratio"]
    # The wing-tail pair is much closer than either surface-body pair.
    assert min(pairs[(0, 1)], pairs[(1, 0)]) < 1.0
    surface_body = [ratio for (a, b), ratio in pairs.items() if (a < 2 <= b) or (b < 2 <= a)]
    assert surface_body
    assert min(surface_body) > 1.0
    assert stats["wing_body_gap_ratio"] == pytest.approx(min(surface_body), rel=1e-12)
    assert not any(msg.startswith("Small wing-body gap") for msg in result.details["notes"])


def test_body_gap_threshold_script_derives_the_threshold_from_the_measurement():
    """The gap script derives the threshold from a stated spread criterion."""
    from validation import panel3d_body_gap

    rows = []
    for ratio, change in ((0.2, -0.02), (0.942, -0.004), (1.5, -0.002)):
        rows.append({
            "gap": ratio,
            "results": {
                8: {"ratio": ratio, "CL": 1.0},
                16: {"ratio": 2.0 * ratio, "CL": 1.0 + change},
            },
        })
    derived = panel3d_body_gap.derive_threshold(rows, (8, 16))
    assert derived == pytest.approx(1.0, abs=1e-12)
    assert panel3d_body_gap.derive_threshold(
        [{"gap": 0.1, "results": {8: {"ratio": 0.2, "CL": 1.0}, 16: {"ratio": 0.4, "CL": 0.9}}}],
        (8, 16),
    ) is None


def test_body_gap_script_derives_the_body_cm_range_at_the_smallest_gaps():
    """The gap script states the body Cm change of the smallest measured gaps as a whole-percent range."""
    from validation import panel3d_body_gap

    rows = []
    for gap, change in ((0.02, -0.0986), (0.03, -0.0645), (0.06, -0.020), (0.5, 0.004)):
        rows.append({
            "gap": gap,
            "results": {
                8: {"ratio": 5.0 * gap, "CL": 1.0, "body_Cm": 0.08},
                16: {"ratio": 8.0 * gap, "CL": 1.0, "body_Cm": 0.08 * (1.0 + change)},
            },
        })
    assert panel3d_body_gap.SMALLEST_GAPS == 2
    assert panel3d_body_gap.derive_body_cm_range(rows, (8, 16)) == (6, 10)
    assert panel3d_body_gap.derive_body_cm_range(list(reversed(rows)), (8, 16)) == (6, 10)


@pytest.mark.slow
def test_body_gap_note_range_matches_the_measurement():
    """The body Cm range of the small-gap note matches the measurement of the gap script."""
    from validation import panel3d_body_gap

    from ventorum.core import trust as trust_module

    rows = panel3d_body_gap.measure(panel3d_body_gap.DEFAULT_LEVELS, panel3d_body_gap.DEFAULT_GAPS_M)
    derived = panel3d_body_gap.derive_body_cm_range(rows, panel3d_body_gap.DEFAULT_LEVELS)
    assert derived == tuple(trust_module._PANEL3D_BODY_GAP_CM_PERCENT)


def test_small_wing_body_gap_note_says_the_result_depends_on_the_mesh():
    """A clear wing-body gap below the threshold solves and gets a note without a penalty."""
    from ventorum.core import trust as trust_module
    from ventorum.panel3d.mesh import check_contact

    threshold = float(trust_module._PANEL3D_BODY_GAP_RATIO)
    settings = _settings(n_panels=8, n_chord=8, panel_cache=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        close = vt.analyze(_gap_aircraft(0.03), condition=_condition(), settings=settings)
    # The trust note is not a Python runtime warning.
    assert not any(str(w.message).startswith("Small wing-body gap") for w in caught)
    close_notes = [msg for msg in close.details["notes"] if msg.startswith("Small wing-body gap")]
    assert len(close_notes) == 1
    note = close_notes[0]
    assert "result depends on the mesh at this gap" in note
    assert "body mesh" in note
    # The note says that the body component loads change most, with the measured range.
    lo, hi = trust_module._PANEL3D_BODY_GAP_CM_PERCENT
    assert "body component loads change most" in note
    assert f"body Cm changed by {lo} to {hi} %" in note
    assert "validation/panel3d_body_gap.py" in note
    assert note in close.totals.trust.warnings
    ratio = float(close.details["mesh_stats"]["wing_body_gap_ratio"])
    assert ratio < threshold
    assert f"{ratio:.3g}" in note
    # check_contact reports the surface-body gap ratio per component pair.
    report = check_contact(close.details["mesh"])
    pair = report["pair_min_gap_ratio"]
    assert any(key == (0, 1) for key in pair)
    assert min(pair.values()) == pytest.approx(ratio, rel=1e-12)

    far = vt.analyze(_gap_aircraft(0.6), condition=_condition(), settings=settings)
    far_ratio = float(far.details["mesh_stats"]["wing_body_gap_ratio"])
    assert far_ratio > threshold
    assert not any(msg.startswith("Small wing-body gap") for msg in far.details["notes"])
    assert not any(msg.startswith("Small wing-body gap") for msg in far.totals.trust.warnings)
    # The note changes no score, rating or factor.
    assert close.totals.trust.score == far.totals.trust.score
    assert close.totals.trust.rating == far.totals.trust.rating
    assert close.totals.trust.factors == far.totals.trust.factors

    body_only = vt.analyze(_aircraft([], [_body()], **_body_references()),
                           condition=_condition(), settings=_settings())
    assert not any(msg.startswith("Small wing-body gap") for msg in body_only.details["notes"])
    assert "wing_body_gap_ratio" not in body_only.details["mesh_stats"]
