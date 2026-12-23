"""Tests of a wing on a body in the analysis with the 3D panel solver.

``vt.analyze`` builds the closed wing-body mesh for one mid wing that crosses
one body of revolution, up to a body radius of 0.2 of the semi-span. The mesh and
the solver are tested in test_panel3d_junction_mesh.py and
test_panel3d_junction.py.
"""

from __future__ import annotations

import dataclasses
import re

import numpy as np
import pytest
from test_panel3d_junction_mesh import _RADIUS, _body, _coords, _highly_swept_wing, _swept_wing, _wing

import ventorum as vt
from ventorum.core.datatypes import Aircraft, ControlSurface, FlightCondition, SolverSettings
from ventorum.core.errors import InputError, ValidityError
from ventorum.panel3d.junction import check_junction, mesh_wing_body
from ventorum.panel3d.solver import PanelSolver
from ventorum.viscous.alpha_correction import solve_viscous


def _aircraft(surfaces=None, bodies=None, **changes) -> Aircraft:
    """Return one straight wing on a spheroid with a body radius of 1/6 of the semi-span."""
    return Aircraft(name="A", surfaces=[_wing()] if surfaces is None else surfaces,
                    bodies=[_body()] if bodies is None else bodies, **changes)


def _settings(**changes) -> SolverSettings:
    """Return the settings of a coarse mesh: 6 strips per half wing, 8 chordwise panels, a 16 x 16 body."""
    values = dict(solver_type="panel3d", n_panels=6, n_chord=8, panel_body_n_rings=16, panel_body_n_circ=16,
                  panel_backend="numba")
    values.update(changes)
    return SolverSettings(**values)


def _condition(alpha_deg: float = 4.0, **changes) -> FlightCondition:
    """Return a flight condition at 30 m/s."""
    return FlightCondition(V_inf=30.0, alpha=np.radians(alpha_deg), rho=1.225, **changes)


def _analyze(aircraft=None, condition=None, **changes):
    """Return the result of one analysis."""
    return vt.analyze(_aircraft() if aircraft is None else aircraft,
                      condition=_condition() if condition is None else condition, settings=_settings(**changes))


# --------------------------------------------------------------------------
# The mesh, the loads and the strips of the analysis
# --------------------------------------------------------------------------

@pytest.mark.parametrize("surface", [_wing(0.2), _swept_wing()], ids=["straight", "swept"])
def test_analysis_gives_the_loads_of_the_direct_panel_solve(surface):
    """The analysis solves the mesh of mesh_wing_body with the reference values of the aircraft."""
    aircraft = _aircraft([surface])
    result = _analyze(aircraft)
    mesh = mesh_wing_body(surface, _coords(surface), _body(), n_chord=8, n_span=6, n_rings=16, n_circ=16, half=True)
    np.testing.assert_array_equal(result.details["mesh"].nodes, mesh.nodes)
    np.testing.assert_array_equal(result.details["mesh"].cut_edges, mesh.cut_edges)
    solved = aircraft.clone()
    solved.compute_reference_values()
    direct = PanelSolver(mesh, S_ref=solved.S_ref, b_ref=solved.b_ref, c_ref=solved.c_ref, backend="numba",
                         ref_point=solved.moment_reference()).solve(_condition())
    totals = result.totals
    for value, reference in ((totals.CL, direct.CL), (totals.Cm, direct.Cm), (totals.CDi, direct.CDi_trefftz),
                             (totals.CDi_nearfield, direct.CD_pressure)):
        assert value == pytest.approx(reference, rel=1e-11)
    assert totals.CL > 0.2 and result.symmetry_used and result.converged


def test_full_mesh_gives_the_half_mesh_loads_and_strips():
    """The analysis without the symmetry plane solves the full mesh and gives the same loads and strip loads."""
    half, full = _analyze(), _analyze(use_symmetry=False)
    assert full.details["mesh"].half is False and half.details["mesh"].half is True
    assert len(full.details["mesh"].panels) == 2 * len(half.details["mesh"].panels)
    for name in ("CL", "Cm", "CDi", "CDi_nearfield"):
        assert getattr(full.totals, name) == pytest.approx(getattr(half.totals, name), rel=1e-9)
    for name in ("y", "chord", "Cl", "Cd_i", "Cm_section", "local_lift", "alpha_eff"):
        np.testing.assert_allclose(getattr(full.spanwise[0], name), getattr(half.spanwise[0], name), atol=1e-9)
    for a, b in zip(full.details["component_loads"], half.details["component_loads"]):
        np.testing.assert_allclose(a.force, b.force, atol=1e-7)
    full, half = (r.details["mesh_stats"] for r in (full, half))
    for name in ("CZ_surface", "CZ_wake", "CD_wake", "root_strip_ratio", "radius_ratio", "fineness", "sweep_deg"):
        np.testing.assert_allclose(full["junction"][name], half["junction"][name], rtol=1e-8)
    for name in ("n_panels", "n_panels_alone", "n_rings", "n_circ"):
        assert full["body_meshes"][0][name] == half["body_meshes"][0][name]
    assert full["body_meshes"][0]["volume_error"] == pytest.approx(half["body_meshes"][0]["volume_error"], abs=1e-12)


def test_component_loads_and_strip_loads_add_up():
    """The wing and the body have their own loads, and the strips of the exposed wing carry the wing lift."""
    result = _analyze()
    wing, body = result.details["component_loads"]
    assert (wing.name, wing.kind, body.name, body.kind) == ("Wing", "surface", "Fuselage", "body")
    assert wing.CL + body.CL == pytest.approx(result.totals.CL, rel=1e-12)
    assert wing.Cm + body.Cm == pytest.approx(result.totals.Cm, rel=1e-11)
    # The body carries a part of the lift that the wing alone would have inside it.
    assert 0.1 < body.CL / wing.CL < 0.5
    spanwise = result.spanwise[0]
    side = 0.49 * 2.0 * _RADIUS
    assert spanwise.y.size == 12 and np.min(np.abs(spanwise.y)) > side
    edges = np.concatenate([[_RADIUS], np.asarray(result.details["mesh"].nodes)[
        np.unique(result.details["mesh"].wake_edges[:, 2:]), 1]])
    assert np.max(np.abs(spanwise.y)) < np.max(edges)
    # local_lift [N/m] times the strip width [m] over q S.
    width = np.diff(np.unique(np.round(edges[1:], 12)))
    lift = float(np.sum(spanwise.local_lift[6:] * width)) * 2.0 / (0.5 * 1.225 * 30.0**2 * 6.0)
    assert lift == pytest.approx(wing.CL, rel=5e-3)


def test_wing_body_mesh_statistics_describe_the_junction_and_the_closed_body():
    """The statistics hold the shape of the junction, the panels of the body and the volume of the closed body."""
    result = _analyze(_aircraft([_highly_swept_wing(1.0 / 6.0)]), n_panels=40)
    stats = result.details["mesh_stats"]
    junction = stats["junction"]
    assert (junction["surface"], junction["body"]) == ("Wing", "Fuselage")
    assert junction["radius_ratio"] == pytest.approx(1.0 / 6.0, rel=1e-12)
    assert junction["fineness"] == pytest.approx(8.0, rel=1e-12)
    np.testing.assert_allclose(junction["sweep_deg"], (45.0, 45.0), atol=1e-9)
    strips = np.sort(np.asarray(result.details["mesh"].nodes)[
        np.unique(result.details["mesh"].wake_edges[:, 2:]), 1])
    assert junction["root_strip_ratio"] == pytest.approx((strips[1] - strips[0]) / (np.pi / 16.0), rel=0.05)
    info = stats["body_meshes"][0]
    assert info["blunt_ends"] == [] and info["n_circ"] == 16 and info["n_rings"] == 16
    assert info["n_panels_solved"] == int(np.sum(result.details["mesh"].component == 1))
    # Without the cover of the root section the volume of the body would be wrong by several per cent.
    alone = vt.analyze(_aircraft([], S_ref=1.0, b_ref=1.0, c_ref=8.0), condition=_condition(), settings=_settings())
    reference = alone.details["mesh_stats"]["body_meshes"][0]["volume_error"]
    assert -0.035 < info["volume_error"] < 0.0
    assert info["volume_error"] == pytest.approx(reference, abs=0.004)
    assert stats["watertight"] and stats["valid_panels"]


def test_sweep_of_the_statistics_is_that_of_the_exposed_wing():
    """A wing with two sweeps outside the body gives both of them, and not the sweep of its part inside the body."""
    from ventorum.core.datatypes import WingSection
    from ventorum.panel3d.junction import _junction_data

    span, root = 3.0, 1.0 / 6.0
    x_le = np.cumsum([0.0, root * np.tan(np.radians(60.0)), (0.5 - root) * np.tan(np.radians(-10.0)),
                      0.5 * np.tan(np.radians(25.0))]) * span
    wing = _wing(sections=[WingSection(y_frac=y, chord=1.0, x_le=x, shape="0012")
                           for y, x in zip((0.0, root, 0.5, 1.0), x_le)])
    data = _junction_data(wing, _body(), {"eta_e": np.array([root, 1.0]), "root_strip_ratio": 0.7})
    np.testing.assert_allclose(data["sweep_deg"], (-10.0, 25.0), atol=1e-9)
    assert data["root_strip_ratio"] == 0.7 and data["radius_ratio"] == pytest.approx(1.0 / 6.0)


# --------------------------------------------------------------------------
# The envelope and the refusals
# --------------------------------------------------------------------------

_REFUSED_AIRCRAFT = {
    "large body": (lambda: _aircraft([_wing(0.21)]), "at most 0.2 of the semi-span.*it is 0.21"),
    "tail": (lambda: _aircraft([_wing(), _wing(name="Tail", semi_span=1.0, position=np.array([7.0, 0.0, 2.0]))]),
             "exactly one lifting surface"),
    "second body": (lambda: _aircraft(None, [_body(), _body(name="Pod", position=np.array([0.0, 0.0, 5.0]))]),
                    "exactly one body"),
    "deflected control": (lambda: _aircraft([_wing(controls=[
        ControlSurface(name="flap", eta_start=0.5, eta_end=0.9, deflection=0.1)])]), "no deflected control"),
    "high wing": (lambda: _aircraft([_wing(position=np.array([3.5, 0.0, 0.2]))]), "mid wing"),
    "blunt body": (lambda: _aircraft(None, [_body(profile="linear", width=[0.0, 1.0, 0.4], height=[0.0, 1.0, 0.4])]),
                   "pointed ends"),
}


@pytest.mark.parametrize("case", list(_REFUSED_AIRCRAFT))
def test_a_configuration_outside_the_envelope_is_refused_with_advice(case):
    """The message gives the names, the reason, the envelope and what to do instead."""
    build, reason = _REFUSED_AIRCRAFT[case]
    with pytest.raises(InputError, match=reason) as exc:
        _analyze(build())
    text = str(exc.value)
    assert "Fuselage" in text and "Wing" in text and "solver_type='vlm'" in text and "The envelope is" in text
    assert isinstance(exc.value, ValidityError)


def test_ratio_limit_uses_the_largest_radius_and_the_span_of_the_tip():
    """A ratio of exactly 0.2 is accepted. The radius is the largest one, also when the wing is not there."""
    assert check_junction(_aircraft([_wing(0.2)])) == (0, 0)
    ahead = _wing(0.21, position=np.array([1.0, 0.0, 0.0]))
    with pytest.raises(InputError, match="largest body radius"):
        check_junction(_aircraft([ahead]))
    # The mesher has no ratio limit: the validation script measures a ratio of 0.3.
    assert mesh_wing_body(_wing(0.3), _coords(_wing(0.3)), _body(), n_chord=4, n_span=3, n_rings=8, n_circ=16).cut_edges is not None


_REFUSED_FLOW = {
    "sideslip": (dict(beta=0.05), "Sideslip"),
    "roll rate": (dict(p=0.1), "A body rate"),
    "pitch rate": (dict(q=0.1), "A body rate"),
    "yaw rate": (dict(r=0.1), "A body rate"),
    "bank": (dict(h=2.0, phi=0.1), "Bank in ground effect"),
}


@pytest.mark.parametrize("case", list(_REFUSED_FLOW))
def test_a_flow_that_is_not_checked_is_refused_before_the_mesh_and_by_the_solver(case, monkeypatch):
    """The analysis refuses the condition before it builds a mesh, and PanelSolver refuses it with the same text."""
    from ventorum.solvers import panel3d as factory

    changes, name = _REFUSED_FLOW[case]
    surface = _wing()
    solver = PanelSolver(mesh_wing_body(surface, _coords(surface), _body(), n_chord=4, n_span=3, n_rings=8, n_circ=16,
                                        half=True), S_ref=6.0, b_ref=6.0, c_ref=1.0, backend="numba")
    with pytest.raises(ValidityError, match=f"^{name} is not checked for a wing-body junction") as direct:
        solver.solve_conditions([_condition(), _condition(**changes)])

    def no_mesh(*args, **kwargs):
        raise AssertionError("The refusal must come before the mesh.")

    monkeypatch.setattr(factory, "_build_geometry", no_mesh)
    with pytest.raises(ValidityError) as early:
        _analyze(condition=_condition(**changes))
    assert str(early.value) == str(direct.value) and "solver_type='vlm'" in str(early.value)


_OTHER_ANALYSES = {
    "gradients": lambda ac, s: vt.gradients(ac, _condition(), s, outputs=("CL",), wrt=("alpha",)),
    "gradient check": lambda ac, s: vt.check_gradients(ac, _condition(), s, outputs=("CL",), wrt=("alpha",)),
    "time response": lambda ac, s: vt.time_response(ac, _condition(), s, n_steps=3),
    "free flight": lambda ac, s: vt.free_flight(ac, _condition(), s, mass=100.0, inertia=np.diag([9.0, 9.0, 9.0]),
                                                cg=np.array([4.0, 0.0, 0.0]), n_steps=3),
    "dynamic derivatives": lambda ac, s: vt.dynamic_derivatives(ac, _condition(), s),
    "V1 coupling": lambda ac, s: solve_viscous(ac, _condition(), s, None, model="panel3d"),
    "V2 coupling": lambda ac, s: solve_viscous(ac, _condition(), s, None, model="panel3d", coupling="v2_strip_ibl"),
}


@pytest.mark.parametrize("name", list(_OTHER_ANALYSES))
def test_other_analyses_refuse_a_wing_on_a_body_with_advice(name):
    """The gradients, the unsteady marches and the viscous couplings refuse the aircraft and say what to use."""
    with pytest.raises(ValueError, match="slender bodies.*(Use .*, or remove the bodies|solver_type 'vlm')"):
        _OTHER_ANALYSES[name](_aircraft(), _settings())


def test_viscous_couplings_refuse_a_junction_before_the_mesh(monkeypatch):
    """A direct call of a coupling of the 3D panel solver refuses the junction before it builds a mesh."""
    from ventorum.solvers import panel3d as factory
    from ventorum.viscous.alpha_correction import _solve_panel_viscous
    from ventorum.viscous.strip_ibl import solve_strip_ibl

    monkeypatch.setattr(factory, "_build_geometry", None)
    for call in (lambda: solve_strip_ibl(_aircraft(), _condition(), _settings(), 9.0, (1.0, 1.0), 20, 1e-4, 0.5),
                 lambda: _solve_panel_viscous(_aircraft(), _condition(), _settings(), None, 20, 1e-4, 0.5)):
        with pytest.raises(ValidityError, match="The viscous coupling is not checked for a wing-body junction"):
            call()


# --------------------------------------------------------------------------
# Panel caps
# --------------------------------------------------------------------------

def test_body_cap_counts_the_body_alone():
    """The body of the default counts has more than 2000 panels beside the wing, and is solved."""
    result = _analyze(n_panels=4, n_chord=40, panel_body_n_rings=None, panel_body_n_circ=None)
    info = result.details["mesh_stats"]["body_meshes"][0]
    assert info["n_panels"] > 2000 and info["n_panels_alone"] == 1280


def test_body_cap_hint_gives_counts_that_the_junction_can_use():
    """A body alone above the cap is refused, and the counts of the message are accepted.

    For a body alone the message would give 42 panels around the body here,
    which a junction refuses.
    """
    with pytest.raises(InputError, match="above the body cap of 2000 panels") as exc:
        _analyze(n_panels=4, n_chord=6, panel_body_n_rings=44, panel_body_n_circ=52)
    rings, circ = (int(v) for v in re.search(r"n_rings=(\d+) and panel_body_n_circ=(\d+) gives", str(exc.value)).groups())
    assert circ % 4 == 0
    assert _analyze(n_panels=4, n_chord=6, panel_body_n_rings=rings, panel_body_n_circ=circ).totals.CL > 0.0


def test_total_cap_counts_every_solved_panel_and_its_hint_helps(monkeypatch):
    """The message of the total cap gives counts below the cap, or the half mesh when that is enough."""
    from ventorum.solvers import panel3d as factory

    with pytest.raises(InputError, match="above the hard cap of 10000 panels.*use_symmetry=True: the half mesh"):
        _analyze(use_symmetry=False, n_panels=80, n_chord=40, panel_body_n_rings=None, panel_body_n_circ=None)
    with pytest.raises(InputError, match="above the hard cap of 10000 panels") as exc:
        _analyze(n_panels=130, n_chord=44, panel_body_n_rings=None, panel_body_n_circ=None)
    n_panels, n_chord = (int(v) for v in re.search(r"n_panels=(\d+) and n_chord=(\d+)", str(exc.value)).groups())
    # The advised counts pass the cap. Build the geometry only: the solve of such a mesh is slow.
    geometry = factory._build_geometry(
        _aircraft(), _settings(n_panels=n_panels), [_coords(_wing())], n_chord, "cosine", True, True, junction=(0, 0),
    )
    assert 8000 < geometry.n_panels <= 10000
    about = int(re.search(r"about (\d+) solved panels", str(exc.value)).group(1))
    assert geometry.n_panels == pytest.approx(about, rel=0.02)


def test_a_count_around_the_body_that_is_not_a_multiple_of_four_is_refused():
    """The settings count around the body needs a node line at the side, the top and the bottom."""
    with pytest.raises(InputError, match="multiple of 4.*panel_body_n_circ"):
        _analyze(panel_body_n_circ=18)


# --------------------------------------------------------------------------
# Wings and bodies that do not touch
# --------------------------------------------------------------------------

def test_a_clear_body_keeps_its_own_mesh_and_its_notes():
    """A body clear of the wing is still a separate closed surface, with the notes of a separate body."""
    from ventorum.core.trust import PANEL3D_BODY_CARRYOVER_NOTE

    result = _analyze(_aircraft([_wing(position=np.array([3.5, 0.0, 2.0]))]))
    assert result.details["mesh"].cut_edges is None and "junction" not in result.details["mesh_stats"]
    assert PANEL3D_BODY_CARRYOVER_NOTE in result.totals.trust.warnings
    crossed = _analyze()
    assert PANEL3D_BODY_CARRYOVER_NOTE not in crossed.totals.trust.warnings


def test_cached_geometry_follows_an_edit_of_the_body():
    """A second solve uses the cached solver, and a thinner body builds a new mesh."""
    from ventorum.panel3d import clear_cache

    clear_cache()
    aircraft = _aircraft()
    first, second = _analyze(aircraft), _analyze(aircraft, _condition(2.0))
    assert not first.details["dispatch"]["cached_solver"] and second.details["dispatch"]["cached_solver"]
    thin = _aircraft(None, [dataclasses.replace(_body(), width=np.array([0.0, 0.8, 0.0]), height=np.array([0.0, 0.8, 0.0]))])
    third = _analyze(thin)
    assert not third.details["dispatch"]["cached_solver"]
    assert third.details["mesh_stats"]["junction"]["radius_ratio"] == pytest.approx(0.4 / 3.0)


# --------------------------------------------------------------------------
# Trust notes and the drag rule
# --------------------------------------------------------------------------

def test_notes_of_a_junction_replace_the_notes_of_a_separate_body(recwarn):
    """The result says how the wake and the carry-over are modelled. The notes give no Python warning."""
    from ventorum.core import trust

    warnings = _analyze().totals.trust.warnings
    assert trust._PANEL3D_JUNCTION_WAKE_NOTE in warnings and trust._PANEL3D_JUNCTION_LIFT_NOTE in warnings
    assert trust.PANEL3D_BODY_NO_WAKE_NOTE not in warnings and trust.PANEL3D_BODY_CARRYOVER_NOTE not in warnings
    assert trust._PANEL3D_BODY_POTENTIAL_FLOW_NOTE in warnings
    assert not any("outside the range" in w or "root strip of the wing is only" in w for w in warnings)
    assert not [w for w in recwarn if "body" in str(w.message)]


@pytest.mark.parametrize(("changes", "alpha_deg", "text"), [
    ({}, 8.0, None),
    ({}, -8.0, None),
    ({"fineness": 4.0, "sweep_deg": (-20.0, 45.0)}, 0.0, None),
    ({"fineness": 14.0}, 0.0, None),
    ({}, 8.1, "angle of attack 8.1 deg (checked up to 8 deg)"),
    ({}, -9.0, "angle of attack -9 deg (checked up to 8 deg)"),
    ({"fineness": 3.9}, 0.0, "body fineness 3.9 (checked from 4 to 14)"),
    ({"fineness": 14.2}, 0.0, "body fineness 14.2 (checked from 4 to 14)"),
    ({"sweep_deg": (-21.0, 5.0)}, 0.0, "leading-edge sweep -21 deg (checked from -20 to 45 deg)"),
    ({"sweep_deg": (10.0, 46.0)}, 0.0, "leading-edge sweep 46 deg (checked from -20 to 45 deg)"),
])
def test_range_note_names_each_quantity_outside_the_range_of_the_checks(changes, alpha_deg, text):
    """At the ends of the range there is no note, and each value outside it is named with the range."""
    from ventorum.core.trust import _panel3d_junction_notes

    junction = {"fineness": 8.0, "sweep_deg": (0.0, 0.0), "root_strip_ratio": 1.0} | changes
    notes = [n for n in _panel3d_junction_notes(junction, np.radians(alpha_deg)) if "outside the range" in n]
    if text is None:
        assert notes == []
    else:
        assert len(notes) == 1 and text in notes[0]
    assert _panel3d_junction_notes(None, 1.0) == []


def test_analysis_outside_the_range_of_the_checks_gets_the_note():
    """The angle of attack belongs to each result of a sweep, and the shape to all of them. The score has no penalty."""
    inside, outside = vt.alpha_sweep(_aircraft(), _condition(), _settings(), np.radians([8.0, 8.5]))
    assert not any("outside the range" in w for w in inside.totals.trust.warnings)
    note, = [w for w in outside.totals.trust.warnings if "outside the range" in w]
    assert "angle of attack 8.5 deg" in note and "fineness" not in note and "sweep" not in note
    assert outside.totals.trust.score == pytest.approx(inside.totals.trust.score, abs=0.01)


def test_narrow_root_strip_of_a_given_spacing_gets_a_note():
    """The automatic spacing keeps the root strip wide enough. A cosine spacing of the caller does not."""
    surface = _highly_swept_wing(1.0 / 6.0)
    counts = dict(n_panels=30, n_chord=6)
    assert not any("root strip" in w for w in _analyze(_aircraft([surface]), **counts).totals.trust.warnings
                   if "is only" in w)
    given = _analyze(_aircraft([surface]), spacing="cosine", **counts)
    note, = [w for w in given.totals.trust.warnings if "root strip of the wing is only" in w]
    ratio = given.details["mesh_stats"]["junction"]["root_strip_ratio"]
    assert ratio < 0.25 and f"{ratio:.2g} times" in note and "panel_body_n_circ" in note


def test_load_on_the_wake_brings_the_surface_drag_to_the_trefftz_drag():
    """The part of the Trefftz drag on the wake follows from the momentum theorem and closes most of the difference.

    The ratio with this part is the balance of the validation script, which
    takes the far-field force from its own strip sum.
    """
    from validation import panel3d_wing_body as script

    surface = script.STRAIGHT.wing(2.5)
    body = script.STRAIGHT.body()
    aircraft = Aircraft(name="A", surfaces=[surface], bodies=[body], S_ref=script.S_REF, b_ref=5.0, c_ref=1.0)
    result = _analyze(aircraft, _condition(8.0), n_panels=16, n_chord=24, panel_body_n_rings=32, panel_body_n_circ=32)
    totals, load = result.totals, result.details["mesh_stats"]["junction"]
    plain = totals.CDi_nearfield / totals.CDi
    with_wake = (totals.CDi_nearfield + load["CD_wake"]) / totals.CDi
    assert plain < 0.92 and abs(with_wake - 1.0) < 0.35 * abs(plain - 1.0)
    assert load["CZ_wake"] > 0.02 * load["CZ_surface"] > 0.0
    mesh = result.details["mesh"]
    solver = PanelSolver(mesh, S_ref=script.S_REF, b_ref=5.0, c_ref=1.0, backend="numba", wake_length=script.WAKE_LENGTH)
    direct = solver.solve(_condition(8.0))
    assert totals.CDi_nearfield / (totals.CDi - load["CD_wake"]) == pytest.approx(
        script.balance_ratio(solver, direct), rel=1e-9)
    # Without lift there is no load on the wake.
    zero = _analyze(aircraft, _condition(0.0)).details["mesh_stats"]["junction"]
    assert abs(zero["CD_wake"]) < 1e-12 and abs(zero["CZ_wake"]) < 1e-9


def test_wake_load_takes_the_width_of_a_strip_with_its_sign():
    """A tip that is folded towards the body carries its strength over a negative width."""
    from types import SimpleNamespace

    from ventorum.panel3d.junction import _junction_wake_load

    wake = SimpleNamespace(p_left=np.array([[1.0, 0.0, 0.0], [1.0, 2.0, 0.0]]),
                           p_right=np.array([[1.0, 2.0, 0.0], [1.0, 1.5, 0.4]]))
    # Two strips of 3 m^2/s: 2 m wide, and 0.5 m wide towards the body.
    result = SimpleNamespace(condition=_condition(6.0), mu_w=np.array([-3.0, -3.0]), CL=0.2, CD_pressure=0.01,
                             CDi_trefftz=0.02)
    load = _junction_wake_load(wake, result, 4.0, half=True)
    alpha = np.radians(6.0)
    normal = 2.0 * np.cos(alpha) * 2.0 * 3.0 * (2.0 - 0.5) / (30.0 * 4.0)
    surface = 0.2 * np.cos(alpha) + 0.01 * np.sin(alpha)
    assert load["CZ_surface"] == pytest.approx(surface, rel=1e-12)
    assert load["CZ_wake"] == pytest.approx(normal - surface, rel=1e-12)
    assert load["CD_wake"] == pytest.approx((normal - surface) * np.sin(alpha) + 0.02 * (1.0 - np.cos(alpha)), rel=1e-12)
    full = _junction_wake_load(wake, result, 4.0, half=False)
    assert full["CZ_wake"] + surface == pytest.approx(0.5 * normal, rel=1e-12)


def test_drag_rule_of_the_trust_score_counts_the_load_on_the_wake():
    """A fine mesh whose surface drag is 18 % below the Trefftz drag keeps its score when the wake has the rest."""
    from ventorum.core.trust import panel3d_mesh_checks

    stats = {"junction": {"CD_wake": 0.0010}}
    penalties, warnings, _ = panel3d_mesh_checks(stats, 0.0060, 0.0049)
    assert penalties["mesh_resolution"] == 0.0 and not any("differ by" in w for w in warnings)
    # The same drags without a junction, and a junction whose wake has a small part only.
    for other, text in ((None, "Near-field pressure drag (0.0049) and"),
                        ({"junction": {"CD_wake": 0.0001}}, "Near-field pressure drag (0.0050, with +0.0001 for the load on")):
        penalties, warnings, _ = panel3d_mesh_checks(other, 0.0060, 0.0049)
        assert penalties["mesh_resolution"] > 0.0 and any(text in w for w in warnings)


def test_results_of_a_sweep_have_their_own_wake_load():
    """The load on the wake belongs to each condition: the results of one call do not share it."""
    results = vt.alpha_sweep(_aircraft(), _condition(), _settings(), np.radians([2.0, 6.0]))
    low, high = (r.details["mesh_stats"]["junction"]["CZ_wake"] for r in results)
    assert high == pytest.approx(3.0 * low, rel=0.02)
    single = _analyze(condition=_condition(6.0)).details["mesh_stats"]["junction"]["CZ_wake"]
    assert high == pytest.approx(single, rel=1e-10)


# --------------------------------------------------------------------------
# Sweeps, batches, options and the GPU
# --------------------------------------------------------------------------

def _numbers(result) -> np.ndarray:
    """Return the loads of a result and of its components, and the strip loads, in one array."""
    totals = result.totals
    parts = [[c.CL, c.Cm, c.CD_pressure] for c in result.details["component_loads"]]
    return np.concatenate([[totals.CL, totals.Cm, totals.CDi, totals.CDi_nearfield], np.ravel(parts),
                           result.spanwise[0].Cl, result.spanwise[0].Cd_i])


@pytest.mark.parametrize("cache", [True, False])
def test_sweep_and_condition_list_give_the_single_solves(cache):
    """A sweep, a list of conditions and an instance give each load of the single solve, also at zero lift."""
    from ventorum.solvers.panel3d import PanelMethodSolver

    alphas = np.radians([-4.0, 0.0, 3.0, 8.0])
    settings = _settings(panel_cache=cache)
    single = [vt.analyze(_aircraft(), condition=_condition(np.degrees(a)), settings=settings) for a in alphas]
    listed = PanelMethodSolver().solve(_aircraft(), [_condition(np.degrees(a)) for a in alphas], settings)
    for results in (vt.alpha_sweep(_aircraft(), _condition(), settings, alphas), listed):
        for a, b in zip(results, single):
            np.testing.assert_allclose(_numbers(a), _numbers(b), rtol=1e-10, atol=1e-13)
            assert a.totals.trust.warnings == b.totals.trust.warnings


def test_parallel_instances_and_a_parallel_sweep_give_the_single_solves():
    """A wing on a body beside a wing alone and a second ratio in one parallel run gives the single solves in order."""
    cases = [_aircraft(), Aircraft(name="W", surfaces=[_wing()]), _aircraft([_wing(0.2)])]
    instances = [vt.Ventorum(name=str(i), geometry=ac, condition=_condition(), settings=_settings())
                 for i, ac in enumerate(cases)]
    done = vt.run_parallel_instances(instances, max_concurrent_instances=2, instance_backend="thread",
                                     show_progress=False, raise_on_error=True)
    for ac, instance in zip(cases, done):
        reference = vt.analyze(ac, condition=_condition(), settings=_settings())
        assert instance.result.totals.CL == pytest.approx(reference.totals.CL, rel=1e-10)
        assert instance.result.totals.CDi == pytest.approx(reference.totals.CDi, rel=1e-10)
    alphas = np.radians([1.0, 5.0])
    for a, b in zip(vt.alpha_sweep(_aircraft(), _condition(), _settings(), alphas, n_jobs=2),
                    vt.alpha_sweep(_aircraft(), _condition(), _settings(), alphas)):
        np.testing.assert_allclose(_numbers(a), _numbers(b), rtol=1e-10, atol=1e-13)


def test_pressure_kutta_condition_works_in_the_analysis():
    """The pressure Kutta option closes on a wing with a body, with the wake load of its corrected strengths."""
    morino, pressure = _analyze(), _analyze(panel_kutta="pressure")
    assert pressure.converged and 1.0 < pressure.totals.CL / morino.totals.CL < 1.03
    load = pressure.details["mesh_stats"]["junction"]
    assert load["CZ_wake"] == pytest.approx(morino.details["mesh_stats"]["junction"]["CZ_wake"], rel=0.15)


def test_mesh_error_estimate_refines_the_wing_on_the_body():
    """The estimate solves finer wing meshes on the same body counts, and says so."""
    from ventorum.core.trust import PANEL3D_BODY_MESH_NOTE

    result = _analyze(n_panels=4, n_chord=6, panel_estimate_mesh_error=True)
    assert PANEL3D_BODY_MESH_NOTE in result.totals.trust.warnings
    assert set(result.details["mesh_convergence"]) and result.totals.CL > 0.0


@pytest.mark.gpu
@pytest.mark.parametrize(("precision", "tol"), [("float64", 1e-10), ("float32", 2e-6)])
@pytest.mark.parametrize("half", [True, False], ids=["half", "full"])
def test_gpu_analysis_of_a_wing_on_a_body_matches_the_cpu(half, precision, tol):
    """The GPU gives the totals, the component loads and the strip loads of the CPU in both precisions."""
    torch = pytest.importorskip("torch")
    from ventorum import gpu

    if not gpu.has_kernels("panel3d"):
        pytest.skip(gpu.kernels_reason("panel3d"))
    if not torch.cuda.is_available():
        pytest.skip("A CUDA GPU is not available.")
    if torch.cuda.mem_get_info()[0] < 512 * 2**20:
        pytest.skip("Less than 512 MiB are free on the shared GPU.")
    alphas = np.radians([0.0, 4.0, 8.0])
    surface = _highly_swept_wing(1.0 / 6.0)
    settings = _settings(use_symmetry=half, n_panels=12)
    device, kept = gpu.get_device(), gpu.get_precision()
    try:
        gpu.set_precision(precision)
        on_gpu = vt.alpha_sweep(_aircraft([surface]), _condition(), dataclasses.replace(settings, panel_backend="gpu"),
                                alphas)
    finally:
        gpu.set_device(device)
        gpu.set_precision(kept)
    for a, b in zip(on_gpu, vt.alpha_sweep(_aircraft([surface]), _condition(), settings, alphas)):
        assert a.details["dispatch"]["backend"] == "gpu" and a.details["precision"] == precision
        np.testing.assert_allclose(_numbers(a), _numbers(b), rtol=0.0, atol=50.0 * tol)
        assert a.totals.CL == pytest.approx(b.totals.CL, abs=tol)
        assert a.totals.CDi == pytest.approx(b.totals.CDi, abs=tol)


# --------------------------------------------------------------------------
# Level ground below the aircraft
# --------------------------------------------------------------------------

def _above(axis_height: float, alpha_deg: float = 4.0, **changes) -> FlightCondition:
    """Return a condition above level ground. The reference point of these tests is on the body axis at x = 4 m."""
    return _condition(alpha_deg, h=axis_height, **changes)


def _centred(surfaces=None, **changes) -> Aircraft:
    """Return the test aircraft with the moment reference point at the middle of the body."""
    return _aircraft(surfaces, ref_point=np.array([4.0, 0.0, 0.0]), **changes)


@pytest.mark.parametrize("surface", [_wing(0.2), _swept_wing()], ids=["straight", "swept"])
def test_analysis_above_the_ground_gives_the_loads_of_the_direct_panel_solve(surface):
    """The height of the condition and an explicit plane give the loads of PanelSolver on the same mesh."""
    from ventorum.aero.system import GroundPlane, ground_normal
    from ventorum.solvers.panel3d import PanelMethodSolver

    aircraft = _centred([surface])
    result = _analyze(aircraft, _above(1.0))
    solved = aircraft.clone()
    solved.compute_reference_values()
    direct = PanelSolver(result.details["mesh"], S_ref=solved.S_ref, b_ref=solved.b_ref, c_ref=solved.c_ref,
                         backend="numba", ref_point=np.array([4.0, 0.0, 0.0])).solve(_above(1.0))
    totals = result.totals
    for value, reference in ((totals.CL, direct.CL), (totals.Cm, direct.Cm), (totals.CDi, direct.CDi_trefftz),
                             (totals.CDi_nearfield, direct.CD_pressure)):
        assert value == pytest.approx(reference, rel=1e-9, abs=1e-9)
    assert totals.CL > 1.03 * _analyze(aircraft).totals.CL and result.symmetry_used and result.converged
    normal = ground_normal(np.radians(4.0))
    plane = GroundPlane(normal=normal, offset=float(normal @ [4.0, 0.0, 0.0]) - 1.0)
    given = PanelMethodSolver().solve(aircraft, _condition(), _settings(), ground=plane)
    np.testing.assert_allclose(_numbers(given), _numbers(result), rtol=0.0, atol=1e-7)


@pytest.mark.parametrize("surface", [_wing(), _highly_swept_wing(1.0 / 6.0)], ids=["straight", "swept"])
def test_full_mesh_and_sweeps_above_the_ground_give_the_single_half_mesh_solves(surface):
    """The full mesh, a sweep, a list with two heights and a parallel sweep give each load of the single solve."""
    from ventorum.solvers.panel3d import PanelMethodSolver

    aircraft, alphas = _centred([surface]), np.radians([-3.0, 0.0, 6.0])
    single = [_analyze(aircraft, _above(1.0, np.degrees(a)), panel_cache=False) for a in alphas]
    full = _analyze(aircraft, _above(1.0, 6.0), use_symmetry=False)
    assert full.details["mesh"].half is False
    np.testing.assert_allclose(_numbers(full), _numbers(single[2]), rtol=0.0, atol=1e-8)
    listed = PanelMethodSolver().solve(aircraft, [_condition(6.0), *(_above(1.0, np.degrees(a)) for a in alphas),
                                                  _above(1.7, 6.0)], _settings())
    sweep = vt.alpha_sweep(aircraft, _above(1.0), _settings(), alphas)
    parallel = vt.alpha_sweep(aircraft, _above(1.0), _settings(), alphas, n_jobs=2)
    for results in (listed[1:4], sweep, parallel):
        for a, b in zip(results, single):
            np.testing.assert_allclose(_numbers(a), _numbers(b), rtol=0.0, atol=1e-7)
            assert a.totals.trust.warnings == b.totals.trust.warnings
    # Free air in the same list keeps its own loads, and the lift falls with the height.
    np.testing.assert_allclose(_numbers(listed[0]), _numbers(_analyze(aircraft, _condition(6.0))), rtol=0.0, atol=1e-10)
    assert single[2].totals.CL > listed[4].totals.CL > listed[0].totals.CL


def test_ground_strike_of_the_body_is_refused_before_the_mesh_with_advice(monkeypatch):
    """The exact skin of the body touches the ground: the message names the body and says what to change."""
    from ventorum.core.errors import GroundStrikeError
    from ventorum.solvers import panel3d as factory

    monkeypatch.setattr(factory, "_build_geometry", None)
    with pytest.raises(GroundStrikeError, match="'Fuselage' touches.*Increase the height above the ground, or decrease"):
        _analyze(_centred(), _above(0.6, 8.0))
    # A body clear of the wing keeps its text.
    with pytest.raises(GroundStrikeError) as exc:
        _analyze(_centred([_wing(position=np.array([3.5, 0.0, 2.0]))]), _above(0.6, 8.0))
    assert "Increase the height" not in str(exc.value)


def test_clearance_of_the_trust_rules_is_the_smallest_one_of_wing_and_body():
    """The ground rules use the gap below the body, which is much smaller than the gap below the wing."""
    from ventorum.aero.system import ground_plane_from_condition
    from ventorum.bodies.clearance import probe_gap
    from types import SimpleNamespace

    condition = _above(0.75, 2.0)
    result = _analyze(_centred(), condition)
    plane = ground_plane_from_condition(None, condition, np.array([4.0, 0.0, 0.0]))
    gap = probe_gap(SimpleNamespace(geom_cache={"probe_bodies": (_body(),)}), plane, float("inf"))
    assert result.details["h_min"] == pytest.approx(gap, rel=1e-12) and 0.1 < gap < 0.3
    trust = result.totals.trust
    assert any(f"Strong ground effect (h_min/c_max={gap:.3f} < 0.3)" in w for w in trust.warnings)
    assert trust.factors["ground_proximity"] < 1.0
    # The wing alone at this height is far from the limit of the rule.
    alone = _analyze(_centred(bodies=[]), condition)
    assert alone.details["h_min"] > 0.6 and not any("Strong ground effect" in w for w in alone.totals.trust.warnings)


def test_thick_wing_rule_applies_to_a_wing_on_a_body():
    """At low lift the rule lowers the rating with the clearance of the body. The wing alone at this height has no note."""
    from ventorum.core import _thick_wing

    low, high = (_analyze(_centred(), _above(0.9, a)).totals for a in (0.0, 6.0))
    note, = [w for w in low.trust.warnings if w.startswith(_thick_wing.LABEL)]
    assert "h_min/c_max=0.400" in note and low.CL < 0.0
    assert not any(w.startswith(_thick_wing.LABEL) for w in high.trust.warnings)
    alone = _analyze(_centred(bodies=[]), _above(0.9, 0.0)).totals.trust
    assert not any(w.startswith(_thick_wing.LABEL) for w in alone.warnings)
    assert low.trust.score < alone.score


def test_notes_of_a_junction_above_the_ground(recwarn):
    """The wake note is that of level ground, one note is on the height derivatives, and no note is a Python warning."""
    from ventorum.core import trust

    result = _analyze(_centred(), _above(1.5))
    warnings = result.totals.trust.warnings
    for note in (trust._PANEL3D_JUNCTION_GROUND_WAKE_NOTE, trust._PANEL3D_JUNCTION_HEIGHT_NOTE,
                 trust._PANEL3D_JUNCTION_LIFT_NOTE, trust._PANEL3D_BODY_GROUND_NOTE):
        assert warnings.count(note) == 1
    assert trust._PANEL3D_JUNCTION_WAKE_NOTE not in warnings
    assert not any("outside the range" in w or "load on the wake" in w for w in warnings)
    assert not [w for w in recwarn if "body" in str(w.message)]
    free = _analyze(_centred()).totals.trust.warnings
    assert trust._PANEL3D_JUNCTION_WAKE_NOTE in free and trust._PANEL3D_JUNCTION_HEIGHT_NOTE not in free


@pytest.mark.parametrize(("h_over_c", "angle", "text"), [
    (0.15, 8.0, None),
    (3.0, -8.0, None),
    (0.149, 0.0, "smallest clearance 0.149 chords (checked from 0.15)"),
    (1.0, 8.2, "ground plane at 8.2 deg to the free stream (checked up to 8 deg)"),
    (1.0, -9.0, "ground plane at 9 deg to the free stream (checked up to 8 deg)"),
])
def test_range_note_has_the_clearance_and_the_angle_of_the_ground(h_over_c, angle, text):
    """At the ends of the range there is no note, and a value outside it is named with the range."""
    from ventorum.core.trust import _panel3d_junction_notes

    junction = {"fineness": 8.0, "sweep_deg": (0.0, 0.0), "root_strip_ratio": 1.0, "wake_angle_deg": angle}
    notes = [n for n in _panel3d_junction_notes(junction, 0.0, h_over_c) if "outside the range" in n]
    assert notes == [] if text is None else len(notes) == 1 and text in notes[0]


def test_wake_above_level_ground_has_no_drag_and_above_a_tilted_plane_the_balance_holds():
    """The wake runs along the free stream above level ground. With a plane along the body axis it has the drag of the balance."""
    from ventorum.aero.system import GroundPlane
    from ventorum.solvers.panel3d import PanelMethodSolver
    from validation import panel3d_wing_body_ground as script

    level = _analyze(_centred(), _above(1.0, 6.0)).details["mesh_stats"]["junction"]
    assert level["CD_wake"] == 0.0 and level["CZ_wake"] is None and level["wake_angle_deg"] == 0.0
    plane = GroundPlane(normal=np.array([0.0, 0.0, 1.0]), offset=-1.0)
    result = PanelMethodSolver().solve(_centred(), _condition(6.0), _settings(), ground=plane)
    load, totals = result.details["mesh_stats"]["junction"], result.totals
    assert load["wake_angle_deg"] == pytest.approx(6.0, abs=1e-9) and load["CD_wake"] > 0.1 * totals.CDi
    solver = PanelSolver(result.details["mesh"], S_ref=6.0, b_ref=6.0, c_ref=1.0, backend="numba",
                         ref_point=np.array([4.0, 0.0, 0.0]))
    direct = solver.solve(_condition(6.0), ground=plane)
    assert totals.CDi_nearfield / (totals.CDi - load["CD_wake"]) == pytest.approx(
        script.balance(solver, direct, np.radians(6.0)), rel=1e-8)
    assert any("for the load on the wake along the body" in w for w in result.totals.trust.warnings)


def test_mesh_error_estimate_of_a_wing_on_a_body_works_above_the_ground():
    """The estimate solves the finer wing meshes above the same ground plane."""
    result = _analyze(_centred(), _above(1.2), n_panels=4, n_chord=6, panel_estimate_mesh_error=True)
    assert set(result.details["mesh_convergence"]) and result.totals.CL > _analyze(_centred(), n_panels=4, n_chord=6).totals.CL


@pytest.mark.gpu
@pytest.mark.parametrize(("precision", "tol"), [("float64", 1e-10), ("float32", 2e-6)])
@pytest.mark.parametrize("half", [True, False], ids=["half", "full"])
def test_gpu_analysis_above_the_ground_matches_the_cpu(half, precision, tol):
    """The GPU gives the totals, the component loads and the strip loads of the CPU at one height in both precisions."""
    torch = pytest.importorskip("torch")
    from ventorum import gpu

    if not gpu.has_kernels("panel3d"):
        pytest.skip(gpu.kernels_reason("panel3d"))
    if not torch.cuda.is_available():
        pytest.skip("A CUDA GPU is not available.")
    if torch.cuda.mem_get_info()[0] < 512 * 2**20:
        pytest.skip("Less than 512 MiB are free on the shared GPU.")
    alphas = np.radians([0.0, 4.0, 8.0])
    aircraft = _centred([_highly_swept_wing(1.0 / 6.0)])
    settings = _settings(use_symmetry=half, n_panels=12, panel_ground_solver="direct")
    device, kept = gpu.get_device(), gpu.get_precision()
    try:
        gpu.set_precision(precision)
        on_gpu = vt.alpha_sweep(aircraft, _above(1.2), dataclasses.replace(settings, panel_backend="gpu"), alphas)
    finally:
        gpu.set_device(device)
        gpu.set_precision(kept)
    for a, b in zip(on_gpu, vt.alpha_sweep(aircraft, _above(1.2), settings, alphas)):
        assert a.details["dispatch"]["backend"] == "gpu" and a.details["precision"] == precision
        np.testing.assert_allclose(_numbers(a), _numbers(b), rtol=0.0, atol=50.0 * tol)
        assert a.totals.CL == pytest.approx(b.totals.CL, abs=tol)
        assert a.totals.CDi == pytest.approx(b.totals.CDi, abs=tol)


# --------------------------------------------------------------------------
# Acceptance table of the analysis (validation/panel3d_wing_body.py --analysis)
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["STRAIGHT", "CYLINDER", "SWEPT"])
def test_acceptance_values_of_the_analysis_are_those_of_the_direct_solve(name, monkeypatch):
    """The script takes the loads from the analysis on the same mesh, also when a body is above the panel cap."""
    from validation import panel3d_wing_body as script
    from ventorum.solvers import panel3d as factory

    monkeypatch.setattr(factory, "PANEL3D_BODY_PANEL_CAP", 100)
    shape, calls = getattr(script, name), []
    analyze = script.analyze
    monkeypatch.setattr(script, "analyze", lambda ac, **options: calls.append(len(ac.bodies)) or analyze(ac, **options))
    row = script.measure(2, 0.2, shape=shape, analysis=True)
    # Five angles of attack for the configuration and for the joined exposed wing.
    assert sorted(calls) == [0] * 5 + [1] * 5
    assert factory.PANEL3D_BODY_PANEL_CAP == 100 and row["n_body_alone"] > 100
    direct = script.measure(2, 0.2, shape=shape)
    assert row.pop("analysis") is True and direct.pop("analysis") is False
    assert set(row) == set(direct)
    for key, value in row.items():
        if key in ("shape", "spacing", "edges"):
            assert value == direct[key]
        else:
            np.testing.assert_allclose(value, direct[key], rtol=1e-8, atol=1e-11, err_msg=key)
    # The strip sum of the script agrees with the Trefftz drag, also with a swept trailing edge.
    assert max(abs(v) for v in row["strip_sum"]) < 1e-12


@pytest.mark.slow
@pytest.mark.parametrize("tau", [0.1, 0.2])
@pytest.mark.parametrize("end", [0, 1], ids=["forward sweep", "aft sweep"])
@pytest.mark.parametrize("body", [0, 1], ids=["short body", "long body"])
def test_ends_of_the_range_of_the_checks_are_inside_the_limits(body, end, tau):
    """At the ends of the range of the trust note the loads and the sharper checks are inside the limits of the table.

    The checks 2a, 2b, 3, 6a, 6b and 8 are for the shapes of the table: a jump
    from panel values, a drag without the load on the wake, a pressure of one
    panel and two signs that depend on the layout.
    """
    from validation import panel3d_wing_body as script
    from ventorum.core import trust

    length = 2.0 * _RADIUS * trust._PANEL3D_JUNCTION_FINENESS[body]
    sweep = trust._PANEL3D_JUNCTION_SWEEP_DEG[end]

    class End(script.Shape):
        """A spheroid of another length [m]."""

        def body(self):
            return _body(x=[0.0, 0.5 * length, length])

    shape = End("end of the range", 0.5 * length - (0.9 if end else 0.3), taper=0.6, sweep=sweep)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(script, "X_LE_AHEAD", 1.0)
        row = script.measure(4, tau, shape=shape)
    failed = {c["item"] for c in script.acceptance([row]) if c["ok"] is False}
    assert failed <= {"2a", "2b", "3", "6a", "6b", "8a", "8b"}
    checks = script.additional_checks([row])[0]
    assert checks["jump_first"] < 0.04 and checks["jump_aft"] < 0.015 and checks["balance"] < 0.2


def test_default_counts_of_the_script_are_those_of_a_default_analysis(monkeypatch):
    """The mesh name "default" gives no panel count to the analysis, and the mesh is the one of the script."""
    from validation import panel3d_wing_body as script

    seen = []

    def stop(aircraft, *, condition, settings):
        seen.append(settings)
        raise KeyboardInterrupt

    monkeypatch.setattr(script, "analyze", stop)
    with pytest.raises(KeyboardInterrupt):
        script.measure(script.DEFAULT, 0.2, shape=script.SWEPT, analysis=True)
    default = SolverSettings(solver_type="panel3d")
    for field in ("n_panels", "n_chord", "spacing", "chord_spacing", "panel_body_n_rings", "panel_body_n_circ"):
        assert getattr(seen[0], field) == getattr(default, field)


def _script_rows(script, **changes) -> list[dict]:
    """Return made-up rows of the two shapes at levels 4 and 6 and of the swept wing at the default counts."""
    from test_panel3d_junction import _made_up_row

    rows = [_made_up_row(level, tau) | {"shape": shape.name, "analysis": True, "n_body_alone": 400 * level}
            for shape in script.ANALYSIS_SHAPES.values() for level in (4, 6) for tau in (0.1, 1.0 / 6.0, 0.2)]
    rows += [_made_up_row(4, tau) | {"shape": script.SWEPT.name, "analysis": True, "level": script.DEFAULT,
                                     "n_body_alone": 1280} for tau in (0.1, 1.0 / 6.0, 0.2)]
    for index, change in changes.items():
        rows[int(index[1:])].update(change)
    return rows


def test_a_failure_of_one_shape_or_of_the_default_counts_fails_the_table_of_the_analysis(monkeypatch, tmp_path, capsys):
    """The table marks the value above its limit, and the exit code is 1."""
    import json

    from validation import panel3d_wing_body as script

    monkeypatch.setattr(script, "measure", None)
    arguments = ["--analysis", "--levels", "4", "6", "--data"]
    for number, (changes, text) in enumerate((
        ({}, None),
        # Row 7 is level 6 of the second shape, and row 14 is the default mesh at a ratio of 0.2.
        ({"r7": {"jump_aft": 0.02}}, "| 0.5 % | 2 % (over) | 1.5 % | FAIL |"),
        ({"r14": {"jump_aft": 0.02}}, "| 2.00 % | 2.00 % | +0.000 / +0.000 | FAIL |"),
        ({"r14": {"near": [0.79] * 4}}, "| 2.00 % | 0.50 % | -0.210 / -0.210 | FAIL |"),
    )):
        file = tmp_path / f"{number}.json"
        file.write_text(json.dumps(_script_rows(script, **changes)))
        assert script.main([*arguments, str(file)]) == int(text is not None)
        out = capsys.readouterr().out
        assert ("Every measured check passes." in out) == (text is None)
        assert out.count("FAIL") == int(text is not None) and (text is None or text in out)
    assert "at the levels 4 and 6. " in out
    assert "at level 6 of the straight wing on a spheroid and at level 6 of the straight wing on a cylinder" in out
    # A default count has no check of the body moment: the range of the table is for a straight wing.
    assert {c["item"] for c in script.default_checks(_script_rows(script)[-1])} == {"2a", "2b", "6a"}


def test_table_of_the_analysis_refuses_an_incomplete_or_a_refused_case(capsys):
    """The script writes the page only from the whole table, and it has no ratio that the analysis refuses."""
    from validation import panel3d_wing_body as script

    for arguments, text in ((["--write", "--levels", "3", "4"], "--write needs the default levels"),
                            (["--write", "--taus", "0.1"], "--write needs the default levels"),
                            (["--analysis", "--taus", "0.3"], "accepts the ratios 0.1, 1/6, 0.2 only")):
        with pytest.raises(SystemExit):
            script.main(arguments)
        assert text in capsys.readouterr().err


# --------------------------------------------------------------------------
# Agent tools and documents
# --------------------------------------------------------------------------

def _specification(semi_span: float = 3.0, **surface) -> dict:
    """Return the aircraft of an agent tool: a straight wing on a spheroid of radius 0.5 m."""
    section = {"chord_m": 1.0, "shape": "NACA 0012"}
    wing = {"name": "Wing", "semi_span_m": semi_span, "position_m": [3.5, 0.0, 0.0],
            "sections": [{"y_frac": 0.0, **section}, {"y_frac": 1.0, **section}]}
    body = {"name": "Fuselage", "x_m": [0.0, 4.0, 8.0], "width_m": [0.0, 1.0, 0.0], "height_m": [0.0, 1.0, 0.0],
            "profile": "spheroid"}
    return {"surfaces": [wing | surface], "bodies": [body]}


def test_panel_tool_solves_a_wing_on_a_body_and_counts_its_panels():
    """The tool gives the loads of the analysis, and its estimate counts the panels of the wing-body mesh."""
    from ventorum.agent.schemas import build_aircraft_from_spec
    from ventorum.agent.tools import _panel_counts
    from ventorum.core import trust

    specification = _specification()
    answer = vt.call_tool("ventorum_panel_analysis", {
        "aircraft": specification, "flight_condition": {"V_inf_m_s": 30.0, "alpha_deg": 4.0}, "n_chord": 8, "n_span": 6})
    assert answer["status"] == "success", answer
    assert [(row["name"], row["kind"]) for row in answer["component_loads"]] == [("Wing", "surface"), ("Fuselage", "body")]
    warnings = answer["trust"]["warnings"]
    assert trust._PANEL3D_JUNCTION_LIFT_NOTE in warnings and trust.PANEL3D_BODY_CARRYOVER_NOTE not in warnings
    aircraft = build_aircraft_from_spec(aircraft=specification)
    result = _analyze(aircraft, panel_body_n_rings=None, panel_body_n_circ=None)
    assert sum(row["CL"] for row in answer["component_loads"]) == pytest.approx(result.totals.CL, abs=2e-6)
    solved = len(result.details["mesh"].panels)
    assert _panel_counts(aircraft, 6, 8, 0.0) == (solved, solved)
    assert _panel_counts(aircraft, 6, 8, 2.0) == (solved, 2 * solved)
    # A surface with its own count keeps it.
    aircraft.surfaces[0].n_panels = 5
    assert _panel_counts(aircraft, 6, 8, 0.0)[1] == solved - 2 * 8


def test_panel_tool_solves_a_wing_on_a_body_above_the_ground():
    """The tool takes the height, and gives the loads and the notes of the analysis. A ground strike is an error."""
    from ventorum.agent.schemas import build_aircraft_from_spec
    from ventorum.core import trust

    specification = _specification() | {"ref_point_m": [4.0, 0.0, 0.0]}
    arguments = {"aircraft": specification, "n_chord": 8, "n_span": 6,
                 "flight_condition": {"V_inf_m_s": 30.0, "alpha_deg": 4.0, "h_m": 1.0}}
    answer = vt.call_tool("ventorum_panel_analysis", arguments)
    assert answer["status"] == "success", answer
    result = _analyze(build_aircraft_from_spec(aircraft=specification), _above(1.0), panel_body_n_rings=None,
                      panel_body_n_circ=None)
    assert sum(row["CL"] for row in answer["component_loads"]) == pytest.approx(result.totals.CL, abs=2e-6)
    assert trust._PANEL3D_JUNCTION_GROUND_WAKE_NOTE in answer["trust"]["warnings"]
    arguments["flight_condition"] = {"V_inf_m_s": 30.0, "alpha_deg": 8.0, "h_m": 0.6}
    strike = vt.call_tool("ventorum_panel_analysis", arguments)
    assert strike["status"] == "error" and "Increase the height above the ground" in strike["error"]["message"]


def test_agent_tools_refuse_a_wing_on_a_body_outside_the_envelope_with_the_reason():
    """The reason comes before the limits on the mesh and on the work, which it does not depend on."""
    condition = {"V_inf_m_s": 30.0, "alpha_deg": 4.0}
    for changes, text in (
        (dict(aircraft=_specification(2.0)), "at most 0.2 of the semi-span"),
        (dict(aircraft=_specification(2.0), n_chord=200, n_span=400), "at most 0.2 of the semi-span"),
        (dict(flight_condition=condition | {"beta_deg": 2.0}), "Sideslip is not checked"),
    ):
        arguments = dict(aircraft=_specification(), flight_condition=condition, n_chord=8, n_span=6) | changes
        answer = vt.call_tool("ventorum_panel_analysis", arguments)
        assert answer["status"] == "error" and text in answer["error"]["message"], answer
        assert "solver_type='vlm'" in answer["error"]["message"]


def test_panel_error_bars_of_a_wing_on_a_body_count_the_meshes_that_they_solve():
    """The mesh study of the tool refines the wing on the body, and its work estimate has the solved panel counts."""
    from ventorum.agent import tools

    seen, check = [], tools._check_panel_work
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tools, "_check_panel_work", lambda *a, **k: seen.append(k["detail"]) or check(*a, **k))
        answer = vt.call_tool("ventorum_error_bars", {
            "aircraft": _specification(), "flight_condition": {"V_inf_m_s": 30.0, "alpha_deg": 4.0}, "method": "panel3d",
            "panel_settings": {"n_chord": 6, "n_panels": 4}})
    assert answer["status"] == "success", answer
    counts = [int(v) for v in re.findall(r"\d+", seen[0].split("meshes of ")[1].split(" solved")[0])]
    for (n_span, n_chord), count in zip(answer["meshes"], counts):
        result = _analyze(n_panels=n_span, n_chord=n_chord, panel_body_n_rings=None, panel_body_n_circ=None)
        assert len(result.details["mesh"].panels) == count
    assert answer["error_bars"]["bars"]["CL"]["value"] > 0.0


def test_agent_texts_name_the_wing_on_a_body_and_its_limits():
    """Each tool that takes bodies for the 3D panel method says which junction it solves."""
    from ventorum.agent import get_tool_schemas

    schemas = {s["function"]["name"]: s["function"] for s in get_tool_schemas()}
    panel = schemas["ventorum_panel_analysis"]
    bars = schemas["ventorum_error_bars"]["parameters"]["properties"]["aircraft"]["properties"]["bodies"]
    for text in (panel["description"], panel["parameters"]["properties"]["aircraft"]["properties"]["bodies"]["description"],
                 bars["description"]):
        assert "mid wing" in text and "body of revolution" in text and "0.2 of the semi-span" in text
        assert "a junction is refused" not in text and "refused as a wing-body junction" not in text


def _document(name: str) -> str:
    """Return the text of a page of the documents."""
    from validation import panel3d_wing_body as script

    return (script.INCLUDE.parent / name).read_text(encoding="utf-8")


@pytest.mark.parametrize("key", ["wing-body-acceptance", "wing-body-default", "wing-body-convergence"])
def test_theory_page_includes_the_tables_of_the_validation_script(key):
    """The page takes its tables from the file that the script writes."""
    directive = (f":::{{include}} ../_panel3d_wing_body.inc\n:start-after: <!-- {key}:start -->\n"
                 f":end-before: <!-- {key}:end -->\n:::")
    assert _document("theory/panel3d.md").count(directive) == 1
    tables = _document("_panel3d_wing_body.inc")
    assert tables.startswith("<!-- Generated by validation/panel3d_wing_body.py. -->")
    assert tables.count(f"<!-- {key}:start -->") == tables.count(f"<!-- {key}:end -->") == 1


def test_committed_tables_have_every_check_and_agree_with_the_code():
    """Every check passes, and one case at level 3 gives the values of the table again."""
    from test_panel3d_junction import _made_up_row

    from validation import panel3d_wing_body as script

    tables = _document("_panel3d_wing_body.inc")
    section = tables.split("<!-- wing-body-acceptance:start -->")[1].split("<!-- wing-body-acceptance:end -->")[0]
    items = [line.split("|")[1].strip() for line in section.splitlines() if line.startswith("|")][2:]
    assert items == [c["item"] for c in script.acceptance([_made_up_row(4, 1.0 / 6.0)])]
    assert "Every measured check passes." in section and "FAIL" not in tables and "(over)" not in tables
    assert section.count("| pass |") == len(items) - 1 and section.count("| not measured |") == 1
    default = tables.split("<!-- wing-body-default:start -->")[1].split("<!-- wing-body-default:end -->")[0]
    assert default.count("| swept wing |") == default.count("| pass |") == 3
    row = script.measure(3, 0.2, shape=script.CYLINDER, analysis=True)
    group = tables.split("Straight wing on a cylinder:")[1]
    for name, key, tolerance in (("neutral point [m]", "x_np", 2e-4), ("body moment [1/rad]", "body_moment", 2e-3),
                                 ("lift slope [1/rad]", "CL_alpha", 2e-3)):
        line, = [q for q in group.splitlines() if q.startswith(f"| 0.2 | {name} | 3 / 4 / 6 |")]
        assert float(line.split("|")[4].split("/")[0]) == pytest.approx(row[key], abs=tolerance)


@pytest.mark.parametrize("key", ["wing-body-ground-acceptance", "wing-body-ground-centres", "wing-body-ground-gain"])
def test_theory_page_includes_the_ground_tables_of_the_validation_script(key):
    """The page takes its tables from the file that the ground script writes, and the text names the failed check."""
    directive = (f":::{{include}} ../_panel3d_wing_body_ground.inc\n:start-after: <!-- {key}:start -->\n"
                 f":end-before: <!-- {key}:end -->\n:::")
    page, tables = _document("theory/panel3d.md"), _document("_panel3d_wing_body_ground.inc")
    assert page.count(directive) == 1
    assert tables.startswith("<!-- Generated by validation/panel3d_wing_body_ground.py. -->")
    assert tables.count(f"<!-- {key}:start -->") == tables.count(f"<!-- {key}:end -->") == 1
    assert "The check C is outside its limit: the height centre" in page


def test_committed_ground_tables_have_every_check_and_agree_with_the_code():
    """Only the height centre is outside its limit, and one case at level 3 gives the values of the table again."""
    from test_panel3d_junction_ground import _made_up_gains, _made_up_moments, _made_up_row

    from validation import panel3d_wing_body as free
    from validation import panel3d_wing_body_ground as script

    tables = _document("_panel3d_wing_body_ground.inc")
    section = tables.split("<!-- wing-body-ground-acceptance:start -->")[1].split("<!-- wing-body-ground-acceptance:end -->")[0]
    rows = [line.split("|") for line in section.splitlines() if line.startswith("|")][2:]
    items = script.acceptance([_made_up_row()], _made_up_moments(), _made_up_gains(script))
    assert [row[1].strip() for row in rows] == [c["item"] for c in items]
    assert {row[1].strip() for row in rows if row[6].strip() != "pass"} == {"C"}
    assert "at the levels 3, 4 and 6. The check C is outside the limit." in section
    solver = script.solvers(3, 0.2, free.CYLINDER)["body"]
    neutral, high = script.centres(solver, 0.4 + free.RADIUS)
    group = tables.split("Straight wing on a cylinder:")[1]
    for name, value in (("neutral point", neutral), ("height centre", high)):
        line, = [q for q in group.splitlines() if q.startswith(f"| 0.2 | 0.4 | {name} | 3 / 4 / 6 |")]
        assert float(line.split("|")[5].split("/")[0]) == pytest.approx(value, abs=2e-4)


def test_ground_script_writes_the_page_only_from_the_whole_table(tmp_path, monkeypatch, capsys):
    """The option --write needs every level and ratio, and writes the three tables of the page."""
    import json

    from test_panel3d_junction_ground import _made_up_gains, _made_up_moments, _made_up_row

    from validation import panel3d_wing_body_ground as script

    monkeypatch.setattr(script, "measure", None)
    monkeypatch.setattr(script, "INCLUDE", tmp_path / "tables.inc")
    with pytest.raises(SystemExit):
        script.main(["--write", "--levels", "3", "4"])
    assert "--write needs the default levels and all ratios" in capsys.readouterr().err
    rows = [_made_up_row(level, script.free.TAUS[name], clearance) | {"shape": shape.name}
            for shape in script.SHAPES.values() for level in script.LEVELS for name in script.RATIOS
            for clearance in script.CLEARANCES]
    file = tmp_path / "rows.json"
    file.write_text(json.dumps({"rows": rows, "moments": _made_up_moments(), "gains": _made_up_gains(script)}))
    assert script.main(["--write", "--data", str(file)]) == 0
    text = (tmp_path / "tables.inc").read_text(encoding="utf-8")
    assert "Every measured check passes." in text and text.count(":start -->") == text.count(":end -->") == 3


def test_documents_say_that_the_analysis_solves_a_wing_on_a_body():
    """No page says that the junction is refused or not modelled for every configuration, and the ranges are right."""
    from ventorum.core import trust
    from ventorum.panel3d.junction import JUNCTION_RATIO_LIMIT

    theory = _document("theory/panel3d.md")
    assert ("a body fineness from {:g} to {:g}, a leading-edge sweep from {:g} to {:g} deg and an angle of attack up to "
            "{:g} deg").format(*trust._PANEL3D_JUNCTION_FINENESS, *trust._PANEL3D_JUNCTION_SWEEP_DEG,
                               trust._PANEL3D_JUNCTION_ALPHA_DEG) in theory
    for name in ("user/how_to_panel3d.md", "agent/index.md"):
        assert f"{JUNCTION_RATIO_LIMIT:g} of the semi-span" in _document(name)
    for name in ("theory/panel3d.md", "user/how_to_panel3d.md", "user/how_to_bodies.md", "agent/index.md"):
        text = " ".join(_document(name).split())
        for old in ("does not use this mesh yet", "does not model the junction", "refuses a wing-body junction",
                    "is refused as a wing-body junction", "a junction is refused", "still refuses ground effect",
                    "in free air without sideslip",
                    "carry-over at a junction is not modelled"):
            assert old not in text, (name, old)
        assert "mid wing" in text, name
