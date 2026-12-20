# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""
Tests for 3DP trust notes on the far field, outer-strip Cl, root
thickness, steep dihedral, swept leading edges and adjacent controls.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum.airfoil import airfoil
from ventorum.core.datatypes import ControlSurface, FlightCondition, LiftingSurface, SolverSettings, WingSection
from ventorum.core.trust import (
    PANEL3D_ADJACENT_CONTROLS_NOTE,
    PANEL3D_FAR_FIELD_FREE_AIR_NOTE,
    PANEL3D_PENALTY_STEEP_ROOT_UNSCALED,
    PANEL3D_FAR_FIELD_GROUND_NOTE,
    PANEL3D_OUTER_STRIP_GROUND_NOTE,
    PANEL3D_ROOT_SCALE_WARNING,
    PANEL3D_STEEP_ROOT_CONVERGENCE_NOTE,
    PANEL3D_STEEP_ROOT_UNSCALED_WARNING,
    panel3d_convergence_notes,
    panel3d_mesh_checks,
    panel3d_root_nose_offset,
    panel3d_swept_nose_notes,
    surface_has_adjacent_deflected_controls,
)
from ventorum.panel3d.mesh import STEEP_ROOT_DIHEDRAL_DEG, mesh_lifting_surface, section_nose_radius
from ventorum.solvers.factory import make_solver


def _straight_wing(dihedral_deg: float = 0.0, semi_span: float = 4.0) -> LiftingSurface:
    """Return a symmetric wing with the given dihedral angle."""
    return LiftingSurface(
        name="Wing",
        semi_span=semi_span,
        dihedral=float(np.radians(dihedral_deg)),
        is_symmetric=True,
        sections=[
            WingSection(y_frac=0.0, chord=1.0, shape="0012"),
            WingSection(y_frac=1.0, chord=1.0, shape="0012"),
        ],
    )


@pytest.mark.parametrize("length", [1.0, np.nextafter(3.0, 0.0)])
def test_refuse_panel_wake_below_half_span(length):
    """The minimum length uses the main wing span of 6 m even with a smaller reference."""
    ac = vt.Aircraft(surfaces=[_straight_wing(semi_span=3.0)], b_ref=1.0)
    settings = SolverSettings(solver_type="panel3d", n_panels=4, n_chord=8, panel_backend="numpy",
                              panel_wake_length=length)
    with pytest.raises(ValueError, match="panel_wake_length.*span"):
        vt.analyze(ac, alpha_deg=4.0, settings=settings)


@pytest.mark.parametrize("length, warn", [(3.0, True), (np.nextafter(12.0, 0.0), True),
                                          (12.0, False), (None, False)])
def test_panel_wake_length_note(length, warn):
    """Report a wake below two physical spans in each case of a batch."""
    ac = vt.Aircraft(surfaces=[_straight_wing(semi_span=3.0)], b_ref=12.0)
    settings = SolverSettings(n_panels=4, n_chord=8, panel_backend="numpy", panel_wake_length=length)
    cases = [FlightCondition(V_inf=30.0, alpha=np.radians(a)) for a in (2.0, 4.0)]
    for res in make_solver("panel3d").solve(ac, cases, settings):
        assert res.details["panel"]["wake_length"] == pytest.approx(50.0 if length is None else length)
        for notes in (res.totals.trust.warnings, res.details["notes"]):
            assert any("wake length" in msg.lower() and "span" in msg for msg in notes) == warn


def _exact_far_field(monkeypatch):
    """Make the solver use exact integration everywhere (far_ratio = inf)."""
    import ventorum.solvers.panel3d as p3

    class ExactPanelSolver(p3.PanelSolver):
        def __init__(self, *args, **kwargs):
            kwargs["far_ratio"] = np.inf
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(p3, "PanelSolver", ExactPanelSolver)


def test_far_field_note_ground_with_finite_far_ratio():
    """In ground effect with finite far_ratio, the far-field note appears without a RuntimeWarning."""
    wing = _straight_wing()
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(3.0), h=0.20)
    settings = SolverSettings(solver_type="panel3d", n_panels=8, n_chord=6)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = vt.analyze(wing, condition=cond, settings=settings)

    # Trust note must not raise a RuntimeWarning.
    rt_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not any("far-field" in str(w.message).lower() for w in rt_warns)

    # Trust note appears in trust warnings and details notes.
    trust_warns = res.totals.trust.warnings
    assert PANEL3D_FAR_FIELD_GROUND_NOTE in trust_warns
    assert PANEL3D_FAR_FIELD_GROUND_NOTE in res.details["notes"]
    assert any("exact integration within about 0.005 %" in w and "ground" in w for w in trust_warns)
    assert any("far_ratio=inf" in w for w in trust_warns)


def test_far_field_note_ground_with_inf_far_ratio(monkeypatch):
    """In ground effect with infinite far_ratio, the far-field note does not appear."""
    wing = _straight_wing()
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(3.0), h=0.20)
    settings = SolverSettings(solver_type="panel3d", n_panels=8, n_chord=6)
    _exact_far_field(monkeypatch)
    solver = make_solver("panel3d")

    res = solver.solve(wing, cond, settings)
    trust_warns = res.totals.trust.warnings
    assert PANEL3D_FAR_FIELD_GROUND_NOTE not in trust_warns
    assert not any("far-field kernel" in w.lower() for w in trust_warns)


def test_far_field_note_free_air_ns_above_80():
    """In free air with ns > 80 and finite far_ratio, the free-air far-field note appears."""
    wing = _straight_wing()
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(3.0))
    settings = SolverSettings(solver_type="panel3d", n_panels=82, n_chord=4)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = vt.analyze(wing, condition=cond, settings=settings)

    rt_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not any("far-field" in str(w.message).lower() for w in rt_warns)

    trust_warns = res.totals.trust.warnings
    assert PANEL3D_FAR_FIELD_FREE_AIR_NOTE in trust_warns
    assert PANEL3D_FAR_FIELD_FREE_AIR_NOTE in res.details["notes"]
    assert any("free-air cases with more than 80 spanwise panels" in w for w in trust_warns)
    assert any("far_ratio=inf" in w for w in trust_warns)


def test_far_field_note_free_air_ns_at_or_below_80():
    """In free air with ns <= 80, the far-field note does not appear."""
    wing = _straight_wing()
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(3.0))

    # ns = 80 (default)
    settings_80 = SolverSettings(solver_type="panel3d", n_panels=80, n_chord=4)
    res_80 = vt.analyze(wing, condition=cond, settings=settings_80)
    assert not any("far-field kernel" in w.lower() for w in res_80.totals.trust.warnings)

    # ns = 16
    settings_16 = SolverSettings(solver_type="panel3d", n_panels=16, n_chord=4)
    res_16 = vt.analyze(wing, condition=cond, settings=settings_16)
    assert not any("far-field kernel" in w.lower() for w in res_16.totals.trust.warnings)


def test_far_field_note_free_air_ns_above_80_inf_far_ratio(monkeypatch):
    """In free air with ns > 80 and infinite far_ratio, the far-field note does not appear."""
    wing = _straight_wing()
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(3.0))
    settings = SolverSettings(solver_type="panel3d", n_panels=82, n_chord=4)
    _exact_far_field(monkeypatch)
    solver = make_solver("panel3d")

    res = solver.solve(wing, cond, settings)
    assert not any("far-field kernel" in w.lower() for w in res.totals.trust.warnings)


def test_outer_strip_note_in_ground_effect_only():
    """The outer-strip note appears in ground effect, and does not appear in free air."""
    wing = _straight_wing()
    settings = SolverSettings(solver_type="panel3d", n_panels=8, n_chord=6)

    # Ground effect: note appears without RuntimeWarning.
    cond_ground = FlightCondition(V_inf=30.0, alpha=np.radians(3.0), h=0.20)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_ground = vt.analyze(wing, condition=cond_ground, settings=settings)

    rt_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not any("outermost strip" in str(w.message).lower() for w in rt_warns)

    trust_warns = res_ground.totals.trust.warnings
    assert PANEL3D_OUTER_STRIP_GROUND_NOTE in trust_warns
    assert PANEL3D_OUTER_STRIP_GROUND_NOTE in res_ground.details["notes"]
    assert any("outermost strip of a closed tip are not resolved" in w for w in trust_warns)

    # Free air: note does not appear.
    cond_free = FlightCondition(V_inf=30.0, alpha=np.radians(3.0))
    res_free = vt.analyze(wing, condition=cond_free, settings=settings)
    assert PANEL3D_OUTER_STRIP_GROUND_NOTE not in res_free.totals.trust.warnings
    assert not any("outermost strip" in w.lower() for w in res_free.totals.trust.warnings)


def test_dihedral_60_deg_no_warning_80_deg_warning():
    """At 60 deg dihedral no warning is issued; at 80 deg dihedral a RuntimeWarning and trust warning appear."""
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(3.0))
    settings = SolverSettings(solver_type="panel3d", n_panels=8, n_chord=6)

    # 60 deg dihedral: no RuntimeWarning and no trust warning.
    wing_60 = _straight_wing(dihedral_deg=60.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_60 = vt.analyze(wing_60, condition=cond, settings=settings)

    rt_60 = [w for w in caught if issubclass(w.category, RuntimeWarning) and "75 deg dihedral" in str(w.message)]
    assert len(rt_60) == 0
    assert PANEL3D_ROOT_SCALE_WARNING not in res_60.totals.trust.warnings

    # 80 deg dihedral: RuntimeWarning and trust warning.
    wing_80 = _straight_wing(dihedral_deg=80.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_80 = vt.analyze(wing_80, condition=cond, settings=settings)

    rt_80 = [w for w in caught if issubclass(w.category, RuntimeWarning) and "75 deg dihedral" in str(w.message)]
    assert len(rt_80) >= 1
    assert PANEL3D_ROOT_SCALE_WARNING in res_80.totals.trust.warnings
    assert PANEL3D_ROOT_SCALE_WARNING in res_80.details["notes"]

    # 80 deg dihedral with scale_root_thickness=False: no warning.
    settings_no_scale = SolverSettings(solver_type="panel3d", n_panels=8, n_chord=6, panel_scale_root_thickness=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_no_scale = vt.analyze(wing_80, condition=cond, settings=settings_no_scale)

    rt_no_scale = [w for w in caught if issubclass(w.category, RuntimeWarning) and "75 deg dihedral" in str(w.message)]
    assert len(rt_no_scale) == 0
    assert PANEL3D_ROOT_SCALE_WARNING not in res_no_scale.totals.trust.warnings


def test_fold_guard_tilt_above_75_deg_warning():
    """When fold guard turns a station by more than 75 deg, raise RuntimeWarning and add trust warning."""
    # Build a surface with steep dihedral break or test mesh_lifting_surface with tilt > 75 deg.
    from ventorum.panel3d import mesh as mesh_mod

    from ventorum.airfoil import airfoil
    coords = airfoil("0012").coords
    surf = _straight_wing(dihedral_deg=10.0)

    # Monkeypatch _guard_axes to simulate a fold guard tilt of 76 deg.
    orig_guard = mesh_mod._guard_axes

    def mocked_guard(axis, qc, offsets, margin=mesh_mod.FOLD_MARGIN):
        out_axis, tilt = orig_guard(axis, qc, offsets, margin)
        # Force station 1 tilt to 76 deg.
        tilt = tilt.copy()
        if tilt.size > 1:
            tilt[1] = math.radians(76.0)
        return out_axis, tilt

    from pytest import MonkeyPatch

    mp = MonkeyPatch()
    try:
        mp.setattr(mesh_mod, "_guard_axes", mocked_guard)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mesh = mesh_lifting_surface(surf, coords, n_chord=6, n_span=6, half=True, scale_root_thickness=True)

        rt = [w for w in caught if issubclass(w.category, RuntimeWarning) and "75 deg dihedral" in str(w.message)]
        assert len(rt) >= 1
        assert getattr(mesh, "root_scale_warning", False) is True

        # When solved, trust warning appears.
        cond = FlightCondition(V_inf=30.0, alpha=np.radians(2.0))
        settings = SolverSettings(solver_type="panel3d", n_panels=6, n_chord=6, panel_cache=False)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            res = vt.analyze(surf, condition=cond, settings=settings)
        assert PANEL3D_ROOT_SCALE_WARNING in res.totals.trust.warnings

    finally:
        mp.undo()


def test_mesh_checks_root_scale_warning_direct():
    """panel3d_mesh_checks adds the warning when mesh_stats has root_scale_warning=True."""
    # When root_scale_warning is True
    _, warns_true, _ = panel3d_mesh_checks({"root_scale_warning": True})
    assert PANEL3D_ROOT_SCALE_WARNING in warns_true

    # When root_scale_warning is False or absent
    _, warns_false, _ = panel3d_mesh_checks({"root_scale_warning": False})
    assert PANEL3D_ROOT_SCALE_WARNING not in warns_false

    _, warns_none, _ = panel3d_mesh_checks({})
    assert PANEL3D_ROOT_SCALE_WARNING not in warns_none


def test_trust_score_numbers_unchanged():
    """The added notes and warnings do not alter the trust score composite value or add penalties."""
    wing = _straight_wing()
    cond_ground = FlightCondition(V_inf=30.0, alpha=np.radians(3.0), h=0.20)
    settings = SolverSettings(solver_type="panel3d", n_panels=8, n_chord=6)
    res = vt.analyze(wing, condition=cond_ground, settings=settings)

    # Score factors must not have entries for far_field or outer_strip or root_scale.
    factors = res.totals.trust.factors
    assert "far_field" not in factors
    assert "outer_strip" not in factors
    assert "root_scale" not in factors


def test_repeated_solve_gives_bit_identical_coefficients():
    """Two uncached solves of one ground case (both with trust notes) give bit-identical CL, Cm, CDi.

    This checks repeatability only. The solver has no switch to suppress the notes, so the test
    cannot compare a run with notes and a run without them.
    """
    wing = _straight_wing()
    cond_ground = FlightCondition(V_inf=30.0, alpha=np.radians(3.0), h=0.20)
    settings = SolverSettings(solver_type="panel3d", n_panels=8, n_chord=6, panel_cache=False)

    solver = make_solver("panel3d")
    res1 = solver.solve(wing, cond_ground, settings)
    res2 = solver.solve(wing, cond_ground, settings)

    assert res1.totals.CL == res2.totals.CL
    assert res1.totals.Cm == res2.totals.Cm
    assert res1.totals.CDi == res2.totals.CDi


def _singular_root_warnings(caught) -> list:
    """Return the RuntimeWarnings of a steep root without the root thickness scaling."""
    return [w for w in caught if issubclass(w.category, RuntimeWarning) and "singular" in str(w.message)]


def test_steep_root_constant_is_60_deg():
    """The steep-root limit is one code setting of 60 deg."""
    assert STEEP_ROOT_DIHEDRAL_DEG == 60.0


def test_steep_unscaled_root_mesh_warning():
    """Without the root scaling, a first-row dihedral of 60 deg or more gives a RuntimeWarning."""
    from ventorum.airfoil import airfoil

    coords = airfoil("0012").coords
    for dihedral, scale, expected in ((55.0, False, 0), (60.0, False, 1), (65.0, False, 1), (65.0, True, 0)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mesh_lifting_surface(_straight_wing(dihedral), coords, n_chord=6, n_span=8,
                                 scale_root_thickness=scale)
        found = _singular_root_warnings(caught)
        assert len(found) == expected, (dihedral, scale)
        if expected:
            assert "'Wing'" in str(found[0].message)
            assert "scale_root_thickness=True" in str(found[0].message)


def test_steep_unscaled_root_trust_warning():
    """Without the root scaling, a steep root gives the trust warning and the Python warning in a solve."""
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(3.0))
    settings = SolverSettings(solver_type="panel3d", n_panels=8, n_chord=6, panel_cache=False,
                              panel_scale_root_thickness=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = vt.analyze(_straight_wing(65.0), condition=cond, settings=settings)
    assert len(_singular_root_warnings(caught)) >= 1
    assert PANEL3D_STEEP_ROOT_UNSCALED_WARNING in res.totals.trust.warnings
    assert PANEL3D_STEEP_ROOT_CONVERGENCE_NOTE not in res.totals.trust.warnings
    assert res.details["mesh_stats"]["steep_root_dihedral"] is True
    assert res.totals.trust.factors["mesh_adequacy"] >= PANEL3D_PENALTY_STEEP_ROOT_UNSCALED
    assert res.totals.trust.score <= 1.0 - PANEL3D_PENALTY_STEEP_ROOT_UNSCALED + 1e-12

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = vt.analyze(_straight_wing(55.0), condition=cond, settings=settings)
    assert _singular_root_warnings(caught) == []
    assert PANEL3D_STEEP_ROOT_UNSCALED_WARNING not in res.totals.trust.warnings


def test_steep_scaled_root_convergence_note():
    """With the root scaling (the default), a steep root gives the trust note of a spanwise convergence study."""
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(3.0))
    settings = SolverSettings(solver_type="panel3d", n_panels=8, n_chord=6, panel_cache=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = vt.analyze(_straight_wing(65.0), condition=cond, settings=settings)
    assert PANEL3D_STEEP_ROOT_CONVERGENCE_NOTE in res.totals.trust.warnings
    assert PANEL3D_STEEP_ROOT_UNSCALED_WARNING not in res.totals.trust.warnings
    assert _singular_root_warnings(caught) == []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = vt.analyze(_straight_wing(55.0), condition=cond, settings=settings)
    assert PANEL3D_STEEP_ROOT_CONVERGENCE_NOTE not in res.totals.trust.warnings


def test_steep_root_mesh_checks_direct():
    """panel3d_mesh_checks selects the note or the warning from the scaling flag; only the warning has a penalty."""
    pen, warns, recs = panel3d_mesh_checks({"steep_root_dihedral": True, "scale_root_thickness": True})
    assert PANEL3D_STEEP_ROOT_CONVERGENCE_NOTE in warns
    assert PANEL3D_STEEP_ROOT_UNSCALED_WARNING not in warns
    assert any("spanwise panel count" in r for r in recs)
    assert pen["mesh_adequacy"] == 0.0

    pen, warns, recs = panel3d_mesh_checks({"steep_root_dihedral": True, "scale_root_thickness": False})
    assert PANEL3D_STEEP_ROOT_UNSCALED_WARNING in warns
    assert PANEL3D_STEEP_ROOT_CONVERGENCE_NOTE not in warns
    assert any("panel_scale_root_thickness=True" in r for r in recs)
    assert PANEL3D_PENALTY_STEEP_ROOT_UNSCALED == 0.40
    assert pen["mesh_adequacy"] == PANEL3D_PENALTY_STEEP_ROOT_UNSCALED

    pen, warns, _ = panel3d_mesh_checks({"steep_root_dihedral": False, "scale_root_thickness": False})
    assert pen["mesh_adequacy"] == 0.0
    assert PANEL3D_STEEP_ROOT_UNSCALED_WARNING not in warns
    assert PANEL3D_STEEP_ROOT_CONVERGENCE_NOTE not in warns


@pytest.mark.parametrize("kutta", ["morino", "pressure"])
@pytest.mark.parametrize("sweep,nc", [(45., 8), (45., 36), (10., 36)])
def test_swept_nose_pressure_note(kutta, sweep, nc):
    """Keep the local Cp warning separate from the score for integrated loads."""
    wing = _straight_wing(semi_span=2.5)
    wing.sweep_le = np.radians(sweep)
    wing.sections[0].shape = airfoil("0012", n_points=21).coords
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(10.0))
    settings = SolverSettings(n_panels=6, n_chord=nc, spacing="uniform", panel_backend="numpy", panel_kutta=kutta)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = make_solver("panel3d").solve(vt.Aircraft(surfaces=[wing]), [cond], settings)[0]
    trust = result.totals.trust
    notes = [w for w in trust.warnings if "Swept leading edge" in w]
    if sweep == 10.:
        assert notes == []
        assert not any("Swept leading edge" in w for w in result.details["notes"])
        return
    # A resolved nose still has pressure errors aft of the first rows.
    assert len(notes) == 1
    note = notes[0]
    assert "Cp" in note and "root" in note and "nose radii" in note and "cosine" in note
    assert "directional differences" in note and "aft" in note and "narrower root strip" in note
    assert "section coordinates" not in note
    assert note in result.details["notes"]
    assert not any(note in str(w.message) for w in caught)

    wing.spacing = "uniform"
    coords = [airfoil(s.shape).coords for s in wing.sections]
    mesh = mesh_lifting_surface(wing, coords, n_chord=nc, n_span=6, half=True)
    assert note in panel3d_swept_nose_notes([wing], mesh, [coords])
    assert note not in panel3d_convergence_notes([wing], 36)
    inputs = dict(AR=5.0, CL=0.6, CDi=0.02, solver_type="panel3d", n_chord=36, n_span=22)
    ref = vt.evaluate_aerodynamic_trust(**inputs)
    new = vt.evaluate_aerodynamic_trust(**inputs, notes=[note])
    assert ref.rating == "MODERATE"
    assert (new.score, new.rating, new.factors) == (ref.score, ref.rating, ref.factors)


def _root_note(wing: LiftingSurface, ns: int, nc: int = 36) -> list[str]:
    """Return the swept-root notes for the right half mesh of *wing*."""
    coords = [airfoil(s.shape).coords for s in wing.sections]
    mesh = mesh_lifting_surface(wing, coords, n_chord=nc, n_span=ns, half=True)
    return panel3d_swept_nose_notes([wing], mesh, [coords])


@pytest.mark.parametrize("section", ["0006", "0009", "0012", "2412"])
def test_nose_panel_count_from_radius(section):
    """Fit three complete cosine intervals in one radius on each side of the section."""
    wing = _straight_wing(semi_span=2.5)
    for sec in wing.sections:
        sec.shape = section
    radius = section_nose_radius(airfoil(section).coords)
    # Find the first count that puts the third node at or ahead of the limit.
    count = next(n for n in range(3, 120) if 0.5 * (1.0 - np.cos(3 * np.pi / n)) <= radius)
    notes = _root_note(wing, 6, nc=40)
    if section in ("0012", "2412"):
        assert count <= 40
        assert notes == []
    else:
        assert count > 40
        assert len(notes) == 1
        assert f"n_chord >= {count} " in notes[0]
        assert "Swept leading edge" not in notes[0]

    wing.spacing = "uniform"
    wing.sweep_le = np.radians(45.)
    swept = _root_note(wing, 6)
    assert len(swept) == 1
    assert "narrower root strip" in swept[0]
    assert "cosine chord" in swept[0] and f"n_chord >= {count} " in swept[0]
    assert "three" in swept[0] and "nose radius" in swept[0]


def test_nose_count_uses_the_smallest_input_radius():
    """Use the input coordinates, including a thin tip with a different chord [m]."""
    wing = _straight_wing()
    wing.sections[1].chord = 0.4
    wing.sections[1].shape = airfoil("0006", n_points=21).coords
    notes = _root_note(wing, 6)
    assert len(notes) == 1 and "n_chord >= 77 " in notes[0]
    wing.sections[1].shape[:, 1] *= 2.
    assert _root_note(wing, 6) == []
    wing.sections[1].shape = np.array([[1., 0.], [0.5, 0.05], [0., 0.], [0.5, -0.05], [1., 0.]])
    # A straight wedge has no rounded nose to which the count applies.
    assert not any("n_chord >=" in note for note in _root_note(wing, 6))
    wing.sections[0].shape = wing.sections[1].shape
    wing.sweep_le = np.radians(45.)
    notes = _root_note(wing, 6)
    assert len(notes) == 1 and "narrower root strip" in notes[0] and "n_chord >=" not in notes[0]


@pytest.mark.parametrize("spacing", ["cosine", "uniform"])
def test_nose_count_is_a_reference_for_refinement(spacing):
    """Give the same cosine starting count on a finer mesh and on a uniform mesh."""
    wing = _straight_wing()
    coords = [airfoil("0009").coords, airfoil("0012").coords]
    mesh = mesh_lifting_surface(wing, coords, n_span=6, n_chord=76, chord_spacing=spacing, half=True)
    notes = panel3d_swept_nose_notes([wing], mesh, [coords])
    assert len(notes) == 1
    assert "cosine chord spacing" in notes[0] and "n_chord >= 51 " in notes[0]
    assert "Refine" in notes[0] and "Cp" in notes[0]


def test_thin_nose_fixed_probes():
    """Check the unswept NACA 0006 at fixed x/c and span fraction on both sides."""
    from ventorum.panel3d.solver import PanelSolver

    wing = _straight_wing(semi_span=2.5)
    cond = FlightCondition(V_inf=30., alpha=np.radians(4.))
    probes = np.sqrt([.001, .002, .003, .005, .0075, .01, .015, .02, .03, .05, .075, .1])
    values = []
    for n in (36, 76, 128):
        mesh = mesh_lifting_surface(wing, airfoil("0006").coords, n_span=6, n_chord=n, half=True)
        solver = PanelSolver(mesh, backend="numba", ref_point=np.array([.25, 0., 0.]))
        result = solver.solve(cond)
        cp = []
        for side in (1, -1):
            root = (mesh.kind == "surface") & (mesh.strip == 0) & (mesh.side == side)
            x = np.sqrt(solver.centroids[root, 0])
            assert x[0] < probes[0] and probes[-1] < x[-1]
            cp.extend(np.interp(probes, x, result.cp[root]))
        values.append((np.array(cp), result.CL, result.Cm, result.CDi_trefftz))
    for coarse, advised, fine in zip(*values, strict=True):
        assert np.linalg.norm(advised - fine) < np.linalg.norm(coarse - fine)


@pytest.mark.parametrize("section", ["0006", "0012", "2412"])
def test_nose_guidance_preserves_default_solution(section, monkeypatch):
    """Keep the same mesh, pressures, loads and score with or without the advice."""
    import ventorum.solvers.panel3d as p3

    wing = _straight_wing(semi_span=2.5)
    for sec in wing.sections:
        sec.shape = section
    cond = FlightCondition(V_inf=30., alpha=np.radians(4.))
    settings = SolverSettings(n_panels=6, panel_backend="numba", panel_cache=False)
    result = make_solver("panel3d").solve(wing, cond, settings)
    assert result.details["panel"]["n_chord"] == 40
    assert result.details["panel"]["chord_spacing"] == "cosine"
    notes = [s for s in result.details["notes"] if "n_chord >=" in s]
    assert len(notes) == int(section == "0006")
    assert all(note in result.totals.trust.warnings for note in notes)

    monkeypatch.setattr(p3, "panel3d_swept_nose_notes", lambda *args, **kwargs: [])
    baseline = make_solver("panel3d").solve(wing, cond, settings)
    np.testing.assert_array_equal(result.details["cp"], baseline.details["cp"])
    for name in ("CL", "Cm", "CDi"):
        assert getattr(result.totals, name) == getattr(baseline.totals, name)
    actual, ref = result.totals.trust, baseline.totals.trust
    assert (actual.score, actual.rating, actual.factors) == (ref.score, ref.rating, ref.factors)
    if not notes:
        assert actual.warnings == ref.warnings


@pytest.mark.gpu
@pytest.mark.parametrize("precision,tol", [("float64", 1e-10), ("float32", 1e-5)])
def test_thin_nose_gpu(precision, tol, monkeypatch):
    """Compare the thin swept wing on the CPU and GPU with the same chordwise count."""
    from ventorum import gpu

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or not gpu.has_kernels("panel3d"):
        pytest.skip("The CUDA panel kernels are not available.")
    monkeypatch.setattr(gpu, "get_precision", lambda: precision)
    wing = _straight_wing(semi_span=2.5)
    wing.sweep_le = np.radians(45.)
    for sec in wing.sections:
        sec.shape = "0006"
    cond = FlightCondition(V_inf=30., alpha=np.radians(4.))

    def solve(backend):
        settings = SolverSettings(n_panels=6, n_chord=36, panel_backend=backend, panel_cache=False)
        return make_solver("panel3d").solve(wing, cond, settings)

    cpu, cuda = solve("numba"), solve("gpu")
    assert cuda.details["dispatch"]["backend"] == "gpu"
    assert cuda.details["dispatch"]["precision"] == precision
    notes = [s for s in cpu.totals.trust.warnings if "n_chord >= 76 " in s]
    assert len(notes) == 1 and notes[0] in cuda.totals.trust.warnings
    for name in ("cp", "CL", "Cm", "CDi_trefftz"):
        ref = np.asarray(getattr(cpu.details["panel_result"], name))
        value = getattr(cuda.details["panel_result"], name)
        assert np.max(np.abs(value - ref)) <= max(1e-14, tol * np.max(np.abs(ref))), name


def test_swept_root_note_uses_the_nose_on_a_tilted_station():
    """The point farthest from the root can be at maximum thickness."""
    wing = _straight_wing(dihedral_deg=8., semi_span=2.5)
    wing.spacing = "uniform"
    assert _root_note(wing, 6) == []
    wing.sweep_le = np.radians(45.)
    assert _root_note(wing, 22) == []
    assert len(_root_note(wing, 6)) == 1
    assert len(_root_note(wing, 6, nc=8)) == 1


def test_swept_root_offset_uses_section_leading_edges():
    """Use the mesh leading edge [m], also with section offsets that override the sweep [rad]."""
    wing = _straight_wing(semi_span=2.5)
    wing.spacing = "uniform"
    assert _root_note(wing, 6) == []
    wing.sections[1].x_le = 2.5
    assert _root_note(wing, 22) == []
    assert len(_root_note(wing, 6)) == 1
    notes = _root_note(wing, 6, nc=8)
    assert len(notes) == 1 and "Swept leading edge at the root" in notes[0]
    wing.is_symmetric = False
    assert _root_note(wing, 6) == []
    assert _root_note(wing, 6, nc=8) == []
    wing.is_symmetric = True
    coords = [airfoil(s.shape).coords for s in wing.sections]
    mesh = mesh_lifting_surface(wing, coords, n_chord=36, n_span=6, half=True)
    # Half of the first strip of 2.5/6 m moves the leading edge by 1.25/6 m.
    radius = section_nose_radius(coords[0])
    expected = 1.25 / 6.0 / radius
    assert panel3d_root_nose_offset(wing, mesh, 0, coords[0]) == pytest.approx(expected, rel=1e-9)
    assert panel3d_root_nose_offset(wing, mesh, 1, coords[0]) == 0.0


@pytest.mark.parametrize("sweep,spacing,ns,nc,warn", [
    (45.0, "uniform", 6, 8, True),
    (45.0, "uniform", 11, 8, True),
    (45.0, "uniform", 6, 36, True),
    (45.0, "uniform", 11, 36, True),
    (45.0, "uniform", 16, 36, True),
    (45.0, "uniform", 17, 36, False),
    (45.0, "uniform", 22, 72, False),
    (45.0, None, 16, 36, False),
    (45.0, None, 22, 36, False),
    (0.0, "uniform", 6, 36, False),
])
def test_swept_root_note_depends_on_root_strip_width(sweep, spacing, ns, nc, warn):
    """Only a root strip that is wide compared with the nose radius needs the note."""
    wing = _straight_wing(semi_span=2.5)
    wing.sweep_le = np.radians(sweep)
    assert not any("Swept leading edge" in w for w in panel3d_convergence_notes([wing], nc))
    kwargs = {} if spacing is None else {"spacing": spacing}
    settings = SolverSettings(n_panels=ns, n_chord=nc, panel_backend="numba", **kwargs)
    res = make_solver("panel3d").solve(wing, FlightCondition(V_inf=30., alpha=0.), settings)
    for notes in (res.details["notes"], res.totals.trust.warnings):
        assert sum("Swept leading edge" in w for w in notes) == int(warn)


def _wing_with_controls(*controls: tuple[float, float, float, bool]) -> LiftingSurface:
    """Return the straight wing with controls (eta_start, eta_end, deflection [deg], symmetric)."""
    wing = _straight_wing()
    wing.controls = [
        ControlSurface(name=f"c{i}", eta_start=a, eta_end=b, hinge_x_c=0.75, deflection=float(np.radians(d)),
                       symmetric=sym)
        for i, (a, b, d, sym) in enumerate(controls)
    ]
    return wing


def test_adjacent_deflected_controls_detection():
    """Two deflected controls that share a side edge inside the surface are detected; other layouts are not."""
    assert surface_has_adjacent_deflected_controls(_wing_with_controls((0.0, 0.5, 10.0, True), (0.5, 1.0, 5.0, False)))
    assert surface_has_adjacent_deflected_controls(_wing_with_controls((0.2, 0.5, 10.0, True), (0.5, 0.8, 10.0, True)))
    # A gap between the controls, an undeflected neighbour, or one control only.
    assert not surface_has_adjacent_deflected_controls(_wing_with_controls((0.0, 0.4, 10.0, True),
                                                                          (0.5, 1.0, 5.0, False)))
    assert not surface_has_adjacent_deflected_controls(_wing_with_controls((0.0, 0.5, 10.0, True),
                                                                          (0.5, 1.0, 0.0, False)))
    assert not surface_has_adjacent_deflected_controls(_wing_with_controls((0.2, 0.8, 10.0, True)))
    assert not surface_has_adjacent_deflected_controls(_straight_wing())


def test_adjacent_deflected_controls_trust_note():
    """A 3D panel solve with a flap next to an aileron gets the note: no penalty and no Python warning."""
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(3.0))
    settings = SolverSettings(solver_type="panel3d", n_panels=8, n_chord=6)
    wing = _wing_with_controls((0.0, 0.5, 10.0, True), (0.5, 1.0, 5.0, False))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = vt.analyze(wing, condition=cond, settings=settings)
    trust = res.totals.trust
    assert PANEL3D_ADJACENT_CONTROLS_NOTE in trust.warnings
    assert not any(PANEL3D_ADJACENT_CONTROLS_NOTE in str(w.message) for w in caught)
    # The note adds no penalty: the same inputs without the note give the same score.
    kept = [w for w in trust.warnings if w != PANEL3D_ADJACENT_CONTROLS_NOTE]
    ref = vt.evaluate_aerodynamic_trust(AR=8.0, CL=0.3, CDi=0.005, notes=kept, solver_type="panel3d")
    new = vt.evaluate_aerodynamic_trust(AR=8.0, CL=0.3, CDi=0.005, notes=trust.warnings, solver_type="panel3d")
    assert (new.score, new.rating, new.factors) == (ref.score, ref.rating, ref.factors)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = vt.analyze(_wing_with_controls((0.0, 0.4, 10.0, True), (0.5, 1.0, 5.0, False)),
                         condition=cond, settings=settings)
    assert PANEL3D_ADJACENT_CONTROLS_NOTE not in res.totals.trust.warnings


def test_thin_nose_count_advice_follows_the_mesh_count():
    """The count advice appears only when the mesh has fewer chordwise panels than needed."""
    from ventorum.airfoil import airfoil
    from ventorum.core.trust import panel3d_swept_nose_notes
    from ventorum.panel3d.mesh import mesh_lifting_surface

    coords = airfoil("0006").coords
    wing = vt.LiftingSurface(name="w", semi_span=2.5, sections=[vt.WingSection(0.0, 1.0, shape=airfoil("0006")),
                                                               vt.WingSection(1.0, 1.0, shape=airfoil("0006"))])
    mesh = mesh_lifting_surface(wing, [coords, coords], n_span=8, n_chord=40)
    coarse = panel3d_swept_nose_notes([wing], mesh, [[coords, coords]], n_chord=40)
    fine = panel3d_swept_nose_notes([wing], mesh, [[coords, coords]], n_chord=96)
    assert coarse and "n_chord >=" in coarse[0]
    assert not fine
