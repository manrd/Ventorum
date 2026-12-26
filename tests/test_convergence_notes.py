# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Trust notes and warnings of the measured mesh-convergence limits.

Each note or warning has one case that gives it and one case that does not.
The notes do not change the score: the score, the rating and the penalty
factors stay the same with and without them.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum.core import trust as T
from ventorum.reference.analytic import wing_sections_elliptic

JUNCTION = "Joined surfaces with a fold"
ROOT = "Root dihedral (fold of"
KINK = "Lifting line at a winglet kink"
TIP = "Finite tip chord"
RATES = "Body rates: the near-field lateral values"
EDGE = "Tip edge suction in the lateral rate derivatives"
TERMS = "Fourier lifting line with"
BIAS = "Chordwise bias of the panel method"
GULL = "Dihedral break of"


def _wing(semi_span=4.0, chord=1.0, dihedral_deg=0.0, sections=None, name="wing"):
    secs = sections or [vt.WingSection(y_frac=0.0, chord=chord), vt.WingSection(y_frac=1.0, chord=chord)]
    return vt.LiftingSurface(name=name, semi_span=semi_span, sections=secs, dihedral=math.radians(dihedral_deg))


def _winglet_aircraft():
    wing = _wing()
    tip = vt.LiftingSurface(
        name="winglet", semi_span=0.8, sections=[vt.WingSection(y_frac=0.0, chord=1.0),
                                                 vt.WingSection(y_frac=1.0, chord=0.5)],
        dihedral=math.radians(90.0), position=np.array([0.0, 4.0, 0.0]), is_symmetric=False)
    return vt.Aircraft(surfaces=[wing, tip, tip.mirrored()])


def _elliptic_wing():
    return _wing(sections=wing_sections_elliptic(1.0, n_sections=41))


def _gull_wing():
    z1 = 1.4 * math.tan(math.radians(20.0))
    z2 = z1 + 2.6 * math.tan(math.radians(-5.0))
    secs = [vt.WingSection(y_frac=0.0, chord=1.0, z_le=0.0), vt.WingSection(y_frac=0.35, chord=1.0, z_le=z1),
            vt.WingSection(y_frac=1.0, chord=1.0, z_le=z2)]
    return _wing(sections=secs)


def _solve(geometry, solver, n_panels=12, **cond):
    ac = geometry if isinstance(geometry, vt.Aircraft) else vt.Aircraft(surfaces=[geometry])
    fc = vt.FlightCondition(V_inf=40.0, alpha=math.radians(4.0), **cond)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return vt.analyze(ac, fc, vt.SolverSettings(solver_type=solver, n_panels=n_panels))


def _has(result, prefix):
    return any(w.startswith(prefix) for w in result.totals.trust.warnings)


def _assert_score_unchanged(result, prefixes):
    """The trust score without the new notes equals the score of the result."""
    tr = result.totals.trust
    kept = [w for w in tr.warnings if not any(w.startswith(p) for p in prefixes)]
    assert len(kept) < len(tr.warnings)
    ref = T.evaluate_aerodynamic_trust(AR=8.0, CL=0.3, CDi=0.005, notes=kept, solver_type=result.solver_type)
    new = T.evaluate_aerodynamic_trust(AR=8.0, CL=0.3, CDi=0.005, notes=tr.warnings, solver_type=result.solver_type)
    assert (new.score, new.rating, new.factors) == (ref.score, ref.rating, ref.factors)


def test_vlm_winglet_junction_note():
    res = _solve(_winglet_aircraft(), "vlm")
    assert _has(res, JUNCTION)
    text = next(w for w in res.totals.trust.warnings if w.startswith(JUNCTION))
    assert "More chordwise panels make the step smaller" in text and "CY_farfield" in text
    assert not _has(res, KINK)
    _assert_score_unchanged(res, (JUNCTION,))
    assert not _has(_solve(_wing(), "vlm"), JUNCTION)


def _folded_wing(fold_deg, n_panels, spacing="cosine"):
    """Return a wing with a semi-span of 3 m and tips of 1 m at a fold. Each part has *n_panels* strips."""
    ends = [vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)]
    wing = vt.LiftingSurface(name="wing", semi_span=3.0, sections=ends, n_panels=n_panels, spacing=spacing)
    tip = vt.LiftingSurface(name="tip", semi_span=1.0, sections=ends, n_panels=n_panels, spacing=spacing,
                            dihedral=math.radians(fold_deg), position=np.array([0.0, 3.0, 0.0]), is_symmetric=False)
    return vt.Aircraft(surfaces=[wing, tip, tip.mirrored()], S_ref=6.0, b_ref=6.0, c_ref=1.0)


def _solve_folded(aircraft, solver="vlm", n_chord=None, **cond):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return vt.analyze(aircraft, vt.FlightCondition(V_inf=30.0, alpha=math.radians(5.0), **cond),
                          vt.SolverSettings(solver_type=solver, n_chord=n_chord))


def test_the_lift_at_a_fold_changes_with_the_logarithm_of_the_strip_width():
    """The corner of the bound vortex gives the step, and more chordwise panels make it smaller."""
    fold, steps = math.radians(40.0), []
    for n_chord, tolerance in ((1, 0.1), (4, 0.2)):
        results = [_solve_folded(_folded_wing(40.0, n), n_chord=n_chord) for n in (24, 48)]
        lattice = results[1].details["lattice"]
        at_joint = np.any(lattice.strip_joint >= 0, axis=1)
        gamma = np.asarray(results[1].details["gamma"]).reshape(-1, n_chord)[at_joint] / 30.0
        widths = [r.details["lattice"].width[np.any(r.details["lattice"].strip_joint >= 0, axis=1)].min() for r in results]
        normal = math.tan(0.5 * fold) / (4.0 * math.pi) * np.mean(np.sum(gamma**2, axis=1)) * math.log(widths[0] / widths[1])
        steps.append(results[1].totals.CL - results[0].totals.CL)
        # Two folds, and at each one the normal forces of the wing and of the tip.
        assert steps[-1] == pytest.approx(2.0 / 3.0 * normal * (1.0 + math.cos(fold)), rel=tolerance)
    assert steps[1] < 0.5 * steps[0]


def test_the_side_force_of_winglets_needs_chordwise_panels_not_more_strips():
    ratio = {}
    for n_panels, n_chord in ((16, 1), (32, 1), (16, 8)):
        totals = _solve_folded(_folded_wing(90.0, n_panels), n_chord=n_chord, beta=math.radians(5.0)).totals
        ratio[n_panels, n_chord] = totals.CY / totals.CY_farfield
    assert ratio[32, 1] > ratio[16, 1] > 1.1
    assert ratio[16, 8] == pytest.approx(1.0, abs=0.03)


def test_the_induced_drag_of_the_lifting_line_at_a_winglet_converges_for_all_spacings():
    """The largest difference between the spacings is 1.0 % with 20 strips on each part and 0.4 % with 80."""
    spread = []
    for n_panels in (20, 80):
        drag = [_solve_folded(_folded_wing(90.0, n_panels, spacing), "linear").totals.CDi
                for spacing in ("half-cosine", "cosine", "uniform")]
        spread.append((max(drag) - min(drag)) / min(drag))
    assert spread[1] < 0.5 * spread[0]
    assert spread[1] < 5e-3


@pytest.mark.parametrize("solver", ["vlm", "linear"])
def test_root_dihedral_note(solver):
    res = _solve(_wing(dihedral_deg=10.0), solver)
    assert _has(res, ROOT)
    assert "fold of 20 deg" in next(w for w in res.totals.trust.warnings if w.startswith(ROOT))
    assert not _has(_solve(_wing(dihedral_deg=2.0), solver), ROOT)
    assert not _has(_solve(_wing(), solver), ROOT)


def test_lifting_line_winglet_kink_warning():
    res = _solve(_winglet_aircraft(), "linear")
    assert _has(res, KINK)
    assert not _has(res, JUNCTION)
    _assert_score_unchanged(res, (KINK,))
    assert not _has(_solve(_wing(), "linear"), KINK)


def test_lifting_line_finite_tip_note():
    res = _solve(_wing(), "linear")
    assert _has(res, TIP)
    assert "tip chord 100 %" in next(w for w in res.totals.trust.warnings if w.startswith(TIP))
    assert not _has(_solve(_elliptic_wing(), "linear", n_panels=20), TIP)
    assert not _has(_solve(_wing(), "vlm"), TIP)


def test_finite_tip_note_gives_the_measured_range_at_equal_lift():
    note = next(w for w in _solve(_wing(), "linear").totals.trust.warnings if w.startswith(TIP))
    assert "equal CL" in note and "1 % at AR 2" in note and "5 % at AR 20 to 30" in note
    assert "1/ln" not in note


def test_body_rate_note():
    res = _solve(_wing(), "vlm", p=0.2)
    assert _has(res, RATES)
    _assert_score_unchanged(res, (RATES,))
    assert not _has(_solve(_wing(), "vlm"), RATES)


@pytest.mark.parametrize("rate", ["p", "r"])
def test_tip_edge_suction_note(rate):
    """A vortex-lattice solve with a roll or yaw rate gets the tip edge suction note, without a penalty."""
    res = _solve(_wing(), "vlm", **{rate: 0.2})
    assert _has(res, EDGE)
    assert "Lamar, NASA TR R-428" in next(w for w in res.totals.trust.warnings if w.startswith(EDGE))
    _assert_score_unchanged(res, (EDGE,))
    # Only a roll or yaw rate on the vortex lattice: no rate, a pitch rate or a lifting line give no note.
    assert not _has(_solve(_wing(), "vlm"), EDGE)
    assert not _has(_solve(_wing(), "vlm", q=0.2), EDGE)
    assert not _has(_solve(_wing(), "linear", **{rate: 0.2}), EDGE)


def test_tip_edge_suction_note_is_no_runtime_warning():
    """The tip edge suction note is a trust note only: the solve issues no RuntimeWarning with it."""
    ac = vt.Aircraft(surfaces=[_wing()])
    fc = vt.FlightCondition(V_inf=40.0, alpha=math.radians(4.0), p=0.2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        vt.analyze(ac, fc, vt.SolverSettings(solver_type="vlm", n_panels=12))
    assert not any(str(w.message).startswith(EDGE) for w in caught)


def test_fourier_notes():
    res = _solve(_wing(), "fourier", n_panels=20)
    assert _has(res, TIP)
    assert not _has(res, TERMS)
    assert not _has(_solve(_elliptic_wing(), "fourier", n_panels=20), TIP)
    # Aspect ratio 25: fewer than 50 terms give the warning, 50 terms do not.
    high = _wing(semi_span=12.5)
    res = _solve(high, "fourier", n_panels=20)
    assert _has(res, TERMS)
    _assert_score_unchanged(res, (TERMS, TIP))
    assert not _has(_solve(high, "fourier", n_panels=50), TERMS)


def test_fourier_terms_rule_limits():
    assert T.fourier_convergence_notes(None, 20.0, 10) == []
    assert T.fourier_convergence_notes(None, 20.5, 49)
    assert T.fourier_convergence_notes(None, 20.5, 50) == []


@pytest.mark.slow
def test_panel3d_notes():
    settings = vt.SolverSettings(solver_type="panel3d", n_panels=6, n_chord=10)
    fc = vt.FlightCondition(V_inf=40.0, alpha=math.radians(4.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        flat = vt.analyze(vt.Aircraft(surfaces=[_wing()]), fc, settings)
        gull = vt.analyze(vt.Aircraft(surfaces=[_gull_wing()]), fc, settings)
    bias = next(w for w in flat.totals.trust.warnings if w.startswith(BIAS))
    assert "with 10 chordwise panels the lift is probably 5.5 to 8.5 % low" in bias
    assert "panel_estimate_mesh_error=True" in bias
    assert not _has(flat, GULL)
    assert _has(gull, GULL) and _has(gull, BIAS)
    _assert_score_unchanged(gull, (GULL, BIAS))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        vt.analyze(vt.Aircraft(surfaces=[_gull_wing()]), fc, settings)
    assert not any(str(w.message).startswith((BIAS, GULL)) for w in rec)
    assert not _has(_solve(_wing(), "vlm"), BIAS)


def test_panel3d_note_function():
    assert T.panel3d_convergence_notes([_wing()], None) == []
    notes = T.panel3d_convergence_notes([_wing()], 40)
    assert len(notes) == 1 and "1.4 to 2.1 % low" in notes[0]
    assert T.surface_dihedral_break_deg(_gull_wing()) == pytest.approx(25.0)
    assert T.surface_dihedral_break_deg(_wing(dihedral_deg=10.0)) == 0.0


def test_fold_angles_of_lattices():
    win = _solve(_winglet_aircraft(), "vlm").details["lattice"]
    folds = T.lattice_fold_angles(win)
    assert folds["junction"] == pytest.approx(90.0)
    assert folds["root"] == pytest.approx(0.0, abs=1e-9)
    dih = _solve(_wing(dihedral_deg=10.0), "vlm").details["lattice"]
    assert T.lattice_fold_angles(dih)["root"] == pytest.approx(20.0)
    assert T.lattice_fold_angles(None) == {"root": 0.0, "junction": 0.0, "interior": 0.0}
    assert T.lattice_tip_chord_ratio(win, 0) is None  # both tips of the wing are joined
    assert T.lattice_tip_chord_ratio(win, 1) == pytest.approx(0.5)


def _runtime_warnings(geometry, solver, n_panels=12, **cond):
    """Return the texts of the run-time warnings of one solve."""
    ac = geometry if isinstance(geometry, vt.Aircraft) else vt.Aircraft(surfaces=[geometry])
    fc = vt.FlightCondition(V_inf=40.0, alpha=math.radians(4.0), **cond)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        vt.analyze(ac, fc, vt.SolverSettings(solver_type=solver, n_panels=n_panels))
    return [str(w.message) for w in rec]


def test_notes_are_not_runtime_warnings_and_warnings_are():
    """The notes stay in the trust score; the two warnings are also run-time warnings."""
    msgs = _runtime_warnings(_wing(dihedral_deg=10.0), "linear", p=0.2)
    assert not any(m.startswith((ROOT, TIP, RATES)) for m in msgs)
    assert not any(m.startswith(JUNCTION) for m in _runtime_warnings(_winglet_aircraft(), "vlm"))
    assert any(m.startswith(KINK) for m in _runtime_warnings(_winglet_aircraft(), "linear"))
    msgs = _runtime_warnings(_wing(semi_span=12.5), "fourier", n_panels=20)
    assert any(m.startswith(TERMS) for m in msgs)
    assert not any(m.startswith(TIP) for m in msgs)
