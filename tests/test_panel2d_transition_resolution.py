"""Check the station spacing at transition in the viscous panel solver."""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ventorum.airfoil import airfoil
from ventorum.panel2d import vii, viscous
from ventorum.panel2d.viscous import TransitionResolutionWarning
from ventorum.panel2d.viscous_batch import ViscousCase, solve_viscous_batch


def _row(upper, lower, itr=(1, 1), alpha=0.0):
    """Give each side in flow order as pairs of H and ue [-]. Return a converged row."""
    # The omitted stagnation node and the laminar intervals have large jumps.
    h, ue = np.array([*upper[::-1], (np.nan, 0.), *lower]).T
    x = np.r_[np.linspace(1., 0.1, len(upper)), 0., np.linspace(0.1, 1., len(lower))]
    setup = SimpleNamespace(n=len(x), sys=SimpleNamespace(x_over_c=x))
    state = vii.CaseState(np.empty((len(x), 3)), i_s=len(upper), drop=len(upper), itr=list(itr))
    return {"alpha": alpha, "converged": True, **viscous._transition_resolution(setup, state, h, ue)}


def _note(upper, lower, itr=(1, 1)):
    return viscous._transition_resolution_note([_row(upper, lower, itr)])


def test_limits_and_laminar_stations():
    """Allow equality, an increase of H and a side with no transition."""
    side = [(5., 0.25), (3., 0.05), (2., 0.1), (4., 0.1)]
    assert _note(side, side) is None
    assert _note(side, side, (3, 3)) is None
    row = _row(side, side, (3, 1))
    assert np.isnan(row["transition_H_drop"][0]) and np.isnan(row["transition_ue_change"][0])
    assert row["transition_H_drop"][1] == 1. and row["transition_ue_change"][1] == pytest.approx(0.05)


@pytest.mark.parametrize("speed", [0.8, 1.2])
def test_note_identifies_the_side_and_the_interval(speed):
    """Check the transition interval and a later interval on the other side."""
    upper = [(6., 0.1), (4., 1.), (1.5, 1.)]
    lower = [(5., 0.1), (2., 1.), (2., 1.), (2., speed)]
    note = _note(upper, lower)
    assert "1 of 1 angles" in note and "alpha = 0 deg" in note
    assert "upper side H drop 2.5" in note and "lower side Ue/Vinf change 0.2" in note
    assert "x/c" in note and "Cd" in note and "transition_H_drop" in note
    assert "upper" not in _note(upper, lower, (2, 1))
    assert "lower" not in _note(upper, lower, (1, 3))


def test_one_summary_note_for_many_angles():
    """List each affected angle once. Give the largest value of each side and check."""
    small = [(6., 0.1), (4., 1.), (3.5, 1.)]
    rows = [_row([(6., 0.1), (4., 1.), (1.5, 1.)], small, alpha=2.),
            _row([(6., 0.1), (4., 1.), (0.5, 1.)], small, alpha=-1.),
            _row(small, small, alpha=5.)]
    failed = {"alpha": 7., "converged": False, "transition_H_drop": (9., 9.), "transition_ue_change": (9., 9.)}
    note = viscous._transition_resolution_note([*rows, rows[0], failed])
    assert note.count("transition resolution") == 1
    assert "2 of 4 angles" in note and "alpha = -1, 2 deg" in note
    assert "upper side H drop 3.5 (limit 1) at alpha = -1 deg" in note
    assert "lower" not in note and "Ue/Vinf" not in note


def test_package_exports_the_warning_class():
    """Callers can filter the category from the package."""
    import ventorum.panel2d as panel2d

    assert panel2d.TransitionResolutionWarning is TransitionResolutionWarning
    assert "TransitionResolutionWarning" in panel2d.__all__
    assert issubclass(TransitionResolutionWarning, Warning)
    assert not issubclass(TransitionResolutionWarning, UserWarning)


@pytest.mark.slow
def test_resolution_check_preserves_the_solution(monkeypatch):
    """The diagnostic must not change a cold start or a warm start."""
    shape = airfoil("0015")
    with pytest.warns(TransitionResolutionWarning, match="transition resolution") as notes:
        result = viscous.solve_viscous(shape, [0., -2.], 3e6)
    assert result.converged.all()
    assert len(notes) == 1
    assert "2 of 2 angles" in str(notes[0].message) and "alpha = -2, 0 deg" in str(notes[0].message)
    assert "upper side H drop" in str(notes[0].message) and "lower side H drop" in str(notes[0].message)
    assert result.transition_H_drop[0][0] > 1. and result.transition_H_drop[1][1] > 1.
    monkeypatch.setattr(viscous, "_transition_resolution_note", lambda *args: None)
    reference = viscous.solve_viscous(shape, [0., -2.], 3e6)
    assert result.reason == reference.reason
    for key in ("Cl", "Cl_pressure", "Cl_circulation", "Cd", "Cd_friction", "Cd_pressure", "Cm",
                "transition_positions", "separation_flags", "Cp", "ue", "theta", "delta_star", "H", "Cf",
                "coordinates", "converged", "residual", "iterations", "newton_iterations", "linear_solves", "newton_solves",
                "transition_H_drop", "transition_ue_change"):
        assert np.array_equal(getattr(result, key), getattr(reference, key), equal_nan=True), key
    for wake, original in zip(result.wake, reference.wake):
        for key in original:
            assert np.array_equal(wake[key], original[key], equal_nan=True)


def _jumps(result):
    """Locate both transition intervals independently on an uncambered unit section."""
    mid = len(result.H) // 2
    drops, jumps = [], []
    for step, xtr in zip((-1, 1), result.transition_positions):
        nodes = np.arange(len(result.H))[mid::step]
        x = result.coordinates[nodes, 0]
        assert 0. < xtr < 1.
        downstream = nodes[np.searchsorted(x, xtr) - 1:]
        drops.extend(-np.diff(result.H[downstream]))
        jumps.extend(abs(np.diff(result.ue[downstream])))
    return max(drops), max(jumps)


@pytest.mark.slow
def test_both_upper_surface_jumps_fall_below_the_limits():
    """Double the default panel count for a transition near the nose."""
    with pytest.warns(TransitionResolutionWarning, match=r"transition resolution.*upper side H drop.*upper side Ue/Vinf"):
        default = viscous.solve_viscous(airfoil("0015"), 8., 3e6)
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter("always")
        fine = viscous.solve_viscous(airfoil("0015", n_points=321), 8., 3e6)
    assert default.converged and fine.converged
    drop, jump = _jumps(default)
    assert drop > 1. and jump > 0.05
    assert max(default.transition_H_drop) == drop and max(default.transition_ue_change) == jump
    drop, jump = _jumps(fine)
    assert drop < 1. and jump < 0.05
    assert not any("transition resolution" in str(w.message) for w in notes)


@pytest.mark.slow
def test_refinement_clears_the_note_and_reduces_drag_sensitivity():
    """Double the panel count twice for a lower surface transition."""
    with pytest.warns(TransitionResolutionWarning, match="transition resolution.*lower side H drop"):
        coarse = viscous.solve_viscous(airfoil("0015"), -2., 3e6)
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter("always")
        medium = viscous.solve_viscous(airfoil("0015", n_points=321), -2., 3e6)
        fine = viscous.solve_viscous(airfoil("0015", n_points=641), -2., 3e6)
    assert coarse.converged and medium.converged and fine.converged
    drop, jump = _jumps(coarse)
    assert drop > 1. and jump < 0.05
    assert not any("transition resolution" in str(w.message) for w in notes)
    for result in (medium, fine):
        drop, jump = _jumps(result)
        assert drop < 1. and jump < 0.05
    assert abs(fine.Cd - medium.Cd) < abs(medium.Cd - coarse.Cd)


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_batch_warns_once_for_a_repeated_angle(device):
    """The batch checks only the returned solution of each angle."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    case = ViscousCase(airfoil("0015"), -2., 3e6)
    with pytest.warns(TransitionResolutionWarning, match=r"solve_viscous_batch.*transition resolution.*lower") as notes:
        rows = solve_viscous_batch([case, case], device=device)
    assert rows.converged.all()
    assert sum("transition resolution" in str(w.message) for w in notes) == 1
    assert _jumps(rows[0])[0] > 1.
    assert rows.transition_H_drop[0] == rows.transition_H_drop[1] == rows[0].transition_H_drop
    assert max(rows.transition_H_drop[0]) == _jumps(rows[0])[0]


@pytest.mark.slow
def test_flap_and_failed_angle():
    """Report the final deflection only. A failed solve has no station check."""
    shape = airfoil("0015")
    with pytest.warns(TransitionResolutionWarning, match=r"solve_viscous_flapped.*transition resolution.*lower"):
        result = viscous.solve_viscous_flapped(shape, -2., 3e6, x_hinge=0.75, deflection_deg=0., hinge_treatment="none")
    assert result.converged
    with pytest.warns(UserWarning, match="did not converge") as notes:
        failed = viscous.solve_viscous(shape, -2., 3e6, work_budget=1)
    assert not failed.converged
    assert not any("transition resolution" in str(w.message) for w in notes)
    assert np.isnan(failed.transition_H_drop).all() and np.isnan(failed.transition_ue_change).all()


@pytest.mark.slow
def test_normal_wake_can_have_a_large_transition_jump():
    """Keep a numerical spacing warning distinct from the false wake branch warning."""
    shape = airfoil("0012", closed_te=True).repanel(n_panels=160)
    with pytest.warns(TransitionResolutionWarning, match="transition resolution.*upper side H drop") as notes:
        result = viscous.solve_viscous(shape, 2., 1e6)
    assert result.converged
    assert _jumps(result)[0] > 1.
    assert viscous.wake_sawtooth_index(result.wake["theta"]) < 0.05
    assert not any(issubclass(w.category, UserWarning) for w in notes)


@pytest.mark.slow
def test_resolution_and_failure_in_one_sweep():
    """A caller can separate the station note from arithmetic and convergence problems."""
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter("always")
        warnings.simplefilter("error", RuntimeWarning)
        result = viscous.solve_viscous(airfoil("0012").repanel(100), [0., 8.], 1e6, height=0.1)
    assert result.converged.tolist() == [True, False]
    spacing = [str(w.message) for w in notes if w.category is TransitionResolutionWarning]
    assert len(spacing) == 1 and "1 of 2 angles" in spacing[0] and "alpha = 0 deg" in spacing[0] and "lower" in spacing[0]
    assert np.isnan(result.transition_H_drop[1]).all()
    assert any("alpha = 8 deg did not converge" in str(w.message) for w in notes if w.category is UserWarning)


@pytest.mark.slow
def test_sweep_gives_one_summary_warning():
    """A polar sweep gives one spacing warning, and each angle keeps its values in the result."""
    alphas = np.linspace(-4., 15., 20)
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter("always")
        result = viscous.solve_viscous(airfoil("4412"), alphas, 1e6)
    spacing = [str(w.message) for w in notes if w.category is TransitionResolutionWarning]
    assert len(spacing) == 1
    drops = np.array(result.transition_H_drop)
    changes = np.array(result.transition_ue_change)
    hit = result.converged & ((drops > 1.) | (changes > 0.05)).any(axis=1)
    assert hit.any()
    assert f"{hit.sum()} of {len(alphas)} angles" in spacing[0]
    assert f"alpha = {', '.join(f'{a:g}' for a in sorted(alphas[hit]))} deg" in spacing[0]
