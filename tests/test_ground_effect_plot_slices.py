# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Check the slices of the ground-effect derivative plots with known data."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from ventorum.core.datatypes import SolverResult
from ventorum.ground_effect.plotting import _slice_derivatives, plot_pitch_stability, plot_roll_effect
from ventorum.ground_effect.state import GroundEffectCondition, GroundEffectResult
from ventorum.ground_effect.sweep import GroundEffectSweepResult


def _sweep(height_ref="ref", n_heights=3, *, with_shape=True):
    """Make linear coefficients at known pivot heights [m]."""
    heights = np.arange(1.0, n_heights + 1.0)
    alphas = np.array([0.0, 4.0, 8.0])
    phis = np.array([-4.0, 0.0, 4.0])
    h, a, p = np.meshgrid(heights, alphas, phis, indexing="ij")
    pivot = h if height_ref == "ref" else h + 0.015 * a + 0.02 * np.abs(p)
    cl = (2.0 + 0.1 * p) * np.radians(a) - (0.3 + 0.02 * p) * pivot
    cm = -(0.5 + 0.03 * p) * np.radians(a) + (0.12 + 0.01 * p) * pivot
    roll = -(0.01 + 0.002 * a) * p + (0.03 + 0.001 * a) * pivot
    sweep = GroundEffectSweepResult(
        heights=heights, alphas_deg=alphas, phis_deg=phis,
        CL=cl, Cm=cm, Cl=roll,
        Cn=roll * 0.1, CY=roll * 0.2, h_min=h.copy(),
        c_ref=2.0, height_ref=height_ref, h_ref_grid=pivot,
    )
    if with_shape:
        sweep.grid_shape = h.shape
    return sweep


def test_pitch_slice_keeps_the_solver_flags_of_the_selected_bank():
    sweep = _sweep()
    sweep.results = [
        GroundEffectResult(GroundEffectCondition(), solver_result=SolverResult()) for _ in range(sweep.CL.size)
    ]
    sweep.result_at(1, 1, 2).solver_result.converged = False
    assert "9 of 9 grid points" in sweep.compute_stability_derivatives()["note"]
    note = _slice_derivatives(sweep, phi_idx=2)["note"]
    assert "4 of 9 grid points" in note
    assert "Grid summary at bank 4 deg" in note


@pytest.mark.parametrize("plot", [plot_pitch_stability, plot_roll_effect])
def test_plot_uses_the_axes_when_grid_shape_is_omitted(plot):
    sweep = _sweep("min", with_shape=False)
    sweep.results = [
        GroundEffectResult(GroundEffectCondition(), solver_result=SolverResult()) for _ in range(sweep.CL.size)
    ]
    fig = plot(sweep)
    try:
        expected = 0.25 if plot is plot_pitch_stability else 0.018
        np.testing.assert_allclose(fig.axes[1].lines[0].get_ydata(), expected)
    finally:
        plt.close(fig)
    sweep.results[13] = None
    assert "4 of 9 grid points" in _slice_derivatives(sweep, phi_idx=1)["note"]


def test_plot_rejects_an_incomplete_list_of_solver_records():
    sweep = _sweep()
    sweep.results = [None] * (sweep.CL.size - 1)
    with pytest.raises(ValueError, match="Expected 27 solver records.*got 26"):
        _slice_derivatives(sweep, phi_idx=1)


def test_grid_height_statement_applies_to_pitch_fits():
    note = _sweep("min").compute_stability_derivatives()["note"]
    assert "The pitch line fits hold the grid height fixed." in note


@pytest.mark.parametrize("height_ref", ["ref", "min"])
@pytest.mark.parametrize("phi_deg, selected_phi", [(0.0, 0.0), (4.0, 4.0), (3.0, 4.0)])
def test_pitch_panels_use_selected_bank(height_ref, phi_deg, selected_phi):
    sweep = _sweep(height_ref)
    original = sweep.CL.copy()
    fig = plot_pitch_stability(sweep, phi_deg=phi_deg)
    try:
        assert f"\\phi = {selected_phi:.1f}^\\circ" in fig.texts[0].get_text()
        p_idx = int(np.argmin(np.abs(sweep.phis_deg - phi_deg)))
        for hi in range(len(sweep.heights)):
            np.testing.assert_allclose(fig.axes[0].lines[hi].get_ydata(), sweep.Cm[hi, :, p_idx])
        xa = (0.5 + 0.03 * selected_phi) / (2.0 + 0.1 * selected_phi)
        xh = (0.12 + 0.01 * selected_phi) / (0.3 + 0.02 * selected_phi)
        np.testing.assert_allclose(fig.axes[1].lines[0].get_ydata(), xa)
        np.testing.assert_allclose(fig.axes[1].lines[1].get_ydata(), xh)
        np.testing.assert_allclose(fig.axes[2].lines[0].get_ydata(), xa - xh)
        assert "stable if" not in fig.axes[2].get_title().lower()
        assert "trim" in fig.axes[2].get_title().lower()
        np.testing.assert_array_equal(fig.axes[1].lines[0].get_xdata(), sweep.heights / sweep.c_ref)
        np.testing.assert_array_equal(sweep.CL, original)
    finally:
        plt.close(fig)


@pytest.mark.parametrize("phi_deg", [4.0, 3.0])
def test_pitch_single_height_fallback_uses_selected_bank(phi_deg):
    sweep = _sweep(n_heights=1)
    fig = plot_pitch_stability(sweep, phi_deg=phi_deg)
    try:
        np.testing.assert_allclose(fig.axes[1].lines[0].get_ydata(), (0.5 + 0.03 * 4) / (2 + 0.1 * 4))
    finally:
        plt.close(fig)


def test_single_height_roll_slice_needs_no_pitch_data():
    sweep = _sweep(n_heights=1)
    sweep.CL = sweep.Cm = np.empty(0)
    result = _slice_derivatives(sweep, alpha_idx=1)
    # The roll moment slope is negative. The plot shows its negative as stiffness.
    np.testing.assert_allclose(result["Cl_phi_deg"], -0.018)


@pytest.mark.parametrize("height_ref", ["ref", "min"])
@pytest.mark.parametrize("alpha_deg, selected_alpha", [(None, 4.0), (8.0, 8.0), (7.0, 8.0)])
def test_roll_panels_use_selected_alpha(height_ref, alpha_deg, selected_alpha):
    sweep = _sweep(height_ref)
    original = sweep.h_ref_grid.copy()
    fig = plot_roll_effect(sweep, alpha_deg=alpha_deg)
    try:
        a_idx = int(np.argmin(np.abs(sweep.alphas_deg - selected_alpha)))
        for hi in range(len(sweep.heights)):
            np.testing.assert_allclose(fig.axes[0].lines[hi].get_ydata(), sweep.Cl[hi, a_idx, :])
            np.testing.assert_allclose(fig.axes[2].lines[hi].get_ydata(), sweep.Cn[hi, a_idx, :])
        np.testing.assert_allclose(fig.axes[1].lines[0].get_ydata(), 0.01 + 0.002 * selected_alpha)
        np.testing.assert_array_equal(fig.axes[1].lines[0].get_xdata(), sweep.heights / sweep.c_ref)
        np.testing.assert_array_equal(sweep.h_ref_grid, original)
    finally:
        plt.close(fig)
