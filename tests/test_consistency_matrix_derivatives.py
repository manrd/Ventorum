"""Check derivative assembly on coupled surfaces with several controls."""

import numpy as np
import pytest

import ventorum as vt
from consistency_cases import CONFIGURATIONS, LATTICE_SOLVERS, aircraft, condition, settings
from consistency_cases import cpu_float64  # noqa: F401


@pytest.mark.slow
@pytest.mark.parametrize("solver", LATTICE_SOLVERS)
@pytest.mark.parametrize("configuration", ["C2", "C3"])
@pytest.mark.parametrize("height", [None, 2.0])
def test_derivative_matrix_columns_match_separate_tools(solver, configuration, height):
    """Static, rate, control, and height columns retain the same units and axes."""
    ac = aircraft(configuration, "multiple", solver=solver)
    cond, st = condition(height, beta=0.01, phi=0.01), settings(solver)
    groups = ("static", "control", "rate") if height is None else ("static", "control", "rate", "height")
    matrix = vt.derivative_matrix(ac, cond, st, groups=groups, axes="body")
    values = matrix.matrix
    controls = vt.control_derivatives(ac, cond, st, hinge_alpha=False)
    rate = vt.rate_derivatives(ac, cond, st)
    static = vt.static_derivatives(ac, cond, st) if height is None else vt.height_derivatives(ac, cond, st)
    for column in ("alpha", "beta", "p_hat", "q_hat", "r_hat", *[f"delta:{c}" for c in ac.control_names()]):
        index = matrix.columns.index(column)
        for row, name in enumerate(matrix.rows):
            if column.startswith("delta:"):
                expected = getattr(controls.derivatives[column[6:]], name)
            elif column in ("alpha", "beta"):
                expected = static.derivatives[f"{name}_{column}"]
            else:
                expected = rate.derivatives[f"{name}_{column[0]}"]
            # Same finite-difference definitions on fixed meshes: solve round-off only.
            assert values[row, index] == pytest.approx(expected, rel=1e-9, abs=1e-10)
    if height is not None:
        for column, suffix in (("phi", "phi"), ("h_over_c", "h")):
            for row, name in enumerate(matrix.rows):
                expected = static.derivatives[f"{name}_{suffix}"]
                assert values[row, matrix.columns.index(column)] == pytest.approx(expected, rel=1e-9, abs=1e-10)


@pytest.mark.parametrize("configuration", CONFIGURATIONS)
def test_fourier_zero_lateral_load_for_supported_single_wing(configuration):
    """A supported planar single wing has zero lateral load in the Fourier model."""
    if configuration != "C1":
        pytest.skip("Fourier accepts one unswept planar wing only.")
    result = vt.analyze(aircraft(configuration), condition(), settings("fourier"))
    assert result.converged
    np.testing.assert_allclose([result.totals.CY, result.totals.Cl, result.totals.Cn], 0.0, atol=1e-12, rtol=0.0)
