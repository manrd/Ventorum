"""Check the static tests at fixed speed in the ground-effect sweep report."""

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.core.datatypes import SolverResult
from ventorum.ground_effect.state import GroundEffectCondition, GroundEffectResult
from ventorum.ground_effect.sweep import GroundEffectSweep, GroundEffectSweepResult


def _grid(a=4.0, b=-1.0, d=-1.0, e=0.125, *, shift=0.0):
    """Set local derivatives per rad and per unit pivot height over chord."""
    heights = np.array([1.0, 2.0, 3.0])
    angles = np.array([-0.125, 0.0, 0.125])
    h, alpha, _ = np.meshgrid(heights / 2, angles, [0.0], indexing="ij")
    pivot = h + shift * alpha
    return GroundEffectSweepResult(
        heights=heights, alphas_deg=np.degrees(angles), phis_deg=np.array([0.0]),
        grid_shape=h.shape, c_ref=2.0, height_ref="te" if shift else "ref",
        h_ref_grid=2 * pivot, CL=a * alpha + b * pivot, Cm=d * alpha + e * pivot,
    )


@pytest.mark.parametrize("shift", [0.0, 0.5])
def test_static_report_uses_local_pivot_slopes(shift):
    sweep = _grid(shift=shift)
    result = sweep.compute_stability_derivatives()
    np.testing.assert_allclose(result["CL_alpha"], 4 - shift)
    np.testing.assert_allclose(result["irodov_margin"], 0.125)
    note = result["note"]
    assert "J [1/rad] = -0.5" in note
    assert "F = -0.5" in note
    assert "Cm_alpha [1/rad] = -1" in note
    assert "CL_h = -1" in note
    assert "trim" in note and "damping" in note
    assert "J < 0 at 9" in note and "Cm_alpha < 0 at 9" in note
    assert sweep.to_dict()["derivatives"]["note"] == note


def test_positive_margin_can_have_wrong_determinant_sign():
    result = _grid(b=1, e=-0.125).compute_stability_derivatives()
    np.testing.assert_allclose(result["irodov_margin"], 0.125)
    assert "J [1/rad] = 0.5" in result["note"]
    assert "outside" in result["note"]
    assert "J < 0 at 0" in result["note"]


@pytest.mark.parametrize("kwargs, jacobian, force", [
    (dict(a=0), "-1", "-1"),
    (dict(b=0), "0.5", "0.5"),
    (dict(b=0, e=0), "0", "0"),
    (dict(d=0), "0.5", "unavailable"),
    (dict(d=1e-11), "0.5", "unavailable"),
    (dict(e=0.25), "0", "0"),
    (dict(d=1, e=-0.5), "-1", "1"),
])
def test_singular_slopes_and_boundaries(kwargs, jacobian, force):
    with np.errstate(divide="raise", invalid="raise"):
        result = _grid(**kwargs).compute_stability_derivatives()
    note = result["note"]
    assert f"J [1/rad] = {jacobian}, " in note
    assert f"F = {force}. " in note
    if jacobian == "0":
        assert "boundary" in note
    if "a" in kwargs or "b" in kwargs:
        assert np.isnan(result["irodov_margin"]).all()


def test_no_pivot_data_gives_no_trim_diagnostics():
    sweep = _grid(shift=0.5)
    sweep.h_ref_grid = None
    result = sweep.compute_stability_derivatives()
    assert "J [1/rad] = unavailable" in result["note"]
    assert "F = unavailable" in result["note"]


def test_invalid_centre_is_not_a_valid_state_even_with_finite_neighbours():
    sweep = _grid()
    sweep.CL[1, 1, 0] = np.nan
    result = sweep.compute_stability_derivatives()
    assert "4 of 9" in result["note"]


@pytest.mark.slow
def test_unconverged_nonlinear_grid_gives_no_sign_counts():
    angles = np.radians(np.arange(-15.0, 21.0))
    foil = vt.TabulatedAirfoil(name="test", alpha=angles, Cl_data=1.2 * np.tanh(5 * angles),
                              Cd_data=0.01 + 0.02 * angles**2)
    wing = vt.LiftingSurface(name="wing", semi_span=3.0, sections=[
        vt.WingSection(y, 1.0, airfoil=foil) for y in (0.0, 1.0)
    ])
    settings = vt.SolverSettings(solver_type="nonlinear", n_panels=12, max_iterations=1, tolerance=1e-15)
    with pytest.warns(RuntimeWarning, match="did not converge"):
        sweep = GroundEffectSweep(wing, settings=settings, backend="serial").run_sweep(
            [1.75, 1.8, 1.85], [4.0, 5.0, 6.0], ref_point=[0.2, 0.0, 0.0], compute_strike_limit=False,
        )
    assert np.isfinite(sweep.CL).all() and np.isfinite(sweep.Cm).all()
    assert all(not r.solver_result.converged for r in sweep.results)
    note = sweep.compute_stability_derivatives()["note"]
    assert "Local slopes at 0 of 9 grid points (9 excluded)" in note
    assert "J [1/rad] = unavailable, F = unavailable." in note
    assert all(f"{key} < 0 at" not in note for key in ("J", "Cm_alpha", "CL_h", "F"))


@pytest.mark.parametrize("failure", ["unconverged", "missing", "no_solver"])
@pytest.mark.parametrize("index, remaining", [(4, 4), (0, 6)])
def test_failed_sample_excludes_only_its_difference_stencils(failure, index, remaining):
    sweep = _grid(shift=0.5)
    sweep.results = [
        GroundEffectResult(GroundEffectCondition(), solver_result=SolverResult()) for _ in range(9)
    ]
    before = sweep.compute_stability_derivatives()
    assert "9 of 9 grid points" in before["note"]
    if failure == "missing":
        sweep.results[index] = None
    elif failure == "no_solver":
        sweep.results[index].solver_result = None
    else:
        sweep.results[index].solver_result.converged = False
    after = sweep.compute_stability_derivatives()
    for key, value in before.items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(after[key], value)
    assert f"Local slopes at {remaining} of 9 grid points ({9 - remaining} excluded)" in after["note"]
    for key in ("J", "Cm_alpha", "CL_h", "F"):
        assert f"{key} < 0 at {remaining} of {remaining} " in after["note"]


def test_missing_solver_record_cannot_hide_a_failed_solve():
    """A short record list must raise, not shift the records onto other grid points."""
    sweep = _grid(shift=0.5)
    sweep.results = [
        GroundEffectResult(GroundEffectCondition(), solver_result=SolverResult()) for _ in range(9)
    ]
    sweep.results[4].solver_result.converged = False
    assert "Local slopes at 4 of 9 grid points" in sweep.compute_stability_derivatives()["note"]
    del sweep.results[0]
    with pytest.raises(ValueError, match=r"Expected 9 solver records for grid \(3, 3, 1\), got 8"):
        sweep.compute_stability_derivatives()


def test_extra_solver_record_gives_a_clear_error():
    sweep = _grid(shift=0.5)
    sweep.results = [
        GroundEffectResult(GroundEffectCondition(), solver_result=SolverResult()) for _ in range(10)
    ]
    with pytest.raises(ValueError, match=r"Expected 9 solver records for grid \(3, 3, 1\), got 10"):
        sweep.compute_stability_derivatives()


def test_nonfinite_moment_excludes_the_centre_and_its_neighbours():
    sweep = _grid()
    sweep.Cm[1, 1, 0] = np.nan
    note = sweep.compute_stability_derivatives()["note"]
    assert "Local slopes at 4 of 9 grid points (5 excluded)" in note
    assert "F < 0 at 4 of 4 available points (0 omitted)" in note


def test_grid_summary_identifies_the_bank_and_the_local_trim_check():
    sweep = _grid()
    sweep.phis_deg = np.array([-2.5])
    note = sweep.compute_stability_derivatives()["note"]
    assert "Grid summary at bank -2.5 deg" in note
    assert "F < 0 at 9 of 9 available points (0 omitted)" in note
    assert "verified" in note and "trim" in note and "speed and controls fixed" in note
    assert "ventorum.height_derivatives" in note and "four local partials" in note
    assert "does not verify trim or damping" in note


def test_off_trim_lift_slope_holds_the_local_moment_fixed():
    heights = np.array([0.5, 1.0, 1.5])
    angles = np.array([-0.03125, 0.0, 0.03125])
    h, alpha, _ = np.meshgrid(heights, angles, [0.0], indexing="ij")
    sweep = GroundEffectSweepResult(
        heights=heights, alphas_deg=np.degrees(angles), phis_deg=np.array([0.0]), c_ref=1.0,
        CL=4 * alpha * (1 + alpha) - 0.54 * h, Cm=-alpha + h / 8,
    )
    assert np.all(sweep.Cm > 0)
    # At h/c = 1 the zero-moment curve has alpha = 1/8 rad and positive slope.
    alpha_zero_moment = heights[1] / 8
    assert (4 + 8 * alpha_zero_moment) / 8 - 0.54 > 0
    note = sweep.compute_stability_derivatives()["note"]
    assert "Lift along zero moment" not in note
    assert "local lift slope at constant Cm" in note
    assert "zero-moment slope at verified trim with Cm = 0" in note
    assert "F = -0.055625 to -0.024375. " in note
    assert "F < 0 at 9 of 9 available points (0 omitted)" in note


def test_negative_height_and_zero_moment_lift_counts_have_distinct_denominators():
    heights = np.arange(1.0, 5.0)
    angles = np.array([-0.125, 0.0, 0.125])
    # CL_h by row is -2, -1.5, 0, 1. Cm_alpha by column is -1, -0.5, 0.
    # CL_alpha = 1 and Cm_h = 0.75. Add 0.75 or 1.5 to CL_h to get F
    # in the first two columns. F is unavailable in the last column.
    sweep = GroundEffectSweepResult(
        heights=heights, alphas_deg=np.degrees(angles), phis_deg=np.array([0.0]), c_ref=1.0,
        CL=np.array([0.0, -2.0, -3.0, -2.0])[:, None, None] + angles[None, :, None],
        Cm=0.75 * heights[:, None, None] + np.array([0.125, 0.0, 0.0])[None, :, None],
    )
    note = sweep.compute_stability_derivatives()["note"]
    assert "CL_h < 0 at 6 of 12 points" in note  # Three positive and three zero.
    assert "F < 0 at 3 of 8 available points (4 omitted)" in note  # Four positive and one zero.


def test_nonuniform_stability_uses_local_slopes_not_the_line_fit():
    sweep = _grid()
    angle = np.radians(sweep.alphas_deg)
    sweep.Cm += 4 * angle[None, :, None] ** 2
    result = sweep.compute_stability_derivatives()
    np.testing.assert_allclose(result["Cm_alpha"], -1)
    assert "Cm_alpha [1/rad] = -1.5 to -0.5" in result["note"]
    assert "J [1/rad] = -1 to 0" in result["note"]
    assert "J < 0 at 6" in result["note"]


@pytest.mark.gpu
@pytest.mark.slow
def test_trim_determinant_on_cpu_and_gpu():
    """Compare the raw determinant of the same float64 grid on both devices."""
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    wing = vt.LiftingSurface(name="wing", semi_span=1.5, sections=[
        vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0),
    ])
    settings = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=6)
    old_device, old_precision = gpu.get_device(), gpu._precision
    determinants = {}
    try:
        gpu.set_precision("float64")
        for device in ("cpu", "gpu"):
            gpu.set_device(device)
            sweep = GroundEffectSweep(wing, settings=settings).run_sweep(
                [0.4, 0.425, 0.45], [3.0, 4.0, 5.0], [0.0], height_ref="ref",
                ref_point=np.array([0.3, 0.0, 0.0]), compute_strike_limit=False,
            )
            assert all(r.solver_result.details["dispatch"]["device"] == device for r in sweep.results)
            a = np.gradient(sweep.CL[:, :, 0], np.radians(sweep.alphas_deg), axis=1)
            d = np.gradient(sweep.Cm[:, :, 0], np.radians(sweep.alphas_deg), axis=1)
            report = sweep.compute_stability_derivatives()
            jac = determinants[device] = a * report["Cm_h"] - d * report["CL_h"]
            assert f"J [1/rad] = {jac.min():g} to {jac.max():g}" in report["note"]
    finally:
        gpu.set_device(old_device)
        gpu.set_precision(old_precision)
    np.testing.assert_allclose(determinants["cpu"], determinants["gpu"], rtol=1e-12, atol=1e-12)
