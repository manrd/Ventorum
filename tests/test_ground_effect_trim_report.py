"""Check the static tests at fixed speed in the ground-effect sweep report."""

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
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
    assert f"J [1/rad] = {jacobian}" in note
    assert f"F = {force}" in note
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
