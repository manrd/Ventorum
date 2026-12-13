"""Check the VLM section projection on a non-uniform span mesh."""

from dataclasses import replace

import numpy as np
import pytest

from ventorum import analyze
from ventorum.aero.system import GroundPlane
from ventorum.core.datatypes import (
    Aircraft, ControlSurface, FlightCondition, LiftingSurface, LinearAirfoil, SolverSettings, WingSection,
)
from ventorum.geometry.lattice import build_lattice
from ventorum.solvers.core import assemble_vlm
from ventorum.viscous.alpha_correction import _vlm_section_lines, solve_viscous


def _wing(sweep_deg, polar, tip_chord=1.0):
    """Return a flat wing with the given leading-edge sweep [deg] and tip chord [m]."""
    return LiftingSurface(
        semi_span=1.5,
        sections=[
            WingSection(0.0, 1.0, x_le=0.0, airfoil=polar),
            WingSection(1.0, tip_chord, x_le=1.5 * np.tan(np.radians(sweep_deg)), airfoil=polar),
        ],
    )


@pytest.mark.parametrize("spacing", ["uniform", "cosine"])
@pytest.mark.parametrize("sweep_deg", [0.0, 45.0])
def test_linear_polar_preserves_the_lattice_solution(sweep_deg, spacing):
    """A matching lift law must leave the circulation and loads unchanged."""
    polar = LinearAirfoil(a0=2.0 * np.pi)
    aircraft = Aircraft(
        surfaces=[_wing(sweep_deg, polar)], S_ref=3.0, b_ref=3.0, c_ref=1.0, ref_point=np.array([0.8, 0.0, 0.0]),
    )
    case = FlightCondition(V_inf=30.0, alpha=np.radians(5.0))
    settings = SolverSettings(solver_type="vlm", n_panels=12, n_chord=8, spacing=spacing, chord_spacing="uniform")
    reference = analyze(aircraft, case, settings)
    points = reference.details["lattice"].cp.copy()
    result = solve_viscous(aircraft, case, settings, polar, tol=1e-11)
    assert result.converged
    np.testing.assert_array_equal(result.details["lattice"].cp, points)
    np.testing.assert_allclose(result.details["lift_slope_section"], polar.a0, rtol=1e-12)
    np.testing.assert_allclose(result.details["delta"], 0.0, rtol=0, atol=1e-14)
    np.testing.assert_allclose(result.details["gamma"], reference.details["gamma"], rtol=1e-12, atol=1e-14)
    for name in ("CL", "Cm", "CDi"):
        assert getattr(result.totals, name) == pytest.approx(getattr(reference.totals, name), rel=1e-12, abs=1e-14)


@pytest.mark.parametrize("n_chord", [1, 6])
def test_taper_keeps_the_prescribed_lift_slope(n_chord):
    """Keep the control point offset that sets the section slope [1/rad]."""
    polar = LinearAirfoil(a0=5.7)
    wing = _wing(30.0, polar, tip_chord=0.4)
    settings = SolverSettings(n_panels=8, spacing="cosine", n_chord=n_chord, chord_spacing="cosine")
    case = FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    result = solve_viscous(wing, case, settings, polar, tol=1e-11)
    assert result.converged
    np.testing.assert_allclose(result.details["lift_slope_section"], polar.a0, rtol=1e-12)
    np.testing.assert_allclose(result.details["delta"], 0.0, rtol=0, atol=1e-14)


def test_second_mode_uses_the_control_point_chord_fraction():
    """Recover the two onset turns from the 3D boundary condition on both meshes."""
    wing = _wing(35.0, LinearAirfoil(), tip_chord=0.5)
    polar = LinearAirfoil(Cm0=-0.04)
    case = FlightCondition(V_inf=30.0, alpha=np.radians(5.0))
    settings = SolverSettings(n_panels=8, n_chord=4, spacing="cosine")
    half, full = [
        solve_viscous(wing, case, replace(settings, use_symmetry=sym), polar, decambering="two_variable", tol=1e-11)
        for sym in (True, False)
    ]
    assert half.symmetry_used and not full.symmetry_used
    for result in (half, full):
        assert result.converged and result.iterations == 1
        d = result.details
        assert np.max(np.abs(d["delta2"])) > 0.01
        np.testing.assert_allclose(d["delta"], -d["delta2"] / 4, rtol=1e-12, atol=1e-14)
        lat = d["lattice"]
        matrix, rhs, umap = assemble_vlm(lat, case, None, result.symmetry_used, d["wake_dir"], d["ref_point"])
        panels = umap.unknown_panels
        strip = lat.panel_strip[panels]
        xi = (panels % lat.n_chord + 0.75) / lat.n_chord
        turn = d["delta"][strip] + (xi - 0.5) * d["delta2"][strip]
        expected = rhs + case.V_inf * np.cos(case.alpha) * turn
        np.testing.assert_allclose(matrix @ d["gamma"][panels], expected, rtol=1e-12, atol=1e-14)
    for key in ("delta", "delta2", "gamma", "alpha_eff"):
        np.testing.assert_allclose(half.details[key], full.details[key], rtol=1e-12, atol=1e-14)


def test_flap_and_images_use_the_clean_section_at_the_strip_height():
    """Compare both modes with a flat section and its images (Katz and Plotkin, 2001)."""
    wing = _wing(30.0, LinearAirfoil(), tip_chord=0.5)
    wing.controls = [ControlSurface("flap", 0.0, 1.0, 0.75, np.radians(12.0))]
    lat = build_lattice(Aircraft(surfaces=[wing]), SolverSettings(n_panels=8, spacing="cosine"), n_chord=8)
    ground = GroundPlane(np.array([-np.sin(0.08), 0.0, np.cos(0.08)]), -0.45)
    strips = np.arange(lat.n_strips)
    moment, shift = np.empty(lat.n_strips), np.empty(lat.n_strips)
    points = lat.cp.copy()
    assert np.min(points[:, 2]) < -0.01
    slope, zero, clean = _vlm_section_lines(lat, strips, ground, np.ones_like(strips, dtype=bool), moment, shift)
    np.testing.assert_array_equal(lat.cp, points)
    np.testing.assert_allclose(clean, 0.0, rtol=0, atol=1e-14)

    # The polar and the ground flap reference use the strip quarter-chord height.
    bound = (np.arange(lat.n_chord) + 0.25) / lat.n_chord
    control = (np.arange(lat.n_chord) + 0.75) / lat.n_chord
    for s in strips:
        chord = lat.chord[s]
        q = lat.qc_mid[s] + np.outer((bound - 0.25) * chord, [1.0, 0.0, 0.0])
        image = ground.reflect_points(q)
        x = lat.qc_mid[s, 0] + (control - 0.25) * chord
        dx = x[:, None] - image[:, 0]
        influence = 1 / (x[:, None] - q[:, 0]) - dx / (dx**2 + image[:, 2]**2)
        normal = lat.normal_bc[lat.panel_strip == s]
        flap = np.arctan2(normal[:, 0], normal[:, 2])
        rhs = np.column_stack((np.ones_like(control), flap, control - 0.5))
        gamma = np.linalg.solve(influence / (2 * np.pi), rhs)
        unit, turned, second = gamma.sum(axis=0)
        expected = [2 * unit / chord, -turned / unit, -2 * (bound - 0.25) @ gamma[:, 1] / chord, second / unit]
        np.testing.assert_allclose([slope[s], zero[s], moment[s], shift[s]], expected, rtol=1e-12, atol=1e-14)


@pytest.mark.gpu
def test_swept_section_with_cuda_vortex_kernels(monkeypatch):
    """Compare the coupled solution with NumPy and CUDA vortex kernels."""
    from ventorum.aero import vortex

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available.")
    wing = _wing(35.0, LinearAirfoil(), tip_chord=0.5)
    case = FlightCondition(V_inf=30.0, alpha=np.radians(5.0))
    settings = SolverSettings(n_panels=8, n_chord=4, spacing="cosine")
    polar = LinearAirfoil(Cm0=-0.04)
    monkeypatch.setenv("VENTORUM_TORCH_DEVICE", "cuda")
    old = vortex._kernel_backend
    try:
        vortex.set_kernel_backend("numpy")
        cpu = solve_viscous(wing, case, settings, polar, decambering="two_variable", tol=1e-11)
        vortex.set_kernel_backend("torch")
        gpu = solve_viscous(wing, case, settings, polar, decambering="two_variable", tol=1e-11)
    finally:
        vortex.set_kernel_backend(old)
    assert cpu.converged and gpu.converged
    for key in ("lift_slope_section", "delta", "delta2", "gamma", "alpha_eff"):
        np.testing.assert_allclose(gpu.details[key], cpu.details[key], rtol=1e-12, atol=1e-14)
    for name in ("CL", "Cm", "CDi"):
        assert getattr(gpu.totals, name) == pytest.approx(getattr(cpu.totals, name), rel=1e-12, abs=1e-14)
