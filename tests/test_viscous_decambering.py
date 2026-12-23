"""Two-variable decambering of the steady lattice solvers."""

from dataclasses import replace

import numpy as np
import pytest

from ventorum.aero.loads import compute_loads, strip_onset_speed
from ventorum.aero.polar_table import PolarTable
from ventorum.core.datatypes import (
    Aircraft, ControlSurface, FlightCondition, LiftingSurface, LinearAirfoil, SolverSettings, TabulatedAirfoil, WingSection,
)
from ventorum.core.errors import InputError
from ventorum.geometry.controls import flap_effectiveness, flap_moment_derivative
from ventorum.solvers.core import assemble_vlm
from ventorum.viscous import alpha_correction
from ventorum.viscous.alpha_correction import _MomentLookup, solve_viscous


def _wing():
    return LiftingSurface(semi_span=4.0, sections=[WingSection(y, 1.0) for y in (0, 1)])


def _case(alpha_deg):
    return FlightCondition(V_inf=30.0, alpha=np.radians(alpha_deg))


def _pitch_up_polar():
    a = np.radians(np.arange(-20.0, 41.0))
    stall = np.radians(10.0)
    excess = np.maximum(a - stall, 0.0)
    return TabulatedAirfoil(
        alpha=a, Cl_data=5.8 * np.minimum(a, stall) - 0.35 * excess,
        Cd_data=0.01 + 0.1 * excess, Cm_data=-0.02 + 0.45 * excess,
    )


def _vortex_coefficients(result):
    """Integrate bound circulation [m^2/s] about each strip quarter chord."""
    lat = result.details["lattice"]
    s = lat.panel_strip
    arm = (lat.a + lat.b) / 2 - lat.qc_mid[s]
    x = np.sum(arm * lat.chord_dir[s], axis=1) / lat.chord[s]
    cl = 2 * result.details["gamma"] / (result.condition.V_inf * lat.chord[s])
    return np.bincount(s, cl), np.bincount(s, -cl * x)


def _use_direct_moment(monkeypatch):
    """Keep the original strip equations as a reference for the finite-wing correction."""
    monkeypatch.setattr(alpha_correction, "_section_moment_response", lambda base, D, section: (base, D))


@pytest.fixture(params=["direct", "section"])
def moment_model(request, monkeypatch):
    """Run the balance checks with both the original and the corrected moment rows."""
    if request.param == "direct":
        _use_direct_moment(monkeypatch)
    return request.param


def _check_moment(result, target, *, ratio=1.0, atol=1e-11, rtol=0):
    """Check the actual bound moment and the two sides of the section equation [-]."""
    d = result.details
    cm = ratio * _vortex_coefficients(result)[1]
    np.testing.assert_allclose(cm, d["cm_inviscid"], atol=1e-14, rtol=1e-12)
    np.testing.assert_allclose(d["cm_expected"], target, atol=atol, rtol=rtol)
    np.testing.assert_allclose(d["cm_viscous"], target, atol=atol, rtol=rtol)


def test_tip_correction_stays_bounded_on_refinement(monkeypatch):
    """The original direct target must still expose its failure at the free tip."""
    _use_direct_moment(monkeypatch)
    polar = LinearAirfoil(alpha_L0=np.radians(-2.0), Cm0=-0.10)
    wing = _wing()
    for section in wing.sections:
        section.airfoil = polar
    tip, residuals, totals = [], [], []
    for n in (16, 32, 64):
        with pytest.warns(RuntimeWarning, match="Cl or Cm"):
            result = solve_viscous(wing, _case(4), SolverSettings(n_panels=n, n_chord=8),
                                   polar, decambering="two_variable")
        d = result.details
        assert np.max(abs(d["delta"]) + 0.5 * abs(d["delta2"])) <= np.pi / 2 + 1e-14
        assert any("tip" in note and "refin" in note for note in result.totals.trust.warnings)
        assert not result.converged
        cl, cm = _vortex_coefficients(result)
        np.testing.assert_allclose(cm, d["cm_inviscid"], atol=1e-14, rtol=1e-12)
        error = max(np.max(abs(cl - polar.Cl(d["alpha_eff"]))), np.max(abs(cm - polar.Cm0)))
        assert result.residual_history[-1] == pytest.approx(error, abs=1e-12)
        tip.append([abs(cl[-1]), abs(cm[-1])])
        residuals.append(abs(cm[-1] - polar.Cm0))
        span = result.spanwise[0]
        order = np.argsort(span.y)
        stations = np.interp([0.5 * wing.semi_span, 0.8 * wing.semi_span], span.y[order], span.Cl[order])
        totals.append([result.totals.CL, result.totals.Cm, *stations])
    loads = np.asarray(tip)
    assert np.all(np.diff(loads, axis=0) < 0.0)
    assert np.all(loads[-1] < 0.5 * loads[0])
    assert np.all(np.diff(residuals) > 0)
    # The tip strip gets narrower in any solution, so its load alone does not
    # show convergence. The totals and the loads at fixed stations must converge.
    change = np.abs(np.subtract(totals[-1], totals[-2]))
    assert np.all(change[:2] < 2e-4)
    assert np.all(change[2:] < 5e-4)


def _planform(taper, sweep_deg, polar):
    """Return the test wing with unit root chord [m] and leading-edge sweep [deg]."""
    return LiftingSurface(
        semi_span=4.0, sweep_le=np.radians(sweep_deg),
        sections=[WingSection(0, 1.0, airfoil=polar), WingSection(1, taper, airfoil=polar)],
    )


@pytest.mark.parametrize(("taper", "sweep_deg", "cm0"), [(1.0, 0, -0.10), (0.5, 0, 0.05), (0.6, 25, -0.05)])
def test_two_variable_refinement(taper, sweep_deg, cm0):
    """Test fixed span stations, integrated loads and free-tip unloading together."""
    polar = LinearAirfoil(alpha_L0=np.radians(-2.0), Cm0=cm0)
    wing = _planform(taper, sweep_deg, polar)
    values, tip = [], []
    # Use a common finer reference. A small difference between two coarse
    # meshes can come from cancellation, especially in Trefftz drag.
    for n in (8, 16, 32, 64, 128):
        result = solve_viscous(wing, _case(4), SolverSettings(n_panels=n, n_chord=8),
                               polar, decambering="two_variable", tol=1e-11)
        assert result.converged and result.residual_history[-1] < 1e-11
        d = result.details
        assert np.max(abs(d["delta"]) + 0.5 * abs(d["delta2"])) < np.pi / 2
        cl, cm = _vortex_coefficients(result)
        np.testing.assert_allclose(cl, polar.Cl(d["alpha_eff"]), atol=1e-11, rtol=0)
        _check_moment(result, cm0)
        # Independent unit-chord discrete section with the actual panel turns.
        bound = (np.arange(8) + 0.25) / 8
        control = (np.arange(8) + 0.75) / 8
        influence = 1 / (2 * np.pi * (control[:, None] - bound))
        incidence = d["alpha_eff"] - d["alpha0_section"] - d["delta"]
        gamma = np.linalg.solve(influence, incidence - np.outer(control - 0.5, d["delta2"]))
        np.testing.assert_allclose(-2 * (bound - 0.25) @ gamma, cm0, rtol=0, atol=1e-11)
        tip.append([abs(cl[-1]), abs(cm[-1])])
        span = result.spanwise[0]
        order = np.argsort(span.y)
        stations = np.interp([0.5, 0.8], span.y[order] / wing.semi_span, span.Cl[order])
        values.append([result.totals.CL, result.totals.Cm, result.totals.CDi, *stations])
    tip = np.asarray(tip)
    assert np.all(np.diff(tip, axis=0) < 0)
    assert np.all(tip[3] < 0.5 * tip[1])
    assert np.all(tip[-1] < 0.5 * tip[2])
    # Measure convergence on the requested meshes independently of the
    # finer reference. Require at least first-order contraction overall.
    limits = np.array([2e-4, 2e-4, 2e-5, 5e-4, 5e-4])
    steps = np.max(np.abs(np.diff(values[:4], axis=0)) / limits, axis=1)
    assert steps[1] < steps[0] / 2
    assert steps[2] < steps[0] / 4
    change = np.abs(np.subtract(values[:-1], values[-1]))
    assert np.all(change[-1] < change[0])
    assert np.all(change[-1] < change[1:-1])
    assert np.all(change[-1] < limits)
    if taper == 1.0:
        # Also retain the original rectangular-wing limits from 32 to 64.
        step = np.abs(np.subtract(values[3], values[2]))
        assert np.all(step < limits)


@pytest.mark.parametrize(("taper", "sweep_deg", "cm0", "n"), [
    (1.0, 0, -0.05, 8), (0.5, 0, -0.05, 8), (0.6, 25, -0.05, 8),
    (1.0, 0, -0.10, 8), (0.5, 0, 0.05, 8), (0.5, 0, 0.05, 16),
    (0.6, 25, -0.05, 16), (0.6, 25, -0.05, 32),
])
def test_interior_change_from_direct_match(monkeypatch, taper, sweep_deg, cm0, n):
    """Compare attached sections on a mesh where the direct match converged."""
    polar = LinearAirfoil(alpha_L0=np.radians(-2.0), Cm0=cm0)
    args = _planform(taper, sweep_deg, polar), _case(4), SolverSettings(n_panels=n, n_chord=8), polar
    current = solve_viscous(*args, decambering="two_variable", tol=1e-11)
    _use_direct_moment(monkeypatch)
    # On the finest mesh the direct match turns the tip strips by more than 90 deg. The comparison
    # reads the interior strips of this closed state, so the reference has no correction limit.
    monkeypatch.setattr(alpha_correction, "_CORRECTION_LIMIT", np.inf)
    original = solve_viscous(*args, decambering="two_variable", tol=1e-11)
    assert original.converged and current.converged
    inside = np.abs(current.details["lattice"].eta) <= 0.8
    assert np.any(inside)
    cl, cm = _vortex_coefficients(current)
    old_cl, old_cm = _vortex_coefficients(original)
    np.testing.assert_allclose(old_cm, polar.Cm0, rtol=0, atol=1e-11)
    # A tenth of a degree of incidence at 2 pi per radian and a 2 % chord
    # movement of a unit lift are the allowed changes in the two coefficients.
    np.testing.assert_allclose(cl[inside], old_cl[inside], rtol=0, atol=2 * np.pi * np.radians(0.1))
    np.testing.assert_allclose(cm[inside], old_cm[inside], rtol=0, atol=0.02)


def test_inviscid_section_polar_needs_no_correction():
    """A polar equal to the inviscid response of the mesh section must give zero angles.

    The flat discrete section has the thin-airfoil lift slope and no
    quarter-chord moment. The swept tapered wing has 3D strip moments
    that differ from the 2D value, but the equivalent section moment
    already matches the polar. The loads must stay those of the lattice.
    """
    polar = LinearAirfoil()
    args = _planform(0.6, 25, polar), _case(4), SolverSettings(n_panels=16, n_chord=8), polar
    one = solve_viscous(*args, tol=1e-11)
    two = solve_viscous(*args, decambering="two_variable", tol=1e-11)
    assert one.converged and two.converged
    np.testing.assert_allclose(two.details["delta"], 0.0, rtol=0, atol=1e-14)
    np.testing.assert_allclose(two.details["delta2"], 0.0, rtol=0, atol=1e-14)
    np.testing.assert_allclose(one.details["delta"], 0.0, rtol=0, atol=1e-14)
    # The 3D strip moments are not the 2D value, so the old direct match would decamber.
    assert np.max(np.abs(two.details["cm_inviscid"])) > 1e-3
    for key in ("CL", "Cm", "CDi"):
        assert getattr(two.totals, key) == pytest.approx(getattr(one.totals, key), rel=1e-12, abs=1e-15)


def test_section_guard_reports_unsatisfied_moment():
    """An excessive section moment must still fail with the bounded angles."""
    polar = LinearAirfoil(Cm0=-2.0)
    with pytest.warns(RuntimeWarning, match="Cl or Cm"):
        result = solve_viscous(_wing(), _case(0), SolverSettings(n_panels=8, n_chord=4),
                               polar, decambering="two_variable")
    d = result.details
    assert not result.converged
    assert any("small-angle" in note for note in result.totals.trust.warnings)
    assert np.max(abs(d["delta"]) + 0.5 * abs(d["delta2"])) <= np.pi / 2 + 1e-14
    np.testing.assert_allclose(d["cm_viscous"], polar.Cm0, rtol=0, atol=1e-14)
    error = np.max(abs(d["cm_expected"] - polar.Cm0))
    assert error > 1e-6
    assert result.residual_history[-1] == pytest.approx(error, abs=1e-12)


@pytest.mark.gpu
def test_tip_with_cuda_vortex_kernels(monkeypatch):
    """Exercise the fine-mesh section equation with both vortex backends."""
    from ventorum.aero import vortex

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available.")
    polar = LinearAirfoil(alpha_L0=np.radians(-2.0), Cm0=-0.10)
    args = _planform(1.0, 0, polar), _case(4), SolverSettings(n_panels=32, n_chord=8), polar
    monkeypatch.setenv("VENTORUM_TORCH_DEVICE", "cuda")
    old = vortex._kernel_backend
    try:
        vortex.set_kernel_backend("numpy")
        cpu = solve_viscous(*args, decambering="two_variable", tol=1e-11)
        vortex.set_kernel_backend("torch")
        gpu = solve_viscous(*args, decambering="two_variable", tol=1e-11)
    finally:
        vortex.set_kernel_backend(old)
    assert cpu.converged and gpu.converged
    for key in ("delta", "delta2", "alpha_eff", "gamma", "cm_inviscid", "cm_expected", "cm_viscous"):
        limit = max(1e-14, 1e-12 * np.max(abs(cpu.details[key])))
        np.testing.assert_allclose(gpu.details[key], cpu.details[key], rtol=0, atol=limit)
    for key in ("CL", "Cm", "CDi"):
        assert getattr(gpu.totals, key) == pytest.approx(getattr(cpu.totals, key), rel=1e-12, abs=1e-14)


@pytest.mark.parametrize("model", ["vlm", "llt"])
def test_one_variable_remains_the_default(model):
    wing, polar = _wing(), _pitch_up_polar()
    settings = SolverSettings(n_panels=6, n_chord=4)
    cases = [_case(4), _case(18)]
    default = solve_viscous(wing, cases, settings, polar, model=model)
    explicit = solve_viscous(wing, cases, settings, polar, model=model, decambering="one_variable")
    for a, b in zip(default, explicit):
        assert a.converged and b.converged
        assert a.residual_history == b.residual_history
        assert a.details.keys() == b.details.keys()
        assert "delta2" not in a.details
        for key in ("gamma", "delta", "alpha_eff"):
            assert np.array_equal(a.details[key], b.details[key])
        for name in ("CL", "CDi", "CDp", "Cm", "Cn", "Cl", "CY"):
            assert getattr(a.totals, name) == getattr(b.totals, name)


@pytest.mark.parametrize(("model", "n_chord"), [("vlm", 6), ("vlm", 1), ("llt", 1)])
def test_pitch_up_and_section_balance(model, n_chord, moment_model):
    settings = SolverSettings(n_panels=6, n_chord=n_chord, wake_alignment="body")
    polar = _pitch_up_polar()
    aircraft = Aircraft(surfaces=[_wing()], ref_point=np.array([0.25, 0.0, 0.0]))
    if n_chord == 1:
        with pytest.raises(InputError, match="section pitching moment"):
            solve_viscous(aircraft, [_case(20), _case(4)], settings, polar, model=model, decambering="two_variable")
    stalled, attached = solve_viscous(
        aircraft, [_case(20), _case(4)], settings, polar, model=model,
        decambering="one_variable" if n_chord == 1 else "two_variable", tol=1e-11,
    )
    assert not attached.details["post_stall"]
    assert stalled.details["post_stall"]
    assert stalled.totals.Cm > attached.totals.Cm + 0.02
    for result in [attached, *stalled.details.get("branches", [stalled])]:
        d = result.details
        assert result.converged
        # The lifting-line diagonal includes the local onset direction.
        if model == "vlm":
            assert d["factorization_count"] == 1
        else:
            assert d["factorization_count"] == sum(r.details["factorized"] for r in (attached, stalled))
        av = d["alpha_eff"]
        cl, cm = _vortex_coefficients(result)
        np.testing.assert_allclose(cl, polar.Cl(av), rtol=0, atol=1e-11)
        shift = d["delta"]
        if n_chord > 1:
            assert np.max(np.abs(d["delta2"])) > 0.01
            # On a flat strip with uniform panels, the second mode shifts zero lift by delta2/4.
            shift = shift + d["delta2"] / 4
        np.testing.assert_allclose(av, d["alpha0_section"] + cl / d["lift_slope_section"] + shift,
                                   rtol=0, atol=1e-14)
        np.testing.assert_allclose(result.spanwise[0].Cd_profile, polar.Cd(av), rtol=1e-12, atol=1e-14)
        if n_chord == 1:
            assert "delta2" not in d
            np.testing.assert_allclose(result.spanwise[0].Cm_section, polar.Cm(av), rtol=1e-12, atol=1e-14)
        else:
            _check_moment(result, polar.Cm(av))
            if moment_model == "direct":
                np.testing.assert_allclose(d["cm_inviscid"], polar.Cm(av), rtol=0, atol=1e-11)
                np.testing.assert_allclose(cm, polar.Cm(av), rtol=0, atol=1e-11)
            assert np.all(result.spanwise[0].Cm_section == 0.0)


def test_moment_change_alone_preserves_high_aspect_ratio_lift(moment_model):
    wing = replace(_wing(), semi_span=40.0)
    polar = LinearAirfoil(Cm0=-0.05)
    settings = SolverSettings(n_panels=12, n_chord=8)
    one = solve_viscous(wing, _case(4), settings, polar, tol=1e-11)
    two = solve_viscous(wing, _case(4), settings, polar, decambering="two_variable", tol=1e-11)
    assert one.converged and two.converged
    assert two.iterations == 1
    _check_moment(two, polar.Cm0)
    if moment_model == "direct":
        np.testing.assert_allclose(_vortex_coefficients(two)[1], polar.Cm0, rtol=0, atol=1e-11)
    # The wing has finite span. The change in total lift must stay below one percent.
    assert two.totals.CL == pytest.approx(one.totals.CL, rel=0.01)
    np.testing.assert_allclose(two.details["delta"], -two.details["delta2"] / 4, rtol=1e-12, atol=1e-14)


def test_vlm_changes_the_chord_load_and_counts_the_moment_once(moment_model):
    settings = SolverSettings(n_panels=6, n_chord=4)
    wing = _wing()
    polar = LinearAirfoil(Cm0=-0.045)
    one = solve_viscous(wing, _case(4), settings, polar)
    two = solve_viscous(wing, _case(4), settings, polar, decambering="two_variable", tol=1e-11)
    assert two.converged
    assert np.max(np.abs(one.details["gamma"] - two.details["gamma"])) > 0.01
    _check_moment(two, polar.Cm0)
    if moment_model == "direct":
        np.testing.assert_allclose(_vortex_coefficients(two)[1], polar.Cm0, rtol=0, atol=1e-11)
    d = two.details
    lat = d["lattice"]
    reference = replace(lat, airfoils=[LinearAirfoil()] * lat.n_strips, geom_cache={}, kernel_cache=None)
    loads = compute_loads(reference, d["gamma"], two.condition, 8.0, 8.0, 1.0, ref_point=d["ref_point"],
                          alpha_eff_strip=d["alpha_eff"], wake_dir=d["wake_dir"])
    assert two.totals.Cm == pytest.approx(loads.totals.Cm, rel=1e-12, abs=1e-14)
    # Reconstruct the boundary condition from the two reported angles.
    matrix, rhs, umap = assemble_vlm(lat, two.condition, None, True, d["wake_dir"], d["ref_point"])
    panels = umap.unknown_panels
    strip = lat.panel_strip[panels]
    turn = d["delta"][strip] + (lat.cp[panels, 0] - 0.5) * d["delta2"][strip]
    expected = rhs + two.condition.V_inf * np.cos(two.condition.alpha) * turn
    np.testing.assert_allclose(matrix @ d["gamma"][panels], expected, rtol=1e-12, atol=1e-14)


def test_lifting_line_requires_one_variable_even_with_more_chord_panels():
    wing = _wing()
    for section in wing.sections:
        section.airfoil = LinearAirfoil(Cm0=-0.03)
    polar = LinearAirfoil(Cm0=0.02)
    settings = SolverSettings(n_panels=4, n_chord=4)
    with pytest.raises(InputError, match="llt.*section pitching moment.*one_variable"):
        solve_viscous(wing, _case(5), settings, polar, model="llt", decambering="two_variable")
    results = solve_viscous(wing, [_case(5), _case(5)], settings, polar, model="llt", tol=1e-11)
    for result in results:
        d = result.details
        assert d["factorization_count"] == 1
        assert "delta2" not in d
        np.testing.assert_allclose(result.spanwise[0].Cm_section, polar.Cm0, rtol=1e-12, atol=1e-14)
    assert results[1].iterations == 0


def test_vlm_reuses_both_angles(moment_model):
    results = solve_viscous(_wing(), [_case(5), _case(5)], SolverSettings(n_panels=4, n_chord=4),
                            LinearAirfoil(Cm0=0.02), decambering="two_variable", tol=1e-11)
    for result in results:
        assert result.details["factorization_count"] == 1
        _check_moment(result, 0.02, rtol=1e-12, atol=1e-14)
        if moment_model == "direct":
            np.testing.assert_allclose(_vortex_coefficients(result)[1], 0.02, rtol=1e-12, atol=1e-14)
    for key in ("delta", "delta2"):
        assert np.max(np.abs(results[0].details[key])) > 0.01
        np.testing.assert_array_equal(results[1].details[key], results[0].details[key])
    assert results[1].iterations == 0


def test_moment_lookup_derivative_and_clamp():
    polar = _pitch_up_polar()
    angles = np.radians([-30.0, 5.0, 15.5, 45.0])
    lookup = _MomentLookup([polar] * 4, np.arange(4))
    cm, slope = lookup(angles)
    np.testing.assert_array_equal(cm, polar.Cm(angles))
    np.testing.assert_allclose(slope, [0, 0, 0.45, 0], rtol=1e-12, atol=1e-14)


def test_swept_flapped_cambered_wing_matches_both_targets(moment_model):
    # Swept NACA 2412 example with a prescribed section polar.
    wing = LiftingSurface(
        semi_span=4.0, sweep_le=np.radians(25), spacing="cosine",
        sections=[WingSection(y, 1.0, shape="2412") for y in (0, 1)],
        controls=[ControlSurface("flap", 0.0, 1.0, 0.75, np.radians(10.0))],
    )
    settings = SolverSettings(n_panels=10, n_chord=8, spacing="cosine")
    polar = LinearAirfoil(alpha_L0=np.radians(-2.0), Cm0=-0.05)
    results = solve_viscous(wing, [_case(a) for a in (0, 4, 8, 12)], settings, polar,
                            decambering="two_variable", tol=1e-11)
    for result in results:
        assert result.converged
        d = result.details
        cl, cm = _vortex_coefficients(result)
        cl_polar = polar.Cl(d["alpha_eff"] + flap_effectiveness(0.75) * np.radians(10))
        cm_polar = polar.Cm0 + flap_moment_derivative(0.75) * np.radians(10)
        offset = d["lift_slope_section"] * (d["alpha0_section"] - d["alpha0_thin_airfoil"])
        np.testing.assert_allclose(cl, cl_polar - offset, atol=1e-11, rtol=0)
        assert np.max(np.abs(d["cm_flap_offset"])) > 1e-4
        _check_moment(result, cm_polar + d["cm_flap_offset"])
        if moment_model == "direct":
            np.testing.assert_allclose(cm, cm_polar + d["cm_flap_offset"], atol=1e-11, rtol=0)
            assert np.mean(d["delta2"]) < 0.0
        else:
            # The clean mean line already supplies more nose-down moment
            # than the polar. Check the sign and solve the cambered cut.
            assert np.all(d["delta2"] > 0.0)
            lat = d["lattice"]
            a, b, cp = lat.geom_cache["flap_points_clean"]
            j = lat.panel_strip == 0
            bound = a[j] + lat.cp_frac[0] * (b[j] - a[j])
            le = lat.le_left[0] + lat.cp_frac[0] * (lat.le_right[0] - lat.le_left[0])
            dx = cp[j, 0, None] - bound[:, 0]
            dz = cp[j, 2, None] - bound[:, 2]
            influence = dx / (2 * np.pi * (dx**2 + dz**2))
            theta = np.arctan2(-lat.normal_bc[j, 0], lat.normal_bc[j, 2])
            rhs = d["alpha_eff"][0] - theta - d["delta"][0] - (cp[j, 0] - le[0] - 0.5) * d["delta2"][0]
            expected = -2 * (bound[:, 0] - le[0] - 0.25) @ np.linalg.solve(influence, rhs)
            assert expected == pytest.approx(cm_polar + d["cm_flap_offset"][0], abs=1e-11, rel=0)


def test_flap_moment_offset_uses_the_mesh_increment(moment_model):
    wing = _wing()
    phi = np.radians(10.0)
    wing.controls = [ControlSurface("flap", 0.0, 1.0, 0.75, phi)]
    result = solve_viscous(wing, _case(0), SolverSettings(n_panels=4, n_chord=4), LinearAirfoil(),
                           decambering="two_variable", tol=1e-11)
    # Flat section at unit chord and speed. Only the last panel turns.
    bound = (np.arange(4) + 0.25) / 4
    control = (np.arange(4) + 0.75) / 4
    influence = 1 / (2 * np.pi * (control[:, None] - bound))
    gamma = np.linalg.solve(influence, [0, 0, 0, phi])
    cm_mesh = -2 * gamma @ (bound - 0.25)
    offset = cm_mesh - flap_moment_derivative(0.75) * phi
    np.testing.assert_allclose(result.details["cm_flap_offset"], offset, atol=1e-14, rtol=1e-12)
    _check_moment(result, cm_mesh)
    if moment_model == "direct":
        np.testing.assert_allclose(_vortex_coefficients(result)[1], cm_mesh, atol=1e-11, rtol=0)
    else:
        np.testing.assert_allclose(result.details["delta2"], 0.0, atol=1e-14, rtol=0)


@pytest.mark.parametrize("model", ["vlm", "llt"])
def test_half_and_full_mesh_agree(model):
    wing = _wing()
    polar = _pitch_up_polar()
    case = _case(6)
    case.h = 1.5 if model == "llt" else 0.7
    settings = SolverSettings(n_panels=6, n_chord=4)
    mode = "two_variable" if model == "vlm" else "one_variable"
    half, full = [solve_viscous(wing, case, replace(settings, use_symmetry=sym), polar, model=model,
                                decambering=mode, tol=1e-11) for sym in (True, False)]
    assert half.symmetry_used and not full.symmetry_used
    keys = ("delta", "gamma", "alpha_eff")
    if model == "vlm":
        keys += ("delta2", "cm_inviscid")
    for key in keys:
        np.testing.assert_allclose(half.details[key], full.details[key], rtol=1e-12, atol=1e-14)


def test_ground_polar_with_body_rates_uses_local_speed_and_circulation_lift(moment_model):
    alpha_deg = np.arange(-15.0, 26.0)
    a = np.radians(alpha_deg)
    curve = np.broadcast_to(a, (2, 1, 2, a.size)).copy()
    polar = PolarTable(
        Re=np.array([1e5, 1e8]), flap_deg=np.array([0.0]), h_over_c=np.array([0.4, 1.0]),
        alpha_deg=alpha_deg, Cl=5.5 * curve, Cl_circulation=6.0 * curve,
        Cd=np.full_like(curve, 0.01), Cm=-0.04 + 0.1 * curve,
    )
    case = FlightCondition(V_inf=25.0, alpha=0.06, r=0.5, h=0.7)
    result = solve_viscous(_wing(), case, SolverSettings(n_panels=6, n_chord=4), polar,
                           decambering="two_variable", tol=1e-11)
    d = result.details
    assert result.converged and np.all(d["strip_circulation_lift"])
    # Both polar curves are linear. The full Jacobian must solve both rows in one step.
    assert result.iterations == 1
    assert not result.symmetry_used
    ratio = case.V_inf / strip_onset_speed(d["lattice"], case, d["ref_point"])
    assert np.ptp(ratio) > 0.01
    cl, cm = _vortex_coefficients(result)
    np.testing.assert_allclose(ratio * cl, 6.0 * d["alpha_eff"], atol=1e-11, rtol=0)
    _check_moment(result, -0.04 + 0.1 * d["alpha_eff"], ratio=ratio)
    if moment_model == "direct":
        np.testing.assert_allclose(ratio * cm, -0.04 + 0.1 * d["alpha_eff"], atol=1e-11, rtol=0)
    # Solve the flat unit chord in the x-z plane with its ground images.
    lat = d["lattice"]
    strip = lat.panel_strip == 0
    bound = 0.5 * (lat.a[strip] + lat.b[strip])
    x = lat.cp[strip, 0]
    image = d["ground"].reflect_points(bound)
    dx = x[:, None] - image[:, 0]
    influence = 1 / (x[:, None] - bound[:, 0]) - dx / (dx**2 + image[:, 2]**2)
    responses = np.linalg.solve(influence, np.column_stack((np.ones_like(x), x - 0.5)))
    k = responses[:, 1].sum() / responses[:, 0].sum()
    assert abs(k - 0.25) > 1e-4
    shift = d["delta"] + k * d["delta2"]
    av = d["alpha0_section"] + ratio * cl / d["lift_slope_section"] + shift
    np.testing.assert_allclose(d["alpha_eff"], av, rtol=0, atol=1e-14)
    if moment_model == "section":
        gamma = 2 * np.pi * (np.outer(responses[:, 0], av - d["delta"]) - np.outer(responses[:, 1], d["delta2"]))
        cm_2d = -2 * (bound[:, 0] - 0.25) @ gamma
        np.testing.assert_allclose(cm_2d, -0.04 + 0.1 * av, atol=1e-11, rtol=0)


def test_both_residuals_set_convergence():
    with pytest.warns(RuntimeWarning, match="Cl or Cm"):
        result = solve_viscous(_wing(), _case(0), SolverSettings(n_panels=4, n_chord=4),
                               LinearAirfoil(Cm0=-0.05), decambering="two_variable", max_iter=0)
    assert not result.converged
    assert result.residual_history == pytest.approx([0.05])
    assert "branches" not in result.details


def test_unconverged_vlm_keeps_the_computed_moment():
    with pytest.warns(RuntimeWarning, match="Cl or Cm"):
        result = solve_viscous(_wing(), _case(0), SolverSettings(n_panels=4, n_chord=4), LinearAirfoil(Cm0=-0.05),
                               model="vlm", decambering="two_variable", max_iter=0)
    assert not result.converged
    np.testing.assert_array_equal(result.details["cm_viscous"], -0.05)
    np.testing.assert_array_equal(result.details["cm_inviscid"], 0.0)
    np.testing.assert_array_equal(result.spanwise[0].Cm_section, 0.0)


def test_polar_source_must_supply_moment_data():
    class LiftOnly:
        def polar(self, **kwargs):
            return replace(_pitch_up_polar(), Cm_data=None)

    wing = _wing()
    for section in wing.sections:
        section.shape = "0012"
    with pytest.raises(ValueError, match="Cm data on strip"):
        solve_viscous(wing, _case(4), SolverSettings(n_panels=4, n_chord=4), LiftOnly(),
                      decambering="two_variable")


def test_invalid_decambering_inputs():
    args = (_wing(), _case(4), SolverSettings(n_panels=4, n_chord=4))
    with pytest.raises(ValueError, match="decambering"):
        solve_viscous(*args, LinearAirfoil(), decambering="unknown")
    with pytest.raises(ValueError, match="panel3d"):
        solve_viscous(*args, LinearAirfoil(), model="panel3d", decambering="two_variable")
    with pytest.raises(ValueError, match="Cm"):
        solve_viscous(*args, replace(_pitch_up_polar(), Cm_data=None), decambering="two_variable")
    # The flap shift alone cannot supply the missing base moment curve.
    args[0].controls = [ControlSurface("flap", 0.0, 1.0, 0.75, np.radians(5.0))]
    with pytest.raises(ValueError, match="Cm"):
        solve_viscous(*args, replace(_pitch_up_polar(), Cm_data=None), decambering="two_variable")
