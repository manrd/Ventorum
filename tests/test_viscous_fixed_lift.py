"""Check the section moment at prescribed strip lift (Sivells and Neely 1947)."""

from dataclasses import replace

import numpy as np
import pytest

from ventorum import gpu
from ventorum.core.datatypes import (
    Aircraft, FlightCondition, LiftingSurface, LinearAirfoil, SolverSettings, TabulatedAirfoil, WingSection,
)
from ventorum.solvers.factory import make_solver
from ventorum.viscous.alpha_correction import _fixed_lift_angles, solve_viscous


MODELS = ("panel3d", "vlm", "llt")


def _case(half=4.0, n=6, shape=None, cm=0.0):
    """Return a rectangular wing with a 1 m chord and semi-span half [m]."""
    wing = LiftingSurface(
        semi_span=half, spacing="uniform",
        sections=[WingSection(y, 1.0, airfoil=LinearAirfoil(Cm0=cm), shape=shape) for y in (0, 1)],
    )
    aircraft = Aircraft(surfaces=[wing], S_ref=2 * half, b_ref=2 * half, c_ref=1.0,
                        ref_point=np.array([0.25, 0.0, 0.0]))
    settings = SolverSettings(n_panels=n, n_chord=12, spacing="uniform", panel_backend="numpy", panel_cache=False,
                              panel_wake_length=max(50.0, 2 * half))
    return aircraft, FlightCondition(V_inf=30.0, alpha=np.radians(4.0)), settings


def _polar():
    """Use different pressure and circulation lift curves with a nonconstant moment."""
    a = np.array([-0.35, -0.12, 0.0, 0.11, 0.3])
    return TabulatedAirfoil(alpha=a, Cl_data=4 * a - 2 * a**3, Cl_circulation_data=5 * a - 3 * a**3,
                            Cd_data=0.02 + a**2, Cm_data=-0.04 + 0.15 * a + 0.1 * a**2)


def _fixed(model, args, polar):
    return solve_viscous(*args, polar, model=model, decambering="fixed_lift")


def _base(model, args):
    return make_solver("linear" if model == "llt" else model).solve(*args)


def _same_forces(result, base):
    assert result.converged and base.converged
    for key in ("CL", "CY", "CDi", "CDi_nearfield", "CDp", "CD_total"):
        assert getattr(result.totals, key) == getattr(base.totals, key)
    for key in ("gamma", "Cl", "local_lift", "Cd_i"):
        np.testing.assert_array_equal(getattr(result.spanwise[0], key), getattr(base.spanwise[0], key))
    for key in ("gamma", "cp"):
        if key in base.details:
            np.testing.assert_array_equal(result.details[key], base.details[key])
    np.testing.assert_array_equal(result.details["delta"], np.zeros_like(base.spanwise[0].Cl))


@pytest.mark.parametrize("model", MODELS)
def test_equivalent_section_matches_both_polar_coefficients(model):
    """Read the polar at the imposed lift, even when the section slopes differ."""
    args = _case(shape="2412" if model == "panel3d" else None, cm=-0.012)
    polar = _polar()
    base = _base(model, args)
    result = _fixed(model, args, polar)
    _same_forces(result, base)
    d = result.details
    assert d["decambering"] == "fixed_lift" and np.all(d["moment_applied"])
    np.testing.assert_array_equal(result.spanwise[0].alpha_eff, d["alpha_eff"])
    assert any("fixed lift" in note.lower() for note in result.totals.trust.warnings)
    angle = d["alpha_polar"]
    assert np.max(abs(angle - d["alpha_eff"])) > 0.005
    lift = polar.Cl if model == "panel3d" else polar.Cl_circulation
    np.testing.assert_allclose(lift(angle), base.spanwise[0].Cl, atol=1e-14, rtol=1e-12)
    np.testing.assert_allclose(d["cm_section_inviscid"] + d["delta_cm"], polar.Cm(angle),
                               atol=1e-14, rtol=1e-12)
    if model == "panel3d":
        reference = solve_viscous(*args, polar, model=model, decambering="moment_only")
        np.testing.assert_array_equal(d["cm_section_inviscid"], reference.details["cm_section_inviscid"])
        assert abs(result.totals.Cm - reference.totals.Cm) > 1e-3
    else:
        # A flat lattice carries the section airfoil couple once.
        np.testing.assert_allclose(d["cm_section_inviscid"], -0.012, atol=1e-14, rtol=0)
    change = result.spanwise[0].Cm_section - base.spanwise[0].Cm_section
    np.testing.assert_allclose(change, d["delta_cm"], atol=1e-14, rtol=1e-12)
    assert result.totals.Cm - base.totals.Cm == pytest.approx(np.mean(change), rel=1e-12, abs=1e-14)


@pytest.mark.parametrize("model", MODELS)
def test_two_dimensional_limit(model):
    """The middle of a long straight wing approaches the isolated section."""
    args = _case(half=100.0, n=20, shape="0012" if model == "panel3d" else None)
    polar = _polar()
    result = _fixed(model, args, polar)
    sw = result.spanwise[0]
    i = np.argmin(abs(sw.y))
    angle = result.details["alpha_polar"][i]
    lift = polar.Cl if model == "panel3d" else polar.Cl_circulation
    assert sw.Cl[i] > 0.35
    assert sw.Cl[i] == pytest.approx(lift(angle), abs=1e-13, rel=0)
    # The finite panel strip retains its small 3D pressure moment.
    assert sw.Cm_section[i] == pytest.approx(polar.Cm(angle), abs=0.001, rel=0)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.slow
def test_fixed_lift_mesh_convergence(model):
    """Refine the span. Check both wing coefficients and the integrated correction."""
    rows = []
    for n in (12, 24, 48):
        args = _case(n=n, shape="0012" if model == "panel3d" else None)
        result = _fixed(model, args, _polar())
        assert result.converged and np.all(result.details["moment_applied"])
        rows.append([result.totals.CL, result.totals.Cm, np.mean(result.details["delta_cm"])])
    coarse, fine = abs(np.diff(rows, axis=0))
    assert np.all(fine < coarse)
    assert np.all(fine < [0.01, 0.001, 0.001])


@pytest.mark.parametrize("model", MODELS)
def test_zero_is_measured_and_missing_or_invalid_reads_leave_the_loads(model):
    args = _case(cm=-0.02, shape="2412" if model == "panel3d" else None)
    base = _base(model, args)
    polar = replace(_polar(), Cl_circulation_data=None)
    polars = {
        "default": LinearAirfoil(a0=4.0, Cm0=0.0),
        0: replace(polar, Cm_data=None),
        1: replace(polar, gap_mask=np.ones(4, dtype=bool)),
        2: replace(polar, Cl_data=0.01 * polar.alpha),
        3: replace(polar, Cl_data=-4.0 * polar.alpha),
    }
    with pytest.warns(RuntimeWarning, match="missing Cm"):
        result = _fixed(model, args, polars)
    d = result.details
    assert not result.symmetry_used
    np.testing.assert_array_equal(d["moment_applied"], [False] * 4 + [True] * 8)
    assert d["strip_flags"][:3] == ["missing Cm", "polar gap", "outside polar table"]
    assert "post-stall" in d["strip_flags"][3]
    np.testing.assert_array_equal(d["delta_cm"][:4], np.zeros(4))
    np.testing.assert_array_equal(d["delta_cm"][4:], -d["cm_section_inviscid"][4:])
    assert np.all(abs(d["delta_cm"][4:]) > 0.01)
    np.testing.assert_allclose(result.spanwise[0].Cl, base.spanwise[0].Cl, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("model", MODELS)
def test_local_dynamic_pressure_and_sweep_order(model):
    ac, case, settings = _case(shape="0012" if model == "panel3d" else None)
    cases = [replace(case, alpha=-0.04, q=0.7, h=1.5), case]
    ac.ref_point = np.zeros(3)
    ac.c_ref = 1.3
    args = ac, cases, replace(settings, n_chord=12 if model == "panel3d" else 1)
    first = _fixed(model, args, LinearAirfoil(Cm0=0.0))
    second = _fixed(model, args, LinearAirfoil(Cm0=0.03))
    for a, b, cond in zip(first, second, cases, strict=True):
        assert b.condition == cond
        _same_forces(b, a)
        factor = np.cos(cond.alpha)**2 + (np.sin(cond.alpha) + cond.q * 0.25 / cond.V_inf)**2
        assert b.totals.Cm - a.totals.Cm == pytest.approx(0.03 * factor / ac.c_ref, rel=1e-12, abs=1e-14)


def test_fixed_lift_stays_on_the_attached_branch():
    """Do not cross either stall, even if another branch reaches the target."""
    polar = TabulatedAirfoil(
        alpha=np.arange(-3., 4.) / 10, Cl_data=np.array([-1., -0.4, -0.6, 0., 0.6, 0.4, 1.]),
        Cd_data=np.zeros(7), Cm_data=-0.02,
    )
    cl = np.array([-0.8, -0.6, -0.5, 0., 0.5, 0.6, 0.8])
    angles, stalled, outside = _fixed_lift_angles(
        [polar] * len(cl), cl, np.zeros_like(cl), np.zeros_like(cl, dtype=bool),
    )
    np.testing.assert_array_equal(stalled, [True, True, False, False, False, True, True])
    assert not outside.any() and np.all(np.isnan(angles[stalled]))
    assert angles[3] == 0 and np.all(abs(angles[~stalled]) < 0.1)
    np.testing.assert_allclose(polar.Cl(angles[~stalled]), cl[~stalled], rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("model", ("vlm", "llt"))
def test_replace_static_couple_preserves_pitch_damping_and_native_axes(model):
    """A new static couple must give the same moments as the lattice load law."""
    ac, cond, st = _case(cm=-0.02)
    ac.surfaces[0].dihedral = np.radians(20.0)
    cond = replace(cond, q=0.3, p=0.2, r=-0.1, beta=0.03)
    st = replace(st, n_chord=1)
    result = _fixed(model, (ac, cond, st), LinearAirfoil(Cm0=0.03))
    for section in ac.surfaces[0].sections:
        section.airfoil = LinearAirfoil(Cm0=0.03)
    base = _base(model, (ac, cond, st))
    _same_forces(result, base)
    assert np.max(abs(base.spanwise[0].Cm_section - 0.03)) > 1e-4
    np.testing.assert_allclose(result.spanwise[0].Cm_section, base.spanwise[0].Cm_section, rtol=1e-12, atol=1e-14)
    for key in ("Cl", "Cm", "Cn"):
        assert getattr(result.totals, key) == pytest.approx(getattr(base.totals, key), rel=1e-12, abs=1e-14)


def test_resolved_vlm_camber_counts_only_once():
    """The 2D lattice already carries the camber moment of the mean line."""
    args = _case(shape="2412")
    result = _fixed("vlm", args, LinearAirfoil(Cm0=0.0))
    base = _base("vlm", args)
    _same_forces(result, base)
    np.testing.assert_array_equal(base.spanwise[0].Cm_section, np.zeros(12))
    assert np.all(result.details["cm_section_inviscid"] < -0.04)
    np.testing.assert_array_equal(result.details["delta_cm"], -result.details["cm_section_inviscid"])
    assert abs(result.totals.Cm) < 0.01


def test_ground_source_without_circulation_preserves_the_lattice_lift():
    class Source:
        supports_ground = True

        def polar(self, *, section, Re, alphas_deg, flap=None, height=None):
            assert height is not None and height > 0
            return replace(_polar(), Cl_circulation_data=None)

    ac, cond, st = _case(shape="0012")
    args = ac, replace(cond, h=1.0), st
    with pytest.warns(RuntimeWarning, match="circulation lift"):
        result = _fixed("vlm", args, Source())
    _same_forces(result, _base("vlm", args))
    assert not np.any(result.details["strip_circulation_lift"])
    np.testing.assert_allclose(_polar().Cl(result.details["alpha_polar"]), result.spanwise[0].Cl,
                               rtol=1e-12, atol=1e-14)


def test_fixed_lift_preserves_pressure_kutta_solution():
    ac, cond, settings = _case(shape="2412")
    args = ac, cond, replace(settings, panel_kutta="pressure", panel_backend="numba")
    base = _base("panel3d", args)
    polar = _polar()
    result = _fixed("panel3d", args, polar)
    _same_forces(result, base)
    d = result.details
    assert d["panel_result"].kutta_residual < 1e-8
    assert np.all(d["moment_applied"])
    np.testing.assert_allclose(polar.Cl(d["alpha_polar"]), base.spanwise[0].Cl, rtol=1e-12, atol=1e-14)
    assert abs(result.totals.Cm - base.totals.Cm) > 1e-3


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("model", MODELS)
def test_fixed_lift_cuda(model):
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    device, precision = gpu.get_device(), gpu._precision
    ac, case, st = _case(shape="0012" if model == "panel3d" else None)
    try:
        gpu.set_precision("float64")
        gpu.set_device("cpu")
        cpu = _fixed(model, (ac, case, st), _polar())
        gpu.set_device("gpu")
        result = _fixed(model, (ac, case, replace(st, panel_backend="gpu")), _polar())
        assert result.details["dispatch"]["device"] == "gpu"
        for key in ("alpha_polar", "delta_cm"):
            np.testing.assert_allclose(result.details[key], cpu.details[key], rtol=1e-12, atol=1e-14)
        for key in ("CL", "Cm"):
            assert getattr(result.totals, key) == pytest.approx(getattr(cpu.totals, key), rel=1e-12, abs=1e-14)
        gpu.set_precision("float32")
        single = _fixed(model, (ac, case, replace(st, panel_backend="gpu")), _polar())
        assert single.details["dispatch"]["device"] == "gpu"
        assert single.details["dispatch"]["precision"] == "float32"
        for key in ("alpha_polar", "delta_cm"):
            np.testing.assert_allclose(single.details[key], cpu.details[key], rtol=0, atol=1e-5)
        for key in ("CL", "Cm"):
            assert getattr(single.totals, key) == pytest.approx(getattr(cpu.totals, key), rel=0, abs=1e-5)
    finally:
        gpu.set_device(device)
        gpu.set_precision(precision)
        gpu.release()
