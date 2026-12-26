"""Check the section moment at prescribed strip lift (Sivells and Neely 1947)."""

from dataclasses import dataclass, field, replace

import numpy as np
import pytest

from ventorum import gpu
from ventorum.aero.polar_table import _SourcePolar
from ventorum.aero.system import freestream_direction
from ventorum.core.datatypes import (
    Aircraft, FlightCondition, LiftingSurface, LinearAirfoil, SolverSettings, TabulatedAirfoil, WingSection,
)
from ventorum.viscous.alpha_correction import _fixed_lift_angles, _fixed_lift_read, solve_viscous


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


def _base(model, args, polar):
    return solve_viscous(*args, polar, model=model)


def _same_bits(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()


def _same_lift(result, base):
    """Check every surface, including the left tip of a full solve."""
    assert result.symmetry_used == base.symmetry_used
    _same_bits(result.totals.CL, base.totals.CL)
    for sw, original in zip(result.spanwise, base.spanwise, strict=True):
        _same_bits(sw.Cl, original.Cl)


def _same_forces(result, base):
    _same_lift(result, base)
    assert result.converged and base.converged
    for key in ("CL", "CY", "CDi", "CDi_nearfield", "CDp", "CD_total"):
        assert getattr(result.totals, key) == getattr(base.totals, key)
    for sw, original in zip(result.spanwise, base.spanwise, strict=True):
        for key in ("gamma", "Cl", "local_lift", "Cd_i", "Cl_freestream", "Cd_profile"):
            np.testing.assert_array_equal(getattr(sw, key), getattr(original, key))
            if getattr(original, key) is not None:
                _same_bits(getattr(sw, key), getattr(original, key))
    for key in ("gamma", "cp"):
        if key in base.details:
            np.testing.assert_array_equal(result.details[key], base.details[key])
    np.testing.assert_array_equal(result.details["delta"], base.details["delta"])
    if "loads" in base.details:
        _same_bits(result.details["loads"].strip_force, base.details["loads"].strip_force)
        _same_bits(result.details["gamma"], base.details["gamma"])
    else:
        for key in ("cp", "mu", "sigma", "velocity", "mu_w"):
            _same_bits(getattr(result.details["panel_result"], key), getattr(base.details["panel_result"], key))


@pytest.mark.parametrize("model", MODELS)
def test_equivalent_section_matches_both_polar_coefficients(model):
    """Read the polar at the imposed lift, even when the section slopes differ."""
    args = _case(shape="2412" if model == "panel3d" else None, cm=-0.012)
    polar = _polar()
    base = _base(model, args, polar)
    result = _fixed(model, args, polar)
    _same_forces(result, base)
    d = result.details
    assert d["decambering"] == "fixed_lift" and np.all(d["moment_applied"])
    np.testing.assert_array_equal(result.spanwise[0].alpha_eff, d["alpha_eff"])
    assert any("fixed lift" in note.lower() for note in result.totals.trust.warnings)
    angle = d["alpha_polar"]
    np.testing.assert_array_equal(d["alpha_eff"], base.details["alpha_eff"])
    assert np.max(abs(angle - (d["alpha_eff"] - d["delta"]))) > 0.005
    lift = polar.Cl if model == "panel3d" else polar.Cl_circulation
    np.testing.assert_allclose(lift(angle), base.spanwise[0].Cl, atol=1e-14, rtol=1e-12)
    np.testing.assert_allclose(d["cm_section_inviscid"] + d["delta_cm"], polar.Cm(angle),
                               atol=1e-14, rtol=1e-12)
    if model == "panel3d":
        np.testing.assert_array_equal(d["cm_section_inviscid"], base.details["cm_section_inviscid"])
        reference = solve_viscous(*args, polar, model=model, decambering="moment_only")
        assert abs(result.totals.Cm - reference.totals.Cm) > 1e-3
    else:
        # A flat lattice carries the section airfoil couple once.
        np.testing.assert_allclose(d["cm_section_inviscid"], -0.012, atol=1e-14, rtol=0)
    # Keep the same viscous forces. Use the original static couple for the subtraction.
    original = _base(model, args, replace(polar, Cm_data=None if model == "panel3d" else -0.012))
    _same_forces(result, original)
    change = result.spanwise[0].Cm_section - original.spanwise[0].Cm_section
    np.testing.assert_allclose(change, d["delta_cm"], atol=1e-14, rtol=1e-12)
    assert result.totals.Cm - original.totals.Cm == pytest.approx(np.mean(change), rel=1e-12, abs=1e-14)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.slow
def test_two_dimensional_limit(model):
    """The middle of a long straight wing approaches the isolated section."""
    ac, cond, st = _case(half=100.0, n=20, shape="0012" if model == "panel3d" else None)
    args = ac, replace(cond, alpha=np.radians(6.0)), st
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
    # Use equal refinement ratios. The coupled VLM pitch change first
    # grows on coarser grids before it decreases.
    for n in ((20, 40, 80) if model == "vlm" else (12, 24, 48)):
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
    base = _base(model, args, polars)
    _same_lift(result, base)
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
    bases = _base(model, args, LinearAirfoil(Cm0=0.03))
    for a, b, cond, base in zip(first, second, cases, bases, strict=True):
        assert b.condition == cond
        _same_forces(b, a)
        _same_forces(b, base)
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


def test_later_rise_does_not_restore_attachment():
    a = np.array([-0.2, 0., 0.035, 0.045, 0.12, 0.3])
    polar = TabulatedAirfoil(alpha=a, Cl_data=np.array([-1., 0., 0.65, 0.2, 0.56, 0.60]),
                            Cd_data=np.zeros_like(a), Cm_data=-0.02 + 0.2 * a)
    angles, stalled, outside = _fixed_lift_angles(
        [polar], np.array([0.4]), np.array([0.08]), np.array([False]),
    )
    assert stalled[0] and np.isnan(angles[0]) and not outside[0]


def test_two_rising_zero_crossings_are_ambiguous():
    a = np.array([-0.1, 0., 0.04, 0.08, 0.12])
    polar = TabulatedAirfoil(alpha=a, Cl_data=np.array([-0.6, 0., 0.2, -0.1, 0.2]),
                            Cd_data=a**2, Cm_data=-0.02)
    angles, stalled, outside = _fixed_lift_angles(
        [polar], np.array([0.05]), np.array([0.1]), np.array([False]),
    )
    assert stalled[0] and np.isnan(angles[0]) and not outside[0]


def _asymmetric(model, args):
    ac, cond, st = args
    tilt = np.radians(16.)
    ac = replace(ac, surfaces=[replace(ac.surfaces[0], dihedral=tilt)])
    args = ac, cond, st
    polars = {"default": _polar(), 0: LinearAirfoil(a0=3., Cm0=0.03, Cd0=0.01)}
    base = _base(model, args, polars)
    result = _fixed(model, args, polars)
    assert not base.symmetry_used and base.spanwise[0].Cl[0] != base.spanwise[0].Cl[-1]
    _same_forces(result, base)
    d = result.details
    assert d["moment_applied"].all()
    # The couple has the dynamic pressure of the onset in the section plane. The
    # dihedral puts a part of the onset along the bound vortex, so each applied
    # increment has this factor.
    ratio2 = 1.0 - (np.sin(cond.alpha) * np.sin(tilt)) ** 2
    cm = d["cm_section_inviscid"] + d["delta_cm"] / ratio2
    assert cm[0] == pytest.approx(0.03, abs=1e-14, rel=1e-12)
    assert cm[-1] == pytest.approx(polars["default"].Cm(d["alpha_polar"][-1]), abs=1e-14, rel=1e-12)
    # Change only the left tip couple. Its axis has a negative z component.
    other = _fixed(model, args, {**polars, 0: replace(polars[0], Cm0=-0.03)})
    _same_forces(other, base)
    # The couple of the left tip strip is normal to the onset U: e - (U . e) / (U . a) a, with the span axis e
    # and the chord direction a = +x (the wing is not swept, so U_s . a = U . a).
    span_axis = np.array([0., np.cos(tilt), -np.sin(tilt)])
    onset = freestream_direction(cond.alpha, cond.beta)
    axis = span_axis - (onset @ span_axis) / onset[0] * np.array([1., 0., 0.])
    moment = 0.06 * ratio2 * d["strip_area"][0] * axis
    expected = moment / (ac.S_ref * np.array([-ac.b_ref, ac.c_ref, -ac.b_ref]))
    actual = [getattr(result.totals, key) - getattr(other.totals, key) for key in ("Cl", "Cm", "Cn")]
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)
    if "loads" in d:
        key = "moment_total_geometry_axes"
        change = d["loads"].extras[key] - other.details["loads"].extras[key]
        np.testing.assert_allclose(change, 0.5 * cond.rho * cond.V_inf**2 * moment, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("auto", [True, False])
def test_asymmetric_default_force_bytes(model, auto):
    ac, cond, st = _case(n=4, shape="0012" if model == "panel3d" else None)
    _asymmetric(model, (ac, cond, replace(st, use_symmetry=auto)))


class _CustomTable(TabulatedAirfoil):
    def Cl(self, alpha):
        return super().Cl(alpha) / 2

    def Cl_slope(self, alpha):
        return super().Cl_slope(alpha) / 2

    def Cl_circulation(self, alpha):
        return 0.75 * super().Cl_circulation(alpha)

    def Cl_circulation_slope(self, alpha):
        return 0.75 * super().Cl_circulation_slope(alpha)


class _CustomLine(LinearAirfoil):
    def Cl(self, alpha):
        return super().Cl(alpha) / 2

    def Cm(self, alpha):
        return -0.04 + 0.2 * np.asarray(alpha)


@dataclass
class _CalibratedLine(LinearAirfoil):
    scale: float = field(init=False, default=1.0)

    def Cl(self, alpha):
        return self.scale * super().Cl(alpha)


class _SlopeOnly(LinearAirfoil):
    def __init__(self, slope):
        super().__init__(a0=slope, Cm0=np.nan)


def _check_skipped_moment(result, model, static=-0.012):
    d = result.details
    assert not d["moment_applied"].any()
    assert set(d["strip_flags"]) == {"nonfinite Cm"}
    np.testing.assert_array_equal(d["delta_cm"], 0.)
    assert np.isfinite([result.totals.Cl, result.totals.Cm, result.totals.Cn]).all()
    expected = d["cm_section_pressure"] if model == "panel3d" else static
    np.testing.assert_array_equal(result.spanwise[0].Cm_section, expected)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("kind", ["calibrated", "constructor", "finite"])
def test_custom_polar_keeps_force_state(model, kind):
    args = _case(half=3., n=4, shape="0012" if model == "panel3d" else None, cm=-0.012)
    if kind == "constructor":
        polar = _SlopeOnly(5.)
    else:
        polar = _CalibratedLine(a0=6., Cm0=-0.02 if kind == "finite" else np.nan)
        polar.scale = 0.8
    base = _base(model, args, polar)
    result = _fixed(model, args, polar)
    _same_forces(result, base)
    if kind == "finite":
        assert result.details["moment_applied"].all()
        np.testing.assert_allclose(polar.Cl(result.details["alpha_polar"]), base.spanwise[0].Cl,
                                   rtol=1e-12, atol=1e-14)
    else:
        assert np.isnan(polar.Cm0)
        _check_skipped_moment(result, model)


@pytest.mark.parametrize("model", MODELS)
def test_invalid_custom_table_retains_lift_method(model):
    class CalibratedTable(TabulatedAirfoil):
        def __init__(self, scale, cm):
            a = np.linspace(-0.3, 0.3, 7)
            super().__init__(alpha=a, Cl_data=6 * a, Cd_data=a**2, Cm_data=cm)
            self.scale = scale

        def Cl(self, alpha):
            return self.scale * super().Cl(alpha)

        def Cl_slope(self, alpha):
            return self.scale * super().Cl_slope(alpha)

    args = _case(n=4, shape="0012" if model == "panel3d" else None, cm=-0.012)
    polar = CalibratedTable(0.8, np.nan)
    result = _fixed(model, args, polar)
    _same_forces(result, _base(model, args, CalibratedTable(0.8, -0.02)))
    _check_skipped_moment(result, model)
    assert np.isnan(polar.Cm_data) and polar._interp is None


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("extend", [False, True])
def test_nonfinite_live_component_before_blend(model, extend, monkeypatch):
    from ventorum.viscous import alpha_correction

    class Source:
        def __init__(self, bad):
            self.bad = bad

        def polar(self, *, section, alphas_deg, **kwargs):
            a = np.radians(alphas_deg)
            tip = section == "naca 0010"
            cm = np.nan if self.bad and tip else -0.02
            return TabulatedAirfoil(alpha=a, Cl_data=(5 if tip else 4) * a, Cd_data=0.01 + a**2, Cm_data=cm)

    ac, cond, st = _case(half=3., n=4, shape="0012", cm=-0.012)
    ac.surfaces[0].sections[-1].shape = "0010"
    if extend:
        monkeypatch.setattr(alpha_correction, "SOURCE_ALPHAS_DEG", np.arange(-5., 6.))
        cond = replace(cond, alpha=np.radians(8.))
    args = ac, cond, replace(st, n_chord=8)
    base = _base(model, args, Source(False))
    result = _fixed(model, args, Source(True))
    assert bool(base.details["polar_extended"]) == extend
    assert result.details["polar_extended"] == base.details["polar_extended"]
    _same_forces(result, base)
    # The multirow VLM resolves the supplied shapes on its mean surface.
    # It has no separate static airfoil couple.
    _check_skipped_moment(result, model, static=0. if model == "vlm" else -0.012)


@pytest.mark.parametrize("model", MODELS)
def test_new_invalid_component_after_extension(model, monkeypatch):
    """Check the merged source tables before the resolver blends them again."""
    from ventorum.viscous import alpha_correction

    class Source:
        def polar(self, *, alphas_deg, **kwargs):
            a = np.radians(alphas_deg)
            return TabulatedAirfoil(alpha=a, Cl_data=4 * a, Cd_data=0.01 + a**2, Cm_data=-0.02)

    extend = alpha_correction.extend_sources

    def damaged_extension(*args):
        results = extend(*args)
        for enlarged, _ in results.values():
            enlarged.Cm_data = np.nan
        return results

    monkeypatch.setattr(alpha_correction, "SOURCE_ALPHAS_DEG", np.arange(-5., 6.))
    ac, cond, st = _case(n=4, shape="0012", cm=-0.012)
    args = ac, replace(cond, alpha=np.radians(8.)), replace(st, n_chord=8)
    base = _base(model, args, Source())
    monkeypatch.setattr(alpha_correction, "extend_sources", damaged_extension)
    result = _fixed(model, args, Source())
    assert result.details["polar_extended"] == base.details["polar_extended"] != []
    _same_forces(result, base)
    _check_skipped_moment(result, model, static=0. if model == "vlm" else -0.012)


@pytest.mark.parametrize("model", MODELS)
def test_curved_public_lift_is_attached(model):
    class Curved(LinearAirfoil):
        def Cl(self, alpha):
            return 5.5 * alpha - 3 * alpha**3

        def Cm(self, alpha):
            return -0.05 + 0.13 * alpha

    args = _case(half=3., n=4, shape="0012" if model == "panel3d" else None)
    polar = Curved(a0=5.5)
    base = _base(model, args, polar)
    result = _fixed(model, args, polar)
    _same_forces(result, base)
    d = result.details
    assert not d["post_stall_strips"].any()
    assert set(d["strip_flags"]) == {"attached"}
    assert d["moment_applied"].all()
    angles = d["alpha_polar"]
    assert np.all(5.5 - 9 * angles**2 > 0)
    np.testing.assert_allclose(polar.Cl(angles), base.spanwise[0].Cl, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(d["cm_section_inviscid"] + d["delta_cm"], polar.Cm(angles),
                               rtol=1e-12, atol=1e-14)


def test_unavailable_inverse_is_not_stall():
    class Jump(LinearAirfoil):
        def Cl(self, alpha):
            return 5 * alpha + (0.6 if alpha >= 0.03 else 0.)

    polar = Jump(a0=5.)
    clear = np.array([False])
    angles, flags, change = _fixed_lift_read(
        [polar], [[polar]], np.array([0.3]), np.array([0.06]), clear, np.array([-0.02]), clear, clear, clear,
    )
    assert np.isnan(angles[0]) and flags[0] == "inverse unavailable" and change[0] == 0.


def test_custom_inverse_distinguishes_a_falling_law_from_a_limited_domain():
    class Limited(LinearAirfoil):
        def Cl(self, alpha):
            return 5 * alpha if abs(alpha) < 0.07 else np.nan

    class Falling(LinearAirfoil):
        def Cl(self, alpha):
            return 1 - 5 * alpha

    polars = [Limited(), Falling()]
    clear = np.zeros(2, dtype=bool)
    angles, flags, change = _fixed_lift_read(
        polars, [[p] for p in polars], np.array([0.4, 0.7]), np.full(2, 0.06), clear,
        np.zeros(2), clear, clear, clear,
    )
    assert np.isnan(angles).all()
    assert list(flags) == ["inverse unavailable", "post-stall, non-unique"]
    np.testing.assert_array_equal(change, 0.)


def test_custom_lift_plateau_is_not_stall():
    """A flat segment of a custom lift law stops the search, but it does not fall."""

    class Plateau(LinearAirfoil):
        def Cl(self, alpha):
            # Rising, exactly flat from 0.03 to 0.05 rad, then rising again.
            if alpha < 0.03:
                return 5 * alpha
            return 0.15 if alpha <= 0.05 else 0.15 + 5 * (alpha - 0.05)

    polars = [Plateau(), Plateau()]
    clear = np.zeros(2, dtype=bool)
    # Force angles on the flat segment and above it. Both searches meet the plateau.
    angles, flags, change = _fixed_lift_read(
        polars, [[p] for p in polars], np.array([0.4, 0.05]), np.array([0.04, 0.08]), clear,
        np.zeros(2), clear, clear, clear,
    )
    assert np.isnan(angles).all()
    assert list(flags) == ["inverse unavailable"] * 2
    np.testing.assert_array_equal(change, 0.)
    # A target on the rising part below the plateau keeps the attached inverse.
    angles, stalled, outside = _fixed_lift_angles(
        polars[:1], np.array([0.1]), np.array([0.02]), np.array([False]),
    )
    assert not stalled[0] and not outside[0]
    assert angles[0] == pytest.approx(0.02, abs=1e-14)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("kind", ["linear", "pressure", "circulation"])
def test_inverse_uses_the_public_lift_law(model, kind):
    args = _case(n=4, shape="0012" if model == "panel3d" else None)
    a = np.linspace(-0.4, 0.4, 5)
    polar = _CustomLine(a0=6.) if kind == "linear" else _CustomTable(
        alpha=a, Cl_data=6 * a, Cl_circulation_data=5 * a if kind == "circulation" else None,
        Cd_data=np.zeros_like(a), Cm_data=-0.04 + 0.2 * a,
    )
    result = _fixed(model, args, polar)
    d = result.details
    assert d["moment_applied"].all()
    lift = polar.Cl_circulation if kind == "circulation" and model != "panel3d" else polar.Cl
    np.testing.assert_allclose(lift(d["alpha_polar"]), result.spanwise[0].Cl, atol=1e-14, rtol=1e-12)
    np.testing.assert_allclose(d["cm_section_inviscid"] + d["delta_cm"], polar.Cm(d["alpha_polar"]),
                               atol=1e-14, rtol=1e-12)
    _same_forces(result, _base(model, args, polar))


@pytest.mark.parametrize("model", MODELS)
def test_invalid_moments_keep_finite_loads(model):
    class InvalidMoment(TabulatedAirfoil):
        def Cm(self, alpha):
            return np.full_like(alpha, np.nan, dtype=float)

    args = _case(n=4, shape="2412" if model == "panel3d" else None, cm=-0.012)
    a = np.linspace(-0.25, 0.25, 5)
    polars = {"default": LinearAirfoil(Cm0=0.), 0: LinearAirfoil(Cm0=np.nan),
              1: InvalidMoment(alpha=a, Cl_data=5 * a, Cd_data=a**2, Cm_data=0.)}
    result = _fixed(model, args, polars)
    d = result.details
    assert d["strip_flags"][:2] == ["nonfinite Cm"] * 2
    np.testing.assert_array_equal(d["moment_applied"], [False] * 2 + [True] * 6)
    np.testing.assert_array_equal(d["delta_cm"][:2], 0.)
    assert np.isfinite([result.totals.Cl, result.totals.Cm, result.totals.Cn]).all()
    assert np.isfinite(result.spanwise[0].Cm_section).all()
    expected = d["cm_section_pressure"][:2] if model == "panel3d" else -0.012
    np.testing.assert_array_equal(result.spanwise[0].Cm_section[:2], expected)
    assert any("nonfinite Cm" in note for note in result.totals.trust.warnings)


@pytest.mark.parametrize("model", MODELS)
def test_bad_moment_column_does_not_contaminate_the_lift_curve(model):
    args = _case(n=4, shape="0012" if model == "panel3d" else None)
    polar = _polar()
    broken = replace(polar, Cm_data=np.full_like(polar.alpha, np.nan))
    result = _fixed(model, args, broken)
    _same_forces(result, _base(model, args, polar))
    assert not result.details["moment_applied"].any()
    assert set(result.details["strip_flags"]) == {"nonfinite Cm"}
    assert np.isfinite(result.totals.Cm)


def test_nonfinite_panel_reference_retains_pressure_moment(monkeypatch):
    from ventorum.viscous.alpha_correction import _PanelCoupling

    curves = _PanelCoupling._section_curves

    def invalid(*args):
        slope, zero, moment, lift = curves(*args)
        return slope, zero, np.full_like(moment, np.nan), lift

    monkeypatch.setattr(_PanelCoupling, "_section_curves", invalid)
    result = _fixed("panel3d", _case(n=3, shape="0012"), _polar())
    assert not result.details["moment_applied"].any()
    assert set(result.details["strip_flags"]) == {"nonfinite reference Cm"}
    np.testing.assert_array_equal(result.spanwise[0].Cm_section, result.details["cm_section_pressure"])
    assert np.isfinite(result.totals.Cm)


def test_refused_pressure_solution_has_no_moment_read():
    ac, cond, st = _case(n=3, shape="0012")
    args = ac, [cond, replace(cond, alpha=0.)], replace(st, panel_kutta="pressure")
    with pytest.warns(RuntimeWarning, match="Pressure Kutta"):
        refused, solved = solve_viscous(*args, LinearAirfoil(), model="panel3d",
                                        decambering="fixed_lift", max_iter=0)
    assert refused.details["panel_result"].kutta_error
    assert refused.details["moment_applied"] is None and np.isnan(refused.totals.CL)
    assert solved.details["moment_applied"].all()


@pytest.mark.parametrize("model", MODELS)
def test_held_polar_end_is_not_a_valid_moment(model):
    args = _case(n=4, shape="0012" if model == "panel3d" else None)
    a = np.linspace(-0.1, 0.01, 5)
    polar = TabulatedAirfoil(alpha=a, Cl_data=4 * a, Cd_data=a**2, Cm_data=-0.02)
    base = _base(model, args, polar)
    result = _fixed(model, args, polar)
    assert base.details["outside_table_strips"].all()
    assert not result.details["moment_applied"].any()
    assert set(result.details["strip_flags"]) == {"outside polar table"}
    _same_lift(result, base)


def test_fixed_lift_section_compressibility_warning():
    ac, cond, st = _case()
    cases = [replace(cond, mach=m) for m in (0.2, 0., 0.1)]
    with pytest.warns(RuntimeWarning, match="section compressibility") as caught:
        results = _fixed("vlm", (ac, cases, st), _polar())
    assert sum("section compressibility" in str(w.message) for w in caught) == 1
    for result, case in zip(results, cases, strict=True):
        for notes in (result.details["notes"], result.totals.trust.warnings):
            assert any("section compressibility" in note for note in notes) == bool(case.mach)


@pytest.mark.parametrize("model", MODELS)
def test_live_polar_covers_default_and_inverse_reads(model):
    class Source:
        def polar(self, *, alphas_deg):
            a = np.radians(alphas_deg)
            return TabulatedAirfoil(alpha=a, Cl_data=3 * a, Cd_data=0.01 + a**2, Cm_data=-0.04 + 0.2 * a)

    ac, cond, st = _case(n=4, shape="0012")
    args = ac, replace(cond, alpha=np.radians(8.)), st
    source = Source()
    grid = np.arange(-5., 6.)
    polar = _SourcePolar.wrap(source.polar(alphas_deg=grid), source, grid)
    result = _fixed(model, args, polar)
    assert result.details["polar_extended"]
    assert result.details["moment_applied"].all()
    np.testing.assert_allclose(3 * result.details["alpha_polar"], result.spanwise[0].Cl, rtol=1e-12, atol=1e-14)
    _same_forces(result, _base(model, args, polar))


@pytest.mark.slow
def test_inverse_does_not_extend_the_force_table_again():
    """Limit the iteration to expose a lift beyond the live table at an interior angle."""
    class Source:
        def polar(self, **kwargs):
            pytest.fail("The force lookup is inside the source grid.")

    grid = np.arange(-5., 6.)
    a = np.radians(grid)
    polar = _SourcePolar.wrap(TabulatedAirfoil(alpha=a, Cl_data=3 * a, Cd_data=a**2, Cm_data=-0.02),
                              Source(), grid)
    args = _case()
    with pytest.warns(RuntimeWarning, match="did not converge"):
        base = solve_viscous(*args, polar, max_iter=0)
        result = solve_viscous(*args, polar, max_iter=0, decambering="fixed_lift")
    _same_lift(result, base)
    assert not result.details["outside_table_strips"].any()
    outside = result.spanwise[0].Cl > max(polar.Cl_data)
    assert outside.any()
    np.testing.assert_array_equal(result.details["moment_applied"], ~outside)
    assert np.all(np.array(result.details["strip_flags"])[outside] == "outside polar table")


@pytest.mark.slow
def test_cambered_long_wing_pressure_moment():
    ac, cond, st = _case(half=100., n=16, shape="2412")
    args = ac, cond, replace(st, panel_kutta="pressure", panel_backend="numba")
    polar = _polar()
    result = _fixed("panel3d", args, polar)
    _same_forces(result, _base("panel3d", args, polar))
    sw = result.spanwise[0]
    i = np.argmin(abs(sw.y))
    assert result.details["moment_applied"][i]
    assert sw.Cm_section[i] == pytest.approx(polar.Cm(result.details["alpha_polar"][i]), abs=0.001, rel=0)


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
    base = _base(model, (ac, cond, st), LinearAirfoil(Cm0=0.03))
    _same_forces(result, base)
    assert np.max(abs(base.spanwise[0].Cm_section - 0.03)) > 1e-4
    np.testing.assert_allclose(result.spanwise[0].Cm_section, base.spanwise[0].Cm_section, rtol=1e-12, atol=1e-14)
    for key in ("Cl", "Cm", "Cn"):
        assert getattr(result.totals, key) == pytest.approx(getattr(base.totals, key), rel=1e-12, abs=1e-14)


def test_resolved_vlm_camber_counts_only_once():
    """The 2D lattice already carries the camber moment of the mean line."""
    args = _case(shape="2412")
    result = _fixed("vlm", args, LinearAirfoil(Cm0=0.0))
    base = _base("vlm", args, LinearAirfoil(Cm0=0.0))
    _same_forces(result, base)
    np.testing.assert_array_equal(base.spanwise[0].Cm_section, np.zeros(12))
    assert np.all(result.details["cm_section_inviscid"] < -0.04)
    np.testing.assert_array_equal(result.details["delta_cm"], -result.details["cm_section_inviscid"])
    assert abs(result.totals.Cm) < 0.01


def test_matching_flat_section_requires_no_lift_correction():
    args = _case()
    base = _base("vlm", args, LinearAirfoil())
    result = _fixed("vlm", args, LinearAirfoil(Cm0=-0.04))
    _same_forces(result, base)
    np.testing.assert_array_equal(result.details["delta"], np.zeros_like(base.spanwise[0].Cl))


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
    _same_forces(result, _base("vlm", args, Source()))
    assert not np.any(result.details["strip_circulation_lift"])
    np.testing.assert_allclose(_polar().Cl(result.details["alpha_polar"]), result.spanwise[0].Cl,
                               rtol=1e-12, atol=1e-14)


def test_fixed_lift_preserves_pressure_kutta_solution():
    ac, cond, settings = _case(shape="2412")
    args = ac, cond, replace(settings, panel_kutta="pressure", panel_backend="numba")
    polar = _polar()
    base = _base("panel3d", args, polar)
    result = _fixed("panel3d", args, polar)
    _same_forces(result, base)
    d = result.details
    assert d["panel_result"].kutta_residual < 1e-8
    assert np.all(d["moment_applied"])
    np.testing.assert_allclose(polar.Cl(d["alpha_polar"]), base.spanwise[0].Cl, rtol=1e-12, atol=1e-14)
    pressure = _base("panel3d", args, replace(polar, Cm_data=None))
    assert abs(result.totals.Cm - pressure.totals.Cm) > 1e-3


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("model", MODELS)
def test_calibrated_polar_cuda(model):
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    device, precision = gpu.get_device(), gpu._precision
    ac, case, st = _case(n=4, shape="0012" if model == "panel3d" else None, cm=-0.012)
    args = ac, case, replace(st, panel_backend="gpu", n_chord=8)
    polar = _CalibratedLine(a0=6., Cm0=np.nan)
    polar.scale = 0.8
    try:
        gpu.set_device("gpu")
        for kind in ("float64", "float32"):
            gpu.set_precision(kind)
            base = _base(model, args, polar)
            result = _fixed(model, args, polar)
            assert result.details["dispatch"]["device"] == "gpu"
            assert result.details["dispatch"]["precision"] == kind
            _same_forces(result, base)
            _check_skipped_moment(result, model)
    finally:
        gpu.set_device(device)
        gpu.set_precision(precision)
        gpu.release()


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
        _same_forces(result, _base(model, (ac, case, replace(st, panel_backend="gpu")), _polar()))
        _asymmetric(model, (ac, case, replace(st, panel_backend="gpu")))
        for key in ("alpha_polar", "delta_cm"):
            np.testing.assert_allclose(result.details[key], cpu.details[key], rtol=1e-12, atol=1e-14)
        for key in ("CL", "Cm"):
            assert getattr(result.totals, key) == pytest.approx(getattr(cpu.totals, key), rel=1e-12, abs=1e-14)
        gpu.set_precision("float32")
        single = _fixed(model, (ac, case, replace(st, panel_backend="gpu")), _polar())
        assert single.details["dispatch"]["device"] == "gpu"
        assert single.details["dispatch"]["precision"] == "float32"
        _same_forces(single, _base(model, (ac, case, replace(st, panel_backend="gpu")), _polar()))
        _asymmetric(model, (ac, case, replace(st, panel_backend="gpu")))
        for key in ("alpha_polar", "delta_cm"):
            np.testing.assert_allclose(single.details[key], cpu.details[key], rtol=0, atol=1e-5)
        for key in ("CL", "Cm"):
            assert getattr(single.totals, key) == pytest.approx(getattr(cpu.totals, key), rel=0, abs=1e-5)
    finally:
        gpu.set_device(device)
        gpu.set_precision(precision)
        gpu.release()
