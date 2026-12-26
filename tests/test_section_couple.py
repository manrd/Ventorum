# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""The pure couple of a strip from its section polar (:mod:`ventorum.aero.section_couple`).

A section moment does not change the lift of a linear airfoil, so the couple of a wing is the difference of its
pitching moment with and without the section moment.
"""

from __future__ import annotations

import math
import os

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero import loads
from ventorum.aero.section_couple import couple_coefficient, couple_geometry, section_plane_couple
from ventorum.aero.system import freestream_direction
from ventorum.geometry.controls import flap_moment_derivative

D2R = math.pi / 180.0
CM0 = -0.08
SOLVERS = ("linear", "nonlinear", "vlm1")


def _wing(sweep=0.0, AR=8.0, taper=1.0, cm0=CM0, alpha_L0=0.0, airfoil=None, flap=None, shape=None):
    """Wing with the quarter-chord line swept by *sweep* [deg], mean chord 1 m and the span AR [m]."""
    semi = 0.5 * AR
    cr = 2.0 / (1.0 + taper)
    ct = cr * taper
    x_tip = 0.25 * cr + semi * math.tan(sweep * D2R) - 0.25 * ct
    af = airfoil or vt.LinearAirfoil(alpha_L0=alpha_L0, Cm0=cm0)
    extra = {} if shape is None else {"shape": shape}
    sections = [vt.WingSection(0.0, cr, x_le=0.0, airfoil=af, **extra),
                vt.WingSection(1.0, ct, x_le=x_tip, airfoil=af, **extra)]
    controls = [] if flap is None else [vt.ControlSurface(name="flap", eta_start=0.0, eta_end=1.0,
                                                          hinge_x_c=flap[0], deflection=flap[1])]
    return vt.LiftingSurface(name="wing", semi_span=semi, sections=sections, controls=controls)


def _settings(solver, n=16, **kw):
    if solver == "vlm1":
        return vt.SolverSettings(solver_type="vlm", n_panels=n, n_chord=1, **kw)
    if solver == "vlm":
        return vt.SolverSettings(solver_type="vlm", n_panels=n, **kw)
    return vt.SolverSettings(solver_type=solver, n_panels=n, tolerance=1e-12, **kw)


def _solve(wing, solver, alpha=4.0, beta=0.0, n=16, n_chord=None, **kw):
    cond = vt.FlightCondition(V_inf=30.0, alpha=alpha * D2R, beta=beta * D2R, **kw)
    settings = _settings(solver, n) if n_chord is None else _settings(solver, n, n_chord=n_chord)
    return vt.analyze(wing, cond, settings)


def _spanwise(result, name):
    return np.concatenate([getattr(s, name) for s in result.spanwise])


def _couple(result, result_without):
    """Pitching moment of the section moments [-] and the lift of both results."""
    assert np.array_equal(_spanwise(result, "gamma"), _spanwise(result_without, "gamma"))
    return result.totals.Cm - result_without.totals.Cm


def test_coefficient_keeps_bits_without_sweep():
    cm = np.array([-0.07, 0.013, -0.0, 0.0])
    cm0 = np.array([-0.05, 0.2, -0.1, 0.0])
    one = np.ones(4)
    out = couple_coefficient(cm, cm0, one, np.zeros(4), one)
    assert np.array_equal(out, cm)


def test_rectangular_wing_without_sideslip_keeps_the_polar_moment():
    result = _solve(_wing(), "linear")
    geometry = couple_geometry(result.details["lattice"])
    assert np.all(geometry.cos_mid == 1.0) and np.all(geometry.axis == (0.0, 1.0, 0.0))
    assert np.all(_spanwise(result, "Cm_section") == CM0)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("sweep", [-30.0, 30.0, 45.0])
def test_swept_wing_couple_has_the_cosine_of_the_sweep(solver, sweep):
    # The normal section of a swept wing is more cambered by 1 / cos L, and its
    # chord and speed are smaller by cos L. The couple has one cosine.
    couple = _couple(_solve(_wing(sweep), solver), _solve(_wing(sweep, cm0=0.0), solver))
    assert couple == pytest.approx(math.cos(sweep * D2R) * CM0, rel=1e-12)


@pytest.mark.parametrize("solver", SOLVERS)
def test_sideslip_uses_the_speed_in_the_section_plane(solver):
    # Rectangular wing: the couple has the onset speed normal to the span, and no roll.
    result, plain = _solve(_wing(), solver, beta=15.0), _solve(_wing(cm0=0.0), solver, beta=15.0)
    assert _couple(result, plain) == pytest.approx(math.cos(15.0 * D2R) ** 2 * CM0, rel=1e-12)
    assert result.totals.Cl == pytest.approx(plain.totals.Cl, abs=1e-15)
    assert result.totals.Cn == pytest.approx(plain.totals.Cn, abs=1e-15)


@pytest.mark.parametrize("solver", ["linear", "nonlinear"])
def test_moment_that_follows_the_lift_gets_no_second_cosine(solver):
    # A polar Cm = Cm0 + k Cl on a long swept wing: the couple is cos L Cm0 plus
    # k times the strip lift. The lift part moves the load on the chord, and the
    # lift has its cosine already.
    k = 0.3
    sweep = 45.0
    alpha = np.radians(np.arange(-12.0, 13.0))
    lift = 2.0 * np.pi * (alpha + 4.0 * D2R)
    polar = {key: vt.TabulatedAirfoil(alpha=alpha, Cl_data=lift, Cd_data=np.zeros_like(alpha), Cm_data=cm)
             for key, cm in (("k", CM0 + k * lift), ("none", np.zeros_like(alpha)))}
    result = _solve(_wing(sweep, AR=40.0, airfoil=polar["k"]), solver, n=20)
    plain = _solve(_wing(sweep, AR=40.0, airfoil=polar["none"]), solver, n=20)
    # The lift of the polar at the section angle of the strip. The linear line
    # has the strip lift itself. The nonlinear line takes its lift at the local
    # speed, which the induced velocity changes by a small part.
    section_lift = 2.0 * np.pi * (_spanwise(result, "alpha_eff") + 4.0 * D2R)
    expected = math.cos(sweep * D2R) * CM0 + k * section_lift
    np.testing.assert_allclose(_spanwise(result, "Cm_section"), expected, rtol=1e-12)
    np.testing.assert_allclose(section_lift, _spanwise(result, "Cl"), rtol=1e-12 if solver == "linear" else 1e-2)
    lattice = result.details["lattice"]
    weight = lattice.chord**2 * lattice.width / np.sum(lattice.chord * lattice.width) / result.c_ref
    assert _couple(result, plain) == pytest.approx(np.sum(weight * expected), rel=1e-10)


def test_sideslip_couple_of_a_lifting_line_follows_the_section_plane_of_each_half():
    # Flat swept wing at alpha = 0: |U_s| / V = cos(L -+ b) / cos L on the two halves.
    sweep, beta = 30.0, 10.0
    result = _solve(_wing(sweep, alpha_L0=-4.0 * D2R), "linear", alpha=0.0, beta=beta)
    lattice = result.details["lattice"]
    side = np.where(lattice.strip_is_right, 1.0, -1.0)
    ratio = np.cos((sweep - side * beta) * D2R) / math.cos(sweep * D2R)
    np.testing.assert_allclose(_spanwise(result, "Cm_section"), ratio**2 * math.cos(sweep * D2R) * CM0,
                               rtol=1e-12)


def _strip_couples(result):
    """Moment of the panel forces of each strip about its quarter-chord line, about the span axis [N m]."""
    d = result.details
    lat, cond = d["lattice"], result.condition
    G = np.asarray(d["gamma"], float).reshape(1, -1)
    start, end = loads.leg_segments(lat)
    mids = 0.5 * (start + end)
    points = [lat.force_points, *mids.reshape(-1, lat.n_panels, 3)]
    swap = [0, 2, 1] if len(points) == 3 else [0, 2, 1, 4, 3]
    v = [np.empty((1, lat.n_panels, 3)) for _ in points]
    loads._near_field_velocity_batch(lat, G, [cond], [None], np.asarray(d["wake_dir"], float).reshape(1, 3), points,
                                     swap, True, v)
    U = cond.V_inf * freestream_direction(cond.alpha, cond.beta)
    force = cond.rho * G[0][:, None] * np.cross(U + v[0][0], lat.b - lat.a)
    normal, scale, _ = loads.leg_force_rules(lat)
    normal, scale = normal.reshape(-1, 3), scale.reshape(-1)
    g_leg = np.tile(loads.leg_strength(lat, G)[0], len(points) - 1)
    u_leg = U + np.concatenate([x[0] for x in v[1:]])
    u_leg -= np.sum(u_leg * normal, axis=1)[:, None] * normal
    leg_force = cond.rho * (g_leg * scale)[:, None] * np.cross(u_leg, (end - start).reshape(-1, 3))
    points = np.concatenate([lat.force_points, mids.reshape(-1, 3)])
    forces = np.concatenate([force, leg_force])
    strip = np.tile(lat.panel_strip, len(v))
    axis = couple_geometry(lat).axis
    along = np.sum((points - lat.qc_mid[strip]) * axis[strip], axis=1) / np.sum(lat.dl[strip] * axis[strip], axis=1)
    arm = points - (lat.qc_mid[strip] + along[:, None] * lat.dl[strip])
    out = np.zeros(lat.n_strips)
    np.add.at(out, strip, np.sum(np.cross(arm, forces) * axis[strip], axis=1))
    return out


def _mid_couple(result, values):
    """Couple coefficient of the strips between 0.3 and 0.6 of the semi-span, on q c^2 w."""
    lat = result.details["lattice"]
    eta = np.abs(lat.eta)
    sel = (eta > 0.3) & (eta < 0.6)
    q = 0.5 * result.condition.rho * result.condition.V_inf**2
    return np.sum(values[sel]) / (q * np.sum(lat.chord[sel] ** 2 * lat.width[sel]))


def test_long_swept_wing_has_the_camber_couple_of_the_mean_line_lattice():
    # Long wing, mid-span: the lattice on the NACA 4412 mean line at zero lift
    # gives the couple cos L of that of the straight wing, as the lifting line.
    sweep = 45.0
    ratios = []
    for angle in (sweep, 0.0):
        wing = _wing(angle, AR=30.0, shape="4412", alpha_L0=-4.15 * D2R, cm0=-0.106)
        lat = _solve(wing, "vlm", alpha=-4.3, n=30, n_chord=8)
        line = _solve(wing, "linear", alpha=-4.15, n=30)
        ratios.append((_mid_couple(lat, _strip_couples(lat)),
                       np.sum(_spanwise(line, "Cm_section")) / line.details["lattice"].n_strips))
    lattice_ratio, line_ratio = ratios[0][0] / ratios[1][0], ratios[0][1] / ratios[1][1]
    assert line_ratio == pytest.approx(math.cos(sweep * D2R), rel=1e-12)
    assert lattice_ratio == pytest.approx(line_ratio, rel=5e-3)


def test_flap_part_of_the_couple_follows_the_hinge_line():
    # Section mode on a tapered swept wing: the camber couple takes the sweep of
    # the mid-chord line, the flap couple that of the hinge line.
    sweep, taper, hinge, delta, cm_camber = 40.0, 0.3, 0.75, 8.0 * D2R, -0.05
    wing = _wing(sweep, AR=6.0, taper=taper, cm0=cm_camber, flap=(hinge, delta))
    result = _solve(wing, "linear", n=12)
    lat = result.details["lattice"]
    cr, ct = 2.0 / (1.0 + taper), 2.0 * taper / (1.0 + taper)

    def cosine(fraction):
        slope = math.tan(sweep * D2R) + (fraction - 0.25) * (ct - cr) / 3.0
        return 1.0 / math.hypot(1.0, slope)

    np.testing.assert_allclose(couple_geometry(lat).cos_mid, cosine(0.5), rtol=1e-12)
    expected = cosine(0.5) * cm_camber + cosine(hinge) * flap_moment_derivative(hinge) * delta
    np.testing.assert_allclose(_spanwise(result, "Cm_section"), expected, rtol=1e-12)


def test_cambered_fin_couple_acts_about_its_span_axis():
    # A vertical fin in the x-z plane: the couple is a yawing moment only, with
    # the sign and size of the couple of the mean-line lattice.
    def fin(cm0, shape=None, alpha_L0=0.0):
        af = vt.LinearAirfoil(alpha_L0=alpha_L0, Cm0=cm0)
        extra = {} if shape is None else {"shape": shape}
        sections = [vt.WingSection(0.0, 1.0, x_le=0.0, airfoil=af, **extra),
                    vt.WingSection(1.0, 1.0, x_le=0.0, airfoil=af, **extra)]
        return vt.LiftingSurface(name="fin", semi_span=6.0, sections=sections, is_symmetric=False,
                                 dihedral=90.0 * D2R)

    ref = (0.25, 0.0, 0.0)

    def solve(wing, solver):
        aircraft = vt.Aircraft(surfaces=[wing], ref_point=np.array(ref))
        return vt.analyze(aircraft, vt.FlightCondition(V_inf=30.0, alpha=0.0), _settings(solver, 20, n_chord=8)
                          if solver == "vlm" else _settings(solver, 20))

    line, plain = solve(fin(-0.106), "linear"), solve(fin(0.0), "linear")
    couple = line.totals.Cn - plain.totals.Cn
    assert line.totals.Cm == pytest.approx(plain.totals.Cm, abs=1e-15)
    assert line.totals.Cl == pytest.approx(plain.totals.Cl, abs=1e-15)
    cambered = solve(fin(-0.106, shape="4412", alpha_L0=-4.15 * D2R), "vlm")
    flat = solve(fin(0.0, shape="0012"), "vlm")
    assert couple != 0.0 and couple == pytest.approx(cambered.totals.Cn - flat.totals.Cn, rel=0.1)


@pytest.mark.parametrize("model,n_chord", [("vlm", 4), ("llt", None)])
def test_coupling_moment_at_fixed_lift_takes_the_sweep_factor(model, n_chord):
    from ventorum.viscous.alpha_correction import solve_viscous

    sweep = 35.0
    wing = _wing(sweep, alpha_L0=-2.0 * D2R)
    settings = _settings("linear") if model == "llt" else vt.SolverSettings(solver_type="vlm", n_panels=16,
                                                                             n_chord=n_chord)
    results = [solve_viscous(wing, vt.FlightCondition(V_inf=30.0, alpha=4.0 * D2R), settings,
                             vt.LinearAirfoil(alpha_L0=-2.0 * D2R, Cm0=cm0), model=model, decambering="fixed_lift")
               for cm0 in (-0.12, -0.02)]
    change = results[0].totals.Cm - results[1].totals.Cm
    assert change == pytest.approx(math.cos(sweep * D2R) * (-0.10), rel=1e-9)


def test_harmonic_mean_time_march_and_relaxed_wake_use_the_same_couple():
    from ventorum.solvers.relaxed_wake import relax_wake

    sweep = 30.0
    aircraft = [vt.Aircraft(surfaces=[_wing(sweep, AR=6.0, cm0=cm0)]) for cm0 in (CM0, 0.0)]
    cond = vt.FlightCondition(V_inf=30.0, alpha=4.0 * D2R)
    settings = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=2)
    expected = math.cos(sweep * D2R) * CM0

    harmonic = [vt.dynamic_derivatives(a, cond, settings, k=(0.0,)) for a in aircraft]
    assert harmonic[0].Cm0 - harmonic[1].Cm0 == pytest.approx(expected, rel=1e-10)
    assert harmonic[0].k0["Cm_alpha"] == pytest.approx(harmonic[1].k0["Cm_alpha"], abs=1e-10)

    marches = [vt.time_response(a, cond, settings, n_steps=3, initial_wake="steady") for a in aircraft]
    assert marches[0].Cm[-1] - marches[1].Cm[-1] == pytest.approx(expected, rel=1e-10)

    relaxed = [relax_wake(vt.analyze(a, cond, settings), length=1.0, step=0.5, max_iterations=1) for a in aircraft]
    assert relaxed[0].totals.Cm - relaxed[1].totals.Cm == pytest.approx(expected, rel=1e-10)


def test_pitch_damping_of_one_panel_keeps_its_value_on_a_swept_wing():
    # The one-panel pitch damping takes no sweep factor. Its value is the
    # thin-airfoil term at the speed of the three-quarter chord.
    result = _solve(_wing(45.0, cm0=0.0), "vlm1", q=0.4)
    lat, cond = result.details["lattice"], result.condition
    omega = np.array([-cond.p, cond.q, -cond.r])
    p34 = lat.qc_mid + 0.5 * lat.chord[:, None] * lat.chord_dir
    u34 = cond.V_inf * freestream_direction(cond.alpha, cond.beta) - np.cross(omega, p34)
    slope = -np.sum(lat.normal * np.cross(omega, lat.chord_dir), axis=1)
    damping = -(math.pi / 8.0) * slope * lat.chord / np.linalg.norm(u34, axis=1)
    np.testing.assert_allclose(_spanwise(result, "Cm_section"), damping, rtol=1e-12)


def test_flap_term_is_left_out_on_a_mean_line_strip():
    lat = _solve(_wing(30.0, flap=(0.7, 0.1)), "vlm1").details["lattice"]
    covered = section_plane_couple(lat, freestream_direction(0.0), np.zeros(lat.n_strips),
                                   np.zeros(lat.n_strips), couple_geometry(lat).flap_cm)
    assert np.any(covered != 0.0)
    lat.geometric_camber = np.ones(lat.n_strips, dtype=bool)
    masked = section_plane_couple(lat, freestream_direction(0.0), np.zeros(lat.n_strips),
                                  np.zeros(lat.n_strips), couple_geometry(lat).flap_cm)
    assert np.all(masked == 0.0)


def _need_gpu():
    if not gpu.available():
        pytest.skip(f"GPU pipeline unavailable: {gpu.unavailable_reason()}")
    if os.environ.get("VENTORUM_DEVICE", "").strip().lower() == "cpu":
        pytest.skip("VENTORUM_DEVICE=cpu selects CPU device.")


@pytest.fixture
def gpu_settings():
    """Restore the device, the precision and the kernels after a GPU test."""
    _need_gpu()
    old = gpu.get_device(), gpu._precision, gpu._kernels
    yield
    gpu.set_device(old[0])
    gpu.set_precision(old[1])
    gpu._kernels = old[2]


def _table(alpha_L0=-3.0 * D2R):
    """Polar whose moment changes with the angle, with a zero-lift angle that is not zero."""
    alpha = np.radians(np.arange(-15.0, 16.0))
    lift = 5.8 * (alpha - alpha_L0)
    return vt.TabulatedAirfoil(alpha=alpha, Cl_data=lift, Cd_data=0.008 + 0.0 * alpha,
                               Cm_data=-0.05 + 0.04 * lift + 0.2 * alpha**2)


@pytest.mark.gpu
@pytest.mark.parametrize("kernels", ["warp", "torch"])
@pytest.mark.parametrize("solver", ["linear", "nonlinear", "vlm1", "vlm"])
@pytest.mark.parametrize("section", ["linear", "table"])
def test_gpu_couple_equals_the_cpu_couple(gpu_settings, solver, kernels, section):
    if kernels == "warp" and not gpu.warp_available():
        pytest.skip("Warp cannot run here.")
    wing = _wing(30.0, taper=0.5, alpha_L0=-2.0 * D2R, flap=(0.75, 0.1),
                 airfoil=_table() if section == "table" else None)
    cond = vt.FlightCondition(V_inf=30.0, alpha=4.0 * D2R, beta=8.0 * D2R, p=0.2, q=0.3, r=0.1, h=4.0)
    settings = _settings(solver, 12, n_chord=4) if solver == "vlm" else _settings(solver, 12)
    results = []
    for device in ("cpu", "gpu"):
        gpu.set_device(device)
        gpu.set_precision("float64")
        gpu.set_kernel_backend(kernels if device == "gpu" else "auto")
        results.append(vt.analyze(wing, cond, settings))
    cpu, out = results
    for name in ("Cm", "Cl", "Cn"):
        assert getattr(out.totals, name) == pytest.approx(getattr(cpu.totals, name), abs=1e-12)
    np.testing.assert_allclose(_spanwise(out, "Cm_section"), _spanwise(cpu, "Cm_section"), atol=1e-12)
