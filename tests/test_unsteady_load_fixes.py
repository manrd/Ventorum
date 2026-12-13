# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Regression checks for section moments, control seals and ground images."""

from dataclasses import replace

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero.loads import leg_force_rules, leg_segments
from ventorum.geometry.lattice import build_lattice
from ventorum.unsteady.harmonic import _HarmonicRingSystem
from ventorum.unsteady.rings import build_ring_lattice
from ventorum.unsteady.timedomain import (
    _build_control_rig,
    _build_dynamic_control_rig,
    _compute_flap_velocities,
    _deform_body_geometry,
    _solve_time_rings,
)

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

SETTINGS = vt.SolverSettings(n_panels=4, n_chord=4, spacing="uniform", chord_spacing="uniform")
CONDITION = vt.FlightCondition(V_inf=25.0, alpha=np.radians(3.0))


@pytest.fixture(params=["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def device(request):
    if request.param == "gpu" and not gpu.available():
        pytest.skip("CUDA is not available")
    previous, precision = gpu.get_device(), gpu._precision
    gpu.set_device(request.param)
    gpu.set_precision("float64")
    yield request.param
    gpu.release()
    gpu.set_device(previous)
    gpu.set_precision(precision)


def _aircraft(cm0=0.0, *, shape=None, tabulated=False, cm_slope=0.0):
    if tabulated:
        alpha = np.linspace(-0.3, 0.3, 13)
        airfoil = vt.TabulatedAirfoil(
            alpha=alpha, Cl_data=2 * np.pi * alpha, Cd_data=np.zeros_like(alpha),
            Cm_data=cm0 + cm_slope * alpha,
        )
    else:
        airfoil = vt.LinearAirfoil(Cm0=cm0)
    wing = vt.LiftingSurface(
        semi_span=3.0,
        sections=[vt.WingSection(0.0, 1.0, airfoil=airfoil, shape=shape),
                  vt.WingSection(1.0, 1.0, airfoil=airfoil, shape=shape)],
    )
    return vt.Aircraft(surfaces=[wing], ref_point=np.array([0.25, 0.0, 0.0]))


@pytest.mark.parametrize("tabulated", [False, True])
def test_polar_section_moment_matches_steady_increment(device, tabulated):
    runs = [vt.time_response(_aircraft(cm, tabulated=tabulated), CONDITION, SETTINGS,
                             n_steps=2, initial_wake="steady", initial_wake_length=3.0)
            for cm in (0.0, -0.05)]
    expected = runs[1].base.totals.Cm - runs[0].base.totals.Cm
    assert expected == pytest.approx(-0.05, abs=1e-13)
    np.testing.assert_allclose(runs[1].Cm - runs[0].Cm, expected, rtol=1e-11, atol=1e-13)
    assert runs[1].device == device


def test_geometric_camber_does_not_add_polar_moment(device):
    runs = [vt.time_response(_aircraft(cm, shape="2412"), CONDITION, SETTINGS, n_steps=1)
            for cm in (0.0, -0.05)]
    np.testing.assert_array_equal(runs[1].Cm, runs[0].Cm)


def test_section_moment_uses_local_onset_pressure(device):
    # A forward speed of 5 m/s raises the relative onset from 25 to 30 m/s.
    runs = [vt.time_response(_aircraft(cm), CONDITION, SETTINGS, n_steps=2,
                             motion={"x": lambda t: -5.0 * t})
            for cm in (0.0, -0.05)]
    np.testing.assert_allclose(runs[1].Cm - runs[0].Cm, -0.05 * (30.0 / 25.0) ** 2,
                               rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("motion", [{"z": lambda t: 0.3}, {"pitch": lambda t: 0.02}])
def test_frozen_flight_offset_matches_prescribed_ground_loads(device, motion):
    condition = vt.FlightCondition(V_inf=25.0, alpha=np.radians(4.0), h=0.5)
    args = (_aircraft(), condition, SETTINGS)
    kwargs = dict(n_steps=2, motion=motion, initial_wake="steady", initial_wake_length=3.0)
    prescribed = vt.time_response(*args, **kwargs)
    frozen = vt.free_flight(*args, mass=80.0, inertia=np.diag([16.0, 24.0, 36.0]), dofs=(), **kwargs)
    for name in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
        np.testing.assert_allclose(getattr(frozen, name), getattr(prescribed, name), rtol=1e-11, atol=1e-13)
    assert frozen.device == device


def _sealed_controls(inner=0.0, outer=0.0, *, shape=None):
    wing = vt.LiftingSurface(
        semi_span=3.0,
        controls=[vt.ControlSurface("inner", 0.0, 0.5, 0.6, inner),
                  vt.ControlSurface("outer", 0.5, 1.0, 0.8, outer)],
        sections=[vt.WingSection(0.0, 1.0, shape=shape), vt.WingSection(1.0, 1.0, shape=shape)],
    )
    return vt.Aircraft(surfaces=[wing], ref_point=np.array([0.25, 0.0, 0.0]))


@pytest.mark.parametrize("shape", [None, "2412"])
@pytest.mark.parametrize("initial,command", [((0.0, 0.0), (0.05, 0.15)), ((0.05, 0.15), (0.0, 0.0))])
def test_transition_control_geometry_matches_builder(shape, initial, command):
    settings = vt.SolverSettings(n_panels=4, n_chord=10, spacing="uniform", chord_spacing="uniform")
    old, new = [build_lattice(_sealed_controls(*angles, shape=shape), settings,
                              n_chord=10, chord_spacing="uniform") for angles in (initial, command)]
    old_rings, new_rings = build_ring_lattice(old), build_ring_lattice(new)
    rig, _, _ = _build_control_rig(
        old, old_rings, leg_force_rules(old)[0],
        dict(zip(("inner", "outer"), [np.full(3, value) for value in command], strict=True)),
        np.arange(3, dtype=float), 1.0,
    )
    moved = _deform_body_geometry(rig, old, old_rings, rig.dd_edges[0])
    expected = (new.a, new.b, new.cp, new.normal_bc, new_rings.corners,
                new_rings.te_left, new_rings.te_right, new.te_left, new.te_right,
                new_rings.side_nodes, new.a_kink, new.b_kink, leg_force_rules(new)[0])
    for actual, reference in zip(moved, expected, strict=True):
        if reference is not None:
            np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=1e-13)


def test_transition_control_loads_match_builder(device):
    settings = vt.SolverSettings(n_panels=4, n_chord=10, spacing="uniform", chord_spacing="uniform")
    commanded = vt.time_response(_sealed_controls(), CONDITION, settings, n_steps=2,
                                 controls={"outer": np.full(3, 0.15)})
    built = vt.time_response(_sealed_controls(outer=0.15), CONDITION, settings, n_steps=2)
    for name in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
        np.testing.assert_allclose(getattr(commanded, name), getattr(built, name), rtol=1e-12, atol=1e-13)


def test_shared_command_keeps_each_signed_baseline():
    """Cancel opposite gains at the left join without losing the built turn [rad]."""
    def build(inner, outer):
        ac = _sealed_controls(inner, outer)
        controls = ac.surfaces[0].controls
        controls[1].name = controls[0].name
        controls[1].symmetric = False
        return build_lattice(ac, SETTINGS, n_chord=4)

    lat = build(0.08, -0.04)
    rings = build_ring_lattice(lat)
    normal = leg_force_rules(lat)[0]
    dynamic, _ = _build_dynamic_control_rig(lat, rings, normal, ["inner"], 3)
    dd, rate = dynamic.edges_for_values({"inner": 0.03}, {"inner": 0.02})
    time = np.arange(3, dtype=float)
    sampled, _, _ = _build_control_rig(lat, rings, normal, {"inner": 0.01 + 0.02 * time}, time, 1.0)
    np.testing.assert_allclose(dd, sampled.dd_edges[1], rtol=0, atol=1e-15)
    np.testing.assert_allclose(rate, sampled.rate_edges[1], rtol=0, atol=1e-15)
    increments, _, _ = _build_control_rig(
        lat, rings, normal, {"inner": np.full(3, 0.03)}, time, 1.0, increments=True,
    )
    for rig, turns, target in ((dynamic, dd, build(0.03, 0.03)),
                               (increments, increments.dd_edges[0], build(0.11, -0.01))):
        moved = _deform_body_geometry(rig, lat, rings, turns)
        for i, expected in ((0, target.a), (1, target.b), (2, target.cp), (3, target.normal_bc)):
            np.testing.assert_allclose(moved[i], expected, rtol=1e-12, atol=1e-13)


def test_harmonic_join_matches_steady_derivatives(device):
    """Differentiate the built normals [-] and points [m] on a tapered wing."""
    ac = _sealed_controls(0.05, -0.03, shape="2412")
    wing = ac.surfaces[0]
    wing.sections[1].chord = 0.55
    wing.sweep_le = 0.2
    wing.controls[1].symmetric = False
    ac.compute_reference_values()
    settings = vt.SolverSettings(n_panels=5, n_chord=10)
    lat = build_lattice(ac, settings, n_chord=10)
    system = _HarmonicRingSystem(lat, CONDITION, S_ref=ac.S_ref, b_ref=ac.b_ref, c_ref=ac.c_ref,
                                 ref_point=ac.ref_point, controls=("outer",))
    assert system.device == device
    mode = system._flap_modes["outer"]
    h = 1e-5  # rad

    def shifted(offset):
        copy = ac.clone()
        copy.set_deflection("outer", -0.03 + offset)
        return build_lattice(copy, settings, n_chord=10)

    plus, minus = shifted(h), shifted(-h)
    dn = (plus.normal_bc - minus.normal_bc) / (2 * h)
    velocity = (plus.cp - minus.cp) / (2 * h)
    np.testing.assert_allclose(mode.rhs_onset, -dn @ system.V_0, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(mode.rhs_rate_coeff, np.sum(velocity * lat.normal_bc, axis=1),
                               rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("shape", [None, "2412"])
def test_transition_control_velocities_differentiate_the_geometry(shape):
    settings = vt.SolverSettings(n_panels=4, n_chord=10, spacing="uniform", chord_spacing="uniform")
    lattice = build_lattice(_sealed_controls(shape=shape), settings, n_chord=10, chord_spacing="uniform")
    rings = build_ring_lattice(lattice)
    time = np.arange(3, dtype=float)
    rig, _, _ = _build_control_rig(
        lattice, rings, leg_force_rules(lattice)[0],
        {"inner": 0.02 * time, "outer": 0.1 + 0.03 * time}, time, 1.0,
    )
    dd, rate = rig.dd_edges[1], rig.rate_edges[1]
    moved = _deform_body_geometry(rig, lattice, rings, dd)
    actual = _compute_flap_velocities(rig, lattice, rings, rate,
                                      moved[0], moved[1], moved[2], moved[7], moved[8], moved[10], moved[11])

    def points(angles):
        geom = _deform_body_geometry(rig, lattice, rings, angles)
        deformed = replace(lattice, a=geom[0], b=geom[1], cp=geom[2],
                           te_left=geom[7], te_right=geom[8],
                           a_te=geom[7][rings.panel_strip], b_te=geom[8][rings.panel_strip],
                           a_kink=geom[10], b_kink=geom[11], geom_cache={})
        starts, ends = leg_segments(deformed)
        load = np.vstack([deformed.force_points, 0.5 * (starts + ends)])
        te = geom[7] + lattice.cp_frac[:, None] * (geom[8] - geom[7])
        return geom[2], load, te

    # The angular increments stay below 3e-5 rad. This step also keeps
    # cancellation in the metre-scale coordinates below the tolerance.
    eps = 1e-3
    plus, minus = points(dd + eps * rate), points(dd - eps * rate)
    for velocity, p_plus, p_minus in zip(actual, plus, minus, strict=True):
        np.testing.assert_allclose(velocity, (p_plus - p_minus) / (2 * eps), rtol=1e-7, atol=2e-11)


def test_free_flight_trim_keeps_the_polar_section_moment(device):
    result = vt.free_flight(
        _aircraft(-0.05), CONDITION, SETTINGS, mass=80.0, inertia=np.eye(3) * 20.0,
        dofs=(), n_steps=1, initial_wake="steady", initial_wake_length=3.0,
    )
    qsc = 0.5 * CONDITION.rho * CONDITION.V_inf ** 2 * result.S_ref * result.c_ref
    assert result.steady_moment_imbalance_body[1] / qsc == pytest.approx(result.Cm[0], abs=1e-13)


def test_tabulated_moment_uses_the_current_effective_angle(device):
    aircraft = _aircraft(-0.05, tabulated=True, cm_slope=0.02)
    result = vt.time_response(aircraft, CONDITION, SETTINGS, n_steps=2, store="strengths")
    clean = vt.time_response(_aircraft(0.0, tabulated=True), CONDITION, SETTINGS, n_steps=2)
    lattice = build_lattice(aircraft, SETTINGS, n_chord=4, chord_spacing="uniform")
    gamma = result.gamma_bound.reshape(lattice.n_strips, lattice.n_chord)[:, -1]
    alpha_eff = lattice.alpha_L0 + 2 * gamma / (CONDITION.V_inf * lattice.chord * lattice.a0)
    expected = np.sum(lattice.width * lattice.chord ** 2 * (-0.05 + 0.02 * alpha_eff))
    expected /= result.S_ref * result.c_ref
    assert result.Cm[-1] - clean.Cm[-1] == pytest.approx(expected, abs=1e-13)


def test_polar_moment_axis_follows_a_rolled_wing(device):
    angle = 0.2
    condition = vt.FlightCondition(V_inf=25.0, alpha=0.0)
    runs = [vt.time_response(_aircraft(cm), condition, SETTINGS, n_steps=1,
                             motion={"roll": np.full(2, angle)}) for cm in (0.0, -0.05)]
    np.testing.assert_allclose(runs[1].Cm - runs[0].Cm, -0.05 * np.cos(angle), atol=1e-13, rtol=1e-12)
    np.testing.assert_allclose(runs[1].Cn - runs[0].Cn, -0.05 * np.sin(angle) / runs[1].b_ref,
                               atol=1e-13, rtol=1e-12)


@pytest.mark.parametrize("alpha_deg,n_chord,swept", [
    (3, 8, False), (6, 8, False), (3, 16, False), (6, 16, False),
    (6, 6, False), (6, 6, True),
])
def test_sealed_flap_derivatives_at_incidence(device, alpha_deg, n_chord, swept):
    """Check control slopes [1/rad] with fixed and moved chordwise nodes."""
    ac = _aircraft()
    wing = ac.surfaces[0]
    if n_chord == 6:
        ac.ref_point[0] = 0.3
    if swept:
        wing.sweep_le = np.radians(20.0)
        wing.dihedral = np.radians(5.0)
        wing.sections[0].chord, wing.sections[1].chord = 1.2, 0.7
        wing.sections[1].twist = np.radians(-2.0)
        for section in wing.sections:
            section.airfoil = vt.LinearAirfoil(alpha_L0=np.radians(-2.0), Cm0=-0.05)
    wing.controls = [
        vt.ControlSurface("flap", 0.0, 0.5, 0.7 if swept else 0.5),
        vt.ControlSurface("aileron", 0.5, 1.0, 0.8 if swept else 0.875, symmetric=False),
    ]
    settings = vt.SolverSettings(n_panels=6 if n_chord == 6 else 5, n_chord=n_chord,
                                 spacing="uniform", chord_spacing="uniform")
    condition = vt.FlightCondition(V_inf=20.0, alpha=np.radians(alpha_deg))
    steady = vt.control_derivatives(ac, condition, settings, controls=["flap"], step_deg=0.5,
                                    hinge_alpha=False).derivatives["flap"]
    # At the join the finite turn changes the leg velocities nonlinearly.
    # Use a small step for the derivative at zero deflection.
    linear = vt.control_derivatives(ac, condition, settings, controls=["flap"], step_deg=0.01,
                                    hinge_alpha=False).derivatives["flap"]
    step = np.radians(0.5)
    minus, plus = [vt.time_response(ac, condition, settings, n_steps=1, initial_wake="steady",
                                    controls={"flap": np.full(2, angle)}) for angle in (-step, step)]
    names = ["flap", "aileron"] if swept else ["flap"]
    harmonic = vt.dynamic_derivatives(ac, condition, settings, controls=names)
    assert minus.device == plus.device == harmonic.device == device
    slopes = [(getattr(plus, c)[0] - getattr(minus, c)[0]) / (2 * step) for c in ("CL", "Cm")]
    limits = [harmonic.k0[f"{c}_delta_flap"] for c in ("CL", "Cm")]
    # The ring wake starts a quarter panel aft of the physical trailing edge.
    np.testing.assert_allclose(slopes, [steady.CL, steady.Cm], rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(limits, [linear.CL, linear.Cm], rtol=1e-3, atol=1e-4)
    if swept:
        steady, linear = [
            vt.control_derivatives(ac, condition, settings, controls=["aileron"], step_deg=d,
                                   hinge_alpha=False).derivatives["aileron"] for d in (0.5, 0.01)
        ]
        minus, plus = [vt.time_response(ac, condition, settings, n_steps=1, initial_wake="steady",
                                       controls={"aileron": np.full(2, angle)}) for angle in (-step, step)]
        assert minus.device == plus.device == device
        slopes = [(getattr(plus, c)[0] - getattr(minus, c)[0]) / (2 * step) for c in ("Cl", "Cn")]
        limits = [harmonic.k0[f"{c}_delta_aileron"] for c in ("Cl", "Cn")]
        # Measured relative residuals with the default wake offset: march
        # against harmonic 7e-5 (Cl) and 3.5e-3 (Cn); march against the
        # steady difference 2.3e-3 (Cl) and 2.4e-3 (Cn); harmonic against
        # the steady slope 2.3e-3 (Cl) and 5.5e-3 (Cn). Cn is small here.
        np.testing.assert_allclose(slopes[0], limits[0], rtol=2e-4, atol=1e-6)
        np.testing.assert_allclose(slopes[1], limits[1], rtol=5e-3, atol=1e-6)
        np.testing.assert_allclose(slopes, [steady.Cl, steady.Cn], rtol=3.5e-3, atol=1e-6)
        np.testing.assert_allclose(limits[0], linear.Cl, rtol=3.5e-3, atol=1e-6)
        np.testing.assert_allclose(limits[1], linear.Cn, rtol=7e-3, atol=1e-6)

        # The offset alone changes the outboard roll slope by 0.2 % even
        # without a flap. Compare both moments at the horseshoe wake origin
        # as in test_k0_flap_limit_matches_control_derivatives.
        ac.compute_reference_values()
        lattice = build_lattice(ac, settings, n_chord=n_chord, chord_spacing="uniform")
        refs = dict(S_ref=ac.S_ref, b_ref=ac.b_ref, c_ref=ac.c_ref,
                    ref_point=ac.ref_point, te_extension_fraction=0.0)
        system = _HarmonicRingSystem(lattice, condition, controls=("aileron",), **refs)
        minus, plus = [_solve_time_rings(lattice, condition, n_steps=1, initial_wake="steady",
                                         controls={"aileron": np.full(2, angle)}, **refs)
                       for angle in (-step, step)]
        assert minus.device == plus.device == system.device == device
        slopes = [(getattr(plus, c)[0] - getattr(minus, c)[0]) / (2 * step) for c in ("Cl", "Cn")]
        limits = [getattr(system.k0_controls["aileron"], c) for c in ("Cl", "Cn")]
        # Without the offset, the sealed case keeps a residual of 1.0e-3
        # (Cl) and 9.3e-3 (Cn) for the march and 9.7e-4 and 1.25e-2 for the
        # harmonic limit. Without the seal the Cl residual is below 1e-4.
        # The residual grows with the vortex core radius at the seal.
        np.testing.assert_allclose(slopes[0], steady.Cl, rtol=1.5e-3, atol=1e-6)
        np.testing.assert_allclose(slopes[1], steady.Cn, rtol=1.2e-2, atol=1e-6)
        np.testing.assert_allclose(limits[0], linear.Cl, rtol=1.5e-3, atol=1e-6)
        np.testing.assert_allclose(limits[1], linear.Cn, rtol=1.6e-2, atol=1e-6)


@pytest.mark.parametrize("height", [None, 0.7])
def test_moving_off_grid_seal_matches_built_turn(device, height):
    """Check the first turn and the control increment [rad] at each pose."""
    settings = vt.SolverSettings(n_panels=4, n_chord=6, spacing="uniform", chord_spacing="uniform")
    condition = vt.FlightCondition(V_inf=20.0, alpha=np.radians(6.0), h=height)
    command = np.radians([2.0, 2.0, 2.0, 3.0])
    args = dict(n_steps=3, initial_wake="steady", initial_wake_length=4.0,
                motion={"pitch": np.radians([0.0, 0.0, 0.1, 0.2])})
    varying = vt.time_response(_sealed_controls(), condition, settings, controls={"inner": command}, **args)
    built = vt.time_response(_sealed_controls(inner=command[0]), condition, settings, **args)
    assert varying.device == built.device == device
    for name in ("CL", "Cm", "strip_cl"):
        np.testing.assert_allclose(getattr(varying, name)[:2], getattr(built, name)[:2], rtol=1e-11, atol=1e-13)
    assert abs(varying.Cm[-1] - built.Cm[-1]) > 1e-5
    if height is not None:
        dynamic = vt.dynamic_derivatives(_sealed_controls(), condition, settings, controls=["inner"])
        assert dynamic.device == device
        assert np.isfinite(dynamic.k0["Cm_delta_inner"])


@pytest.mark.parametrize("tabulated,alpha_deg", [(False, 5), (True, 0), (True, 5)])
def test_harmonic_section_moment_and_slope(device, tabulated, alpha_deg):
    """Compare the mean Cm [-] and incidence derivative [1/rad] with the steady VLM."""
    ac = _aircraft(0.0 if alpha_deg == 0 else -0.08, tabulated=tabulated, cm_slope=-0.15)
    condition = vt.FlightCondition(V_inf=20.0, alpha=np.radians(alpha_deg))
    settings = vt.SolverSettings(n_panels=6, n_chord=8, spacing="uniform", chord_spacing="uniform")
    steady = vt.static_derivatives(ac, condition, settings)
    harmonic = vt.dynamic_derivatives(ac, condition, settings)
    assert harmonic.device == device
    # Allow the small difference between the ring and horseshoe wake origins.
    assert harmonic.Cm0 == pytest.approx(harmonic.base.totals.Cm, abs=5e-5)
    assert harmonic.k0["Cm_alpha"] == pytest.approx(steady.derivatives["Cm_alpha"], abs=5e-4)
    assert harmonic.H_theta["Cm"][0] == pytest.approx(harmonic.k0["Cm_alpha"], abs=1e-12)


@pytest.mark.parametrize("alpha_deg", [0.0, 5.0])
def test_harmonic_section_pressure(device, alpha_deg):
    """A pitch rate about a point above the wing changes the local speed [m/s]."""
    k = 0.2
    height = 0.25  # m
    condition = vt.FlightCondition(V_inf=20.0, alpha=np.radians(alpha_deg))
    runs = []
    for cm in (0.0, -0.08):
        ac = _aircraft(cm)
        ac.ref_point[2] = height
        runs.append(vt.dynamic_derivatives(ac, condition, SETTINGS, k=[k]))
    clean, polar = runs
    expected = 2 * (-0.08) * 2 * height * np.cos(condition.alpha) / polar.c_ref
    assert polar.k0["Cm_q"] - clean.k0["Cm_q"] == pytest.approx(expected, abs=1e-12)
    assert polar.H_theta["Cm"][0] - clean.H_theta["Cm"][0] == pytest.approx(1j * k * expected, abs=1e-12)


def test_harmonic_camber_excludes_polar_couple(device):
    """The camber line already supplies the section moment."""
    clean, polar = [vt.dynamic_derivatives(_aircraft(cm, shape="2412", tabulated=True, cm_slope=slope),
                                           CONDITION, SETTINGS, k=[0.0, 0.2])
                    for cm, slope in ((0.0, 0.0), (-0.08, -0.15))]
    assert clean.Cm0 == pytest.approx(polar.Cm0, abs=1e-13)
    np.testing.assert_allclose(clean.H_theta["Cm"], polar.H_theta["Cm"], rtol=1e-12, atol=1e-13)


def test_harmonic_couple_follows_the_strip_axis(device):
    """Check the rotation of a swept strip and its couple [N m] in mean axes."""
    ac = _aircraft(-0.08)
    wing = ac.surfaces[0]
    wing.is_symmetric = False
    wing.dihedral = np.radians(12.0)
    wing.sweep_le = np.radians(20.0)
    condition = vt.FlightCondition(V_inf=25.0, alpha=0.0)
    # Subtract the vortex loads. The steady initial wake uses the mean pose.
    step = 1e-5  # rad
    increments = []
    for cm in (0.0, -0.08):
        for section in wing.sections:
            section.airfoil = vt.LinearAirfoil(Cm0=cm)
        harmonic = vt.dynamic_derivatives(ac, condition, SETTINGS)
        minus, plus = [vt.time_response(ac, condition, SETTINGS, n_steps=1,
                                        motion={"pitch": np.full(2, angle)}) for angle in (-step, step)]
        increments.append([(harmonic.k0[f"{c}_alpha"],
                            (getattr(plus, c)[0] - getattr(minus, c)[0]) / (2 * step))
                           for c in ("Cl", "Cm", "Cn")])
    delta = np.subtract(increments[1], increments[0])
    np.testing.assert_allclose(delta[:, 0], delta[:, 1], rtol=1e-10, atol=1e-10)


def test_harmonic_nonlinear_couple_on_swept_wing(device):
    """Isolate the section contribution to Cm [-] and its derivatives [1/rad]."""
    alpha = np.linspace(-0.4, 0.4, 33)
    cl = 0.95 * 2 * np.pi * (alpha + np.radians(2.0)) - 0.6 * alpha**3
    settings = vt.SolverSettings(n_panels=8, n_chord=6, spacing="uniform", chord_spacing="uniform")
    condition = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0), beta=np.radians(3.0))
    results = []
    for cm in (np.zeros_like(alpha), -0.08 - 0.12 * alpha + 0.9 * alpha**2):
        af = vt.TabulatedAirfoil(alpha=alpha, Cl_data=cl, Cd_data=np.zeros_like(alpha), Cm_data=cm)
        wing = vt.LiftingSurface(
            semi_span=3.0, sweep_le=np.radians(25.0), dihedral=np.radians(8.0),
            sections=[vt.WingSection(0.0, 1.2, airfoil=af),
                      vt.WingSection(1.0, 0.6, twist=np.radians(-3.0), airfoil=af)],
        )
        ac = vt.Aircraft(surfaces=[wing], ref_point=np.array([0.5, 0.0, 0.3]))
        harmonic = vt.dynamic_derivatives(ac, condition, settings)
        assert harmonic.device == device
        results.append([(harmonic.Cm0, harmonic.base.totals.Cm),
                        (harmonic.k0["Cm_alpha"], vt.static_derivatives(
                            ac, condition, settings, alpha_step_deg=0.02).derivatives["Cm_alpha"]),
                        (harmonic.k0["Cm_q"], vt.rate_derivatives(
                            ac, condition, settings, step=1e-4).derivatives["Cm_q"])])
    delta = np.subtract(results[1], results[0])
    # Small steady steps remove the error of the curved polar. The
    # incidence slopes then agree to 1e-4.
    np.testing.assert_allclose(delta[0, 0], delta[0, 1], rtol=2e-5, atol=1e-14)
    np.testing.assert_allclose(delta[1, 0], delta[1, 1], rtol=1e-3, atol=1e-14)
    # The rate slope keeps 0.56 %. The polar slope multiplies the strip
    # circulation, and the clean CL_q of the ring and the horseshoe
    # solutions differs by 1.2 % on this wing. The Cm0 part agrees.
    np.testing.assert_allclose(delta[2, 0], delta[2, 1], rtol=8e-3, atol=1e-14)


@pytest.mark.parametrize("free", [False, True])
def test_headwind_keeps_local_stall_margin(device, free):
    """A headwind raises the onset from 20 to 50 m/s at constant incidence [rad]."""
    alpha = np.radians(5.0)
    condition = vt.FlightCondition(V_inf=20.0, alpha=alpha)
    settings = vt.SolverSettings(n_panels=8, n_chord=8, chord_spacing="uniform")

    def gust(points, time):
        return np.broadcast_to(30.0 * np.array([np.cos(alpha), 0.0, np.sin(alpha)]), points.shape)

    solve = vt.free_flight if free else vt.time_response
    kwargs = dict(mass=1000.0, inertia=np.eye(3) * 1000.0, dofs=()) if free else {}
    result = solve(_aircraft(), condition, settings, n_steps=8, gust=gust, store="strengths", **kwargs)
    assert result.device == device
    assert np.max(result.strip_cl) > 1.55
    gamma = result.gamma_bound.reshape(result.n_strips, result.n_chord)[:, -1]
    assert np.max(2 * gamma / 50.0) < 0.6  # Unit chord [m].
    assert result.trust.factors["stall_proximity"] == 0.0
    assert result.trust.rating == result.base.totals.trust.rating == "HIGH"
    assert not any("stall risk" in note for note in result.trust.warnings)
    assert any("strip_cl" in note and "lagged" in note for note in result.trust_notes)


@pytest.mark.gpu
@pytest.mark.parametrize("device", ["gpu"], indirect=True)
def test_gpu_stall_check_reuses_gust_batch(device, monkeypatch):
    """A march without polar loads needs no separate strip gust evaluation."""
    from ventorum.unsteady.timedomain import _TimeDomainStepper

    calls = []
    polar_calls = []
    original = _TimeDomainStepper._section_loads

    def record(*args, **kwargs):
        polar_calls.append(1)
        return original(*args, **kwargs)

    def gust(points, time):
        calls.append(points.copy())
        return np.zeros_like(points)

    monkeypatch.setattr(_TimeDomainStepper, "_section_loads", record)
    result = vt.time_response(_aircraft(), CONDITION, SETTINGS, n_steps=3, gust=gust)
    assert result.device == "gpu"
    assert not polar_calls
    # Every quarter chord lies at x = 0.25 m. The trailing edge is at x = 1 m.
    assert not any(len(p) == result.n_strips and np.allclose(p[:, 0], 0.25) for p in calls)
    assert sum(np.count_nonzero(np.isclose(p[:, 0], 0.25)) for p in calls
               if len(p) > result.n_strips) == result.n_strips * len(result.time)
