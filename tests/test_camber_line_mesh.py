"""Checks of the vortex lattice on the section mean surface."""

from __future__ import annotations

import copy
import warnings

import numpy as np
import pytest

from ventorum import gpu
from ventorum.aero import vortex
from ventorum.aero.system import GroundPlane, build_sources, make_unknown_map
from ventorum.airfoil import airfoil
from ventorum.core.errors import InputError
from ventorum.core.datatypes import (
    Aircraft, ControlSurface, FlightCondition, LiftingSurface, LinearAirfoil, SolverSettings, WingSection,
)
from ventorum.geometry.lattice import _MeanLine, build_lattice
from ventorum.geometry.transform import rotation_matrix, transform_lattice
from ventorum.solvers.core import assemble_vlm
from ventorum.solvers.horseshoe import VortexLatticeSolver

_ALPHA = np.radians(5.0)

def _aircraft(shape="4412", *, incidence=0.0, polar=None, semi_span=4.0):
    af = polar if polar is not None else LinearAirfoil()
    return Aircraft(surfaces=[LiftingSurface(
        name="wing", semi_span=semi_span, incidence=incidence,
        sections=[WingSection(y_frac=e, chord=1.0, shape=shape, airfoil=af) for e in (0.0, 1.0)],
    )], ref_point=np.array([0.25, 0.0, 0.0]))


def _solve(ac, *, h=None, alpha=_ALPHA, n_chord=8, n_span=12):
    return VortexLatticeSolver().solve(
        ac, FlightCondition(V_inf=30.0, alpha=alpha, h=h),
        SolverSettings(n_panels=n_span, n_chord=n_chord),
    )


@pytest.fixture(autouse=True)
def _restore_backends():
    old_backend = vortex._kernel_backend
    old_device, old_precision = gpu.get_device(), gpu._precision
    gpu.set_device("cpu")
    yield
    vortex.set_kernel_backend(old_backend)
    gpu.set_device(old_device)
    gpu.set_precision(old_precision)


@pytest.mark.parametrize("h", [None, 0.2])
@pytest.mark.parametrize("slope_factor", [1.0, 1.8])
def test_uncambered_bit_identical(h, slope_factor):
    plain = _aircraft(None, polar=LinearAirfoil(a0=slope_factor * 2 * np.pi))
    shaped = _aircraft("0012", polar=LinearAirfoil(a0=slope_factor * 2 * np.pi))
    a, b = _solve(plain, h=h), _solve(shaped, h=h)
    for name in ("a", "b", "a_te", "b_te", "cp", "normal_bc", "normal_bc_strip", "dl", "qc_mid"):
        assert np.array_equal(getattr(a.details["lattice"], name), getattr(b.details["lattice"], name)), name
    assert np.array_equal(a.details["gamma"], b.details["gamma"])
    assert a.details["h_min"] == b.details["h_min"]
    for name in ("CL", "CDi", "Cm", "CY", "Cl", "Cn"):
        assert getattr(a.totals, name) == getattr(b.totals, name)


@pytest.mark.parametrize("defect", ["lednicer", "lower", "short", "crossing"])
def test_lattice_refuses_invalid_section_outlines(defect):
    points = airfoil("0012").coords.copy()
    nose = np.argmin(points[:, 0])
    if defect == "lednicer":
        points = np.vstack((points[nose::-1], points[nose:]))
    elif defect == "lower":
        points = points[nose:]
    elif defect == "short":
        points = points[[0, 12, nose, -1]]
    else:
        points[10:20] = points[10:20][::-1]
    with pytest.raises(InputError, match="shape"):
        _solve(_aircraft(points), n_chord=3, n_span=4)


def test_invalid_shape_on_a_partly_shaped_surface_is_refused():
    ac = _aircraft(None)
    ac.surfaces[0].sections[0].shape = np.zeros((4, 2))
    with pytest.raises(InputError, match="shape"):
        build_lattice(ac, SolverSettings(n_panels=4), n_chord=1)


@pytest.mark.parametrize("angle_deg", [-25.0, 25.0])
@pytest.mark.parametrize("treatment, points", [("repanel", 161), ("none", 321), ("merge", 321)])
def test_flap_shape_keeps_the_reference_nose(angle_deg, treatment, points):
    """A flap leaves the symmetric nose and its mean-line slope unchanged."""
    shape = airfoil("0012", n_points=points).with_flap(0.75, angle_deg, hinge_treatment=treatment)
    assert shape.camber(0.0) == 0.0
    for side in (shape.upper(), shape.lower()):
        np.testing.assert_array_equal(side[0], shape.reference.leading_edge)
    assert _MeanLine(shape).at(0.0, derivative=True) == pytest.approx(0.0, abs=1e-14)


@pytest.mark.parametrize("treatment, points", [("repanel", 161), ("none", 321), ("merge", 321)])
def test_flap_shape_first_panel_tilt_under_refinement(treatment, points):
    """The first cosine panel stays horizontal as its length tends to zero."""
    shape = airfoil("0012", n_points=points).with_flap(0.75, 25.0, hinge_treatment=treatment)
    ac = _aircraft(shape)
    for n_chord in (16, 32, 64, 128):
        lat = build_lattice(ac, SolverSettings(n_panels=2), n_chord=n_chord, chord_spacing="cosine")
        normal = lat.normal_bc[0]
        tilt = np.arctan2(-normal[0], normal[2])
        assert abs(tilt) < 1e-14


def test_flap_shape_keeps_the_clean_chord():
    """A flap given in the points keeps its drop [m] and its lift."""
    shape = airfoil("0012").with_flap(0.75, 5.0)
    shaped = _solve(_aircraft(shape), alpha=0.0, n_span=6, n_chord=16)
    controlled = _aircraft("0012")
    controlled.surfaces[0].controls = [ControlSurface(hinge_x_c=0.75, deflection=np.radians(5.0))]
    separate = _solve(controlled, alpha=0.0, n_span=6, n_chord=16)
    drop = -0.25 * np.sin(np.radians(5.0))
    np.testing.assert_allclose(shaped.details["lattice"].a_te[:, 2], drop, atol=1e-12)
    assert shaped.totals.CL == pytest.approx(separate.totals.CL, rel=0.05)


@pytest.mark.parametrize("angle_deg", [-8.0, 8.0])
def test_repanel_keeps_the_hinge_in_the_mean_line(angle_deg):
    """The short surface uses the fixed hinge as the start of the chord map."""
    from ventorum.geometry.lattice import _flap_station

    shape = airfoil("0012", n_points=161).with_flap(0.75, angle_deg)
    assert _flap_station(shape.upper(), shape.lower(), 0.0) == 0.75


_HINGE_GRID_DELTAS = (-25.0, 1.0, 8.0, 10.0, 25.0)


@pytest.mark.parametrize("name", ["0012", "2412", "4412"])
@pytest.mark.parametrize("points", [81, 161, 241])
def test_flap_hinge_is_found_on_the_probe_grid(name, points):
    """The stored hinge and the corner search both give the flap hinge."""
    from ventorum.geometry.lattice import _flap_station

    for hinge in (0.65, 0.75, 0.85):
        for angle in _HINGE_GRID_DELTAS:
            shape = airfoil(name, n_points=points).with_flap(hinge, angle)
            line = _MeanLine(shape)
            assert not line.hinge_missing
            unit = shape.to_unit_chord()
            stored = unit.reference.hinge_station()
            assert stored == pytest.approx(hinge, abs=1e-4)
            # The corner search without the stored hinge (section points).
            upper, lower = unit._split_surfaces()
            found = _flap_station(upper, lower, unit.reference.trailing_edge[1])
            assert found == pytest.approx(stored, abs=2e-4), (hinge, angle)


@pytest.mark.parametrize("name", ["0012", "4412"])
def test_flap_shape_lift_does_not_depend_on_the_point_count(name):
    """A 25 deg flap from 81, 161 and 241 points gives the lift of the lattice control."""
    lifts = [_solve(_aircraft(airfoil(name, n_points=n).with_flap(0.75, 25.0)), alpha=0.0, n_chord=16).totals.CL
             for n in (81, 161, 241)]
    controlled = _aircraft(name)
    controlled.surfaces[0].controls = [ControlSurface(hinge_x_c=0.75, deflection=np.radians(25.0))]
    reference = _solve(controlled, alpha=0.0, n_chord=16).totals.CL
    assert max(lifts) - min(lifts) < 0.03 * reference
    for lift in lifts:
        assert lift == pytest.approx(reference, rel=0.05)


def test_two_node_corner_without_a_stored_hinge(monkeypatch):
    """Section points of a fine flapped grid spread the hinge corner over two nodes."""
    from ventorum.airfoil.flap import _turn_after_removal
    from ventorum.geometry import lattice

    shape = airfoil("0012", n_points=241).with_flap(0.75, 25.0)
    upper, lower = shape.upper(), shape.lower()
    # The compressed (lower) side: the turn of one node is not isolated.
    dx, dz = np.diff(lower, axis=0).T
    turn = np.diff(np.unwrap(np.arctan2(dz, dx)))
    i = 1 + int(np.argmax(turn))
    assert _turn_after_removal(lower, i) >= turn[i - 1]
    assert lattice._flap_station(upper, lower, 0.0) == pytest.approx(0.75, rel=0, abs=1e-15)
    points = airfoil(shape.coords)
    assert points.reference is None and not _MeanLine(points).hinge_missing
    # The single-node rule alone does not find the hinge.
    monkeypatch.setattr(lattice, "_TWO_NODE_CORNER_RATIO", 0.0)
    assert lattice._flap_station(upper, lower, 0.0) is None


def test_smooth_arc_is_not_a_two_node_corner():
    from ventorum.geometry.lattice import _two_node_corner

    t = np.linspace(0.0, 0.6, 61)
    arc = np.column_stack((np.sin(t), 1.0 - np.cos(t)))
    dx, dz = np.diff(arc, axis=0).T
    turn = np.diff(np.unwrap(np.arctan2(dz, dx)))
    assert not any(_two_node_corner(arc, turn, i) for i in range(3, 57))


def test_missing_hinge_is_a_trust_warning(monkeypatch):
    """A deflected section without a stored or detectable hinge gives a mesh warning."""
    import dataclasses

    from ventorum.airfoil.geometry import AirfoilShape
    from ventorum.geometry import lattice

    # Without the two-node rule the corner search fails on this grid.
    monkeypatch.setattr(lattice, "_TWO_NODE_CORNER_RATIO", 0.0)
    flapped = airfoil("0012", n_points=241).with_flap(0.75, 25.0)
    shape = AirfoilShape(coords=flapped.coords, reference=dataclasses.replace(flapped.reference, hinge_x_c=None))
    assert _MeanLine(shape).hinge_missing
    with pytest.warns(RuntimeWarning, match="flap hinge was not found"):
        res = _solve(_aircraft(shape), alpha=0.0, n_chord=8, n_span=4)
    notes = [w for w in res.totals.trust.warnings if "flap hinge was not found" in w]
    assert len(notes) == 2 and notes[0] in res.details["lattice"].mesh_warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stored = _solve(_aircraft(flapped), alpha=0.0, n_chord=8, n_span=4)
    assert not any("flap hinge" in w for w in stored.totals.trust.warnings)
    # A clean cambered section with a slanted base is not a deflected flap.
    for name in ("4415", "23015"):
        assert not _MeanLine(airfoil(name, n_points=81)).hinge_missing


@pytest.mark.parametrize("angle_deg", [20.0, -20.0, 0.5, -0.5])
def test_flap_shape_keeps_forward_stations_and_hinge(angle_deg):
    """Map each short side from the hinge to the panel edge [chord units]."""
    hinge = 0.75
    # The cosine grid with 78 intervals has a station at the hinge.
    shape = airfoil("0012").with_flap(hinge, angle_deg, n_panels=156)
    section = shape.to_unit_chord()
    line = _MeanLine(shape)
    assert np.min(abs(line.x - hinge)) < 1e-15
    forward = line.x <= hinge + 1e-15
    np.testing.assert_allclose(line.z[forward], section.camber(line.x[forward]), rtol=0, atol=1e-14)
    # The small deflections shorten just one side. Check both signs.
    sides = (section.upper(), section.lower())
    assert sum(side[-1, 0] < 1.0 for side in sides) == (1 if abs(angle_deg) < 1 else 2)
    aft = line.x[~forward]
    expected = np.zeros_like(aft)
    for side in sides:
        end = min(side[-1, 0], 1.0)
        station = hinge + (aft - hinge) * (end - hinge) / (1.0 - hinge)
        expected += 0.5 * np.interp(station, side[:, 0], side[:, 1])
    np.testing.assert_allclose(line.z[~forward], expected, rtol=0, atol=1e-14)


def test_short_side_without_a_flap_reference():
    """Keep the sampled profile up to the last station before a short end."""
    # Only the lower side ends short. The trailing-edge midpoint is at (1, 0).
    x = np.linspace(0.0, 1.0, 41)
    upper = np.column_stack((1.02 * x, 0.08 * x * (1.0 - x) + 0.02 * x))
    lower = np.column_stack((0.98 * x, -0.08 * x * (1.0 - x) - 0.02 * x))
    shape = airfoil(np.vstack((upper[::-1], lower[1:])))
    line = _MeanLine(shape)
    fixed = line.x < lower[-1, 0]
    np.testing.assert_allclose(line.z[fixed], shape.camber(line.x[fixed]), rtol=0, atol=1e-14)
    # A flat clamp repeats the last lower ordinate on several stations.
    z_lower = 2.0 * line.z - np.interp(line.x, *upper.T)
    assert np.all(np.diff(z_lower[~fixed]) > 0.0)
    assert z_lower[-1] == pytest.approx(lower[-1, 1], rel=0, abs=1e-14)


@pytest.mark.parametrize("name, count", [("3412", 161), ("4412", 321), ("6409", 321)])
def test_smooth_camber_is_not_a_flap_corner(name, count):
    """Keep the forward samples of a clean section with a slanted base."""
    shape = airfoil(name, n_points=count)
    section = shape.to_unit_chord()
    line = _MeanLine(shape)
    short = min(section.coords[0, 0], section.coords[-1, 0])
    if count == 321:
        assert line.x[-2] > short
    x = line.x[line.x < short]
    np.testing.assert_allclose(line.at(x), section.camber(x), rtol=0, atol=1e-14)


def test_inclined_plate_has_no_interior_hinge():
    """Both straight sides of a tilted plate start at the leading edge."""
    angle = np.radians(3.0)
    x = np.linspace(0.0, 1.0, 21)
    z = -x * np.sin(angle)
    x *= np.cos(angle)
    plate = np.column_stack((np.r_[x[::-1], x[1:]], np.r_[z[::-1] + 0.002 * x[::-1], z[1:] - 0.002 * x[1:]]))
    line = _MeanLine(plate)
    np.testing.assert_allclose(line.at(x, derivative=True), -np.sin(angle), rtol=0, atol=1e-14)


@pytest.mark.parametrize("angle", [20.0, -20.0])
def test_flap_points_without_reference_keep_the_end_slope(angle):
    """A section file keeps the flap corner but loses the clean chord."""
    points = airfoil("0012").with_flap(0.75, angle).coords
    section = airfoil(points).to_unit_chord()
    line = _MeanLine(points)
    before = line.x < 0.75
    np.testing.assert_allclose(line.z[before], section.camber(line.x[before]), rtol=0, atol=1e-14)
    assert np.all(angle * line.at(np.linspace(0.9, 1.0, 101), derivative=True) < 0.0)


@pytest.mark.parametrize("name, hinge, angle", [("4412", 0.75, 20.0), ("2412", 0.7, 10.0)])
def test_cambered_flap_mapping_starts_at_the_fixed_corner(name, hinge, angle):
    """Check the fixed corner of a cambered section at a deflection [deg]."""
    shape = airfoil(name).with_flap(hinge, angle)
    origin, scale = shape.unit_chord_map()
    h = (hinge - origin[0]) / scale
    section = shape.to_unit_chord()
    line = _MeanLine(shape)
    aft = line.x > h
    expected = np.zeros_like(line.x[aft])
    for side in (section.upper(), section.lower()):
        x, z = side.T
        # The cut can cross the hinge between two points. Keep that
        # ordinate fixed before moving the stations behind it.
        mapped = np.interp(x[x > h], [h, x[-1]], [h, 1.0])
        height = np.r_[np.interp(h, x, z), z[x > h]]
        expected += 0.5 * np.interp(line.x[aft], np.r_[h, mapped], height)
    np.testing.assert_allclose(line.z[aft], expected, rtol=0, atol=1e-14)


def test_flap_on_a_shared_grid_keeps_the_fixed_stations():
    """A common grid stretches only behind its hinge [chord units]."""
    shape = airfoil("0012", n_points=21, spacing="uniform")
    shape.reference = shape.reference_geometry()
    x, z = shape.coords.T
    aft = x > 0.6
    angle = np.radians(20.0)
    z[aft] -= (x[aft] - 0.6) * np.sin(angle)
    x[aft] = 0.6 + (x[aft] - 0.6) * np.cos(angle)
    line = _MeanLine(shape)
    np.testing.assert_allclose(line.x, np.linspace(0.0, 1.0, 11), rtol=0, atol=1e-14)
    np.testing.assert_allclose(line.z, -np.maximum(line.x - 0.6, 0.0) * np.sin(angle),
                               rtol=0, atol=1e-14)


@pytest.mark.parametrize("angle_deg", [10.0, 20.0])
@pytest.mark.parametrize("spacing", ["uniform", "cosine"])
@pytest.mark.parametrize("n_chord", [16, 32])
def test_flap_shape_at_large_deflection(angle_deg, spacing, n_chord):
    """Check the drop [m], lift and slope through the last panel of a 1 m chord."""
    angle = np.radians(angle_deg)
    shape = airfoil("0012").with_flap(0.75, angle_deg)
    controlled = _aircraft("0012")
    controlled.surfaces[0].controls = [ControlSurface(hinge_x_c=0.75, deflection=angle)]
    settings = SolverSettings(n_panels=6, n_chord=n_chord, chord_spacing=spacing)
    cond = FlightCondition(V_inf=30.0, alpha=0.0)
    solver = VortexLatticeSolver()
    shaped = solver.solve(_aircraft(shape), cond, settings)
    # Use a fixed reference with a node at 0.75 chord for both spacings.
    # Moving a coarse cosine node onto the hinge changes the control load.
    reference = SolverSettings(n_panels=6, n_chord=48, chord_spacing=spacing)
    separate = solver.solve(controlled, cond, reference)
    np.testing.assert_allclose(shaped.details["lattice"].a_te[:, 2], -0.25 * np.sin(angle), atol=1e-12)
    # The shaped section samples a smooth geometric bend. The control
    # rotates the flap panels and their normals at a sharp hinge. The
    # extra slope ahead of the hinge can raise lift. The mesh can also
    # reverse the difference. Allow 0.3 percentage points above 3.2 %.
    assert shaped.totals.CL == pytest.approx(separate.totals.CL, rel=0.035)
    slope = _MeanLine(shape).at(np.linspace(0.9, 1.0, 101), derivative=True)
    assert np.all(slope < 0.0)
    # Also compare equal counts on the aligned grid and the refined grid.
    if spacing == "uniform" or n_chord == 32:
        same_count = solver.solve(controlled, cond, settings)
        # Allow 0.35 percentage points above the measured 1.65 %.
        assert shaped.totals.CL == pytest.approx(same_count.totals.CL, rel=0.02)


@pytest.mark.parametrize("digits", [None, 6, 5, 4])
def test_naca_nose_stays_close_to_the_section(digits):
    """Check the height [chord units] and the first cosine panel slope [-]."""
    points = airfoil("2412", n_points=161).coords
    if digits is not None:
        points = np.round(points, digits)
    section = airfoil(points).to_unit_chord()
    x = 0.0003
    assert abs(_MeanLine(points).at(x) - section.camber(x)) < 5e-4
    lat = build_lattice(_aircraft(points), SolverSettings(n_panels=2), n_chord=32, chord_spacing="cosine")
    cp = lat.cp[0, 0]
    # Both surfaces are locally linear here. Check against the polygon itself.
    slope = (section.camber(cp + 1e-6) - section.camber(cp - 1e-6)) / 2e-6
    assert abs(-lat.normal_bc[0, 0] / lat.normal_bc[0, 2] - slope) < 0.15


def test_merge_close_mean_line_stations():
    """Two stations half a millionth of a chord apart must give one knot."""
    x = np.insert(np.linspace(0.0, 1.0, 21), 11, 0.5000005)
    z = x * (1.0 - x)
    points = np.column_stack((np.r_[x[::-1], x[1:]], np.r_[0.20 * z[::-1], 0.12 * z[1:]]))
    line = _MeanLine(points)
    assert np.min(np.diff(line.x)) >= 1e-6
    assert len(line.x) == len(x) - 1
    np.testing.assert_allclose(line.at(x, derivative=True), 0.16 * (1.0 - 2.0 * x), rtol=0, atol=1e-13)


@pytest.mark.parametrize("n_points", [81, 161, 321])
@pytest.mark.parametrize("name", ["2412", "4412", "6409", "23012"])
def test_naca_thin_airfoil_integrals(name, n_points):
    """Compare zero-lift angle [rad] and quarter-chord moment coefficient [-].

    Integrate the NACA slopes with the thin-airfoil weights of Katz and
    Plotkin (2001). NACA applies thickness normal to the mean line.
    Allow 0.1 deg for the vertical mean of the sampled sections.
    """
    from scipy.integrate import simpson

    from ventorum.airfoil import naca4_camber, naca5_camber

    theta = np.linspace(0.0, np.pi, 16385)
    x = 0.5 * (1.0 - np.cos(theta))
    if len(name) == 5:
        _, slope = naca5_camber(x, name)
    else:
        _, slope = naca4_camber(x, int(name[0]) / 100.0, 0.4)
    alpha = simpson(slope * (1.0 - np.cos(theta)), x=theta) / np.pi
    moment_weight = 0.5 * (np.cos(2.0 * theta) - np.cos(theta))
    moment = simpson(slope * moment_weight, x=theta)
    line = _MeanLine(airfoil(name, n_points=n_points))
    assert abs(line.alpha_l0() - alpha) < np.radians(0.1)
    actual = simpson(line.at(x, derivative=True) * moment_weight, x=theta)
    # One limit for all sections and point counts: the sampled mean line is
    # the vertical mean of the two surfaces, while NACA applies thickness
    # normal to the mean line, which moves Cm by up to 1.96e-3 here (23012 at
    # 81 points); 2.5e-3 keeps a margin without fitting one sampling.
    assert abs(actual - moment) < 2.5e-3


def test_section_point_count_does_not_turn_the_wing():
    """Changing the nose station must not reset the section incidence [rad]."""
    angles = [_MeanLine(airfoil("23012", n_points=n)).alpha_l0() for n in (41, 81, 161, 321)]
    assert np.ptp(angles) < np.radians(0.1)


@pytest.mark.parametrize("near_pair", [False, True])
def test_parabolic_mean_line_slope(near_pair):
    """Recover the parabola and its derivative even at nearly equal stations."""
    x = np.linspace(0.0, 1.0, 21)
    upper = x[::-1].copy()
    if near_pair:
        upper[1:-1] = np.nextafter(upper[1:-1], 1.0)
    # The vertical thickness cancels from the mean.
    points = np.vstack((np.column_stack((upper, 0.20 * upper * (1.0 - upper))),
                        np.column_stack((x[1:], 0.12 * x[1:] * (1.0 - x[1:])))))
    line = _MeanLine(points)
    assert len(line.x) == len(x)
    xi = np.linspace(0.0, 1.0, 81)
    np.testing.assert_allclose(line.at(xi), 0.16 * xi * (1.0 - xi), rtol=0, atol=1e-14)
    np.testing.assert_allclose(line.at(xi, derivative=True), 0.16 * (1.0 - 2.0 * xi), rtol=0, atol=1e-13)
    # Thin-airfoil theory gives alpha_L0 = -2 times the maximum camber [rad].
    assert line.alpha_l0() == pytest.approx(-0.08, abs=1e-13, rel=0)


@pytest.mark.parametrize("shape", ["23012", "0012"])
@pytest.mark.parametrize("h", [None, 0.6])
def test_automatic_count_resolves_mean_line(shape, h):
    auto = _solve(_aircraft(shape), h=h, n_chord=None, n_span=5)
    fixed = _solve(_aircraft(shape), h=h, n_chord=16, n_span=5)
    assert auto.details["lattice"].n_chord == 16
    assert auto.totals.Cm == fixed.totals.Cm
    assert not any("camber moment" in note for note in auto.totals.trust.warnings)
    coarse = _solve(_aircraft(shape), h=h, n_chord=4, n_span=5)
    assert coarse.details["lattice"].n_chord == 4
    # The note needs geometric camber: 23012 has it, 0012 has a flat mean line.
    has_note = any("camber moment" in note and "16" in note for note in coarse.totals.trust.warnings)
    assert has_note == (shape == "23012")
    partial = _aircraft(shape)
    partial.surfaces[0].sections[1].shape = None
    assert _solve(partial, h=h, n_chord=None, n_span=5).details["lattice"].n_chord == 4


@pytest.mark.parametrize("kind", ["mean line", "control", "plain"])
@pytest.mark.parametrize("ratio", [0.9, 0.95, 1.05, 1.1])
def test_control_point_shift_note(kind, ratio):
    ac = _aircraft("4412" if kind == "mean line" else None, polar=LinearAirfoil(a0=ratio * 2 * np.pi))
    if kind == "control":
        ac.surfaces[0].controls = [ControlSurface(hinge_x_c=0.75)]
    for n in (1, 4):
        result = _solve(ac, n_chord=n, n_span=5)
        notes = [m for m in result.totals.trust.warnings if "CLAF" in m]
        expected = kind != "plain" and n > 1 and (ratio < 0.95 or ratio > 1.05)
        assert len(notes) == int(expected)
        if expected:
            assert "wing" in notes[0] and "control point" in notes[0]
        assert result.details["lattice"].cp[0, 0] == pytest.approx((0.25 + 0.5 * ratio) / n)


def test_control_point_shift_note_checks_each_surface():
    ac = _aircraft(None, polar=LinearAirfoil(a0=1.2 * 2 * np.pi))
    tail = _aircraft("0012").surfaces[0]
    tail.name = "tail"
    tail.position = np.array([3.0, 0.0, 0.5])
    ac.surfaces.append(tail)
    result = _solve(ac, n_span=4)
    assert not any("CLAF" in note for note in result.totals.trust.warnings)
    tail.sections[0].airfoil = LinearAirfoil(a0=0.8 * 2 * np.pi)
    notes = _solve(ac, n_span=4).totals.trust.warnings
    assert any("CLAF" in note and "tail" in note for note in notes)


def _reference_mean_line(name):
    """Compute the NACA mean [chord units] with a separate nose interval."""
    from scipy.interpolate import CubicSpline

    section = airfoil(name).to_unit_chord()
    x = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, section.n_points // 2 + 1)))
    upper, lower = section.upper(), section.lower()
    zu = np.interp(x, upper[:, 0], upper[:, 1])
    zl = np.interp(x, lower[:, 0], lower[:, 1])
    z = 0.5 * (zu + zl)
    curve = CubicSpline(x[1:], z[1:])

    def height(xi):
        # Match the value and the first two derivatives at the first interior station.
        xi = np.clip(xi, 0.0, 1.0)
        return curve(xi) + (z[0] - curve(0.0)) * np.maximum(1.0 - xi / x[1], 0.0) ** 3

    return height


def test_points_on_mean_surface():
    lat = build_lattice(_aircraft(), SolverSettings(n_panels=4), n_chord=7)
    camber = _reference_mean_line("4412")
    for name in ("a", "b", "cp", "a_te", "b_te"):
        p = getattr(lat, name)
        np.testing.assert_allclose(p[:, 2], camber(p[:, 0]), rtol=0, atol=2e-15)
    assert np.max(lat.a[:, 2]) > 0.03


def test_normals_of_mean_surface():
    lat = build_lattice(_aircraft(), SolverSettings(n_panels=4), n_chord=7)
    camber = _reference_mean_line("4412")
    x = lat.cp[:, 0]
    slope = (camber(x + 1e-7) - camber(x - 1e-7)) / 2e-7
    tangent = np.column_stack([np.ones_like(x), np.zeros_like(x), slope])
    np.testing.assert_allclose(np.sum(lat.normal_bc * tangent, axis=1), 0, atol=1e-9)
    np.testing.assert_allclose(lat.normal_bc[:, 1], 0, atol=1e-15)


@pytest.mark.parametrize("h", [None, 0.2])
def test_rigid_rotation_invariance(h):
    i, alpha = np.radians([3.0, 2.0])
    inclined = _solve(_aircraft(incidence=i), h=h, alpha=alpha)
    level = _solve(_aircraft(), h=h, alpha=alpha + i)
    np.testing.assert_allclose(inclined.details["gamma"], level.details["gamma"], rtol=1e-12, atol=1e-14)
    for name in ("CL", "CDi", "Cm"):
        np.testing.assert_allclose(getattr(inclined.totals, name), getattr(level.totals, name), rtol=1e-12, atol=1e-14)


def test_ground_mirror_explicit():
    lat = build_lattice(_aircraft(), SolverSettings(n_panels=4), n_chord=5)
    cond = FlightCondition(V_inf=30.0, alpha=np.radians(5.0))
    k = np.array([-np.sin(cond.alpha), 0.0, np.cos(cond.alpha)])
    ground = GroundPlane(k, float(np.array([0.25, 0.0, 0.0]) @ k - 0.2))
    real = build_sources(lat, np.array([np.cos(cond.alpha), 0.0, np.sin(cond.alpha)]), make_unknown_map(lat, False))
    image = copy.deepcopy(real)
    # The leg nodes (the bound points of the next panel on the leg chains) are points too.
    for name in ("a", "b", "a_te", "b_te", "a_kink", "b_kink"):
        if getattr(real, name) is not None:
            setattr(image, name, ground.reflect_points(getattr(real, name)))
    image.wake_dir = ground.reflect_directions(real.wake_dir)
    v_real = vortex.horseshoe_velocity_tensor(lat.cp, real)
    v_image = vortex.horseshoe_velocity_tensor(lat.cp, image)
    sources = build_sources(lat, np.array([np.cos(cond.alpha), 0.0, np.sin(cond.alpha)]), make_unknown_map(lat, False), ground)
    combined = vortex.horseshoe_velocity_tensor(lat.cp, sources)
    np.testing.assert_allclose(combined[:, :lat.n_panels] + combined[:, lat.n_panels:], v_real - v_image, rtol=1e-12, atol=1e-14)


def test_reference_cambered_plate_2d():
    from ventorum.reference.cambered_plate import cambered_plate

    # A parabolic arc has alpha_L0 = -2 m and Cm_c/4 = -pi m in thin-airfoil theory.
    mean = lambda x: 0.04 * x * (1.0 - x)  # noqa: E731
    slope = lambda x: 0.04 * (1.0 - 2.0 * x)  # noqa: E731
    errors = []
    for n in (32, 64, 128):
        r = cambered_plate(mean, slope, alpha=-0.02, n_panels=n)
        errors.append(abs(r["Cm"] + np.pi * 0.01))
    assert errors[-1] < errors[0]
    assert abs(r["CL"]) < 0.002
    assert errors[-1] < 0.002
    a = cambered_plate(mean, slope, alpha=0.05, h=0.2, n_panels=64)
    b = cambered_plate(mean, slope, alpha=0.05, h=0.2, n_panels=64, explicit_mirror=True)
    np.testing.assert_allclose(a["gamma"], b["gamma"], rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("h", [None, 0.2])
def test_legs_effect(h):
    coarse = _solve(_aircraft(), h=h, n_chord=16, n_span=16).totals
    fine = _solve(_aircraft(), h=h, n_chord=48, n_span=16).totals
    print(f"legs h={h}: CL {coarse.CL:.16g} -> {fine.CL:.16g}; Cm {coarse.Cm:.16g} -> {fine.Cm:.16g}")
    assert abs(coarse.CL - fine.CL) <= 0.01 * abs(fine.CL)
    assert abs(coarse.Cm - fine.Cm) <= max(0.02 * abs(fine.Cm), 0.002)


@pytest.mark.parametrize("h", [None, 0.2])
def test_backend_parity(h):
    vortex.set_kernel_backend("numpy")
    a = _solve(_aircraft(polar=LinearAirfoil(Cm0=-0.1)), h=h, n_chord=5, n_span=5)
    vortex.set_kernel_backend("numba")
    b = _solve(_aircraft(polar=LinearAirfoil(Cm0=-0.1)), h=h, n_chord=5, n_span=5)
    np.testing.assert_allclose(a.details["gamma"], b.details["gamma"], rtol=1e-12, atol=1e-14)
    for name in ("CL", "CDi", "Cm", "CY", "Cl", "Cn"):
        np.testing.assert_allclose(getattr(a.totals, name), getattr(b.totals, name), rtol=1e-12, atol=1e-14)


@pytest.mark.gpu
@pytest.mark.parametrize("precision,tol", [("float64", 1e-12), ("float32", 1e-5)])
def test_backend_parity_gpu(precision, tol):
    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    ac = _aircraft(polar=LinearAirfoil(Cm0=-0.1))
    cpu = _solve(ac, h=0.2, n_chord=5, n_span=5)
    gpu.set_device("gpu")
    gpu.set_precision(precision)
    result = _solve(ac, h=0.2, n_chord=5, n_span=5)
    assert result.details["device"] == "gpu"
    for name in ("CL", "CDi", "Cm", "CY", "Cl", "Cn"):
        a, b = getattr(cpu.totals, name), getattr(result.totals, name)
        assert abs(a - b) <= max(tol * abs(a), 1e-14)


def _thin_panel_loads(ac, h, n_chord, n_span):
    """Return the NACA 2402 loads and the panel contributions to Cm [-].

    Use the pressure integral of Katz and Plotkin (2001), chapter 12.
    The chord is 1 m. The quarter chord sets the moment origin and
    the ground height h [m].
    """
    from ventorum.panel3d.mesh import mesh_lifting_surface
    from ventorum.panel3d.solver import PanelSolver

    wing = ac.surfaces[0]
    span = 2.0 * wing.semi_span
    mesh = mesh_lifting_surface(wing, airfoil("2402").coords, n_chord=n_chord, n_span=n_span, half=True)
    panel = PanelSolver(mesh, S_ref=span, b_ref=span, c_ref=1.0, ref_point=ac.ref_point,
                        backend="numba", far_ratio=np.inf)
    p = panel.solve(FlightCondition(V_inf=30.0, alpha=_ALPHA, h=h))

    # Integrate the pressure directly on the rectangular strips. The
    # tip cap has only a y force. Each skin panel is a parallelogram.
    assert not np.any(mesh.kind == "base")
    skin = mesh.kind == "surface"
    corners = mesh.nodes[mesh.panels[skin]]
    area_vector = np.cross(corners[:, 1] - corners[:, 0], corners[:, 3] - corners[:, 0])
    fx, _, fz = (-p.cp[skin, None] * area_vector).T
    x, _, z = corners.mean(axis=1).T
    cm = (z * fx - (x - 0.25) * fz) / wing.semi_span
    assert p.Cm == pytest.approx(cm.sum(), rel=1e-12, abs=1e-14)
    return p, np.bincount(mesh.chord_index[skin], weights=cm)


@pytest.mark.slow
@pytest.mark.parametrize("h", [None, 0.2])
def test_thin_cambered_wing_against_panel3d(h):
    """Compare the two finite wings at the same quarter-chord height [m]."""
    ac = _aircraft("2402")
    p, _ = _thin_panel_loads(ac, h, n_chord=32, n_span=24)
    v = _solve(ac, h=h, n_chord=32, n_span=24).totals
    print(f"panel h={h}: VLM CL={v.CL:.16g} Cm={v.Cm:.16g}; 3DP CL={p.CL:.16g} Cm={p.Cm:.16g}")
    assert abs(v.CL - p.CL) <= 0.03 * abs(p.CL)
    # Use the AR 8 lattice here. Only its large-AR limit should match
    # the section references in test_high_aspect_ratio_moment_against_2d.
    assert v.Cm < p.Cm < 0.0
    assert abs(p.Cm - v.Cm) < 0.08 * abs(v.Cm)


@pytest.mark.slow
@pytest.mark.parametrize("h", [None, 0.2])
def test_thin_cambered_wing_chord_refinement(h):
    """Separate the chord error at 5 deg from the effect of finite span."""
    from ventorum.panel2d.solver import solve_inviscid

    ac = _aircraft("2402")
    reference = _solve(ac, h=h, n_chord=32, n_span=12).totals.Cm
    moments, nose, rear = [], [], []
    for count in (16, 32, 64):
        p, rows = _thin_panel_loads(ac, h, n_chord=count, n_span=12)
        moments.append(p.Cm)
        # The same cosine angles delimit the same x/c intervals on all
        # grids. Exclude the last eighth of the rows from the rear band.
        nose.append(rows[:count // 8].sum())
        rear.append(rows[count // 2:7 * count // 8].sum())
    print(f"AR 8 h={h}: VLM Cm {reference:.8f}, 3DP Cm {moments}")
    assert nose[0] > nose[1] > nose[2] > 0.0
    assert 0.0 > rear[0] > rear[1] > rear[2]
    errors = np.abs(np.asarray(moments) - reference)
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < 0.04 * abs(reference)

    # Hold the panel counts fixed and increase the span. Check only the
    # direction of the change toward the section reference.
    high_ar, _ = _thin_panel_loads(_aircraft("2402", semi_span=40.0), h, n_chord=64, n_span=12)
    section = solve_inviscid(airfoil("2402").coords, 5.0, height=h, backend="numpy")
    assert section.Cm < high_ar.Cm < moments[2]
    assert abs(moments[2] - reference) < abs(moments[2] - section.Cm)


@pytest.mark.parametrize("h", [None, 0.2])
def test_high_aspect_ratio_moment_against_2d(h):
    """The wing moment goes to the 2D section moment as 1/AR goes to zero.

    In thin-airfoil theory the quarter-chord moment of a cambered section
    does not depend on the angle of attack to first order, so the wing
    moment differs from the section moment by tip effects of order 1/AR.
    A single aspect ratio cannot separate this physical gap from a mesh
    error, so the test solves AR 20, 40 and 80 on the same 16-panel chord
    mesh and fits Cm = a + b/AR + c/AR^2. Checks:

    * the limit a agrees within 0.05 % with the 2D lumped-vortex plate on
      the same mean line and the same 16 chordwise panels (the method
      check);
    * at AR 40 the wing moment is less negative than the limit, by 1.5 %
      to 5 % of the limit (the finite-span gap of order 1/AR);
    * the limit agrees within 4 % with Ventorum-2D on the real 2 % thick
      section (thickness alone changes the 2D moment by about 3 % in free
      air).

    The span panel counts keep the width of the tip strip in proportion
    to the chord panel length.
    """
    from ventorum.panel2d.solver import solve_inviscid
    from ventorum.reference.cambered_plate import cambered_plate

    alpha = np.radians(5.0)
    camber = _reference_mean_line("2402")
    slope = lambda x: (camber(x + 1e-7) - camber(x - 1e-7)) / 2e-7  # noqa: E731
    plate = cambered_plate(camber, slope, alpha=alpha, h=h, n_panels=16)["Cm"]
    panel2d = float(solve_inviscid(airfoil("2402").coords, 5.0, height=h, backend="numpy").Cm)
    cm = {}
    for ar, n_span in ((20, 42), (40, 60), (80, 85)):
        ac = _aircraft("2402", semi_span=ar / 2.0)
        cm[ar] = _solve(ac, h=h, alpha=alpha, n_chord=16, n_span=n_span).totals.Cm
    limit = np.polyfit([1.0 / ar for ar in cm], list(cm.values()), 2)[-1]
    gap = (cm[40] - limit) / abs(limit)
    print(f"h={h}: VLM Cm {cm}; 1/AR limit {limit:.8f}; same-mesh plate {plate:.8f}; "
          f"Ventorum-2D {panel2d:.8f}; AR 40 gap {100 * gap:.3f} %")
    assert abs(limit - plate) <= 5e-4 * abs(plate)
    assert 0.015 <= gap <= 0.05
    assert abs(limit - panel2d) <= 0.04 * abs(panel2d)


def test_symmetric_shape_keeps_gradients():
    """A symmetric shape with a zero-camber polar keeps the adjoint gradients."""
    from ventorum.sensitivity import check_gradients

    ac = _aircraft("0012", polar=LinearAirfoil())
    report = check_gradients(ac, FlightCondition(V_inf=30.0, alpha=0.05),
                             SolverSettings(n_panels=4, n_chord=4), wrt=("alpha", "nodes"), outputs=("CL",))
    assert report["pass"], report


def test_fallback_camber_trust_note():
    result = _solve(_aircraft(None, polar=LinearAirfoil(alpha_L0=-0.03)), h=0.2)
    text = "camber modelled by a turned normal (no mean line given); near the ground the chordwise load and the camber height are approximate"
    assert text in result.details["notes"]


@pytest.mark.parametrize("h", [None, 0.2])
def test_uncambered_sections_without_shape_have_no_camber_note(h):
    text = "camber modelled by a turned normal (no mean line given)"
    result = _solve(_aircraft(None, polar=LinearAirfoil()), h=h)
    assert not any(text in n for n in result.details["notes"])


def test_shape_polar_warning_once_per_section():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        build_lattice(_aircraft(), SolverSettings(n_panels=8), n_chord=4)
    mismatch = [w for w in caught if "alpha_L0" in str(w.message) and "mean line" in str(w.message)]
    assert len(mismatch) == 2


def test_cm0_not_counted_twice():
    a = _solve(_aircraft(polar=LinearAirfoil(Cm0=0.0)), alpha=-0.07)
    b = _solve(_aircraft(polar=LinearAirfoil(Cm0=-0.2)), alpha=-0.07)
    assert a.totals.Cm == b.totals.Cm
    from ventorum.reference.cambered_plate import cambered_plate

    camber = _reference_mean_line("4412")
    slope = lambda x: (camber(x + 1e-7) - camber(x - 1e-7)) / 2e-7  # noqa: E731
    ref = cambered_plate(camber, slope, alpha=-0.07, n_panels=128)
    assert abs(a.totals.Cm - ref["Cm"]) < 0.01


def test_transform_carries_camber_offset():
    lat = build_lattice(_aircraft(), SolverSettings(n_panels=4), n_chord=5)
    R = rotation_matrix(roll=0.1, pitch=0.2, yaw=0.05)
    transformed = transform_lattice(lat, rotation=R, translation=np.array([1.0, 2.0, 3.0]))
    for name in ("a", "b", "cp", "a_te", "b_te"):
        np.testing.assert_allclose(getattr(transformed, name), getattr(lat, name) @ R.T + [1.0, 2.0, 3.0], atol=1e-14)
    np.testing.assert_allclose(transformed.normal_bc, lat.normal_bc @ R.T, atol=1e-14)


def test_transform_moves_camber_frames_and_keeps_mean_line_cache():
    """A rigid transform moves the mean-line frames and keeps the mean-line cache.

    Before the fix, transform_lattice copied the frames of the old position
    and dropped the cache entries of the mean lines, so the adjoint mean-line
    matrices of a moved lattice could not be built (TypeError).
    """
    torch = pytest.importorskip("torch")
    from ventorum.sensitivity.adjoint import _camber_matrices, _recover_xi

    lat = build_lattice(_aircraft(), SolverSettings(n_panels=4), n_chord=5)
    R = rotation_matrix(roll=0.1, pitch=0.2, yaw=0.05)
    shift = np.array([1.0, 2.0, 3.0])
    moved = transform_lattice(lat, rotation=R, translation=shift)
    assert moved.camber_frames is not None
    for old, new in zip(lat.camber_frames, moved.camber_frames):
        for key in ("le", "te"):
            np.testing.assert_allclose(new[key], old[key] @ R.T + shift, atol=1e-14)
        for key in ("normal", "cp_normal"):
            np.testing.assert_allclose(new[key], old[key] @ R.T, atol=1e-14)
        assert new["lines"] is old["lines"]
    for key in ("camber_frames", "mean_surfaces"):
        assert key in moved.geom_cache
    xi = _recover_xi(lat, None)
    ref = _camber_matrices(lat, xi, None, "cpu", torch.float64)
    out = _camber_matrices(moved, xi, None, "cpu", torch.float64)
    assert ref is not None and out is not None
    for key, value in ref.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(out[key], value, rtol=0.0, atol=1e-14)


def test_alpha_l0_gradient_refused_for_geometric_camber():
    from ventorum.sensitivity import GradientScopeError, gradients

    with pytest.raises(GradientScopeError, match="alpha_L0.*mean line|mean line.*alpha_L0"):
        gradients(_aircraft(), FlightCondition(V_inf=30.0, alpha=0.05),
                  SolverSettings(n_panels=4, n_chord=4), outputs=("CL",), wrt=("sections",))


def test_llt_keeps_turned_normal():
    shaped = _aircraft(polar=LinearAirfoil(alpha_L0=-0.03))
    plain = copy.deepcopy(shaped)
    for sec in plain.surfaces[0].sections:
        sec.shape = None
    settings = SolverSettings(n_panels=4)
    a = build_lattice(shaped, settings, collocation="llt")
    b = build_lattice(plain, settings, collocation="llt")
    for name in ("a", "b", "cp", "normal_bc"):
        assert np.array_equal(getattr(a, name), getattr(b, name))


def test_camber_changes_influence_geometry():
    settings = SolverSettings(n_panels=4)
    shaped = build_lattice(_aircraft(), settings, n_chord=5)
    plain = build_lattice(_aircraft(None), settings, n_chord=5)
    condition = FlightCondition(V_inf=30.0, alpha=0.05)
    a, rhs_a, _ = assemble_vlm(shaped, condition)
    b, rhs_b, _ = assemble_vlm(plain, condition)
    assert not np.array_equal(a, b)
    assert not np.array_equal(rhs_a, rhs_b)


@pytest.mark.parametrize("h", [None, 0.2])
def test_mixed_sections_keep_surface_fallback(h):
    mixed = _aircraft(polar=LinearAirfoil(alpha_L0=-0.03, Cm0=-0.04))
    mixed.surfaces[0].sections[1].shape = None
    plain = copy.deepcopy(mixed)
    plain.surfaces[0].sections[0].shape = None
    a, b = _solve(mixed, h=h, n_span=4), _solve(plain, h=h, n_span=4)
    for name in ("a", "b", "a_te", "b_te", "cp", "normal_bc"):
        assert np.array_equal(getattr(a.details["lattice"], name), getattr(b.details["lattice"], name))
    assert np.array_equal(a.details["gamma"], b.details["gamma"])
    for name in ("CL", "CDi", "Cm"):
        assert getattr(a.totals, name) == getattr(b.totals, name)
    note = "camber of surface wing modelled by a turned normal: not every section gives a mean line"
    assert note in a.details["notes"]
    assert note in a.totals.trust.warnings


@pytest.mark.parametrize("h", [None, 0.2])
@pytest.mark.parametrize("with_control", [False, True])
def test_single_chord_panel_keeps_base_bits(h, with_control):
    from ventorum.core.datatypes import ControlSurface

    shaped = _aircraft(polar=LinearAirfoil(alpha_L0=-0.03, Cm0=-0.04))
    if with_control:
        shaped.surfaces[0].controls = [ControlSurface(
            name="flap", eta_start=0.0, eta_end=1.0, hinge_x_c=0.75, deflection=0.1,
        )]
    # The base builder does not read shape. Removing it gives the base inputs
    # for the unchanged one-panel and section-control paths.
    base = copy.deepcopy(shaped)
    for sec in base.surfaces[0].sections:
        sec.shape = None
    a, b = _solve(shaped, h=h, n_chord=1, n_span=4), _solve(base, h=h, n_chord=1, n_span=4)
    for name in ("a", "b", "a_te", "b_te", "cp", "normal_bc", "normal_bc_strip", "Cm0", "alpha_L0"):
        assert np.array_equal(getattr(a.details["lattice"], name), getattr(b.details["lattice"], name)), name
    assert np.array_equal(a.details["gamma"], b.details["gamma"])
    assert not np.any(a.details["lattice"].geometric_camber)
    for name in ("CL", "CDi", "Cm", "CY", "Cl", "Cn"):
        assert getattr(a.totals, name) == getattr(b.totals, name)


def test_span_varying_mean_lines():
    ac = _aircraft("2412")
    ac.surfaces[0].sections[1].shape = "4412"
    ac.surfaces[0].sections[1].chord = 0.7
    lat = build_lattice(ac, SolverSettings(n_panels=5), n_chord=5)
    lo, hi = _reference_mean_line("2412"), _reference_mean_line("4412")
    for name in ("a", "b", "cp", "a_te", "b_te"):
        p = getattr(lat, name)
        eta = np.abs(p[:, 1]) / ac.surfaces[0].semi_span
        chord = 1.0 - 0.3 * eta
        xi = p[:, 0] / chord
        expected = chord * ((1.0 - eta) * lo(xi) + eta * hi(xi))
        np.testing.assert_allclose(p[:, 2], expected, rtol=0, atol=2e-15)
    p = lat.cp
    eta = np.abs(p[:, 1]) / ac.surfaces[0].semi_span
    xi = p[:, 0] / (1.0 - 0.3 * eta)
    slope = ((1 - eta) * (lo(xi + 1e-7) - lo(xi - 1e-7))
             + eta * (hi(xi + 1e-7) - hi(xi - 1e-7))) / 2e-7
    tangent = np.column_stack([np.ones(len(p)), np.zeros(len(p)), slope])
    np.testing.assert_allclose(np.sum(lat.normal_bc * tangent, axis=1), 0.0, atol=1e-9)


def test_displaced_cambered_nodes_carry_offset():
    from ventorum.geometry.deformation import displacements_from_section_motion, undeformed_nodes

    ac = _aircraft()
    st = SolverSettings(n_panels=4, spacing="uniform")
    nodes = undeformed_nodes(ac, st)["wing"]
    angle, heave = 0.11, 0.06
    ac.surfaces[0].node_displacements = displacements_from_section_motion(
        nodes, heave=np.full(len(nodes["eta"]), heave), twist=np.full(len(nodes["eta"]), angle),
    )
    actual = build_lattice(ac, st, n_chord=5)
    base = build_lattice(_aircraft(), st, n_chord=5)
    expected = transform_lattice(base, rotation=rotation_matrix(pitch=angle), about=ac.ref_point,
                                 translation=np.array([0.0, 0.0, heave]))
    for name in ("a", "b", "cp", "a_te", "b_te", "normal_bc"):
        np.testing.assert_allclose(getattr(actual, name), getattr(expected, name), rtol=1e-12, atol=1e-14)


def test_displaced_chord_scales_camber_height():
    from ventorum.core.datatypes import NodeDisplacements
    from ventorum.geometry.deformation import undeformed_nodes

    ac = _aircraft()
    st = SolverSettings(n_panels=5)
    nodes = undeformed_nodes(ac, st)["wing"]
    heave = 0.08 * nodes["eta"] ** 2
    dle = np.column_stack([np.zeros_like(heave), np.zeros_like(heave), heave])
    dte = dle.copy()
    dte[:, 0] += 0.3 * nodes["eta"]
    ac.surfaces[0].node_displacements = NodeDisplacements(le=dle, te=dte, eta=nodes["eta"])
    base = copy.deepcopy(ac)
    for sec in base.surfaces[0].sections:
        sec.shape = None
    shaped = build_lattice(ac, st, n_chord=5)
    flat = build_lattice(base, st, n_chord=5)
    s = flat.panel_strip
    f = flat.cp_frac[s, None]
    chord_vec = (1 - f) * (flat.te_left[s] - flat.le_left[s]) + f * (flat.te_right[s] - flat.le_right[s])
    chord = np.linalg.norm(chord_vec, axis=1)
    xi = (np.tile(np.arange(5), flat.n_strips) + 0.75) / 5.0
    z = _reference_mean_line("4412")(xi)
    expected = chord[:, None] * z[:, None] * flat.normal[s]
    np.testing.assert_allclose(shaped.cp - flat.cp, expected, rtol=1e-12, atol=1e-14)


def test_mean_line_moment_at_exact_zero_lift():
    from scipy.optimize import brentq

    from ventorum.reference.cambered_plate import cambered_plate

    ac = _aircraft(polar=LinearAirfoil(Cm0=-0.2))
    alpha = brentq(lambda a: _solve(ac, alpha=a).totals.CL, -0.15, 0.0, xtol=1e-14)
    wing = _solve(ac, alpha=alpha).totals
    assert abs(wing.CL) < 1e-12
    camber = _reference_mean_line("4412")
    slope = lambda x: (camber(x + 1e-7) - camber(x - 1e-7)) / 2e-7  # noqa: E731
    alpha2d = brentq(lambda a: cambered_plate(camber, slope, alpha=a, n_panels=128)["CL"], -0.15, 0.0)
    section = cambered_plate(camber, slope, alpha=alpha2d, n_panels=128)
    assert abs(section["CL"]) < 1e-10
    assert abs(wing.Cm - section["Cm"]) < 0.01


def _joined_cambered_surfaces():
    surfaces = []
    for name, y, shape in (("inner", 0.0, "2412"), ("outer", 2.0, "4412")):
        surfaces.append(LiftingSurface(
            name=name, semi_span=2.0, is_symmetric=False, spacing="uniform", position=np.array([0.0, y, 0.0]),
            sections=[WingSection(y_frac=e, chord=1.0, shape=shape) for e in (0.0, 1.0)],
        ))
    return Aircraft(surfaces=surfaces, ref_point=np.array([0.25, 0.0, 0.0]))


def test_joined_edges_share_the_smaller_camber_offset():
    ac = _joined_cambered_surfaces()
    lat = build_lattice(ac, SolverSettings(n_panels=4), n_chord=5)
    inner, outer = lat.surfaces
    ib = np.arange((inner.strips.stop - 1) * 5, inner.strips.stop * 5)
    oa = np.arange(outer.strips.start * 5, (outer.strips.start + 1) * 5)
    np.testing.assert_array_equal(lat.b[ib], lat.a[oa])
    x = lat.b[ib, 0]
    # The two end offsets now agree before the shared-edge average,
    # also when the dihedral is zero.
    z = _reference_mean_line("2412")(x)
    np.testing.assert_allclose(lat.b[ib, 2], z, rtol=0, atol=2e-15)
    assert any("camber offsets" in text and "inner" in text and "outer" in text for text in lat.join_warnings)
    transformed = transform_lattice(lat, rotation=rotation_matrix(roll=0.1, pitch=0.2))
    np.testing.assert_array_equal(transformed.b[ib], transformed.a[oa])


def test_equal_joined_camber_has_no_offset_warning():
    ac = _joined_cambered_surfaces()
    for sec in ac.surfaces[1].sections:
        sec.shape = "2412"
    lat = build_lattice(ac, SolverSettings(n_panels=4), n_chord=5)
    assert not any("camber offsets" in text for text in lat.join_warnings)


def test_cambered_chordwise_control_turns_geometric_normals():
    from ventorum.core.datatypes import ControlSurface
    from ventorum.geometry.lattice import _rotate

    ac = _aircraft()
    ac.surfaces[0].controls = [ControlSurface(
        name="flap", eta_start=0.0, eta_end=1.0, hinge_x_c=0.75, deflection=0.0,
    )]
    st = SolverSettings(n_panels=4)
    clean = build_lattice(ac, st, n_chord=8)
    ac.surfaces[0].controls[0].deflection = 0.12
    flap = build_lattice(ac, st, n_chord=8)
    for name in ("a", "b", "cp", "a_te", "b_te"):
        points = getattr(clean, name)
        expected = points.copy()
        for s in range(flap.n_strips):
            origin, end = clean.geom_cache["flap_hinges"][s]
            axis = (end - origin) / np.linalg.norm(end - origin)
            indices = np.arange(s * 8, (s + 1) * 8)
            indices = indices[points[indices, 0] > origin[0]]
            expected[indices] = origin + _rotate(points[indices] - origin, axis[None, :], 0.12)
        np.testing.assert_allclose(getattr(flap, name), expected, rtol=0, atol=2e-15)
    for s in range(flap.n_strips):
        for k in range(8):
            p = s * 8 + k
            expected = clean.normal_bc[p:p + 1]
            if k >= 6:
                expected = _rotate(expected, np.array([[0.0, 1.0, 0.0]]), 0.12)
            np.testing.assert_allclose(flap.normal_bc[p], expected[0], rtol=0, atol=2e-15)


@pytest.mark.parametrize("wrt", [("nodes",), ("planform",), ("alpha",), ("nodes", "alpha")])
@pytest.mark.parametrize("entry", ["gradients", "gradient_vjp", "check_gradients"])
def test_mean_line_gradient_chains(wrt, entry):
    import ventorum.sensitivity as sensitivity

    gpu.set_precision("float64")

    def _assert_finite(obj):
        if obj is None:
            return
        if isinstance(obj, dict):
            for v in obj.values():
                _assert_finite(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                _assert_finite(v)
        else:
            assert np.all(np.isfinite(obj))

    kwargs = {"wrt": wrt}
    if entry == "gradient_vjp":
        kwargs["seeds"] = {"CL": 1.0}
        res = getattr(sensitivity, entry)(_aircraft(), FlightCondition(V_inf=30.0, alpha=0.05),
                                         SolverSettings(n_panels=4, n_chord=4), **kwargs)
        for name in wrt:
            _assert_finite(res[name])
    elif entry == "gradients":
        kwargs["outputs"] = ("CL",)
        res = getattr(sensitivity, entry)(_aircraft(), FlightCondition(V_inf=30.0, alpha=0.05),
                                         SolverSettings(n_panels=4, n_chord=4), **kwargs)
        for name in wrt:
            _assert_finite(res.jacobian["CL"][name])
    else:
        kwargs["outputs"] = ("CL",)
        res = getattr(sensitivity, entry)(_aircraft(), FlightCondition(V_inf=30.0, alpha=0.05),
                                         SolverSettings(n_panels=4, n_chord=4), **kwargs)
        assert res["pass"], res.get("reasons")


@pytest.mark.parametrize("n_chord,mixed", [(1, False), (4, True)])
@pytest.mark.parametrize("wrt", [("nodes",), ("planform",)])
def test_fallback_gradient_chains_agree(n_chord, mixed, wrt):
    from ventorum.sensitivity import check_gradients

    gpu.set_precision("float64")
    ac = _aircraft(polar=LinearAirfoil(alpha_L0=-0.03, Cm0=-0.04))
    if mixed:
        ac.surfaces[0].sections[-1].shape = None
    result = check_gradients(ac, FlightCondition(V_inf=30.0, alpha=0.05),
                             SolverSettings(n_panels=4, n_chord=n_chord), outputs=("CL", "Cm"),
                             wrt=wrt, n_directions=0, rtol=1e-6, seed=0)
    assert result["pass"], result


@pytest.mark.gpu
def test_gpu_camber_moment_mask_keeps_shared_fallback_polar():
    from ventorum.core.datatypes import TabulatedAirfoil

    if not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    angles = np.linspace(-0.2, 0.3, 12)
    polar = TabulatedAirfoil(alpha=angles, Cl_data=2 * np.pi * (angles + 0.03),
                             Cd_data=np.full_like(angles, 0.01), Cm_data=-0.08 + 0.02 * angles)
    ac = _aircraft(polar=polar)
    ac.surfaces.append(LiftingSurface(
        name="tail", semi_span=1.0, position=np.array([3.0, 0.0, 0.2]),
        sections=[WingSection(y_frac=e, chord=0.5, airfoil=polar) for e in (0.0, 1.0)],
    ))
    cpu = _solve(ac, n_chord=4, n_span=4)
    gpu.set_device("gpu")
    gpu.set_precision("float64")
    actual = _solve(ac, n_chord=4, n_span=4)
    assert actual.details["device"] == "gpu"
    cached = _solve(ac, n_chord=4, n_span=4)
    np.testing.assert_array_equal(cached.details["gamma"], actual.details["gamma"])
    for name in ("CL", "Cm", "CDi", "CD_total"):
        np.testing.assert_allclose(getattr(actual.totals, name), getattr(cpu.totals, name), rtol=1e-12, atol=1e-14)
    for a, b in zip(actual.spanwise, cpu.spanwise):
        np.testing.assert_allclose(a.Cm_section, b.Cm_section, rtol=1e-12, atol=1e-14)
    np.testing.assert_array_equal(polar.Cm_data, -0.08 + 0.02 * angles)


def test_viscous_increment_uses_geometric_normals():
    from ventorum.viscous.alpha_correction import _rhs_derivative

    lat = build_lattice(_aircraft(), SolverSettings(n_panels=4), n_chord=5)
    alpha, velocity, step = 0.05, 30.0, 1e-7
    cond = FlightCondition(V_inf=velocity, alpha=alpha)
    _, _, umap = assemble_vlm(lat, cond, use_symmetry=False)
    ua = np.array([-np.sin(alpha), 0.0, np.cos(alpha)])
    B = _rhs_derivative(lat, "vlm", umap, velocity, ua, np.arange(lat.n_strips))
    _, lower, _ = assemble_vlm(lat, FlightCondition(V_inf=velocity, alpha=alpha - step), use_symmetry=False)
    _, upper, _ = assemble_vlm(lat, FlightCondition(V_inf=velocity, alpha=alpha + step), use_symmetry=False)
    np.testing.assert_allclose(B.sum(axis=1), (lower - upper) / (2.0 * step), rtol=1e-9, atol=1e-8)
    assert np.ptp(B.sum(axis=1)[:lat.n_chord]) > 1e-3


def test_ground_camber_note_is_in_result_without_runtime_warning():
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="camber modelled by a turned normal")
        result = _solve(_aircraft(None, polar=LinearAirfoil(alpha_L0=-0.03)), h=0.2, n_span=4)
    note = "camber modelled by a turned normal (no mean line given); near the ground the chordwise load and the camber height are approximate"
    assert note in result.totals.trust.warnings


@pytest.mark.parametrize("h", [None, 0.2])
def test_mirrored_cambered_surfaces_equal_symmetric_surface(h):
    symmetric = _aircraft()
    right = copy.deepcopy(symmetric.surfaces[0])
    right.is_symmetric = False
    paired = Aircraft(surfaces=[right, right.mirrored()], ref_point=symmetric.ref_point.copy())
    a = _solve(symmetric, h=h, n_chord=5, n_span=4)
    b = _solve(paired, h=h, n_chord=5, n_span=4)
    perm = np.r_[20:40, 0:20]
    for name in ("a", "b", "cp", "a_te", "b_te", "normal_bc"):
        np.testing.assert_allclose(getattr(a.details["lattice"], name), getattr(b.details["lattice"], name)[perm],
                                   rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(a.details["gamma"], b.details["gamma"][perm], rtol=1e-12, atol=1e-14)
    for name in ("CL", "CDi", "Cm"):
        np.testing.assert_allclose(getattr(a.totals, name), getattr(b.totals, name), rtol=1e-12, atol=1e-14)


def test_joined_fallback_edge_contributes_zero_offset():
    ac = _joined_cambered_surfaces()
    for sec in ac.surfaces[0].sections:
        sec.shape = None
    lat = build_lattice(ac, SolverSettings(n_panels=4), n_chord=5)
    inner, outer = lat.surfaces
    ib = np.arange((inner.strips.stop - 1) * 5, inner.strips.stop * 5)
    oa = np.arange(outer.strips.start * 5, (outer.strips.start + 1) * 5)
    np.testing.assert_array_equal(lat.b[ib], lat.a[oa])
    # Both end rows now meet on the chord. The next edge lies beyond
    # the transition and keeps the full height of the cambered profile.
    np.testing.assert_array_equal(lat.b[ib, 2], 0.)
    np.testing.assert_allclose(lat.b[oa, 2], _reference_mean_line("4412")(lat.b[oa, 0]),
                               rtol=0, atol=2e-15)
    assert not np.any(lat.geometric_camber[inner.strips])


def test_three_joined_edges_each_contribute_once():
    right = _aircraft("2412").surfaces[0]
    right.is_symmetric = False
    left = right.mirrored()
    for sec in left.sections:
        sec.shape = "4412"
    fin = LiftingSurface(name="fin", semi_span=2.0, dihedral=np.pi / 2.0, is_symmetric=False,
                         sections=[WingSection(y_frac=e, chord=1.0, shape="3412") for e in (0.0, 1.0)])
    ac = Aircraft(surfaces=[right, left, fin])
    lat = build_lattice(ac, SolverSettings(n_panels=4), n_chord=5)
    root_right = lat.a[:5]
    root_left = lat.b[35:40]
    root_fin = lat.a[40:45]
    np.testing.assert_array_equal(root_right, root_left)
    np.testing.assert_array_equal(root_right, root_fin)
    x = root_right[:, 0]
    # Each branch contributes its span angle once. The three branches
    # turn the smallest profile to their common direction at the root.
    angle = (0.0 + 0.0 + np.pi / 2.0) / 3.0
    height = _reference_mean_line("2412")(x)
    expected_z = height * np.cos(angle)
    expected_y = -height * np.sin(angle)
    np.testing.assert_allclose(root_right[:, 2], expected_z, rtol=0, atol=2e-15)
    np.testing.assert_allclose(root_right[:, 1], expected_y, rtol=0, atol=2e-15)


def test_claf_normals_follow_clamped_mean_line_outside_chord():
    ac = _aircraft(polar=LinearAirfoil(a0=4 * np.pi))
    lat = build_lattice(ac, SolverSettings(n_panels=4), n_chord=5)
    outside = lat.cp[:, 0] > 1.0
    assert np.any(outside)
    z = _reference_mean_line("4412")(lat.cp[outside, 0])
    np.testing.assert_allclose(lat.cp[outside, 2], z, rtol=0, atol=2e-15)
    np.testing.assert_allclose(lat.normal_bc[outside], lat.normal[lat.panel_strip[outside]], rtol=0, atol=2e-15)


# --- spanwise refinement with dihedral --------------------------------------------
#
# A clean cambered wing with dihedral had two defects at narrow root and tip
# strips (NACA 6409, dihedral 5 deg, 4 chordwise panels, cosine spacing: CL
# 0.665, 0.675, 0.768, 0.620 and 0.543 at 32, 48, 64, 96 and 128 panels).
#
# * Root: the mean-line offset of the root node was along the bisector of
#   the two halves, the offset of the next node along the normal of its half.
#   A narrow root strip turned over. The offset now turns from the bisector
#   to the half normal over a span length that depends only on the geometry
#   (CAMBER_FOLD_BLEND_FACTOR), so the mean surface is the same at every
#   mesh and no strip turns over.
# * Tips: the legs of the last chordwise panel ran straight from its bound
#   point to the trailing edge, 1.3e-3 chord from its control point on the
#   curved mean line. On a narrower tip strip the circulation of that panel
#   grew without limit. The legs now pass through a mean-surface node half a
#   panel length aft of the bound point.

def _dihedral_wing(shape="6409", dihedral_deg=5.0):
    return Aircraft(surfaces=[LiftingSurface(
        name="wing", semi_span=4.0, dihedral=np.radians(dihedral_deg),
        sections=[WingSection(y_frac=e, chord=1.0, shape=shape) for e in (0.0, 1.0)],
    )], ref_point=np.array([0.25, 0.0, 0.0]))


def _strip_span_turnover(lat):
    """Return the smallest ratio of the width at a chord station to the reference width, over all strips."""
    worst = np.inf
    span = lat.dl.copy()
    span[:, 0] = 0.0
    span /= np.linalg.norm(span, axis=1, keepdims=True)
    width = lat.dl[:, 1] * span[:, 1] + lat.dl[:, 2] * span[:, 2]
    s_p = span[lat.panel_strip]
    pairs = [(lat.a, lat.b), (lat.le_left[lat.panel_strip], lat.le_right[lat.panel_strip]),
             (lat.a_te, lat.b_te)]
    if lat.a_kink is not None:
        pairs.append((lat.a_kink, lat.b_kink))
    for left, right in pairs:
        ratio = np.sum((right - left) * s_p, axis=1) / width[lat.panel_strip]
        worst = min(worst, float(np.min(ratio)))
    return worst


def test_dihedral_root_strip_keeps_its_direction():
    """The bound vortices of the root strip of a cambered wing with dihedral point along its span."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lat = build_lattice(_dihedral_wing(), SolverSettings(n_panels=64, spacing="cosine"), n_chord=4)
    s = lat.n_strips // 2
    p = s * lat.n_chord + np.arange(lat.n_chord)
    span = np.array([0.0, np.cos(np.radians(5.0)), np.sin(np.radians(5.0))])
    assert np.all((lat.b[p] - lat.a[p]) @ span > 0.0)


@pytest.mark.parametrize("shape, dihedral_deg, n_span", [
    ("6409", 5.0, 512), ("6409", 10.0, 1024), ("4412", 45.0, 256), ("6409", 89.0, 128),
])
def test_no_strip_turns_over(shape, dihedral_deg, n_span):
    """No strip width becomes negative at a chord station, down to very narrow root strips.

    The blend keeps at least 1 - 1.5 / K of the reference width (K =
    CAMBER_FOLD_BLEND_FACTOR) at the bound points, the leg nodes and the
    leading and trailing edges; a small margin allows for the change of
    chord and camber inside the blend.
    """
    from ventorum.geometry.lattice import CAMBER_FOLD_BLEND_FACTOR

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lat = build_lattice(_dihedral_wing(shape, dihedral_deg),
                            SolverSettings(n_panels=n_span, spacing="cosine"), n_chord=8)
    root = lat.width[lat.n_strips // 2]
    assert root < 1e-3 * lat.chord[lat.n_strips // 2]
    assert _strip_span_turnover(lat) > 0.95 * (1.0 - 1.5 / CAMBER_FOLD_BLEND_FACTOR)


def test_no_strip_turns_over_at_section_break_and_junction():
    """A dihedral break between sections and between two joined surfaces keeps every strip width positive."""
    bent = LiftingSurface(
        name="bent", semi_span=4.0, spacing="cosine",
        sections=[WingSection(y_frac=0.0, chord=1.0, shape="6409"),
                  WingSection(y_frac=0.5, chord=0.8, shape="6409", z_le=0.0),
                  WingSection(y_frac=1.0, chord=0.5, shape="4412", z_le=1.2)],
    )
    # Uniform strips at the junction: with cosine spacing the narrow end
    # strips of two joined surfaces have control points closer than the
    # overlap limit of check_overlaps (also for a flat plate).
    inner = LiftingSurface(name="inner", semi_span=2.0, is_symmetric=False, spacing="uniform",
                           sections=[WingSection(y_frac=e, chord=1.0, shape="6409") for e in (0.0, 1.0)])
    outer = LiftingSurface(name="outer", semi_span=1.0, is_symmetric=False, spacing="uniform",
                           dihedral=np.radians(60.0), position=np.array([0.0, 2.0, 0.0]),
                           sections=[WingSection(y_frac=e, chord=1.0, shape="6409") for e in (0.0, 1.0)])
    for ac, n_span in ((Aircraft(surfaces=[bent]), 256), (Aircraft(surfaces=[inner, outer]), 400)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lat = build_lattice(ac, SolverSettings(n_panels=n_span), n_chord=6)
        folds = [f for frame in lat.camber_frames for f in frame["folds"]]
        assert folds and all(f["node"] > 0 or len(f["members"]) == 2 for f in folds)
        assert _strip_span_turnover(lat) > 0.45


def test_mean_surface_does_not_depend_on_the_mesh():
    """Nodes at the same span station have the same mean-line offset on two meshes, also inside a blend."""
    from ventorum.geometry.lattice import camber_span_field  # noqa: F401  (the field under test)

    ac = _dihedral_wing("6409", 30.0)
    ac.surfaces[0].semi_span = 0.25
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        coarse = build_lattice(ac, SolverSettings(n_panels=8, spacing="uniform"), n_chord=4)
        fine = build_lattice(ac, SolverSettings(n_panels=16, spacing="uniform"), n_chord=4)
    # The blend reaches past the first node of the coarse mesh.
    length = 3.0 * np.radians(30.0) * float(np.max(np.abs(_reference_mean_line("6409")(np.linspace(0, 1, 401)))))
    assert coarse.width[coarse.n_strips // 2] < length
    le_c = coarse.surfaces[0].edge_le
    le_f = fine.surfaces[0].edge_le[::2]
    te_c = coarse.surfaces[0].edge_te
    te_f = fine.surfaces[0].edge_te[::2]
    np.testing.assert_allclose(le_c, le_f, rtol=0, atol=1e-14)
    np.testing.assert_allclose(te_c, te_f, rtol=0, atol=1e-14)
    # The root node takes the bisector (vertical) and the field turns to the
    # normal of each half outside the blend length.
    frame = fine.camber_frames[0]
    root = fine.n_strips // 2
    np.testing.assert_allclose(frame["normal"][root], [0.0, 0.0, 1.0], atol=1e-15)
    half = np.array([0.0, -np.sin(np.radians(30.0)), np.cos(np.radians(30.0))])
    far = root + 1 + int(np.searchsorted(np.cumsum(fine.width[root:]), length))
    np.testing.assert_allclose(frame["normal"][far:], np.tile(half, (frame["normal"].shape[0] - far, 1)), atol=1e-15)
    turn = np.degrees(np.arccos(np.clip(frame["normal"][root:far] @ [0.0, 0.0, 1.0], -1, 1)))
    assert np.all(np.diff(turn) > 0.0)


def test_last_panel_legs_pass_through_the_control_point_station():
    """The legs of the last panel pass through the mean-surface node at the chord fraction of its control point."""
    lat = build_lattice(_aircraft("6409"), SolverSettings(n_panels=6, spacing="uniform"), n_chord=4)
    last = np.arange(lat.n_strips) * lat.n_chord + lat.n_chord - 1
    camber = _reference_mean_line("6409")
    np.testing.assert_allclose(lat.a_kink[last, 0], 0.875 + 0.0625, rtol=0, atol=1e-15)
    np.testing.assert_allclose(lat.a_kink[last, 2], camber(lat.a_kink[last, 0]), rtol=0, atol=2e-15)
    np.testing.assert_allclose(lat.b_kink[last, 2], camber(lat.b_kink[last, 0]), rtol=0, atol=2e-15)
    # The control point (CLAF = 1) lies on the straight line between the two leg nodes.
    f = lat.cp_frac[:, None]
    np.testing.assert_allclose(lat.cp[last], lat.a_kink[last] + f * (lat.b_kink[last] - lat.a_kink[last]),
                               rtol=0, atol=2e-15)
    assert lat.leg_next is not None and not np.any(lat.leg_next[last])


def test_narrow_tip_strip_keeps_its_circulation():
    """The trailing-edge panel of a very narrow tip strip does not take a large circulation."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = VortexLatticeSolver().solve(
            _dihedral_wing("6409", 0.0), FlightCondition(V_inf=30.0, alpha=np.radians(2.0)),
            SolverSettings(n_panels=192, n_chord=4, spacing="half-cosine"))
    lat = result.details["lattice"]
    gamma = result.details["gamma"].reshape(lat.n_strips, lat.n_chord)
    assert lat.width[-1] < 2e-4 * lat.chord[-1]
    # The circulation falls toward the tip on every chordwise row.
    assert np.all(np.abs(gamma[-1]) <= np.abs(gamma[-2]))
    assert np.all(np.abs(gamma[0]) <= np.abs(gamma[1]))


@pytest.mark.parametrize("spacing", ["cosine", "auto"])
def test_dihedral_camber_converges_spanwise(spacing):
    """CL of a cambered wing with dihedral converges with the spanwise panels."""
    cl = {}
    for n in (32, 64, 128):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            cl[n] = float(VortexLatticeSolver().solve(
                _dihedral_wing(), FlightCondition(V_inf=30.0, alpha=np.radians(2.0)),
                SolverSettings(n_panels=n, n_chord=4, spacing=spacing)).totals.CL)
    # Without dihedral the same wing changes by about 3e-4 over these
    # meshes.
    assert max(cl.values()) - min(cl.values()) < 2e-3, cl


@pytest.mark.slow
@pytest.mark.parametrize("spacing", ["cosine", "auto"])
@pytest.mark.parametrize("dihedral_deg", [0.0, 5.0, 10.0])
@pytest.mark.parametrize("shape", ["6409", "4412"])
def test_cambered_wing_converges_to_128_spanwise_panels(shape, dihedral_deg, spacing):
    """CL and Cm of cambered wings with dihedral converge from 32 to 128 spanwise panels.

    The flat plate with the same dihedral changes by up to about 1e-3 in CL
    over these meshes (the fold of the root); the bound covers that.
    """
    cl, cm = [], []
    for n in (32, 48, 64, 96, 128):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            t = VortexLatticeSolver().solve(
                _dihedral_wing(shape, dihedral_deg), FlightCondition(V_inf=30.0, alpha=np.radians(2.0)),
                SolverSettings(n_panels=n, n_chord=4, spacing=spacing)).totals
        cl.append(float(t.CL))
        cm.append(float(t.Cm))
    assert max(cl) - min(cl) < 1e-3, cl
    assert max(cm) - min(cm) < 1e-3, cm
    # No step between two meshes is larger than the steady drift of the fold.
    assert np.max(np.abs(np.diff(cl))) < 3e-4, cl


@pytest.mark.slow
@pytest.mark.parametrize("dihedral_deg", [5.0, 7.0])
def test_sideslip_side_force_near_and_far_field_converge(dihedral_deg):
    """The near-field side force minus the Trefftz-plane side force converges in sideslip."""
    diff = []
    for n in (32, 48, 64, 96, 128):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            t = VortexLatticeSolver().solve(
                _dihedral_wing("4412", dihedral_deg),
                FlightCondition(V_inf=30.0, alpha=np.radians(5.0), beta=np.radians(5.0)),
                SolverSettings(n_panels=n, n_chord=10, spacing="cosine")).totals
        diff.append(float(t.CY) - float(t.CY_farfield))
    # Before the fix: -3.3e-3 and 0.34 at 64 and 128 panels (5 deg), -0.65
    # at 64 panels (7 deg). The difference is now the side-edge force of the
    # tips, about 1e-3 and the same on every mesh.
    assert max(diff) - min(diff) < 5e-5, diff
    assert max(abs(d) for d in diff) < 2e-3, diff


@pytest.mark.parametrize("h", [None, 0.5])
def test_flat_and_symmetric_sections_keep_stored_results(h):
    """A flat plate and a symmetric section with dihedral keep their results bit for bit.

    The near-field values precede the mean-line blend and the last-panel
    leg node. The drag uses one Trefftz core per wake node.
    """
    stored = {
        None: (0.3172042966423574, 0.004197762116440539, -0.0003302581649564726,
               -0.0017721514480607027, -0.008018982347403007, -0.0006578816935913857),
        0.5: (0.37152570408440627, 0.0030689874988399255, -0.0055541827078806035,
              -0.0022480709668625497, -0.009217386459386818, -0.0008229020856308123),
    }[h]
    results = []
    for shape in (None, "0012"):
        result = VortexLatticeSolver().solve(
            _dihedral_wing(shape, 5.0), FlightCondition(V_inf=30.0, alpha=np.radians(4.0), beta=np.radians(5.0), h=h),
            SolverSettings(n_panels=32, n_chord=4, spacing="cosine"))
        values = [float(getattr(result.totals, k)) for k in ("CL", "CDi", "Cm", "CY", "Cl", "Cn")]
        np.testing.assert_allclose(values, stored, rtol=1e-10, atol=1e-12)
        results.append(result)
    plain, shaped = (r.details["lattice"] for r in results)
    for name in ("a", "b", "a_te", "b_te", "cp", "normal_bc"):
        assert np.array_equal(getattr(plain, name), getattr(shaped, name)), name
    assert shaped.a_kink is None and shaped.leg_next is None
    assert np.array_equal(results[0].details["gamma"], results[1].details["gamma"])
