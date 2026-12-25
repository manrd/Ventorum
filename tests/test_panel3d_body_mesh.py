"""Tests for the body surface mesh of SlenderBody in the 3D panel method.

The tests check the mesh (closure, volume, panel quality, half mesh, body
frame), the ellipsoid checks of the existing panel core (zero lift, Munk
moment against the exact Lamb value, surface Cp), and the merge with the wing
meshes of mesh_aircraft.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial import cKDTree

from ventorum.bodies import SlenderBody
from ventorum.core.datatypes import Aircraft, FlightCondition, LiftingSurface, WingSection
from ventorum.core.errors import InputError
from ventorum.geometry.transform import rotation_matrix
from ventorum.panel3d.body_mesh import mesh_body
from ventorum.panel3d.mesh import _panel_geometry_batch, check_mesh, combine_panel_meshes, mesh_aircraft
from ventorum.panel3d.solver import PanelSolver
from ventorum.reference.analytic3d import ellipsoid_coefficients, ellipsoid_cp

_ALPHA = math.radians(4.0)
_V_INF = 30.0


def _spheroid(fineness: float = 8.0, length: float = 8.0) -> SlenderBody:
    """Return a spheroid body of the given fineness [-] and length [m]."""
    diameter = length / fineness
    return SlenderBody(
        x=[0.0, length / 2.0, length],
        width=[0.0, diameter, 0.0],
        height=[0.0, diameter, 0.0],
        profile="spheroid",
    )


def _flat_body() -> SlenderBody:
    """Return a pointed elliptic body (wide and shallow) of length 5 m."""
    return SlenderBody(x=[0.0, 2.0, 5.0], width=[0.0, 1.0, 0.0], height=[0.0, 0.6, 0.0])


def _references(body: SlenderBody) -> tuple[float, float, float, np.ndarray]:
    """Return S_ref [m^2], b_ref [m], c_ref [m] and the moment centre [m].

    The reference area is the largest section area of the body, the span is
    the largest width, the chord is the body length, and the centre is the
    middle of the body axis.
    """
    length = float(body.x[-1] - body.x[0])
    s_ref = float(np.pi / 4 * np.max(body.width) * np.max(body.height))
    b_ref = float(np.max(body.width))
    centre = np.array([body.x[0] + 0.5 * length, 0.0, 0.0]) + np.asarray(body.position, dtype=float)
    return s_ref, b_ref, length, centre


def _solve(mesh, body: SlenderBody, alpha: float = _ALPHA):
    """Solve a body mesh alone and return the solver and the result."""
    s_ref, b_ref, c_ref, centre = _references(body)
    solver = PanelSolver(mesh, S_ref=s_ref, b_ref=b_ref, c_ref=c_ref, ref_point=centre, backend="numba")
    result = solver.solve(FlightCondition(V_inf=_V_INF, alpha=alpha, rho=1.225))
    return solver, result


def _munk_exact(body: SlenderBody, s_ref: float, c_ref: float) -> float:
    """Return the exact Munk moment slope Cm_alpha [1/rad] of a spheroid.

    Uses Lamb's inertia coefficients of the ellipsoid: Cm_alpha =
    2 (k2 - k1) V / (S c) with k = lambda0 / (2 - lambda0) and V the body
    volume [m^3] (see ventorum.reference.analytic3d.ellipsoid_coefficients).
    """
    a = 0.5 * float(body.x[-1] - body.x[0])
    b = c = 0.5 * float(body.width[1])
    a0, b0, _ = ellipsoid_coefficients(a, b, c)
    k1, k2 = a0 / (2.0 - a0), b0 / (2.0 - b0)
    return 2.0 * (k2 - k1) * body.volume() / (s_ref * c_ref)


def _exact_cp(solver, body: SlenderBody, alpha: float = _ALPHA) -> np.ndarray:
    """Return the exact ellipsoid Cp at the panel centroids of a spheroid mesh."""
    a = 0.5 * float(body.x[-1] - body.x[0])
    b = 0.5 * float(body.width[1])
    stream = np.array([_V_INF * math.cos(alpha), 0.0, _V_INF * math.sin(alpha)])
    return ellipsoid_cp(solver.centroids - np.array([a, 0.0, 0.0]), a, b, b, stream)


def _panel_sizes(nodes: np.ndarray, panels: np.ndarray) -> np.ndarray:
    """Return the square root of the area [m] of each panel."""
    return np.sqrt(_panel_geometry_batch(np.asarray(nodes)[np.asarray(panels)])[0])


def _max_size_jump(mesh) -> float:
    """Return the largest size ratio [-] of two panels that share an edge."""
    size = _panel_sizes(mesh.nodes, mesh.panels)
    owners: dict[tuple[int, int], list[int]] = {}
    for i, row in enumerate(np.asarray(mesh.panels)):
        for a, b in ((row[0], row[1]), (row[1], row[2]), (row[2], row[3]), (row[3], row[0])):
            if int(a) == int(b):
                continue
            owners.setdefault((min(int(a), int(b)), max(int(a), int(b))), []).append(i)
    jump = 1.0
    for pair in owners.values():
        if len(pair) == 2:
            lo, hi = sorted(size[pair])
            jump = max(jump, hi / lo)
    return jump


def test_body_mesh_closure_volume_and_kinds():
    """Check closure, outward orientation, volume and metadata of full and half meshes."""
    body = _spheroid()
    mesh = mesh_body(body)
    info = check_mesh(mesh)
    assert info["watertight"]
    assert info["orientation_consistent"]
    assert info["outward"]
    assert info["valid_panels"]
    assert info["n_self_intersections"] == 0
    assert info["volume"] == pytest.approx(body.volume(), rel=2e-2)
    assert mesh.wake_edges.shape == (0, 4)
    assert mesh.half is False
    assert np.all(mesh.strip == -1)
    assert np.all(mesh.chord_index == -1)
    assert np.all(mesh.side == 0)
    assert set(np.unique(mesh.kind)) == {"base", "body"}

    half = mesh_body(body, half=True)
    half_info = check_mesh(half)
    assert half.half is True
    assert half_info["watertight"]
    assert half_info["outward"]
    assert half_info["valid_panels"]
    assert half_info["n_self_intersections"] == 0
    assert half_info["volume"] == pytest.approx(0.5 * info["volume"], rel=1e-12)
    assert np.min(half.nodes[:, 1]) >= -1e-12


def test_body_mesh_has_no_degenerate_panel():
    """Check that every panel has a positive area and a proper corner loop."""
    mesh = mesh_body(_flat_body())
    corners = mesh.nodes[mesh.panels]
    for row in corners:
        loop = []
        for point in row:
            if not loop or not np.array_equal(point, loop[-1]):
                loop.append(point)
        if len(loop) > 1 and np.array_equal(loop[-1], loop[0]):
            loop.pop()
        assert len(loop) >= 3
        for i in range(len(loop)):
            assert np.linalg.norm(loop[(i + 1) % len(loop)] - loop[i]) > 0.0
    area = _panel_geometry_batch(corners)[0]
    assert np.all(area > 0.0)


def test_body_mesh_volume_converges():
    """Check the enclosed volume against SlenderBody.volume with the mesh order.

    The flat panels lie inside the curved body, so the error is negative.
    The expected order is 2 (the panel chord error); the test asks for 1.5 on
    each refinement step of a factor 2 in both counts.
    """
    body = _spheroid()
    levels = (14, 28, 56)
    error = []
    for n in levels:
        info = check_mesh(mesh_body(body, n, n))
        error.append(abs(info["volume"] / body.volume() - 1.0))
    print(f"body volume error for counts {levels}: {error}")
    assert error[0] < 0.1
    for k in range(len(levels) - 1):
        assert error[k + 1] < error[k]
        order = math.log(error[k] / error[k + 1]) / math.log(levels[k + 1] / levels[k])
        assert order >= 1.5, f"volume order {order:.2f} below 1.5 ({levels[k]} to {levels[k + 1]})"


def test_body_mesh_panel_quality():
    """Check the panel quality limits of the default mesh.

    The stated limits: median aspect ratio at most 5, maximum aspect ratio at
    most 10 for the spheroid (the default counts), maximum skew at most 0.99,
    warp at most 1e-6, and the largest size ratio of neighbour panels at most
    3. The maximum aspect ratio of a very flat body grows with n_circ, so its
    limit is 60; the median is the metric that the trust score reads.
    """
    body = _spheroid()
    info = check_mesh(mesh_body(body))
    assert np.median(info["aspect_ratio"]) <= 5.0
    assert info["max_aspect_ratio"] <= 10.0
    assert info["max_skew"] <= 0.99
    assert info["max_warp"] <= 1e-6
    assert _max_size_jump(mesh_body(body)) <= 3.0

    flat_mesh = mesh_body(_flat_body())
    flat = check_mesh(flat_mesh)
    assert np.median(flat["aspect_ratio"]) <= 8.0
    assert flat["max_aspect_ratio"] <= 60.0
    assert flat["max_skew"] <= 0.99
    assert _max_size_jump(flat_mesh) <= 8.0


def test_body_mesh_keeps_body_stations():
    """Check that each station of the body input is a ring row of the mesh."""
    body = SlenderBody(x=[0.0, 1.0, 2.5, 5.0], width=[0.0, 0.8, 1.0, 0.0], height=[0.0, 0.5, 0.6, 0.0])
    mesh = mesh_body(body, 12, 12)
    stations = np.unique(np.round(mesh.nodes[:, 0], 12))
    for value in body.x[1:-1]:
        assert np.any(np.abs(stations - value) <= 1e-9), f"body station {value} m is not a ring"


def test_body_mesh_blunt_base_kind_and_area():
    """Check that a blunt end is closed by base panels of the section area."""
    body = SlenderBody(x=[0.0, 2.0], width=[1.0, 1.0], height=[0.6, 0.6])
    mesh = mesh_body(body, 10, 32)
    info = check_mesh(mesh)
    assert info["watertight"]
    assert info["outward"]
    assert info["volume"] == pytest.approx(body.volume(), rel=2e-2)
    base = mesh.kind == "base"
    # Each blunt end has max(8, 10 // 2) = 8 base rings of 32 panels.
    assert np.sum(base) == 2 * 8 * 32
    base_area = np.sum(_panel_geometry_batch(mesh.nodes[mesh.panels[base]])[0])
    # The base disk covers the inscribed polygon of the ring, so it is smaller
    # than the exact ellipse by the equal-arc discretization (0.7 % here).
    assert base_area == pytest.approx(2 * body.base_area(), rel=1e-2)


def test_body_mesh_frame_and_mirror():
    """Check the body frame: every ring node lies on its section ellipse.

    The node positions are mapped back to the local frame of the body, and
    the ellipse equation must hold with the interpolated section. The
    mirrored body gives the y mirror of the same node set.
    """
    body = SlenderBody(
        x=[0.0, 1.5, 4.0], width=[0.0, 1.0, 0.0], height=[0.0, 0.5, 0.0],
        centerline_z=[0.0, 0.1, 0.2], position=[1.0, 2.0, 3.0], roll=0.1, pitch=0.2, yaw=0.05,
    )
    n_circ = 12
    mesh = mesh_body(body, 12, n_circ)
    sign = -1 if body.mirror_y else 1
    origin = body.position * np.array([1, sign, 1])
    axes = rotation_matrix(sign * body.roll, body.pitch, sign * body.yaw)
    local = (mesh.nodes - origin) @ axes
    ring = local[:-2]
    x = ring[:, 0]
    a = 0.5 * np.interp(x, body.x, body.width)
    b = 0.5 * np.interp(x, body.x, body.height)
    z = np.interp(x, body.x, body.centerline_z)
    on_surface = (ring[:, 1] / a) ** 2 + ((ring[:, 2] - z) / b) ** 2
    assert np.max(np.abs(on_surface - 1.0)) <= 1e-11
    cap = local[-2:]
    assert np.allclose(cap[:, 1], 0.0, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(cap[:, 0], [np.min(x), np.max(x)], rtol=0, atol=1e-12)

    mirrored = mesh_body(body.mirrored(), 12, n_circ)
    tree = cKDTree(mesh.nodes)
    distance, _ = tree.query(mirrored.nodes * np.array([1.0, -1.0, 1.0]))
    assert np.max(distance) <= 1e-12


def test_ellipsoid_zero_lift_and_munk_moment():
    """Check zero lift and the Munk moment of a spheroid against Lamb's value.

    The exact value is the added-mass moment with Lamb's inertia
    coefficients, in the sin(2 alpha) form: Cm = Cm_alpha sin(2 alpha) / 2.
    The tolerance is 1 % at the default mesh, and the error must fall over
    three meshes.
    """
    body = _spheroid()
    s_ref, _, c_ref, _ = _references(body)
    exact = _munk_exact(body, s_ref, c_ref) * math.sin(2 * _ALPHA) / 2.0
    error = []
    for n in (20, 32, 56):
        _, result = _solve(mesh_body(body, n, n), body)
        assert abs(result.CL) < 1e-12, f"closed body lift {result.CL} is not zero"
        error.append(abs(result.Cm / exact - 1.0))
    print(f"Munk moment error for counts (20, 32, 56): {error}")
    assert error[1] <= 0.01
    assert error[2] <= 0.005
    assert error[0] > error[1] > error[2]


def test_ellipsoid_surface_cp():
    """Check the surface Cp of the spheroid against the exact ellipsoid solution.

    The middle-body Cp RMS (panels at least 0.5 m from either end) must fall
    over the three meshes (20, 32, 56). The tolerance is a total RMS error of
    0.02 at the default mesh, and the total RMS must fall from 32 to 56. The
    largest errors are the tip closure panels of the pointed ends: a flat
    panel closure at a pointed end falls only slowly with refinement, so the
    total RMS is not monotone on coarse meshes (see the theory page).
    """
    body = _spheroid()
    middle_rms = []
    total_rms = {}
    for n in (20, 32, 56):
        solver, result = _solve(mesh_body(body, n, n), body)
        error = np.asarray(result.cp) - _exact_cp(solver, body)
        xc = solver.centroids[:, 0]
        middle = np.minimum(xc, 8.0 - xc) >= 0.5
        middle_rms.append(float(np.sqrt(np.mean(error[middle] ** 2))))
        total_rms[n] = float(np.sqrt(np.mean(error**2)))
        if n >= 32:
            assert np.max(np.abs(error)) < 0.1
    print(f"surface Cp RMS for counts (20, 32, 56): total {total_rms}, middle {middle_rms}")
    assert total_rms[32] < 0.02
    assert total_rms[56] < total_rms[32]
    assert middle_rms[0] > middle_rms[1] > middle_rms[2]


def test_half_mesh_matches_full_mesh():
    """Check that the half body mesh gives the same solve as the full one."""
    body = _spheroid()
    full_solver, full = _solve(mesh_body(body), body)
    half_solver, half = _solve(mesh_body(body, half=True), body)
    assert half.CL == pytest.approx(full.CL, abs=1e-12)
    assert half.Cm == pytest.approx(full.Cm, rel=1e-9)
    distance, index = cKDTree(full_solver.centroids).query(half_solver.centroids)
    assert np.max(distance) <= 1e-9
    assert np.max(np.abs(np.asarray(half.cp) - np.asarray(full.cp)[index])) <= 1e-8


@pytest.mark.parametrize("half", [True, False])
@pytest.mark.parametrize("nose, length, diameter", [
    (1.05, 1.0, 0.25), (5.9, 21.7, 2.0), (1.1, 6.0, 1.0), (1.3, 3.0, 1.0), (0.2, 12.0, 1.0), (0.3, 0.1, 0.02)])
def test_a_spheroid_has_the_same_mesh_at_each_nose_station(nose, length, diameter, half):
    """The two tips are points at each station [m] of the nose.

    Regression: the computed radius at a tip was about 1e-8 times the
    diameter by round-off, so a tip was a blunt end with a flat disk.
    """
    def body(start: float) -> SlenderBody:
        return SlenderBody(x=[start, start + 0.5 * length, start + length], width=[0.0, diameter, 0.0],
                           height=[0.0, diameter, 0.0], profile="spheroid")

    centred = mesh_body(body(-0.5 * length), half=half)
    mesh = mesh_body(body(nose), half=half)
    np.testing.assert_array_equal(mesh.panels, centred.panels)
    np.testing.assert_allclose(mesh.nodes - [nose + 0.5 * length, 0.0, 0.0], centred.nodes, atol=1e-9 * length)
    assert "base" in mesh.kind and check_mesh(mesh)["volume"] == pytest.approx(check_mesh(centred)["volume"], rel=1e-9)


def test_body_mesh_bad_input():
    """Check the refusals of the builder."""
    body = _spheroid()
    with pytest.raises(InputError):
        mesh_body(SlenderBody(x=[0, 2, 4], width=[0, 1, 0], height=[0, 1, 0], position=[0, 1, 0]), half=True)
    with pytest.raises(InputError):
        mesh_body(SlenderBody(x=[0, 2, 4], width=[0, 1, 0], height=[0, 1, 0], roll=0.1), half=True)
    with pytest.raises(InputError):
        mesh_body(SlenderBody(x=[0, 2, 4], width=[0, 1, 0], height=[0, 1, 0], mirror_y=True), half=True)
    with pytest.raises(InputError):
        mesh_body(SlenderBody(x=[0, 2, 4], width=[0, 1, 0], height=[0.2, 1, 0]))
    with pytest.raises(InputError):
        mesh_body(SlenderBody(x=[0, 1, 2], width=[0, 0, 0.5], height=[0, 0.3, 0.3]))
    with pytest.raises(ValueError):
        mesh_body(body, half=True, n_circ=15)
    with pytest.raises(ValueError):
        mesh_body(body, n_rings=0)
    with pytest.raises(ValueError):
        mesh_body(body, n_circ=2)
    with pytest.raises(ValueError):
        mesh_body(body, spacing="other")
    with pytest.raises(ValueError):
        mesh_body(SlenderBody(x=[0, 2, 4], width=[0, 1, 0], height=[0, 1, 0]), n_rings=1)


def _wing(name: str = "Wing", z: float = 1.5, y: float = 0.0) -> LiftingSurface:
    """Return a rectangular symmetric wing at a height [m]."""
    return LiftingSurface(
        name=name,
        semi_span=2.0,
        sections=[WingSection(y_frac=0.0, chord=1.0), WingSection(y_frac=1.0, chord=1.0)],
        is_symmetric=True,
        position=np.array([0.0, y, z]),
    )


def _section_coords(n: int = 41) -> np.ndarray:
    """Return symmetric unit-chord Selig coordinates of a thin section."""
    x = np.linspace(0.0, 1.0, n)
    thickness = 0.06 * np.sin(np.pi * x)
    upper = np.column_stack([x[::-1], thickness[::-1]])
    lower = np.column_stack([x[1:], -thickness[1:]])
    return np.vstack([upper, lower])


def _fuselage(name: str = "Fuselage", z: float = 0.0, y: float = 0.0) -> SlenderBody:
    """Return a spheroid fuselage of length 6 m on the x axis."""
    return SlenderBody(
        name=name, x=[0.0, 3.0, 6.0], width=[0.0, 1.0, 0.0], height=[0.0, 1.0, 0.0],
        profile="spheroid", position=np.array([0.0, y, z]),
    )


def test_mesh_aircraft_merges_body_without_changing_wing():
    """Check the merge: wing first and unchanged, then the body.

    The wing nodes, panels, strip indices and kinds must be the same as in a
    mesh without a body. The body panels come after them, with component 1,
    strip index -1, and kinds "body" and "base".
    """
    wing = _wing()
    body = _fuselage()
    coords = [_section_coords()]
    wing_only = mesh_aircraft(Aircraft(name="A", surfaces=[wing]), coords, n_chord=8, n_span=6)
    merged = mesh_aircraft(Aircraft(name="A", surfaces=[wing], bodies=[body]), coords, n_chord=8, n_span=6)
    n = wing_only.panels.shape[0]
    assert merged.panels.shape[0] > n
    np.testing.assert_array_equal(merged.nodes[: wing_only.nodes.shape[0]], wing_only.nodes)
    np.testing.assert_array_equal(merged.panels[:n], wing_only.panels)
    np.testing.assert_array_equal(merged.kind[:n], wing_only.kind)
    np.testing.assert_array_equal(merged.strip[:n], wing_only.strip)
    np.testing.assert_array_equal(merged.component[:n], wing_only.component)
    body_panels = merged.component == 1
    assert np.all(merged.strip[body_panels] == -1)
    assert set(np.unique(merged.kind[body_panels])) == {"base", "body"}
    info = check_mesh(merged)
    assert info["watertight"]
    assert info["outward"]
    assert info["valid_panels"]


def test_mesh_aircraft_refuses_wing_through_body():
    """Check the refusal of a wing that enters or touches the body, with both names."""
    body = _fuselage()
    for z in (0.0, 0.3):
        with pytest.raises(InputError) as exc:
            mesh_aircraft(
                Aircraft(name="A", surfaces=[_wing(z=z)], bodies=[body]), [_section_coords()], n_chord=8, n_span=6,
            )
        assert "Fuselage" in str(exc.value)
        assert "Wing" in str(exc.value)
    clear = _wing(z=2.0)
    mesh = mesh_aircraft(Aircraft(name="A", surfaces=[clear], bodies=[body]), [_section_coords()], n_chord=8, n_span=6)
    assert np.unique(mesh.component).size == 2


def test_mesh_aircraft_half_with_centreline_body():
    """Check the half aircraft mesh with a body on the centreline."""
    wing = _wing(z=1.5)
    body = _fuselage()
    mesh = mesh_aircraft(
        Aircraft(name="A", surfaces=[wing], bodies=[body]), [_section_coords()], n_chord=8, n_span=6, half=True,
    )
    assert mesh.half is True
    assert check_mesh(mesh)["watertight"]
    with pytest.raises(InputError):
        mesh_aircraft(
            Aircraft(name="A", surfaces=[wing], bodies=[_fuselage(y=1.0)]),
            [_section_coords()], n_chord=8, n_span=6, half=True,
        )


def test_combine_panel_meshes_offsets():
    """Check the component, panel and node offsets of the merge."""
    first = mesh_body(_spheroid())
    second = mesh_body(SlenderBody(x=[0.0, 2.0], width=[1.0, 1.0], height=[0.6, 0.6]))
    combined = combine_panel_meshes([first, second])
    assert combined.nodes.shape[0] == first.nodes.shape[0] + second.nodes.shape[0]
    assert combined.panels.shape[0] == first.panels.shape[0] + second.panels.shape[0]
    np.testing.assert_array_equal(combined.component, np.r_[
        np.zeros(first.panels.shape[0], dtype=np.int64),
        np.ones(second.panels.shape[0], dtype=np.int64),
    ])
    np.testing.assert_array_equal(combined.panels[first.panels.shape[0]:], second.panels + first.nodes.shape[0])
    np.testing.assert_array_equal(combined.nodes[first.nodes.shape[0]:], second.nodes)
    assert combined.wake_edges.shape == (0, 4)
    with pytest.raises(ValueError):
        combine_panel_meshes([])


def test_combine_panel_meshes_refuses_half_disagreement():
    """Check that a half mesh cannot be combined with a full mesh."""
    half = mesh_body(_spheroid(), half=True)
    full = mesh_body(_spheroid())
    with pytest.raises(ValueError):
        combine_panel_meshes([full, half])
    with pytest.raises(ValueError):
        combine_panel_meshes([half, full])
    combined = combine_panel_meshes([half, mesh_body(_spheroid(), half=True)])
    assert combined.half is True


def test_body_mesh_merges_near_coincident_stations():
    """Check that near-coincident body stations are merged before the rings are built.

    Two stations 1e-9 m apart would give a band with an aspect ratio above
    1e8. The builder merges stations closer than the relative tolerance of
    the body length and keeps one ring per group.
    """
    close = SlenderBody(
        x=[0.0, 4.0, 4.0 + 1e-9, 8.0],
        width=[0.0, 1.0, 1.0, 0.0],
        height=[0.0, 1.0, 1.0, 0.0],
    )
    reference = SlenderBody(x=[0.0, 4.0, 8.0], width=[0.0, 1.0, 0.0], height=[0.0, 1.0, 0.0])
    mesh = mesh_body(close)
    ref = mesh_body(reference)
    assert mesh.panels.shape[0] == ref.panels.shape[0]
    info = check_mesh(mesh)
    assert info["watertight"]
    assert info["outward"]
    assert info["max_aspect_ratio"] <= 60.0


def test_mesh_aircraft_body_only_returns_body_mesh():
    """Check that mesh_aircraft with bodies and no surfaces returns the body mesh."""
    body = _fuselage()
    mesh = mesh_aircraft(Aircraft(name="A", surfaces=[], bodies=[body]), [])
    direct = mesh_body(body)
    np.testing.assert_array_equal(mesh.nodes, direct.nodes)
    np.testing.assert_array_equal(mesh.panels, direct.panels)
    np.testing.assert_array_equal(mesh.kind, direct.kind)
    assert mesh.half is False
    assert check_mesh(mesh)["watertight"]
    half_mesh = mesh_aircraft(Aircraft(name="A", surfaces=[], bodies=[body]), {}, half=True)
    assert half_mesh.half is True
    assert check_mesh(half_mesh)["watertight"]
    with pytest.raises(InputError):
        mesh_aircraft(Aircraft(name="A", surfaces=[], bodies=[_fuselage(y=1.0)]), {}, half=True)


def test_mesh_aircraft_refuses_touching_bodies():
    """Check refusal of two bodies that touch or overlap, with both names."""
    first = _fuselage(name="PodA")
    second = _fuselage(name="PodB", y=0.5)
    with pytest.raises(InputError) as exc:
        mesh_aircraft(Aircraft(name="A", surfaces=[], bodies=[first, second]), [])
    assert "PodA" in str(exc.value)
    assert "PodB" in str(exc.value)
    clear = mesh_aircraft(Aircraft(name="A", surfaces=[], bodies=[first, _fuselage(name="PodB", y=1.5)]), [])
    assert np.unique(clear.component).size == 2


def _blunt_base_body() -> SlenderBody:
    """Return the blunt-base body: conical nose to 1 m, cylinder to 6 m, diameter 1 m, flat base."""
    return SlenderBody(x=[0.0, 1.0, 6.0], width=[0.0, 1.0, 1.0], height=[0.0, 1.0, 1.0])


def _base_ring_radii(mesh, x_end: float) -> np.ndarray:
    """Return the sorted distinct radii [m] of the nodes on the end plane x = x_end."""
    nodes = np.asarray(mesh.nodes)
    on_plane = np.abs(nodes[:, 0] - x_end) < 1e-12
    radii = np.hypot(nodes[on_plane, 1], nodes[on_plane, 2])
    return np.unique(np.round(radii, 12))


@pytest.mark.parametrize(("n_rings", "n_base"), [(32, 16), (24, 12), (4, 8), (8, 8)])
def test_blunt_end_base_disk_has_rings_clustered_at_the_rim(n_rings, n_base):
    """A blunt end is closed by base rings at r/R = cos(pi i / (2 n_base)); a pointed end keeps its small fan."""
    from ventorum.panel3d.body_mesh import BODY_MIN_BASE_RINGS

    assert BODY_MIN_BASE_RINGS == 8
    body = _blunt_base_body()
    mesh = mesh_body(body, n_rings=n_rings, n_circ=32)
    info = check_mesh(mesh)
    assert info["watertight"] and info["outward"] and info["valid_panels"]
    assert info["volume"] == pytest.approx(body.volume(), rel=2e-2)
    radii = _base_ring_radii(mesh, 6.0)
    expected = 0.5 * np.cos(0.5 * np.pi * np.arange(n_base) / n_base)
    np.testing.assert_allclose(np.sort(radii[radii > 0.0]), np.sort(expected), rtol=0.0, atol=1e-12)
    assert radii[0] == 0.0
    base = mesh.kind == "base"
    tail = base & (mesh.nodes[mesh.panels[:, 0], 0] > 5.0)
    triangles = mesh.panels[:, 2] == mesh.panels[:, 3]
    assert int(np.sum(tail)) == n_base * 32
    assert int(np.sum(tail & triangles)) == 32
    # The pointed nose keeps one small fan of 32 triangles.
    assert int(np.sum(base & ~tail)) == 32
    assert bool(np.all(triangles[base & ~tail]))
    # The base disk is flat: the total base area is the area of the rim polygon.
    area = _panel_geometry_batch(mesh.nodes[mesh.panels[tail]])[0]
    rim = 0.5 * 32 * 0.25 * np.sin(2.0 * np.pi / 32)
    assert float(np.sum(area)) == pytest.approx(rim, rel=1e-12)
    half = mesh_body(body, n_rings=n_rings, n_circ=32, half=True)
    assert int(np.sum((half.kind == "base") & (half.nodes[half.panels[:, 0], 0] > 5.0))) == n_base * 16


def _ring_mean_cp(solver, result, x_end: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the ring radii [m] and the mean Cp [-] of the base panels of the end plane, centre first."""
    centroids = solver.centroids
    kind = np.asarray(solver.mesh.kind)
    on_base = (kind == "base") & (np.abs(centroids[:, 0] - x_end) < 1e-9)
    radius = np.round(np.hypot(centroids[on_base, 1], centroids[on_base, 2]), 9)
    cp = np.asarray(result.cp)[on_base]
    rings = np.unique(radius)
    return rings, np.array([np.mean(cp[radius == r]) for r in rings])


def test_blunt_base_attached_flow_has_stagnation_at_the_centre_and_cp_falling_toward_the_rim():
    """At alpha 0 the base-centre Cp is within 0.01 of +1 and the ring Cp falls monotonically to the ring next to the rim.

    The thin rim ring (about 1 % of the base area at the default counts)
    keeps a Cp near +1 in every measured mesh: the surface gradient cuts the
    rim, and the flow at the convex rim corner is singular. The test checks
    the rings inside it and the small area of the rim ring.
    """
    body = _blunt_base_body()
    solver, result = _solve(mesh_body(body, half=True), body, alpha=0.0)
    rings, cp = _ring_mean_cp(solver, result, 6.0)
    print(f"blunt base ring Cp at alpha 0, centre to rim: {np.round(cp, 3)}")
    assert len(rings) >= 8
    assert abs(cp[0] - 1.0) <= 0.01
    assert bool(np.all(np.diff(cp[:-1]) < 0.0)), cp
    assert cp[-2] < -1.0
    centroids = solver.centroids
    kind = np.asarray(solver.mesh.kind)
    on_base = (kind == "base") & (np.abs(centroids[:, 0] - 6.0) < 1e-9)
    radius = np.round(np.hypot(centroids[:, 1], centroids[:, 2]), 9)
    rim = on_base & (radius == rings[-1])
    assert float(np.sum(solver.areas[rim]) / np.sum(solver.areas[on_base])) < 0.02


@pytest.mark.slow
def test_blunt_base_force_falls_when_the_side_and_the_base_are_refined_together():
    """d'Alembert trend: |CD_pressure| (alpha 0) and |CN| (alpha 4 deg) fall over three meshes."""
    body = _blunt_base_body()
    drag, normal = [], []
    for n in (24, 32, 40):
        mesh = mesh_body(body, n_rings=n, n_circ=n, half=True)
        solver, zero = _solve(mesh, body, alpha=0.0)
        four = solver.solve(FlightCondition(V_inf=_V_INF, alpha=_ALPHA, rho=1.225))
        drag.append(abs(zero.CD_pressure))
        normal.append(abs(four.CL * math.cos(_ALPHA) + four.CD_pressure * math.sin(_ALPHA)))
    print(f"blunt base |CD_pressure| (24, 32, 40): {drag}; |CN|: {normal}")
    for values in (drag, normal):
        assert values[0] > values[1] > values[2]
        order = math.log(values[0] / values[2]) / math.log(40.0 / 24.0)
        assert order > 0.2


def test_sphere_above_a_wall_matches_the_exact_dipole_image_force():
    """Ground force of a sphere above a wall against exact potential flow (verification of the body images).

    A sphere of radius a in a stream parallel to a wall at centre height h is
    a dipole of strength U a^3 / 2 with its wall image; the image raises the
    dipole strength by the factor 1 / (1 - a^3 / (16 h^3)), and the Lagally
    force of the image field on the dipole gives
    CL = -(3/8) (a/h)^4 (1 - a^3 / (16 h^3))^-2 on S = pi a^2 (an attraction;
    the next term is of order (a/h)^5). The Richardson value (order 2, the
    order of the volume error) of the 32 and 48 meshes must be within 0.2 %
    of this value at h/a 3 and 4.
    """
    a = 0.5
    sphere = SlenderBody(x=[0.0, a, 2.0 * a], width=[0.0, 2.0 * a, 0.0], height=[0.0, 2.0 * a, 0.0],
                         profile="spheroid")
    heights = (3.0, 4.0)
    values = {}
    for n in (32, 48):
        solver = PanelSolver(mesh_body(sphere, n_rings=n, n_circ=n, half=True), S_ref=math.pi * a * a,
                             b_ref=1.0, c_ref=1.0, ref_point=np.array([a, 0.0, 0.0]), backend="numba")
        for ratio in heights:
            values[n, ratio] = solver.solve(FlightCondition(V_inf=_V_INF, alpha=0.0, rho=1.225, h=ratio * a)).CL
    for ratio in heights:
        exact = -(3.0 / 8.0) * ratio**-4 * (1.0 - 1.0 / (16.0 * ratio**3)) ** -2
        coarse, fine = values[32, ratio], values[48, ratio]
        richardson = fine + (fine - coarse) / ((48.0 / 32.0) ** 2 - 1.0)
        print(f"sphere above a wall, h/a {ratio}: CL 32 {coarse:+.6f}, 48 {fine:+.6f}, Richardson "
              f"{richardson:+.6f}, exact limit {exact:+.6f} (ratio {richardson / exact:.5f})")
        assert coarse < 0.0 and fine < coarse
        assert abs(richardson / exact - 1.0) < 0.002
