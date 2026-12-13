"""Check the chord grid and flap lift derivatives on the mean surface."""

import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero.loads import leg_force_rules
from ventorum.airfoil import airfoil
from ventorum.core.errors import InputError
from ventorum.geometry import lattice, lattice_cache
from ventorum.panel3d.convergence import order_and_extrapolation
from ventorum.sensitivity.adjoint import _recover_xi
from ventorum.unsteady.rings import build_ring_lattice
from ventorum.unsteady.timedomain import _build_control_rig, _deform_body_geometry

_HINGES = (0.65, 0.75, 0.80, 0.85, 0.90)
_SPACINGS = ("uniform", "cosine")


@pytest.fixture(autouse=True)
def _cpu():
    device, precision = gpu.get_device(), gpu._precision
    gpu.set_device("cpu")
    gpu.set_precision("float64")
    lattice_cache.clear()
    yield
    lattice_cache.clear()
    gpu.set_precision(precision)
    gpu.set_device(device)


def _wing(shape, controls=()):
    """Make a rectangular wing with span 8 m and chord 1 m."""
    return vt.Aircraft(surfaces=[vt.LiftingSurface(
        name="wing", semi_span=4.0, controls=list(controls),
        sections=[vt.WingSection(eta, 1.0, shape=shape) for eta in (0.0, 1.0)],
    )])


def _mesh(ac, count, spacing):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*hinge snaps.*")
        lat = lattice.build_lattice(ac, vt.SolverSettings(n_panels=8), n_chord=count, chord_spacing=spacing)
    assert lat.n_chord == count
    assert not any("hinge snaps" in note for note in lat.mesh_warnings)
    return lat


def _edges(lat):
    """Return chord fractions [-] from the physical panel lengths [m]."""
    lengths = lat.panel_length.reshape(lat.n_strips, lat.n_chord) / lat.chord[:, None]
    assert np.all(lengths > 0.0)
    edges = np.cumsum(lengths, axis=1)
    np.testing.assert_allclose(edges[:, -1], 1.0, rtol=0, atol=1e-14)
    return edges[:, :-1]


@pytest.mark.parametrize("spacing", _SPACINGS)
@pytest.mark.parametrize("hinge", _HINGES)
def test_exact_grid_for_both_flaps(hinge, spacing):
    """Fit the stored station even if neither side needs a short-chord map."""
    clean = airfoil("0012", n_points=161)
    flap = clean.with_flap(hinge, 1.0)
    rigid = _wing(clean, [vt.ControlSurface("flap", 0, 1, hinge)])
    shaped = _wing(flap)
    for count in range(8, 33):
        control = _mesh(rigid, count, spacing)
        assert control.control_info[0]["hinge_x_c_eff"] == hinge
        for ac, lat, h in ((rigid, control, hinge), (shaped, _mesh(shaped, count, spacing), flap.reference.hinge_x_c)):
            assert np.all(np.min(abs(_edges(lat) - h), axis=1) < 1e-14)
            xi = _recover_xi(lat, ac)
            assert np.all(np.any(xi == h, axis=1))
            np.testing.assert_array_equal(np.diff(xi, axis=1).ravel(), lat.panel_length)


@pytest.mark.parametrize("spacing", _SPACINGS)
@pytest.mark.parametrize("control", [False, True])
def test_unmodified_grid_bits(monkeypatch, spacing, control):
    """An aligned control and a clean cambered wing keep the base lattice."""
    h = lattice._chordwise_fractions(8, spacing)[6]
    ac = _wing("2412", [vt.ControlSurface("flap", 0, 1, h, 0.1)] if control else [])
    actual = _mesh(ac, 8, spacing)
    assert "strip_xi" not in actual.geom_cache
    assert "strip_xi" not in actual.geom_cache.get("flap_field", {})
    np.testing.assert_array_equal(_recover_xi(actual, ac), np.tile(lattice._chordwise_fractions(8, spacing), (16, 1)))

    def original_grid(xi, surf, controls, lines, node_eta, *args, **kwargs):
        return [xi] * (len(node_eta) - 1)

    monkeypatch.setattr(lattice, "_hinge_grids", original_grid)
    lattice_cache.clear()
    base = _mesh(ac, 8, spacing)
    for name in ("a", "b", "cp", "normal_bc", "a_kink", "b_kink", "a_te", "b_te", "leg_next", "panel_length", "rc"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(base, name), err_msg=name)


@pytest.mark.parametrize("spacing", ["cosine", "full-cosine"])
def test_cosine_flap_keeps_the_panel_across_the_hinge(spacing):
    """Retain the aft resolution of a short flap on a clustered grid."""
    ac = _wing(None, [vt.ControlSurface("flap", 0, 1, 0.75)])
    base = lattice._chordwise_fractions(16, spacing)
    index = np.searchsorted(base, 0.75) - 1
    mesh = _mesh(ac, 16, spacing)
    xi = _recover_xi(mesh, ac)
    assert np.all(xi[:, index] == 0.75)
    for part in (slice(None, index + 1), slice(index, None)):
        lengths = np.diff(base[part])
        fitted = np.diff(xi[0, part])
        np.testing.assert_allclose(fitted / fitted.sum(), lengths / lengths.sum(), rtol=0, atol=1e-14)


@pytest.mark.parametrize("spacing", _SPACINGS)
def test_part_span_fit_is_independent_of_the_span_count(spacing):
    """A coarse join can cover the last clean strip of the span mesh."""
    ac = _wing(None, [vt.ControlSurface("flap", 0.5, 1, 0.75)])
    grid = lattice._chordwise_fractions(4, spacing)
    grid[1 + np.argmin(abs(grid[1:-1] - 0.75))] = 0.75
    for n in (4, 16):
        lat = lattice.build_lattice(ac, vt.SolverSettings(n_panels=n), n_chord=4, chord_spacing=spacing)
        fitted = np.isfinite(lat.geom_cache["flap_field"]["hinge"])
        assert fitted.all() == (n == 4)
        np.testing.assert_array_equal(_recover_xi(lat, ac)[fitted], np.tile(grid, (fitted.sum(), 1)))


def test_stored_hinges_and_control_share_the_grid():
    """Both section splines contribute to the slope at each span station."""
    clean = airfoil("2412")
    ac = _wing(clean.with_flap(0.65, 3.0), [vt.ControlSurface("flap", 0, 1, 0.85)])
    sections = ac.surfaces[0].sections
    sections[-1].shape = clean.with_flap(0.75, -2.0)
    edges = _edges(_mesh(ac, 8, "cosine"))
    for h in [s.shape.reference.hinge_x_c for s in sections] + [0.85]:
        assert np.all(np.min(abs(edges - h), axis=1) < 1e-14)
    assert np.all(edges == edges[0])
    with pytest.raises(InputError, match="n_chord"):
        _mesh(ac, 3, "cosine")


@pytest.mark.parametrize("spacing", _SPACINGS)
def test_touching_hinges_share_rows(spacing):
    """The seal and its two controls use one grid through zero deflection."""
    controls = [vt.ControlSurface("left", 0, 0.5, 0.65), vt.ControlSurface("right", 0.5, 1, 0.85)]
    neutral = _mesh(_wing("2412", controls), 16, spacing)
    controls[0].deflection = 0.1
    moved = _mesh(_wing("2412", controls[::-1]), 16, spacing)
    np.testing.assert_array_equal(moved.panel_length, neutral.panel_length)
    edges = _edges(moved)
    seal = moved.geom_cache["flap_field"]["edge_hinge"]
    assert np.all(edges == edges[0])
    for h in np.unique(seal):
        assert np.min(abs(edges[0] - h)) < 1e-14
    np.testing.assert_allclose(moved.b[:-16], moved.a[16:], rtol=0, atol=1e-14)


def test_fitted_edges_preserve_a_nearby_aligned_row():
    """Fit two extra hinges without moving the aligned aileron row."""
    controls = [vt.ControlSurface("flap", 0, 0.5, 0.7), vt.ControlSurface("aileron", 0.5, 1, 0.75)]
    mesh = _mesh(_wing(None, controls), 16, "uniform")
    edges = _edges(mesh)
    np.testing.assert_allclose(edges[:, 11], 0.75, rtol=0, atol=1e-14)
    np.testing.assert_allclose(edges[:, 10], 0.725, rtol=0, atol=1e-14)
    np.testing.assert_allclose(edges[:, 9], 0.70, rtol=0, atol=1e-14)


@pytest.mark.parametrize("outer", [True, False])
@pytest.mark.parametrize("span_spacing", ["uniform", "auto"])
def test_last_panel_returns_to_base_spacing_away_from_seal(outer, span_spacing):
    """A one-panel flap fixes the closure spacing up to the common edge."""
    h1, h2 = (0.5, 0.875) if outer else (0.875, 0.5)
    ac = _wing(None, [vt.ControlSurface("inner", 0, 0.5, h1), vt.ControlSurface("outer", 0.5, 1, h2)])
    ac.surfaces[0].spacing = span_spacing
    lat = _mesh(ac, 6, "uniform")
    xi = _recover_xi(lat, ac)
    np.testing.assert_array_equal(xi, xi[::-1])
    rows = xi[lat.eta > 0]
    if not outer:
        rows = rows[::-1]
    assert np.all(rows[:, 3] == 0.5)
    assert np.all(rows[:, 4] == 0.6875)
    # Automatic span spacing can put more strips on one side of the join.
    join = np.count_nonzero((lat.eta > 0) & ((lat.eta < 0.5) if outer else (lat.eta > 0.5)))
    assert 3 <= join <= 5
    if span_spacing == "uniform":
        assert join == 4
    assert np.all(rows[join - 1:, 5] == 0.875)
    assert rows[0, 5] == np.linspace(0, 1, 7)[5]
    assert np.all(np.diff(rows[:join, 5]) > 0.0)
    np.testing.assert_array_equal(rows[join - 1], rows[join])


def test_seal_at_the_original_last_row_keeps_positive_lengths():
    """Keep the fitted row if restoring it would collapse the last interval."""
    ac = _wing(None, [vt.ControlSurface("inner", 0, 0.5, 0.65), vt.ControlSurface("outer", 0.5, 1, 0.85)])
    edges = _edges(_mesh(ac, 4, "uniform"))
    np.testing.assert_allclose(edges, np.tile([0.65, 0.75, 0.85], (16, 1)), rtol=0, atol=1e-14)


def test_one_strip_join_keeps_the_common_last_panel():
    """A single strip has no room to blend the last panel away from the seal."""
    ac = _wing(None, [vt.ControlSurface("inner", 0, 0.125, 0.5), vt.ControlSurface("outer", 0.125, 1, 0.875)])
    ac.surfaces[0].spacing = "uniform"
    edges = _edges(_mesh(ac, 6, "uniform"))
    np.testing.assert_allclose(edges[:, -1], 0.875, rtol=0, atol=1e-14)


def _roll_case(n_span):
    """Return dCl/d(aileron) [1/rad] and the lattice of a flap and an aileron with close hinges."""
    wing = vt.LiftingSurface(
        name="wing", semi_span=9.9, dihedral=np.radians(3), incidence=np.radians(2.5),
        sections=[vt.WingSection(e, 1.98, shape="4415") for e in (0, 1)],
        controls=[vt.ControlSurface("flap", 0.12, 0.65, 0.70, np.radians(5)),
                  vt.ControlSurface("aileron", 0.70, 0.95, 0.72, np.radians(2), symmetric=False)],
    )
    ac = vt.Aircraft(surfaces=[wing])
    settings = vt.SolverSettings(n_panels=n_span, n_chord=8, spacing="uniform", use_symmetry=False)
    condition = vt.FlightCondition(V_inf=75.0, alpha=np.radians(2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        base = vt.analyze(ac, condition, settings)
        ac.set_deflection("aileron", np.radians(2.5))
        moved = vt.analyze(ac, condition, settings)
    return (moved.totals.Cl - base.totals.Cl) / np.radians(0.5), base.details["lattice"]


@pytest.mark.slow
def test_close_hinges_keep_coincident_legs():
    """Each flap strip moves one node, so its legs share nodes with the clean strips."""
    slopes = []
    for n_span in (20, 40, 80):
        slope, lat = _roll_case(n_span)
        assert not any("do not coincide" in note for note in lat.mesh_warnings)
        assert "leg_mid_frac" in lat.geom_cache
        edges = _edges(lat)
        # Each strip has at most one row off the base grid.
        off = np.min(abs(edges[:, :, None] - np.linspace(0, 1, 9)[None, None, 1:-1]), axis=2) > 1e-14
        assert np.all(off.sum(axis=1) <= 1)
        slopes.append(slope)
    steps = abs(np.diff(slopes))
    # The roll derivative converges with the span count (it grew without limit
    # when the flap strips used one common grid of the stations 0.70, 0.71, 0.72).
    assert steps[1] < steps[0], slopes
    assert np.ptp(slopes) <= 0.03 * abs(slopes[-1]), slopes


def _winglet_case(h, shape):
    wing = vt.LiftingSurface(name="wing", semi_span=4.0, controls=[vt.ControlSurface("flap", 0, 1, h, 0.0)],
                             sections=[vt.WingSection(e, 1.0, shape=shape) for e in (0, 1)])
    winglet = vt.LiftingSurface(name="winglet", semi_span=0.8, position=np.array([0.0, 4.0, 0.0]),
                                dihedral=np.radians(80), is_symmetric=False,
                                sections=[vt.WingSection(e, 1.0, shape=shape) for e in (0, 1)])
    return vt.Aircraft(surfaces=[wing, winglet, winglet.mirrored()])


@pytest.mark.slow
@pytest.mark.parametrize("shape,limit", [(None, 0.001), ("2412", 0.006)])
def test_flap_at_a_surface_joint_moves_one_node(shape, limit):
    """The undeflected CL [-] at a winglet joint converges like the aligned grid."""
    assert lattice._joined_surface_ends(_winglet_case(0.7, shape).surfaces) == [True, True, True]
    cl = {}
    for h in (0.70, 0.75):
        cl[h] = []
        for n_span in (16, 32, 64):
            lattice_cache.clear()
            settings = vt.SolverSettings(n_panels=n_span, n_chord=8, chord_spacing="uniform", spacing="uniform")
            result = vt.VortexLatticeSolver().solve(_winglet_case(h, shape), vt.FlightCondition(V_inf=30.0, alpha=0.05),
                                                    settings)
            cl[h].append(result.totals.CL)
            if h == 0.70:
                edges = _edges(result.details["lattice"])
                wing = result.details["lattice"].strip_surface == 0
                np.testing.assert_allclose(edges[wing][:, 5], 0.70, rtol=0, atol=1e-14)
                np.testing.assert_array_equal(np.delete(edges[wing], 5, axis=1),
                                              np.tile(np.delete(np.linspace(0, 1, 9)[1:-1], 5), (wing.sum(), 1)))
    for values in cl.values():
        steps = abs(np.diff(values))
        assert steps[1] < steps[0], values
    # A common remapped grid moved CL by 0.4 % (flat) and 1 % (camber) at 64 strips.
    difference = abs(np.array(cl[0.70]) - np.array(cl[0.75])) / abs(np.array(cl[0.75]))
    assert np.all(difference < limit), difference


def test_short_and_spanwise_panel_warnings():
    """A hinge in the last base panel gives a short panel and a spanwise length jump."""
    ac = _wing(None, [vt.ControlSurface("flap", 0.5, 1, 0.99)])
    lattice_cache.clear()
    with pytest.warns(RuntimeWarning) as caught:
        lat = lattice.build_lattice(ac, vt.SolverSettings(n_panels=8), n_chord=4, chord_spacing="uniform")
    texts = [str(w.message) for w in caught]
    assert any("fitted chord panel has 0.04 times its base length" in m for m in texts), texts
    assert any("changes its length by a factor of 25" in m for m in texts), texts
    assert sum("fitted chord panel" in m or "factor of" in m for m in lat.mesh_warnings) == 2


def test_long_fitted_panel_in_ground_effect_warns():
    """The ground clearance count does not see a fitted panel of 1.92 base lengths."""
    ac = _wing(None, [vt.ControlSurface("flap", 0.5, 1, 0.99, 0.05)])
    settings = vt.SolverSettings(n_panels=8, n_chord=8, chord_spacing="uniform")
    solver = vt.VortexLatticeSolver()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solver.solve(ac, vt.FlightCondition(V_inf=30.0, alpha=0.05), settings)
    assert not any("In ground effect" in str(w.message) for w in caught)
    with pytest.warns(RuntimeWarning, match="In ground effect, a fitted chord panel is 1.92 times"):
        solver.solve(ac, vt.FlightCondition(V_inf=30.0, alpha=0.05, h=0.5), settings)


def test_coarse_seal_keeps_the_physical_hinges():
    """The seal still rotates about the mean when the grid lacks a third row."""
    controls = [vt.ControlSurface("inner", 0, 0.5, 0.65), vt.ControlSurface("outer", 0.5, 1, 0.85)]
    with pytest.warns(RuntimeWarning, match="cannot fit the transition hinge"):
        mesh = _mesh(_wing(None, controls), 3, "uniform")
    edges = _edges(mesh)
    np.testing.assert_allclose(edges[:, 0], 0.65, rtol=0, atol=1e-14)
    np.testing.assert_allclose(edges[:, 1], 0.85, rtol=0, atol=1e-14)
    seal = mesh.geom_cache["flap_field"]["edge_hinge"]
    assert np.any(seal == 0.75)


@pytest.mark.parametrize("angle", [0.0, -2.0])
def test_shape_grid_ring_and_adjoint(angle):
    """Check the stored station, ring corners [m] and incidence derivative [1/rad]."""
    shape = airfoil("0012", n_points=161).with_flap(0.85, angle)
    ac = _wing(shape)
    lat = _mesh(ac, 8, "cosine")
    assert np.all(np.min(abs(_edges(lat) - shape.reference.hinge_x_c), axis=1) < 1e-14)
    rings = build_ring_lattice(lat)
    np.testing.assert_array_equal(rings.corners[:, 0], lat.a)
    np.testing.assert_array_equal(rings.corners[:, 1], lat.b)
    settings = vt.SolverSettings(n_panels=8, n_chord=8, chord_spacing="cosine")
    check = vt.check_gradients(ac, vt.FlightCondition(V_inf=30.0, alpha=0.04), settings, wrt=("alpha",),
                              outputs=("CL", "Cm"), n_directions=0)
    assert check["compared"] == 2
    assert check["pass"], check["details"]


def _slope(h, n, spacing, shaped):
    """Return the centred lift derivative [1/rad] for a step of 1 deg."""
    clean = airfoil("0012", n_points=161)
    settings = vt.SolverSettings(n_panels=8, n_chord=n, chord_spacing=spacing)
    cl = []
    for sign in (-1, 1):
        ac = (_wing(clean.with_flap(h, sign)) if shaped else
              _wing(clean, [vt.ControlSurface("flap", 0, 1, h, np.radians(sign))]))
        result = vt.VortexLatticeSolver().solve(ac, vt.FlightCondition(V_inf=30.0, alpha=0.0), settings)
        assert not any("hinge snaps" in note for note in result.details["lattice"].mesh_warnings)
        cl.append(result.totals.CL)
    return (cl[1] - cl[0]) / np.radians(2.0)


@pytest.mark.slow
@pytest.mark.parametrize("hinge", _HINGES)
def test_lift_derivatives_converge(hinge):
    """Compare with aligned rigid extrapolation and the fine shape [1/rad]."""
    levels = (20, 40, 60)
    rigid = order_and_extrapolation([_slope(hinge, n, "uniform", False) for n in levels], levels)
    assert rigid.in_asymptotic_range
    reference = np.array([rigid.f_extrapolated, _slope(hinge, 60, "uniform", True)])
    for spacing in _SPACINGS:
        slopes = np.array([[_slope(hinge, n, spacing, shape) for shape in (False, True)] for n in (8, 16, 32)])
        split = abs(slopes[:, 1] / slopes[:, 0] - 1.0)
        print(hinge, spacing, "reference", reference, "slopes", slopes.tolist(), "relative difference", split)
        assert np.all(split < 0.031), split
        assert np.all(np.diff(slopes, axis=0) > 0.0), slopes
        assert np.all(np.diff(abs(slopes - reference), axis=0) < 0.0), slopes


@pytest.mark.parametrize("spacing", _SPACINGS)
@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_control_rig_and_gradient(spacing, device):
    """Compare the ring motion [m] and adjoint with a fresh steady lattice."""
    if device == "gpu" and not gpu.available():
        pytest.skip(gpu.unavailable_reason())
    gpu.set_device(device)
    ac = _wing("2412", [vt.ControlSurface("flap", 0, 1, 0.85)])
    base = _mesh(ac, 8, spacing)
    rings = build_ring_lattice(base)
    angle = 0.08  # rad
    rig, _, _ = _build_control_rig(base, rings, leg_force_rules(base)[0], {"flap": np.full(3, angle)},
                                   np.arange(3, dtype=float), 1.0)
    moved = _deform_body_geometry(rig, base, rings, rig.dd_edges[0])
    ac.set_deflection("flap", angle)
    target = _mesh(ac, 8, spacing)
    expected = build_ring_lattice(target)
    for index, ref in enumerate((target.a, target.b, target.cp, target.normal_bc, expected.corners,
                                 expected.te_left, expected.te_right, target.te_left, target.te_right,
                                 expected.side_nodes, target.a_kink, target.b_kink, leg_force_rules(target)[0])):
        np.testing.assert_allclose(moved[index], ref, rtol=1e-12, atol=1e-14)
    settings = vt.SolverSettings(n_panels=8, n_chord=8, chord_spacing=spacing)
    check = vt.check_gradients(ac, vt.FlightCondition(V_inf=30.0, alpha=0.04), settings, wrt=("controls",),
                              outputs=("CL", "Cm"), n_directions=0)
    assert check["groups"]["controls"]["compared"] == 2
    assert check["pass"], check["details"]
