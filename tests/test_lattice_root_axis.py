"""Check the twist axis and strip orientation at the root of a lattice."""

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.geometry.lattice import build_lattice, surface_edge_geometry, surface_reference_line


def _wing(dihedral=15.0, incidence=5.0, symmetric=True):
    return vt.LiftingSurface(
        name="Wing", semi_span=5.0, sweep_le=np.radians(20.0), dihedral=np.radians(dihedral),
        incidence=np.radians(incidence), is_symmetric=symmetric,
        sections=[vt.WingSection(0.0, 2.0), vt.WingSection(1.0, 1.0)],
    )


def _settings(n):
    return vt.SolverSettings(solver_type="vlm", n_panels=n, n_chord=4, spacing="cosine")


def _pair(dihedral):
    right = _wing(dihedral, symmetric=False)
    return vt.Aircraft(surfaces=[right, right.mirrored(name="Wing_L")])


def test_joined_halves_converge_together():
    """A single wing and two joined halves have the same lift at every resolution."""
    flow = vt.FlightCondition(V_inf=50.0, alpha=np.radians(5.0))
    single, pair = [], []
    for n in (12, 24, 48, 80):
        single.append(vt.analyze(_wing(), flow, _settings(n)).totals.CL)
        pair.append(vt.analyze(_pair(15.0), flow, _settings(n)).totals.CL)
    np.testing.assert_allclose(pair, single, rtol=1e-12, atol=1e-14)
    assert np.all(np.diff(single) > 0), single


def test_joined_v_tail():
    """The two root edges of a V-tail coincide. No control points overlap."""
    flow = vt.FlightCondition(V_inf=50.0, alpha=np.radians(5.0))
    result = vt.analyze(_pair(30.0), flow, _settings(24))
    assert np.isfinite(result.totals.CL)
    lat = result.details["lattice"]
    for left, right in ((lat.le_left, lat.le_right), (lat.te_left, lat.te_right)):
        np.testing.assert_array_equal(left[0], right[-1])


@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize("twist", [-5.0, 5.0])
def test_positive_span_on_both_edges(symmetric, twist):
    """Both signs of twist keep both edges on their own half of the wing."""
    wing = _wing(incidence=0.0, symmetric=symmetric)
    wing.sections[0].twist = np.radians(twist)
    eta = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, 161)))
    # A surface that is not symmetric uses the rule as a copy of a pair.
    nodes = surface_edge_geometry(wing, eta, paired=True)
    for edge in ("le", "te"):
        y = nodes[edge][:, 1]
        assert y[0] == 0.0
        assert np.all(np.diff(y) > 0.0)
        # The same stations have the same geometry on a coarser mesh.
        coarse = surface_edge_geometry(wing, eta[::2], paired=True)
        np.testing.assert_allclose(nodes[edge][::2], coarse[edge], rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("dihedral, incidence", [(0.0, 5.0), (15.0, 0.0)])
def test_unchanged_edges_in_bits(dihedral, incidence):
    """Use the original quarter-chord construction when one rotation is zero."""
    wing = _wing(dihedral, incidence)
    eta = np.linspace(0.0, 1.0, 81)**2
    nodes = surface_edge_geometry(wing, eta)
    x, y, z = surface_reference_line(wing, eta)
    chord = np.interp(eta, [0.0, 1.0], [2.0, 1.0])[:, None]
    qc = np.column_stack((x, y, z)) + 0.25 * chord * [1.0, 0.0, 0.0]
    direction = np.array([np.cos(wing.incidence), 0.0, -np.sin(wing.incidence)])
    np.testing.assert_array_equal(nodes["le"], qc - 0.25 * chord * direction)
    np.testing.assert_array_equal(nodes["te"], qc + 0.75 * chord * direction)


@pytest.mark.parametrize("dihedral, offset", [(90.0, 0.0), (-90.0, 0.0), (30.0, 1.0)])
def test_fin_and_offset_wing_keep_local_axis(dihedral, offset):
    """Vertical and outboard surfaces keep the local span axis at their root."""
    wing = _wing(dihedral, symmetric=False)
    wing.position = np.array([0.0, offset, 0.0])
    lat = build_lattice(vt.Aircraft(surfaces=[wing]), _settings(24))
    shift = 0.75 * 2.0 * np.sin(wing.incidence) * np.sin(wing.dihedral)
    assert lat.te_left[0, 1] == pytest.approx(offset + shift, abs=1e-14)


@pytest.mark.parametrize("le, te", [
    ([0.0, -0.6, 0.0], [0.0, -0.6, 0.0]),
    ([0.0, 0.0, 0.8], [0.0, 0.0, -0.8]),
])
def test_reject_inverted_strip(le, te):
    """Detect a negative projected span and opposite edge directions separately."""
    wing = _wing(0.0, 0.0)
    a = np.zeros((11, 3))
    b = np.zeros_like(a)
    a[1], b[1] = le, te
    wing.node_displacements = vt.NodeDisplacements(le=a, te=b)
    settings = vt.SolverSettings(n_panels=10, spacing="uniform")
    with pytest.raises(ValueError, match=r"Wing.*[Ii]nverted strip 0"):
        build_lattice(vt.Aircraft(surfaces=[wing]), settings)


@pytest.mark.parametrize("explicit_z", [False, True])
def test_root_axis_planform_gradient(explicit_z):
    """Check the derivative inside the root blend with an angle or with heights [m]."""
    wing = _wing(30.0, -5.0)
    if explicit_z:
        wing.dihedral = 0.0
        wing.sections[0].z_le = 0.0
        wing.sections[1].z_le = 3.0
    old = gpu._precision
    try:
        gpu.set_precision("float64")
        flow = vt.FlightCondition(V_inf=50.0, alpha=np.radians(5.0))
        check = vt.check_gradients(wing, flow, _settings(14), wrt=("planform",),
                                   outputs=("CL", "Cm"), n_directions=0)
        assert check["pass"], check["reasons"]
        for key in ("incidence", "semi_span", "sec[0].chord", "sec[0].twist",
                    "sec[1].z_le" if explicit_z else "dihedral"):
            assert check["details"][f"CL:planform.Wing.{key}"]["compared"]
    finally:
        gpu.set_precision(old)


def _fin_aircraft(dihedral, offset=0.0):
    wing = vt.LiftingSurface(name="Wing", semi_span=5.0, position=np.array([-3.0, 0.0, 0.0]),
                             sections=[vt.WingSection(0.0, 1.5), vt.WingSection(1.0, 1.0)])
    fin = vt.LiftingSurface(
        name="Fin", semi_span=2.0, dihedral=np.radians(dihedral), incidence=np.radians(5.0),
        is_symmetric=False, position=np.array([0.0, offset, 0.0]),
        sections=[vt.WingSection(0.0, 1.5), vt.WingSection(1.0, 0.8, twist=np.radians(-2.0))],
    )
    return vt.Aircraft(surfaces=[wing, fin], S_ref=7.5, b_ref=10.0, c_ref=1.25)


# Side force of the fin cases before the root blend (produced with the
# same cases on the CPU in float64).
_FIN_CY = {
    (85.0, 0.0): -0.04988388687453966,
    (89.0, 0.0): -0.048761834677021026,
    (89.9, 0.0): -0.04847478094593017,
    (90.0, 0.0): -0.04844213569071626,
    (89.0, 0.5): -0.04960849739923831,
}


@pytest.fixture
def cpu64():
    device, precision = gpu.get_device(), gpu._precision
    gpu.set_device("cpu")
    gpu.set_precision("float64")
    yield
    gpu.set_device(device)
    gpu.set_precision(precision)


@pytest.mark.parametrize("dihedral, offset", list(_FIN_CY))
def test_single_canted_fin(cpu64, dihedral, offset):
    """A single fin keeps its local axis. A steep tapered fin is not refused."""
    flow = vt.FlightCondition(V_inf=50.0, alpha=np.radians(2.0))
    settings = vt.SolverSettings(solver_type="vlm", n_panels=16, n_chord=4, spacing="cosine")
    result = vt.analyze(_fin_aircraft(dihedral, offset), flow, settings)
    assert result.totals.CY == pytest.approx(_FIN_CY[dihedral, offset], rel=1e-12, abs=1e-15)


def test_canted_fin_side_force_is_continuous(cpu64):
    """The side force changes smoothly up to the vertical fin."""
    values = [_FIN_CY[d, 0.0] for d in (85.0, 89.0, 89.9, 90.0)]
    flow = vt.FlightCondition(V_inf=50.0, alpha=np.radians(2.0))
    settings = vt.SolverSettings(solver_type="vlm", n_panels=16, n_chord=4, spacing="cosine")
    near = vt.analyze(_fin_aircraft(89.999), flow, settings).totals.CY
    assert abs(near - values[-1]) < 1e-5
    assert np.all(np.diff(values) > 0.0), values


def test_steep_pair_blends_along_the_span():
    """The blend length is along the span, so a steep pair reaches its local axis."""
    wing = _wing(80.0, 5.0, symmetric=False)
    eta = np.linspace(0.0, 1.0, 101)
    nodes = surface_edge_geometry(wing, eta, paired=True)
    local = surface_edge_geometry(wing, eta)
    # The blend length [m] along the span (twice the limit of the theory manual).
    length = 2.25 * 2.0 * abs(np.sin(wing.incidence) * wing.dihedral)
    outside = eta * wing.semi_span > length
    assert outside.any() and not outside.all()
    np.testing.assert_array_equal(nodes["te"][outside], local["te"][outside])
    assert nodes["te"][0, 1] == 0.0


def test_mirror_rule_needs_a_pair():
    """Only a mirror pair or a symmetric surface uses the root rule."""
    from ventorum.geometry.lattice import ROOT_PLANE_RTOL, root_axis_pairs

    right = _wing(15.0, symmetric=False)
    assert root_axis_pairs(vt.Aircraft(surfaces=[right])) == [False]
    assert root_axis_pairs(vt.Aircraft(surfaces=[right, right.mirrored(name="Wing_L")])) == [True, True]
    # A root within the tolerance of the plane still joins the two halves.
    offset = 0.1 * ROOT_PLANE_RTOL * right.semi_span
    right.position = np.array([0.0, offset, 0.0])
    lat = build_lattice(vt.Aircraft(surfaces=[right, right.mirrored(name="Wing_L")]), _settings(12))
    # The gap [m] is only the offset of the two copies, without a twist shift.
    assert lat.te_left[0, 1] - lat.te_right[-1, 1] == pytest.approx(2.0 * offset, abs=1e-14)


def test_no_blend_for_negative_cosine():
    """A surface with cos(dihedral) < 0 keeps its local axis and is not refused."""
    right = _wing(15.0, symmetric=False)
    left = _wing(165.0, symmetric=False)
    eta = np.linspace(0.0, 1.0, 11)
    np.testing.assert_array_equal(surface_edge_geometry(left, eta, paired=True)["te"],
                                  surface_edge_geometry(left, eta)["te"])
    flow = vt.FlightCondition(V_inf=50.0, alpha=np.radians(5.0))
    assert np.isfinite(vt.analyze(vt.Aircraft(surfaces=[right, left]), flow, _settings(12)).totals.CL)
