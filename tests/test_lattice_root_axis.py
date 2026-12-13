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
    nodes = surface_edge_geometry(wing, eta)
    for edge in ("le", "te"):
        y = nodes[edge][:, 1]
        assert y[0] == 0.0
        assert np.all(np.diff(y) > 0.0)
        # The same stations have the same geometry on a coarser mesh.
        coarse = surface_edge_geometry(wing, eta[::2])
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
