"""Check the span stations and strip rotations of the chordwise vortex lattice."""

from dataclasses import replace

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero.hinge import _bound_forces, _hinge_line
from ventorum.geometry import lattice, undeformed_nodes

pytestmark = pytest.mark.filterwarnings("ignore:.*chordwise.*:RuntimeWarning")


def _case(*, symmetric=True, angle=0.16, tip=1.0):
    wing = vt.LiftingSurface(
        name="wing", semi_span=4.0,
        sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, tip)],
        controls=[vt.ControlSurface("flap", 0.1, 0.4, 0.7, angle, symmetric=symmetric)],
    )
    return vt.Aircraft(surfaces=[wing]), vt.SolverSettings(n_panels=24, n_chord=4)


@pytest.mark.parametrize("spacing", ["half-cosine", "cosine", "root-cosine", "power", "uniform"])
def test_station_shift(spacing):
    """Preserve the count, accepted edges and mirror pairs on each spacing family."""
    ac, st = _case()
    st.spacing = spacing
    wing = ac.surfaces[0]
    initial, _ = lattice._surface_eta(wing, st.n_panels, spacing)
    nodes = undeformed_nodes(ac, st)["wing"]
    e = nodes["eta"]
    assert len(e) == st.n_panels + 1
    ids = [np.argmin(abs(initial - b)) for b in (0.0, 0.1, 0.4, 1.0)]
    np.testing.assert_array_equal(e[ids], [0.0, 0.1, 0.4, 1.0])
    assert np.count_nonzero(abs(e - initial) > 1e-10) > 4
    lat = lattice.build_lattice(ac, st, n_chord=4)
    mids = lat.eta[st.n_panels:]
    assert np.all((e[:-1] < mids) & (mids < e[1:]))
    np.testing.assert_array_equal(lat.eta[:st.n_panels], -mids[::-1])
    np.testing.assert_array_equal(lat.le_left[st.n_panels:], nodes["le"][:-1])
    np.testing.assert_array_equal(undeformed_nodes(ac, replace(st, n_chord=1))["wing"]["eta"], initial)
    np.testing.assert_array_equal(undeformed_nodes(ac, st, solver="linear")["wing"]["eta"], initial)


def test_collapsed_control_strip_is_refused(monkeypatch):
    """Refuse a smooth map that places a control point on an edge."""
    ac, st = _case()
    smooth = lattice._smooth_stations

    def collapsed(edges, fixed, spacing):
        e, mids = smooth(edges, fixed, spacing)
        mids[0] = e[0]
        return e, mids

    monkeypatch.setattr(lattice, "_smooth_stations", collapsed)
    with pytest.raises(lattice.InputError, match="collapse a strip"):
        undeformed_nodes(ac, st)


def test_strip_mean_turns_only_the_control_point_and_normal():
    """Integrate a triangular ramp on the clean side of a flap at eta = 0.4."""
    ac, st = _case(angle=0.0)
    st.spacing = "uniform"
    st.n_panels = 10
    clean = lattice.build_lattice(ac, st, n_chord=4)
    delta = 0.2
    ac.set_deflection("flap", delta)
    lat = lattice.build_lattice(ac, st, n_chord=4)
    field = lat.geom_cache["flap_field"]
    s = 14
    p = 4 * s + 3
    mean = 0.5 * 0.5 * 0.025 / 0.1
    np.testing.assert_allclose(field["angle"][s], [delta / 2, 0], atol=1e-14, rtol=0)
    assert field["strip_coef"]["flap"][s] == pytest.approx(mean, abs=1e-14)
    a = delta * mean
    assert field["strip_angle"][s] == pytest.approx(a, abs=1e-14)
    arm = clean.cp[p, 0] - 0.7
    np.testing.assert_allclose(lat.cp[p], [0.7 + arm * np.cos(a), clean.cp[p, 1], -arm * np.sin(a)],
                               atol=1e-14, rtol=0)
    np.testing.assert_allclose(lat.normal_bc[p], [np.sin(a), 0, np.cos(a)], atol=1e-14, rtol=0)
    np.testing.assert_array_equal(lat.cp[p - 1], clean.cp[p - 1])
    np.testing.assert_array_equal(lat.te_left[1:], lat.te_right[:-1])
    assert lat.te_left[s, 2] == pytest.approx(-0.3 * np.sin(delta / 2), abs=1e-14)


def test_tapered_join_integral_and_side_sign():
    """Integrate chord times the linear join exactly on both halves of a tapered wing."""
    ac, st = _case(symmetric=False, tip=0.5)
    lat = lattice.build_lattice(ac, st, n_chord=4)
    field = lat.geom_cache["flap_field"]
    right = lat.strip_is_right
    # Relative to the step, each ramp adds the chord slope times
    # half-width squared / 6 at the end and subtracts it at the start.
    h0, h1 = 0.025 * np.array([0.95, 0.8])
    expected = 4 * (0.3 * (0.95 + 0.8) / 2 - 0.5 * (h1**2 - h0**2) / 6)
    weights = field["strip_coef"]["flap"]
    np.testing.assert_allclose(weights[right] @ lat.area[right], expected, atol=1e-13, rtol=0)
    np.testing.assert_allclose(weights[right], -weights[~right][::-1], atol=1e-13, rtol=0)
    np.testing.assert_allclose(field["strip_angle"], 0.16 * weights, atol=1e-14, rtol=0)


def test_blocked_snap_uses_physical_overlap():
    """Use the covered width for the bound force, flap area [m^2] and Ch."""
    ac, st = _case()
    wing = ac.surfaces[0]
    section = wing.sections[0]
    wing.sections.insert(1, replace(section, y_frac=0.399, airfoil=replace(section.airfoil, name="break")))
    res = vt.VortexLatticeSolver().solve(ac, vt.FlightCondition(V_inf=30.0, alpha=0.04), st)
    lat = res.details["lattice"]
    assert lat.control_info[0]["eta_end_eff"] == 0.399
    assert np.min(abs(lat.le_left[:, 1] - 1.6)) > 1e-3
    for item in vt.hinge_moments(res):
        sign = 1 if item.side == "right" else -1
        ends = sign * np.array([lat.le_left[:, 1], lat.le_right[:, 1]])
        width = np.minimum(ends.max(axis=0), 1.6) - np.maximum(ends.min(axis=0), 0.4)
        strips = np.flatnonzero(width > 1e-12)
        points, forces = _bound_forces(res, strips * 4 + 3)
        moment = 0.0
        for s, p, force in zip(strips, points, forces):
            mid, axis = _hinge_line(lat, s, 0.7)
            moment += width[s] / lat.width[s] * (np.cross(p - mid, force) @ axis)
        assert item.n_strips == strips.size
        assert item.S_f == pytest.approx(0.36, abs=1e-14)
        assert item.c_f == pytest.approx(0.3, abs=1e-14)
        assert item.H == pytest.approx(moment, rel=1e-12)
        q = 0.5 * res.condition.rho * 30**2
        assert item.Ch == pytest.approx(moment / (q * 0.36 * 0.3), rel=1e-12)


def test_blocked_snap_with_another_hinge():
    """Report effective limits when the cut panel lacks the first hinge node."""
    ac, st = _case()
    wing = ac.surfaces[0]
    section = wing.sections[0]
    wing.sections.insert(1, replace(section, y_frac=0.399, airfoil=replace(section.airfoil, name="break")))
    wing.controls.append(vt.ControlSurface("outer", 0.4, 1.0, 0.75, 0.0))
    res = vt.VortexLatticeSolver().solve(ac, vt.FlightCondition(V_inf=30.0, alpha=0.04), st)
    notes = res.details["lattice"].mesh_warnings
    assert any("no node at its hinge" in note and "0.399" in note for note in notes)
    assert vt.hinge_moments(res)[0].S_f == pytest.approx((0.399 - 0.1) * 4 * 0.3, abs=1e-14)


@pytest.mark.parametrize("angle", [0.0, -0.12])
def test_area_mean_control_gradient(angle):
    """Check both side signs and a common command for two built angles [rad]."""
    ac, st = _case(symmetric=False, angle=angle, tip=0.6)
    ac.surfaces[0].sweep_le = 0.2
    ac.surfaces[0].controls.append(vt.ControlSurface("flap", 0.4, 0.9, 0.7, -angle / 2))
    st.n_panels = 12
    old, precision = gpu.get_device(), gpu._precision
    try:
        gpu.set_device("cpu")
        gpu.set_precision("float64")
        result = vt.check_gradients(ac, vt.FlightCondition(V_inf=30.0, alpha=0.04, h=0.2), st,
                                    outputs=("CL", "Cl", "Cm", "CDi"), wrt=("controls",))
        assert result["pass"] and result["compared"] == 4, result
    finally:
        gpu.set_device(old)
        gpu.set_precision(precision)
