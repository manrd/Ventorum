"""Check the section tangent and its incidence correction in the wing solve."""

from dataclasses import replace

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero import vortex
from ventorum.aero.section_slope import check_ground, correction_rows, lattice_rows
from ventorum.aero.system import ground_plane_from_condition
from ventorum.agent.response import settings_payload
from ventorum.agent.schemas import SETTINGS_PROPS, parse_settings
from ventorum.airfoil import naca4_thickness
from ventorum.core.errors import ValidityError
from ventorum.geometry import lattice_cache
from ventorum.geometry.lattice import _MeanLine
from ventorum.solvers.core import assemble_vlm
from ventorum.solvers.horseshoe import VortexLatticeSolver
from ventorum.solvers.vlm_settings import VLMSettings

TAU = 2 * np.pi
FLOW = vt.FlightCondition(V_inf=30.0, alpha=np.deg2rad(2.0))
SOLVER = VortexLatticeSolver()


def _wing(ratio, *, arc=False, flap=None, sweep=0.0, taper=1.0):
    """Build a wing of span 8 m and root chord 1 m. Angles are in rad."""
    shape = None
    if arc:
        x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 201)))
        t = naca4_thickness(x, 0.02, closed_te=True)
        z = 0.16 * x * (1 - x)
        shape = np.column_stack((np.r_[x[::-1], x[1:]], np.r_[(z + t)[::-1], (z - t)[1:]]))
    controls = [] if flap is None else [
        vt.ControlSurface(name="flap", eta_start=0, eta_end=1, hinge_x_c=0.75, deflection=flap)]
    af = vt.LinearAirfoil(a0=TAU * ratio, alpha_L0=-0.08 if arc else 0.0, Cd0=0.0, Cm0=0.0)
    sections = [vt.WingSection(y_frac=i, chord=c, airfoil=af, shape=shape) for i, c in enumerate((1.0, taper))]
    wing = vt.LiftingSurface(name="wing", semi_span=4.0, sections=sections, sweep_le=sweep, controls=controls)
    return vt.Aircraft(surfaces=[wing], ref_point=np.array([0.25, 0.0, 0.0]))


def _settings(n=8, span=6, **kw):
    return VLMSettings(fixed_control_points=True, n_chord=n, n_panels=span, **kw)


def test_option_and_mesh_cache():
    assert SETTINGS_PROPS["fixed_control_points"]["default"] is False
    with pytest.raises(ValueError, match="boolean"):
        VLMSettings(fixed_control_points="no")
    settings = parse_settings({"fixed_control_points": True, "n_panels": 6, "n_chord": 8})
    assert settings.clone().fixed_control_points
    assert settings_payload(settings)["fixed_control_points"] is True
    assert "fixed_control_points" not in settings_payload(vt.SolverSettings())
    wing = _wing(1.6, arc=True)
    shifted = SOLVER.build(wing, vt.SolverSettings(n_panels=6, n_chord=8), FLOW)
    fixed = SOLVER.build(wing, settings, FLOW)
    assert shifted.cp[-1, 0] > 1
    assert fixed.cp[-1, 0] == 0.96875
    assert np.allclose(fixed.a0, TAU * 1.6)
    other = SOLVER.build(_wing(0.8, arc=True), settings, FLOW)
    np.testing.assert_array_equal(other.cp, fixed.cp)
    np.testing.assert_array_equal(other.normal_bc, fixed.normal_bc)
    assert not np.allclose(lattice_rows(fixed), lattice_rows(other))
    single = SOLVER.build(wing, replace(settings, n_chord=1), FLOW)
    assert not single.fixed_control_points
    assert single.cp[0, 0] == pytest.approx(1.05)


@pytest.mark.parametrize("ratio", [0.8, 1.0, 1.2])
@pytest.mark.parametrize("graded", [False, True])
def test_discrete_thin_section(ratio, graded):
    """Check Glauert's parabolic arc and hinged flap on a flat unit chord."""
    x = np.linspace(0, 1, 65)
    if graded:
        x = x**1.4
    h = np.diff(x)
    q, p = x[:-1] + h / 4, x[:-1] + 3 * h / 4
    z = np.zeros_like(p)
    a = np.column_stack((q, z, z))
    cp = np.column_stack((p, z, z))
    nz = np.array([[0.0, 0.0, 1.0]])
    rows = correction_rows(a, a + [0, 1, 0], cp, np.tile(nz, (p.size, 1)), np.array([0.5]),
                           np.ones(1), np.array([[1.0, 0.0, 0.0]]), nz, np.array([TAU * ratio]), np)
    rhs = np.column_stack((np.ones_like(p), 0.16 * (2 * p - 1), x[:-1] >= 0.75))
    matrix = 1 / (TAU * (p[:, None] - q))
    g = np.linalg.solve(matrix - rows.T, rhs)
    slope, cl0, cl_delta = 2 * g.sum(axis=0)
    ma, m0, md = 2 * (0.25 - q) @ g
    assert slope == pytest.approx(TAU * ratio, rel=1e-12)
    assert abs(ma) < 1e-14
    ref = np.linalg.solve(matrix, rhs)
    np.testing.assert_allclose(g.sum(axis=0), ratio * ref.sum(axis=0), rtol=1e-12)
    np.testing.assert_allclose([ma, m0, md], 2 * (0.25 - q) @ ref, rtol=1e-12, atol=1e-14)
    if not graded:
        assert -cl0 / slope == pytest.approx(-0.08, abs=1e-14)
        assert m0 == pytest.approx(-np.pi * 0.04 * (1 - h[0]**2), abs=1e-14)
        theta = np.arccos(-0.5)
        assert abs(cl_delta / slope - (1 - (theta - np.sin(theta)) / np.pi)) < 0.005
        assert abs(md + np.sin(theta) * (1 - np.cos(theta)) / 2) < 0.0001


@pytest.fixture
def linear_arc(monkeypatch):
    """Reproduce the secant normals of the original 201-station arc."""
    from scipy.interpolate import make_interp_spline

    init = _MeanLine.__init__

    def piecewise(self, spec):
        init(self, spec)
        self._spline = make_interp_spline(self.x, self.z, k=1)

    lattice_cache.clear()
    monkeypatch.setattr(_MeanLine, "__init__", piecewise)
    yield
    lattice_cache.clear()


@pytest.mark.parametrize("ratio", [0.8, 1.2])
def test_turned_arc_section(ratio, linear_arc):
    """Use the actual deflected section. The tangent differs from 2 pi."""
    lat = SOLVER.build(_wing(ratio, arc=True, flap=np.deg2rad(5)), _settings(), FLOW)
    ids = slice(0, lat.n_chord)
    q = lat.a[ids] + lat.cp_frac[0] * (lat.b[ids] - lat.a[ids])
    d = lat.cp[ids, None] - q
    v = np.cross([0, 1, 0], d) / (TAU * (d * d).sum(axis=2, keepdims=True))
    nb = lat.normal_bc[ids][:, [0, 2]]
    a = np.einsum("ijk,ik->ij", v, lat.normal_bc[ids])
    ref = np.linalg.solve(a, -nb)
    fixed = np.linalg.solve(a + lattice_rows(lat)[0, :, None], -nb)
    assert abs(2 * ref[:, 1].sum() - TAU) > 0.03
    assert 2 * fixed[:, 1].sum() == pytest.approx(TAU * ratio, rel=1e-12)
    for g in (ref, fixed):
        alpha_zero = -g[:, 0].sum() / g[:, 1].sum()
        assert np.rad2deg(np.arctan(alpha_zero)) == pytest.approx(-7.4491, abs=0.0001)
        np.testing.assert_allclose(g[:, 0] + alpha_zero * g[:, 1],
                                   ref[:, 0] + alpha_zero * ref[:, 1], atol=1e-14)


@pytest.mark.parametrize("ratio,cl,cm,cdi", [(0.8, 0.45181, -0.11606, 0.00864), (1.2, 0.61562, -0.11479, 0.01562)])
def test_arc_wing(ratio, cl, cm, cdi, linear_arc):
    t = SOLVER.solve(_wing(ratio, arc=True), FLOW, _settings(span=16)).totals
    np.testing.assert_allclose([t.CL, t.Cm, t.CDi], [cl, cm, cdi], atol=5e-6, rtol=0)


def test_invalid_calibration():
    lat = SOLVER.build(_wing(1), _settings(), FLOW)
    for slope in (0.0, np.nan, -1.0):
        with pytest.raises(ValidityError, match="slope"):
            lattice_rows(replace(lat, a0=np.full_like(lat.a0, slope)))
    with pytest.raises(ValidityError, match="section"):
        lattice_rows(replace(lat, normal_bc=np.zeros_like(lat.normal_bc)))
    with pytest.raises(ValidityError, match="positive lift slope"):
        lattice_rows(replace(lat, a=-lat.a, b=-lat.b, cp=-lat.cp))
    with pytest.raises(ValidityError, match="section"):
        lattice_rows(replace(lat, cp=lat.a + lat.cp_frac[lat.panel_strip, None] * (lat.b - lat.a)))


def test_ground_feedback_modes():
    """A zero residual can hide an unforced pole or an even number of crossings."""
    for scale in (1.0, 1.2):
        with pytest.raises(ValidityError, match="singular"):
            check_ground(-np.eye(4), np.full((2, 2), scale / 2))
    with pytest.raises(ValidityError, match="singular"):
        check_ground(np.zeros((2, 2)), np.ones((1, 2)))


@pytest.mark.parametrize("symmetric", [True, False])
def test_ground_pole(symmetric):
    flow = replace(FLOW, alpha=0.0, h=0.05)
    st = _settings(n=16, span=16, use_symmetry=symmetric)
    assert SOLVER.solve(_wing(1.2), flow, st).totals.CL == 0
    with pytest.raises(ValidityError, match="singular"):
        SOLVER.solve(_wing(1.34), flow, st)


def _compare(actual, ref, tol):
    for name in ("CL", "Cm", "CDi", "CDi_nearfield"):
        assert getattr(actual.totals, name) == pytest.approx(getattr(ref.totals, name), rel=tol, abs=1e-14)
    g = ref.details["gamma"]
    np.testing.assert_allclose(actual.details["gamma"], g, rtol=0, atol=tol * np.max(abs(g)))


@pytest.mark.parametrize("backend", ["numpy", "numba", "cython", "torch"])
@pytest.mark.parametrize("height", [None, 0.35])
def test_backend_and_fold_parity(monkeypatch, backend, height):
    if backend == "cython" and not vortex._HAVE_CYTHON:
        pytest.skip("Cython extension unavailable")
    if backend == "numba" and not vortex._nb.HAVE_NUMBA:
        pytest.skip("Numba unavailable")
    if backend == "torch" and not vortex._HAVE_TORCH:
        pytest.skip("PyTorch unavailable")
    ac = _wing(1.2, arc=True, flap=0.04, sweep=0.4, taper=0.65)
    st = _settings(n=4, spacing="cosine", wake_alignment="body" if height is None else "freestream")
    flow = replace(FLOW, h=height)
    angles = np.deg2rad([1.0, 3.0])
    monkeypatch.setattr(vortex, "_kernel_backend", "numpy")
    ref = [SOLVER.solve(ac, replace(flow, alpha=a), replace(st, use_symmetry=False)) for a in angles]
    vortex.set_kernel_backend(backend)
    batch = SOLVER.solve_sweep(ac, flow, st, angles)
    for a, got, r in zip(angles, batch, ref):
        _compare(got, r, 1e-12)
        _compare(SOLVER.solve(ac, replace(flow, alpha=a), st), r, 1e-12)


def test_matrix_has_only_local_strip_terms():
    st = _settings(n=4, report_condition=True)
    ac = _wing(0.8)
    lat = SOLVER.build(ac, st, FLOW)
    for flow in (FLOW, replace(FLOW, h=0.35)):
        ground = ground_plane_from_condition(lat, flow, ac.ref_point)
        raw = assemble_vlm(replace(lat, fixed_control_points=False), flow, ground)[0]
        h, rhs, um = assemble_vlm(lat, flow, ground)
        s = lat.panel_strip[um.unknown_panels]
        k = 1 / (TAU * 0.8) - 1 / TAU
        np.testing.assert_allclose(h - raw, -2 * k * (s[:, None] == s), atol=1e-14, rtol=0)
        r = SOLVER.solve(ac, flow, st)
        np.testing.assert_allclose(h @ r.details["gamma"][um.unknown_panels], rhs, rtol=1e-12)
        assert r.details["condition_number"] > 1


def test_unity_tangent_and_taper():
    """The two calculations use the same strip reference on nonuniform spans."""
    ac = _wing(1.0, sweep=0.6, taper=0.5)
    st = _settings(n=4, spacing="cosine", chord_spacing="cosine")
    lat = SOLVER.build(ac, st, FLOW)
    chord_l = lat.te_left[:, 0] - lat.le_left[:, 0]
    chord_r = lat.te_right[:, 0] - lat.le_right[:, 0]
    physical = chord_l + lat.cp_frac * (chord_r - chord_l)
    # For the section at the control station, a flat plate has
    # circulation pi times its local chord per unit incidence and speed.
    ref = TAU * physical / lat.chord
    expected = -2 * (1 / TAU - 1 / ref) / lat.chord
    np.testing.assert_allclose(lattice_rows(lat), np.repeat(expected[:, None], lat.n_chord, axis=1),
                               rtol=1e-12, atol=1e-14)


@pytest.mark.gpu
def test_gpu_ground_modes():
    if not gpu.available():
        pytest.skip("GPU unavailable")
    from ventorum.gpu import engine

    matrix = engine._f64(-np.eye(4))
    rows = engine._f64(np.full((2, 2), 0.6))
    engine.check_section_ground(matrix, rows, rings=True)
    with pytest.raises(ValidityError, match="singular"):
        engine.check_section_ground(matrix, rows)
    with pytest.raises(ValidityError, match="singular"):
        engine.check_section_ground(matrix * 0, rows)


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["warp", "torch"])
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_gpu_fixed_solve(backend, precision):
    if not gpu.available() or (backend == "warp" and not gpu.warp_available()):
        pytest.skip("Requested GPU backend unavailable")
    old = gpu.get_device(), gpu._precision, gpu.get_kernel_backend()
    try:
        gpu.set_kernel_backend(backend)
        gpu.set_precision(precision)
        st = _settings(n=4)
        ac = _wing(1.2, arc=True, flap=0.05)
        angles = np.deg2rad([2, 3])
        for h in (None, 0.35):
            flow = replace(FLOW, h=h)
            gpu.set_device("cpu")
            ref = SOLVER.solve_sweep(ac, flow, st, angles)
            gpu.set_device("gpu")
            batch = SOLVER.solve_sweep(ac, flow, st, angles)
            for result, expected in zip(batch, ref):
                assert result.details["device"] == "gpu"
                _compare(result, expected, 1e-12 if precision == "float64" else 1e-5)
            single = SOLVER.solve(ac, flow, st)
            assert single.details["device"] == "gpu"
            _compare(single, ref[0], 1e-12 if precision == "float64" else 1e-5)
        # Sideslip needs the full map. The image and rate terms still
        # belong to the physical operator and onset, respectively.
        flow = replace(FLOW, beta=0.03, h=0.45, q=0.1)
        gpu.set_device("cpu")
        full = SOLVER.solve(ac, flow, st)
        gpu.set_device("gpu")
        actual = SOLVER.solve(ac, flow, st)
        assert actual.details["device"] == "gpu"
        _compare(actual, full, 1e-12 if precision == "float64" else 1e-5)
        with pytest.raises(ValidityError, match="singular"):
            SOLVER.solve(_wing(1.6), replace(FLOW, h=0.05, alpha=0.0), _settings(n=16))
    finally:
        gpu.set_device(old[0])
        gpu.set_precision(old[1])
        gpu.set_kernel_backend(old[2])
