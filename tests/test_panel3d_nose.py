"""Check the section shape and the surface velocity at a swept nose.

Ladson, Brooks, Hill and Sproles (1996), NASA TM-4741, give the NACA
thickness law. Maskew (1987), NASA CR-4023, describes surface velocities.
"""

import numpy as np
import pytest

from ventorum.airfoil import airfoil
from ventorum.airfoil.naca import naca4_thickness
from ventorum.core.datatypes import FlightCondition, LiftingSurface, WingSection
from ventorum.panel3d.mesh import _resample_section, _split_selig, mesh_lifting_surface, section_nose_radius
from ventorum.panel3d.post import (
    FOLD_ANGLE_DEG,
    _gradient_operator_arrays,
    SWEPT_NOSE_RAMP_END,
    SWEPT_NOSE_RAMP_START,
    _swept_nose_weight,
    build_surface_gradient_operator,
    compute_surface_velocity_and_cp,
    surface_gradient,
)
from ventorum.panel3d.solver import PanelSolver, _fold_wake


def _mesh(n, ns=22, nc=36, *, sweep=45., spacing="uniform", half=True, incidence=0.):
    """Return the right half of a swept wing of span 5 m and chord 1 m."""
    wing = LiftingSurface(
        semi_span=2.5, sweep_le=np.radians(sweep), spacing=spacing, incidence=np.radians(incidence),
        sections=[WingSection(y_frac=eta, chord=1.0) for eta in (0.0, 1.0)],
    )
    return mesh_lifting_surface(wing, airfoil("0012", n_points=n).coords, n_chord=nc, n_span=ns, half=half)


@pytest.mark.parametrize("n,spacing", [(21, "cosine"), (25, "cosine"), (41, "cosine"),
                                       (101, "uniform"), (161, "uniform"), (161, "cosine")])
def test_round_nose_between_samples(n, spacing):
    """Resolve the square-root term inside the first input interval."""
    coords = airfoil("0012", n_points=n, spacing=spacing).coords
    x = np.geomspace(1e-7, 0.02, 60)
    yu, yl = _resample_section(coords, x)
    np.testing.assert_allclose(yu, naca4_thickness(x, 0.12), rtol=0.04)
    np.testing.assert_allclose(yl, -yu, atol=1e-14)
    upper = coords[n // 2::-1]
    up, lo = _resample_section(coords, upper[:, 0])
    np.testing.assert_allclose(up, upper[:, 1], rtol=0, atol=1e-14)
    np.testing.assert_allclose(lo, -upper[:, 1], rtol=0, atol=1e-14)
    x = np.linspace(0.0, 1.0, 1001)
    left = np.clip(np.searchsorted(upper[:, 0], x) - 1, 0, len(upper) - 2)
    bounds = upper[left[:, None] + [0, 1], 1]
    y, _ = _resample_section(coords, x)
    assert np.all(y >= bounds.min(axis=1) - 1e-14)
    assert np.all(y <= bounds.max(axis=1) + 1e-14)


def test_wedge_and_hinge_keep_their_corners():
    """Do not round a sharp nose, a hinge or a sharp trailing edge."""
    upper = np.array([[0., 0.], [.05, .002], [.1, .004], [.5, .02], [.75, .03], [.9, .012], [1., 0.]])
    coords = np.vstack([upper[::-1], upper[1:] * [1., -1.]])
    x = np.linspace(0., 1., 201)
    up, lo = _resample_section(coords, x)
    expected = np.interp(x, upper[:, 0], upper[:, 1])
    np.testing.assert_allclose(up, expected, rtol=0, atol=1e-14)
    np.testing.assert_allclose(lo, -expected, rtol=0, atol=1e-14)


@pytest.mark.parametrize(
    "knots,heights",
    [
        pytest.param([0., .05, .5, 1.], [0., .03, .05, 0.], id="first"),
        pytest.param([0., .5, .95, 1.], [0., .05, .02, 0.], id="last"),
        pytest.param([0., .45, .5, 1.], [0., .04, .05, 0.], id="adjacent"),
        pytest.param([0., .3, .35, .7, 1.], [0., .04, .041, .04, 0.], id="adjacent-unequal"),
        pytest.param([0., .05, .1, 1.], [0., .03, .04, 0.], id="adjacent-first"),
        pytest.param([0., .9, .95, 1.], [0., .04, .03, 0.], id="adjacent-last"),
    ],
)
def test_section_keeps_sharp_turns(knots, heights):
    """Keep straight faces up to end corners and between adjacent corners."""
    x = np.linspace(0., 1., 21)
    y = np.interp(x, knots, heights)
    coords = np.vstack([np.column_stack((x[::-1], y[::-1])), np.column_stack((x[1:], -y[1:]))])
    target = np.linspace(0., 1., 1001)
    up, lo = _resample_section(coords, target)
    expected = np.interp(target, knots, heights)
    np.testing.assert_allclose(up, expected, rtol=0., atol=1e-14)
    np.testing.assert_allclose(lo, -expected, rtol=0., atol=1e-14)


def test_diamond_keeps_its_straight_faces():
    """A section with only one interior point on each side has no resolved radius."""
    coords = np.array([[1., 0.], [.4, .02], [0., 0.], [.4, -.02], [1., 0.]])
    up, lo = _resample_section(coords, np.array([.2, .4, .7]))
    np.testing.assert_allclose(up, [.01, .02, .01], rtol=0, atol=1e-14)
    np.testing.assert_allclose(lo, -up, rtol=0, atol=1e-14)


def test_blunt_nose_and_repeated_abscissae_keep_the_polygon():
    """A vertical face does not define a single-valued smooth side."""
    coords = np.array([[1., 0.], [.5, .05], [0., .01], [0., -.01], [.5, -.05], [1., 0.]])
    x = np.array([0., .25, .5, 1.])
    up, lo = _resample_section(coords, x)
    np.testing.assert_allclose(up, [.01, .03, .05, 0.], atol=1e-14)
    np.testing.assert_allclose(lo, -up, atol=1e-14)


def _slope_jumps(coords, k):
    """Return the relative slope jump [-] of side k at each interior input point."""
    side = _split_selig(coords)[k]
    jumps = []
    for j in range(1, len(side) - 1):
        h = 1e-7 * min(side[j, 0] - side[j - 1, 0], side[j + 1, 0] - side[j, 0])
        y = _resample_section(coords, side[j, 0] + h * np.array([-2., -1., 1., 2.]))[k]
        left, right = (y[1] - y[0]) / h, (y[3] - y[2]) / h
        jumps.append(abs(left - right) / max(abs(left), abs(right), 1e-3))
    return np.array(jumps)


def test_smooth_inflection_is_not_a_corner():
    """A small turn near an inflection of a smooth side gives no cut."""
    coords = airfoil("4412", n_points=41, spacing="uniform").coords
    for k in (0, 1):
        assert np.all(_slope_jumps(coords, k) < 1e-3)


def test_folded_side_keeps_the_fit_on_the_other_side():
    """A reversal of x on one side keeps the polygon on that side only."""
    coords = airfoil("0012").with_flap(0.75, 10.0, hinge_treatment="none").coords
    up, lo = _split_selig(coords)
    assert np.all(np.diff(up[:, 0]) > 0.) and np.any(np.diff(lo[:, 0]) <= 0.)
    x = np.geomspace(1e-6, 0.01, 50)
    yu, yl = _resample_section(coords, x)
    np.testing.assert_allclose(yu, naca4_thickness(x, 0.12), rtol=1e-3)
    np.testing.assert_array_equal(yl, np.interp(x, lo[:, 0], lo[:, 1]))


@pytest.mark.parametrize("name,points", [("0006", 25), ("0012", 41), ("0024", 161)])
def test_nose_radius_of_symmetric_sections(name, points):
    """Compare with the NACA 4-digit radius 1.1019 t**2 (Abbott and von Doenhoff, 1959)."""
    t = int(name) / 100.
    radius = section_nose_radius(airfoil(name, n_points=points).coords)
    assert radius == pytest.approx(1.1019 * t * t, rel=0.05)


def _root(mesh):
    return np.flatnonzero((mesh.kind == "surface") & (mesh.strip == 0) & (mesh.chord_index == 0))


def _node_operator(solver):
    """Build the original node reconstruction on the same full mesh."""
    full, geom = solver._full_mesh, solver._full_geom
    return _gradient_operator_arrays(
        full.nodes, solver._standardized_full_panels, geom.centroid, geom.normal, geom.area,
        full.wake_edges, full.kind, FOLD_ANGLE_DEG, shepard=False,
    )


@pytest.mark.parametrize("ns,nc,kutta", [(6, 36, "morino"), (11, 36, "morino"), (6, 72, "morino"), (6, 36, "pressure")])
def test_wide_swept_root_pressure(ns, nc, kutta):
    """Remove the first-panel spike. Keep the wake and all other pressures."""
    mesh = _mesh(73, ns, nc)
    cond = FlightCondition(V_inf=30., alpha=np.radians(10.))
    solver = PanelSolver(mesh, backend="numba", kutta=kutta)
    ref = PanelSolver(mesh, backend="numba", kutta=kutta)
    ref._grad_op = _node_operator(ref)
    result, old = solver.solve(cond), ref.solve(cond)
    assert result.kutta_converged
    assert np.all(old.cp[_root(mesh)] < -1.)
    assert np.all(result.cp[_root(mesh)] > -1.)
    same = (mesh.strip != 0) | (mesh.chord_index >= 3)
    np.testing.assert_array_equal(result.cp[same], old.cp[same])
    np.testing.assert_array_equal(result.mu, old.mu)
    np.testing.assert_array_equal(result.CDi_trefftz, old.CDi_trefftz)


@pytest.mark.parametrize("sweep,spacing,ns,nc", [
    (0., "uniform", 6, 36), (45., "cosine", 22, 36), (30., "cosine", 16, 40), (45., "uniform", 6, 8),
])
def test_ungated_operator_bits(sweep, spacing, ns, nc):
    """Keep every entry for zero sweep, narrow cosine root strips (R below the ramp) and unresolved noses."""
    solver = PanelSolver(_mesh(73, ns, nc, sweep=sweep, spacing=spacing), backend="numba")
    old = _node_operator(solver)
    for key in ("indptr", "indices", "data"):
        np.testing.assert_array_equal(getattr(solver._grad_op, key), getattr(old, key))


def test_swept_nose_cut_and_panel_order():
    """Follow shared edges after a permutation. Do not cross a wake cut."""
    solver = PanelSolver(_mesh(73, 6, 36), backend="numba")
    mesh, geom = solver._full_mesh, solver._full_geom
    rng = np.random.default_rng(41)
    order = rng.permutation(len(mesh.panels))
    inverse = np.argsort(order)
    wake = mesh.wake_edges.copy()
    wake[:, :2] = inverse[wake[:, :2]]
    op = build_surface_gradient_operator(
        mesh.nodes, np.roll(solver._standardized_full_panels[order], 1, axis=1),
        geom.centroid[order], geom.normal[order], geom.area[order], wake, mesh.kind[order],
    )
    mu = rng.standard_normal(len(order))
    ref = surface_gradient(solver._grad_op, mu)
    got = surface_gradient(op, mu[order])[inverse]
    np.testing.assert_allclose(got[:6], ref[:6], rtol=1e-12, atol=1e-12)
    # The second chord neighbour contributes to the quadratic fit.
    # Cut its shared edge. The first panel must keep the node operator.
    assert solver._grad_op[:3, 4].nnz > 0
    cut = np.vstack([mesh.wake_edges, [2, 4, *mesh.panels[2, 1:3]]])
    args = (mesh.nodes, solver._standardized_full_panels, geom.centroid, geom.normal, geom.area, cut, mesh.kind)
    old = _gradient_operator_arrays(*args, FOLD_ANGLE_DEG, shepard=False)
    new = build_surface_gradient_operator(*args)
    np.testing.assert_array_equal(new[:3].toarray(), old[:3].toarray())


def test_rotated_section_keeps_the_same_nose_rows():
    """The foremost node of a rotated section can lie on the lower side."""
    mesh = _mesh(73, 6, 72, incidence=10.)
    assert mesh.nodes[2, 0] < mesh.nodes[0, 0]
    solver = PanelSolver(mesh, backend="numba")
    full = solver._full_mesh
    diff = (solver._grad_op != _node_operator(solver)).getnnz(axis=1)
    changed = diff.reshape(-1, 3).any(axis=1)
    root = (full.kind == "surface") & np.isin(full.strip, [5, 6])
    np.testing.assert_array_equal(changed, root & (full.chord_index < 3))


def test_swept_nose_unequal_span_steps():
    """Keep the odd span derivative at a wide root on a cosine mesh."""
    solver = PanelSolver(_mesh(73, 6, 36, spacing="cosine"), backend="numba")
    geom = solver._full_geom
    y = geom.centroid[:, 1]
    grad = surface_gradient(solver._grad_op, y + y**2)
    normal = geom.normal
    exact = (1. + 2. * y[:, None]) * (np.array([0., 1., 0.]) - normal[:, 1, None] * normal)
    full = solver._full_mesh
    nose = np.isin(full.strip, [5, 6]) & (full.chord_index < 3)
    assert np.count_nonzero(nose) == 12
    np.testing.assert_allclose(grad[nose], exact[nose], rtol=0., atol=1e-12)


def test_swept_nose_continuity_at_warning_limit():
    """The warning limit must not switch gradient rows abruptly."""
    assert _swept_nose_weight(0.2, 0.) == 0.
    ns, nc = 11, 36
    section = airfoil("0012", n_points=73).coords
    radius = section_nose_radius(section)
    gradients = []
    for ratio in (5. - 1e-7, 5. + 1e-7):
        sweep = np.degrees(np.arctan(2. * ratio * radius * ns / 2.5))
        solver = PanelSolver(_mesh(73, ns, nc, sweep=sweep), backend="numba")
        gradients.append(solver._grad_op[:18].toarray())
    scale = np.max(np.abs(gradients))
    assert np.max(np.abs(gradients[0] - gradients[1])) < 1e-6 * scale


def test_swept_nose_weight_limits():
    """The weight is 0 at and below the ramp start and 1 at and above the ramp end."""
    radius = 0.015
    start, end = SWEPT_NOSE_RAMP_START, SWEPT_NOSE_RAMP_END
    # The theory manual gives the calibration of these limits. Change both together.
    assert (start, end) == (0.7, 0.9)
    for ratio in (0., 0.5 * start, start):
        assert _swept_nose_weight(ratio * radius, radius) == 0.
    for ratio in (end, 2. * end, 50.):
        assert _swept_nose_weight(ratio * radius, radius) == 1.
    ratios = np.linspace(start, end, 21)
    weights = [_swept_nose_weight(r * radius, radius) for r in ratios]
    np.testing.assert_allclose(weights, np.linspace(0., 1., 21), rtol=0., atol=1e-12)
    assert _swept_nose_weight(0.2, 0.) == 0.


_RAMP = (SWEPT_NOSE_RAMP_START, SWEPT_NOSE_RAMP_END)


@pytest.mark.parametrize("ratio", [_RAMP[0] - 0.1, _RAMP[0], 0.5 * sum(_RAMP), _RAMP[1], _RAMP[1] + 0.1])
def test_swept_nose_ramp(ratio):
    """Recover the blend from a field that the directional fit differentiates exactly."""
    ns, nc = 11, 36
    radius = section_nose_radius(airfoil("0012", n_points=73).coords)
    sweep = np.degrees(np.arctan(2. * ratio * radius * ns / 2.5))
    solver = PanelSolver(_mesh(73, ns, nc, sweep=sweep), backend="numba")
    mesh, geom = solver._full_mesh, solver._full_geom
    # The finite trailing edge of the input section closes on the mesh.
    strip = solver.body_verts[:2 * nc]
    contour = np.vstack([strip[::2, 1][::-1], strip[0, 0], strip[1::2, 3]])
    offset = 0.5 * abs(strip[0, 3, 0] - strip[0, 0, 0])
    actual = offset / section_nose_radius(contour[:, ::2])
    assert actual == pytest.approx(ratio, rel=1e-9)
    weight = np.clip((actual - _RAMP[0]) / (_RAMP[1] - _RAMP[0]), 0., 1.)
    gate = np.isin(mesh.strip, [ns - 1, ns]) & (mesh.chord_index < 3)
    y = geom.centroid[:, 1]
    exact = np.array([0., 1., 0.]) - geom.normal[:, 1, None] * geom.normal
    old = surface_gradient(_node_operator(solver), y)
    new = surface_gradient(solver._grad_op, y)
    assert np.max(np.abs(old[gate] - exact[gate])) > 1e-6
    np.testing.assert_allclose(new[gate], (1. - weight) * old[gate] + weight * exact[gate], rtol=0., atol=1e-12)
    np.testing.assert_array_equal(new[~gate], old[~gate])


#: Reference Cp of the first three root rows (upper, lower for rows 0, 1, 2)
#: of the 45 deg uniform 22 x 36 wing at 10 deg incidence, read at each
#: panel centre from cubic splines of the doublets of a 60 x 112 cosine
#: mesh. The 56 x 96 mesh changes these values by at most 0.004. The
#: calibration script of the root ramp produces them.
_ROOT_REFERENCE_22_36 = (-0.4118292330333284, 0.26970106320480147, -0.7613311974420311,
                         0.5284588259195634, -0.9207025751922986, 0.6089168236014461)


def test_root_nose_against_centroid_reference():
    """At R = 3.7 the directional rows meet the fine-mesh reference. The node rows do not."""
    mesh = _mesh(73, 22, 36)
    cond = FlightCondition(V_inf=30., alpha=np.radians(10.))
    solver = PanelSolver(mesh, backend="numba")
    ref = PanelSolver(mesh, backend="numba")
    ref._grad_op = _node_operator(ref)
    rows = np.flatnonzero((mesh.kind == "surface") & (mesh.strip == 0) & (mesh.chord_index < 3))
    np.testing.assert_array_equal(mesh.side[rows], [1, -1, 1, -1, 1, -1])
    error = np.abs(solver.solve(cond).cp[rows] - _ROOT_REFERENCE_22_36)
    assert np.max(error) < 0.2
    assert np.max(np.abs(ref.solve(cond).cp[rows] - _ROOT_REFERENCE_22_36)) > 0.5


@pytest.mark.parametrize("sweep,half,nc", [(45., True, 36), (-45., False, 36), (45., True, 72)])
def test_swept_nose_manufactured_fields(sweep, half, nc):
    """Check an angle, a quadratic and an odd span field on both halves."""
    ns = 6
    solver = PanelSolver(_mesh(73, ns, nc, sweep=sweep, half=half), backend="numba")
    mesh, geom = solver._full_mesh, solver._full_geom
    old = _node_operator(solver)
    x, y, z = geom.centroid.T
    slope = np.tan(np.radians(sweep))
    local = x - slope * np.abs(y)
    root = (mesh.kind == "surface") & np.isin(mesh.strip, [ns - 1, ns])
    gate = root & (mesh.chord_index < 3)
    assert np.count_nonzero(gate) == 12
    # Signed section arc [m] increases from the lower to the upper side.
    panel = mesh.nodes[mesh.panels]
    upper = np.flatnonzero(root & (mesh.side == 1) & (y > 0.))
    upper = upper[np.argsort(mesh.chord_index[upper])]
    length = np.linalg.norm(panel[upper, 1] - panel[upper, 0], axis=1)
    arc = np.cumsum(length) - 0.5 * length
    s = mesh.side * arc[mesh.chord_index]
    radius = section_nose_radius(airfoil("0012", n_points=73).coords)
    angle = np.arctan2(z, radius - local)
    poly = 0.6 * s + 2. * s**2 + 0.3 * y - y**2 + 0.7 * s * y

    # A section displacement has components (d local, dz). Project the
    # analytic 3D derivative on the panel, also at the sweep kink.
    tangent = (panel[upper, 1] - panel[upper, 0]) / length[:, None]
    tx = mesh.side * tangent[mesh.chord_index, 0]
    tz = tangent[mesh.chord_index, 2]
    rr = (radius - local)**2 + z**2
    ds = 0.6 + 4. * s + 0.7 * y
    for field, dx, dy, dz in (
        (angle, z / rr, 0., (radius - local) / rr),
        (poly, ds * tx, 0.3 - 2. * y + 0.7 * s, ds * tz),
        (y, np.zeros_like(y), np.ones_like(y), np.zeros_like(y)),
    ):
        exact = np.column_stack([dx, dy - slope * np.sign(y) * dx, dz])
        exact -= geom.normal * (exact * geom.normal).sum(axis=1)[:, None]
        new = surface_gradient(solver._grad_op, field)
        before = surface_gradient(old, field)
        np.testing.assert_array_equal(new[~gate], before[~gate])
        error = np.linalg.norm(new - exact, axis=1)
        assert np.all(error[gate] < np.linalg.norm(before - exact, axis=1)[gate])
        if field is poly or field is y:
            np.testing.assert_allclose(new[gate], exact[gate], rtol=0., atol=1e-12)


def _wide_root_solvers(kutta, precision, ns, sweep):
    """Use the same swept mesh and flight condition for both solvers."""
    torch = pytest.importorskip("torch")
    from ventorum import gpu

    if not torch.cuda.is_available() or not gpu.has_kernels("panel3d"):
        pytest.skip("The CUDA panel kernels are not available.")
    mesh = _mesh(73, ns, 36, sweep=sweep)
    cpu = PanelSolver(mesh, backend="numba", kutta=kutta)
    cuda = PanelSolver(mesh, backend="gpu", dtype=getattr(torch, precision), kutta=kutta)
    return cpu, cuda, FlightCondition(V_inf=30., alpha=np.radians(10.))


@pytest.mark.gpu
@pytest.mark.parametrize("ns,sweep", [(6, 45.), (11, 33.)])
@pytest.mark.parametrize("kutta", ["morino", "pressure"])
@pytest.mark.parametrize("precision,tol", [("float64", 1e-12), ("float32", 1e-5)])
def test_wide_root_gpu_post(kutta, precision, tol, ns, sweep):
    """Check the returned pressures and velocities against the returned doublets.

    The Morino case rebuilds them from the GPU unit solutions. The pressure
    Kutta case rebuilds them from the returned doublets with the body gradient
    on all panels outside the trailing-edge pairs, and checks the pressure jump
    on the pairs.
    """
    cpu, cuda, cond = _wide_root_solvers(kutta, precision, ns, sweep)
    mesh = cpu.mesh
    for key in ("indptr", "indices", "data"):
        np.testing.assert_array_equal(getattr(cpu._grad_op, key), getattr(cuda._grad_op, key))
    result = cuda.solve(cond)
    assert result.kutta_converged
    assert np.all(result.cp[_root(mesh)] > -1.)
    keep = np.ones(len(result.cp), dtype=bool)
    if kutta == "morino":
        # Morino differentiates the unit solutions before it combines them.
        # The returned float32 doublets already include the final rounding.
        cfg, = cuda._configs.values()
        mu = cpu._full_unit_mu(cfg.unit_mu) @ cpu._condition_coeffs(cond)
        np.testing.assert_allclose(result.mu, mu[:len(mesh.panels)], rtol=tol, atol=tol)
    else:
        # The edge potential of the pressure Kutta condition changes only
        # the gradient on the trailing-edge pairs. This correction is host
        # code that both backends share. Rebuild all other panels from the
        # returned doublets with the body gradient only.
        mu = np.tile(result.mu, 2)
        up, lo = mesh.wake_edges[:, :2].T
        keep[mesh.wake_edges[:, :2].ravel()] = False
        assert np.max(np.abs(result.cp[up] - result.cp[lo])) < 1e-6
    geom = cpu._full_geom
    grad = surface_gradient(cpu._grad_op, mu)
    onset = cpu._condition_velocity(cond, geom.centroid)
    velocity, cp = compute_surface_velocity_and_cp(onset, geom.normal, grad, cond.V_inf)
    for ref, actual in ((cp, result.cp), (velocity, result.velocity)):
        ref, actual = ref[:len(actual)][keep], actual[keep]
        assert np.max(np.abs(actual - ref)) <= tol * np.max(np.abs(ref))


@pytest.mark.gpu
@pytest.mark.parametrize("ns,sweep", [(6, 45.), (11, 33.)])
@pytest.mark.parametrize("precision,tol", [
    ("float32", 1e-5),
    pytest.param("float64", None, id="float64-conditioned"),
    pytest.param("float64", 1e-12, marks=pytest.mark.xfail(
        strict=True, raises=AssertionError,
        reason="The unit system and the surface gradient amplify round-off in the doublet influences.",
    )),
])
def test_wide_root_pressure_solve(precision, tol, ns, sweep):
    """Compare the pressures and velocities of independent CPU and GPU pressure Kutta solves."""
    cpu, cuda, cond = _wide_root_solvers("pressure", precision, ns, sweep)
    reference = cpu.solve(cond)
    result = cuda.solve(cond)
    assert reference.kutta_converged
    assert result.kutta_converged
    if tol is None:
        # Measure the symmetric unit system with the wake in its edge columns.
        # Each dense solve has a round-off scale of n * eps / 2. Use twice
        # this scale times cond_2(A) as a regression bound for the two solves.
        # See test_panel3d_float64_parity.py for the separate perturbation
        # bound on the doublets. It does not bound the surface gradients.
        # Check it at the GPU gate.
        cfg, = cpu._configs.values()
        cpu._config_strips(cfg)
        body, _ = cpu._body_system("sym")
        matrix = _fold_wake(body.copy(), cpu._strip_system(cfg, "sym"), cfg.wake)
        tol = len(matrix) * np.finfo(float).eps * np.linalg.cond(matrix)
        assert np.isfinite(tol)
    for ref, actual in ((reference.cp, result.cp), (reference.velocity, result.velocity)):
        assert np.max(np.abs(actual - ref)) <= tol * max(1., np.max(np.abs(ref)))


@pytest.mark.parametrize("n,ns,nc", [(25, 22, 36), (21, 12, 72), (73, 6, 36)])
def test_swept_nose_constant_doublet_gradient(n, ns, nc):
    """A constant doublet field gives zero gradient even on wide root strips."""
    mesh = _mesh(n, ns, nc)
    solver = PanelSolver(mesh, backend="numba")
    root = _root(mesh)
    assert len(root) == 2
    for i in root:
        vertices = solver.body_verts[i]
        step = np.linalg.norm(np.diff(vertices[vertices[:, 1] == 0.], axis=0))
        op = solver._grad_op[3 * i:3 * i + 3].toarray()
        np.testing.assert_allclose(op.sum(axis=1) * step, 0., atol=1e-12)


@pytest.mark.parametrize("points", [21, 25, 161])
def test_sparse_nose_agrees_with_direct_section(points):
    """Compare both surfaces near the root, midspan and tip at common x/c."""
    cond = FlightCondition(V_inf=30., alpha=np.radians(10.))
    values = []
    for n in (points, 73):
        mesh = _mesh(n)
        nose = (mesh.kind == "surface") & (mesh.chord_index < 3) & np.isin(mesh.strip, [0, 10, 21])
        cp = PanelSolver(mesh, backend="numba").solve(cond).cp
        root = _root(mesh)
        assert len(root) == 2
        assert np.all(cp[root] > -1.0)
        values.append(cp[nose])
    assert len(values[0]) == 18
    np.testing.assert_allclose(*values, rtol=0., atol=0.1)


@pytest.mark.gpu
@pytest.mark.parametrize("precision,tol", [("float64", 1e-12), ("float32", 1e-5)])
def test_public_wing_gpu_reconstruction(precision, tol):
    """Check the complete pressure field for common unit solutions on the public wing."""
    torch = pytest.importorskip("torch")
    from ventorum import gpu

    if not torch.cuda.is_available() or not gpu.has_kernels("panel3d"):
        pytest.skip("The CUDA panel kernels are not available.")
    cpu = PanelSolver(_mesh(25), backend="numpy")
    cuda = PanelSolver(_mesh(25), backend="gpu", dtype=getattr(torch, precision))
    cond = FlightCondition(V_inf=30., alpha=np.radians(10.))
    result = cuda.solve(cond)
    cfg, = cuda._configs.values()
    np.testing.assert_array_equal(cuda.body_verts, cpu.body_verts)
    # Keep the linear solve error separate from the reconstruction error.
    mu = cpu._full_unit_mu(cfg.unit_mu) @ cpu._condition_coeffs(cond)
    grad = surface_gradient(cpu._grad_op, mu)
    onset = cpu._condition_velocity(cond, cpu._full_geom.centroid)
    velocity, cp = compute_surface_velocity_and_cp(onset, cpu._full_geom.normal, grad, cond.V_inf)
    for ref, actual in ((cp, result.cp), (velocity, result.velocity)):
        ref = ref[:len(actual)]
        assert np.max(np.abs(actual - ref)) <= tol * np.max(np.abs(ref))
    root = _root(cpu.mesh)
    np.testing.assert_allclose(result.cp[root], cp[root], rtol=0., atol=tol)


@pytest.mark.gpu
@pytest.mark.parametrize("h", [None, 1.0], ids=["free", "ground"])
@pytest.mark.parametrize(
    "ns,nc,precision,tol",
    [
        (6, 16, "float64", 1e-10),
        (12, 8, "float64", 1e-10),
        (6, 16, "float32", 1e-5),
        (12, 8, "float32", 1e-5),
    ],
)
def test_swept_nose_gpu(precision, tol, ns, nc, h):
    """Compare the CPU and CUDA solutions, including the first two root panels."""
    torch = pytest.importorskip("torch")
    from ventorum import gpu

    if not torch.cuda.is_available() or not gpu.has_kernels("panel3d"):
        pytest.skip("The CUDA panel kernels are not available.")
    mesh = _mesh(21, ns=ns, nc=nc)
    cond = FlightCondition(V_inf=30., alpha=np.radians(10.), h=h)
    cpu = PanelSolver(mesh, backend="numpy", far_ratio=np.inf).solve(cond)
    cuda = PanelSolver(mesh, backend="gpu", dtype=getattr(torch, precision), far_ratio=np.inf).solve(cond)
    for name in ("cp", "mu", "sigma", "CL", "CDi_trefftz", "Cm", "CD_pressure"):
        ref = np.asarray(getattr(cpu, name))
        assert np.max(np.abs(getattr(cuda, name) - ref)) <= max(1e-14, tol * np.max(np.abs(ref))), name
    np.testing.assert_allclose(cuda.cp[_root(mesh)], cpu.cp[_root(mesh)], rtol=0., atol=tol)


@pytest.mark.gpu
def test_swept_nose_float32_gradient_uses_refined_doublets():
    """Differentiate the refined float64 doublets, not their float32 rounding.

    On this mesh the Cp error is about 2e-7 with the float64 sum and about
    1.1e-6 with the rounded doublets (GTX 1660 SUPER).
    """
    torch = pytest.importorskip("torch")
    from ventorum import gpu

    if not torch.cuda.is_available() or not gpu.has_kernels("panel3d"):
        pytest.skip("The CUDA panel kernels are not available.")
    mesh = _mesh(21, ns=6, nc=16)
    cond = FlightCondition(V_inf=30., alpha=np.radians(10.), h=1.0)
    cpu = PanelSolver(mesh, backend="numpy", far_ratio=np.inf).solve(cond)
    cuda = PanelSolver(mesh, backend="gpu", dtype=torch.float32, far_ratio=np.inf).solve(cond)
    assert np.max(np.abs(cuda.cp - cpu.cp)) <= 5e-7 * np.max(np.abs(cpu.cp))
