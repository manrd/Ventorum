"""Check the section shape and the surface velocity at a swept nose.

Ladson, Brooks, Hill and Sproles (1996), NASA TM-4741, give the NACA
thickness law. Maskew (1987), NASA CR-4023, describes surface velocities.
"""

import numpy as np
import pytest

from ventorum.airfoil import airfoil
from ventorum.airfoil.naca import naca4_thickness
from ventorum.core.datatypes import FlightCondition, LiftingSurface, WingSection
from ventorum.panel3d.mesh import _resample_section, mesh_lifting_surface
from ventorum.panel3d.post import compute_surface_velocity_and_cp, surface_gradient
from ventorum.panel3d.solver import PanelSolver


def _mesh(n, ns=22, nc=36):
    """Return the right half of a swept wing of span 5 m and chord 1 m."""
    wing = LiftingSurface(
        semi_span=2.5, sweep_le=np.radians(45.0), spacing="uniform",
        sections=[WingSection(y_frac=eta, chord=1.0) for eta in (0.0, 1.0)],
    )
    return mesh_lifting_surface(wing, airfoil("0012", n_points=n).coords, n_chord=nc, n_span=ns, half=True)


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


def _root(mesh):
    return np.flatnonzero((mesh.kind == "surface") & (mesh.strip == 0) & (mesh.chord_index == 0))


@pytest.mark.parametrize("n,ns,nc", [(25, 22, 36), (21, 12, 72), (73, 6, 36)])
def test_swept_nose_has_bounded_gradient(n, ns, nc):
    """Check the raw pressure and the gain for unit errors in the doublets."""
    mesh = _mesh(n, ns, nc)
    solver = PanelSolver(mesh, backend="numba")
    cp = solver.solve(FlightCondition(V_inf=30., alpha=np.radians(10.))).cp
    root = _root(mesh)
    assert len(root) == 2
    assert np.all(cp[root] > -1.0)
    for i in root:
        vertices = solver.body_verts[i]
        step = np.linalg.norm(np.diff(vertices[vertices[:, 1] == 0.], axis=0))
        op = solver._grad_op[3 * i:3 * i + 3].toarray()
        assert np.sum(np.linalg.norm(op, axis=0)) * step < 3.
        np.testing.assert_allclose(op.sum(axis=1) * step, 0., atol=1e-12)


def test_sparse_nose_agrees_with_direct_section():
    """Compare both surfaces near the root, midspan and tip at common x/c."""
    cond = FlightCondition(V_inf=30., alpha=np.radians(10.))
    values = []
    for n in (25, 73):
        mesh = _mesh(n)
        nose = (mesh.kind == "surface") & (mesh.chord_index < 3) & np.isin(mesh.strip, [0, 10, 21])
        values.append(PanelSolver(mesh, backend="numba").solve(cond).cp[nose])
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


_GPU_PARITY_OPEN = pytest.mark.xfail(
    strict=True,
    reason="Known open defect, present before the nose changes: independent float32 CUDA and float64 CPU "
           "solves of a swept wing differ above the float32 rule in Cp and the Trefftz CDi (the float32 "
           "system is rounded before the factorization, near the opposing last chord panels). A separate "
           "change fixes it.",
)


@pytest.mark.gpu
@pytest.mark.parametrize("precision,tol", [("float64", 1e-10), pytest.param("float32", 1e-5, marks=_GPU_PARITY_OPEN)])
@pytest.mark.parametrize("ns,nc", [(6, 16), (12, 8)])
def test_swept_nose_gpu(precision, tol, ns, nc):
    """Compare the CPU and CUDA solutions, including the first two root panels."""
    torch = pytest.importorskip("torch")
    from ventorum import gpu

    if not torch.cuda.is_available() or not gpu.has_kernels("panel3d"):
        pytest.skip("The CUDA panel kernels are not available.")
    mesh = _mesh(21, ns=ns, nc=nc)
    cond = FlightCondition(V_inf=30., alpha=np.radians(10.))
    cpu = PanelSolver(mesh, backend="numpy", far_ratio=np.inf).solve(cond)
    cuda = PanelSolver(mesh, backend="gpu", dtype=getattr(torch, precision), far_ratio=np.inf).solve(cond)
    for name in ("cp", "mu", "sigma", "CL", "CDi_trefftz", "Cm"):
        ref = np.asarray(getattr(cpu, name))
        assert np.max(np.abs(getattr(cuda, name) - ref)) <= max(1e-14, tol * np.max(np.abs(ref))), name
    np.testing.assert_allclose(cuda.cp[_root(mesh)], cpu.cp[_root(mesh)], rtol=0., atol=tol)
