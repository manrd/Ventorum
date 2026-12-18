# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Parity tests of the device setup reuse of the GPU 3D panel path.

The GPU path keeps the device geometry of each panel set and point set
between the pair kernel calls of a solve. It must not change a bit of
the results. These tests check:

* a float32 GPU solve (free air and two ground configurations, half
  mesh, both parities) gives the same bits with the reuse turned on and
  turned off, and in a second solve of the same process;
* the same for the Morino and the pressure Kutta in ground effect;
* kept device geometry follows in-place edits, the geometry constants,
  the epsilon and the precision, obeys its bounds and goes with its array.

Published sources
-----------------
* Katz, J. and Plotkin, A., 2001, Low-Speed Aerodynamics, 2nd ed.,
  Cambridge University Press, chapter 12.
* Carson, E. and Higham, N. J., 2018, Accelerating the solution of linear
  systems by iterative refinement in three precisions, SIAM Journal on
  Scientific Computing, 40(2), A817-A847.
"""

from __future__ import annotations

import numpy as np
import pytest

from ventorum.core.datatypes import FlightCondition, LiftingSurface, WingSection
from ventorum.panel3d.mesh import mesh_lifting_surface
from ventorum.panel3d.solver import PanelSolver

#: Fields of PanelResult that the parity tests compare bit for bit.
_FIELDS = ("CL", "CD_pressure", "CY", "Cl", "Cm", "Cn", "CDi_trefftz", "cp", "mu", "sigma", "velocity",
           "mu_w", "kutta_residual", "Cn_trefftz", "CY_farfield")


def _need_warp():
    """Return torch; skip the test when the Warp panel kernels cannot run."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("A GPU of PyTorch is not available.")
    pytest.importorskip("warp")
    return torch


def _naca0012_coordinates(n: int = 31) -> np.ndarray:
    """Selig ordered unit-chord coordinates of a NACA 0012 section."""
    beta = np.linspace(0.0, np.pi, n)
    x = 0.5 * (1.0 - np.cos(beta))
    yt = 5.0 * 0.12 * (
        0.2969 * np.sqrt(np.maximum(x, 1e-12))
        - 0.1260 * x
        - 0.3516 * x**2
        + 0.2843 * x**3
        - 0.1036 * x**4
    )
    upper = np.column_stack([x, yt])[::-1]
    lower = np.column_stack([x, -yt])[1:]
    return np.vstack([upper, lower])


def _wing_mesh(half: bool = True, n_chord: int = 8, n_span: int = 6):
    """Rectangular NACA 0012 wing of semi-span 3 m and chord 1 m."""
    surf = LiftingSurface(
        name="Wing",
        semi_span=3.0,
        sections=[WingSection(y_frac=0.0, chord=1.0), WingSection(y_frac=1.0, chord=1.0)],
        is_symmetric=True,
    )
    return mesh_lifting_surface(surf, _naca0012_coordinates(), n_chord=n_chord, n_span=n_span, half=half)


def _conditions():
    """Free air with a roll rate (both parities) and two ground attitudes at h = 0.6 m."""
    return [
        FlightCondition(V_inf=30.0, alpha=np.radians(4.0), p=0.2),
        FlightCondition(V_inf=30.0, alpha=np.radians(2.0), h=0.6),
        FlightCondition(V_inf=30.0, alpha=np.radians(5.0), h=0.6),
    ]


def _solve(mesh, kutta: str, conditions):
    """Solve on the GPU in float32; return the results and the solve records per configuration."""
    solver = PanelSolver(mesh, backend="gpu", dtype="float32", kutta=kutta)
    results = solver.solve_conditions(conditions)
    records = {
        key: (cfg.unit_mu.copy(), dict(cfg.float64_residuals))
        for key, cfg in solver._configs.items()
    }
    return results, records


def _assert_same_bits(first, second) -> None:
    """Compare two solves bit for bit (results and solve records)."""
    results_a, records_a = first
    results_b, records_b = second
    assert len(results_a) == len(results_b)
    for res_a, res_b in zip(results_a, results_b):
        for name in _FIELDS:
            a = getattr(res_a, name)
            b = getattr(res_b, name)
            if a is None or b is None:
                assert a is b, name
                continue
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=name)
    assert records_a.keys() == records_b.keys()
    for key in records_a:
        np.testing.assert_array_equal(records_a[key][0], records_b[key][0])
        assert records_a[key][1] == records_b[key][1]
        assert records_a[key][1], "the float32 GPU solve records its float64 residuals"


@pytest.mark.gpu
@pytest.mark.parametrize("kutta", ["morino", "pressure"])
def test_gpu_solve_bits_do_not_depend_on_setup_reuse(monkeypatch, kutta: str) -> None:
    """Turn the device geometry reuse off and on: every result bit stays the same."""
    _need_warp()
    from ventorum import gpu
    from ventorum.panel3d import kernels_warp

    monkeypatch.setattr(gpu, "kernel_backend", lambda family: "warp")
    mesh = _wing_mesh()
    conditions = _conditions() if kutta == "morino" else _conditions()[1:]
    with monkeypatch.context() as patch:
        # The earlier path: no kept device geometry. The switch exists from
        # the version with the reuse on; on an older version it changes nothing.
        patch.setattr(kernels_warp, "GEOMETRY_CACHE_ENTRIES", 0, raising=False)
        cold = _solve(mesh, kutta, conditions)
    first = _solve(mesh, kutta, conditions)
    second = _solve(mesh, kutta, conditions)
    _assert_same_bits(cold, first)
    _assert_same_bits(cold, second)


def _kernel_inputs():
    """Return (points, panels, mirror) of a small half wing: float64 host arrays in m."""
    from ventorum.panel3d.images import mirror_panels_y

    solver = PanelSolver(_wing_mesh(n_chord=6, n_span=4), backend="numpy")
    points = np.array(solver.centroids, copy=True)
    panels = np.array(solver.body_verts, copy=True)
    return points, panels, mirror_panels_y(panels)


def _matrix(points, panels, mirror):
    """Return the float64 doublet pair matrix of the Warp kernel on the host."""
    from ventorum.panel3d.kernels_warp import doublet_pair_matrix_warp

    return doublet_pair_matrix_warp(points, panels, mirror, 1.0, dtype="float64", device="cuda").cpu().numpy()


@pytest.mark.gpu
def test_kept_geometry_follows_in_place_edits() -> None:
    """An array edited in place gets new device arrays: the result follows the edit."""
    torch = _need_warp()
    from ventorum.panel3d.kernels_warp import doublet_pair_matvec_warp, pair_system_warp

    points, panels, mirror = _kernel_inputs()
    before = _matrix(points, panels, mirror)
    np.testing.assert_array_equal(_matrix(points, panels, mirror), before)
    # Move one panel and one target in place (same array objects).
    panels[3] += np.array([0.01, 0.02, 0.03])
    after = _matrix(points, panels, mirror)
    fresh = _matrix(points.copy(), panels.copy(), mirror.copy())
    np.testing.assert_array_equal(after, fresh)
    assert not np.array_equal(after, before)
    points[5] += np.array([0.0, 0.0, 0.05])
    moved = _matrix(points, panels, mirror)
    np.testing.assert_array_equal(moved, _matrix(points.copy(), panels.copy(), mirror.copy()))
    assert not np.array_equal(moved, after)

    # The matrix-vector product and the source sums follow too.
    x = torch.linspace(-1.0, 1.0, len(panels), dtype=torch.float64, device="cuda")
    sigma = np.linspace(0.5, 1.5, len(panels))
    prod = doublet_pair_matvec_warp(points, panels, mirror, -1.0, x, device="cuda").cpu().numpy()
    _, rhs = pair_system_warp(points, panels, mirror, -1.0, sigma, device="cuda", dtype="float64")
    mirror[0] += np.array([0.0, -0.02, 0.01])
    prod_new = doublet_pair_matvec_warp(points, panels, mirror, -1.0, x, device="cuda").cpu().numpy()
    _, rhs_new = pair_system_warp(points, panels, mirror, -1.0, sigma, device="cuda", dtype="float64")
    prod_ref = doublet_pair_matvec_warp(points.copy(), panels.copy(), mirror.copy(), -1.0, x,
                                        device="cuda").cpu().numpy()
    _, rhs_ref = pair_system_warp(points.copy(), panels.copy(), mirror.copy(), -1.0, sigma, device="cuda",
                                  dtype="float64")
    np.testing.assert_array_equal(prod_new, prod_ref)
    np.testing.assert_array_equal(rhs_new.cpu().numpy(), rhs_ref.cpu().numpy())
    assert not np.array_equal(prod_new, prod)
    assert not np.array_equal(rhs_new.cpu().numpy(), rhs.cpu().numpy())


@pytest.mark.gpu
def test_kept_geometry_follows_the_geometry_constants(monkeypatch) -> None:
    """A changed constant of the host precompute gives new device arrays."""
    _need_warp()
    from ventorum.panel3d import kernels

    points, panels, mirror = _kernel_inputs()
    before = _matrix(points, panels, mirror)
    # Edges shorter than 0.6 panel diameters now count as degenerate.
    monkeypatch.setattr(kernels, "_DEGENERATE_EDGE", 0.6)
    changed = _matrix(points, panels, mirror)
    np.testing.assert_array_equal(changed, _matrix(points.copy(), panels.copy(), mirror.copy()))
    assert not np.array_equal(changed, before)
    monkeypatch.undo()
    np.testing.assert_array_equal(_matrix(points, panels, mirror), before)


@pytest.mark.gpu
def test_kept_geometry_key_holds_epsilon_and_precision() -> None:
    """Another epsilon or kernel precision of the same array gives other device arrays."""
    _need_warp()
    from ventorum.panel3d import kernels_warp

    _, panels, _ = _kernel_inputs()
    eps = float(np.finfo(np.float64).eps)
    first = kernels_warp._device_geometry(panels, eps, np.float64, "cuda:0")
    assert kernels_warp._device_geometry(panels, eps, np.float64, "cuda:0") is first
    wider = kernels_warp._device_geometry(panels, 4.0 * eps, np.float64, "cuda:0")
    assert wider is not first
    assert not np.array_equal(wider["tol"].numpy(), first["tol"].numpy())
    single = kernels_warp._device_geometry(panels, eps, np.float32, "cuda:0")
    assert single["cen"].dtype != first["cen"].dtype
    # The kept host copy is read-only.
    assert all(not entry.bits.flags.writeable for entry in kernels_warp._kept.values())


@pytest.mark.gpu
def test_kept_geometry_is_bounded_and_goes_with_its_array(monkeypatch) -> None:
    """The kept entries obey the count limit and go when their host arrays go."""
    _need_warp()
    import gc

    from ventorum.panel3d import kernels_warp

    monkeypatch.setattr(kernels_warp, "GEOMETRY_CACHE_ENTRIES", 3)
    points, panels, _ = _kernel_inputs()
    sets = [panels + 10.0 * k for k in range(5)]
    for pans in sets:
        _matrix(points, pans, None)
        assert len(kernels_warp._kept) <= 3
    ids = {id(points)} | {id(p) for p in sets}
    assert {key[0] for key in kernels_warp._kept} <= ids
    del sets, pans
    gc.collect()
    held = {key[0] for key in kernels_warp._kept}
    assert held <= {id(points)}
    assert kernels_warp._kept_bytes == sum(entry.nbytes for entry in kernels_warp._kept.values())
    # Zero entries turns the reuse off: a call keeps nothing new.
    monkeypatch.setattr(kernels_warp, "GEOMETRY_CACHE_ENTRIES", 0)
    extra = panels + 50.0
    _matrix(points, extra, None)
    assert id(extra) not in {key[0] for key in kernels_warp._kept}

