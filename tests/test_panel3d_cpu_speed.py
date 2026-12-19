# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Parity checks of the faster CPU paths of the 3D panel solver.

Each test compares a faster path with the earlier computation. A path
that keeps the order of the floating-point operations must give the same
bits. A path that changes the order (several unit onsets in one
triangular solve) must agree to round-off; each tolerance states the
measured difference.
"""

from __future__ import annotations

import types
from dataclasses import fields, replace

import numpy as np
import pytest
import scipy.linalg

from ventorum import FlightCondition, LiftingSurface, WingSection
from ventorum.airfoil import airfoil
from ventorum.panel3d import solver as solver_module
from ventorum.panel3d.mesh import mesh_lifting_surface
from ventorum.panel3d.solver import PanelSolver


def _wing(dihedral_deg: float = 0.0, sweep_deg: float = 0.0) -> LiftingSurface:
    """Return a tapered, twisted wing with lengths in m and angles in rad."""
    return LiftingSurface(
        name="Wing", semi_span=3.0, is_symmetric=True,
        sections=[WingSection(y_frac=0.0, chord=1.0, shape="2412"),
                  WingSection(y_frac=1.0, chord=0.7, shape="2412", twist=np.radians(-2.0))],
        dihedral=np.radians(dihedral_deg), sweep_le=np.radians(sweep_deg),
    )


def _mesh(half: bool = True, n_chord: int = 6, n_span: int = 6, **kwargs):
    """Return a small panel mesh of :func:`_wing`."""
    return mesh_lifting_surface(_wing(**kwargs), airfoil("2412").coords,
                                n_chord=n_chord, n_span=n_span, half=half)


def _conditions(alphas_deg, **kwargs) -> list[FlightCondition]:
    """Return conditions at 30 m/s for angles of attack in deg."""
    return [FlightCondition(V_inf=30.0, alpha=float(np.radians(a)), **kwargs) for a in alphas_deg]


def _bits(actual, expected, name=""):
    """Assert equal values and equal float64 bit patterns."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape, name
    assert np.array_equal(actual, expected, equal_nan=True), name
    if actual.dtype == np.float64:
        valid = ~np.isnan(expected)
        assert np.array_equal(actual[valid].view(np.uint64), expected[valid].view(np.uint64)), name


def _results_close(new, old, rtol):
    """Assert that two result lists agree field by field to *rtol* of each field scale."""
    for a, b in zip(new, old, strict=True):
        floor = max(abs(getattr(b, k)) for k in ("CL", "CD_pressure", "CY", "Cl", "Cm", "Cn"))
        for f in fields(b):
            x, y = getattr(a, f.name), getattr(b, f.name)
            if isinstance(y, np.ndarray) and y.dtype.kind == "f":
                scale = max(float(np.max(np.abs(y))) if y.size else 0.0, 1e-300)
                assert np.max(np.abs(x - y), initial=0.0) <= rtol * scale, f.name
            elif isinstance(y, float):
                assert abs(x - y) <= rtol * max(abs(y), floor), f.name
            elif f.name != "condition":
                assert x == y, f.name


def _results_bits(new, old):
    """Assert that two result lists have the same bits in every field."""
    for a, b in zip(new, old, strict=True):
        for f in fields(b):
            x, y = getattr(a, f.name), getattr(b, f.name)
            if isinstance(y, (np.ndarray, float)):
                _bits(x, y, f.name)
            else:
                assert x == y, f.name


# ----------------------------------------------------------------------
# Unit onsets of a half-mesh parity system in one triangular solve
# ----------------------------------------------------------------------


def _column_unit_solutions(self, cfg, lu_info, rhs, cols, parity, image=None, image_m=None):
    """Solve the unit onsets one column at a time (the earlier CPU path)."""
    if parity == "full":
        cfg.unit_mu = self._lu_solve(lu_info, -np.ascontiguousarray(rhs))
        return
    for idx, k in enumerate(cols):
        cfg.unit_mu[:, k] = self._lu_solve(lu_info, -rhs[:, idx])


#: Largest relative difference [-] of the unit solutions and of each result
#: field between one multi-column solve and one solve per column. Both use
#: the same LU factors; only the order of the operations of the triangular
#: solves changes. On 2800 result arrays (free air, ground, pressure Kutta,
#: full and half meshes, both CPU LU backends) the largest measured
#: difference was 4.6e-14 of the field scale (2.6e-14 for cp, 8.2e-15 for
#: the unit solutions). The tolerance is a factor 20 above it.
_UNIT_SOLVE_RTOL = 1e-12


@pytest.mark.parametrize("backend", ["numpy", "numba"])
@pytest.mark.parametrize("cpu_lu", ["scipy", "torch"])
def test_unit_solutions_match_column_solves(backend, cpu_lu):
    """One solve of all unit columns agrees to round-off with one solve per column."""
    if cpu_lu == "torch":
        pytest.importorskip("torch")
    if backend == "numba":
        pytest.importorskip("numba")
    mesh = _mesh()
    conditions = (_conditions([0.0, 4.0]) + [replace(c, beta=0.03, p=0.02) for c in _conditions([2.0])]
                  + _conditions([1.0, 3.0], h=0.6))
    for ground_solver in ("auto", "direct"):
        new = PanelSolver(mesh, backend=backend, cpu_lu=cpu_lu, ground_solver=ground_solver)
        old = PanelSolver(mesh, backend=backend, cpu_lu=cpu_lu, ground_solver=ground_solver)
        old._unit_solutions = types.MethodType(_column_unit_solutions, old)
        res_new = new.solve_conditions(conditions)
        res_old = old.solve_conditions(conditions)
        _results_close(res_new, res_old, _UNIT_SOLVE_RTOL)
        assert new.factorization_count == old.factorization_count
        for key, cfg in new._configs.items():
            ref = old._configs[key].unit_mu
            scale = np.max(np.abs(ref), axis=0)
            assert np.all(np.abs(cfg.unit_mu - ref) <= _UNIT_SOLVE_RTOL * scale)


# ----------------------------------------------------------------------
# Surface gradients of a batch of conditions
# ----------------------------------------------------------------------


@pytest.mark.parametrize("n_conditions", [1, 2, 9, 33])
def test_gradient_superposition_keeps_einsum_bits(n_conditions):
    """One einsum call per condition gives the bits of one call for all conditions."""
    from ventorum.panel3d.solver import _gradient_superposition

    solver = PanelSolver(_mesh(), backend="numpy", cpu_lu="scipy")
    conditions = [replace(c, beta=0.02 * (i % 3), p=0.01 * (i % 2), r=-0.01 * (i % 4 == 1))
                  for i, c in enumerate(_conditions(np.linspace(-4.0, 12.0, n_conditions)))]
    solver.solve_conditions(conditions)
    cfg = solver._configs[("free",)]
    coeffs = np.array([solver._condition_coeffs(c) for c in conditions])
    expected = np.einsum("ck,nkd->cnd", coeffs, cfg.unit_grad, order="C")
    _bits(_gradient_superposition(coeffs, cfg.unit_grad), expected)
    for i in range(n_conditions):
        _bits(_gradient_superposition(coeffs[i:i + 1], cfg.unit_grad), expected[i:i + 1])
    rng = np.random.default_rng(7)
    grad = rng.standard_normal((50, 6, 3))
    weights = rng.standard_normal((n_conditions, 6))
    _bits(_gradient_superposition(weights, grad), np.einsum("ck,nkd->cnd", weights, grad, order="C"))


# ----------------------------------------------------------------------
# Pressure Kutta sweeps: kept wake response gradients and Trefftz factors
# ----------------------------------------------------------------------


def _old_trefftz_pair(self, cfg, mu_full, condition, coeffs, wake_gamma=None):
    """Return the Trefftz terms with the functions of each condition (the earlier path)."""
    from ventorum.panel3d.post import _trefftz_drag_and_yaw, _trefftz_side_force
    from ventorum.panel3d.solver import _ASYM_COLS

    cdi, cn = _trefftz_drag_and_yaw(
        cfg.full_wake, mu_full, float(condition.V_inf), float(condition.rho), self.S_ref,
        wake_dir=cfg.wake_dir, ground=cfg.ground, wake_gamma=wake_gamma,
        yaw=(condition, self.b_ref, self.ref_point),
    )
    cy = _trefftz_side_force(
        cfg.full_wake, mu_full, condition, self.S_ref, wake_dir=cfg.wake_dir, wake_gamma=wake_gamma,
    )
    if (self.mesh.half and not np.any(np.asarray(coeffs)[list(_ASYM_COLS)] != 0.0)
            and float(self.ref_point[1]) == 0.0):
        cn = 0.0
        cy = 0.0
    return cdi, cn, cy


@pytest.mark.parametrize("half", [True, False])
def test_trefftz_pair_keeps_bits(half):
    """The free-air Trefftz terms from kept factors have the bits of the functions of each condition."""
    kwargs = {} if half else {"dihedral_deg": 5.0, "sweep_deg": 12.0}
    solver = PanelSolver(_mesh(half=half, **kwargs), backend="numpy", cpu_lu="scipy",
                         ref_point=np.array([0.25, 0.0, 0.02]))
    conditions = (_conditions([-3.0, 2.0, 7.0]) + [replace(c, beta=0.04, p=0.03, r=-0.02, q=0.01)
                                                   for c in _conditions([1.0, 5.0])]
                  + [replace(c, V_inf=0.0) for c in _conditions([2.0])])
    solver.solve_conditions(conditions[:-1])
    cfg = solver._configs[("free",)]
    rng = np.random.default_rng(3)
    for condition in conditions:
        coeffs = solver._condition_coeffs(condition)
        mu_full = solver._reconstruct_full_mu(cfg.unit_mu, coeffs)
        strips = len(cfg.full_wake.wake_up)
        for gamma in (None, rng.standard_normal(strips)):
            new = solver._trefftz_pair(cfg, mu_full, condition, coeffs, wake_gamma=gamma)
            old = _old_trefftz_pair(solver, cfg, mu_full, condition, coeffs, wake_gamma=gamma)
            for a, b in zip(new, old, strict=True):
                assert type(a) is type(b) or isinstance(a, float)
                _bits(np.float64(a), np.float64(b))


@pytest.mark.parametrize("half", [True, False])
def test_pressure_sweep_keeps_bits(half, monkeypatch):
    """A pressure Kutta sweep with kept gradients and factors keeps every result bit."""
    kwargs = {} if half else {"dihedral_deg": 5.0}
    mesh = _mesh(half=half, **kwargs)
    conditions = (_conditions([0.0, 2.0, 4.0, 6.0]) + [replace(c, beta=0.03) for c in _conditions([3.0, 5.0])]
                  + [replace(c, q=0.05) for c in _conditions([1.0])])
    new = PanelSolver(mesh, backend="numpy", cpu_lu="scipy", kutta="pressure")
    res_new = new.solve_conditions(conditions)
    assert all(not cfg.pressure_grad for cfg in new._configs.values())

    old = PanelSolver(mesh, backend="numpy", cpu_lu="scipy", kutta="pressure")
    old._trefftz_pair = types.MethodType(_old_trefftz_pair, old)
    original = solver_module.solve_pressure_kutta
    calls = []

    def without_kept_gradients(*args, g_z=None, **kwargs):
        calls.append(g_z is not None)
        return original(*args, **kwargs)

    monkeypatch.setattr(solver_module, "solve_pressure_kutta", without_kept_gradients)
    res_old = old.solve_conditions(conditions)
    assert calls and all(calls)
    _results_bits(res_new, res_old)


def test_pressure_gradients_follow_the_wake_response():
    """Kept gradients follow a new wake response and refuse a change in place."""
    solver = PanelSolver(_mesh(), backend="numpy", cpu_lu="scipy", kutta="pressure")
    condition = _conditions([3.0])[0]
    first = solver.solve(condition)
    cfg = solver._configs[("free",)]
    z_solve, z_full, up, lo, expand = cfg.pressure_wake["sym"]
    with pytest.raises(ValueError):
        z_full[0, 0] += 1.0
    solver._evaluate_pressure_result(cfg, condition)
    kept_z, kept_g = cfg.pressure_grad["sym"]
    assert kept_z is z_full and not kept_g.flags.writeable
    # A new wake response (here the same values in a new array, then a
    # scaled one) gets new gradients.
    cfg.pressure_wake["sym"] = (z_solve, np.array(z_full), up, lo, expand)
    _results_bits([solver._evaluate_pressure_result(cfg, condition)], [first])
    assert cfg.pressure_grad["sym"][0] is cfg.pressure_wake["sym"][1]
    scaled = (1.5 * z_solve, 1.5 * z_full, up, lo, expand)
    cfg.pressure_wake["sym"] = scaled
    changed = solver._evaluate_pressure_result(cfg, condition)
    fresh = PanelSolver(_mesh(), backend="numpy", cpu_lu="scipy", kutta="pressure")
    fresh.solve(condition)
    fresh_cfg = fresh._configs[("free",)]
    fresh_cfg.pressure_wake["sym"] = scaled
    fresh_cfg.pressure_grad.clear()
    _results_bits([changed], [fresh._evaluate_pressure_result(fresh_cfg, condition)])
    # The scaled response changes the wake corrections and the loads.
    assert changed.CL != first.CL
    solver._drop_factors(cfg)
    assert not cfg.pressure_grad


def _sideslip_conditions() -> list[FlightCondition]:
    """Return conditions with sideslip, so that the Trefftz yawing moment is not zero.

    The conditions have no body rates: the unit rate onsets of a solver
    are fixed with its reference point when it is built.
    """
    return [replace(c, beta=0.04) for c in _conditions([2.0, 5.0])]


@pytest.mark.parametrize("half", [True, False])
@pytest.mark.parametrize("kutta", ["morino", "pressure"])
@pytest.mark.parametrize("edit", ["in_place", "new_array", "list"])
def test_trefftz_arms_follow_the_reference_point(half, kutta, edit):
    """An edit of the reference point between two solves gives the results of a fresh solver."""
    mesh = _mesh(half=half, dihedral_deg=4.0)
    conditions = _sideslip_conditions()
    old_point, new_point = np.array([0.2, 0.0, 0.0]), np.array([0.3, 0.0, 0.4])

    def solver_at(point):
        return PanelSolver(mesh, backend="numpy", cpu_lu="scipy", kutta=kutta, ref_point=point.copy())

    solver = solver_at(old_point)
    first = solver.solve_conditions(conditions)
    _results_bits(first, solver_at(old_point).solve_conditions(conditions))
    if edit == "in_place":
        solver.ref_point[:] = new_point
    elif edit == "new_array":
        solver.ref_point = new_point.copy()
    else:
        solver.ref_point = new_point.tolist()
    second = solver.solve_conditions(conditions)
    fresh = solver_at(new_point).solve_conditions(conditions)
    _results_bits(second, fresh)
    # The edit moves the Trefftz yawing moment, so the check is not empty.
    assert all(a.Cn_trefftz != b.Cn_trefftz for a, b in zip(first, second, strict=True))
    # Solving again with the same point keeps the arms and the results.
    _results_bits(solver.solve_conditions(conditions), fresh)


def test_trefftz_arms_are_kept_for_an_unchanged_reference_point():
    """The arms are computed once per configuration while the reference point is equal."""
    solver = PanelSolver(_mesh(half=False), backend="numpy", cpu_lu="scipy", ref_point=np.array([0.2, 0.0, 0.1]))
    solver.solve_conditions(_sideslip_conditions())
    cfg = solver._configs[("free",)]
    arms = cfg.trefftz_arms
    solver.solve_conditions(_sideslip_conditions())
    solver.ref_point = np.array([0.2, 0.0, 0.1])
    solver.solve_conditions(_sideslip_conditions())
    assert cfg.trefftz_arms is arms
    # The kept copy does not follow an edit in place.
    assert cfg.trefftz_ref is not solver.ref_point
    solver.ref_point[2] = 0.3
    solver.solve_conditions(_sideslip_conditions())
    assert cfg.trefftz_arms is not arms
    assert np.array_equal(cfg.trefftz_ref, solver.ref_point)


def test_pressure_kutta_checks_the_given_gradients():
    """Given gradients give the bits of computed ones; a wrong shape or dtype is refused."""
    from ventorum.panel3d.kutta import solve_pressure_kutta
    from ventorum.panel3d.post import surface_gradient
    from ventorum.panel3d.solver import _condition_arrays

    solver = PanelSolver(_mesh(), backend="numpy", cpu_lu="scipy", kutta="pressure")
    condition = _conditions([3.0])[0]
    solver.solve(condition)
    cfg = solver._configs[("free",)]
    _, z_full, up, lo, _ = cfg.pressure_wake["sym"]
    mu_full0 = solver._reconstruct_full_mu(cfg.unit_mu, _condition_arrays([condition])[0][0])
    onset = solver._condition_velocity(condition, solver._full_geom.centroid)
    args = (mu_full0, z_full, solver._grad_op, up, lo, solver._full_geom.normal, onset, float(condition.V_inf))
    g_z = surface_gradient(solver._grad_op, z_full)
    n_full, n_unknown = z_full.shape
    assert g_z.shape == (n_full, 3, n_unknown)

    reference = solve_pressure_kutta(*args)
    kept = g_z.copy()
    given = solve_pressure_kutta(*args, g_z=g_z)
    assert np.array_equal(g_z, kept)
    for name in ("delta", "mu_full", "residual"):
        _bits(getattr(given, name), getattr(reference, name), name)
    assert (given.n_iters, given.converged) == (reference.n_iters, reference.converged)

    wrong = {
        "transposed": np.ascontiguousarray(g_z.transpose(0, 2, 1)),
        "one unknown less": g_z[:, :, :-1],
        "one panel less": g_z[:-1],
        "two axes": g_z[:, :, 0],
        "float32": g_z.astype(np.float32),
        "int": np.zeros(g_z.shape, dtype=int),
    }
    for name, bad in wrong.items():
        with pytest.raises(ValueError, match="g_z"):
            solve_pressure_kutta(*args, g_z=bad)
        assert name


# ----------------------------------------------------------------------
# Setup helpers
# ----------------------------------------------------------------------


def _chord_reference(nodes, panels, wake_edges, component=None):
    """Return the largest streamwise chord [m] with one station plane at a time (earlier loop)."""
    pts = np.asarray(nodes, dtype=float)
    pan = np.asarray(panels, dtype=int)
    x_extent = float(np.max(pts[:, 0]) - np.min(pts[:, 0])) if pts.size else 0.0
    w_edges = np.empty((0, 4), dtype=int) if wake_edges is None else np.asarray(wake_edges, dtype=int).reshape(-1, 4)
    if w_edges.shape[0] == 0 or pan.shape[0] == 0:
        return x_extent
    comp = (np.zeros(pan.shape[0], dtype=int)
            if component is None or np.asarray(component).size != pan.shape[0]
            else np.asarray(component, dtype=int).reshape(-1))
    comp_nodes = {int(c): np.unique(pan[comp == c].reshape(-1)) for c in np.unique(comp)}
    best = 0.0
    for up_idx, _lo_idx, na, nb in w_edges:
        sec = pts[comp_nodes[int(comp[int(up_idx)])]]
        pa, pb = pts[int(na)], pts[int(nb)]
        span = np.array([0.0, pb[1] - pa[1], pb[2] - pa[2]])
        width = float(np.linalg.norm(span))
        if width <= 1.0e-12:
            continue
        s_hat = span / width
        for te in (pa, pb):
            dist = (sec - te[None, :]) @ s_hat
            on_plane = sec[np.abs(dist) <= 0.25 * width]
            if on_plane.shape[0] >= 2:
                best = max(best, float(np.max(on_plane[:, 0]) - np.min(on_plane[:, 0])))
    return best if best > 0.0 else x_extent


def _aircraft_mesh():
    """Return a wing, tail and fin panel mesh with several components."""
    from ventorum.core.datatypes import Aircraft
    from ventorum.panel3d.mesh import mesh_aircraft

    wing = _wing(dihedral_deg=6.0, sweep_deg=15.0)
    tail = LiftingSurface(
        name="Tail", semi_span=1.2, is_symmetric=True, position=np.array([4.0, 0.0, 0.4]),
        sections=[WingSection(y_frac=0.0, chord=0.6, shape="0012"),
                  WingSection(y_frac=1.0, chord=0.4, shape="0012")],
    )
    fin = LiftingSurface(
        name="Fin", semi_span=0.9, is_symmetric=False, position=np.array([4.1, 0.0, 0.45]),
        dihedral=np.radians(90.0),
        sections=[WingSection(y_frac=0.0, chord=0.7, shape="0010"),
                  WingSection(y_frac=1.0, chord=0.4, shape="0010")],
    )
    coords = [airfoil(name).coords for name in ("2412", "0012", "0010")]
    return mesh_aircraft(Aircraft(name="A", surfaces=[wing, tail, fin]), coords, n_chord=6, n_span=5)


def test_largest_streamwise_chord_matches_station_loop():
    """Shared trailing-edge nodes reuse their distances and give the chord of the earlier loop."""
    from ventorum.panel3d import wake as wake_module

    meshes = [_mesh(), _mesh(half=False, dihedral_deg=8.0, sweep_deg=25.0),
              _mesh(n_chord=12, n_span=20, sweep_deg=40.0), _aircraft_mesh()]
    for mesh in meshes:
        args = (mesh.nodes, mesh.panels, mesh.wake_edges, mesh.component)
        assert wake_module.largest_streamwise_chord(*args) == _chord_reference(*args)
        assert wake_module.largest_streamwise_chord(*args[:3]) == _chord_reference(*args[:3])
        # Reversed edge order with swapped end nodes.
        reverse = (mesh.nodes, mesh.panels, mesh.wake_edges[::-1, [0, 1, 3, 2]], mesh.component)
        assert wake_module.largest_streamwise_chord(*reverse) == _chord_reference(*reverse)
        no_wake = (mesh.nodes, mesh.panels, mesh.wake_edges[:0], mesh.component)
        assert wake_module.largest_streamwise_chord(*no_wake) == _chord_reference(*no_wake)


def _three_section_mesh(shape: str, half: bool, twist_deg: float = 0.0, z_tip: float = 0.0,
                        n_span: int = 30, n_chord: int = 8):
    """Return a wing mesh with chords 0.3, 1.0 and 0.3 m at y/s = 0, 0.5 and 1.

    The middle section has a twist in deg and the tip section a height
    *z_tip* in m (z_le), so that the trailing edge has a kink in the plane
    of the wake.
    """
    wing = LiftingSurface(
        name="Three", semi_span=3.0, is_symmetric=True,
        sections=[WingSection(y_frac=0.0, chord=0.3, shape=shape),
                  WingSection(y_frac=0.5, chord=1.0, shape=shape, twist=np.radians(twist_deg)),
                  WingSection(y_frac=1.0, chord=0.3, shape=shape, z_le=z_tip)],
    )
    return mesh_lifting_surface(wing, airfoil(shape).coords, n_chord=n_chord, n_span=n_span, half=half)


@pytest.mark.parametrize("half", [True, False])
def test_largest_streamwise_chord_of_a_kinked_trailing_edge(half):
    """Neighbour strips with other station normals do not reuse the distances of a shared node.

    The middle section is twisted by 25 deg and the tip is 1.2 m higher, so
    the station normal changes along the span and the largest chord is not
    at the first station planes.
    """
    from ventorum.panel3d import wake as wake_module

    mesh = _three_section_mesh("2412", half, twist_deg=25.0, z_tip=1.2)
    args = (mesh.nodes, mesh.panels, mesh.wake_edges, mesh.component)
    expected = _chord_reference(*args)
    assert wake_module.largest_streamwise_chord(*args) == expected
    assert wake_module.largest_streamwise_chord(*args[:3]) == _chord_reference(*args[:3])
    # The chord of the station planes is not the extent of the whole mesh.
    assert expected != float(np.max(mesh.nodes[:, 0]) - np.min(mesh.nodes[:, 0]))


@pytest.mark.parametrize("half", [True, False])
def test_largest_streamwise_chord_of_a_planar_trailing_edge(half):
    """Strips with equal station normals reuse the distances of the shared node only.

    The wing is flat and its section is symmetric, so every strip has the
    same station normal, and the largest chord (1 m) is at the middle of
    the span. The test also splits the panels into three components: a
    node shared by two strips of different components has other section
    nodes in each.
    """
    from ventorum.panel3d import wake as wake_module

    mesh = _three_section_mesh("0012", half)
    centers = mesh.nodes[mesh.panels].mean(axis=1)[:, 1]
    split = np.digitize(centers, np.quantile(centers, [1.0 / 3.0, 2.0 / 3.0]))
    for component in (mesh.component, split, None):
        args = (mesh.nodes, mesh.panels, mesh.wake_edges, component)
        expected = _chord_reference(*args)
        assert expected == pytest.approx(1.0, rel=1e-9)
        assert wake_module.largest_streamwise_chord(*args) == expected


# ----------------------------------------------------------------------
# Ground GMRES in lockstep
# ----------------------------------------------------------------------


def _lockstep_reference(self, mat_a, lu_info, rhs, initial):
    """Run the lockstep GMRES of the earlier version (bit reference)."""
    n, k = rhs.shape
    solution = np.array(initial, dtype=np.float64, copy=True)
    counts = np.zeros(k, dtype=int)
    residuals = np.zeros(k)
    inner_done = np.zeros(k, dtype=bool)
    norm_b = np.linalg.norm(rhs, axis=0)
    nonzero = np.flatnonzero(norm_b != 0.0)
    solution[:, norm_b == 0.0] = 0.0
    inner_done[norm_b == 0.0] = True
    if not len(nonzero):
        return solution, counts, residuals, inner_done, 0

    residual = np.zeros_like(solution)
    residual[:, nonzero] = rhs[:, nonzero] - mat_a @ solution[:, nonzero]
    matrix_passes = 1
    # Match the reference correction solve: its RHS is b - A x_anchor.
    limit = solver_module._GROUND_GMRES_INNER_RTOL * np.linalg.norm(residual, axis=0)
    inner_done[nonzero] = np.linalg.norm(residual[:, nonzero], axis=0) == 0.0
    active = np.flatnonzero(~inner_done)
    restart = min(50, n)
    for start in range(0, solver_module._GROUND_GMRES_MAXITER, restart):
        if not len(active):
            break
        steps = min(restart, solver_module._GROUND_GMRES_MAXITER - start)
        basis = np.zeros((k, n, steps + 1))
        preconditioned = np.zeros((k, n, steps))
        hessenberg = np.zeros((k, steps + 1, steps))
        cosine = np.zeros((k, steps))
        sine = np.zeros((k, steps))
        projected = np.zeros((k, steps + 1))
        for col in active:
            beta = float(np.linalg.norm(residual[:, col]))
            basis[col, :, 0] = residual[:, col] / beta
            projected[col, 0] = beta
        remaining = []
        for step in range(steps):
            # The only dense inverse and matrix passes of this iteration.
            vectors = basis[active, :, step].T
            z = self._lu_solve(lu_info, vectors)
            work = mat_a @ z
            matrix_passes += 1
            next_active = []
            for j, col in enumerate(active):
                counts[col] += 1
                preconditioned[col, :, step] = z[:, j]
                w = work[:, j].copy()
                before = float(np.linalg.norm(w))
                h = hessenberg[col]
                for row in range(step + 1):
                    h[row, step] = np.dot(basis[col, :, row], w)
                    w -= h[row, step] * basis[col, :, row]
                h[step + 1, step] = np.linalg.norm(w)
                breakdown = h[step + 1, step] <= np.finfo(float).eps * before
                if not breakdown:
                    basis[col, :, step + 1] = w / h[step + 1, step]
                for row in range(step):
                    upper, lower = h[row:row + 2, step].copy()
                    h[row, step] = cosine[col, row] * upper + sine[col, row] * lower
                    h[row + 1, step] = -sine[col, row] * upper + cosine[col, row] * lower
                diagonal = float(np.hypot(h[step, step], h[step + 1, step]))
                if diagonal == 0.0 or not np.isfinite(diagonal):
                    # No valid correction exists in this column's space.
                    continue
                cosine[col, step] = h[step, step] / diagonal
                sine[col, step] = h[step + 1, step] / diagonal
                h[step, step] = diagonal
                h[step + 1, step] = 0.0
                projected[col, step + 1] = -sine[col, step] * projected[col, step]
                projected[col, step] *= cosine[col, step]
                inner_done[col] = abs(projected[col, step + 1]) <= limit[col]
                if inner_done[col] or breakdown or step + 1 == steps:
                    size = step + 1
                    weights = scipy.linalg.solve_triangular(h[:size, :size], projected[col, :size])
                    solution[:, col] += preconditioned[col, :, :size] @ weights
                    if not inner_done[col] and not breakdown:
                        remaining.append(col)
                else:
                    next_active.append(col)
            active = np.asarray(next_active, dtype=int)
            if not len(active):
                break
        active = np.asarray(remaining, dtype=int)
        if len(active) and start + steps < solver_module._GROUND_GMRES_MAXITER:
            residual[:, active] = rhs[:, active] - mat_a @ solution[:, active]
            matrix_passes += 1
            inner_done[active] = np.linalg.norm(residual[:, active], axis=0) <= limit[active]
            active = active[~inner_done[active]]

    final = rhs[:, nonzero] - mat_a @ solution[:, nonzero]
    matrix_passes += 1
    residuals[nonzero] = np.linalg.norm(final, axis=0) / norm_b[nonzero]
    accepted = inner_done & np.isfinite(residuals) & (residuals <= solver_module._GROUND_GMRES_RTOL)
    return solution, counts, residuals, accepted, matrix_passes


def _lockstep_system(n=24, k=3, seed=5):
    """Return a matrix, an anchor matrix and right-hand sides of a lockstep test (no units)."""
    rng = np.random.default_rng(seed)
    mat = np.eye(n) * 2.0 + 0.3 * rng.standard_normal((n, n))
    anchor = mat + 0.4 * rng.standard_normal((n, n))
    rhs = rng.standard_normal((n, k))
    if k > 1:
        # A zero right-hand side has no iterations.
        rhs[:, 1] = 0.0
    return np.asfortranarray(mat), anchor, rhs


@pytest.mark.parametrize("cpu_lu", ["scipy", "torch"])
@pytest.mark.parametrize("n, maxiter", [(24, None), (24, 30), (60, None), (9, 4)])
def test_lockstep_gmres_keeps_bits(cpu_lu, n, maxiter, monkeypatch):
    """The lockstep GMRES keeps every bit of the earlier loop, with restarts and early stops."""
    if cpu_lu == "torch":
        pytest.importorskip("torch")
    if maxiter is not None:
        monkeypatch.setattr(solver_module, "_GROUND_GMRES_MAXITER", maxiter)
    solver = PanelSolver(_mesh(), backend="numpy", cpu_lu=cpu_lu)
    for k, seed in ((3, 5), (6, 8), (1, 2)):
        mat, anchor, rhs = _lockstep_system(n, k, seed)
        lu_info = solver._factorize(np.array(anchor, order="F"))
        initial = solver._lu_solve(lu_info, np.ascontiguousarray(rhs))
        for start in (initial, np.zeros_like(initial)):
            new = solver._ground_gmres_lockstep(mat, lu_info, rhs, start)
            old = _lockstep_reference(solver, mat, lu_info, rhs, start)
            for a, b in zip(new, old, strict=True):
                _bits(a, b)


@pytest.mark.parametrize("cpu_lu", ["scipy", "torch"])
def test_ground_krylov_solve_keeps_bits(cpu_lu):
    """A ground Krylov sweep gives the bits of the earlier lockstep loop."""
    if cpu_lu == "torch":
        pytest.importorskip("torch")
    mesh = _mesh()
    conditions = _conditions([0.0, 1.5, 3.0, 4.5], h=0.6) + [replace(c, beta=0.0, p=0.02)
                                                             for c in _conditions([2.0], h=0.6)]
    new = PanelSolver(mesh, backend="numba", cpu_lu=cpu_lu, ground_solver="krylov")
    old = PanelSolver(mesh, backend="numba", cpu_lu=cpu_lu, ground_solver="krylov")
    old._ground_gmres_lockstep = types.MethodType(_lockstep_reference, old)
    _results_bits(new.solve_conditions(conditions), old.solve_conditions(conditions))
    for key, cfg in new._configs.items():
        other = old._configs[key]
        _bits(cfg.unit_mu, other.unit_mu)
        assert cfg.iterations == other.iterations
        assert cfg.relative_residuals == other.relative_residuals
        assert cfg.matrix_passes == other.matrix_passes
    assert any(cfg.ground_solver == "krylov" for cfg in new._configs.values())
