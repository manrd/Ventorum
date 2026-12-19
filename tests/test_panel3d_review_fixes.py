"""Regressions for panel force points, offset rates, narrow wake contact and retries.

A solve call that raises must not leave a configuration that a later call
reuses with partial unit solutions.
"""

from dataclasses import fields
from types import SimpleNamespace

import numpy as np
import pytest

from ventorum import gpu
from ventorum.airfoil import airfoil
from ventorum.core.datatypes import Aircraft, FlightCondition, LiftingSurface, SolverSettings, WingSection
from ventorum.core.errors import ValidityError
from ventorum.geometry.lattice import _surface_eta, surface_reference_line
from ventorum.panel3d.images import reconstruct_full_mesh
from ventorum.panel3d.kernels import _precompute_geometry
from ventorum.panel3d.mesh import mesh_lifting_surface
from ventorum.panel3d.solver import PanelSolver, _condition_arrays
from ventorum.panel3d.wake import PanelWake, check_wake_crossing
from ventorum.solvers import panel3d as factory


@pytest.fixture(params=["numpy", pytest.param("gpu", marks=pytest.mark.gpu)])
def backend(request):
    """Select float64 on the CPU or CUDA device and restore the settings."""
    old_device, old_precision = gpu.get_device(), gpu.get_precision()
    if request.param == "gpu":
        torch = pytest.importorskip("torch")
        from ventorum import gpu as _vgpu

        if not _vgpu.has_kernels("panel3d"):
            pytest.skip(_vgpu.kernels_reason("panel3d"))
        if not torch.cuda.is_available():
            pytest.skip("A CUDA GPU is not available.")
    gpu.set_device("gpu" if request.param == "gpu" else "cpu")
    gpu.set_precision("float64")
    yield request.param
    gpu.set_device(old_device)
    gpu.set_precision(old_precision)


def _wing(tip=1.0, sweep=0.0):
    """Return a wing with chord and span in m and sweep in rad."""
    return LiftingSurface(
        name="Wing", semi_span=3.0, is_symmetric=True, sweep_le=sweep,
        sections=[WingSection(y_frac=0.0, chord=1.0, shape="2412"),
                  WingSection(y_frac=1.0, chord=tip, shape="2412")],
    )


def _area_centres(corners):
    """Integrate the area centroid [m] of each planar quad as two triangles."""
    a, b, c, d = corners.transpose(1, 0, 2)
    area1 = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    area2 = np.linalg.norm(np.cross(c - a, d - a), axis=1) / 2
    return (area1[:, None] * (a + b + c) / 3
            + area2[:, None] * (a + c + d) / 3) / (area1 + area2)[:, None]


def test_fin_strips_recover_side_force_and_yaw(backend):
    """At zero incidence the fin lift is along negative wind y and pitch is about z."""
    fin = _wing()
    fin.is_symmetric = False
    fin.dihedral = np.pi / 2
    ac = Aircraft(surfaces=[fin], ref_point=[0.25, 0.0, 0.0])
    settings = SolverSettings(n_panels=6, n_chord=10, spacing="uniform", panel_backend=backend,
                              panel_cache=False)
    cases = [FlightCondition(V_inf=30.0, alpha=0.0, beta=np.radians(b)) for b in (-5.0, 5.0)]
    for result in factory.PanelMethodSolver().solve(ac, cases, settings):
        # All strips have the same area and chord. The quarter chords lie on one vertical line.
        strip = result.spanwise[0]
        assert np.mean(strip.Cl) == pytest.approx(-result.totals.CY, rel=1e-12, abs=1e-14)
        yaw = -np.mean(strip.Cm_section) * ac.c_ref / ac.b_ref
        assert yaw == pytest.approx(result.totals.Cn, rel=1e-12, abs=1e-14)


@pytest.mark.parametrize("half", [True, False])
@pytest.mark.parametrize("scalar", [False, True])
def test_strip_moments_use_area_centres(backend, half, scalar, monkeypatch):
    """Strip moments equal an independent pressure integral and rebuild total Cm."""
    if scalar:
        monkeypatch.setattr(factory, "_spanwise_results_batch", lambda s, rs, cs, maps, meta: [
            factory._spanwise_reference(s, r, c, maps, meta) for r, c in zip(rs, cs)
        ])
    surf = _wing(0.25, np.radians(35.0))
    aircraft = Aircraft(surfaces=[surf])
    condition = FlightCondition(V_inf=20.0, alpha=np.radians(4.0))
    settings = SolverSettings(n_panels=4, n_chord=8, spacing="uniform", use_symmetry=half,
                              panel_backend=backend, panel_cache=False)
    result = factory.PanelMethodSolver().solve(aircraft, condition, settings)
    mesh = result.details["mesh"]
    geom = _precompute_geometry(mesh.nodes[mesh.panels])
    centre = _area_centres(mesh.nodes[mesh.panels])
    edges, mids = _surface_eta(surf, 4, "uniform")
    right, left = factory._surface_strip_maps(mesh, surf, 4, edges, 0, half)
    chord = np.interp(mids, [0, 1], [1.0, 0.25])
    qc = np.column_stack(surface_reference_line(surf, mids))
    qc[:, 0] += 0.25 * chord
    edge_chord = np.interp(edges, [0, 1], [1.0, 0.25])
    area = 0.5 * (edge_chord[1:] + edge_chord[:-1]) * np.diff(edges) * 3.0
    force = -result.details["cp"][:, None] * geom.area[:, None] * geom.normal
    maps = right
    actual = result.spanwise[0].Cm_section[4:]
    if left is not None:
        maps = left + right
        qc_left = qc[::-1].copy()
        qc_left[:, 1] *= -1
        qc = np.concatenate([qc_left, qc])
        area = np.concatenate([area[::-1], area])
        chord = np.concatenate([chord[::-1], chord])
        actual = result.spanwise[0].Cm_section
    expected = np.array([
        np.cross(centre[ids] - qc[j], force[ids]).sum(axis=0)[1] / (area[j] * chord[j])
        for j, ids in enumerate(maps)
    ])
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-14)
    rebuilt = sum(
        actual[j] * area[j] * chord[j]
        + np.cross(qc[j] - aircraft.moment_reference(), force[ids].sum(axis=0))[1]
        for j, ids in enumerate(maps)
    ) * (2 if half else 1) / (aircraft.S_ref * aircraft.c_ref)
    np.testing.assert_allclose(rebuilt, result.totals.Cm, rtol=2e-12, atol=2e-14)


def test_parallelogram_strip_moments_keep_bits(backend, monkeypatch):
    """Rectangular-wing strips retain the corner-centre result to the bit."""
    integrate = factory._spanwise_results_batch

    def compare(solver, results, conditions, maps, metadata):
        actual = integrate(solver, results, conditions, maps, metadata)
        old = SimpleNamespace(**solver.__dict__)
        old._moment_points = solver.centroids
        old._condition_bytes = solver._condition_bytes
        expected = integrate(old, results, conditions, maps, metadata)
        for new_case, old_case in zip(actual, expected):
            for new_strip, old_strip in zip(new_case, old_case):
                np.testing.assert_array_equal(new_strip.Cm_section, old_strip.Cm_section)
        return actual

    monkeypatch.setattr(factory, "_spanwise_results_batch", compare)
    factory.PanelMethodSolver().solve(
        Aircraft(surfaces=[_wing()]), FlightCondition(V_inf=20.0, alpha=np.radians(4.0)),
        SolverSettings(n_panels=4, n_chord=8, spacing="uniform", panel_backend=backend, panel_cache=False),
    )


@pytest.mark.parametrize("kutta", ["morino", "pressure"])
def test_half_mesh_offset_rates_match_full(backend, kutta):
    """A lateral reference at 1 m gives full-mesh pressures and loads for p and r."""
    half = mesh_lifting_surface(_wing(), airfoil("2412").coords, n_chord=6, n_span=4, half=True)
    conditions = [FlightCondition(V_inf=20.0, alpha=np.radians(4.0), **rate)
                  for rate in ({}, {"p": 0.5}, {"q": 0.5}, {"r": 0.5}, {"p": 0.3, "r": -0.2})]
    for y_ref in (0.0, 1.0):
        kw = dict(S_ref=6.0, b_ref=6.0, c_ref=1.0, ref_point=[0.25, y_ref, 0.0],
                  kutta=kutta, cpu_lu="scipy", backend=backend, dtype="float64")
        hs, fs = PanelSolver(half, **kw), PanelSolver(reconstruct_full_mesh(half), **kw)
        hr, fr = hs.solve_conditions(conditions), fs.solve_conditions(conditions)
        for h, f in zip(hr, fr):
            np.testing.assert_allclose(h.cp, f.cp[:len(h.cp)], rtol=1e-10, atol=1e-11)
            for name in ("CL", "CY", "CD_pressure", "Cl", "Cm", "Cn", "CDi_trefftz", "Cn_trefftz"):
                np.testing.assert_allclose(getattr(h, name), getattr(f, name), rtol=1e-10, atol=1e-11)
        if y_ref == 0:
            assert hs._full_solver is None
            key, _, _ = hs._config_key(conditions[0], None)
            cfg = hs._configs[key]
            if kutta == "morino":
                legacy = hs._evaluate_results_batch(cfg, conditions, _condition_arrays(conditions)[0])
            else:
                legacy = [hs._evaluate_pressure_result(cfg, c) for c in conditions]
            for actual, expected in zip(hr, legacy):
                for field in fields(expected):
                    value = getattr(expected, field.name)
                    if isinstance(value, (float, np.ndarray)):
                        np.testing.assert_array_equal(getattr(actual, field.name), value)


@pytest.mark.parametrize("n_span", [4, 8])
def test_narrow_wake_refused_and_clear_gap_accepted(backend, n_span):
    """A wake between 0.1 and 0.2 m span must not pass through a rear wing."""
    front = LiftingSurface(
        name="Front", semi_span=0.1, position=np.array([-2.0, 0.1, 0.0]), is_symmetric=False,
        sections=[WingSection(y_frac=e, chord=0.3, shape="0012") for e in (0.0, 1.0)],
    )
    rear = LiftingSurface(
        name="Rear", semi_span=3.0, is_symmetric=True,
        sections=[WingSection(y_frac=e, chord=1.0, shape="0012") for e in (0.0, 1.0)],
    )
    settings = SolverSettings(n_panels=n_span, n_chord=8, spacing="uniform",
                              panel_backend=backend, panel_cache=False)
    aircraft = Aircraft(surfaces=[front, rear])
    condition = FlightCondition(V_inf=20.0, alpha=np.radians(4.0))
    with pytest.raises(ValidityError, match="wake of 3D panel component 0"):
        factory.PanelMethodSolver().solve(aircraft, condition, settings)
    rear.position = np.array([0.0, 0.0, 0.2])
    result = factory.PanelMethodSolver().solve(aircraft, condition, settings)
    assert result.converged
    assert np.all(np.isfinite(result.details["cp"]))


@pytest.mark.parametrize("kind", ["short_overlap", "contained", "crossed_edges"])
def test_coplanar_wake_overlap(kind):
    """Coplanar overlap includes short edge portions and polygon containment."""
    body = np.array([[0., 0., 0.], [10., 0., 0.], [10., 10., 0.], [0., 10., 0.]])
    bounds = {"short_overlap": (0.1, 0.2, -0.1, 0.1),
              "contained": (0.1, 0.2, 0.1, 0.2),
              "crossed_edges": (-1., 11., 0.1, 0.2)}
    x0, x1, y0, y1 = bounds[kind]
    sheet = np.array([[[x0, y0, 0.], [x1, y0, 0.], [x1, y1, 0.], [x0, y1, 0.]]])
    nodes = np.concatenate([body - [20., 0., 0.], body])
    panels = np.arange(8).reshape(2, 4)
    wake = PanelWake(sheet, np.array([0]), np.array([0]), [[0]], sheet[:, 0], sheet[:, 3],
                     np.array([[0, 0, 1, 2]]))
    out = check_wake_crossing(nodes, panels, np.array([0, 1]), wake)
    assert out["n_crossing_edges"] > 0
    assert out["crossing_pairs"][0][:2] == (0, 1)
    wake.panels = sheet + [0., 0., 0.01]
    assert check_wake_crossing(nodes, panels, np.array([0, 1]), wake)["crossing_pairs"] == []


#: Fields of PanelResult compared bit for bit after a retry.
_RESULT_FIELDS = ("CL", "CD_pressure", "CDi_trefftz", "CY", "Cl", "Cm", "Cn", "cp", "mu", "sigma",
                  "velocity", "mu_w", "kutta_residual", "Cn_trefftz", "CY_farfield")


def _assert_same_results(actual, expected) -> None:
    """Compare two lists of PanelResult bit for bit on the fields of _RESULT_FIELDS."""
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected, strict=True):
        for name in _RESULT_FIELDS:
            a, b = getattr(got, name), getattr(want, name)
            if a is None or b is None:
                assert a is b, name
                continue
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=name)


@pytest.mark.parametrize("kutta", ["morino", "pressure"])
def test_retry_after_a_failed_call_matches_a_fresh_solver(backend, kutta, monkeypatch):
    """A configuration that did not finish is not reused: the next call starts fresh.

    A failure in the middle of the unit solutions leaves the factorized system and
    a partial unit solution set in the configuration. A second call on the same
    solver used to return a wrong result (pressure Kutta) or raise (Morino Kutta).
    """
    mesh = mesh_lifting_surface(_wing(), airfoil("2412").coords, n_chord=6, n_span=4, half=True)
    conditions = [FlightCondition(V_inf=20.0, alpha=np.radians(4.0), p=0.2),
                  FlightCondition(V_inf=20.0, alpha=np.radians(2.0), h=0.6)]
    options = dict(kutta=kutta, cpu_lu="scipy", backend=backend, dtype="float64")
    fresh = PanelSolver(mesh, **options).solve_conditions(conditions)
    solver = PanelSolver(mesh, **options)
    real = PanelSolver._unit_solutions
    calls = [0]

    def failing(self, *args, **kwargs):
        calls[0] += 1
        if calls[0] == 1:
            raise RuntimeError("injected failure")
        return real(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(PanelSolver, "_unit_solutions", failing)
        with pytest.raises(RuntimeError, match="injected failure"):
            solver.solve_conditions(conditions)
    _assert_same_results(solver.solve_conditions(conditions), fresh)


@pytest.mark.parametrize("step", ["_unit_onsets", "_reset_unit_state"])
def test_retry_after_a_failed_reference_point_rebuild_matches_a_fresh_solver(monkeypatch, step):
    """A failure while the unit onsets follow an edited reference point does not leave stale onsets."""
    mesh = mesh_lifting_surface(_wing(), airfoil("2412").coords, n_chord=6, n_span=4, half=True)
    conditions = [
        FlightCondition(V_inf=20.0, alpha=np.radians(4.0), p=0.3, r=-0.2),
        FlightCondition(V_inf=20.0, alpha=np.radians(2.0), q=0.15),
    ]
    old_point, new_point = np.array([0.2, 0.0, 0.1]), np.array([0.35, 0.0, -0.15])

    def solver_at(point):
        return PanelSolver(mesh, ref_point=point.copy(), kutta="morino", cpu_lu="scipy",
                           backend="numpy", dtype="float64")

    fresh = solver_at(new_point).solve_conditions(conditions)
    solver = solver_at(old_point)
    solver.solve_conditions(conditions)
    solver.ref_point = new_point.copy()

    def failing(*args, **kwargs):
        raise RuntimeError("injected failure")

    with monkeypatch.context() as patch:
        patch.setattr(PanelSolver, step, failing)
        with pytest.raises(RuntimeError, match="injected failure"):
            solver.solve_conditions(conditions)
    _assert_same_results(solver.solve_conditions(conditions), fresh)


@pytest.mark.parametrize("edit", ["in_place", "new_array", "list"])
@pytest.mark.parametrize("kutta", ["morino", "pressure"])
def test_rate_onsets_follow_the_reference_point(backend, kutta, edit):
    """An edit of the reference point between two solves gives the results of a fresh solver.

    The p, q and r onsets turn about the reference point. The solver used to fix
    them when it was built, so only the Trefftz arms followed an edit.
    """
    mesh = mesh_lifting_surface(_wing(), airfoil("2412").coords, n_chord=6, n_span=4, half=True)
    conditions = [
        FlightCondition(V_inf=20.0, alpha=np.radians(4.0), p=0.3, r=-0.2),
        FlightCondition(V_inf=20.0, alpha=np.radians(2.0), q=0.15, beta=np.radians(2.0)),
    ]
    old_point, new_point = np.array([0.2, 0.0, 0.1]), np.array([0.35, 0.0, -0.15])

    def solver_at(point):
        return PanelSolver(mesh, ref_point=point.copy(), kutta=kutta, cpu_lu="scipy",
                           backend=backend, dtype="float64")

    solver = solver_at(old_point)
    first = solver.solve_conditions(conditions)
    _assert_same_results(first, solver_at(old_point).solve_conditions(conditions))
    if edit == "in_place":
        solver.ref_point[:] = new_point
    elif edit == "new_array":
        solver.ref_point = new_point.copy()
    else:
        solver.ref_point = new_point.tolist()
    second = solver.solve_conditions(conditions)
    fresh = solver_at(new_point)
    _assert_same_results(second, fresh.solve_conditions(conditions))
    # The edit moves the rate loads, so the check is not empty.
    assert first[0].Cl != second[0].Cl
    np.testing.assert_array_equal(solver._v_unit, fresh._v_unit)
    np.testing.assert_array_equal(solver._unit_sigma, fresh._unit_sigma)
    if backend == "gpu":
        np.testing.assert_array_equal(solver._gpu_unit_sigma.cpu().numpy(), fresh._gpu_unit_sigma.cpu().numpy())
