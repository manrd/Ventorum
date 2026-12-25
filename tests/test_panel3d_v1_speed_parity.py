"""Parity pins for the V1 3D panel coupling section geometry and reference curves.

The reference helpers below repeat the direct loops of the coupling before
the speed change: one Python loop per panel for the cut section polygons,
one 2D inviscid solve per reference knot, and one Morino factorization for
the section line plus a second one for the free-air section curve. Each
parity test runs the same case with the reference path and with the solver
path, then compares the result fields.

The tolerances follow the measured differences of the batched 2D reference
solve: the section lift differs at round-off (relative 5e-16), so the
comparison uses ``rtol=1e-12`` and ``atol=1e-13``.
"""

from __future__ import annotations

import contextlib
import copy

import numpy as np
import pytest

from ventorum.airfoil import airfoil
from ventorum.aero.system import GroundPlane
from ventorum.core.datatypes import (
    Aircraft, ControlSurface, FlightCondition, LiftingSurface, LinearAirfoil, SolverSettings,
    TabulatedAirfoil, WingSection,
)
from ventorum.core.constants import MU_SL
from ventorum.solvers import panel3d
from ventorum.viscous import alpha_correction
from ventorum.viscous.alpha_correction import solve_viscous

#: Relative and absolute tolerance of the batched reference knots.
KNOT_RTOL = 1e-12
KNOT_ATOL = 1e-13


# ---------------------------------------------------------------------------
# Reference paths (the code before the speed change)
# ---------------------------------------------------------------------------
def _reference_panel_section_polygons(mesh, maps, lattice, strips, ground=None, with_images=None, cache=None):
    """Return the section polygons with the direct per-panel Python loops."""
    out = []
    for index, (ids, strip) in enumerate(zip(maps, strips)):
        ids = np.asarray(ids, dtype=int)
        skin = ids[np.asarray(mesh.side)[ids] != 0]
        rows = np.unique(np.asarray(mesh.strip)[skin])
        target = lattice.qc_mid[strip]
        axis = np.cross(lattice.normal[strip], lattice.chord_dir[strip])
        distances = []
        for row in rows:
            vertices = mesh.nodes[mesh.panels[skin[mesh.strip[skin] == row]]]
            span = (vertices - target) @ axis
            distances.append(max(float(np.min(span)), -float(np.max(span)), 0.0))
        row = rows[np.argmin(distances)]
        skin = skin[mesh.strip[skin] == row]
        chains = []
        for side in (1, -1):
            panels = skin[mesh.side[skin] == side]
            panels = panels[np.argsort(mesh.chord_index[panels])]
            chain = []
            for pid in panels:
                vertices = mesh.panels[pid]
                stations = mesh.node_station[vertices]
                segments = []
                for station in np.unique(stations):
                    p = mesh.nodes[vertices[stations == station]]
                    p = p[np.argsort(p @ lattice.chord_dir[strip])]
                    segments.append(p)
                mids = np.mean(segments, axis=1)
                fraction = np.dot(target - mids[0], axis) / np.dot(mids[1] - mids[0], axis)
                segment = segments[0] + fraction * (segments[1] - segments[0])
                chain.append(segment[0])
            chain.append(segment[-1])
            chains.append(np.asarray(chain))
        polygon = np.vstack([chains[0][::-1], chains[1][1:]])
        origin = 0.5 * (lattice.le_left[strip] + lattice.le_right[strip])
        relative = (polygon - origin) / lattice.chord[strip]
        coords = np.column_stack([relative @ lattice.chord_dir[strip], relative @ lattice.normal[strip]])
        section_ground = None
        if ground is not None and with_images[index]:
            ng = np.array([ground.normal @ lattice.chord_dir[strip], ground.normal @ lattice.normal[strip]])
            norm = np.linalg.norm(ng)
            if norm < 1e-12:
                raise ValueError("The ground plane has no normal in this 2D section plane.")
            offset = (ground.offset - ground.normal @ origin) / (lattice.chord[strip] * norm)
            section_ground = ng / norm, offset
        out.append((coords, section_ground))
    return out


def _reference_knot(self, k):
    """Return one reference knot from one single-angle inviscid solve."""
    if k not in self._knots:
        from ventorum.panel2d.solver import solve_inviscid

        result = solve_inviscid(self.polygon, [np.degrees(k * self.step)], height=self.height,
                                pivot=(0.25, 0.0), chord_ref=1.0, moment_ref=(0.25, 0.0))
        self._knots[k] = float(np.ravel(np.asarray(result.Cl, dtype=float))[0])
    return self._knots[k]


@contextlib.contextmanager
def _reference_paths():
    """Patch the reference paths of the section geometry and the reference curves."""
    original_polygons = panel3d._panel_section_polygons
    original_knot = panel3d._ConvergedSectionCurve._knot
    original_init = panel3d._FreeSectionCurve.__init__

    def recompute_curve(self, polygon, solution=None):
        # The reference curve always factorizes again, as before the change.
        original_init(self, polygon)

    panel3d._panel_section_polygons = _reference_panel_section_polygons
    panel3d._ConvergedSectionCurve._knot = _reference_knot
    panel3d._FreeSectionCurve.__init__ = recompute_curve
    try:
        yield
    finally:
        panel3d._panel_section_polygons = original_polygons
        panel3d._ConvergedSectionCurve._knot = original_knot
        panel3d._FreeSectionCurve.__init__ = original_init


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------
def _wing(aspect_ratio=8.0, shape="0012"):
    return LiftingSurface(
        name="Wing", semi_span=0.5 * aspect_ratio, spacing="uniform",
        sections=[WingSection(y_frac=0, chord=1, shape=shape),
                  WingSection(y_frac=1, chord=1, shape=shape)],
    )


def _panel_settings(n_panels=3, n_chord=10, backend="numpy"):
    return SolverSettings(n_panels=n_panels, n_chord=n_chord, spacing="uniform",
                          panel_backend=backend, panel_cache=False)


def _condition(alpha=4.0):
    return FlightCondition(V_inf=30.0, alpha=np.radians(alpha))


def _linear_polar():
    alpha = np.linspace(-15.0, 25.0, 81)
    return TabulatedAirfoil(name="LinearPolar", alpha=np.radians(alpha),
                            Cl_data=6.0 * np.radians(alpha),
                            Cd_data=0.01 + 0.005 * np.radians(alpha) ** 2, Re=1e6)


def _section_case(n_panels=3, n_chord=10, control=False, ground=False):
    """Return the mesh, the panel maps, the metadata lattice and the strips."""
    wing = _wing()
    if control:
        wing.controls = [ControlSurface("flap", 0.0, 1.0, 0.75, np.radians(5.0))]
    aircraft = Aircraft(surfaces=[wing])
    settings = _panel_settings(n_panels, n_chord)
    coords = [[airfoil("0012").coords, airfoil("0012").coords]]
    geometry = panel3d._build_geometry(aircraft, settings, coords, n_chord, "uniform", True, True)
    lattice = alpha_correction._PanelCoupling._metadata_lattice(aircraft, settings)
    strips = (np.flatnonzero(lattice.strip_is_right) if geometry.mesh.half
              else np.arange(lattice.n_strips))
    maps = []
    for (right, left), meta in zip(geometry.strip_maps, geometry.geom_meta):
        order = alpha_correction._PanelCoupling._strip_order(meta, len(right))
        maps.extend((left or []) + [right[k] for k in order])
    plane = GroundPlane(normal=np.array([0.0, 0.0, 1.0]), offset=-0.5) if ground else None
    images = np.ones(len(maps), dtype=bool) if ground else None
    return geometry.mesh, maps, lattice, strips, plane, images


def _panel_section_polygon_check(mesh, maps, lattice, strips, ground, images):
    """Return the section polygons from both paths."""
    new = panel3d._panel_section_polygons(mesh, maps, lattice, strips, ground, images)
    old = _reference_panel_section_polygons(mesh, maps, lattice, strips, ground, images)
    assert len(new) == len(old)
    for (new_coords, new_ground), (old_coords, old_ground) in zip(new, old):
        yield new_coords, old_coords, new_ground, old_ground


@pytest.mark.parametrize("control,ground", [(False, False), (True, False), (False, True)])
@pytest.mark.parametrize("n_panels,n_chord", [(3, 10), (5, 14)])
def test_panel_section_polygons_parity(control, ground, n_panels, n_chord):
    """The vectorized section polygons equal the direct loop polygons exactly.

    The vectorized chain keeps the arithmetic order of the direct loop, so
    the polygons are bit-identical and the test pins exact equality.
    """
    mesh, maps, lattice, strips, plane, images = _section_case(n_panels, n_chord, control, ground)
    for new_coords, old_coords, new_ground, old_ground in _panel_section_polygon_check(
            mesh, maps, lattice, strips, plane, images):
        np.testing.assert_array_equal(new_coords, old_coords)
        if old_ground is None:
            assert new_ground is None
        else:
            np.testing.assert_array_equal(new_ground[0], old_ground[0])
            assert new_ground[1] == old_ground[1]


def test_panel_section_polygons_cache():
    """The polygon cache serves a repeated call and misses an edited input."""
    mesh, maps, lattice, strips, plane, images = _section_case(4, 12, control=True, ground=True)
    # The lattice arrays of the cache are read-only: edit a private copy.
    lattice = copy.copy(lattice)
    lattice.chord_dir = lattice.chord_dir.copy()
    cache = {}
    first = panel3d._panel_section_polygons(mesh, maps, lattice, strips, plane, images, cache=cache)
    assert cache
    second = panel3d._panel_section_polygons(mesh, maps, lattice, strips, plane, images, cache=cache)
    for (a, _), (b, _) in zip(first, second):
        np.testing.assert_array_equal(a, b)
    assert all(not a.flags.writeable for a, _ in second)
    saved = lattice.chord_dir[strips[0]].copy()
    lattice.chord_dir[strips[0]] += np.array([0.0, 0.01, 0.0])
    try:
        edited = panel3d._panel_section_polygons(mesh, maps, lattice, strips, plane, images, cache=cache)
        assert not np.array_equal(edited[0][0], first[0][0])
    finally:
        lattice.chord_dir[strips[0]] = saved


def test_panel_section_lines_parity():
    """The section lines and curves equal the reference path values."""
    mesh, maps, lattice, strips, _, _ = _section_case(4, 12, control=True)
    slopes, zeros, moments, curves = panel3d._panel_section_lines(
        mesh, maps, lattice, strips, curves=True)
    with _reference_paths():
        ref_slopes, ref_zeros, ref_moments, ref_curves = panel3d._panel_section_lines(
            mesh, maps, lattice, strips, curves=True)
    np.testing.assert_allclose(slopes, ref_slopes, rtol=0, atol=0)
    np.testing.assert_allclose(zeros, ref_zeros, rtol=0, atol=0)
    np.testing.assert_allclose(moments, ref_moments, rtol=0, atol=0)
    angles = np.radians([-2.0, 0.0, 2.0, 5.0, 9.0])
    for curve, ref_curve in zip(curves, ref_curves):
        for angle in angles:
            assert curve.lift(angle) == ref_curve.lift(angle)
            assert curve.slope(angle) == ref_curve.slope(angle)


def test_morino_section_solution_is_shared(monkeypatch):
    """One Morino factorization per free-air polygon, not two."""
    calls = []
    original = panel3d._morino_section_solution

    def count(polygon, ground=None):
        calls.append((np.asarray(polygon).tobytes(), ground))
        return original(polygon, ground)

    monkeypatch.setattr(panel3d, "_morino_section_solution", count)
    mesh, maps, lattice, strips, _, _ = _section_case()
    _, _, _, curves = panel3d._panel_section_lines(mesh, maps, lattice, strips, curves=True)
    assert len(calls) == len({key for key, _ in calls})
    assert len(calls) == len({np.round(c.polygon, 12).tobytes() for c in curves})
    for _polygon, ground in calls:
        assert ground is None


def test_section_curve_key_is_exact(monkeypatch):
    """A lift curve belongs to the exact polygon bytes, not the rounded key."""
    base = airfoil("0012", n_points=41).coords
    near = base.copy()
    near[0, 0] += 1e-14
    assert np.round(base, 12).tobytes() == np.round(near, 12).tobytes()
    assert base.tobytes() != near.tobytes()
    polygons = [(base.copy(), None), (near.copy(), None), (base.copy(), None)]
    monkeypatch.setattr(panel3d, "_panel_section_polygons", lambda *args, **kwargs: polygons)
    calls = []
    original = panel3d._morino_section_solution

    def count(polygon, ground=None):
        calls.append(np.asarray(polygon).tobytes())
        return original(polygon, ground)

    monkeypatch.setattr(panel3d, "_morino_section_solution", count)
    _, _, _, curves = panel3d._panel_section_lines(None, None, None, None, curves=True)
    assert curves[0] is curves[2]
    assert curves[0] is not curves[1]
    assert calls == [base.tobytes(), near.tobytes()]


@pytest.mark.parametrize("height", [None, 0.5])
# 59 deg is near the 60 deg limit of the curve: it needs the last valid knot.
@pytest.mark.parametrize("angle_deg", [-4.0, 0.0, 3.5, 8.0, 14.0, 59.0])
def test_converged_section_curve_parity(height, angle_deg):
    """The batched reference knots equal the single-angle knots."""
    polygon = airfoil("2412", n_points=121).coords
    curve = panel3d._ConvergedSectionCurve(polygon, height)
    with _reference_paths():
        reference = panel3d._ConvergedSectionCurve(polygon, height)
        expected = reference.evaluate(np.radians(angle_deg))
    value = curve.evaluate(np.radians(angle_deg))
    assert value[0] == pytest.approx(expected[0], rel=KNOT_RTOL, abs=KNOT_ATOL)
    assert value[1] == pytest.approx(expected[1], rel=KNOT_RTOL, abs=KNOT_ATOL)


# ---------------------------------------------------------------------------
# Full workloads
# ---------------------------------------------------------------------------
def _workload_tab_single(backend="numpy"):
    wing, settings = _wing(), _panel_settings(backend=backend)
    return lambda: solve_viscous(wing, _condition(), settings, _linear_polar(), model="panel3d", tol=1e-8)


def _workload_linear_single(backend="numpy"):
    wing, settings = _wing(), _panel_settings(backend=backend)
    return lambda: solve_viscous(wing, _condition(), settings, LinearAirfoil(a0=5.0), model="panel3d", tol=1e-10)


def _workload_moment_only(backend="numpy"):
    wing, settings = _wing(), _panel_settings(backend=backend)
    return lambda: solve_viscous(wing, _condition(), settings, _linear_polar(), model="panel3d",
                                 decambering="moment_only")


def _workload_medium_tab(backend="numba"):
    wing, settings = _wing(), _panel_settings(8, 20, backend)
    return lambda: solve_viscous(wing, _condition(), settings, _linear_polar(), model="panel3d", tol=1e-8)


def _workload_medium_sweep3(backend="numba"):
    wing, settings = _wing(), _panel_settings(8, 20, backend)
    conditions = [FlightCondition(V_inf=30.0, alpha=np.radians(a)) for a in (2.0, 4.0, 6.0)]
    return lambda: solve_viscous(wing, conditions, settings, _linear_polar(), model="panel3d", tol=1e-8)


def _workload_v2_strip(backend="numba"):
    sharp = airfoil("0012", closed_te=True)
    wing = LiftingSurface(name="Wing", semi_span=4.0,
                          sections=[WingSection(y_frac=y, chord=1.0, shape=sharp) for y in (0, 1)])
    flow = FlightCondition(V_inf=1e6 * MU_SL, rho=1.0, alpha=np.radians(2.0))
    grid = SolverSettings(n_panels=3, n_chord=40, spacing="uniform", panel_backend=backend)
    return lambda: solve_viscous(wing, flow, grid, None, model="panel3d", coupling="v2_strip_ibl")


WORKLOADS = {
    "tab_single": _workload_tab_single,
    "linear_single": _workload_linear_single,
    "moment_only": _workload_moment_only,
    "medium_tab": _workload_medium_tab,
    "medium_sweep3": _workload_medium_sweep3,
    "v2_strip": _workload_v2_strip,
}

TOTALS = ("CL", "CDi", "CDp", "Cm", "CY", "Cl", "Cn", "AR", "e")
STRIP_LOADS = ("y", "Cl", "Cd_profile", "Cm_section", "alpha_eff")
DETAILS = ("alpha_eff", "delta", "cl_polar", "cl_section_converged", "cl_section_mesh",
           "cm_section_inviscid", "cm_section_pressure", "post_stall_strips",
           "outside_table_strips", "polar_gap_strips", "moment_applied", "delta_cm")


def _snapshot(out):
    results = out if isinstance(out, list) else [out]
    snap = []
    for result in results:
        details = result.details
        snap.append({
            "totals": {k: np.asarray(getattr(result.totals, k), dtype=float) for k in TOTALS},
            "converged": bool(result.converged),
            "trust": (result.totals.trust.rating, float(result.totals.trust.score),
                      tuple(map(str, result.totals.trust.warnings))),
            "iterations": getattr(result, "iterations", None),
            "spanwise": [{k: np.asarray(getattr(sw, k), dtype=float) for k in STRIP_LOADS
                          if getattr(sw, k, None) is not None} for sw in result.spanwise],
            "details": {k: details[k] for k in DETAILS if k in details},
            "viscous_iterations": details.get("viscous_iterations"),
            "strip_flags": list(map(str, details.get("strip_flags", []))),
        })
    return snap


def _assert_snapshot(new, old, name):
    assert len(new) == len(old), name
    for a, b in zip(new, old):
        assert a["converged"] == b["converged"], name
        assert a["iterations"] == b["iterations"], name
        assert a["viscous_iterations"] == b["viscous_iterations"], name
        assert a["strip_flags"] == b["strip_flags"], name
        assert a["trust"][0] == b["trust"][0], name
        assert a["trust"][2] == b["trust"][2], name
        assert a["trust"][1] == pytest.approx(b["trust"][1], rel=KNOT_RTOL, abs=KNOT_ATOL), name
        for key in a["totals"]:
            x, y = a["totals"][key], b["totals"][key]
            if np.isnan(x) or np.isnan(y):
                assert np.isnan(x) and np.isnan(y), (name, key)
            else:
                assert x == pytest.approx(y, rel=KNOT_RTOL, abs=KNOT_ATOL), (name, key)
        for j, (swa, swb) in enumerate(zip(a["spanwise"], b["spanwise"])):
            assert set(swa) == set(swb), name
            for key in swa:
                np.testing.assert_allclose(swa[key], swb[key], rtol=KNOT_RTOL, atol=KNOT_ATOL,
                                           err_msg=f"{name} strip {j} {key}")
        assert set(a["details"]) == set(b["details"]), name
        for key, value in a["details"].items():
            reference = b["details"][key]
            if isinstance(value, np.ndarray) and value.dtype != object:
                if value.dtype == bool:
                    np.testing.assert_array_equal(value, reference, err_msg=f"{name} {key}")
                else:
                    np.testing.assert_allclose(value, reference, rtol=KNOT_RTOL, atol=KNOT_ATOL,
                                               err_msg=f"{name} {key}")
            elif isinstance(value, (list, tuple)):
                assert list(value) == list(reference) or key == "strip_flags", (name, key)


@pytest.mark.parametrize("name", [
    pytest.param(name, marks=pytest.mark.slow) if name == "v2_strip" else name
    for name in sorted(WORKLOADS)
])
def test_workload_parity(name):
    """Each workload gives the same results through the reference path and the solver path."""
    workload = WORKLOADS[name]()
    workload()  # warm up the compiled kernels
    new = _snapshot(workload())
    with _reference_paths():
        old = _snapshot(workload())
    _assert_snapshot(new, old, name)


@pytest.mark.gpu
def test_workload_gpu_parity():
    """One workload on the GPU gives the same results through both paths."""
    torch = pytest.importorskip("torch")
    from ventorum import gpu

    if not gpu.has_kernels("panel3d"):
        pytest.skip(gpu.kernels_reason("panel3d"))
    if not torch.cuda.is_available():
        pytest.skip("A CUDA GPU is not available.")
    workload = _workload_tab_single("gpu")
    workload()
    new = _snapshot(workload())
    with _reference_paths():
        old = _snapshot(workload())
    _assert_snapshot(new, old, "tab_single_gpu")


def test_polygon_cache_reuse_and_invalidation(monkeypatch):
    """The polygon cache serves a repeated call and follows an edited input."""
    captured = {}
    original = alpha_correction._PanelCoupling.references

    def record(self, ground, uses_height, curves):
        captured["coupling"] = self
        return original(self, ground, uses_height, curves)

    monkeypatch.setattr(alpha_correction._PanelCoupling, "references", record)
    solve_viscous(_wing(), _condition(), _panel_settings(), _linear_polar(), model="panel3d", tol=1e-8)
    coupling = captured["coupling"]
    # The lattice arrays of the cache are read-only: use a private copy.
    coupling.lattice = copy.copy(coupling.lattice)
    coupling.lattice.qc_mid = coupling.lattice.qc_mid.copy()
    coupling.lattice.le_left = coupling.lattice.le_left.copy()
    cache = coupling._polygon_cache
    entries = len(cache)
    assert entries
    uses_height = np.zeros(len(coupling.strips), dtype=bool)
    first = coupling.references(None, uses_height, coupling.curves)
    second = coupling.references(None, uses_height, coupling.curves)
    assert len(cache) == entries  # the repeated call hits the cache
    assert all(a is b for a, b in zip(first, second))
    # Edit one input in place: the content key changes and the result follows.
    strip = coupling.strips[0]
    saved = coupling.lattice.le_left[strip].copy()
    coupling.lattice.le_left[strip] += np.array([0.01, 0.0, 0.0])
    try:
        edited = coupling.references(None, uses_height, coupling.curves)
        assert len(cache) > entries
        assert any(not np.array_equal(a.polygon, b.polygon) for a, b in zip(edited, second))
    finally:
        coupling.lattice.le_left[strip] = saved
    coupling.references(None, uses_height, coupling.curves)
    assert len(cache) == entries + 1
