"""Check the lattice work counts and the bits of the results."""

from __future__ import annotations

import math
import warnings
from copy import copy
from dataclasses import replace

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero import vortex
from ventorum.aero.system import build_sources, panel_targets
from ventorum.core import trust
from ventorum.geometry import lattice_cache
from ventorum.geometry.lattice import CROSS_SURFACE_CORE_FRACTION, build_lattice
from ventorum.solvers import core, lattice_base
from ventorum.solvers.factory import make_solver
from ventorum.utils import validation


def _share_copy(mesh, **updates):
    """Return a shallow lattice copy that shares ``geom_cache`` like the lattice cache."""
    cloned = copy(mesh)
    for name, value in updates.items():
        setattr(cloned, name, value)
    return cloned


def _wing():
    return vt.LiftingSurface("Wing", semi_span=4.0, sections=[
        vt.WingSection(y_frac=0.0, chord=1.0, airfoil=vt.LinearAirfoil(a0=5.9)),
        vt.WingSection(y_frac=1.0, chord=1.0, airfoil=vt.LinearAirfoil(a0=6.1, alpha_L0=-0.02)),
    ])


def _aircraft():
    tail = vt.LiftingSurface("Tail", semi_span=1.5, position=np.array([3.0, 0.0, 0.005]),
                             sections=[vt.WingSection(0.0, 0.6), vt.WingSection(1.0, 0.6)])
    return vt.Aircraft(surfaces=[_wing(), tail])


def _dense_warning(lat, direction):
    """Check all rays in the original block, side, panel and strip order."""
    source = lat.rc.reshape(-1, lat.n_chord).max(axis=1)
    groups = lat.strip_surface if lat.strip_core_group is None else lat.strip_core_group
    step = max(1, 65536 // lat.n_strips)
    for start in range(0, lat.n_panels, step):
        rows = slice(start, start + step)
        strips = lat.panel_strip[rows]
        other = groups[strips, None] != groups
        target = CROSS_SURFACE_CORE_FRACTION * lat.width[strips, None]
        radius2 = source**2 + other * target**2
        for origins in (lat.te_left, lat.te_right):
            delta = lat.cp[rows, None] - origins
            delta -= np.maximum(delta @ direction, 0.0)[..., None] * direction
            gap2 = np.einsum("ijk,ijk->ij", delta, delta)
            hit = gap2 < radius2
            if hit.any():
                i, j = np.unravel_index(hit.argmax(), hit.shape)
                return (
                    f"VLM wake ray from strip {j} passes within one core radius of control point "
                    f"{start + i}. The gap is {math.sqrt(gap2[i, j]):.4g} m and the core "
                    f"radius is {math.sqrt(radius2[i, j]):.4g} m. Check the loads on a second mesh."
                )
    return None


def test_wake_scan_keeps_the_first_hit_and_the_exact_gap():
    """Check different sheets, directions and blocks on one frozen lattice."""
    settings = vt.SolverSettings(n_panels=48, n_chord=4)
    lat = make_solver("vlm").build(_aircraft(), settings, vt.FlightCondition())
    assert lat.n_panels * lat.n_strips > 65536
    assert not lat.cp.flags.writeable
    hits = []
    for vector in ([1, 0, 0], [1, 0, 0.2], [1, -0.05, 0], [-1, 0, 0], [1, 0, 0]):
        direction = np.array(vector) / np.linalg.norm(vector)
        note = trust._wake_core_warning(lat, direction)
        assert note == _dense_warning(lat, direction)
        hits.append(note)
    assert hits[0] and hits[0] == hits[-1]
    assert hits[1] is None


def test_wake_core_strict_boundary_and_editable_points():
    """Check points at and on each side of the radius [m] after a mesh edit."""
    lat = build_lattice(vt.Aircraft(surfaces=[_wing()]), vt.SolverSettings(n_panels=8), n_chord=4)
    lat.strip_core_group = None
    d = np.array([1.0, 0.0, 0.0])
    radius = lat.rc[:lat.n_chord].max()
    for gap in (radius, np.nextafter(radius, 0.0), np.nextafter(radius, np.inf)):
        lat.cp[-1] = lat.te_left[0] + [1.0, 0.0, gap]
        note = trust._wake_core_warning(lat, d)
        assert note == _dense_warning(lat, d)
        assert (note is not None) == (gap < radius)


def test_wake_selection_stays_out_of_stored_history(monkeypatch):
    """Reuse frozen geometry without adding array records to stored histories."""
    settings = vt.SolverSettings(n_panels=11, n_chord=3)
    solver = make_solver("vlm")
    ac = _aircraft()
    lat = solver.build(ac, settings, vt.FlightCondition())
    keys = set(lat.geom_cache)
    original = trust._wake_core_rows
    calls = []

    def select(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(trust, "_wake_core_rows", select)
    for angle in (0.0, 0.1):
        other = solver.build(ac, settings, vt.FlightCondition(alpha=angle))
        direction = np.array([np.cos(angle), 0., np.sin(angle)])
        assert trust._wake_core_warning(other, direction) == _dense_warning(other, direction)
        assert set(other.geom_cache) == keys
    assert calls == [1]
    for angle in (0.1, 0.2):
        other = solver.build(ac, settings, vt.FlightCondition(beta=angle))
        direction = np.array([np.cos(angle), -np.sin(angle), 0.])
        assert trust._wake_core_warning(other, direction) == _dense_warning(other, direction)
        assert set(other.geom_cache) == keys
    assert calls == [1, 1]
    other.geom_cache = {}
    assert trust._wake_core_warning(other, direction) == _dense_warning(other, direction)
    assert other.geom_cache == {}
    assert calls == [1, 1, 1]


@pytest.mark.parametrize("sign", [1., -1.])
@pytest.mark.parametrize("editable", [False, True])
@pytest.mark.parametrize("field", ["panel_length", "width"])
def test_wake_selection_follows_core_size(sign, editable, field):
    """A smaller source core [m] must remove the hit with fixed control points."""
    st = vt.SolverSettings(n_panels=8, n_chord=4, spacing="uniform")
    lat = make_solver("vlm").build(vt.Aircraft(surfaces=[_wing()]), st, vt.FlightCondition())
    direction = np.array([sign, 0., 0.])
    points = lat.cp.copy()
    points[-1] = lat.te_left[0] + direction + [0., 0., 0.001]
    points.flags.writeable = False
    original = getattr(lat, field)
    lengths = original.copy()
    first = replace(lat, cp=points, geom_cache={}, **{field: lengths if editable else original})
    expected = _dense_warning(first, direction)
    assert expected is not None
    assert trust._wake_core_warning(first, direction) == expected
    lengths[:lat.n_chord if field == "panel_length" else 1] = 1e-5
    lengths.flags.writeable = editable
    changed = _share_copy(first, **{field: lengths})
    assert changed.geom_cache is first.geom_cache
    assert _dense_warning(changed, direction) is None
    assert trust._wake_core_warning(changed, direction) is None


def test_wake_selection_follows_the_core_radius_fraction(monkeypatch):
    """A changed source core fraction must not reuse the stored rows."""
    from ventorum.geometry import lattice as lattice_module

    st = vt.SolverSettings(n_panels=8, n_chord=4, spacing="uniform")
    lat = make_solver("vlm").build(vt.Aircraft(surfaces=[_wing()]), st, vt.FlightCondition())
    direction = np.array([1., 0., 0.])
    points = lat.cp.copy()
    points[-1] = lat.te_left[0] + direction + [0., 0., 0.001]
    points.flags.writeable = False
    first = replace(lat, cp=points, geom_cache={})
    expected = _dense_warning(first, direction)
    assert expected is not None
    assert trust._wake_core_warning(first, direction) == expected
    monkeypatch.setattr(lattice_module, "CORE_RADIUS_FRACTION", 1e-6)
    assert _dense_warning(first, direction) is None
    assert trust._wake_core_warning(first, direction) is None
    monkeypatch.undo()
    assert trust._wake_core_warning(first, direction) == expected


@pytest.mark.parametrize("name", ["CORE_RADIUS_FRACTION", "CROSS_SURFACE_CORE_FRACTION"])
@pytest.mark.parametrize("forward", [True, False])
def test_wake_selection_key_includes_the_core_fractions(monkeypatch, name, forward):
    """The stored rows must agree with a new selection after a constant changes."""
    from ventorum.geometry import lattice as lattice_module

    lat = make_solver("vlm").build(_aircraft(), vt.SolverSettings(n_panels=11, n_chord=3), vt.FlightCondition())
    groups = lat.strip_surface if lat.strip_core_group is None else lat.strip_core_group
    before = trust._wake_core_selection(lat, forward, groups)
    monkeypatch.setattr(lattice_module, name, 4.0 * getattr(lattice_module, name))
    after = trust._wake_core_selection(lat, forward, groups)
    fresh = trust._wake_core_rows(lat, forward, groups)
    for got, want in zip(after[:2], fresh[:2]):
        np.testing.assert_array_equal(got, want)
    assert not np.array_equal(after[0 if name == "CORE_RADIUS_FRACTION" else 1],
                              before[0 if name == "CORE_RADIUS_FRACTION" else 1])
    assert len(after[2]) == len(fresh[2])
    for (rows, side), (rows_ref, side_ref) in zip(after[2], fresh[2]):
        assert side == side_ref
        np.testing.assert_array_equal(rows, rows_ref)
    # The same constants reuse the stored rows.
    assert trust._wake_core_selection(lat, forward, groups) is after


@pytest.mark.parametrize("lateral", [0., 0.01])
def test_wake_selection_follows_both_edges_and_groups(lateral):
    """Check both ray origins and the target core when the sheet changes."""
    st = vt.SolverSettings(n_panels=8, n_chord=4, spacing="uniform")
    lat = make_solver("vlm").build(vt.Aircraft(surfaces=[_wing()]), st, vt.FlightCondition())
    lat = replace(lat, geom_cache={})
    direction = np.array([np.cos(lateral), np.sin(lateral), 0.])
    assert trust._wake_core_warning(lat, direction) is None
    for name in ("te_left", "te_right"):
        edge = getattr(lat, name).copy()
        edge[0] = lat.cp[-1] - direction - [0., 0., 0.001]
        edge.flags.writeable = False
        near = replace(lat, **{name: edge})
        expected = _dense_warning(near, direction)
        assert expected is not None
        assert trust._wake_core_warning(near, direction) == expected
        edge = edge.copy()
        edge[0] = lat.cp[-1] - direction - [0., 0., 0.01]
        edge.flags.writeable = False
        other = replace(lat, **{name: edge})
        assert trust._wake_core_warning(other, direction) is None
        groups = lat.strip_surface.copy()
        groups[-1] += 1
        groups.flags.writeable = False
        for grouped in (replace(other, strip_core_group=groups),
                        replace(other, strip_core_group=None, strip_surface=groups)):
            expected = _dense_warning(grouped, direction)
            assert expected is not None
            assert trust._wake_core_warning(grouped, direction) == expected
            strips = lat.panel_strip.copy()
            strips[-lat.n_chord:] = 0
            strips.flags.writeable = False
            same_sheet = replace(grouped, panel_strip=strips)
            assert _dense_warning(same_sheet, direction) is None
            assert trust._wake_core_warning(same_sheet, direction) is None
            assert trust._wake_core_warning(lat, direction) is None


def _wake_solver(monkeypatch, backend, report_condition=False):
    """Build a uniform wing and solve copies of its lattice at zero incidence [rad]."""
    if backend != "cpu":
        if not gpu.available() or (backend == "warp" and not gpu.warp_available()):
            pytest.skip("The selected GPU kernels are unavailable.")
        monkeypatch.setattr(gpu, "_device", "gpu")
        monkeypatch.setattr(gpu, "_kernels", backend)
    return _build_wake_solver(report_condition=report_condition)


def _build_wake_solver(report_condition=False):
    """Build a uniform wing and solve copies of its lattice at zero incidence [rad]."""
    lattice_cache.clear()
    solver = make_solver("vlm")
    ac = vt.Aircraft(surfaces=[vt.LiftingSurface("Wing", semi_span=4., sections=[
        vt.WingSection(0., 1.), vt.WingSection(1., 1.)])])
    ac.compute_reference_values()
    st = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=4, spacing="uniform",
                           report_condition=report_condition)
    flow = vt.FlightCondition(alpha=0.)
    lat = solver.build(ac, st, flow)

    def solve(mesh):
        return solver.solve_lattice(mesh, flow, st, ac.S_ref, ac.b_ref, ac.c_ref,
                                    ref_point=ac.moment_reference())

    return lat, solve, lambda: vt.analyze(ac, flow, st)


def _check_wake_result(result, mesh, solve, backend, hit):
    """Compare the wake note with the full scan and the solve with an empty cache."""
    if backend != "cpu":
        assert result.details["dispatch"]["backends"]["loads"] == backend
    note = _dense_warning(mesh, result.details["wake_dir"])
    assert (note is not None) == hit
    assert [m for m in result.details["notes"] if "VLM wake ray" in m] == ([] if note is None else [note])
    fresh = solve(replace(mesh, geom_cache={}))
    # The span efficiency is undefined at zero lift.
    np.testing.assert_equal(result.totals.to_dict(), fresh.totals.to_dict())
    np.testing.assert_array_equal(result.details["gamma"], fresh.details["gamma"])
    assert result.details["notes"] == fresh.details["notes"]
    assert result.totals.trust == fresh.totals.trust


@pytest.mark.parametrize("edited_first", [False, True])
@pytest.mark.parametrize("backend", ["cpu", pytest.param("torch", marks=pytest.mark.gpu),
                                     pytest.param("warp", marks=pytest.mark.gpu)])
def test_wake_note_on_shared_lattice_copies(monkeypatch, backend, edited_first):
    """An edit to a frozen copy must affect only the solve that uses it."""
    lat, solve, analyze = _wake_solver(monkeypatch, backend)
    offset = np.array([1., 0., 0.001])
    if edited_first:
        edge = lat.te_left.copy()
        edge[0] = lat.cp[-1] - offset
        edge.flags.writeable = False
        edited = _share_copy(lat, te_left=edge)
    else:
        points = lat.cp.copy()
        points[-1] = lat.te_left[0] + offset
        points.flags.writeable = False
        edited = _share_copy(lat, cp=points)
    assert edited.geom_cache is lat.geom_cache

    if edited_first:
        changed = solve(edited)
        normal = analyze()
    else:
        normal = analyze()
        lat.geom_cache.clear()
        changed = solve(edited)
    assert normal.details["lattice"].geom_cache is lat.geom_cache
    for result, mesh in ((normal, lat), (changed, edited)):
        _check_wake_result(result, mesh, solve, backend, mesh is edited)


@pytest.mark.parametrize("edit", ["cp", "panel_length", "refreeze"])
@pytest.mark.parametrize("backend, precision", [
    ("cpu", "float64"),
    pytest.param("torch", "float32", marks=pytest.mark.gpu),
    pytest.param("torch", "float64", marks=pytest.mark.gpu),
    pytest.param("warp", "float32", marks=pytest.mark.gpu),
    pytest.param("warp", "float64", marks=pytest.mark.gpu),
])
def test_wake_note_after_buffer_edit(monkeypatch, backend, precision, edit):
    """A read-only view can change when the owner edits its storage."""
    monkeypatch.setattr(gpu, "_precision", precision)
    lat, solve, _ = _wake_solver(monkeypatch, backend)
    points = lat.cp.copy()
    near = lat.te_left[0] + [1., 0., 0.001]
    lengths = lat.panel_length.copy()
    if edit == "panel_length":
        points[-1] = near
    mesh = _share_copy(lat, cp=points if edit == "refreeze" else points.view(), panel_length=lengths.view())
    mesh.cp.flags.writeable = False
    mesh.panel_length.flags.writeable = False

    def check(hit):
        mesh.geom_cache.clear()
        current = _share_copy(mesh)
        assert current.geom_cache is lat.geom_cache
        result = solve(current)
        if backend != "cpu":
            assert result.details["dispatch"]["precision"] == precision
        _check_wake_result(result, current, solve, backend, hit)

    check(edit == "panel_length")
    if edit == "panel_length":
        lengths[:lat.n_chord] = 1e-5
    elif edit == "refreeze":
        points.flags.writeable = True
        points[-1] = near
        check(True)
        points.flags.writeable = False
    else:
        points[-1] = near
    check(edit != "panel_length")


def test_ill_conditioned_wake_warning_after_buffer_edit(monkeypatch):
    """Keep both trust warnings when a point moves inside the wake core."""
    lat, solve, _ = _build_wake_solver(report_condition=True)
    points = lat.cp.copy()
    points[-3] = points[-2] + [1e-12, 0., 0.]
    mesh = replace(lat, cp=points.view())
    mesh.cp.flags.writeable = False
    for hit in (False, True):
        if hit:
            points[-1] = lat.te_left[0] + [1., 0., 0.001]
            mesh.geom_cache.clear()
        result = solve(mesh)
        score = result.totals.trust
        assert score.rating == "UNRELIABLE"
        assert any("Ill-conditioned system matrix" in m for m in score.warnings)
        assert len(score.warnings) == (2 if hit else 1)
        assert [m for m in score.warnings if "VLM wake ray" in m] == [
            m for m in result.details["notes"] if "VLM wake ray" in m
        ]
        _check_wake_result(result, mesh, solve, "cpu", hit)


@pytest.mark.parametrize("sign", [1., -1.])
def test_wake_rows_use_the_current_edges_and_groups(monkeypatch, sign):
    """Reuse the selection for equal arrays even if the first copy changes later."""
    lat, _, _ = _build_wake_solver()
    direction = np.array([sign, 0., 0.])
    points = lat.cp.copy()
    points[-1] = lat.te_left[0] + direction + [0., 0., 0.01]
    edge = lat.te_left.copy()
    groups = lat.strip_surface.copy()
    groups[-1] += 1
    first = _share_copy(lat, cp=points, te_left=edge.view(), strip_core_group=groups.view())
    second = _share_copy(first, te_left=edge.copy(), strip_core_group=groups.copy())
    for mesh in (first, second):
        mesh.cp.flags.writeable = False
        mesh.te_left.flags.writeable = False
        mesh.strip_core_group.flags.writeable = False
    expected = _dense_warning(first, direction)
    assert expected is not None
    assert trust._wake_core_warning(first, direction) == expected
    edge[0, 2] += 1.
    groups[-1] = groups[0]
    assert _dense_warning(first, direction) is None

    def unexpected(*args):
        pytest.fail("Equal geometry must reuse the wake rows.")

    monkeypatch.setattr(trust, "_wake_core_rows", unexpected)
    assert trust._wake_core_warning(second, direction) == expected


def test_upstream_wing_needs_no_ray_projection(monkeypatch):
    """All control points are ahead of the wake by more than one core radius."""
    lat = make_solver("vlm").build(vt.Aircraft(surfaces=[_wing()]), vt.SolverSettings(n_panels=12),
                                   vt.FlightCondition())
    original = np.einsum
    calls = []

    def record(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(np, "einsum", record)
    for angle in np.radians([0.0, 7.0, -5.0]):
        assert trust._wake_core_warning(lat, np.array([np.cos(angle), 0., np.sin(angle)])) is None
    assert calls == []


def _same(a, b):
    assert a.totals.to_dict() == b.totals.to_dict()
    assert a.totals.trust == b.totals.trust
    assert a.details["notes"] == b.details["notes"]
    assert a.converged == b.converged
    assert a.residual_history == b.residual_history
    np.testing.assert_array_equal(a.details["gamma"], b.details["gamma"])
    for sa, sb in zip(a.spanwise, b.spanwise, strict=True):
        for name in ("Cl", "Cd_i", "alpha_eff", "alpha_i", "local_lift", "Cd_profile", "Cm_section"):
            np.testing.assert_array_equal(getattr(sa, name), getattr(sb, name))


def test_single_validation_and_warning_order(monkeypatch):
    """The single solve checks its flight condition once and keeps the Mach warning."""
    original = validation.check_flight_condition_values
    calls = []

    def check(condition):
        calls.append(condition)
        original(condition)

    monkeypatch.setattr(lattice_base, "check_flight_condition_values", check)
    monkeypatch.setattr(validation, "check_flight_condition_values", check)
    flow = vt.FlightCondition(V_inf=120.0, alpha=0.07)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = vt.analyze(_wing(), flow, solver="linear", n_panels=8)
    assert calls == [flow]
    assert not validation.condition_is_checked(flow)
    assert len([w for w in caught if "above the incompressible limit" in str(w.message)]) == 1
    assert any("Mach" in note for note in result.totals.trust.warnings)


@pytest.mark.parametrize("body", [False, True])
def test_vlm_batch_uses_each_rhs_once(monkeypatch, body):
    """Keep each right-hand side when the matrix is shared or different."""
    original = core._vlm_rhs
    calls = []

    def record(*args):
        calls.append(args[2].alpha)
        return original(*args)

    st = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=4,
                           wake_alignment="body" if body else "freestream")
    angles = [-2.0, 5.0, 0.0, 5.0]
    singles = [vt.analyze(_aircraft(), alpha_deg=a, settings=st) for a in angles]
    monkeypatch.setattr(core, "_vlm_rhs", record)
    results = vt.analyze_sweep(_aircraft(), angles, settings=st)
    assert sorted(calls) == sorted(np.radians(angles))
    _same(results[1], results[3])
    for r, single in zip(results, singles, strict=True):
        # A shared matrix uses one factorisation with several right-hand sides.
        gamma = single.details["gamma"]
        np.testing.assert_allclose(r.details["gamma"], gamma, rtol=0., atol=1e-12 * np.max(np.abs(gamma)))
        for name in ("CL", "CDi", "Cm"):
            assert getattr(r.totals, name) == pytest.approx(getattr(single.totals, name), rel=1e-12, abs=1e-14)
        assert r.details["notes"] == single.details["notes"]
        assert r.totals.trust.warnings == single.totals.trust.warnings
        expected = _dense_warning(r.details["lattice"], r.details["wake_dir"])
        assert [m for m in r.details["notes"] if "VLM wake ray" in m] == ([] if expected is None else [expected])


@pytest.mark.parametrize("use_symmetry", [True, False])
def test_weissinger_force_batch_keeps_single_case_bits(monkeypatch, use_symmetry):
    """Pack the common physical horseshoes once for the whole free-air batch."""
    monkeypatch.setattr(vortex, "_kernel_backend", "numba")
    wing = _wing()
    st = vt.SolverSettings(solver_type="linear", n_panels=8, use_symmetry=use_symmetry)
    angles = [-2., 0., 4., 8.]
    expected = [vt.analyze(wing, alpha_deg=a, settings=st) for a in angles]
    original = vortex._nb.pack_sources
    sizes = []

    def pack(hs):
        sizes.append(hs.n)
        return original(hs)

    monkeypatch.setattr(vortex._nb, "pack_sources", pack)
    results = vt.analyze_sweep(wing, angles, settings=st)
    assert sizes.count(results[0].details["lattice"].n_panels) == 1
    for r, single in zip(results, expected, strict=True):
        _same(r, single)


def test_wake_pair_reuse_keeps_each_direction(monkeypatch):
    """Reuse geometry only. Include a change from uniform to different rays."""
    monkeypatch.setattr(vortex, "_kernel_backend", "numba")
    lat = build_lattice(_aircraft(), vt.SolverSettings(n_panels=6), n_chord=4)
    umap = core._unknown_map(lat, vt.FlightCondition(), None, True)
    up = umap.unknown_panels
    points, normals, targets = lat.cp[up], lat.normal_bc[up], panel_targets(lat, up)
    gamma = np.linspace(-1., 1., umap.n)
    cache = {}

    def evaluate(src, store):
        A = vortex.influence_matrix(points, normals, src, umap.n, targets, store, "matrix")
        v = vortex.induced_velocity(points, src, gamma, targets, store, "velocity")
        return A, v

    calls = []
    original = vortex._wake_pair_groups

    def record(src):
        calls.append(src.n)
        return original(src)

    for i, angle in enumerate((0., 0.1, -0.2, 0.3)):
        src = build_sources(lat, np.array([np.cos(angle), 0., np.sin(angle)]), umap)
        if i == 2:
            src.wake_dir[1] = [1., 0., 0.]
        expected = evaluate(src, {})
        with monkeypatch.context() as patch:
            patch.setattr(vortex, "_wake_pair_groups", record)
            calls.clear()
            actual = evaluate(src, cache)
            if i == 1:
                assert calls == []
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(a, b)


def test_linear_polars_keep_the_nonlinear_history(monkeypatch):
    """Compare the vector lift law with the general strip groups."""
    wing = _wing()
    st = vt.SolverSettings(solver_type="nonlinear", n_panels=12)
    flow = vt.FlightCondition(alpha=0.12)
    with monkeypatch.context() as patch:
        calls = []
        original_cl = core.section_cl

        def lift(af, alpha):
            calls.append(alpha.size)
            return original_cl(af, alpha)

        patch.setattr(core, "section_cl", lift)
        result = vt.analyze(wing, flow, st)
        assert result.iterations > 0
        assert 1 not in calls

    class Section(vt.LinearAirfoil):
        """Use the same lift law through the general section interface."""

    original = core.llt_strip_groups

    def groups(lat, umap):
        return [(Section(a0=af.a0, alpha_L0=af.alpha_L0), idx) for af, idx in original(lat, umap)]

    monkeypatch.setattr(core, "llt_strip_groups", groups)
    _same(result, vt.analyze(wing, flow, st))


def _gpu_reference(wing, settings):
    """Solve the full system with the independent PyTorch model on the GPU."""
    import torch

    from ventorum.sensitivity import adjoint

    ac = vt.Aircraft(surfaces=[wing])
    ac.compute_reference_values()
    flow = vt.FlightCondition(V_inf=50., alpha=np.radians(4.))
    lat = make_solver("vlm").build(ac, settings, flow)
    model, base = adjoint.build_reference(ac, flow, settings, lat, "body", "cuda", "float64", symmetric=False)
    inputs = adjoint.make_input_tensors(model, base, (), "cuda", "float64")
    with torch.no_grad():
        zero = torch.zeros(lat.n_panels, device="cuda", dtype=torch.float64)
        _, matrix, rhs = model.forward(inputs, zero, system_only=True)
        gamma = torch.linalg.solve(matrix, rhs)
        outputs, _, _ = model.forward(inputs, gamma)
    return outputs


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("backend", ["torch", "warp"])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_device_views_keep_the_selected_backend(monkeypatch, backend, precision):
    """Compare the GPU loads with the reference model and count backend selections."""
    if not gpu.available() or (backend == "warp" and not gpu.warp_available()):
        pytest.skip("The selected GPU kernels are unavailable.")
    from ventorum.gpu import engine

    monkeypatch.setattr(gpu, "_device", "gpu")
    monkeypatch.setattr(gpu, "_kernels", backend)
    monkeypatch.setattr(gpu, "_precision", precision)
    wing = _wing()
    st = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=4)
    expected = _gpu_reference(wing, st)
    reference = vt.analyze(wing, alpha_deg=4., settings=st)
    assert reference.details["dispatch"]["backends"]["loads"] == backend
    original = engine.backend
    calls = []

    def select():
        calls.append(1)
        return original()

    monkeypatch.setattr(engine, "backend", select)
    result = vt.analyze(wing, alpha_deg=4., settings=st)
    _same(result, reference)
    assert len(calls) < 10
    tol = 1e-5 if precision == "float32" else 1e-12
    for name in ("CL", "CDi", "Cm"):
        assert getattr(result.totals, name) == pytest.approx(expected[name].item(), rel=tol, abs=1e-14)
