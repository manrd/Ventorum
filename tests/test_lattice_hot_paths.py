"""Check the lattice work counts and the bits of the results."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero import vortex
from ventorum.aero.system import build_sources, panel_targets
from ventorum.core import trust
from ventorum.geometry.lattice import CROSS_SURFACE_CORE_FRACTION, build_lattice
from ventorum.solvers import core, lattice_base
from ventorum.solvers.factory import make_solver
from ventorum.utils import validation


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

    monkeypatch.setattr(core, "_vlm_rhs", record)
    st = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=4,
                           wake_alignment="body" if body else "freestream")
    angles = [-2.0, 5.0, 0.0, 5.0]
    results = vt.analyze_sweep(_aircraft(), angles, settings=st)
    assert sorted(calls) == sorted(np.radians(angles))
    _same(results[1], results[3])
    for r in results:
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


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["torch", "warp"])
def test_device_views_keep_the_selected_backend(monkeypatch, backend):
    """Check repeated solves and count backend selections for tensor arguments."""
    if not gpu.available() or (backend == "warp" and not gpu.warp_available()):
        pytest.skip("The selected GPU kernels are unavailable.")
    from ventorum.gpu import engine

    monkeypatch.setattr(gpu, "_device", "gpu")
    monkeypatch.setattr(gpu, "_kernels", backend)
    wing = _wing()
    st = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=4)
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
