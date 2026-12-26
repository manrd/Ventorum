"""Physical wake nodes of the vortex-lattice Trefftz plane."""

from copy import copy
from dataclasses import replace

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu
from ventorum.aero import vortex
from ventorum.aero.loads import _trefftz_core_data, trefftz_induced_drag
from ventorum.aero.system import make_ground_plane
from ventorum.bodies import SlenderBody
from ventorum.geometry import lattice_cache
from ventorum.geometry.lattice import CORE_RADIUS_FRACTION, CROSS_SURFACE_CORE_FRACTION, build_lattice
from ventorum.reference import wing_sections_elliptic
from ventorum.solvers.factory import make_solver

AXIS = np.array([1.0, 0.0, 0.0])


@pytest.fixture(autouse=True)
def _restore_settings():
    device, precision = gpu.get_device(), gpu._precision
    backend, kernels = vortex._kernel_backend, gpu.get_kernel_backend()
    gpu.set_device("cpu")
    gpu.set_precision("float64")
    vortex.set_kernel_backend("numpy")
    yield
    vortex.set_kernel_backend(backend)
    gpu.set_kernel_backend(kernels)
    gpu.set_device(device)
    gpu.set_precision(precision)


def _wing(name="wing", span=3.0, n=8, **kwargs):
    return vt.LiftingSurface(name=name, semi_span=span, n_panels=n,
                             sections=[vt.WingSection(0.0, 1.0), vt.WingSection(1.0, 1.0)], **kwargs)


def _lattice(*surfaces, spacing="cosine"):
    settings = vt.SolverSettings(solver_type="vlm", spacing=spacing, proportional_panels=False)
    return build_lattice(vt.Aircraft(surfaces=list(surfaces)), settings, n_chord=2)


def _close(actual, reference, tol=1e-12):
    scale = np.max(np.abs(reference))
    assert np.max(np.abs(actual - reference)) <= max(1e-14, tol * scale)


def _strip_wash(lat, gamma):
    """Return the old strip-core wash [m/s] on a planar wing for circulation [m^2/s]."""
    left, right = lat.te_left[:, 1], lat.te_right[:, 1]
    y = left + lat.cp_frac * (right - left)
    rc = CORE_RADIUS_FRACTION * lat.width

    def wash(end):
        dy = y[:, None] - end
        return (dy / (dy**2 + rc**2)) @ gamma / (2.0 * np.pi)

    return wash(right) - wash(left)


@pytest.mark.parametrize("images", [False, True])
def test_constant_sheet_has_only_two_tip_vortices(images):
    """Equal circulation cancels at every internal node, also on the reflected sheet."""
    lat = _lattice(_wing(n=40))
    n = lat.n_strips
    gamma = np.ones(n)
    height = 0.6
    ground = make_ground_plane(lat, height, 0.0) if images else None
    _, wash, _ = trefftz_induced_drag(lat, gamma, AXIS, 1.0, ground)
    cores = _trefftz_core_data(lat, images)[0].reshape(-1, n)
    assert np.array_equal(cores[0, :-1], cores[1, 1:])
    assert np.array_equal(cores[0], cores[1, ::-1])
    assert np.array_equal(cores[0, :-1], (CORE_RADIUS_FRACTION * np.minimum(lat.width[:-1], lat.width[1:]))**2)
    if images:
        assert np.array_equal(cores[2:], cores[:2])
    y = lat.te_left[:, 1] + lat.cp_frac * (lat.te_right[:, 1] - lat.te_left[:, 1])
    ref = np.zeros(n)
    for j, sign, tip in [(0, -1, lat.te_left[0, 1]), (-1, 1, lat.te_right[-1, 1])]:
        dy = y - tip
        den = dy**2 + (CORE_RADIUS_FRACTION * lat.width[j])**2
        ref += sign * dy / (2 * np.pi * den)
        if images:
            ref -= sign * dy / (2 * np.pi * (den + (2 * height)**2))
    _close(wash, ref)
    assert np.max(np.abs(_strip_wash(lat, gamma) - ref)) > 1e-4


@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("plain", [False, True])
def test_replaced_trailing_edge_uses_its_own_wake_cores(warm, plain):
    """Move one end along x [m]. Its projection stays at the old node."""
    lat = _lattice(_wing())
    n = lat.n_strips
    i = n - 2
    assert lat.width[i] > lat.width[i + 1]
    if warm:
        _trefftz_core_data(lat, True, right_only=True)
    right = lat.te_right.copy()
    right[i, 0] += 0.1
    cache = dict(lat.geom_cache) if plain else lat.geom_cache
    moved = replace(lat, te_right=right, geom_cache=cache)

    half = _trefftz_core_data(moved, True, right_only=True)
    full = _trefftz_core_data(moved, True)
    original = _trefftz_core_data(lat, True)[0].reshape(4, n)
    assert original[0, i] == original[1, i + 1] == (CORE_RADIUS_FRACTION * lat.width[i + 1])**2
    expected = original.copy()
    expected[::2, i] = (CORE_RADIUS_FRACTION * lat.width[i])**2
    assert np.array_equal(full[0].reshape(4, n), expected)
    assert half[0] is full[0]
    assert _trefftz_core_data(moved, True, right_only=True) is half


def test_replacement_discards_both_device_lattices():
    """Only shallow copies of the same geometry share the device data."""
    lat = _lattice(_wing())
    keys = [("gpu_lattice", "cuda", "float64", "warp"), ("gpu_lattice_mach", "cuda", "float32", "torch")]
    lat.geom_cache.update({key: object() for key in keys})
    lat.geom_cache["body_model"] = object()
    right = lat.te_right.copy()
    right[-2, 0] += 0.1
    moved = replace(lat, te_right=right)
    assert copy(lat).geom_cache is lat.geom_cache
    assert all(key in lat.geom_cache and key not in moved.geom_cache for key in keys)
    assert moved.geom_cache["body_model"] is lat.geom_cache["body_model"]


def _check_drag(result, reference):
    assert result.totals.CDi == reference.totals.CDi
    assert result.totals.e == reference.totals.e
    for actual, expected in zip(result.spanwise, reference.spanwise, strict=True):
        assert np.array_equal(actual.Cd_i, expected.Cd_i)


@pytest.mark.parametrize("with_body", [False, True])
def test_wing_drag_is_independent_of_cache_state(with_body):
    """A prior wing solve must not change the wake of a wing with or without a closed body."""
    wing = vt.Aircraft(surfaces=[_wing()])
    sizes = [0.0, 0.4, 0.4, 0.0]
    body = SlenderBody(x=[-4, -1, 6, 9], width=sizes, height=sizes)
    aircraft = replace(wing, bodies=[body]) if with_body else wing
    st = vt.SolverSettings(solver_type="vlm", n_chord=3, spacing="cosine", wake_alignment="body")
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0))
    lattice_cache.clear()
    cold = vt.analyze(aircraft, cond, st)
    lattice_cache.clear()
    clean = vt.analyze(wing, cond, st)
    warm = vt.analyze(aircraft, cond, st)
    _check_drag(cold, warm)
    _check_drag(warm, clean)


def test_plain_cache_uses_the_panel_node_tolerance(monkeypatch):
    """Use the same relative tolerance [-] for both Trefftz operators."""
    from ventorum.panel3d import post

    lat = _lattice(_wing())
    i = lat.n_strips - 2
    gap = 2 * post.TREFFTZ_NODE_TOLERANCE * np.ptp(lat.te_right[:, 1])
    lat.te_right[i, 0] += gap
    lat.geom_cache = {}
    assert _trefftz_core_data(lat, False)[0][i] == (CORE_RADIUS_FRACTION * lat.width[i])**2
    monkeypatch.setattr(post, "TREFFTZ_NODE_TOLERANCE", 4 * post.TREFFTZ_NODE_TOLERANCE)
    lat.geom_cache = {}
    assert _trefftz_core_data(lat, False)[0][i] == (CORE_RADIUS_FRACTION * lat.width[i + 1])**2


def test_lifting_line_keeps_one_core_per_strip():
    """Both ends and their images use the width [m] of their own strip."""
    st = vt.SolverSettings(solver_type="linear", spacing="cosine")
    lat = build_lattice(vt.Aircraft(surfaces=[_wing()]), st, collocation="llt")
    assert np.ptp(lat.width) > 0
    rc2 = _trefftz_core_data(lat, True)[0]
    assert np.array_equal(rc2, np.tile((CORE_RADIUS_FRACTION * lat.width)**2, 4))


def test_joined_surfaces_share_a_node_but_crossing_projections_do_not():
    """A split wing joins at its common edge. A downstream wing keeps its own wake."""
    inner = _wing(is_symmetric=False, n=4)
    outer = _wing("outer", 1.0, n=6, is_symmetric=False, position=np.array([0.0, 3.0, 0.0]))
    aft = _wing("aft", 1.0, n=10, is_symmetric=False, position=np.array([4.0, 3.0, 0.0]))
    lat = _lattice(inner, outer, aft)
    r2, _, group, _, _ = _trefftz_core_data(lat, False)
    right, left = np.split(r2, 2)
    i, j = (s.strips.start for s in lat.surfaces[1:])
    assert group[i - 1] == group[i] != group[j]
    assert np.array_equal(lat.te_right[i - 1], lat.te_left[i])
    assert np.array_equal(lat.te_left[i, 1:], lat.te_left[j, 1:])
    assert right[i - 1] == left[i] == (CORE_RADIUS_FRACTION * lat.width[i])**2
    assert left[j] == (CORE_RADIUS_FRACTION * lat.width[j])**2 != left[i]


def test_unjoined_surfaces_keep_separate_cores_at_a_common_point():
    """The two trailing edges meet at a point. The chord lines have an angle of 30 deg, so the edges do not join."""
    inner = _wing(is_symmetric=False, n=4)

    def tip(position):
        return vt.LiftingSurface(name="tip", semi_span=1.0, is_symmetric=False, n_panels=6,
                                 position=np.array(position), incidence=np.radians(30.0),
                                 sections=[vt.WingSection(0.0, 0.5), vt.WingSection(1.0, 0.5)])

    first = _lattice(inner, tip([0.5, 3.0, 0.0]))
    lat = _lattice(inner, tip([0.5, 3.0, 0.0] + first.te_right[3] - first.te_left[4]))
    lat.te_left[4] = lat.te_right[3]
    rc2, _, group, _, _ = _trefftz_core_data(lat, False)
    right, left = np.split(rc2, 2)
    assert group[3] != group[4]
    assert np.array_equal(lat.te_right[3], lat.te_left[4])
    assert right[3] == (CORE_RADIUS_FRACTION * lat.width[3])**2
    assert left[4] == (CORE_RADIUS_FRACTION * lat.width[4])**2 != right[3]


def test_uniform_spacing_preserves_strip_wash():
    """A nonconstant circulation also gives the previous uniform-mesh wash [m/s]."""
    lat = _lattice(_wing(n=13), spacing="uniform")
    gamma = np.linspace(-0.4, 1.5, lat.n_strips)
    _, wash, _ = trefftz_induced_drag(lat, gamma, AXIS, 1.0)
    _close(wash, _strip_wash(lat, gamma))


def test_joined_node_survives_small_incidence_changes():
    """A perturbation within both cores preserves the wake connection of joined edges."""
    for angle in (0.0, -1e-5, 1e-5):
        inner = _wing(is_symmetric=False, n=4)
        outer = _wing("outer", 1.0, n=6, is_symmetric=False, position=np.array([0.0, 3.0, 0.0]),
                      incidence=angle)
        lat = _lattice(inner, outer)
        rc2, _, group, _, _ = _trefftz_core_data(lat, False)
        right, left = np.split(rc2, 2)
        assert group[3] == group[4]
        assert right[3] == left[4] == (CORE_RADIUS_FRACTION * lat.width[4])**2


def test_biplane_interaction_from_the_two_tip_vortices():
    """Biot-Savart wash [m/s] on the upper wing from a constant lower sheet of strength 1 m^2/s."""
    gap = 0.75
    lat = _lattice(_wing(), _wing("upper", n=6, position=np.array([0.0, 0.0, gap])))
    upper = lat.surfaces[1].strips
    gamma = np.ones(lat.n_strips)
    gamma[upper] = 0.0
    _, wash, _ = trefftz_induced_drag(lat, gamma, AXIS, 1.0)
    y = lat.te_left[upper, 1] + lat.cp_frac[upper] * lat.width[upper]
    h2 = gap**2 + (CROSS_SURFACE_CORE_FRACTION * lat.width[upper])**2
    h2 += (CORE_RADIUS_FRACTION * lat.width[0])**2
    ref = ((y - 3.0) / ((y - 3.0)**2 + h2) - (y + 3.0) / ((y + 3.0)**2 + h2)) / (2 * np.pi)
    _close(wash[upper], ref)


def test_elliptic_wing_efficiency_converges_on_cosine_mesh():
    """Compare with Lanchester–Prandtl lifting-line theory at the same circulation."""
    wing = vt.LiftingSurface(semi_span=0.5, sections=wing_sections_elliptic(4 / (8 * np.pi)))
    errors = []
    for n in (10, 20, 40):
        st = vt.SolverSettings(solver_type="vlm", n_panels=n, n_chord=4, spacing="cosine", wake_alignment="body")
        result = vt.analyze(wing, alpha_deg=2.0, settings=st)
        lat = result.details["lattice"]
        gamma = result.details["gamma"].reshape(lat.n_strips, -1).sum(axis=1)
        _, wash, _ = trefftz_induced_drag(lat, gamma, AXIS, 1.0)
        old = _strip_wash(lat, gamma)
        e = result.totals.e
        old_e = e * ((wash * lat.width) @ gamma) / ((old * lat.width) @ gamma)
        errors.append(abs(e - 1))
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < abs(old_e - 1)


def _case():
    lat = _lattice(_wing(), _wing("tail", 1.0, n=4, position=np.array([3.0, 0.0, 0.2])))
    gamma = np.linspace(0.3, 1.7, lat.n_strips)
    ground = make_ground_plane(lat, 0.45, 0.0)
    return lat, gamma, ground


@pytest.mark.parametrize("backend", ["numba", "cython", "torch", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_wake_backend_parity(backend, monkeypatch):
    if backend == "cython":
        pytest.importorskip("ventorum.aero.vortex_cython")
    if backend in ("torch", "cuda"):
        torch = pytest.importorskip("torch")
        if backend == "cuda" and not torch.cuda.is_available():
            pytest.skip("CUDA is unavailable.")
        monkeypatch.setenv("VENTORUM_TORCH_DEVICE", "cuda" if backend == "cuda" else "cpu")
        backend = "torch"
    lat, gamma, ground = _case()
    _, ref, _ = trefftz_induced_drag(lat, gamma, AXIS, 1.0, ground)
    vortex.set_kernel_backend(backend)
    _, got, _ = trefftz_induced_drag(lat, gamma, AXIS, 1.0, ground)
    _close(got, ref)


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["warp", "torch"])
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_gpu_wake_parity(backend, precision):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or (backend == "warp" and not gpu.warp_available()):
        pytest.skip("The requested GPU backend is unavailable.")
    from ventorum.gpu import engine

    gpu.set_kernel_backend(backend)
    lat, gamma, ground = _case()
    dl = engine.DeviceLattice(lat, precision)
    for symmetric, plane in [(False, ground), (True, None)]:
        strength = gamma + gamma[lat.strip_mirror] if symmetric else gamma
        _, ref, _ = trefftz_induced_drag(lat, strength, AXIS, 1.0, plane)
        got, _ = engine.trefftz(dl, lat, torch.as_tensor(strength[None], device="cuda"),
                                torch.as_tensor(AXIS[None], device="cuda"), [plane], symmetric=symmetric)
        _close(got[0].cpu().numpy(), ref, 1e-12 if precision == "float64" else 1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["warp", "torch"])
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("original_first", [True, False])
def test_gpu_replaced_trailing_edge_matches_fresh_solves(backend, precision, original_first):
    """Check both solve orders after the original lattice has device data."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or (backend == "warp" and not gpu.warp_available()):
        pytest.skip("The requested GPU backend is unavailable.")
    from ventorum.gpu import engine

    gpu.set_device("gpu")
    gpu.set_kernel_backend(backend)
    gpu.set_precision(precision)
    solver = make_solver("vlm")
    ac = vt.Aircraft(surfaces=[_wing()])
    ac.compute_reference_values()
    st = vt.SolverSettings(solver_type="vlm", n_chord=3, spacing="cosine", wake_alignment="body",
                           use_symmetry=False)
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(4.0))

    def solve(lattice):
        result = solver.solve_lattice(lattice, cond, st, ac.S_ref, ac.b_ref, ac.c_ref)
        dispatch = result.details["dispatch"]
        assert dispatch["device"] == "gpu"
        assert dispatch["precision"] == precision
        assert dispatch["backends"]["trefftz"] == backend
        return result

    lat = build_lattice(ac, st, n_chord=st.n_chord)
    device = engine.device_lattice(lat, precision)
    if original_first:
        original = solve(lat)
    right = lat.te_right.copy()
    right[-2, 0] += 0.1
    moved = replace(lat, te_right=right)
    changed = solve(moved)
    if not original_first:
        original = solve(lat)
    _check_drag(original, solve(replace(lat, geom_cache={})))
    _check_drag(changed, solve(replace(moved, geom_cache={})))
    assert original.totals.CDi != changed.totals.CDi
    assert engine.device_lattice(lat, precision) is device
    assert engine.device_lattice(moved, precision) is not device


@pytest.mark.slow
@pytest.mark.parametrize("wrt", [("alpha", "nodes"), ("planform",)])
def test_wake_core_gradients(wrt):
    pytest.importorskip("torch")
    wing = vt.LiftingSurface(name="wing", semi_span=3.0, sweep_le=0.2, dihedral=0.05,
                             sections=[vt.WingSection(0.0, 1.2), vt.WingSection(1.0, 0.7)])
    cond = vt.FlightCondition(V_inf=30.0, alpha=np.radians(5.0), h=0.9)
    st = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=3, spacing="cosine")
    result = vt.check_gradients(wing, cond, st, outputs=("CDi",), wrt=wrt, rtol=1e-6)
    assert result["pass"], result
    for name in wrt:
        assert result["groups"][name]["compared"] > 0


@pytest.mark.slow
def test_node_derivatives_at_equal_widths():
    """At equal widths a central difference takes half of each one-sided derivative."""
    pytest.importorskip("torch")
    wing = _wing(span=1.0, n=8, dihedral=np.radians(30.0))
    cond = vt.FlightCondition(V_inf=30.0, alpha=0.05, beta=0.03)
    st = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=4, spacing="cosine")
    report = vt.check_gradients(wing, cond, st, outputs=("CDi",), wrt=("nodes",))
    assert report["pass"], report["reasons"]
    assert report["groups"]["nodes"]["compared"] > 0
