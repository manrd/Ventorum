# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests of the PyTorch kernels of the lattice pipelines (:mod:`ventorum.gpu.kernels_torch`).

The selection tests and the tests of the batched linear algebra helper run
everywhere. The parity tests are marked ``gpu``: they select the PyTorch
kernels on the GPU of the machine (CUDA or ROCm) and compare the results
with the CPU solvers (numpy and Numba, float64). On a machine with NVIDIA
Warp they also compare the PyTorch kernels with the Warp kernels.

Tolerances: float64 results equal the CPU results to round-off; float32
results are within the float32 floor of the GPU pipelines (the values of
``tests/test_gpu_pipeline.py``).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import ventorum as vt
from ventorum import gpu

TOL = {"float64": 1e-11, "float32": 2e-5}


@pytest.fixture
def selection(monkeypatch):
    """Return a function that sets the GPU and Warp status of the selection logic (no GPU needed)."""
    monkeypatch.setattr(gpu, "_kernels", "auto")

    def set_status(torch_gpu: bool, warp: bool, tuned=None):
        monkeypatch.setattr(gpu, "_status", (torch_gpu, None if torch_gpu else "no GPU"))
        monkeypatch.setattr(gpu, "_warp_status", (warp, None if warp else "no Warp"))
        from ventorum.hardware import profile

        monkeypatch.setattr(profile, "tuned_setting",
                            lambda *keys, default=None: tuned if keys == ("gpu", "kernels") else default)

    return set_status


def test_kernel_backend_without_a_gpu(selection):
    selection(False, False)
    assert gpu.kernel_backend("lattice") is None
    assert not gpu.available()
    # Without a GPU, has_kernels leaves the answer to available().
    assert all(gpu.has_kernels(f) for f in gpu.KERNEL_FAMILIES)


def test_kernel_backend_without_warp_uses_torch_for_the_ported_families(selection):
    selection(True, False)
    assert gpu.available()
    assert gpu.kernel_backend("lattice") == "torch"
    for family in gpu.KERNEL_FAMILIES:
        if family in gpu.TORCH_FAMILIES:
            assert gpu.has_kernels(family) and gpu.kernels_reason(family) is None
        else:
            assert gpu.kernel_backend(family) is None
            assert not gpu.has_kernels(family)
            assert "Warp" in gpu.kernels_reason(family)


def test_kernel_backend_with_warp(selection, monkeypatch):
    selection(True, True)
    assert all(gpu.kernel_backend(f) == "warp" for f in gpu.KERNEL_FAMILIES)
    # The torch setting: the ported families use PyTorch, the others keep Warp.
    monkeypatch.setattr(gpu, "_kernels", "torch")
    for family in gpu.KERNEL_FAMILIES:
        assert gpu.kernel_backend(family) == ("torch" if family in gpu.TORCH_FAMILIES else "warp")


def test_kernel_backend_follows_the_tuned_profile(selection):
    selection(True, True, tuned="torch")
    assert gpu.kernel_backend("lattice") == "torch"
    # A profile value that cannot run is not used.
    selection(True, False, tuned="warp")
    assert gpu.kernel_backend("lattice") == "torch"
    selection(True, True, tuned="nonsense")
    assert gpu.kernel_backend("lattice") == "warp"


def test_set_kernel_backend_checks_its_value(selection, monkeypatch):
    selection(True, False)
    with pytest.raises(ValueError):
        gpu.set_kernel_backend("opencl")
    with pytest.raises(ValueError):
        gpu.set_kernel_backend("warp")
    gpu.set_kernel_backend("torch")
    assert gpu.get_kernel_backend() == "torch"
    with pytest.raises(ValueError):
        gpu.kernel_backend("not_a_family")
    with pytest.raises(ValueError):
        gpu.has_kernels("not_a_family")


def test_use_gpu_keeps_an_unported_family_on_the_cpu(selection, monkeypatch):
    selection(True, False)
    monkeypatch.setattr(gpu, "_device", "gpu")
    if "panel3d" not in gpu.TORCH_FAMILIES:
        use, reason = gpu.use_gpu(1e12, "panel3d", 1, 5000, return_reason=True)
        assert not use and "Warp" in reason
    use, reason = gpu.use_gpu(1e12, "vlm", 1, 100, return_reason=True)
    assert use


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_batched_linalg_in_parts_equals_one_call(monkeypatch, dtype):
    """With ROCm the batched LU runs in parts of HIP_LINALG_BATCH systems; the results equal one call."""
    import torch

    from ventorum.gpu import engine

    rng = np.random.default_rng(5)
    K, n = 11, 9
    A = torch.as_tensor(rng.normal(size=(K, n, n)) + n * np.eye(n), dtype=getattr(torch, dtype))
    B = torch.as_tensor(rng.normal(size=(K, n, 1)), dtype=getattr(torch, dtype))
    x1 = engine._solve(A, B)
    LU1, piv1, info1 = engine._lu_factor_ex(A)
    y1 = engine._lu_solve(LU1, piv1, B)
    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr(engine, "HIP_LINALG_BATCH", 4)
    x2 = engine._solve(A, B)
    LU2, piv2, info2 = engine._lu_factor_ex(A)
    y2 = engine._lu_solve(LU2, piv2, B)
    assert torch.equal(x1, x2) and torch.equal(LU1, LU2) and torch.equal(piv1, piv2)
    assert torch.equal(info1, info2) and torch.equal(y1, y2)


# ----------------------------------------------------------------------------- parity on the GPU
@pytest.fixture
def torch_kernels():
    """Select the GPU device and the PyTorch kernels; restore the settings after the test."""
    if not gpu.available():
        pytest.skip(f"The GPU pipelines cannot run: {gpu.unavailable_reason()}")
    old = gpu.get_device(), gpu._precision, gpu.get_kernel_backend()
    gpu.set_kernel_backend("torch")
    yield
    gpu.set_device(old[0])
    gpu.set_precision(old[1])
    gpu.set_kernel_backend(old[2])


def _wing(flap: bool):
    af = vt.LinearAirfoil(Cd0=0.008, Cm0=-0.04)
    controls = [vt.ControlSurface(name="flap", eta_start=0.2, eta_end=0.7, hinge_x_c=0.75, deflection=0.15,
                                  symmetric=True)] if flap else []
    wing = vt.LiftingSurface(name="wing", semi_span=5.0, sweep_le=np.radians(3.0), dihedral=0.04,
                             sections=[vt.WingSection(y_frac=0.0, chord=1.25, airfoil=af),
                                       vt.WingSection(y_frac=1.0, chord=0.9, airfoil=af, twist=np.radians(-2.0))],
                             controls=controls)
    tail = vt.LiftingSurface(name="tail", semi_span=1.5, position=np.array([3.5, 0.0, 0.5]),
                             sections=[vt.WingSection(y_frac=0.0, chord=0.6, airfoil=af),
                                       vt.WingSection(y_frac=1.0, chord=0.4, airfoil=af)])
    return vt.Aircraft(surfaces=[wing, tail])


def _sweep(solver_type, ac, h, beta, device, precision, mach=0.0):
    gpu.set_device(device)
    gpu.set_precision(precision)
    st = vt.SolverSettings(solver_type=solver_type, n_panels=24, n_chord=4 if solver_type == "vlm" else None)
    solver = {"vlm": vt.VortexLatticeSolver, "linear": vt.LinearLLTSolver,
              "nonlinear": vt.NonlinearLLTSolver}[solver_type]()
    cond = vt.FlightCondition(V_inf=30.0, h=h, beta=beta, mach=mach)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return solver.solve_sweep(ac, cond, st, np.radians([-3.0, 2.0, 6.0, 10.0]))


def _assert_close(ref, new, tol):
    cl_scale = max(float(np.max(np.abs([r.totals.CL for r in ref]))), 1e-3)
    for name in ("CL", "CDi", "Cm", "CY", "Cl", "Cn", "CDi_nearfield", "CD_total"):
        a = np.array([getattr(r.totals, name) or 0.0 for r in ref])
        b = np.array([getattr(r.totals, name) or 0.0 for r in new])
        scale = max(float(np.max(np.abs(a))), cl_scale if name not in ("CDi", "CD_total") else 1e-3)
        assert np.max(np.abs(a - b)) <= tol * scale, (name, np.max(np.abs(a - b)) / scale)
    for r, s in zip(ref, new):
        for sa, sb in zip(r.spanwise, s.spanwise):
            g = float(np.max(np.abs(sa.gamma))) or 1.0
            assert np.max(np.abs(sa.gamma - sb.gamma)) <= tol * g


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("solver_type", ["vlm", "linear", "nonlinear"])
@pytest.mark.parametrize("h, beta, flap", [(None, 0.0, False), (1.5, 0.0, False), (None, 0.05, True),
                                           (1.5, 0.05, True)])
def test_torch_kernels_equal_cpu(torch_kernels, precision, solver_type, h, beta, flap):
    ac = _wing(flap)
    ref = _sweep(solver_type, ac, h, beta, "cpu", "float64")
    new = _sweep(solver_type, ac, h, beta, "gpu", precision)
    assert all(r.details["dispatch"]["backends"]["loads"] == "torch" for r in new)
    _assert_close(ref, new, TOL[precision])


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["warp", "torch"])
@pytest.mark.parametrize("h", [None, 2.0])
def test_nonlinear_newton_uses_circulation_lift(torch_kernels, backend, h):
    """Match the CPU circulation solution and keep pressure lift for loads."""
    from ventorum.geometry import lattice_cache
    from ventorum.gpu import engine

    if backend == "warp" and not gpu.warp_available():
        pytest.skip("NVIDIA Warp cannot run on this machine.")
    gpu.set_kernel_backend(backend)
    gpu.set_precision("float64")
    lattice_cache.clear()
    alpha = np.radians(np.linspace(-8.0, 16.0, 25))
    circ = 2 * np.pi * (alpha + np.radians(2.0)) * (1 - 0.02 * alpha**2)
    pressure = 0.98 * circ
    cond = vt.FlightCondition(alpha=np.radians(4.0), h=h)
    settings = vt.SolverSettings(n_panels=12)

    def solve(device, cl, circulation=None):
        gpu.set_device(device)
        af = vt.TabulatedAirfoil(alpha=alpha, Cl_data=cl, Cl_circulation_data=circulation,
                                 Cd_data=0.01 + 0.0 * alpha, Cm_data=-0.05 + 0.0 * alpha)
        wing = vt.LiftingSurface(semi_span=4.0, sections=[vt.WingSection(f, 1.0, airfoil=af) for f in (0, 1)])
        result = vt.analyze(wing, cond, settings, solver="nonlinear")
        dispatch = result.details["dispatch"]
        assert dispatch["device"] == device
        if device == "gpu":
            assert dispatch["backends"]["newton"] == backend
            assert dispatch["precision"] == "float64"
        assert result.converged
        return result

    ref = solve("cpu", pressure, circ)
    both = solve("gpu", pressure, circ)
    only = solve("gpu", circ)
    pressure_only = solve("gpu", pressure)
    assert abs(both.totals.CL - only.totals.CL) <= 1e-6 * abs(only.totals.CL)
    assert abs(both.totals.CL - pressure_only.totals.CL) > 0.01 * abs(only.totals.CL)
    _assert_close([ref], [both], 1e-12)

    # The two lift definitions must stay separate even with the same cache role.
    lattice = both.details["lattice"]
    dl = engine.device_lattice(lattice, "float64")
    for use_circ, control in ((True, only), (False, pressure_only)):
        _, tables = engine.polar_struct(dl, lattice.airfoils, role="all", circulation=use_circ)
        polar = control.details["lattice"].airfoils[0]._pchip()
        for name, key in (("ccl", "Cl"), ("cdcl", "dCl")):
            coeff = polar[key].c.T
            np.testing.assert_array_equal(tables[name][0, :, -coeff.shape[1]:].cpu().numpy(), coeff)


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_torch_kernels_equal_cpu_with_mach(torch_kernels, precision):
    ac = _wing(False)
    ref = _sweep("vlm", ac, None, 0.03, "cpu", "float64", mach=0.5)
    new = _sweep("vlm", ac, None, 0.03, "gpu", precision, mach=0.5)
    _assert_close(ref, new, TOL[precision])


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("solver_type", ["vlm", "linear"])
def test_torch_kernels_do_not_depend_on_the_chunk_size(torch_kernels, monkeypatch, precision, solver_type):
    """Chunks of few point-source pairs (the budget of a small GPU) give the results of large chunks."""
    from ventorum.gpu import kernels_torch

    ac = _wing(True)
    big = _sweep(solver_type, ac, 1.5, 0.05, "gpu", precision)
    for lat in {id(r.details["lattice"]): r.details["lattice"] for r in big}.values():
        for key in [k for k in lat.geom_cache if isinstance(k, tuple) and k and str(k[0]).startswith("gpu_")]:
            del lat.geom_cache[key]
    monkeypatch.setattr(kernels_torch, "pair_budget", lambda device=None: 257)
    monkeypatch.setattr(kernels_torch, "BLOCK_BYTES", 4096)
    small = _sweep(solver_type, ac, 1.5, 0.05, "gpu", precision)
    _assert_close(big, small, 1e-12 if precision == "float64" else 1e-6)


def test_blocks_are_halved_only_when_the_memory_is_short():
    """A block that does not fit runs again in halves, down to one case; the error of one case goes to the caller."""
    from ventorum.gpu import kernels_torch as KT

    def run(cases, block, fits):
        done, tries = [], []

        def work(k0, k1):
            tries.append(k1 - k0)
            if k1 - k0 > fits:
                raise KT._OUT_OF_MEMORY("CUDA out of memory. Tried to allocate 206.00 MiB.")
            done.append((k0, k1))

        KT._in_blocks(cases, block, work)
        return done, tries

    assert run(7, 3, fits=9) == ([(0, 3), (3, 6), (6, 7)], [3, 3, 1])
    assert run(9, 9, fits=2) == ([(0, 2), (2, 4), (4, 6), (6, 8), (8, 9)], [9, 4, 2, 2, 2, 2, 1])
    assert run(0, 4, fits=1) == ([], [])
    with pytest.raises(KT._OUT_OF_MEMORY, match="206.00 MiB"):
        run(4, 4, fits=0)
    with pytest.raises(ValueError, match="other"):
        KT._in_blocks(4, 4, lambda k0, k1: (_ for _ in ()).throw(ValueError("other")))


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("solver_type", ["linear", "nonlinear"])
def test_a_short_memory_changes_only_the_blocks_of_the_kernels(torch_kernels, monkeypatch, precision, solver_type):
    """When only one case fits in each copy of the kernels, a sweep still runs on the GPU with the same results."""
    from ventorum.gpu import kernels_torch as KT

    ac = _wing(True)
    whole = _sweep(solver_type, ac, 1.5, 0.05, "gpu", precision)
    real, short = KT._in_blocks, []

    def one_case_fits(cases, block, work):
        def limited(k0, k1):
            if k1 - k0 > 1:
                short.append(k1 - k0)
                raise KT._OUT_OF_MEMORY("CUDA out of memory. Tried to allocate 206.00 MiB.")
            work(k0, k1)
        real(cases, block, limited)

    monkeypatch.setattr(KT, "_in_blocks", one_case_fits)
    small = _sweep(solver_type, ac, 1.5, 0.05, "gpu", precision)
    assert short and all(r.details["dispatch"]["device"] == "gpu" for r in small)
    _assert_close(whole, small, 1e-12 if precision == "float64" else 1e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("solver_type", ["vlm", "linear", "nonlinear"])
def test_torch_kernels_equal_warp_kernels(torch_kernels, precision, solver_type):
    """On a machine with NVIDIA Warp, the PyTorch kernels give the results of the Warp kernels."""
    if not gpu.warp_available():
        pytest.skip("NVIDIA Warp cannot run on this machine.")
    ac = _wing(True)
    new = _sweep(solver_type, ac, 1.5, 0.05, "gpu", precision)
    gpu.set_kernel_backend("warp")
    ref = _sweep(solver_type, ac, 1.5, 0.05, "gpu", precision)
    assert all(r.details["dispatch"]["backends"]["loads"] == "warp" for r in ref)
    _assert_close(ref, new, TOL[precision])


# ----------------------------------------------------------------------------- ring kernels
def _bent_rings(seed: int, n: int = 12, max_nodes: int = 2, on_segment: bool = True):
    """Return random rings with bent sides, points, normals and a ground plane.

    Some points lie on the extended lines of the leading sides. With
    *on_segment*, some points lie on the straight right sides (a singular
    point of a filament without a core, so only for a core radius > 0).
    """
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(0.0, 2.0, n)
    y0 = rng.uniform(-3.0, 3.0, n)
    dx = rng.uniform(0.2, 0.5, n)
    dy = rng.uniform(0.2, 0.6, n)
    z = rng.uniform(0.4, 0.8, n)
    c0 = np.stack([x0, y0, z], axis=1)
    c1 = np.stack([x0, y0 + dy, z], axis=1)
    c2 = np.stack([x0 + dx, y0 + dy, z + 0.05], axis=1)
    c3 = np.stack([x0 + dx, y0, z + 0.05], axis=1)
    corners = np.stack([c0, c1, c2, c3], axis=1)
    counts = rng.integers(0, max_nodes + 1, size=(n, 2))
    nodes = np.zeros((n, 2, max_nodes, 3))
    for j in range(n):
        for side, (a, b) in enumerate(((c1[j], c2[j]), (c3[j], c0[j]))):
            for k in range(counts[j, side]):
                t = (k + 1) / (counts[j, side] + 1)
                nodes[j, side, k] = a + t * (b - a) + np.array([0.0, 0.0, 0.03 * rng.normal()])
    extra = [c0[:4] + 1.7 * (c1[:4] - c0[:4])]
    if on_segment:
        extra.append(c1[4:8] + 0.5 * (c2[4:8] - c1[4:8]))
    P = np.concatenate([rng.uniform([-1.0, -4.0, 0.1], [3.0, 4.0, 1.2], size=(30, 3))] + extra)
    normals = rng.normal(size=P.shape)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    from ventorum.aero.system import GroundPlane

    ground = GroundPlane(normal=np.array([0.0, 0.0, 1.0]), offset=0.0)
    return P, normals, corners, nodes, counts, ground


def _mirror(X, ground):
    return X - 2.0 * ((X @ ground.normal) - ground.offset)[..., None] * ground.normal


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("rc", [0.0, 0.02])
@pytest.mark.parametrize("img_mode", [0, 1, 2])
@pytest.mark.parametrize("budget", [None, 37])
def test_torch_ring_kernels_equal_numpy(torch_kernels, monkeypatch, precision, rc, img_mode, budget):
    """The PyTorch ring and steady-wake kernels equal the numpy reference (bent sides, images, small chunks)."""
    from ventorum.aero import vortex_ring as VR
    from ventorum.gpu import kernels_torch
    from ventorum.gpu import ring_kernels as RK

    if budget is not None:
        monkeypatch.setattr(kernels_torch, "pair_budget", lambda device=None: budget)
    P, N, C, sn, sc, ground = _bent_rings(31, on_segment=rc > 0.0)
    g = ground if img_mode else None
    mode = img_mode if img_mode else None

    mC, msn = _mirror(C, ground), _mirror(sn, ground)

    def ref(fn, *args, bent: bool):
        # Real rings minus the mirrored rings (the reference evaluates the images as rings).
        kw = dict(side_nodes=sn, side_counts=sc) if bent else {}
        mkw = dict(side_nodes=msn, side_counts=sc) if bent else {}
        out = 0.0
        if img_mode != 2:
            out = out + fn(*args, C, rc, backend="numpy", **kw)
        if img_mode != 0:
            out = out - fn(*args, mC, rc, backend="numpy", **mkw)
        return out

    tol = TOL[precision]
    for bent in (True, False):
        kw = dict(side_nodes=sn, side_counts=sc) if bent else {}
        got_v = RK.ring_velocity_gpu(P, C, rc, ground=g, img_mode=mode, precision=precision, **kw)
        want_v = ref(VR.ring_velocity, P, bent=bent)
        assert np.max(np.abs(got_v - want_v)) <= tol * max(float(np.max(np.abs(want_v))), 1.0), bent
        got_a = RK.ring_normal_influence_gpu(P, N, C, rc, ground=g, img_mode=mode, precision=precision, **kw)
        want_a = ref(VR.ring_normal_influence, P, N, bent=bent)
        assert np.max(np.abs(got_a - want_a)) <= tol * max(float(np.max(np.abs(want_a))), 1.0), bent


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("img_mode", [0, 1, 2])
def test_torch_steady_wake_kernels_equal_numpy(torch_kernels, precision, img_mode):
    from ventorum.aero import vortex_ring as VR
    from ventorum.gpu import ring_kernels as RK

    P, N, C, _, _, ground = _bent_rings(37)
    tl, tr = C[:, 3], C[:, 2]
    wd = np.array([np.cos(0.1), 0.0, np.sin(0.1)])
    rc = 0.01
    g = ground if img_mode else None
    mode = img_mode if img_mode else None
    want_v = 0.0
    want_a = 0.0
    if img_mode != 2:
        want_v = want_v + VR.steady_wake_velocity(P, tl, tr, wd, rc, backend="numpy")
        want_a = want_a + VR.steady_wake_normal_influence(P, N, tl, tr, wd, rc, backend="numpy")
    if img_mode != 0:
        mtl, mtr = _mirror(tl, ground), _mirror(tr, ground)
        mwd = wd - 2.0 * (wd @ ground.normal) * ground.normal
        want_v = want_v - VR.steady_wake_velocity(P, mtl, mtr, mwd, rc, backend="numpy")
        want_a = want_a - VR.steady_wake_normal_influence(P, N, mtl, mtr, mwd, rc, backend="numpy")
    got_v = RK.steady_wake_velocity_gpu(P, tl, tr, wd, rc, ground=g, img_mode=mode, precision=precision)
    got_a = RK.steady_wake_normal_influence_gpu(P, N, tl, tr, wd, rc, ground=g, img_mode=mode, precision=precision)
    tol = TOL[precision]
    assert np.max(np.abs(got_v - want_v)) <= tol * max(float(np.max(np.abs(want_v))), 1.0)
    assert np.max(np.abs(got_a - want_a)) <= tol * max(float(np.max(np.abs(want_a))), 1.0)


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_torch_ring_kernels_equal_warp_kernels(torch_kernels, precision):
    """On a machine with NVIDIA Warp, the PyTorch ring kernels give the results of the Warp ring kernels."""
    if not gpu.warp_available():
        pytest.skip("NVIDIA Warp cannot run on this machine.")
    from ventorum.gpu import ring_kernels as RK

    P, N, C, sn, sc, ground = _bent_rings(41)
    got = RK.ring_normal_influence_gpu(P, N, C, 0.01, side_nodes=sn, side_counts=sc, ground=ground,
                                       precision=precision)
    gpu.set_kernel_backend("warp")
    want = RK.ring_normal_influence_gpu(P, N, C, 0.01, side_nodes=sn, side_counts=sc, ground=ground,
                                        precision=precision)
    assert np.max(np.abs(got - want)) <= TOL[precision] * max(float(np.max(np.abs(want))), 1.0)
